// The knowledge graph: for each fact, what a model's weights answer, how sure they are, and
// how that stands against what is trusted.
//
// An edge is subject, relation, and the model's own answer. Holding that answer against
// the sources outside the model is done here, and nowhere else. A fact the person checked
// is the truth, and settles an edge alone. An unchecked fact and a second model's answer
// are opinions: they can agree with the model or dispute it, and they can never make an
// edge verified.
//
// What is kept is only what the model said. The judging is done each time the graph is
// looked at, against the fact list as it stands then.

import { v } from "convex/values";
import type { Doc } from "./_generated/dataModel";
import type { QueryCtx } from "./_generated/server";
import { personQuery } from "./callers";
import { auditOf } from "./cases";
import { knowledgeMap } from "./knows";
import { theirModel } from "./models";
import { standingTests } from "./tests";
import { askedWith, plain } from "./words";

export type State = "verified" | "contradicted" | "unknown" | "disputed";

/** Whether the plain text `said` holds the plain text `answer` as whole words. */
function holds(said: string, answer: string): boolean {
  const words = plain(said).split(" ");
  const wanted = plain(answer).split(" ").filter(Boolean);
  if (wanted.length === 0) return false;
  for (let at = 0; at + wanted.length <= words.length; at++) {
    if (wanted.every((word, offset) => words[at + offset] === word)) return true;
  }
  return false;
}

/**
 * The spelling of a fact's answer that `said` holds, if it holds one.
 *
 * A model rarely answers in one word: asked for Switzerland's capital it goes on "located
 * in the city of Bern". So the answer counts wherever it stands in the phrase, as whole
 * words. This can be fooled by a phrase that names the answer to deny it ("not Bern"),
 * which is why the model's own words are kept beside every verdict.
 */
export function spellingIn(fact: Pick<Doc<"facts">, "answer" | "aliases">, said: string) {
  return [fact.answer, ...fact.aliases].find((spelling) => holds(said, spelling)) ?? null;
}

/** Whether two answers given in free text are the same: one holds the other. */
function sameAnswer(one: string, other: string): boolean {
  return holds(one, other) || holds(other, one);
}

const percent = (share: number) => `${Math.round(share * 100)}%`;

/**
 * Holds a model's answer against the sources outside it.
 *
 * A checked fact is the truth, and settles the edge alone. Without one there are only
 * opinions: they can agree with the model or dispute it, and they can never verify it.
 */
export function transvalidate(
  read: { said: string; probability: number; secondOpinion: string | null },
  fact: Pick<Doc<"facts">, "answer" | "aliases" | "checked">,
  sure: number,
): { state: State; why: string } {
  const said = read.said;
  const isSure = read.probability >= sure;
  const saysTheFact = spellingIn(fact, said) !== null;
  const howSure = percent(read.probability);

  if (fact.checked) {
    if (saysTheFact) {
      return { state: "verified", why: `It says "${said}", which is what the checked fact says.` };
    }
    if (isSure) {
      return {
        state: "contradicted",
        why: `It says "${said}" (${howSure} sure). The checked fact says "${fact.answer}".`,
      };
    }
    return {
      state: "unknown",
      why: `It has no sure answer: its best, "${said}", has ${howSure}. The checked fact says "${fact.answer}".`,
    };
  }

  if (!isSure) {
    return {
      state: "unknown",
      why: `It has no sure answer: its best, "${said}", has ${howSure}. Nobody has checked this fact.`,
    };
  }
  // Only opinions from here on.
  const second = read.secondOpinion;
  const secondAgrees = second === null || sameAnswer(second, said);
  const secondSaysTheFact = second === null || spellingIn(fact, second) !== null;
  if (saysTheFact && secondAgrees && secondSaysTheFact) {
    const who = second === null ? "the fact list does" : "the fact list and the second opinion do";
    return {
      state: "unknown",
      why: `It says "${said}", and so ${who}, but nobody has checked this fact.`,
    };
  }
  const also = second === null ? "" : `, and the second opinion says "${second}"`;
  return {
    state: "disputed",
    why: `It says "${said}" (${howSure} sure). The fact list says "${fact.answer}"${also}. Nobody has checked this fact.`,
  };
}

/** A graph as it is looked at: every reading held against the fact list as it stands. */
async function seen(ctx: QueryCtx, graph: Doc<"graphs">, model: Doc<"models">) {
  const edges = [];
  const counts: Record<State, number> = { verified: 0, contradicted: 0, unknown: 0, disputed: 0 };
  for (const read of graph.readings) {
    const fact = await ctx.db.get(read.fact);
    // A fact that left the list has no edge any more.
    if (!fact || fact.person !== graph.person) continue;
    const first = fact.prompts[0];
    // The reading is of the fact as it was asked. If the fact reads differently now, the
    // model has to be asked again before anything is said of it.
    const asIs =
      first !== undefined &&
      askedWith(first, fact.subject) === read.prompt &&
      fact.answer === read.expected;
    const verdict = asIs
      ? transvalidate(read, fact, graph.sure)
      : {
          state: "unknown" as const,
          why: "The fact was changed after the model was asked. Read the model again.",
        };
    counts[verdict.state]++;
    edges.push({
      fact: fact._id,
      subject: fact.subject,
      relation: fact.relation,
      prompt: read.prompt,
      // The model's answer as the graph names it: the fact's own spelling when the model
      // says the fact, and otherwise what the model says.
      answer: (asIs ? spellingIn(fact, read.said) : null) ?? read.said,
      // What the model said, in its own words.
      said: read.said,
      probability: read.probability,
      expected: fact.answer,
      expectedProbability: read.expectedProbability,
      checked: fact.checked,
      rewordings: read.rewordings,
      rewordingsAgree: read.rewordingsAgree,
      secondOpinion: read.secondOpinion,
      state: verdict.state,
      why: verdict.why,
      settlesAfterLayer: read.settlesAfterLayer,
      livesIn: read.livesIn,
    });
  }
  return {
    id: graph._id,
    readAt: graph._creationTime,
    // Whether the model is still as it was when it was read.
    current: (model.head ?? null) === graph.at,
    sure: graph.sure,
    second: graph.second,
    edges,
    counts,
  };
}

/** A model's newest graph as it is looked at, or nothing where it was never read. */
export async function newest(ctx: QueryCtx, model: Doc<"models">) {
  const [graph] = await ctx.db
    .query("graphs")
    .withIndex("by_model", (q) => q.eq("model", model._id))
    .order("desc")
    .take(1);
  return graph ? await seen(ctx, graph, model) : null;
}

/**
 * The map of what a model knows, for the window: the person's facts by subject with how the
 * newest reading stands for them, the commits that changed or were checked against each,
 * and the data sets it learned from. Made by the same outline as the knowledge bundle that
 * `log` hands over, from the same records. Names, hashes and counts only: no fact's
 * sentence and no answer of the model leaves here. Nothing, where the model has no fact of
 * the person's and no commit.
 */
export const map = personQuery({
  args: { model: v.id("models") },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, ctx.person.id, args.model);
    const audit = await auditOf(ctx, model);
    if (audit.facts.length === 0 && audit.changes.length === 0) return null;
    // The tests that stand, as counts: what the model is checked on now (2026-11-30).
    const { tests } = await standingTests(ctx, model._id);
    const standing = tests.map((test) => ({
      verdict: test.was ?? ("passes" as const),
      mustRefuse: test.mustRefuse === true,
    }));
    return knowledgeMap(audit.changes, audit.facts, await newest(ctx, model), standing);
  },
});
