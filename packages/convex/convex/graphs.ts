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

import { ConvexError, v } from "convex/values";
import type { Doc, Id } from "./_generated/dataModel";
import type { QueryCtx } from "./_generated/server";
import { personQuery, serverMutation, serverQuery } from "./callers";
import { auditOf } from "./cases";
import { knowledgeMap } from "./knows";
import { theirModel } from "./models";
import { reading } from "./schema";
import { standingTests } from "./tests";
import { askedWith, cleaned, plain } from "./words";

// From which probability a model counts as sure of its answer, unless told otherwise.
const SURE = 0.3;
// The most graphs kept of one model: the newest, and a few before it.
const MOST_KEPT = 5;
const MOST_FACTS = 200;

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

async function newest(ctx: QueryCtx, model: Doc<"models">) {
  const [graph] = await ctx.db
    .query("graphs")
    .withIndex("by_model", (q) => q.eq("model", model._id))
    .order("desc")
    .take(1);
  return graph ? await seen(ctx, graph, model) : null;
}

/** The edges to look at first: the contradicted ones, the most surely wrong first. */
function worstFirst<Edge extends { state: State; probability: number }>(edges: Edge[]): Edge[] {
  return edges
    .filter((edge) => edge.state === "contradicted")
    .sort((one, other) => other.probability - one.probability);
}

const share = (value: number) => Number.isFinite(value) && value >= 0 && value <= 1;

/**
 * Writes down what a model answered for the facts of a person's list. What is written is
 * what the model said, and nothing about whether it is true.
 */
export const write = serverMutation({
  args: {
    person: v.string(),
    model: v.id("models"),
    // The job that read the model: the one that holds it for looking.
    run: v.string(),
    sure: v.optional(v.number()),
    second: v.union(v.string(), v.null()),
    readings: v.array(reading),
  },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, args.person, args.model);
    if (model.state !== "ready")
      throw new ConvexError(
        "The model is not ready. `job` says how it stands; ask again once it is ready.",
      );
    // One job looks at a model at a time, and what was read is that job's to write down.
    if (model.work?.run !== args.run) {
      throw new ConvexError("This job does not hold the model for looking.");
    }
    const sure = args.sure ?? SURE;
    if (!(sure >= 0.05 && sure <= 0.95)) {
      throw new ConvexError("From when a model counts as sure is a number from 0.05 to 0.95.");
    }
    if (args.readings.length === 0 || args.readings.length > MOST_FACTS) {
      throw new ConvexError(`A graph is read from 1 to ${MOST_FACTS} facts.`);
    }
    const readings = [];
    const facts = new Set<Id<"facts">>();
    for (const read of args.readings) {
      const fact = await ctx.db.get(read.fact);
      if (!fact || fact.person !== args.person || facts.has(read.fact)) {
        throw new ConvexError(
          "A reading is of a fact that is not on this person's list, or twice.",
        );
      }
      facts.add(read.fact);
      if (!share(read.probability) || !share(read.expectedProbability)) {
        throw new ConvexError("How sure a model is has to be a number from 0 to 1.");
      }
      readings.push({
        ...read,
        // What the models said is made plain: it is shown, quoted, in a person's window.
        said: cleaned(read.said, 200),
        secondOpinion: read.secondOpinion === null ? null : cleaned(read.secondOpinion, 200),
        prompt: cleaned(read.prompt, 400),
        expected: cleaned(read.expected, 200),
        livesIn: read.livesIn.slice(0, 8),
      });
    }
    const second = args.second === null ? null : cleaned(args.second, 200);
    const id = await ctx.db.insert("graphs", {
      person: args.person,
      model: model._id,
      at: model.head ?? null,
      sure,
      second,
      readings,
    });
    // The newest few are kept. What was read long ago is of no use to anyone.
    const kept = await ctx.db
      .query("graphs")
      .withIndex("by_model", (q) => q.eq("model", model._id))
      .order("desc")
      .take(MOST_KEPT + 10);
    for (const old of kept.slice(MOST_KEPT)) await ctx.db.delete(old._id);

    const graph = await ctx.db.get(id);
    if (!graph) throw new Error("The graph was not kept.");
    const now = await seen(ctx, graph, model);
    return {
      graph: id,
      counts: now.counts,
      // Where a trace would be worth its seconds.
      worst: worstFirst(now.edges)
        .slice(0, 10)
        .map((edge) => ({ fact: edge.fact, prompt: edge.prompt, subject: edge.subject })),
    };
  },
});

/** Writes down, for one reading, the layers a trace found the fact to be recalled in. */
export const traced = serverMutation({
  args: {
    person: v.string(),
    graph: v.id("graphs"),
    fact: v.id("facts"),
    livesIn: v.array(v.number()),
  },
  handler: async (ctx, args) => {
    const graph = await ctx.db.get(args.graph);
    if (!graph || graph.person !== args.person) throw new ConvexError("That graph is not here.");
    const layers = args.livesIn.filter((layer) => Number.isSafeInteger(layer) && layer >= 0);
    await ctx.db.patch(graph._id, {
      readings: graph.readings.map((read) =>
        read.fact === args.fact ? { ...read, livesIn: layers.slice(0, 8) } : read,
      ),
    });
    return null;
  },
});

/** A model's knowledge graph, held against the fact list as it stands, for the person. */
export const latest = personQuery({
  args: { model: v.id("models") },
  handler: async (ctx, args) => await newest(ctx, await theirModel(ctx, ctx.person.id, args.model)),
});

/** The same, for the doctor's tools. */
export const latestFor = serverQuery({
  args: { person: v.string(), model: v.id("models") },
  handler: async (ctx, args) => await newest(ctx, await theirModel(ctx, args.person, args.model)),
});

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
