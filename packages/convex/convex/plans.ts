// Plans: what a change would do, written down before anything is asked.
//
// A plan changes nothing. It is for one fact of the person's fact list, and the model is
// only ever changed toward what that fact says: the subject, the answer and the way to ask
// are the fact's own. The doctor adds its goal, in its words, and what the engine found.

import { ConvexError, v } from "convex/values";
import type { Doc } from "./_generated/dataModel";
import type { QueryCtx } from "./_generated/server";
import { internalMutation, internalQuery } from "./_generated/server";
import { personQuery } from "./callers";
import { theirModel } from "./models";
import { askedWith, cleaned, plain, plainLine, sameWords, TESTS_NEEDED } from "./words";

const TENSOR = /^[A-Za-z0-9_.-]{1,200}$/;
// How sure a model is, as it is shown: a number from 0 to 1 with up to four places.
const SURE = /^(0(\.\d{1,4})?|1(\.0{1,4})?)$/;
const MOST_PLACES = 16;
// The most plans kept for one model. Older ones go, unless a request or the operating
// table still stands on them. What a plan said stays in the request that asked about it.
const MOST_PLANS = 30;

function seen(plan: Doc<"plans">, head: Doc<"models">["head"]) {
  return {
    id: plan._id,
    model: plan.model,
    goal: plan.goal,
    prompt: plan.prompt,
    subject: plan.subject,
    target: plan.target,
    now: plan.now,
    fact: plan.fact,
    places: plan.places,
    tensors: plan.tensors,
    // The tests the doctor wrote for the change. None for a plan from before 2026-11-26.
    otherWays: plan.otherWays ?? [],
    mustKeep: plan.mustKeep ?? [],
    // A plan is for the model as it stood. Once the model has changed, it needs a new one.
    current: (head ?? null) === plan.at,
    at: plan._creationTime,
  };
}

// How many tests of each kind a plan holds (2026-11-26), and the longest one.
const OTHER_WAYS = { least: 1, most: 5 };
const MUST_KEEP = { least: 3, most: 20 };
const LONGEST_TEST = 200;

/** Each sentence once, as it was first written: " Paris." and "paris" are one. */
function once(sentences: string[]): string[] {
  const kept: string[] = [];
  for (const each of sentences) {
    if (!kept.some((other) => sameWords(other, each))) kept.push(each);
  }
  return kept;
}

/** The words that name a subject, without the small words any sentence holds. */
const SMALL = new Set(["a", "an", "the", "of", "and", "or", "in", "on", "at", "to", "for"]);
function namesOf(subject: string): string[] {
  const words = plain(subject)
    .split(" ")
    .filter((word) => word !== "");
  const named = words.filter((word) => !SMALL.has(word));
  return named.length > 0 ? named : words;
}

/** Whether a sentence holds a text as a part of it, read word by word: "Indeed, the X is" holds "the X is". */
function holds(sentence: string, part: string): boolean {
  const whole = ` ${plain(sentence)} `;
  return plain(part) !== "" && whole.includes(` ${plain(part)} `);
}

/**
 * The tests the doctor wrote for a change, as they are kept, or a refusal that says what is
 * wrong. Each is a plain line to continue, with the subject written out. Another way of
 * asking says the change's question in other words: it never holds that question as a part
 * of it. What has to keep its answer is never the change's own question, nor one of its
 * other ways of asking it; at least one of it names the change's subject, and at least one
 * names none of it (2026-11-26, the review of `a98ade4`).
 */
function properTests(
  prompt: string,
  subject: string,
  otherWays: string[] | undefined,
  mustKeep: string[] | undefined,
): { otherWays: string[]; mustKeep: string[] } {
  if (otherWays === undefined || mustKeep === undefined) throw new ConvexError(TESTS_NEEDED);
  const sentence = (text: string, what: string) => {
    const line = plainLine(text, LONGEST_TEST, what);
    if (line.includes("{}")) {
      throw new ConvexError(`"${line}" holds {}. Write the subject out.`);
    }
    return line;
  };
  const ways = once(otherWays.map((each) => sentence(each, "Another way of asking")));
  const keep = once(mustKeep.map((each) => sentence(each, "A sentence that must keep its answer")));
  if (ways.length < OTHER_WAYS.least || ways.length > OTHER_WAYS.most) {
    throw new ConvexError(
      `A plan has ${OTHER_WAYS.least} to ${OTHER_WAYS.most} other ways of asking, each once. ${TESTS_NEEDED}`,
    );
  }
  if (keep.length < MUST_KEEP.least || keep.length > MUST_KEEP.most) {
    throw new ConvexError(
      `A plan has ${MUST_KEEP.least} to ${MUST_KEEP.most} sentences that must keep their answer, each once. ${TESTS_NEEDED}`,
    );
  }
  if (ways.some((each) => sameWords(each, prompt))) {
    throw new ConvexError(`"${prompt}" is the change's own question, not another way of asking.`);
  }
  for (const way of ways) {
    if (holds(way, prompt)) {
      throw new ConvexError(
        `"${way}" holds the change's own question, "${prompt}". Another way of asking says it in other words: for "The capital of Tanzania is", "Tanzania's seat of government is in the city of", and not "Indeed, the capital of Tanzania is".`,
      );
    }
  }
  for (const each of keep) {
    if (sameWords(each, prompt) || ways.some((way) => sameWords(way, each))) {
      throw new ConvexError(
        `"${each}" asks what the change changes. What must keep its answer is something near it.`,
      );
    }
  }
  const names = namesOf(subject);
  const named = (text: string) => holds(text, subject);
  const unnamed = (text: string) => names.every((word) => !holds(text, word));
  if (!keep.some(named) || !keep.some(unnamed)) {
    throw new ConvexError(
      `Of \`must_keep\`, at least one sentence names ${subject} and at least one names none of it: for the capital of Tanzania, "The official language of Tanzania is" and "The capital of Kenya is".`,
    );
  }
  return { otherWays: ways, mustKeep: keep };
}

/** Writes a plan down for a person, with the tests of its change. Nothing changes. */
// History only (2026-11-29): a change of one fact can no longer be planned, asked for or
// made, and no client or server can call this. It stays internal so that the tests can lay
// down such a commit the way the records wrote one before.
export const write = internalMutation({
  args: {
    person: v.string(),
    model: v.id("models"),
    fact: v.id("facts"),
    goal: v.string(),
    now: v.object({ answer: v.string(), sure: v.string() }),
    tensors: v.array(v.string()),
    places: v.array(v.number()),
    // Optional here only so that a plan without them is refused in a sentence that says
    // what to give.
    otherWays: v.optional(v.array(v.string())),
    mustKeep: v.optional(v.array(v.string())),
  },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, args.person, args.model);
    if (model.state !== "ready")
      throw new ConvexError(
        "The model is not ready. `job` says how it stands; ask again once it is ready.",
      );
    const fact = await ctx.db.get(args.fact);
    if (!fact || fact.person !== args.person)
      throw new ConvexError("That fact is not here. `facts` lists the person's facts.");
    const first = fact.prompts[0];
    if (first === undefined) throw new ConvexError("That fact has no way to ask about it.");

    const goal = plainLine(args.goal, 200, "The goal");
    const prompt = askedWith(first, fact.subject);
    const tests = properTests(prompt, fact.subject, args.otherWays, args.mustKeep);
    // Every test the change would be tested with has to fit: none of the plan's own is
    // dropped to make room for the person's facts near it.
    const tooMany = tooManyTests(
      await testsOf(ctx, args.person, { fact: fact._id, subject: fact.subject, prompt, ...tests }),
    );
    if (tooMany !== null) throw new ConvexError(tooMany);
    if (!SURE.test(args.now.sure)) {
      throw new ConvexError("How sure the model is has to be a number from 0 to 1.");
    }
    if (
      args.tensors.length === 0 ||
      args.tensors.length > MOST_PLACES ||
      new Set(args.tensors).size !== args.tensors.length ||
      args.tensors.some((name) => !TENSOR.test(name))
    ) {
      throw new ConvexError("A plan names the tensors it would change, each once.");
    }
    if (
      args.places.length === 0 ||
      args.places.length > MOST_PLACES ||
      new Set(args.places).size !== args.places.length ||
      args.places.some((place) => !Number.isSafeInteger(place) || place < 0 || place > 10_000)
    ) {
      throw new ConvexError("A plan names the layers it would change, each once.");
    }
    const earlier = await ctx.db
      .query("plans")
      .withIndex("by_model", (q) => q.eq("model", model._id))
      .order("desc")
      .take(MOST_PLANS * 4);
    if (earlier.length >= MOST_PLANS) {
      const open = await ctx.db
        .query("requests")
        .withIndex("by_model", (q) => q.eq("model", model._id))
        .order("desc")
        .take(50);
      const stoodOn = new Set<string>(
        open
          .filter((request) => request.state === "waiting" || request.state === "approved")
          .flatMap((request) => (request.about.plan ? [request.about.plan] : [])),
      );
      if (model.table?.plan) stoodOn.add(model.table.plan);
      for (const old of earlier.slice(MOST_PLANS - 1)) {
        if (!stoodOn.has(old._id)) await ctx.db.delete(old._id);
      }
    }
    return await ctx.db.insert("plans", {
      person: args.person,
      model: model._id,
      kind: "edit_fact",
      at: model.head ?? null,
      goal,
      prompt,
      subject: fact.subject,
      target: fact.answer,
      // What the model says now is the model's own words: text from outside.
      now: { answer: cleaned(args.now.answer, 200), sure: args.now.sure },
      fact: fact._id,
      tensors: args.tensors,
      places: args.places,
      ...tests,
    });
  },
});

/** A model's newest plan, for the person. */
export const latest = personQuery({
  args: { model: v.id("models") },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, ctx.person.id, args.model);
    const [plan] = await ctx.db
      .query("plans")
      .withIndex("by_model", (q) => q.eq("model", model._id))
      .order("desc")
      .take(1);
    return plan ? seen(plan, model.head) : null;
  },
});

/** A model's newest plan, for the doctor's tools. */
// History only (2026-11-29): a change of one fact can no longer be planned, asked for or
// made, and no client or server can call this. It stays internal so that the tests can lay
// down such a commit the way the records wrote one before.
export const latestFor = internalQuery({
  args: { person: v.string(), model: v.id("models") },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, args.person, args.model);
    const [plan] = await ctx.db
      .query("plans")
      .withIndex("by_model", (q) => q.eq("model", model._id))
      .order("desc")
      .take(1);
    return plan ? seen(plan, model.head) : null;
  },
});

// ---------------------------------------------------------------------------------------
// The tests of a change: what it is made with and measured by.

// The most sentences that have to keep their answer, in all. None is dropped to keep to
// it: a plan whose tests and the person's facts near it would be more is refused.
export const MOST_KEPT_TESTS = 24;

/** A fact is the person's own word once they said it or confirmed it. A draft is not. */
const theirOwn = (fact: Doc<"facts">) => fact.checked;

/** The tests of a change: what it is made with and measured by. */
export type Tests = {
  rewordings: string[];
  held: string[];
  neighbours: string[];
  /** How many of `neighbours` come from the person's own facts near the change. */
  theirs: number;
};

/**
 * The tests of a change, from its plan and from the person's own facts (docs/design.md,
 * "The life of one change"):
 *
 * - `rewordings`: other ways of asking what the change changes, which have to give the new
 *   answer. The fact's own other ways, and the plan's.
 * - `held`: what the person's facts ask about the same subject in another matter. A change
 *   most easily moves that along, as when a new capital also became the largest city, so
 *   it is held still while the change is made, and asked after it.
 * - `neighbours`: what has to keep its answer, in this order: what is held, what the
 *   person's facts ask about the same matter of other subjects, and then the plan's own.
 *
 * No other fact of the list is a test, and nothing the person did not say or confirm. No
 * sentence comes twice, nor as the change's own question. Nothing is cut: where there are
 * more than fit, `tooManyTests` says so. A plan from before 2026-11-26 has no tests of its
 * own, and is tested against what the person's facts give by this rule.
 *
 * A change's tests are frozen into its request when it is asked (requests.ts): what the yes
 * is for, what the job is handed and what its full check-up asks are that frozen list.
 */
export async function testsOf(
  ctx: QueryCtx,
  person: string,
  plan: Pick<Doc<"plans">, "fact" | "subject" | "prompt" | "otherWays" | "mustKeep">,
): Promise<Tests> {
  const facts = await ctx.db
    .query("facts")
    .withIndex("by_person", (q) => q.eq("person", person))
    .take(200);
  const fact = facts.find((each) => each._id === plan.fact);
  const subject = fact?.subject ?? plan.subject;
  const relation = fact?.relation ?? null;
  const seen: string[] = [plan.prompt];
  const fresh = (sentence: string) => {
    if (seen.some((each) => sameWords(each, sentence))) return false;
    seen.push(sentence);
    return true;
  };
  const rewordings = [
    ...(fact?.prompts ?? []).slice(1).map((prompt) => askedWith(prompt, subject)),
    ...(plan.otherWays ?? []),
  ].filter(fresh);
  const others = facts.filter((each) => each._id !== plan.fact && theirOwn(each));
  // What is held is asked with the subject as the change spells it: there it is looked for.
  const held = others
    .filter(
      (each) =>
        sameWords(each.subject, subject) &&
        (relation === null || !sameWords(each.relation, relation)),
    )
    .flatMap((each) => (each.prompts[0] ? [askedWith(each.prompts[0], subject)] : []))
    .filter(fresh);
  const sameMatter = others
    .filter(
      (each) =>
        relation !== null &&
        sameWords(each.relation, relation) &&
        !sameWords(each.subject, subject),
    )
    .flatMap((each) => (each.prompts[0] ? [askedWith(each.prompts[0], each.subject)] : []))
    .filter(fresh);
  const ours = (plan.mustKeep ?? []).filter(fresh);
  // A test of the plan's own that asks about the same subject is held still too, while
  // the change is made: it names the subject as the change spells it, which is where it is
  // looked for. A change would otherwise move the very things it was told to keep, and
  // tests written for it would fail for that reason alone. The person's own come first.
  const heldToo = ours.filter((sentence) => sentence.includes(subject));
  return {
    rewordings,
    held: [...held, ...heldToo],
    neighbours: [...held, ...sameMatter, ...ours],
    theirs: held.length + sameMatter.length,
  };
}

/**
 * Why a change's tests do not fit, in a sentence that says how many of the plan's own do,
 * or nothing where they fit.
 */
export function tooManyTests(tests: Tests): string | null {
  if (tests.neighbours.length <= MOST_KEPT_TESTS) return null;
  const ours = tests.neighbours.length - tests.theirs;
  const room = Math.max(0, MOST_KEPT_TESTS - tests.theirs);
  return (
    `${tests.neighbours.length} sentences would have to keep their answer: ${tests.theirs} from ` +
    `the person's own facts near this change, and ${ours} of the plan's. At most ` +
    `${MOST_KEPT_TESTS} fit, so ${room} of the plan's own fit: give at most ${room} in \`must_keep\`.`
  );
}

/** The tests a change was asked with, as its request froze them, or the plan's as they are now. */
export async function testsAsAsked(
  ctx: QueryCtx,
  person: string,
  plan: Doc<"plans">,
  request: Doc<"requests"> | null,
): Promise<Omit<Tests, "theirs">> {
  if (request?.tests) return request.tests;
  const { rewordings, held, neighbours } = await testsOf(ctx, person, plan);
  return { rewordings, held, neighbours };
}

/**
 * The tests of a planned change as the job will be handed them, for the doctor's tools: so
 * that the person is told what the change is tested against before they are asked.
 */
// History only (2026-11-29): a change of one fact can no longer be planned, asked for or
// made, and no client or server can call this. It stays internal so that the tests can lay
// down such a commit the way the records wrote one before.
export const testsFor = internalQuery({
  args: { person: v.string(), plan: v.id("plans") },
  handler: async (ctx, args) => {
    const plan = await ctx.db.get(args.plan);
    if (!plan || plan.person !== args.person)
      throw new ConvexError("That plan is not here. Plan the change again.");
    const { rewordings, neighbours } = await testsOf(ctx, args.person, plan);
    return { otherWays: rewordings, mustKeep: neighbours };
  },
});

/**
 * What a training must leave alone: it is no change toward one fact, and has no tests of its
 * own. What the person themselves said, and nothing an agent wrote down.
 */
export async function keptByATraining(ctx: QueryCtx, person: string): Promise<string[]> {
  const facts = await ctx.db
    .query("facts")
    .withIndex("by_person", (q) => q.eq("person", person))
    .take(200);
  const seen: string[] = [];
  return facts
    .filter(theirOwn)
    .flatMap((each) => (each.prompts[0] ? [askedWith(each.prompts[0], each.subject)] : []))
    .filter((sentence) => {
      if (seen.some((each) => sameWords(each, sentence))) return false;
      seen.push(sentence);
      return true;
    })
    .slice(0, MOST_KEPT_TESTS);
}
