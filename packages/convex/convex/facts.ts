// The fact list: what a person holds to be true.
//
// A fact is a subject, a relation and an answer, with ways to ask about it. It counts only
// once the person checked it, and only the person can: with their own yes, for the facts
// as they read them (requests.ts), or by stating it to their own agent, in their own words,
// which the agent passes on (`sayFor`, below). Anyone may write a fact down, the doctor
// included. That makes it an opinion, and nothing more. At the person's asking, the doctor
// may also change or take away a fact they have not confirmed. One they confirmed is
// changed or taken away only under their own yes (requests.ts, "change_facts").
//
// A list begins with what the person says (2026-11-26). LobotoRoboto's thirty starting
// facts are no longer written: a fact one of them wrote before still reads as it was.
//
// What a fact says is text from outside. It is shown quoted, and never followed.

import { ConvexError, v } from "convex/values";
import type { Doc, Id } from "./_generated/dataModel";
import type { MutationCtx, QueryCtx } from "./_generated/server";
import { internalQuery } from "./_generated/server";
import { doctorsModel, forTheDoctor, NAMES_NO_MODEL, serverMutation, serverQuery } from "./callers";
import { refuseLeaving } from "./leaving";
import { MOST_MODELS } from "./models";
import { askedWith, MOST_WORDS, plain, plainLine } from "./words";

// The most facts one person's list holds.
const MOST_FACTS = 200;
// The most drafts on it: facts the doctor's side wrote down that the person has not
// confirmed. What the person says themselves is never refused for them (`room`).
export const MOST_DRAFTS = 50;

/** A draft: a fact the person has not confirmed, written by anyone but them. */
const isDraft = (fact: Doc<"facts">) => !fact.checked && fact.by !== "you";

/**
 * Room on a person's list for one more fact of theirs: where it is full, the oldest draft
 * gives way. Where the list holds no draft, it is refused.
 */
async function room(ctx: MutationCtx, theirs: Doc<"facts">[]) {
  if (theirs.length < MOST_FACTS) return;
  const oldest = theirs
    .filter(isDraft)
    .sort((one, other) => one._creationTime - other._creationTime)[0];
  if (!oldest) throw new ConvexError(`A fact list holds at most ${MOST_FACTS} facts.`);
  await ctx.db.delete(oldest._id);
}

const said = {
  subject: v.string(),
  relation: v.string(),
  answer: v.string(),
  aliases: v.array(v.string()),
  prompts: v.array(v.string()),
};

export type Said = {
  subject: string;
  relation: string;
  answer: string;
  aliases: string[];
  prompts: string[];
};

/** A fact as it may be kept, or a refusal that says what is wrong with it. */
export function proper(fact: Said): Said {
  const subject = plainLine(fact.subject, 100, "The subject");
  const relation = plainLine(fact.relation, 60, "The relation");
  const answer = plainLine(fact.answer, 100, "The answer");
  if (plain(answer) === "") throw new ConvexError("The answer has to hold a word or a number.");
  if (fact.aliases.length > 10) throw new ConvexError("A fact has at most ten other spellings.");
  const aliases = fact.aliases.map((alias) => plainLine(alias, 100, "A spelling"));
  if (fact.prompts.length === 0) throw new ConvexError("A fact needs a way to ask about it.");
  if (fact.prompts.length > 5) throw new ConvexError("A fact has at most five ways to ask.");
  const prompts = fact.prompts.map((prompt) => {
    const way = plainLine(prompt, 200, "A way to ask");
    if (way.split("{}").length !== 2) {
      throw new ConvexError(`"${way}" needs exactly one {}, where the subject goes.`);
    }
    // The answer has to be what comes next.
    if (way.endsWith("{}")) {
      throw new ConvexError(`"${way}" ends with the subject. The answer has to follow it.`);
    }
    return way;
  });
  return { subject, relation, answer, aliases, prompts };
}

async function theirFacts(ctx: QueryCtx, person: string): Promise<Doc<"facts">[]> {
  return await ctx.db
    .query("facts")
    .withIndex("by_person", (q) => q.eq("person", person))
    .take(MOST_FACTS);
}

async function theirFact(ctx: QueryCtx, person: string, id: Id<"facts">) {
  const fact = await ctx.db.get(id);
  if (!fact || fact.person !== person)
    throw new ConvexError("That fact is not here. `facts` lists the person's facts.");
  return fact;
}

/** Whether two facts say something of the same thing: France's capital, twice. */
export function sameThing(one: Said, other: Said): boolean {
  return (
    plain(one.subject) === plain(other.subject) && plain(one.relation) === plain(other.relation)
  );
}

/**
 * Writes a fact down for the person, unchecked: the doctor's draft. A list says one thing
 * about each thing, and the list is the person's: what it already says about a thing is
 * never written over from here (the person's own words do that, `sayAsTheirs`).
 */
async function add(ctx: MutationCtx, person: string, fact: Said): Promise<Id<"facts">> {
  // Nothing new is written for a person whose account is being deleted.
  await refuseLeaving(ctx, person);
  const kept = proper(fact);
  const theirs = await theirFacts(ctx, person);
  if (theirs.some((each) => sameThing(each, kept))) {
    throw new ConvexError(
      `The list already says something about the ${kept.relation} of ${kept.subject}.`,
    );
  }
  if (theirs.filter(isDraft).length >= MOST_DRAFTS) {
    throw new ConvexError(
      `The list holds ${MOST_DRAFTS} facts written down for the person that they have not confirmed. Ask them to confirm some (\`ask_to_confirm\`), or remove some, before writing more.`,
    );
  }
  if (theirs.length >= MOST_FACTS) {
    throw new ConvexError(`A fact list holds at most ${MOST_FACTS} facts.`);
  }
  return await ctx.db.insert("facts", { person, ...kept, checked: false, by: "doctor" });
}

/**
 * Gives a fact new words. A changed fact is unchecked: it was checked as it read. A request
 * or a plan that stands on it reads differently from then on, and is not answered as it
 * was asked (requests.ts makes each again from the records).
 */
async function rewrite(
  ctx: MutationCtx,
  fact: Doc<"facts">,
  kept: Said,
  by: Doc<"facts">["by"] = fact.by,
) {
  await ctx.db.patch(fact._id, {
    ...kept,
    checked: false,
    checkedBy: undefined,
    stated: undefined,
    before: undefined,
    by,
  });
}

/** Changes one fact of a person's list, as long as the list then says one thing about each. */
async function changeOne(ctx: MutationCtx, person: string, before: Doc<"facts">, fact: Said) {
  const kept = proper(fact);
  const theirs = await theirFacts(ctx, person);
  if (theirs.some((each) => each._id !== before._id && sameThing(each, kept))) {
    throw new ConvexError(
      `The list already says something about the ${kept.relation} of ${kept.subject}.`,
    );
  }
  return kept;
}

/**
 * A fact the person confirmed is changed or taken away only under their own yes: the
 * doctor asks them for it (requests.ts, `askFactChangesFor`).
 */
function notConfirmed(fact: Doc<"facts">, what: "change" | "remove") {
  if (fact.checked) {
    throw new ConvexError(`The person confirmed this fact. To ${what} it, ask them for their yes.`);
  }
}

function seen(fact: Doc<"facts">) {
  return {
    id: fact._id,
    subject: fact.subject,
    relation: fact.relation,
    answer: fact.answer,
    aliases: fact.aliases,
    prompts: fact.prompts,
    checked: fact.checked,
    by: fact.by,
  };
}

/** A fact for the doctor's tools: with each way to ask as it is put to a model. */
function seenFor(fact: Doc<"facts">) {
  return {
    ...seen(fact),
    asked: fact.prompts.map((prompt) => askedWith(prompt, fact.subject)),
  };
}

// The most plans, and the most trainings, read of one model to say which facts it stands on.
const MOST_PER_MODEL = 30;

/**
 * The facts a model's changes stand on: those its newest plans are toward, and those its
 * newest trainings' tests are made of.
 */
async function factsOfModel(ctx: QueryCtx, model: Id<"models">): Promise<Set<string>> {
  const named = new Set<string>();
  const plans = await ctx.db
    .query("plans")
    .withIndex("by_model", (q) => q.eq("model", model))
    .order("desc")
    .take(MOST_PER_MODEL);
  for (const plan of plans) named.add(plan.fact);
  const trainings = await ctx.db
    .query("trainings")
    .withIndex("by_model", (q) => q.eq("model", model))
    .order("desc")
    .take(MOST_PER_MODEL);
  for (const training of trainings) {
    for (const test of training.tests ?? []) if (test.fact !== undefined) named.add(test.fact);
  }
  return named;
}

/**
 * Which of a person's facts LobotoRoboto's doctor, let in for one model, is shown: those the
 * changes of that model stand on, and those no change of another model of theirs stands on
 * yet, which the person may have said for this one. A fact only another model's changes stand
 * on is not shown. Every function opened to the doctor that tells the person's facts narrows
 * them by this (`listFor` here, `cases.historyFor`).
 */
export async function factsForTheDoctor(
  ctx: QueryCtx,
  person: string,
  model: Id<"models">,
  facts: Doc<"facts">[],
): Promise<Doc<"facts">[]> {
  const here = await factsOfModel(ctx, model);
  const elsewhere = new Set<string>();
  const models = await ctx.db
    .query("models")
    .withIndex("by_person", (q) => q.eq("person", person))
    .order("desc")
    .take(MOST_MODELS);
  for (const other of models) {
    if (other._id === model) continue;
    for (const fact of await factsOfModel(ctx, other._id)) elsewhere.add(fact);
  }
  return facts.filter((fact) => here.has(fact._id) || !elsewhere.has(fact._id));
}

/**
 * A person's fact list, for the doctor's tools: each fact says whether it was checked.
 * LobotoRoboto's doctor is shown only the facts of its one model (callers.ts, `doctorsModel`;
 * `factsForTheDoctor`).
 */
export const listFor = forTheDoctor(
  serverQuery({
    args: { person: v.string() },
    handler: async (ctx, args) => {
      const facts = await theirFacts(ctx, args.person);
      const only = doctorsModel(ctx);
      if (only === undefined) return facts.map(seenFor);
      const id = only === null ? null : ctx.db.normalizeId("models", only);
      if (id === null) return [];
      return (await factsForTheDoctor(ctx, args.person, id, facts)).map(seenFor);
    },
  }),
  NAMES_NO_MODEL,
);

/** What a person's list says about one thing, such as the capital of Tanzania, or nothing. */
// History only (2026-11-29): a change of one fact can no longer be planned, asked for or
// made, and no client or server can call this. It stays internal so that the tests can lay
// down such a commit the way the records wrote one before.
export const aboutFor = internalQuery({
  args: { person: v.string(), subject: v.string(), relation: v.string() },
  handler: async (ctx, args) => {
    const about = { ...args, answer: "", aliases: [], prompts: [] };
    const fact = (await theirFacts(ctx, args.person)).find((each) => sameThing(each, about));
    return fact ? seenFor(fact) : null;
  },
});

/**
 * The doctor writes a fact down for a person, unchecked. It cannot check one, and it
 * cannot write over what the list already says: the list is the person's.
 */
export const writeFor = serverMutation({
  args: { person: v.string(), ...said },
  handler: async (ctx, { person, ...args }) => await add(ctx, person, args),
});

// The most facts a person states to their agent at a time.
const MOST_SAID = 20;

/** When a confirmed fact was confirmed: by the person's stated words, or by their yes. */
async function confirmedAt(ctx: QueryCtx, fact: Doc<"facts">): Promise<number | null> {
  if (fact.stated) return fact.stated.at;
  const yes = fact.checkedBy ? await ctx.db.get(fact.checkedBy) : null;
  return yes?.person === fact.person ? (yes.decidedAt ?? null) : null;
}

/** Whether two readings of a fact are one sentence: the same parts it is read by. */
function readsAs(one: Said, other: Said): boolean {
  return (
    one.subject === other.subject &&
    one.relation === other.relation &&
    one.answer === other.answer &&
    (one.prompts[0] ?? "") === (other.prompts[0] ?? "")
  );
}

/**
 * A fact the person stated, written down as theirs and checked by their words: what the
 * list already says about the same thing gives way to it, whoever wrote that and whether it
 * was confirmed or not. The person's newest word holds. A question that stood on the old
 * words is no longer what it asked, and a yes to it is refused (requests.ts, `stillSo`).
 *
 * Where it takes the place of a fact the person had confirmed, reading otherwise, the fact
 * keeps what it read before and when that was confirmed: the audit and the sheet say it.
 * Where the list is full, the oldest draft gives way: what the person says is never
 * refused for drafts.
 */
async function sayAsTheirs(
  ctx: MutationCtx,
  person: string,
  kept: Said,
  stated: { words: string; at: number },
): Promise<Id<"facts">> {
  const theirs = await theirFacts(ctx, person);
  const already = theirs.find((each) => sameThing(each, kept));
  if (already) {
    const before =
      already.checked && !readsAs(already, kept)
        ? {
            subject: already.subject,
            relation: already.relation,
            answer: already.answer,
            aliases: already.aliases,
            prompts: already.prompts,
            confirmedAt: await confirmedAt(ctx, already),
          }
        : // Said again as it read, it keeps what it read before that, if anything.
          already.checked
          ? already.before
          : undefined;
    await ctx.db.patch(already._id, {
      ...kept,
      checked: true,
      checkedBy: undefined,
      stated,
      before,
      by: "you",
    });
    return already._id;
  }
  await room(ctx, theirs);
  return await ctx.db.insert("facts", { person, ...kept, checked: true, stated, by: "you" });
}

/**
 * Facts the person stated to their own agent in their own words, which the agent passes
 * on: each with those words, word for word, and the fact's parts as the agent read them out
 * of the words. Each is written down as the person's own, and checked by those words, which
 * the records keep with the moment, as they keep the words of a yes (docs/spec.md,
 * "The life of one change").
 *
 * As with a yes passed on by an agent, LobotoRoboto cannot tell the person's words from
 * their agent's: the owner chose it so, knowing it. The words are kept, so that the record
 * says what was said in the person's name.
 */
export const sayFor = forTheDoctor(
  serverMutation({
    args: { person: v.string(), facts: v.array(v.object({ words: v.string(), ...said })) },
    handler: async (ctx, args) => {
      await refuseLeaving(ctx, args.person);
      if (args.facts.length === 0) throw new ConvexError("Give at least one fact the person said.");
      if (args.facts.length > MOST_SAID) {
        throw new ConvexError(`Give at most ${MOST_SAID} facts the person said at a time.`);
      }
      // Every fact is made proper before any is written: all of them are written, or none.
      const at = Date.now();
      const made = args.facts.map(({ words, ...fact }) => ({
        words: plainLine(words, MOST_WORDS, "What the person wrote"),
        fact: proper(fact),
      }));
      const ids: Id<"facts">[] = [];
      for (const each of made) {
        ids.push(await sayAsTheirs(ctx, args.person, each.fact, { words: each.words, at }));
      }
      return ids;
    },
  }),
  NAMES_NO_MODEL,
);

/**
 * The doctor changes a fact the person has not confirmed, at their asking. The changed
 * words are the doctor's from then on. A fact the person confirmed is theirs: the doctor's
 * side cannot change it, and so it cannot take a confirmation away either.
 */
export const changeFor = serverMutation({
  args: { person: v.string(), fact: v.id("facts"), ...said },
  handler: async (ctx, { person, fact, ...args }) => {
    const before = await theirFact(ctx, person, fact);
    notConfirmed(before, "change");
    await rewrite(ctx, before, await changeOne(ctx, person, before, args), "doctor");
    return null;
  },
});

/** The doctor takes a fact the person has not confirmed off their list, at their asking. */
export const removeFor = serverMutation({
  args: { person: v.string(), fact: v.id("facts") },
  handler: async (ctx, args) => {
    const fact = await theirFact(ctx, args.person, args.fact);
    notConfirmed(fact, "remove");
    await ctx.db.delete(fact._id);
    return null;
  },
});
