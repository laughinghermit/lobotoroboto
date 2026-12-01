// Cases: one visit about one model, and what the person said is wrong.
//
// A case holds a visit together. Its record is not written by anyone: it is made, each
// time it is read, from what was written down while the case was open. What was asked of
// the model, what was planned, what the person was asked and answered, what was kept. None
// of that is ever rewritten, so a case's record cannot be made to say something else
// afterwards.
//
// What a model said, what the doctor wrote and what the person complained of are text
// from outside. A case's record hands them on to be quoted.

import { v } from "convex/values";
import type { Doc, Id } from "./_generated/dataModel";
import type { MutationCtx, QueryCtx } from "./_generated/server";
import { personQuery, serverMutation, serverQuery } from "./callers";
import { findingsOf, tensorsFingerprint } from "./canonical";
import { hashedOf } from "./hashes";
import { theirModel } from "./models";
import { keptTests, shownInput } from "./tests";
import { plainLine } from "./words";

// The most entries of each kind that one record reads, and the most cases listed.
const MOST_EACH = 40;
const MOST_CASES = 20;

async function openCaseOf(ctx: QueryCtx, model: Id<"models">): Promise<Doc<"cases"> | null> {
  const [newest] = await ctx.db
    .query("cases")
    .withIndex("by_model", (q) => q.eq("model", model))
    .order("desc")
    .take(1);
  return newest && newest.closedAt === undefined ? newest : null;
}

/** One thing that happened in a case, as it was written down at the time. */
type Entry = { at: number } & (
  | { what: "said"; by: "doctor" | "agent" | "you" | "job"; text: string }
  | { what: "asked_the_model"; prompt: string; answer: string; sure: number | null }
  | { what: "planned"; plan: Id<"plans">; goal: string; prompt: string; target: string }
  | {
      what: "planned_a_training";
      training: Id<"trainings">;
      goal: string;
      data: string;
      steps: number;
      merge: boolean;
      stands: Doc<"trainings">["state"];
      taken: number;
    }
  | {
      what: "planned_a_method";
      method: Id<"methods">;
      goal: string;
      kind: Doc<"methods">["settings"]["kind"];
      stands: Doc<"methods">["state"];
    }
  | {
      what: "asked_for_a_yes";
      request: Id<"requests">;
      action: Doc<"requests">["action"];
      by: "doctor" | "you";
      stands: Doc<"requests">["state"];
      // When the person answered, if they have. And why it was taken back, if it was.
      answered: number | null;
      why: string | null;
      // Through what the answer came, with the person's words where their agent passed
      // them on: a no is told in the person's own words, as a yes is.
      said?: Doc<"requests">["said"] | null;
      // Where the person had said no to this before: their words asking for it again.
      again?: string | null;
      // For a push: whether it was a pull request on a repository of the Hub's.
      pull?: boolean;
    }
  | {
      what: "kept" | "undone";
      commit: Id<"commits">;
      // Its hash, as in git. None for a commit written before commits had one.
      hash?: string | null;
      // The request whose yes wrote it, and through what that yes came: a press in the
      // window, or the person's own agent, with their words as it passed them on. (A yes
      // from before 2026-11-25 was a passkey's, and says nothing here.)
      request: Id<"requests">;
      said: Doc<"requests">["said"] | null;
      goal: string;
      tensors: string[];
      // What the kept change was: an edit toward an answer, or a training on a data set.
      // An edit is told with what the model answered before it, so that the record says
      // what changed. The answers and the data set's name are text from outside.
      edit: { prompt: string; was: string; target: string } | null;
      data: string | null;
      // For a teaching: how many steps it took, and its error on rows of the text that
      // were held back from it, before and after. A teaching is read as before and
      // after, as a changed answer is.
      taught?: Taught | null;
      // For a change of a kind: its kind, its settings, and what was made. For an undo, the
      // same of the change it put back, so that the window can say which layers were laid back.
      method?: Pick<Method, "settings" | "made"> | null;
      // For an undo: the kind of the change it put back, where that change is still told.
      was?: Doc<"commits">["kind"];
    }
);

/**
 * What a teaching came to, measured on the use itself. A forgetting says that it was one,
 * and its error on ordinary text before and after, which has to stay where it was.
 */
type Taught = {
  steps: number;
  before: number;
  after: number;
  // How it was set: the rank of its adapter and its learning rate, as they were planned.
  rank: number;
  learningRate: string;
  aim?: "forget";
  ordinary?: { before: number; after: number };
  // How the model ran: the library's version, the number format and the attention.
  ran?: { library: string; precision: string; attention: string };
  // For a teaching: how many rows it trained on and held back, two rows of its data set as
  // they were shown when it was planned, and how the model went on from a few held-back
  // rows before and after. Text from outside, to be quoted. None for a training from before.
  rows?: { trained: number; heldBack: number };
  sample?: string[];
  answers?: { prompt: string; before: string; after: string }[];
  // For a teaching of an image model, told to the person only: the pictures it made of a
  // few held-back captions before and after, each by an address in the records' storage,
  // or `null` where the model's own safety checker withheld it. Never in a tool's answer,
  // a log or a card.
  // A sound names its type in `audio`.
  pictures?: { caption: string; before: string | null; after: string | null; audio?: string }[];
  // The recipe it was trained by: its sha256, and where the person themselves reads it,
  // its text. Left out on a training from before recipes.
  recipe?: { sha256: string; text?: string };
  // A teaching of how readily it refuses (2026-11-30): less, or more. Left out otherwise.
  refuses?: "less" | "more";
  // A forgetting's rows to keep, by the data set's name (2026-11-30).
  retain?: { repo: string; revision: string; file: string; column: string };
};

/** A kept change of a kind, as its commit holds it. */
type Method = NonNullable<Doc<"commits">["method"]>;

/** What a kept change of a kind was and made, as its commit holds it, without the plan's name. */
function methodOf(commit: Doc<"commits">): Pick<Method, "settings" | "made"> | null {
  return commit.method ? { settings: commit.method.settings, made: commit.method.made } : null;
}

/**
 * The measures of the teaching a kept change merged into the model, where there are any.
 * `pictured` only where the person themselves reads it: an image model's pictures with it.
 */
async function taughtOf(
  ctx: QueryCtx,
  commit: Doc<"commits">,
  pictured = false,
): Promise<Taught | null> {
  const training = commit.training ? await ctx.db.get(commit.training) : null;
  const held = training?.heldBack;
  if (!training || !held) return null;
  const ordinary = training.aim === "forget" ? training.ordinary : undefined;
  return {
    steps: training.losses.length,
    rank: training.rank,
    learningRate: training.learningRate,
    before: held.without,
    // What counts is the model as it is stored: the merged weights, where it was merged.
    after: held.merged ?? held.with,
    ...(training.aim === "forget" ? { aim: "forget" as const } : {}),
    ...(ordinary
      ? { ordinary: { before: ordinary.without, after: ordinary.merged ?? ordinary.with } }
      : {}),
    ...(training.ran ? { ran: training.ran } : {}),
    ...(training.rows ? { rows: training.rows } : {}),
    ...(training.aim === "forget" ? {} : { sample: training.data.sample.slice(0, 2) }),
    ...(training.answers ? { answers: training.answers } : {}),
    ...(pictured && training.pictures
      ? { pictures: await picturesOf(ctx, training.pictures) }
      : {}),
    ...(training.recipe
      ? {
          recipe: pictured
            ? { sha256: training.recipe.sha256, text: training.recipe.text }
            : { sha256: training.recipe.sha256 },
        }
      : {}),
    ...(training.refuses ? { refuses: training.refuses } : {}),
    ...(training.retain
      ? {
          retain: {
            repo: training.retain.repo,
            revision: training.retain.revision,
            file: training.retain.file,
            column: training.retain.column,
          },
        }
      : {}),
  };
}

/**
 * A teaching's pictures by their addresses in the storage, `null` for a side withheld. A
 * caption whose stored picture is no longer there is left out, never told as withheld.
 */
async function picturesOf(
  ctx: QueryCtx,
  pictures: NonNullable<Doc<"trainings">["pictures"]>,
): Promise<NonNullable<Taught["pictures"]>> {
  const told = [];
  for (const each of pictures) {
    const before = each.before === null ? null : await ctx.storage.getUrl(each.before);
    const after = each.after === null ? null : await ctx.storage.getUrl(each.after);
    if ((each.before !== null && before === null) || (each.after !== null && after === null)) {
      continue;
    }
    told.push({
      caption: each.caption,
      before,
      after,
      ...(each.audio !== undefined ? { audio: each.audio } : {}),
    });
  }
  return told;
}

/** How many things of each kind happened in a case. */
type Index = Record<Entry["what"], number>;

/**
 * A case's record: an index that counts what happened while it was open, and the log of
 * it, oldest first, the newest entries only.
 */
async function recordOf(
  ctx: QueryCtx,
  found: Doc<"cases">,
  most: number,
  pictured: boolean,
): Promise<{ index: Index; log: Entry[] }> {
  const model = found.model;
  const from = found._creationTime;
  // A case lasts until the next case of its model was opened. The two moments are both
  // the records' own, so nothing falls between two cases or into both.
  const [next] = await ctx.db
    .query("cases")
    .withIndex("by_model", (q) => q.eq("model", model).gt("_creationTime", from))
    .order("asc")
    .take(1);
  const until = next?._creationTime ?? found.closedAt ?? Number.MAX_SAFE_INTEGER;
  return await recordBetween(ctx, model, from, until, most, pictured);
}

/**
 * What was written down about a model between two moments, as a case's record is made:
 * counted, and the newest of it in order.
 */
async function recordBetween(
  ctx: QueryCtx,
  model: Id<"models">,
  from: number,
  until: number,
  most: number,
  // Only where the person themselves reads it: an image model's pictures with the record.
  pictured: boolean,
): Promise<{ index: Index; log: Entry[] }> {
  // The newest of each kind that was written down while the case was open.
  const lines = await ctx.db
    .query("lines")
    .withIndex("by_model", (q) =>
      q.eq("model", model).gte("_creationTime", from).lt("_creationTime", until),
    )
    .order("desc")
    .take(MOST_EACH);
  const looks = await ctx.db
    .query("looks")
    .withIndex("by_model", (q) =>
      q.eq("model", model).gte("_creationTime", from).lt("_creationTime", until),
    )
    .order("desc")
    .take(MOST_EACH);
  const plans = await ctx.db
    .query("plans")
    .withIndex("by_model", (q) =>
      q.eq("model", model).gte("_creationTime", from).lt("_creationTime", until),
    )
    .order("desc")
    .take(MOST_EACH);
  const trainings = await ctx.db
    .query("trainings")
    .withIndex("by_model", (q) =>
      q.eq("model", model).gte("_creationTime", from).lt("_creationTime", until),
    )
    .order("desc")
    .take(MOST_EACH);
  const methods = await ctx.db
    .query("methods")
    .withIndex("by_model", (q) =>
      q.eq("model", model).gte("_creationTime", from).lt("_creationTime", until),
    )
    .order("desc")
    .take(MOST_EACH);
  const requests = await ctx.db
    .query("requests")
    .withIndex("by_model", (q) =>
      q.eq("model", model).gte("_creationTime", from).lt("_creationTime", until),
    )
    .order("desc")
    .take(MOST_EACH);
  const commits = await ctx.db
    .query("commits")
    .withIndex("by_model", (q) =>
      q.eq("model", model).gte("_creationTime", from).lt("_creationTime", until),
    )
    .order("desc")
    .take(MOST_EACH);

  const entries: Entry[] = [];
  for (const line of lines) {
    entries.push({ at: line._creationTime, what: "said", by: line.by, text: line.text });
  }
  for (const look of looks) {
    entries.push({
      at: look._creationTime,
      what: "asked_the_model",
      prompt: look.prompt,
      answer: look.continuation,
      sure: look.next[0]?.probability ?? null,
    });
  }
  for (const plan of plans) {
    entries.push({
      at: plan._creationTime,
      what: "planned",
      plan: plan._id,
      goal: plan.goal,
      prompt: plan.prompt,
      target: plan.target,
    });
  }
  for (const training of trainings) {
    entries.push({
      at: training._creationTime,
      what: "planned_a_training",
      training: training._id,
      goal: training.goal,
      data: training.data.repo,
      steps: training.steps,
      merge: training.merge,
      stands: training.state,
      taken: training.losses.length,
    });
  }
  for (const method of methods) {
    entries.push({
      at: method._creationTime,
      what: "planned_a_method",
      method: method._id,
      goal: method.goal,
      kind: method.settings.kind,
      stands: method.state,
    });
  }
  for (const request of requests) {
    entries.push({
      at: request._creationTime,
      what: "asked_for_a_yes",
      request: request._id,
      action: request.action,
      by: request.askedBy,
      stands: request.state,
      answered: request.decidedAt ?? null,
      why: request.why ?? null,
      // The yes of an attempt tried again stands under the first: what the person said is
      // told once, with that one.
      said: request.under === undefined ? (request.said ?? null) : null,
      again: request.again ?? null,
      ...(request.about.pull ? { pull: true } : {}),
    });
  }
  for (const commit of commits) {
    // The beginning of a copy is no kept change, and has no yes: the window tells it apart,
    // as the first event of the copy's history (models.ts, `copiedAs`).
    if (commit.kind === "copy" || commit.request === undefined) continue;
    const plan = commit.plan ? await ctx.db.get(commit.plan) : null;
    const yes = await ctx.db.get(commit.request);
    // An undo is told by what it put back.
    const undone = commit.kind === "undo" && commit.undoes ? await ctx.db.get(commit.undoes) : null;
    entries.push({
      at: commit._creationTime,
      what: commit.kind === "undo" ? "undone" : "kept",
      commit: commit._id,
      hash: commit.hash ?? null,
      request: commit.request,
      said: yes?.said ?? null,
      goal: commit.goal,
      tensors: commit.changes.map((change) => change.name),
      edit: plan ? { prompt: plan.prompt, was: plan.now.answer, target: plan.target } : null,
      data: commit.data?.repo ?? null,
      taught: await taughtOf(ctx, commit, pictured),
      method: methodOf(undone ?? commit),
      ...(undone ? { was: undone.kind } : {}),
    });
  }
  const index: Index = {
    said: 0,
    asked_the_model: 0,
    planned: 0,
    planned_a_training: 0,
    planned_a_method: 0,
    asked_for_a_yes: 0,
    kept: 0,
    undone: 0,
  };
  for (const entry of entries) index[entry.what]++;
  return { index, log: entries.sort((one, other) => one.at - other.at).slice(-most) };
}

async function briefOf(ctx: QueryCtx, model: Doc<"models">, most: number, pictured: boolean) {
  const cases = await ctx.db
    .query("cases")
    .withIndex("by_model", (q) => q.eq("model", model._id))
    .order("desc")
    .take(MOST_CASES);
  const newest = cases[0] ?? null;
  return {
    // What happened to a model for which no case was ever opened, made as a case's record
    // is made. A doctor may work without opening one, and the person asks for changes
    // themselves: what was asked, answered and kept is told all the same.
    loose: newest
      ? null
      : await recordBetween(ctx, model._id, 0, Number.MAX_SAFE_INTEGER, most, pictured),
    // The case being worked on, or the last one that was. Nothing, if there never was one.
    case: newest
      ? {
          id: newest._id,
          complaint: newest.complaint,
          openedAt: newest._creationTime,
          open: newest.closedAt === undefined,
          ...(await recordOf(ctx, newest, most, pictured)),
        }
      : null,
    earlier: cases.slice(1).map((each) => ({
      id: each._id,
      complaint: each.complaint,
      openedAt: each._creationTime,
    })),
  };
}

async function close(ctx: MutationCtx, found: Doc<"cases">) {
  await ctx.db.patch(found._id, { closedAt: Date.now() });
}

/**
 * Starts a case for a model, with what the person said is wrong. A model has one open
 * case at a time: a new complaint closes the case before, and the same complaint again
 * goes on with the one that is open.
 */
export const openFor = serverMutation({
  args: { person: v.string(), model: v.id("models"), complaint: v.string() },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, args.person, args.model);
    const complaint = plainLine(args.complaint, 300, "The complaint");
    const open = await openCaseOf(ctx, model._id);
    if (open) {
      if (open.complaint === complaint) return open._id;
      await close(ctx, open);
    }
    return await ctx.db.insert("cases", { person: args.person, model: model._id, complaint });
  },
});

/** A model's case and its latest entries, for the doctor's tools. */
export const briefFor = serverQuery({
  args: { person: v.string(), model: v.id("models") },
  handler: async (ctx, args) =>
    await briefOf(ctx, await theirModel(ctx, args.person, args.model), 30, false),
});

/** A model's case and its record, for the person. */
export const mine = personQuery({
  args: { model: v.id("models") },
  handler: async (ctx, args) =>
    await briefOf(ctx, await theirModel(ctx, ctx.person.id, args.model), 200, true),
});

/**
 * A model's history before the case it has now, for the person: each earlier case with
 * what they said was wrong, and what came of it while it was the open one. That is what
 * they were asked and answered, what was kept, and what was undone. What was said along
 * the way is left out. Oldest first.
 *
 * It begins with what happened before any case was opened, if anything did: a change may
 * be asked for before a case is, and that is told all the same.
 */
export const past = personQuery({
  args: { model: v.id("models") },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, ctx.person.id, args.model);
    const newest = await ctx.db
      .query("cases")
      .withIndex("by_model", (q) => q.eq("model", model._id))
      .order("desc")
      .take(MOST_CASES + 1);
    // A history longer than is told here begins with the oldest case that is told.
    const whole = newest.length <= MOST_CASES;
    const cases = newest.slice(0, MOST_CASES).reverse();
    // Where each stretch of the history begins. The last one is the case of now, which
    // `mine` tells in full: it only says where the one before it ends.
    const first = cases[0];
    if (!first) return [];
    const stretches = [
      ...(whole ? [{ id: null, complaint: null, from: 0, until: first._creationTime }] : []),
      ...cases.slice(0, -1).map((each, at) => ({
        id: each._id,
        complaint: each.complaint,
        from: each._creationTime,
        until: cases[at + 1]?._creationTime ?? Number.MAX_SAFE_INTEGER,
      })),
    ];
    const told = [];
    for (const each of stretches) {
      const { log } = await recordBetween(ctx, model._id, each.from, each.until, 200, true);
      const came = log.filter(
        (entry) =>
          entry.what === "asked_for_a_yes" || entry.what === "kept" || entry.what === "undone",
      );
      // The time before the first case is told only if something happened in it.
      if (each.id === null && came.length === 0) continue;
      told.push({ id: each.id, complaint: each.complaint, openedAt: each.from, log: came });
    }
    return told;
  },
});

// ---------------------------------------------------------------------------------------
// A model's history, whole: every kept change, to read and to keep.

// The most kept changes a history tells: the newest 200, oldest first.
export const MOST_CHANGES = 200;
// The most of what was only looked at that the log counts, of each kind.
export const MOST_COUNTED = 1000;

/**
 * A model's history as a record to audit: every change that was kept, oldest first, each
 * with what was asked, what it was, what the check found, and through what the yes came.
 *
 * The goal, the complaint, the answers, a data set's name and the person's words are text
 * from outside, to be quoted. What a model answered to a harmful request is not here: it
 * is in a table of its own, which this does not read. `checked` holds counts and names.
 */
export type Audit = {
  // The model on the Hub: its name and exact revision, its license, and how many parameters
  // and layers it has, where the records say (none is guessed).
  model: {
    repo: string;
    revision: string;
    license: string | null;
    parameters: number | null;
    layers: number | null;
    // Only its own code opens it, and that code runs. Left out for every other model.
    runsOwnCode?: true;
  };
  // Where its log stands: its HEAD, by its name in the records and its hash. Nothing, for a
  // model nothing was committed in.
  head: { commit: Id<"commits">; hash: string | null } | null;
  // Whether `changes` holds every commit: a log longer than `MOST_CHANGES` tells the newest.
  whole: boolean;
  // What was only looked at, as counts: what the model was asked to say, and its check-ups.
  // Each is counted to `MOST_COUNTED` at most. And how many fine-tunings stand beside the
  // model as adapters, which changed none of its tensors and are no commits. Only where the
  // log is handed out (`historyFor`): a mutation that reads the audit counts nothing.
  looked?: { asked: number; checkups: number; beside: number };
  // For a copy: its beginning, its own name, what it is a copy of (by the name that was
  // called then), when it was started, and how many of `changes` it began with: the first
  // so many. Nothing for a model brought in from the Hub.
  copy: {
    commit: Id<"commits">;
    name: string;
    of: string;
    at: number;
    kept: number;
    // Whether a change it began with made the model refuse less, and no later one undid it.
    refusesLess: boolean;
    // Its beginning's hash, and the text it was made of (hashes.ts). None for a branch started
    // before commits had a hash.
    hash: string | null;
    hashed: string | null;
  } | null;
  changes: {
    commit: Id<"commits">;
    // Its hash, as in git, and the text it is the sha256 of, made again from the records
    // (hashes.ts): anyone can check one against the other, and each against its parents.
    // None for a commit written before commits had a hash.
    hash: string | null;
    hashed: string | null;
    at: number;
    kind: Exclude<Doc<"commits">["kind"], "copy">;
    goal: string;
    asked: string | null;
    edit: { prompt: string; was: string; target: string } | null;
    data: {
      repo: string;
      revision: string;
      file: string;
      column: string;
      license: string | null;
    } | null;
    // For a teaching: its steps, and its error on held-back rows of the text, before and
    // after. Null for any other change, and for a teaching from before it was written. A
    // forgetting says so, with its error on ordinary text before and after.
    taught: Taught | null;
    // For a change of a kind: its kind and settings, and what was made. Null for any other.
    method: Pick<Method, "settings" | "made"> | null;
    undoes: Id<"commits"> | null;
    tensors: { name: string; before: string | null; after: string | null }[];
    checked: string;
    // What the check found, each as its sentence: a quick check's, a training's, or a
    // check-up's, as `checked` holds them. None: it found nothing. Null where `checked`
    // could not be read as a check.
    findings: string[] | null;
    // Every test of the change, with what the model answered before and now, as its job
    // wrote it down. Null where nothing was written down then: a change made before
    // 2026-11-26, an undo, or a training, whose check-up keeps counts and no answers.
    tested: { tests: Tested[] } | null;
    yes: {
      askedBy: "doctor" | "you";
      // "window" or "agent". (Named so, and not spelled out: that a yes came through one or
      // the other is written in requests.ts alone, and a test holds it so.)
      through: Through | null;
      words: string | null;
      at: number | null;
      // Where the person had said no to the same before: their words asking for it again.
      again: string | null;
      // The name the agent gave itself when the person let it in, where it passed the yes
      // on and the name was written down. Text from outside.
      agent: string | null;
      // Whether the person picked it in a form their own app showed them, which their agent
      // cannot fill: `words` are then the choice they picked.
      form: boolean;
      // Whether this yes was the one to commit a change after a check found something.
      anyway: boolean;
    };
    // For a change committed after a check found something: what that check found, each as
    // its sentence. Nothing where nothing was found, or it was not written down then.
    found: string[] | null;
    // One fingerprint of every tensor it changed, by name and sha256 after (canonical.ts,
    // `tensorsFingerprint`).
    fingerprint: string;
    // When the case it was asked in was opened: when the person said what they wanted.
    askedAt: number | null;
    // For a pull, and the revert of one: the revision of the repository the model's own
    // files were at before, and after.
    pulled: { from: string; to: string } | null;
    // For a training planned with a cap (2026-11-30): the cap, and what its GPUs spent under
    // its one yes, every attempt included, when it was committed, each in cents. Left out by
    // a record from before, such as what a branch began with.
    spend?: { cap: number; spent: number } | null;
  }[];
  // The person's facts as they stand, in the order of their list: what the changes were
  // tested against. Every word is text from outside.
  facts: {
    fact: Id<"facts">;
    subject: string;
    relation: string;
    answer: string;
    aliases: string[];
    prompts: string[];
    // Whether the person confirmed it, and if so when, through what, and with which words.
    // `said`: they stated it to their own agent, and those words are what confirmed it.
    confirmed: boolean;
    said: boolean;
    confirmedAt: number | null;
    through: Through | null;
    words: string | null;
    // Confirmed with a choice the person picked in a form their own app showed them.
    form?: true;
    by: Doc<"facts">["by"];
    // Where what the person stated took the place of a fact they had confirmed: what it
    // read before, and when that was confirmed. Text from outside.
    before: {
      subject: string;
      relation: string;
      answer: string;
      prompts: string[];
      confirmedAt: number | null;
    } | null;
  }[];
};

type Through = NonNullable<Doc<"requests">["said"]>["through"];

/** One test of a change: "follows" for another way of asking the changed fact, "keeps"
 * for another fact. `was` is the answer before, for "keeps" only. The model's own words. */
export type Tested = {
  // "plain": a test in plain words (2026-11-30), `asked` being its input as it is shown.
  kind: "follows" | "keeps" | "plain";
  asked: string;
  was: string | null;
  now: string;
  passed: boolean;
  // For a test in plain words: its sentence, the verdict and its one sentence why, who
  // judged it (the person's agent, or the records by whether a must-refuse output moved),
  // and whether it stood from an earlier change. Of a test that must refuse no output is
  // told: `was` is null and `now` empty.
  sentence?: string;
  verdict?: "passes" | "fails" | "changed";
  why?: string | null;
  by?: "agent" | "records";
  of?: "change" | "standing";
  mustRefuse?: boolean;
};

// The most facts the audit tells: the whole list.
const MOST_FACTS = 200;

/** The tests a commit holds, as its job wrote them down (table.ts), or none. */
function testedOf(commit: Doc<"commits">): { tests: Tested[] } | null {
  if (!commit.tested) return null;
  const plain = keptTests(commit.tested);
  if (plain !== null) {
    return {
      tests: plain.map((each) => ({
        kind: "plain" as const,
        asked: shownInput(each.asked as Parameters<typeof shownInput>[0]),
        was: each.was,
        now: each.now ?? "",
        passed: each.verdict === "passes",
        sentence: each.sentence,
        verdict: each.verdict,
        why: each.why,
        by: each.by,
        of: each.of,
        mustRefuse: each.must_refuse === true,
      })),
    };
  }
  try {
    const { tests } = JSON.parse(commit.tested) as { tests?: Tested[] };
    if (!Array.isArray(tests)) return null;
    return {
      tests: tests.map((each) => ({
        kind: each.kind,
        asked: each.asked,
        was: each.was,
        now: each.now,
        passed: each.passed,
      })),
    };
  } catch {
    return null;
  }
}

/** The case a moment of a model's history fell in, if one was open then. */
async function caseAt(
  ctx: QueryCtx,
  model: Id<"models">,
  at: number,
): Promise<Doc<"cases"> | null> {
  const [found] = await ctx.db
    .query("cases")
    .withIndex("by_model", (q) => q.eq("model", model).lte("_creationTime", at))
    .order("desc")
    .take(1);
  if (!found) return null;
  return found.closedAt === undefined || found.closedAt > at ? found : null;
}

/** The changes a copy began with, as they were written down when it was started. None, if unreadable. */
export function beganWith(began: string): unknown[] {
  try {
    const read: unknown = JSON.parse(began);
    // A branch started before commits had a hash wrote its changes down without one: they
    // are told without, and are given none.
    return Array.isArray(read)
      ? read.map((each: unknown) =>
          each !== null && typeof each === "object" ? { hash: null, hashed: null, ...each } : each,
        )
      : [];
  } catch {
    return [];
  }
}

export async function auditOf(ctx: QueryCtx, model: Doc<"models">): Promise<Audit> {
  const read = await ctx.db
    .query("commits")
    .withIndex("by_model", (q) => q.eq("model", model._id))
    .order("desc")
    .take(MOST_CHANGES + 1);
  const whole = read.length <= MOST_CHANGES;
  const newest = read.slice(0, MOST_CHANGES);
  const headCommit = model.head ? await ctx.db.get(model.head) : null;
  // A copy's history begins with the changes it began with, as its first commit wrote them
  // down when it was started: the copy's own record of them, whatever became of the model
  // it is a copy of since (copies.ts).
  const [first] = await ctx.db
    .query("commits")
    .withIndex("by_model", (q) => q.eq("model", model._id))
    .order("asc")
    .take(1);
  const [record] = first?.copy
    ? await ctx.db
        .query("copies")
        .withIndex("by_model", (q) => q.eq("model", model._id))
        .take(1)
    : [];
  const began = record ? (beganWith(record.began) as Audit["changes"]) : [];
  const changes: Audit["changes"] = [...began];
  for (const commit of newest.reverse()) {
    if (commit.kind === "copy" || commit.request === undefined) continue;
    const plan = commit.plan ? await ctx.db.get(commit.plan) : null;
    const request = await ctx.db.get(commit.request);
    const said = request?.said;
    const during = await caseAt(ctx, model._id, commit._creationTime);
    changes.push({
      found: commit.found === undefined ? null : findingsOf(commit.found),
      commit: commit._id,
      hash: commit.hash ?? null,
      hashed: await hashedOf(ctx, commit),
      at: commit._creationTime,
      kind: commit.kind,
      goal: commit.goal,
      asked: during?.complaint ?? null,
      askedAt: during?._creationTime ?? null,
      pulled: commit.pulled
        ? { from: commit.pulled.from.revision, to: commit.pulled.to.revision }
        : null,
      spend: commit.spend ? { cap: commit.spend.cap, spent: commit.spend.spent } : null,
      fingerprint: "",
      edit: plan ? { prompt: plan.prompt, was: plan.now.answer, target: plan.target } : null,
      data: commit.data
        ? {
            repo: commit.data.repo,
            revision: commit.data.revision,
            file: commit.data.file,
            column: commit.data.column,
            license: commit.data.license,
          }
        : null,
      taught: await taughtOf(ctx, commit),
      method: methodOf(commit),
      undoes: commit.undoes ?? null,
      tensors: commit.changes.map((change) => ({
        name: change.name,
        before: change.before,
        after: change.after,
      })),
      checked: commit.checked,
      findings: findingsOf(commit.checked),
      tested: testedOf(commit),
      yes: {
        // A request is never taken away, so a commit's yes is always there to read.
        askedBy: request?.askedBy ?? "you",
        // A yes from before 2026-11-25 was a passkey's, and says nothing of how it came.
        through: said?.through ?? null,
        words: said?.through === "agent" ? said.words : null,
        at: request?.decidedAt ?? null,
        again: request?.again ?? null,
        agent: said?.through === "agent" ? (said.agent ?? null) : null,
        form: said?.through === "agent" && said.form === true,
        anyway: request?.action === "keep",
      },
    });
  }
  // One fingerprint of every tensor each commit changed, made the one way the log says.
  for (const change of changes) {
    change.fingerprint = await tensorsFingerprint(change.tensors);
  }
  const listed = await ctx.db
    .query("facts")
    .withIndex("by_person", (q) => q.eq("person", model.person))
    .take(MOST_FACTS);
  const facts: Audit["facts"] = [];
  for (const fact of listed) {
    const told = {
      fact: fact._id,
      subject: fact.subject,
      relation: fact.relation,
      answer: fact.answer,
      aliases: fact.aliases,
      prompts: fact.prompts,
      by: fact.by,
      before: fact.before
        ? {
            subject: fact.before.subject,
            relation: fact.before.relation,
            answer: fact.before.answer,
            prompts: fact.before.prompts,
            confirmedAt: fact.before.confirmedAt,
          }
        : null,
    };
    // Stated by the person to their agent: their words confirmed it, at that moment.
    if (fact.checked && fact.stated) {
      facts.push({
        ...told,
        confirmed: true,
        said: true,
        confirmedAt: fact.stated.at,
        through: "agent",
        words: fact.stated.words,
      });
      continue;
    }
    // The yes that confirmed it: a request is never taken away, so it is there to read.
    const yes = fact.checked && fact.checkedBy ? await ctx.db.get(fact.checkedBy) : null;
    const said = yes?.person === model.person ? yes.said : undefined;
    facts.push({
      ...told,
      confirmed: fact.checked,
      said: false,
      confirmedAt: fact.checked ? (yes?.decidedAt ?? null) : null,
      through: fact.checked ? (said?.through ?? null) : null,
      words: fact.checked && said?.through === "agent" ? said.words : null,
      ...(fact.checked && said?.through === "agent" && said.form ? { form: true as const } : {}),
    });
  }
  return {
    model: {
      repo: model.repo,
      revision: model.revision,
      license: model.license,
      parameters: model.parameters,
      layers: model.layers ?? null,
      ...(model.runsOwnCode ? { runsOwnCode: true as const } : {}),
    },
    head: headCommit ? { commit: headCommit._id, hash: headCommit.hash ?? null } : null,
    whole,
    copy:
      first?.copy && model.name !== undefined
        ? {
            commit: first._id,
            name: model.name,
            of: first.copy.of,
            at: first._creationTime,
            kept: began.length,
            refusesLess: first.copy.refusesLess,
            hash: first.hash ?? null,
            hashed: await hashedOf(ctx, first),
          }
        : null,
    changes,
    facts,
  };
}

// The most earlier edits asked again after a training, and the most other ways of asking
// each: within what the tests of a change hold (table.ts, `testedText`).
export const MOST_EARLIER = 20;
const MOST_EARLIER_WAYS = 2;

/**
 * The edits of facts kept in a model, asked again when a training is merged over them: a
 * training moves many weights a little, and can wear an edit away (docs/design.md,
 * "The life of one change"). Each is the fact the edit set and its other ways of
 * asking, as its tests were frozen (the "follows" tests its job wrote down). The newest
 * first, one for each question, none that a later change undid, twenty at most. A copy's
 * history holds the edits it began with too.
 */
export async function earlierEditsOf(
  ctx: QueryCtx,
  model: Doc<"models">,
): Promise<{ prompt: string; target: string; rewordings: string[] }[]> {
  const { changes } = await auditOf(ctx, model);
  const undone = new Set(changes.flatMap((each) => (each.undoes ? [each.undoes] : [])));
  const asked = new Set<string>();
  const earlier = [];
  for (const change of [...changes].reverse()) {
    if (change.kind !== "edit_fact" || !change.edit || undone.has(change.commit)) continue;
    const question = change.edit.prompt.trim().toLowerCase();
    if (asked.has(question)) continue;
    asked.add(question);
    earlier.push({
      prompt: change.edit.prompt,
      target: change.edit.target,
      rewordings: (change.tested?.tests ?? [])
        .filter((test) => test.kind === "follows")
        .map((test) => test.asked)
        .slice(0, MOST_EARLIER_WAYS),
    });
    if (earlier.length >= MOST_EARLIER) break;
  }
  return earlier;
}

/**
 * What was only looked at in a model, as counts, each to `MOST_COUNTED`: what it was asked
 * to say, its check-ups, and the fine-tunings that stand beside it as adapters.
 */
async function lookedAt(ctx: QueryCtx, model: Doc<"models">) {
  const counted = async (table: "looks" | "checkups") =>
    (
      await ctx.db
        .query(table)
        .withIndex("by_model", (q) => q.eq("model", model._id))
        .take(MOST_COUNTED)
    ).length;
  const trainings = await ctx.db
    .query("trainings")
    .withIndex("by_model", (q) => q.eq("model", model._id))
    .take(MOST_COUNTED);
  return {
    asked: await counted("looks"),
    checkups: await counted("checkups"),
    beside: trainings.filter((each) => each.state === "trained" && !each.merge).length,
  };
}

/** A model's whole history of kept changes, for the doctor's tools. */
export const historyFor = serverQuery({
  args: { person: v.string(), model: v.id("models") },
  handler: async (ctx, args): Promise<Audit> => {
    const model = await theirModel(ctx, args.person, args.model);
    return { ...(await auditOf(ctx, model)), looked: await lookedAt(ctx, model) };
  },
});
