// Taking a model away, or a person's whole account, once the person said yes to it.
//
// Both cannot be taken back, so both are requests, and the yes is taken where every yes
// is (requests.ts). That yes begins the removal here, in the same step: what is
// removed is marked as going, so that nothing reads it or writes to it from then on, its
// GPUs are ended, and the rest is taken away in batches by `sweep`, which goes on by
// itself until nothing is left. A batch stays well inside what one mutation may read and
// write.
//
// What is not Convex's is not taken away here. A model's files and its working copies lie
// in the engine's store, and a GPU's job runs on Hugging Face. At the yes both are written
// down, for the app to take care of as the person, within `CANCEL_WITHIN` (cleanUp.ts;
// apps/web/workflows/clean-up.ts): the jobs to cancel (engines.ts), and what the engine is
// to forget (`owedFor`, below). The person's facts are theirs, and not a model's: removing
// a model leaves them.
//
// Deleting an account also marks the person as leaving, at the yes (leaving.ts): from then
// on nothing of theirs is read or written for them, while their records are taken away.

import { v } from "convex/values";
import { components, internal } from "./_generated/api";
import type { Doc, Id, TableNames } from "./_generated/dataModel";
import { internalMutation, type MutationCtx, type QueryCtx } from "./_generated/server";
import { endAgentsOf } from "./agents";
import { serverMutationBeforeAgreeing, serverQueryBeforeAgreeing } from "./callers";
import { forgetCheckupsOf } from "./checkups";
import { CANCEL_WITHIN } from "./cleanUp";
import { cancelsLeft, endGpusOf, forgetGpusOf, forgetGpusOfPerson, type Job } from "./engines";
import { keepWhatIsOwed, oweBackOpenOf, oweBackOpenOfPerson } from "./payments";
import { engineIsAJob } from "./place";
import { letTheTrainingsPicturesGo } from "./trainings";

/** The most rows one batch takes away. Each row is read once and deleted once. */
const BATCH = 100;
/** How long the sweep waits, in that time, before it looks again. */
const LOOK_AGAIN = 30 * 1000;
/**
 * How long a person whose account was deleted stays marked as leaving once their sign-in
 * is gone: longer than a token issued before could still name them. Better Auth's Convex
 * plugin makes a token good for fifteen minutes (`jwtExpirationSeconds`, left as it is in
 * auth.ts), and this is an hour.
 */
export const MARK_OUTLIVES = 60 * 60 * 1000;
/** The most names one row of what is owed holds: what the engine forgets in one call. */
export const MOST_NAMES = 2000;
/** How long what is owed for a removed model waits for an engine to forget it. */
export const OWED_FOR = 30 * 24 * 60 * 60 * 1000;
// The most models that are looked at for sharing a model's files, and the most records
// read in all to find what is owed. Past either, names are kept: nothing that might still
// be in use is ever forgotten.
const MOST_SHARING = 100;
const MOST_READ = 1500;

/** Files a model is made of, by its name on the Hub and its exact revision. */
export type Files = { repo: string; revision: string };

/** What the app has still to do outside Convex after a yes that removed something. */
export type Leftovers = {
  // The GPUs' jobs to cancel on Hugging Face, as the person. What the engine is to forget
  // is written down beside them, and read with `owedFor`.
  cancel: Job[];
};

// The most commits of a model read for the revisions its pulls name.
const MOST_PULLS_READ = 200;

/**
 * The revisions of its repository a model's files may be at: the one it is at, and each
 * that a pull of its log came from or went to, so that reverting it finds them in the store.
 */
async function revisionsOf(ctx: MutationCtx, model: Doc<"models">): Promise<Set<string>> {
  const revisions = new Set([model.revision]);
  const commits = await ctx.db
    .query("commits")
    .withIndex("by_model", (q) => q.eq("model", model._id))
    .take(MOST_PULLS_READ);
  for (const commit of commits) {
    if (commit.pulled) {
      revisions.add(commit.pulled.from.revision);
      revisions.add(commit.pulled.to.revision);
    }
  }
  return revisions;
}

/** Whether any model, other than the ones named, that is not going is made of these files. */
async function usedElsewhere(
  ctx: MutationCtx,
  files: Files,
  but: ReadonlySet<Id<"models">>,
): Promise<boolean> {
  const models = await ctx.db
    .query("models")
    .withIndex("by_repo", (q) => q.eq("repo", files.repo).eq("revision", files.revision))
    .take(MOST_SHARING);
  if (models.some((model) => !but.has(model._id) && model.going === undefined)) return true;
  // A model of the same repository at another revision may be one pull away from these.
  const others = await ctx.db
    .query("models")
    .withIndex("by_repo", (q) => q.eq("repo", files.repo))
    .take(MOST_SHARING);
  for (const model of others) {
    if (but.has(model._id) || model.going !== undefined) continue;
    if ((await revisionsOf(ctx, model)).has(files.revision)) return true;
  }
  // Not every one was read: the files stay.
  return others.length >= MOST_SHARING;
}

async function freedOf(ctx: MutationCtx, models: Doc<"models">[]): Promise<Files[]> {
  const going = new Set(models.map((model) => model._id));
  const freed: Files[] = [];
  const looked = new Set<string>();
  for (const model of models) {
    // The revision it is at, and each a pull of its log came from or went to.
    for (const revision of await revisionsOf(ctx, model)) {
      const files = { repo: model.repo, revision };
      // A copy is made of the same files as the model it is a copy of: named once.
      const key = JSON.stringify([files.repo, files.revision]);
      if (looked.has(key)) continue;
      looked.add(key);
      if (!(await usedElsewhere(ctx, files, going))) freed.push(files);
    }
  }
  return freed;
}

/** What lies in the engine's store for a model, by the sha256 of each. */
type Names = { tensors: Set<string>; adapters: Set<string>; optimizers: Set<string> };

const noNames = (): Names => ({ tensors: new Set(), adapters: new Set(), optimizers: new Set() });

function addNames(into: Names, from: Names) {
  for (const kind of ["tensors", "adapters", "optimizers"] as const) {
    for (const name of from[kind]) into[kind].add(name);
  }
}

/**
 * Every name a model's records give to what lies in the engine's store for it: each
 * tensor a kept change made, what is staged on its table, and its trainings' adapters and
 * optimizer states. `whole` says whether all of it was read: reading stops where the
 * budget runs out.
 */
async function namesOf(
  ctx: QueryCtx,
  model: Doc<"models">,
  budget: { left: number },
): Promise<{ names: Names; whole: boolean }> {
  const names = noNames();
  for (const tensor of model.tensors ?? []) if (tensor.sha256) names.tensors.add(tensor.sha256);
  for (const tensor of model.table?.tensors ?? []) names.tensors.add(tensor.after);
  let whole = true;
  const room = Math.max(0, budget.left);
  const commits = await ctx.db
    .query("commits")
    .withIndex("by_model", (q) => q.eq("model", model._id))
    .take(room + 1);
  whole &&= commits.length <= room;
  budget.left -= Math.min(commits.length, room);
  for (const commit of commits.slice(0, room)) {
    for (const change of commit.changes) if (change.after !== null) names.tensors.add(change.after);
  }
  const left = Math.max(0, budget.left);
  const trainings = await ctx.db
    .query("trainings")
    .withIndex("by_model", (q) => q.eq("model", model._id))
    .take(left + 1);
  whole &&= trainings.length <= left;
  budget.left -= Math.min(trainings.length, left);
  for (const training of trainings.slice(0, left)) {
    if (training.adapter) names.adapters.add(training.adapter);
    if (training.optimizer) names.optimizers.add(training.optimizer);
  }
  return { names, whole };
}

/**
 * What the engine's store holds of models that are going and of no other model: the names
 * that are owed to be forgotten.
 *
 * Models share what lies in the store only where they are the same model at the same
 * revision. Where the engine is a job in the person's own account, the store is theirs
 * alone, and only their own models count. On one computer's own engine, the store is
 * everyone's, and everyone's do. Where not all of them could be read, every name of those
 * models is kept.
 */
async function owedOf(ctx: MutationCtx, going: Doc<"models">[]): Promise<Names> {
  const budget = { left: MOST_READ };
  const ids = new Set(going.map((model) => model._id));
  const theirs = new Map<Id<"models">, Names>();
  const owed = noNames();
  for (const model of going) {
    // What could not be read is not owed: it stays.
    const { names } = await namesOf(ctx, model, budget);
    theirs.set(model._id, names);
    addNames(owed, names);
  }
  const kept = noNames();
  const own = engineIsAJob();
  const looked = new Set<string>();
  for (const model of going) {
    const key = JSON.stringify([model.repo, model.revision, own ? model.person : ""]);
    if (looked.has(key)) continue;
    looked.add(key);
    const same = await ctx.db
      .query("models")
      .withIndex("by_repo", (q) => q.eq("repo", model.repo).eq("revision", model.revision))
      .take(MOST_SHARING);
    budget.left -= same.length;
    let sure = same.length < MOST_SHARING;
    for (const other of same) {
      if (!sure) break;
      if (ids.has(other._id) || other.going !== undefined) continue;
      if (own && other.person !== model.person) continue;
      const read = await namesOf(ctx, other, budget);
      addNames(kept, read.names);
      if (!read.whole) sure = false;
    }
    if (sure && budget.left >= 0) continue;
    // Not every model that might share them was read: what these models hold is kept.
    for (const each of going) {
      const names = theirs.get(each._id);
      const alike = each.repo === model.repo && each.revision === model.revision;
      if (names && alike && (!own || each.person === model.person)) addNames(kept, names);
    }
  }
  for (const kind of ["tensors", "adapters", "optimizers"] as const) {
    for (const name of kept[kind]) owed[kind].delete(name);
  }
  return owed;
}

/**
 * Writes down what the engine is to forget once the models named are gone, in rows of at
 * most `MOST_NAMES` names: the files nobody else's model is made of, and the names that
 * no model left still uses. With `all`, the whole of the person's storage goes: where the
 * engine is a job in their own account and their account is deleted.
 */
async function oweForgetting(
  ctx: MutationCtx,
  person: string,
  going: Doc<"models">[],
  all: boolean,
): Promise<void> {
  const at = Date.now();
  const models = going.map((model) => ({ repo: model.repo, revision: model.revision }));
  if (all) {
    await ctx.db.insert("forgettings", {
      person,
      models,
      originals: [],
      tensors: [],
      adapters: [],
      optimizers: [],
      all: true,
      at,
    });
    return;
  }
  const originals = await freedOf(ctx, going);
  const owed = await owedOf(ctx, going);
  const named: (["originals", Files] | ["tensors" | "adapters" | "optimizers", string])[] = [
    ...originals.map((files) => ["originals", files] as ["originals", Files]),
    ...[...owed.tensors].sort().map((name) => ["tensors", name] as ["tensors", string]),
    ...[...owed.adapters].sort().map((name) => ["adapters", name] as ["adapters", string]),
    ...[...owed.optimizers].sort().map((name) => ["optimizers", name] as ["optimizers", string]),
  ];
  for (let from = 0; from < named.length; from += MOST_NAMES) {
    const row = {
      person,
      models,
      originals: [] as Files[],
      tensors: [] as string[],
      adapters: [] as string[],
      optimizers: [] as string[],
      at,
    };
    for (const [kind, name] of named.slice(from, from + MOST_NAMES)) {
      if (kind === "originals") row.originals.push(name as Files);
      else row[kind].push(name as string);
    }
    await ctx.db.insert("forgettings", row);
  }
}

/** The rows of what the engine is still to forget for a person, at most so many. */
async function owedRows(ctx: QueryCtx, person: string, most: number) {
  return await ctx.db
    .query("forgettings")
    .withIndex("by_person", (q) => q.eq("person", person))
    .take(most);
}

/** Whether the app has still to have the engine forget something of the person's. */
async function owedLeft(ctx: QueryCtx, person: string): Promise<boolean> {
  const now = Date.now();
  return (await owedRows(ctx, person, 20)).some((row) => now - row.at <= OWED_FOR);
}

/**
 * Whether a model of the same name was brought in, where it shares the store, since a row
 * was written: then what the row names may be in use again, and none of it is forgotten.
 */
async function broughtAgain(ctx: QueryCtx, row: Doc<"forgettings">): Promise<boolean> {
  const own = engineIsAJob();
  for (const files of row.models) {
    const same = await ctx.db
      .query("models")
      .withIndex("by_repo", (q) => q.eq("repo", files.repo).eq("revision", files.revision))
      .take(MOST_SHARING);
    const again = same.some(
      (model) =>
        model.going === undefined &&
        model._creationTime > row.at &&
        (!own || model.person === row.person),
    );
    if (again || same.length >= MOST_SHARING) return true;
  }
  return false;
}

/**
 * What the engine is still to forget for a person, after a yes that removed a model of
 * theirs or their account: for the app, which has the engine forget it (lib/server/
 * forget.ts). Each row is at most `MOST_NAMES` names. A row whose model was brought in
 * again since is not named: it waits, and lapses.
 */
export const owedFor = serverQueryBeforeAgreeing({
  args: { person: v.string() },
  handler: async (ctx, args) => {
    const now = Date.now();
    const found = [];
    for (const row of await owedRows(ctx, args.person, 20)) {
      if (now - row.at > OWED_FOR) continue;
      if (row.all !== true && (await broughtAgain(ctx, row))) continue;
      found.push({
        id: row._id,
        originals: row.originals,
        tensors: row.tensors,
        adapters: row.adapters,
        optimizers: row.optimizers,
        all: row.all === true,
      });
    }
    return found;
  },
});

/**
 * Writes down that the engine forgot what some rows named: they are not named again. Said
 * twice, it changes nothing. Rows older than they may wait go with them.
 */
export const forgotten = serverMutationBeforeAgreeing({
  args: { person: v.string(), ids: v.array(v.id("forgettings")) },
  handler: async (ctx, args) => {
    const now = Date.now();
    const named = new Set(args.ids);
    const rows = await owedRows(ctx, args.person, 50);
    const done = rows.filter((row) => named.has(row._id) || now - row.at > OWED_FOR);
    await takeAway(ctx, [async () => done], done.length);
    return null;
  },
});

/** Takes back the questions that wait about a model, other than the one being answered. */
async function withdrawAbout(
  ctx: MutationCtx,
  model: Id<"models">,
  spare: Id<"requests">,
  why: string,
) {
  const about = await ctx.db
    .query("requests")
    .withIndex("by_model", (q) => q.eq("model", model))
    .take(BATCH);
  for (const request of about) {
    if (request._id !== spare && request.state === "waiting") {
      await ctx.db.patch(request._id, { state: "withdrawn", why });
    }
  }
}

/**
 * Begins to remove one model, under the person's yes. It is reached from where a yes is taken, alone.
 * The model is going from now on; its GPUs are ended; the questions that wait about it
 * are taken back; and `sweep` takes the rest away.
 */
export async function beginRemovingModel(
  ctx: MutationCtx,
  model: Doc<"models">,
  spare: Id<"requests">,
): Promise<Leftovers> {
  const now = Date.now();
  await ctx.db.patch(model._id, { going: now, work: undefined });
  const why = "The model was removed.";
  await withdrawAbout(ctx, model._id, spare, why);
  const cancel = await endGpusOf(ctx, { model: model._id }, why);
  // A paid change of it that is still open is delivered never: its price is owed back.
  await oweBackOpenOf(ctx, model);
  // What its working copies left in the engine's store, for the app to have forgotten.
  await oweForgetting(ctx, model.person, [model], false);
  await ctx.scheduler.runAfter(0, internal.removal.sweep, {
    person: model.person,
    model: model._id,
    since: now,
  });
  return { cancel };
}

/**
 * Begins to delete a person's account, under their yes. It is reached from where a yes is
 * taken, alone. Every model of theirs is going from now on; their GPUs are ended; the agents they
 * let in open nothing any more; the questions that wait for them are taken back; and
 * `sweep` takes every record of theirs away, their sign-in last.
 */
export async function beginDeletingAccount(
  ctx: MutationCtx,
  person: string,
  spare: Id<"requests">,
): Promise<Leftovers> {
  const now = Date.now();
  const why = "The account was deleted.";
  // From here on nothing of theirs is read or written for them (callers.ts, leaving.ts).
  await ctx.db.insert("leaving", { person, at: now });
  const models = await ctx.db
    .query("models")
    .withIndex("by_person", (q) => q.eq("person", person))
    .take(BATCH);
  for (const model of models) {
    if (model.going === undefined) await ctx.db.patch(model._id, { going: now, work: undefined });
  }
  const cancel = await endGpusOf(ctx, { person }, why);
  // A paid change of theirs that is still open is delivered never: its price is owed back.
  await oweBackOpenOfPerson(ctx, person);
  await endAgentsOf(ctx, person, BATCH * 2);
  const waiting = await ctx.db
    .query("requests")
    .withIndex("by_person_and_state", (q) => q.eq("person", person).eq("state", "waiting"))
    .take(BATCH);
  for (const request of waiting) {
    if (request._id !== spare) await ctx.db.patch(request._id, { state: "withdrawn", why });
  }
  // Where the engine is a job in their own account, their whole storage there goes.
  // Otherwise the engine is told what of theirs no model left still uses.
  await oweForgetting(ctx, person, models, engineIsAJob());
  await ctx.scheduler.runAfter(0, internal.removal.sweep, { person, since: now });
  return { cancel };
}

/** Rows of some table, at most so many, to be taken away. */
type Rows = (most: number) => Promise<{ _id: Id<TableNames> }[]>;

/** Takes away what each step finds, in turn, up to `most` rows. Answers with how many went. */
async function takeAway(ctx: MutationCtx, steps: Rows[], most: number): Promise<number> {
  let gone = 0;
  for (const step of steps) {
    if (gone >= most) break;
    for (const row of await step(most - gone)) {
      // The pictures a teaching of an image model made go with it from the file storage.
      const isTraining = ctx.db.normalizeId("trainings", row._id);
      const training = isTraining ? await ctx.db.get(isTraining) : null;
      if (training) await letTheTrainingsPicturesGo(ctx, training);
      await ctx.db.delete(row._id);
      gone++;
    }
  }
  return gone;
}

/**
 * Takes away up to `most` of a model's records, and the model itself once nothing else of
 * it is left. Answers with how many rows went, and whether the model is gone.
 */
async function clearModel(
  ctx: MutationCtx,
  model: Id<"models">,
  most: number,
): Promise<{ gone: number; done: boolean }> {
  const steps: Rows[] = [
    async (n) =>
      await ctx.db
        .query("cases")
        .withIndex("by_model", (q) => q.eq("model", model))
        .take(n),
    async (n) =>
      await ctx.db
        .query("lines")
        .withIndex("by_model", (q) => q.eq("model", model))
        .take(n),
    async (n) =>
      await ctx.db
        .query("looks")
        .withIndex("by_model", (q) => q.eq("model", model))
        .take(n),
    async (n) =>
      await ctx.db
        .query("plans")
        .withIndex("by_model", (q) => q.eq("model", model))
        .take(n),
    async (n) =>
      await ctx.db
        .query("trainings")
        .withIndex("by_model", (q) => q.eq("model", model))
        .take(n),
    async (n) =>
      await ctx.db
        .query("methods")
        .withIndex("by_model", (q) => q.eq("model", model))
        .take(n),
    async (n) =>
      await ctx.db
        .query("graphs")
        .withIndex("by_model", (q) => q.eq("model", model))
        .take(n),
    async (n) =>
      await ctx.db
        .query("insides")
        .withIndex("by_model", (q) => q.eq("model", model))
        .take(n),
    // What says it was posted goes too. The repository on Hugging Face is the person's own,
    // and stays: it is not LobotoRoboto's to take away.
    async (n) =>
      await ctx.db
        .query("publications")
        .withIndex("by_model", (q) => q.eq("model", model))
        .take(n),
    async (n) =>
      await ctx.db
        .query("commits")
        .withIndex("by_model", (q) => q.eq("model", model))
        .take(n),
    // What a copy began with goes with it.
    async (n) =>
      await ctx.db
        .query("copies")
        .withIndex("by_model", (q) => q.eq("model", model))
        .take(n),
    // The names given to points of its log go with it.
    async (n) =>
      await ctx.db
        .query("tags")
        .withIndex("by_model", (q) => q.eq("model", model))
        .take(n),
    // And the change reports its person's agent shared: their links open nothing from then.
    async (n) =>
      await ctx.db
        .query("reports")
        .withIndex("by_model", (q) => q.eq("model", model))
        .take(n),
    async (n) =>
      await ctx.db
        .query("requests")
        .withIndex("by_model", (q) => q.eq("model", model))
        .take(n),
  ];
  let gone = await takeAway(ctx, steps, most);
  if (gone >= most) return { gone, done: false };
  // A check-up goes with what it was told of the safety sample, which checkups.ts alone
  // reaches. Each is counted as two rows. Where as many went as were asked for, more may
  // be left.
  const asked = Math.floor((most - gone) / 2);
  const forgotten = asked > 0 ? await forgetCheckupsOf(ctx, model, asked) : 0;
  gone += 2 * forgotten;
  if (asked === 0 || forgotten === asked) return { gone, done: false };
  gone += await forgetGpusOf(ctx, model, most - gone);
  if (gone >= most) return { gone, done: false };
  // Nothing else of it is left: the model itself goes last.
  if (await ctx.db.get(model)) {
    await ctx.db.delete(model);
    gone++;
  }
  return { gone, done: true };
}

/**
 * Takes away up to `most` of a person's records, every model of theirs first. Answers
 * with how many went, and whether nothing of theirs is left but their sign-in and the
 * jobs the app has still to cancel.
 */
async function clearPerson(
  ctx: MutationCtx,
  person: string,
  most: number,
): Promise<{ gone: number; done: boolean }> {
  let gone = 0;
  for (;;) {
    const [model] = await ctx.db
      .query("models")
      .withIndex("by_person", (q) => q.eq("person", person))
      .take(1);
    if (!model) break;
    // A model brought in since the yes is going too.
    if (model.going === undefined) await ctx.db.patch(model._id, { going: Date.now() });
    const cleared = await clearModel(ctx, model._id, most - gone);
    gone += cleared.gone;
    if (!cleared.done || gone >= most) return { gone, done: false };
  }
  gone += await takeAway(
    ctx,
    [
      async (n) =>
        await ctx.db
          .query("facts")
          .withIndex("by_person", (q) => q.eq("person", person))
          .take(n),
      async (n) =>
        await ctx.db
          .query("requests")
          .withIndex("by_person_and_state", (q) => q.eq("person", person))
          .take(n),
      async (n) =>
        await ctx.db
          .query("cases")
          .withIndex("by_person", (q) => q.eq("person", person))
          .take(n),
      async (n) =>
        await ctx.db
          .query("agentGrants")
          .withIndex("by_person", (q) => q.eq("person", person))
          .take(n),
      async (n) =>
        await ctx.db
          .query("agentCodes")
          .withIndex("by_person", (q) => q.eq("person", person))
          .take(n),
      async (n) =>
        await ctx.db
          .query("agentSpent")
          .withIndex("by_person", (q) => q.eq("person", person))
          .take(n),
      // A subscription, from before 2026-12-07 (schema.ts).
      async (n) =>
        await ctx.db
          .query("subscriptions")
          .withIndex("by_person", (q) => q.eq("person", person))
          .take(n),
      // What they paid for changes, what was given back, the payment service's reports of it,
      // and what their changes' work spent in tokens. The payment service keeps its own record.
      // A price owed back and not given back yet is kept apart first, as only what giving it
      // back takes (payments.ts, `keepWhatIsOwed`), until it is given back.
      async (n) => {
        const rows = await ctx.db
          .query("payments")
          .withIndex("by_person", (q) => q.eq("person", person))
          .take(n);
        for (const row of rows) await keepWhatIsOwed(ctx, row);
        return rows;
      },
      async (n) =>
        await ctx.db
          .query("paymentEvents")
          .withIndex("by_person", (q) => q.eq("person", person))
          .take(n),
      async (n) =>
        await ctx.db
          .query("tokenSpend")
          .withIndex("by_person", (q) => q.eq("person", person))
          .take(n),
      // Which version of the rules of use they agreed to, and when.
      async (n) =>
        await ctx.db
          .query("agreements")
          .withIndex("by_person", (q) => q.eq("person", person))
          .take(n),
    ],
    most - gone,
  );
  if (gone < most) gone += await forgetGpusOfPerson(ctx, person, most - gone, false);
  return { gone, done: gone < most };
}

/** Takes away one batch of a person's sign-in. Answers with whether any of it was left. */
async function clearSignIn(ctx: MutationCtx, person: string): Promise<boolean> {
  const page = { cursor: null, numItems: BATCH };
  const where = [{ field: "userId" as const, operator: "eq" as const, value: person }];
  let left = 0;
  for (const model of ["session", "account", "twoFactor"] as const) {
    const { count } = await ctx.runMutation(components.betterAuth.adapter.deleteMany, {
      input: { model, where },
      paginationOpts: page,
    });
    left += count;
  }
  const user = await ctx.runMutation(components.betterAuth.adapter.deleteOne, {
    input: { model: "user", where: [{ field: "_id", operator: "eq", value: person }] },
  });
  return left > 0 || (user !== null && user !== undefined);
}

/**
 * Takes away one batch of what a yes removed, and goes on by itself until nothing is
 * left. It is scheduled only where that yes is taken (`beginRemovingModel`,
 * `beginDeletingAccount`), and by itself.
 *
 * For an account, the person's sign-in goes last: once every other record of theirs is
 * gone, and once the app has cancelled the GPUs' jobs it was told to cancel and had the
 * engine forget what it was told to, which it does as the person, or after
 * `CANCEL_WITHIN` all the same. The mark that they are leaving goes after that, last of
 * all, once no token of theirs can still be good (`MARK_OUTLIVES`).
 */
export const sweep = internalMutation({
  args: {
    person: v.string(),
    model: v.optional(v.id("models")),
    since: v.number(),
    // The last look, once the sign-in is gone: only the mark is left.
    last: v.optional(v.boolean()),
  },
  returns: v.null(),
  handler: async (ctx, args): Promise<null> => {
    const again = async (after: number, last = args.last === true): Promise<null> => {
      await ctx.scheduler.runAfter(after, internal.removal.sweep, {
        ...args,
        ...(last ? { last } : {}),
      });
      return null;
    };
    if (args.model !== undefined) {
      const model = await ctx.db.get(args.model);
      // Only a model that is going, and the person's, is taken away here.
      if (!model || model.person !== args.person || model.going === undefined) return null;
      const { done } = await clearModel(ctx, model._id, BATCH);
      return done ? null : await again(0);
    }
    const { done } = await clearPerson(ctx, args.person, BATCH);
    if (!done) return await again(0);
    const waits = (await cancelsLeft(ctx, args.person)) || (await owedLeft(ctx, args.person));
    if (waits && Date.now() - args.since < CANCEL_WITHIN) return await again(LOOK_AGAIN);
    if ((await forgetGpusOfPerson(ctx, args.person, BATCH, true)) > 0) return await again(0);
    // What was still owed goes with the account's last sweep.
    const owed = async (n: number) => await owedRows(ctx, args.person, n);
    if ((await takeAway(ctx, [owed], BATCH)) > 0) return await again(0);
    if (await clearSignIn(ctx, args.person)) return await again(0);
    if (args.last !== true) return await again(MARK_OUTLIVES, true);
    const mark = async (n: number) =>
      await ctx.db
        .query("leaving")
        .withIndex("by_person", (q) => q.eq("person", args.person))
        .take(n);
    await takeAway(ctx, [mark], BATCH);
    return null;
  },
});
