// The GPUs that run the engine: one for a person's work on one model, as a job on
// Hugging Face in that person's own account.
//
// A GPU costs the person money by the minute. So when one starts, which one, and how
// many, is a rule, and the rule is here (docs/design.md, "The GPU", the owner's choice of
// 2026-11-25). The smallest that fits the model. By itself only up to a price: above it,
// the person is asked. At most two at once for one person. An idle one ends itself.
//
// The app asks, Convex decides, and the app starts what Convex said. Convex also holds
// the key that was made for a job: the engine answers nobody without it, and it is
// handed to the server's side only (tests/rules.test.ts).
//
// A person sees their GPUs and allows one above the price: that press is the person's
// alone, in the window. A GPU is stopped through the app, which cancels its job on
// Hugging Face first (app/api/gpu/stop), at the person's word in the window or in their
// agent. Their agent can never allow.
//
// No record of a GPU is ended without its job being cancelled, or written down to be
// (`end`): a job that may still run is never forgotten, and it counts toward the two at
// once until it is cancelled or could no longer be running.

import { ConvexError, v } from "convex/values";
import type { Doc, Id } from "./_generated/dataModel";
import type { MutationCtx, QueryCtx } from "./_generated/server";
import {
  personMutation,
  personQuery,
  serverMutation,
  serverMutationBeforeAgreeing,
  serverQuery,
  serverQueryBeforeAgreeing,
} from "./callers";
import { refuseLeaving } from "./leaving";
import { stopLooking } from "./models";
import { ENDED_WAITS, mayWorkOn } from "./subscriptions";
import { stopWorking } from "./table";
import { cleaned } from "./words";

/** A GPU up to this price starts by itself, in cents an hour. Above it the person is asked. */
export const BY_ITSELF_UP_TO = 100;
/** The most GPUs that run at once for one person. */
export const MOST_AT_ONCE = 2;
/** After this long without work an engine ends itself, in seconds. */
export const IDLE_FOR = 5 * 60;
/**
 * The longest a job runs, in seconds, whatever it does: an engine that never came to
 * rest, through a fault of its own, still ends.
 */
export const AT_MOST_FOR = 6 * 60 * 60;
// A claim that no job followed is taken to be gone after this long: whoever was told to
// start it is no longer there.
const A_CLAIM_LASTS = 2 * 60 * 1000;
/** How long a person's press for a GPU above the price holds, in milliseconds. */
export const AN_ALLOWANCE_LASTS = 15 * 60 * 1000;

const GB = 1024 ** 3;
const FLAVOR = /^[a-z0-9][a-z0-9-]{0,39}$/;
const NAMESPACE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$/;
const JOB = /^[0-9a-f]{12,64}$/;

/** One machine Hugging Face offers for jobs, as the app read it from Hugging Face. */
export const machine = v.object({
  // Hugging Face's own name for it, such as "t4-small".
  flavor: v.string(),
  // What a person reads, such as "Nvidia T4".
  machine: v.string(),
  // The memory of its one GPU, and of the machine itself, in bytes.
  memory: v.number(),
  ram: v.number(),
  // What it costs an hour, in cents.
  cents: v.number(),
});
type Machine = typeof machine.type;

/**
 * How much room work on a model takes, in bytes: on the GPU, and in the machine's own
 * memory while the model is opened. An estimate, made to err on the side of room.
 *
 * The engine computes in 32 bits whatever a model is stored in, so its weights take four
 * bytes a parameter. Work on it (a trace, a search, a training) takes room beside them:
 * half as much again, and two gigabytes.
 */
export function roomFor(model: { parameters: number | null; size: number }): {
  memory: number;
  ram: number;
} {
  // A model that does not say how many parameters it has is taken to be stored in 16 bits.
  const parameters = model.parameters ?? model.size / 2;
  const weights = parameters * 4;
  return { memory: weights * 1.5 + 2 * GB, ram: weights + 2 * GB };
}

/** The cheapest machine with room for a model, or nothing where none has. */
export function smallestThatFits(
  model: { parameters: number | null; size: number },
  machines: Machine[],
): Machine | null {
  const room = roomFor(model);
  const fitting = machines
    .filter((each) => each.memory >= room.memory && each.ram >= room.ram)
    // The cheapest. Among equals the smaller one, and then by name, so that the same
    // list always gives the same machine.
    .sort((a, b) => a.cents - b.cents || a.memory - b.memory || (a.flavor < b.flavor ? -1 : 1));
  return fitting[0] ?? null;
}

/** A price as a person reads it: "$0.40 an hour". */
export function priceOf(cents: number): string {
  return `$${(cents / 100).toFixed(2)} an hour`;
}

function base64url(bytes: Uint8Array): string {
  let text = "";
  for (const byte of bytes) text += String.fromCharCode(byte);
  return btoa(text).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

const LIVE = ["claimed", "starting", "running"] as const;

/** A person's engines that are on their way or running, for one model or for all. */
async function live(
  ctx: QueryCtx,
  of: { model: Id<"models"> } | { person: string },
): Promise<Doc<"engines">[]> {
  const found: Doc<"engines">[] = [];
  for (const state of LIVE) {
    const some =
      "model" in of
        ? await ctx.db
            .query("engines")
            .withIndex("by_model", (q) => q.eq("model", of.model).eq("state", state))
            .take(10)
        : await ctx.db
            .query("engines")
            .withIndex("by_person", (q) => q.eq("person", of.person).eq("state", state))
            .take(10);
    found.push(...some);
  }
  return found;
}

/** Whether a claim was never followed by a job, and is too old to be followed by one. */
function lapsed(engine: Doc<"engines">, now: number): boolean {
  return engine.state === "claimed" && now - engine.claimedAt > A_CLAIM_LASTS;
}

/** What the server's side is told of an engine: where it is, and the key that opens it. */
function forTheServer(engine: Doc<"engines">) {
  return {
    id: engine._id,
    state: engine.state as "claimed" | "starting" | "running",
    flavor: engine.flavor,
    machine: engine.machine,
    price: priceOf(engine.cents),
    key: engine.key,
    namespace: engine.namespace ?? null,
    job: engine.job ?? null,
    // What the app sets a job to: when an idle engine ends itself, and when any does.
    idleFor: IDLE_FOR,
    atMostFor: AT_MOST_FOR,
  };
}

/** A person's model, or a refusal. Nobody starts a GPU for a model that is not theirs. */
async function theirModel(
  ctx: QueryCtx,
  person: string,
  model: Id<"models">,
): Promise<Doc<"models">> {
  const found = await ctx.db.get(model);
  // A model that is going gets no GPU: its records are being taken away (removal.ts).
  if (!found || found.person !== person || found.going !== undefined) {
    throw new ConvexError("That model is not here.");
  }
  return found;
}

/** A person's engine, or a refusal. Nobody is handed an engine that is not theirs. */
async function theirEngine(
  ctx: QueryCtx,
  person: string,
  engine: Id<"engines">,
): Promise<Doc<"engines">> {
  const found = await ctx.db.get(engine);
  if (!found || found.person !== person) throw new ConvexError("That GPU is not here.");
  return found;
}

/** An engine as a person and their agent are told of it. Never its key. */
function shown(engine: Doc<"engines">) {
  return {
    engine: engine._id,
    state: engine.state === "running" ? ("running" as const) : ("starting" as const),
    machine: engine.machine,
    price: priceOf(engine.cents),
    cents: engine.cents,
    // When it was asked for, in milliseconds.
    since: engine.claimedAt,
  };
}

/**
 * The GPU that runs for a model, or is on its way, as a person's agent is told of it:
 * how it stands, which machine it is, what it costs, and since when. Never its key.
 */
export const shownFor = serverQuery({
  args: { person: v.string(), model: v.id("models") },
  handler: async (ctx, args) => {
    await theirModel(ctx, args.person, args.model);
    const now = Date.now();
    const engine = (await live(ctx, { model: args.model })).find((each) => !lapsed(each, now));
    if (!engine) return null;
    const { engine: id, state, machine, price, since } = shown(engine);
    return { engine: id, state, machine, price, since };
  },
});

/**
 * The person's GPUs that run or are on their way, for the window: for which model, which
 * machine, what it costs, and since when. Nothing that opens one.
 */
export const mine = personQuery({
  args: {},
  handler: async (ctx) => {
    const now = Date.now();
    const engines = (await live(ctx, { person: ctx.person.id }))
      .filter((each) => !lapsed(each, now))
      .sort((a, b) => a.claimedAt - b.claimedAt)
      .slice(0, MOST_AT_ONCE);
    const found = [];
    for (const engine of engines) {
      const model = await ctx.db.get(engine.model);
      if (!model || model.person !== ctx.person.id || model.going !== undefined) continue;
      const { engine: id, state, machine, price, cents, since } = shown(engine);
      found.push({
        engine: id,
        model: model._id,
        repo: model.repo,
        state,
        machine,
        price,
        cents,
        since,
      });
    }
    return found;
  },
});

/** A machine and its price, as a press is for them. */
type Priced = { flavor: string; cents: number };

/** Whether a press is unused and in time, for whatever machine. */
function unused(allowance: Doc<"gpuAllowances">, now: number): boolean {
  return allowance.usedAt === undefined && now - allowance.allowedAt <= AN_ALLOWANCE_LASTS;
}

/** Whether a press is still good: unused, in time, for this machine at this price. */
function holds(allowance: Doc<"gpuAllowances">, machine: Priced, now: number): boolean {
  return (
    unused(allowance, now) &&
    allowance.flavor === machine.flavor &&
    allowance.cents === machine.cents
  );
}

/** A person's newest presses for a model, at most so many. */
async function pressesFor(ctx: QueryCtx, person: string, model: Id<"models">) {
  const newest = await ctx.db
    .query("gpuAllowances")
    .withIndex("by_model", (q) => q.eq("model", model))
    .order("desc")
    .take(10);
  return newest.filter((each) => each.person === person);
}

/**
 * The newest press of a person's for a model that still holds for this machine at this
 * price, or nothing.
 */
async function allowanceFor(
  ctx: QueryCtx,
  person: string,
  model: Id<"models">,
  machine: Priced,
  now: number,
): Promise<Doc<"gpuAllowances"> | null> {
  const presses = await pressesFor(ctx, person, model);
  return presses.find((each) => each.person === person && holds(each, machine, now)) ?? null;
}

/** What the records last found that a model needs, above the price, or nothing. */
async function askOf(
  ctx: QueryCtx,
  person: string,
  model: Id<"models">,
): Promise<Doc<"gpuAsks"> | null> {
  const ask = await ctx.db
    .query("gpuAsks")
    .withIndex("by_model", (q) => q.eq("model", model))
    .first();
  return ask && ask.person === person ? ask : null;
}

/**
 * The GPU a model needs where it costs more than one that starts by itself, and whether
 * the person has allowed it. Nothing, where no work on it has asked for such a GPU.
 */
async function needOf(ctx: QueryCtx, person: string, model: Id<"models">) {
  await theirModel(ctx, person, model);
  const ask = await askOf(ctx, person, model);
  if (!ask) return null;
  const allowed = (await allowanceFor(ctx, person, model, ask, Date.now())) !== null;
  return { machine: ask.machine, price: priceOf(ask.cents), cents: ask.cents, allowed };
}

/** The GPU a model needs above the price, for the window: what the person may allow. */
export const needs = personQuery({
  args: { model: v.id("models") },
  handler: async (ctx, args) => await needOf(ctx, ctx.person.id, args.model),
});

/**
 * The person's press in the window: for this one model, the GPU they were shown, at
 * exactly its price. It is used once, by the next start for the model, and lapses after
 * fifteen minutes. A price that has changed since is refused: the press is for what was
 * shown. A second press while the first still holds does nothing more: one press, one GPU.
 */
export const allow = personMutation({
  args: { model: v.id("models"), cents: v.number() },
  handler: async (ctx, args) => {
    const person = ctx.person.id;
    await theirModel(ctx, person, args.model);
    const ask = await askOf(ctx, person, args.model);
    if (!ask) throw new ConvexError("This model does not need a larger GPU.");
    if (!Number.isSafeInteger(args.cents) || args.cents !== ask.cents) {
      throw new ConvexError(
        `The price is not the one shown: the GPU this model needs is now ${ask.machine}, ` +
          `${priceOf(ask.cents)}. Look again, then press again.`,
      );
    }
    const now = Date.now();
    const holding = await allowanceFor(ctx, person, args.model, ask, now);
    if (holding) {
      return {
        machine: ask.machine,
        price: priceOf(ask.cents),
        until: holding.allowedAt + AN_ALLOWANCE_LASTS,
      };
    }
    await ctx.db.insert("gpuAllowances", {
      person,
      model: args.model,
      flavor: ask.flavor,
      cents: ask.cents,
      allowedAt: now,
    });
    return { machine: ask.machine, price: priceOf(ask.cents), until: now + AN_ALLOWANCE_LASTS };
  },
});

/** The engine that runs for a model, or is on its way, for the server's side. */
export const forModel = serverQuery({
  args: { person: v.string(), model: v.id("models") },
  handler: async (ctx, args) => {
    await refuseWaiting(ctx, await theirModel(ctx, args.person, args.model));
    const now = Date.now();
    const engine = (await live(ctx, { model: args.model })).find((each) => !lapsed(each, now));
    return engine ? forTheServer(engine) : null;
  },
});

/**
 * Refuses an engine for a model that waits for the person to subscribe again. What was
 * begun before still ends: the fetching of a model, and a posting of it.
 */
async function refuseWaiting(ctx: QueryCtx, model: Doc<"models">): Promise<void> {
  if (model.state === "fetching") return;
  if (await mayWorkOn(ctx, model.person, model._id)) return;
  const [posting] = await ctx.db
    .query("publications")
    .withIndex("by_model", (q) => q.eq("model", model._id))
    .order("desc")
    .take(1);
  if (posting?.state === "posting") return;
  throw new ConvexError(ENDED_WAITS);
}

/** A job on Hugging Face, by the account it runs in and its own name. */
export type Job = { job: string; namespace: string };

/**
 * Ends the record of a GPU: the one place one is ended. Where it has a job on Hugging
 * Face that its caller did not cancel, nor found gone, that job is written down for the
 * app to cancel (`cancelsFor`), and the answer names it. So no way of ending a record
 * forgets a job that may still run on the person's money.
 */
async function end(
  ctx: MutationCtx,
  engine: Doc<"engines">,
  why: string,
  job: "cancelled" | "may run",
): Promise<Job | null> {
  if (engine.state === "ended") return null;
  const now = Date.now();
  await ctx.db.patch(engine._id, { state: "ended", endedAt: now, why: cleaned(why, 200) });
  if (job === "cancelled" || engine.job === undefined || engine.namespace === undefined) {
    return null;
  }
  const left = { job: engine.job, namespace: engine.namespace };
  await ctx.db.insert("gpuCancels", { person: engine.person, ...left, at: now });
  return left;
}

/**
 * Ends every GPU of a model, or of a person, that runs or is on its way, where a yes
 * removed the model or the account. Each one that has a job on Hugging Face is written
 * down for the app to cancel there (`cancelsFor`), and the answer names those jobs. It is
 * reached only from removal.ts, under that yes.
 */
export async function endGpusOf(
  ctx: MutationCtx,
  of: { model: Id<"models"> } | { person: string },
  why: string,
): Promise<Job[]> {
  const jobs: Job[] = [];
  for (const engine of await live(ctx, of)) {
    const left = await end(ctx, engine, why, "may run");
    if (left) jobs.push(left);
  }
  return jobs;
}

/**
 * Takes away up to `most` of the records of a model's GPUs: the GPUs themselves, what the
 * model was found to need, and the person's presses for it. Answers with how many went.
 * It is reached only from removal.ts, once the GPUs were ended.
 */
export async function forgetGpusOf(
  ctx: MutationCtx,
  model: Id<"models">,
  most: number,
): Promise<number> {
  let gone = 0;
  const engines = await ctx.db
    .query("engines")
    .withIndex("by_model", (q) => q.eq("model", model))
    .take(most);
  const asks = await ctx.db
    .query("gpuAsks")
    .withIndex("by_model", (q) => q.eq("model", model))
    .take(Math.max(0, most - engines.length));
  const presses = await ctx.db
    .query("gpuAllowances")
    .withIndex("by_model", (q) => q.eq("model", model))
    .take(Math.max(0, most - engines.length - asks.length));
  // A record that is still live is ended first, so that its job is cancelled.
  for (const engine of engines) await end(ctx, engine, "The model was removed.", "may run");
  for (const each of [...engines, ...asks, ...presses]) {
    await ctx.db.delete(each._id);
    gone++;
  }
  return gone;
}

/**
 * Takes away up to `most` of a person's records of GPUs that are left once their models
 * are gone, and, with `cancels`, the jobs still to cancel. Answers with how many went.
 * It is reached only from removal.ts, where the person's account is deleted.
 */
export async function forgetGpusOfPerson(
  ctx: MutationCtx,
  person: string,
  most: number,
  cancels: boolean,
): Promise<number> {
  const engines = await ctx.db
    .query("engines")
    .withIndex("by_person", (q) => q.eq("person", person))
    .take(most);
  const left = cancels
    ? await ctx.db
        .query("gpuCancels")
        .withIndex("by_person", (q) => q.eq("person", person))
        .take(Math.max(0, most - engines.length))
    : [];
  // A record that is still live is ended first, so that its job is cancelled.
  for (const engine of engines) await end(ctx, engine, "The account was deleted.", "may run");
  for (const each of [...engines, ...left]) await ctx.db.delete(each._id);
  return engines.length + left.length;
}

/** The jobs on Hugging Face that a person's records still ask the app to cancel. */
async function cancelsOf(ctx: QueryCtx, person: string) {
  return await ctx.db
    .query("gpuCancels")
    .withIndex("by_person", (q) => q.eq("person", person))
    .take(MOST_AT_ONCE * 20);
}

/** Whether a job whose cancel is owed could still be running. */
function mayRun(cancel: Doc<"gpuCancels">, now: number): boolean {
  return now - cancel.at <= AT_MOST_FOR * 1000;
}

/** Whether the app has still to cancel a job of the person's on Hugging Face. */
export async function cancelsLeft(ctx: QueryCtx, person: string): Promise<boolean> {
  const now = Date.now();
  return (await cancelsOf(ctx, person)).some((each) => mayRun(each, now));
}

/**
 * The jobs on Hugging Face that the app has still to cancel for a person, after a yes
 * that removed a model or their account. A job older than the longest any job runs has
 * ended by itself, and is not named.
 */
export const cancelsFor = serverQueryBeforeAgreeing({
  args: { person: v.string() },
  handler: async (ctx, args) => {
    const now = Date.now();
    return (await cancelsOf(ctx, args.person))
      .filter((each) => mayRun(each, now))
      .map((each) => ({ id: each._id, job: each.job, namespace: each.namespace }));
  },
});

/**
 * Writes down that the app cancelled a job, or found it gone: it is not named again. Said
 * twice, it changes nothing. Jobs too old to be running are taken away with it.
 */
export const cancelledFor = serverMutationBeforeAgreeing({
  args: { person: v.string(), cancel: v.id("gpuCancels") },
  handler: async (ctx, args) => {
    const now = Date.now();
    for (const each of await cancelsOf(ctx, args.person)) {
      if (each._id === args.cancel || !mayRun(each, now)) {
        await ctx.db.delete(each._id);
      }
    }
    return null;
  },
});

/**
 * Writes down a job the app started and could not cancel, where the records no longer
 * waited for it (lib/server/gpu.ts): the next `cancelLeftJobs` tries again, and until
 * then it counts as running.
 */
export const oweCancel = serverMutationBeforeAgreeing({
  args: { person: v.string(), engine: v.id("engines"), namespace: v.string(), job: v.string() },
  handler: async (ctx, args) => {
    await theirEngine(ctx, args.person, args.engine);
    if (!NAMESPACE.test(args.namespace) || !JOB.test(args.job)) {
      throw new ConvexError("That is not a job on Hugging Face.");
    }
    const owed = await cancelsOf(ctx, args.person);
    if (owed.some((each) => each.job === args.job && each.namespace === args.namespace)) {
      return null;
    }
    await ctx.db.insert("gpuCancels", {
      person: args.person,
      namespace: args.namespace,
      job: args.job,
      at: Date.now(),
    });
    return null;
  },
});

/**
 * The engines of a person's that answer right now, for the server's side: where the app
 * can reach the person's storage without starting a GPU (lib/server/forget.ts).
 */
export const answeringFor = serverQueryBeforeAgreeing({
  args: { person: v.string() },
  handler: async (ctx, args) => {
    const running = await ctx.db
      .query("engines")
      .withIndex("by_person", (q) => q.eq("person", args.person).eq("state", "running"))
      .take(MOST_AT_ONCE * 2);
    return running
      .filter((each) => each.job !== undefined && each.namespace !== undefined)
      .map(forTheServer);
  },
});

/**
 * Asks for the engine of a model. One that runs, or is on its way, is handed back. Where
 * there is none, Convex decides whether one may start by itself and which machine it is,
 * and tells this one caller to start it: of two who ask in the same breath, one is told.
 *
 * `machines` is what Hugging Face offers right now, as the app read it there.
 */
export const claim = serverMutation({
  args: { person: v.string(), model: v.id("models"), machines: v.array(machine) },
  handler: async (ctx, args) => {
    // Nothing is started for a person whose account is being deleted.
    await refuseLeaving(ctx, args.person);
    const model = await theirModel(ctx, args.person, args.model);
    if (model.state === "failed") throw new ConvexError(`The model is not ready: ${model.line}`);
    // No GPU for a model that waits for the person to subscribe again.
    await refuseWaiting(ctx, model);
    const now = Date.now();

    // A claim that nobody followed up is over. It had no job to cancel.
    for (const each of await live(ctx, { person: args.person })) {
      if (lapsed(each, now)) await end(ctx, each, "It was never started.", "may run");
    }
    const there = (await live(ctx, { model: model._id }))[0];
    if (there) return { is: "there" as const, engine: forTheServer(there) };

    // A job whose cancel is still owed may still run on the person's money: it counts, for
    // as long as it could. One older than that has ended by itself, and is dropped.
    let owed = 0;
    for (const each of await cancelsOf(ctx, args.person)) {
      if (mayRun(each, now)) owed++;
      else await ctx.db.delete(each._id);
    }
    if ((await live(ctx, { person: args.person })).length + owed >= MOST_AT_ONCE) {
      throw new ConvexError(
        `${MOST_AT_ONCE} GPUs run for you already. One has to stop first: it does by ` +
          "itself after five idle minutes.",
      );
    }

    for (const each of args.machines) {
      const sound =
        FLAVOR.test(each.flavor) &&
        Number.isSafeInteger(each.memory) &&
        each.memory > 0 &&
        Number.isSafeInteger(each.ram) &&
        each.ram > 0 &&
        Number.isSafeInteger(each.cents) &&
        each.cents > 0;
      if (!sound) throw new ConvexError("That is not a list of Hugging Face's machines.");
    }
    const chosen = smallestThatFits(model, args.machines);
    if (!chosen) {
      throw new ConvexError("No single GPU on Hugging Face has room for this model.");
    }
    // What Hugging Face calls a machine is text from outside: made plain, and cut.
    const named = cleaned(chosen.machine, 60) || chosen.flavor;
    const asked = await askOf(ctx, args.person, model._id);
    if (chosen.cents > BY_ITSELF_UP_TO) {
      const allowance = await allowanceFor(ctx, args.person, model._id, chosen, now);
      if (!allowance) {
        // Nothing is started: the person is asked first. What they are asked for is
        // written down, for the window to show and for their press to be held to.
        const ask = { flavor: chosen.flavor, machine: named, cents: chosen.cents, askedAt: now };
        if (asked) await ctx.db.patch(asked._id, ask);
        else await ctx.db.insert("gpuAsks", { person: args.person, model: model._id, ...ask });
        return { is: "asks" as const, machine: named, price: priceOf(chosen.cents) };
      }
      // The person's press, used for this one start, with any other of theirs for the
      // model that has not lapsed: one press, one GPU.
      for (const press of await pressesFor(ctx, args.person, model._id)) {
        if (unused(press, now)) await ctx.db.patch(press._id, { usedAt: now });
      }
    }
    // What was asked is answered: by the press, or by a GPU that starts by itself.
    if (asked) await ctx.db.delete(asked._id);
    const id = await ctx.db.insert("engines", {
      person: args.person,
      model: model._id,
      state: "claimed",
      flavor: chosen.flavor,
      machine: named,
      cents: chosen.cents,
      key: base64url(crypto.getRandomValues(new Uint8Array(32))),
      claimedAt: now,
    });
    const engine = await ctx.db.get(id);
    if (!engine) throw new ConvexError("The GPU could not be written down.");
    return { is: "start" as const, engine: forTheServer(engine) };
  },
});

/**
 * Writes down that the job exists, and says so beside the model, with the machine and
 * its price: a person is told what was started for them, and what it costs.
 */
export const started = serverMutationBeforeAgreeing({
  args: { person: v.string(), engine: v.id("engines"), namespace: v.string(), job: v.string() },
  handler: async (ctx, args) => {
    const engine = await theirEngine(ctx, args.person, args.engine);
    if (!NAMESPACE.test(args.namespace) || !JOB.test(args.job)) {
      throw new ConvexError("That is not a job on Hugging Face.");
    }
    // Said a second time, as after a restart, it changes nothing.
    if (engine.job === args.job && engine.state !== "ended") return null;
    if (engine.state !== "claimed") {
      throw new ConvexError("This GPU was not waiting to be started.");
    }
    await ctx.db.patch(engine._id, {
      state: "starting",
      namespace: args.namespace,
      job: args.job,
    });
    const told = `${engine.machine}, ${priceOf(engine.cents)}`;
    const model = await ctx.db.get(engine.model);
    if (model?.state === "fetching") {
      await ctx.db.patch(model._id, { line: `Starting a GPU: ${told}` });
    } else if (model) {
      await ctx.db.insert("lines", {
        person: args.person,
        model: model._id,
        by: "job",
        text:
          `A GPU is starting for this model: ${told}. Hugging Face bills it to you by ` +
          "the minute, and it stops by itself after five idle minutes.",
      });
    }
    return null;
  },
});

/** Writes down that the engine answered: from now on it runs. */
export const answered = serverMutation({
  args: { person: v.string(), engine: v.id("engines") },
  handler: async (ctx, args) => {
    const engine = await theirEngine(ctx, args.person, args.engine);
    if (engine.state === "starting") await ctx.db.patch(engine._id, { state: "running" });
    return null;
  },
});

/**
 * Stops a person's GPU at their word: it is written down as ended, and the work it was
 * doing is stopped with it, so that no job of LobotoRoboto's starts another for it.
 * Nothing staged is touched, and the model is left as it was. Answers with the job that
 * the app cancels on Hugging Face, or nothing where there is none to cancel.
 */
async function stopEngine(ctx: MutationCtx, person: string, id: Id<"engines">) {
  const engine = await theirEngine(ctx, person, id);
  if (engine.state === "ended") return null;
  // The app cancelled its job before it asked, or found it gone (lib/server/gpu.ts, `stop`).
  await end(ctx, engine, "Stopped at your word.", "cancelled");
  const model = await ctx.db.get(engine.model);
  if (model) {
    const working = await stopWorking(ctx, model);
    const looking = await stopLooking(ctx, model);
    await ctx.db.insert("lines", {
      person,
      model: model._id,
      by: "job",
      text:
        `The GPU for this model was stopped at your word: ${engine.machine}, ` +
        `${priceOf(engine.cents)}.` +
        (working || looking
          ? " The work it was doing was stopped with it. Nothing of the model was changed."
          : ""),
    });
  }
  if (engine.job === undefined || engine.namespace === undefined) return null;
  return { job: engine.job, namespace: engine.namespace };
}

/**
 * Writes down that a person's GPU was stopped at their word, in the window or in their
 * agent, once the app has cancelled its job on Hugging Face (app/api/gpu/stop).
 */
export const stopFor = serverMutationBeforeAgreeing({
  args: { person: v.string(), engine: v.id("engines") },
  handler: async (ctx, args) => await stopEngine(ctx, args.person, args.engine),
});

/**
 * Where a person's GPU is on Hugging Face, for the app that stops it: its job, once there
 * is one. Nothing, where it has ended. Never its key.
 */
export const jobOf = serverQueryBeforeAgreeing({
  args: { person: v.string(), engine: v.id("engines") },
  handler: async (ctx, args) => {
    const engine = await theirEngine(ctx, args.person, args.engine);
    if (engine.state === "ended") return null;
    return { job: engine.job ?? null, namespace: engine.namespace ?? null };
  },
});

/**
 * Writes down that an engine is gone, and why, in a sentence. With `gone`, Hugging Face
 * said its job is gone. Without it, a job it has is written down to be cancelled.
 */
export const ended = serverMutationBeforeAgreeing({
  args: {
    person: v.string(),
    engine: v.id("engines"),
    why: v.string(),
    gone: v.optional(v.boolean()),
  },
  handler: async (ctx, args) => {
    const engine = await theirEngine(ctx, args.person, args.engine);
    await end(ctx, engine, args.why, args.gone === true ? "cancelled" : "may run");
    return null;
  },
});
