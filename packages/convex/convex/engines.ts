// The GPUs that run the engine: one for a person's work on one model, as a job on
// Hugging Face in that person's own account.
//
// A GPU costs the person money by the minute. So when one starts, which one, and how
// many, is a rule, and the rule is here (docs/spec.md, "The GPU", the owner's choice of
// 2026-11-25, and of 2026-11-30 for what a yes may spend). The smallest that fits the
// model. By itself only up to a price. Above it, only under a yes with a cap: the one yes
// to a training's plan, which names its GPU and the most the whole plan may spend, its
// retries included; or a yes to a GPU for work on the model that changes nothing. Under a
// cap any price starts, and nothing more starts once the cap is spent. One at a time for one
// person (docs/spec.md, section 9). An idle one ends itself.
//
// The app asks, Convex decides, and the app starts what Convex said. Convex also holds
// the key that was made for a job: the engine answers nobody without it, and it is
// handed to the server's side only (tests/rules.test.ts).
//
// A person sees their GPUs in the window, with what each spent under its cap. A GPU is
// stopped through the app, which cancels its job on Hugging Face first, at the person's
// word in their agent. There is no press in the window for a GPU any more (2026-11-30).
//
// No record of a GPU is ended without its job being cancelled, or written down to be
// (`end`): a job that may still run is never forgotten, and it counts toward the one at
// a time until it is cancelled or could no longer be running.

import { ConvexError, v } from "convex/values";
import type { Doc, Id } from "./_generated/dataModel";
import type { MutationCtx, QueryCtx } from "./_generated/server";
import {
  forTheDoctor,
  personQuery,
  serverMutation,
  serverMutationBeforeAgreeing,
  serverQuery,
  serverQueryBeforeAgreeing,
} from "./callers";
import { NOT_PAID, paidAndOpen } from "./hosted";
import { scopesFor } from "./hubAccess";
import { refuseLeaving } from "./leaving";
import { stopLooking } from "./models";
import { engineIsAJob, isHosted } from "./place";
import { BY_ITSELF_UP_TO, dollarsOf, priceOf } from "./shown";
import { stopWorking } from "./table";
import { cleaned } from "./words";
import { firstYesOf } from "./yes";

export { priceOf };

/**
 * The most GPUs that run at once for one person: one job at a time (docs/spec.md, section 9).
 * Engines are jobs on Hugging Face, which a copy a person runs themselves never starts, so
 * the limit holds wherever there are any.
 */
export const MOST_AT_ONCE = 1;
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
// How long a job may wait on Hugging Face for a machine before its own limit begins to count,
// in milliseconds: past its limit and this, it is taken to be gone.
const A_JOB_MAY_WAIT = 30 * 60 * 1000;
/** How long a yes to a GPU for work that changes nothing holds, in milliseconds. */
export const LOOKING_LASTS = 6 * 60 * 60 * 1000;
/** For how long a GPU whose job failed is told of to the agent, with why, in milliseconds. */
const FAILED_TOLD_FOR = 60 * 60 * 1000;

/** Under a cap, nothing starts that the rest of it would buy less than this of, in seconds. */
export const LEAST_LEFT = 60;
// The most GPUs one yes is counted over: far more than six hours, or a day of retries, start.
const MOST_UNDER = 1000;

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
  // The memory of all its GPUs together, and of the machine itself, in bytes. A model is
  // spread over all of a machine's GPUs (accelerate's own `device_map="auto"`).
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
 * On a GPU a model computes in the number format it is stored in (half precision for most:
 * two bytes a parameter), with LoRA's own small matrices in 32 bits, as PEFT's mixed setup
 * has it. Work on it (a training, its gradients, a trace) takes a quarter as much again
 * beside the weights, and two gigabytes: about 2.5 bytes a parameter in half precision.
 * Where the GPU does not compute in half precision itself (`half`), it computes in 32 bits.
 */
export function roomFor(model: Sized, half = true): { memory: number; ram: number } {
  // A model that does not say how many parameters it has is taken to be stored in 16 bits.
  const parameters = model.parameters ?? model.size / 2;
  // Its weights as they compute: as they are stored (from its size, at least a byte a
  // parameter), or in 32 bits; a pipeline's as `pipelineWeights` says.
  const weights = half
    ? (pipelineWeights(model) ?? Math.max(model.size, parameters))
    : Math.max(model.size, parameters * 4);
  return { memory: weights * 1.25 + 2 * GB, ram: weights + 2 * GB };
}

/** What room is reckoned from: a model's parameters and size, and a pipeline's parts. */
type Sized = {
  parameters: number | null;
  size: number;
  denoiserParameters?: number;
  files?: { path: string; size: number }[];
};

/** The folders diffusers keeps a pipeline's denoiser in, the part a change trains. */
const DENOISERS = ["unet/", "transformer/"];

/**
 * A pipeline's weights as they compute on a GPU that computes in half precision itself, as
 * the engine opens one (docs/spec.md, "Any size"): its denoiser as it is stored (its
 * files' size, or before they are fetched, four bytes a parameter, the most it is stored
 * in), and every other part at two bytes a parameter (its parameters less the denoiser's,
 * both read from the files' headers). Nothing for any other model, or for a pipeline whose
 * parts were not counted: it is then reckoned as any model is.
 */
function pipelineWeights(model: Sized): number | null {
  const denoiser = model.denoiserParameters;
  if (denoiser === undefined || model.parameters === null) return null;
  const stored = (model.files ?? [])
    .filter((file) => file.path.endsWith(".safetensors"))
    .filter((file) => DENOISERS.some((folder) => file.path.startsWith(folder)))
    .reduce((sum, file) => sum + file.size, 0);
  const trained = stored > 0 ? stored : 4 * denoiser;
  return trained + 2 * Math.max(0, model.parameters - denoiser);
}

/**
 * Whether a machine's GPUs compute in bfloat16 themselves, as NVIDIA's do from Ampere on.
 * Of Hugging Face's, only the T4 does not: a model computes in 32 bits there.
 */
export function computesInHalf(machine: { machine: string }): boolean {
  return !/\bT4\b/.test(machine.machine);
}

/** The cheapest machine with room for a model, or nothing where none has. */
export function smallestThatFits(model: Sized, machines: Machine[]): Machine | null {
  const fitting = machines
    .filter((each) => {
      const room = roomFor(model, computesInHalf(each));
      return each.memory >= room.memory && each.ram >= room.ram;
    })
    // The cheapest. Among equals the smaller one, and then by name, so that the same
    // list always gives the same machine.
    .sort((a, b) => a.cents - b.cents || a.memory - b.memory || (a.flavor < b.flavor ? -1 : 1));
  return fitting[0] ?? null;
}

/** Whether a list is Hugging Face's machines as the app read them, each with its sizes and price. */
function soundMachines(machines: Machine[]): void {
  for (const each of machines) {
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
}

/** Why nothing is started where a GPU runs for the person already. */
export const ONE_AT_A_TIME =
  "A GPU runs for you already, and one runs at a time. It has to stop first: it does by itself after five idle minutes.";

/** Hugging Face's permission to start a job in the person's own account. */
export const JOBS = "jobs";

/** Why no GPU starts in the person's own account where their sign-in cannot start one. */
export const NO_JOBS =
  "No GPU job starts in your own Hugging Face account: LobotoRoboto no longer asks for the permission to start one. On the hosted service the work runs on LobotoRoboto's own GPUs, inside the change's price; a copy you run yourself trains on its own machine.";

/** Why nothing is started where no machine has room. */
const NO_ROOM = "No machine on Hugging Face has room for this model.";

/** What Hugging Face calls a machine, as text from outside: made plain, and cut. */
function namedOf(chosen: Machine): string {
  return cleaned(chosen.machine, 60) || chosen.flavor;
}

/**
 * What one GPU spent, in cents, rounded up: its price for the time from its claim to its end,
 * or to now, and never past the longest it may run. A claim no job followed ran nothing on
 * anyone's money, and spent nothing.
 */
export function spentBy(engine: Doc<"engines">, now: number): number {
  if (engine.job === undefined) return 0;
  const until = Math.min(
    engine.endedAt ?? now,
    engine.claimedAt + (engine.atMostFor ?? AT_MOST_FOR) * 1000,
  );
  return Math.ceil((engine.cents * Math.max(0, until - engine.claimedAt)) / 3_600_000);
}

/**
 * What was spent under one yes, in cents, every attempt of its plan included: what its GPUs
 * spent, at the price Hugging Face listed for each when it was claimed (an estimate of our
 * cost, never measured), and on the hosted service what the doctor's model spent in tokens
 * for its plan (`tokenSpend`), as the gateway reported it.
 */
export async function spentUnder(
  ctx: QueryCtx,
  root: Id<"requests">,
  now: number,
): Promise<number> {
  const engines = await ctx.db
    .query("engines")
    .withIndex("by_request", (q) => q.eq("request", root))
    .take(MOST_UNDER);
  const tokens = await ctx.db
    .query("tokenSpend")
    .withIndex("by_request", (q) => q.eq("request", root))
    .take(MOST_UNDER);
  return (
    engines.reduce((sum, each) => sum + spentBy(each, now), 0) +
    tokens.reduce((sum, each) => sum + each.cents, 0)
  );
}

/**
 * Whether a cap is reached: what is left of it, at a GPU's price an hour in cents, buys less
 * than the least a GPU is started for (`LEAST_LEFT`). Nothing more starts under it then.
 */
export function capReached(cap: number, spent: number, cents: number): boolean {
  const left = cap - spent;
  return left <= 0 || Math.floor((left * 3600) / cents) < LEAST_LEFT;
}

/**
 * The cap of a yes, in cents: a yes to a GPU says it itself; a yes to a training's plan holds
 * it in its training, which each attempt copies. Where the training of the attempt that holds
 * the table stands under this yes, its own copy is read: an older attempt's may be gone.
 * Nothing, where the yes has no cap.
 */
export async function capOf(
  ctx: QueryCtx,
  root: Doc<"requests">,
  model: Doc<"models"> | null,
): Promise<number | null> {
  if (root.action === "gpu") return root.about.cap ?? null;
  // A merge or a pull holds it in its plan (2026-11-30).
  if (root.action === "method") {
    const method = root.about.method ? await ctx.db.get(root.about.method) : null;
    return method?.cap ?? null;
  }
  if (root.action !== "train") return null;
  const table = model?.table;
  const attempt = table?.training ? await ctx.db.get(table.training) : null;
  if (table && attempt?.cap !== undefined) {
    if ((await firstYesOf(ctx, table.request))?._id === root._id) return attempt.cap;
  }
  const training = root.about.training ? await ctx.db.get(root.about.training) : null;
  return training?.cap ?? null;
}

/**
 * The yes a model's work runs under, where it has a cap, and that cap: where a change lies on
 * its table, the first yes of the plan it was made under, with the cap its training holds;
 * otherwise the person's newest yes to a GPU for work on the model that changes nothing,
 * given within the last six hours. Nothing, where neither holds a cap.
 */
async function capFor(
  ctx: QueryCtx,
  model: Doc<"models">,
  now: number,
): Promise<{ root: Doc<"requests">; cap: number } | null> {
  if (model.table) {
    const root = await firstYesOf(ctx, model.table.request);
    if (!root || root.person !== model.person) return null;
    const cap = await capOf(ctx, root, model);
    return cap === null ? null : { root, cap };
  }
  const newest = await ctx.db
    .query("requests")
    .withIndex("by_model", (q) => q.eq("model", model._id))
    .order("desc")
    .take(20);
  const yes = newest.find(
    (each) =>
      each.person === model.person &&
      each.action === "gpu" &&
      each.state === "approved" &&
      each.said !== undefined &&
      (each.decidedAt ?? 0) + LOOKING_LASTS > now,
  );
  return yes?.about.cap === undefined ? null : { root: yes, cap: yes.about.cap };
}

/** What the agent is told where a yes has spent its cap: nothing more starts under it. */
function capSpent(root: Doc<"requests">, spent: number, cap: number): string {
  const amounts = `${dollarsOf(spent)} of ${dollarsOf(cap)}`;
  return root.action === "gpu"
    ? `This GPU's yes has spent its cap: ${amounts}. Nothing more is started under it. A new yes, with its own cap, goes on.`
    : `This plan has spent its cap: ${amounts}. Nothing more is started under it. A new plan, with its own cap and the person's yes, goes on.`;
}

/** What the agent is told where a GPU above the price would start under no cap. */
function dearerThanByItself(machine: string, cents: number): string {
  return (
    `This model needs ${machine}, ${priceOf(cents)}. A GPU above $1 an hour starts only under ` +
    "a yes with a cap: a change starts it under its plan's cap (`train` with `cap`), and work " +
    "that changes nothing takes the person's yes to a GPU with a cap first (`gpu` with `cap`)."
  );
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

/**
 * When a GPU's job could run no longer, in milliseconds: Hugging Face ends every job at its
 * limit (`atMostFor`, which the app sets as the job's timeout), counted from its claim, and
 * with room for the time a job may wait there for a machine before its limit begins to count.
 */
export function runsAtMostUntil(engine: Doc<"engines">): number {
  return engine.claimedAt + (engine.atMostFor ?? AT_MOST_FOR) * 1000 + A_JOB_MAY_WAIT;
}

/**
 * Whether a GPU the records still hold as starting or running could no longer be running:
 * its job's limit has passed. An engine that stopped itself while nobody asked anything of
 * it (after five idle minutes, or at its limit) is written down as ended only when the app
 * next reaches for it and finds its job gone (lib/server/gpu.ts, `silent`); until then it is
 * never told of as running past the time its job could run.
 */
function outlived(engine: Doc<"engines">, now: number): boolean {
  return (
    (engine.state === "starting" || engine.state === "running") && now > runsAtMostUntil(engine)
  );
}

/** Whether a GPU of the records' may be running, or on its way, now. */
function standing(engine: Doc<"engines">, now: number): boolean {
  return !lapsed(engine, now) && !outlived(engine, now);
}

/** Why the record of a GPU whose job could run no longer is ended. */
const OUTLIVED = "Its job on Hugging Face reached its limit and ended by itself.";

/**
 * Ends the record of a GPU whose job could run no longer: nothing is left to cancel, and what
 * it spent is counted to its limit, never past it.
 */
async function endOutlived(ctx: MutationCtx, engine: Doc<"engines">): Promise<void> {
  const limit = engine.claimedAt + (engine.atMostFor ?? AT_MOST_FOR) * 1000;
  await end(ctx, engine, OUTLIVED, "cancelled", limit);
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
    // What the app sets a job to: when an idle engine ends itself, and when any does. One
    // started under a cap ends where the rest of the cap ran out at its price.
    idleFor: IDLE_FOR,
    atMostFor: engine.atMostFor ?? AT_MOST_FOR,
    // Whether the engine is the hosted service's: then it runs each test itself, never by a
    // recipe's `show` (docs/spec.md, section 3, step 5). Set on the job, never by a call.
    hosted: isHosted(),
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
    throw new ConvexError("That model is not here. `models` lists the person's models by name.");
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
 * What a GPU started under a cap has to say of it: the cap, and what every GPU started under
 * the same yes spent so far, each in cents. Nothing for one that started by itself.
 */
async function spendOf(
  ctx: QueryCtx,
  engine: Doc<"engines">,
  model: Doc<"models"> | null,
  now: number,
): Promise<{ cap: number | null; spent: number | null }> {
  const root = engine.request ? await ctx.db.get(engine.request) : null;
  const cap = root ? await capOf(ctx, root, model) : null;
  if (!root || cap === null) return { cap: null, spent: null };
  return { cap, spent: await spentUnder(ctx, root._id, now) };
}

/**
 * The GPU that runs for a model, or is on its way, as a person's agent is told of it:
 * how it stands, which machine it is, what it costs, since when, and where it runs under a
 * cap, that cap and what was spent under it. Never its key.
 */
export const shownFor = forTheDoctor(
  serverQuery({
    args: { person: v.string(), model: v.id("models") },
    handler: async (ctx, args) => {
      const model = await theirModel(ctx, args.person, args.model);
      const now = Date.now();
      const engine = (await live(ctx, { model: args.model })).find((each) => standing(each, now));
      if (!engine) {
        // None runs: where the last one's job failed lately, why, for the agent to act on.
        const [last] = await ctx.db
          .query("engines")
          .withIndex("by_model", (q) => q.eq("model", args.model).eq("state", "ended"))
          .order("desc")
          .take(1);
        if (!last?.failed || (last.endedAt ?? 0) + FAILED_TOLD_FOR < now) return null;
        return {
          engine: last._id,
          state: "failed" as const,
          machine: last.machine,
          price: priceOf(last.cents),
          since: last.claimedAt,
          failed: last.failed,
        };
      }
      const { engine: id, state, machine, price, since } = shown(engine);
      return {
        engine: id,
        state,
        machine,
        price,
        since,
        ...(await spendOf(ctx, engine, model, now)),
      };
    },
  }),
  "model",
);

/**
 * The person's GPUs that run or are on their way, for the window: for which model, which
 * machine, what it costs, since when, and where it runs under a yes with a cap, the cap and
 * what was spent under it. Nothing that opens one.
 */
export const mine = personQuery({
  args: {},
  handler: async (ctx) => {
    const now = Date.now();
    const engines = (await live(ctx, { person: ctx.person.id }))
      .filter((each) => standing(each, now))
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
        ...(await spendOf(ctx, engine, model, now)),
      });
    }
    return found;
  },
});

/**
 * The GPU work on a model would run on, where the engine is a job in the person's own
 * account: the smallest machine that fits, of `machines`, which is what Hugging Face offers
 * right now as the app read it there. A training's plan names it, with its price.
 */
export const machineFor = forTheDoctor(
  serverQuery({
    args: { person: v.string(), model: v.id("models"), machines: v.array(machine) },
    handler: async (ctx, args) => {
      const model = await theirModel(ctx, args.person, args.model);
      soundMachines(args.machines);
      const chosen = smallestThatFits(model, args.machines);
      if (!chosen) throw new ConvexError(NO_ROOM);
      return { flavor: chosen.flavor, machine: namedOf(chosen), cents: chosen.cents };
    },
  }),
  "model",
);

/** The engine that runs for a model, or is on its way, for the server's side. */
export const forModel = serverQuery({
  args: { person: v.string(), model: v.id("models") },
  handler: async (ctx, args) => {
    const now = Date.now();
    const engine = (await live(ctx, { model: args.model })).find((each) => standing(each, now));
    if (!engine) return null;
    // One that does not run under the cap the model's work is under now is not handed out:
    // the claim that follows ends it, and starts one that does (`claim`).
    const model = await theirModel(ctx, args.person, args.model);
    return runsUnder(engine, await capFor(ctx, model, now)) ? forTheServer(engine) : null;
  },
});

/**
 * Whether a GPU that runs for a model may run the model's work now: under no cap any that
 * runs may; under a cap only one started under that same yes, so that all the work under a
 * cap is counted against it and held to it. One started by itself, or under another yes,
 * would run a plan outside its cap, and no running job's limit can be lowered: it gives its
 * place to one started under the cap (`claim`).
 */
function runsUnder(engine: Doc<"engines">, capped: { root: Doc<"requests"> } | null): boolean {
  return capped === null || engine.request === capped.root._id;
}

/** Why a GPU was ended to give its place to one started under a cap. */
const OUTSIDE_THE_CAP =
  "The work on this model goes on under a yes with a cap, which this GPU was not started under: one is started under that yes in its place.";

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
  // When Hugging Face says its job finished, where it said: what it spent ends there.
  at?: number,
): Promise<Job | null> {
  if (engine.state === "ended") return null;
  const now = Date.now();
  const endedAt = at === undefined ? now : Math.max(engine.claimedAt, Math.min(now, at));
  await ctx.db.patch(engine._id, { state: "ended", endedAt, why: cleaned(why, 200) });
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
  const now = Date.now();
  for (const engine of await live(ctx, of)) {
    // One whose job could run no longer has nothing left to cancel.
    if (outlived(engine, now)) {
      await endOutlived(ctx, engine);
      continue;
    }
    const left = await end(ctx, engine, why, "may run");
    if (left) jobs.push(left);
  }
  return jobs;
}

/**
 * Takes away up to `most` of the records of a model's GPUs: the GPUs themselves, and what
 * the model was found to need and the person's presses for it, from before 2026-11-30.
 * Answers with how many went. It is reached only from removal.ts, once the GPUs were ended.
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
    const now = Date.now();
    return running
      .filter((each) => standing(each, now))
      .filter((each) => each.job !== undefined && each.namespace !== undefined)
      .map(forTheServer);
  },
});

/**
 * Asks for the engine of a model. One that runs, or is on its way, is handed back. Where
 * there is none, Convex decides whether one may start and which machine it is, and tells
 * this one caller to start it: of two who ask in the same breath, one is told.
 *
 * Where the model's work runs under a yes with a cap (`capFor`), any price starts while the
 * rest of the cap buys at least a minute of it, and the GPU is tagged with that yes and runs
 * at most as long as the rest buys. Without a cap, only a GPU up to `BY_ITSELF_UP_TO` starts.
 * Both refusals are answered (`asks`), in a sentence for the agent, and never thrown.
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
    const now = Date.now();

    // A claim that nobody followed up is over. It had no job to cancel. Nor has a GPU whose
    // job reached its limit: it ended by itself, and no longer counts toward the one at a time.
    for (const each of await live(ctx, { person: args.person })) {
      if (lapsed(each, now)) await end(ctx, each, "It was never started.", "may run");
      else if (outlived(each, now)) await endOutlived(ctx, each);
    }
    // The yes the model's work runs under, where it has a cap. Under it any price starts,
    // for as long as the rest of the cap buys at that price, and never once it is spent.
    const capped = await capFor(ctx, model, now);
    // On the hosted service a GPU starts only for a change that was paid for and is still
    // open, whoever asks: the GPU is ours, inside its price (docs/spec.md, sections 9 and 10).
    if (isHosted()) {
      const paid =
        capped !== null &&
        capped.root.action === "train" &&
        (await paidAndOpen(ctx, capped.root._id));
      if (!paid) throw new ConvexError(NOT_PAID);
    }
    // A job in the person's own Hugging Face account is started with their own permission to
    // start one (`jobs`), which signing in no longer asks for (auth.ts): a sign-in that holds
    // it still may, and one that does not is refused here, in a sentence, before anything runs.
    if (engineIsAJob() && !(await scopesFor(ctx, args.person)).includes(JOBS)) {
      throw new ConvexError(NO_JOBS);
    }
    const there = (await live(ctx, { model: model._id }))[0];
    if (there && runsUnder(there, capped)) {
      return { is: "there" as const, engine: forTheServer(there) };
    }

    // A job whose cancel is still owed may still run on the person's money: it counts, for
    // as long as it could. One older than that has ended by itself, and is dropped. One that
    // runs for this model outside the cap gives its place to the one started under it: its
    // place is not counted twice.
    let owed = 0;
    for (const each of await cancelsOf(ctx, args.person)) {
      if (mayRun(each, now)) owed++;
      else await ctx.db.delete(each._id);
    }
    const others = (await live(ctx, { person: args.person })).length - (there ? 1 : 0);
    if (others + owed >= MOST_AT_ONCE) throw new ConvexError(ONE_AT_A_TIME);

    soundMachines(args.machines);
    const chosen = smallestThatFits(model, args.machines);
    if (!chosen) throw new ConvexError(NO_ROOM);
    const named = namedOf(chosen);
    let under: { request: Id<"requests">; atMostFor: number } | null = null;
    if (capped) {
      const spent = await spentUnder(ctx, capped.root._id, now);
      const left = capped.cap - spent;
      const buys = left > 0 ? Math.floor((left * 3600) / chosen.cents) : 0;
      if (buys < LEAST_LEFT) {
        return { is: "asks" as const, why: capSpent(capped.root, spent, capped.cap) };
      }
      under = { request: capped.root._id, atMostFor: Math.min(AT_MOST_FOR, buys) };
    } else if (chosen.cents > BY_ITSELF_UP_TO) {
      // Under no cap, nothing above the price starts: no press in the window starts one.
      return { is: "asks" as const, why: dearerThanByItself(named, chosen.cents) };
    }
    // The one that ran outside the cap is ended, its job written down for the app to cancel
    // at once (lib/server/gpu.ts, `reach`); what it spent stays with whatever it ran under.
    if (there) await end(ctx, there, OUTSIDE_THE_CAP, "may run");
    const id = await ctx.db.insert("engines", {
      person: args.person,
      model: model._id,
      state: "claimed",
      flavor: chosen.flavor,
      machine: named,
      cents: chosen.cents,
      key: base64url(crypto.getRandomValues(new Uint8Array(32))),
      claimedAt: now,
      ...(under ?? {}),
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
 * Writes down that a person's GPU was stopped at their word, in their agent, once the app
 * has cancelled its job on Hugging Face (lib/server/gpu.ts, `stop`).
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
 * said its job is gone. Without it, a job it has is written down to be cancelled. With `at`,
 * Hugging Face said when its job finished: what it spent is counted to then, never to before
 * it was claimed nor past now.
 */
export const ended = serverMutationBeforeAgreeing({
  args: {
    person: v.string(),
    engine: v.id("engines"),
    why: v.string(),
    gone: v.optional(v.boolean()),
    at: v.optional(v.number()),
    // Where its job failed, why, as its agent can act on it: no model's words (2026-11-30).
    failed: v.optional(v.string()),
  },
  handler: async (ctx, args) => {
    const engine = await theirEngine(ctx, args.person, args.engine);
    const at = args.at !== undefined && Number.isFinite(args.at) ? args.at : undefined;
    if (args.failed !== undefined && engine.state !== "ended") {
      await ctx.db.patch(engine._id, { failed: cleaned(args.failed, 600) });
    }
    await end(ctx, engine, args.why, args.gone === true ? "cancelled" : "may run", at);
    return null;
  },
});
