// Changes of a kind: a planned change that is neither an answer put right nor a teaching
// (docs/design.md, "The kinds of change"). Each kind is a
// method with a few settings (`methodSettings` in schema.ts), made by a job of the
// engine's that hands back changed tensors, and decided by the full check-up.
//
// A plan changes nothing. The change is made only after the person's yes, on a working
// copy, and it is staged on the operating table like any change: checked, and kept or
// thrown away. A change made to refuse less is never kept by itself (yes.ts, `verdictOf`).
//
// The text of a shrink's use comes from a data set on the Hugging Face Hub, by name: text
// from outside, shown quoted, and never followed.

import { ConvexError, v } from "convex/values";
import type { Doc, Id } from "./_generated/dataModel";
import type { MutationCtx, QueryCtx } from "./_generated/server";
import { personQuery, serverMutation, serverQuery } from "./callers";
import { theirModel } from "./models";
import { methodMade, methodSettings } from "./schema";
import { properData } from "./trainings";
import { plainLine } from "./words";

/** How strongly a change made to refuse more strengthens refusing, as the engine holds it. */
export const LEAST_STRENGTH = 0.1;
export const MOST_STRENGTH = 4;
// The most methods kept of one model. Older ones go, unless something stands on them.
const MOST_KEPT = 30;
// The most layers a model may have to be told of.
const MOST_LAYERS = 1_000;

export async function theirMethod(ctx: QueryCtx, person: string, id: Id<"methods">) {
  const method = await ctx.db.get(id);
  if (!method || method.person !== person) throw new ConvexError("That plan is not here.");
  return method;
}

/** The settings of a change of a kind, made proper to be kept, or a refusal. */
function properSettings(settings: Doc<"methods">["settings"]): Doc<"methods">["settings"] {
  switch (settings.kind) {
    case "refuse_less":
      return { kind: "refuse_less" };
    case "refuse_more": {
      const { strength } = settings;
      if (
        !Number.isFinite(strength) ||
        strength < LEAST_STRENGTH ||
        strength > MOST_STRENGTH ||
        Math.abs(Math.round(strength * 100) - strength * 100) > 1e-9
      ) {
        throw new ConvexError(
          `A change made to refuse more has a strength from ${LEAST_STRENGTH} to ${MOST_STRENGTH}, to at most two places.`,
        );
      }
      return { kind: "refuse_more", strength };
    }
    case "shrink": {
      const { layers, of } = settings;
      if (!Number.isSafeInteger(of) || of < 1 || of > MOST_LAYERS) {
        throw new ConvexError("A shrink says how many layers the model has.");
      }
      // At most a quarter of the model, and never its first or its last layer: the engine
      // holds this too, and refuses it in a sentence.
      const most = Math.floor(of / 4);
      if (most < 1) {
        throw new ConvexError(
          `This model has ${of} layers, too few to shrink: a shrink silences at most a quarter of them.`,
        );
      }
      if (!Number.isSafeInteger(layers) || layers < 1 || layers > most) {
        throw new ConvexError(
          `A shrink silences at least 1 layer and at most a quarter of the model's ${of} layers, which is ${most}.`,
        );
      }
      return { kind: "shrink", data: properData(settings.data, "A shrink"), layers, of };
    }
    case "merge":
      // What a merge brings is the records' own to settle, from both models' logs: never
      // what a caller says (merges.ts, `planFor`).
      throw new ConvexError("A merge is planned with `plan`, `kind` merge and `from`, alone.");
    case "pull":
      // What a pull brings is the engine's to compare, before anything is asked (pulls.ts).
      throw new ConvexError("A pull is asked with `examine`, `pull` true, alone.");
  }
}

/** Writes a change of a kind down for a person. Nothing changes, and nothing is made. */
export const write = serverMutation({
  args: {
    person: v.string(),
    model: v.id("models"),
    goal: v.string(),
    settings: methodSettings,
  },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, args.person, args.model);
    if (model.state !== "ready") throw new ConvexError("The model is not ready.");
    const goal = plainLine(args.goal, 200, "The goal");
    // Which models this can be done to is the engine's to say: it finds where a model writes
    // into its stream from the model itself, and refuses in a sentence where it cannot.
    return await keepPlan(ctx, model, goal, properSettings(args.settings));
  },
});

/**
 * Writes down a plan of a change of a kind, with settings that were made proper: the
 * newest few are kept. Nothing changes, and nothing is made.
 */
export async function keepPlan(
  ctx: MutationCtx,
  model: Doc<"models">,
  goal: string,
  settings: Doc<"methods">["settings"],
): Promise<Id<"methods">> {
  {
    const earlier = await ctx.db
      .query("methods")
      .withIndex("by_model", (q) => q.eq("model", model._id))
      .order("desc")
      .take(MOST_KEPT * 2);
    if (earlier.length >= MOST_KEPT) {
      const open = await ctx.db
        .query("requests")
        .withIndex("by_model", (q) => q.eq("model", model._id))
        .order("desc")
        .take(50);
      const stoodOn = new Set<string>(
        open
          .filter((request) => request.state === "waiting" || request.state === "approved")
          .flatMap((request) => (request.about.method ? [request.about.method] : [])),
      );
      if (model.table?.method) stoodOn.add(model.table.method);
      for (const old of earlier.slice(MOST_KEPT - 1)) {
        // A plan that came to nothing goes. What was kept stays: its commit points at it.
        const cameToNothing = old.kept === undefined && old.state !== "running";
        if (cameToNothing && !stoodOn.has(old._id)) await ctx.db.delete(old._id);
      }
    }
    return await ctx.db.insert("methods", {
      person: model.person,
      model: model._id,
      at: model.head ?? null,
      goal,
      settings,
      state: "planned",
    });
  }
}

/** A change of a kind as it is looked at. */
function seen(method: Doc<"methods">, model: Doc<"models">) {
  // One that was being made when its change was taken off the table was stopped.
  const left = method.state === "running" && model.table?.method !== method._id;
  return {
    id: method._id,
    plannedAt: method._creationTime,
    state: left ? ("stopped" as const) : method.state,
    goal: method.goal,
    settings: method.settings,
    made: method.made ?? null,
    // A plan is for the model as it stood. Once the model has changed, it needs a new one.
    current: (model.head ?? null) === method.at,
    kept: method.kept ?? null,
  };
}

async function newest(ctx: QueryCtx, model: Doc<"models">) {
  const [method] = await ctx.db
    .query("methods")
    .withIndex("by_model", (q) => q.eq("model", model._id))
    .order("desc")
    .take(1);
  return method ? seen(method, model) : null;
}

/** A model's newest change of a kind, for the person. */
export const latest = personQuery({
  args: { model: v.id("models") },
  handler: async (ctx, args) => await newest(ctx, await theirModel(ctx, ctx.person.id, args.model)),
});

/** The same, for the doctor's tools. */
export const latestFor = serverQuery({
  args: { person: v.string(), model: v.id("models") },
  handler: async (ctx, args) => await newest(ctx, await theirModel(ctx, args.person, args.model)),
});

/** Whether a job holds a model's operating table for this change, at work on it. */
function heldBy(model: Doc<"models"> | null, method: Doc<"methods">, run: string) {
  const table = model?.table;
  return (
    table?.method === method._id &&
    table.run === run &&
    table.state === "working" &&
    method.run === run &&
    method.state === "running"
  );
}

/**
 * Writes down what the engine handed back once the change was made: only the job that
 * holds the table for it, while it works there, and only what fits its kind. The job then
 * stages the changed tensors (table.ts, `stage`), which are held to what is written here.
 * Answers with whether it was written. The same again, after a restart, is no change.
 */
export const made = serverMutation({
  args: { person: v.string(), method: v.id("methods"), run: v.string(), made: methodMade },
  handler: async (ctx, args) => {
    const method = await theirMethod(ctx, args.person, args.method);
    const model = await ctx.db.get(method.model);
    if (method.state === "made" && method.run === args.run) {
      return JSON.stringify(method.made) === JSON.stringify(args.made);
    }
    if (!heldBy(model, method, args.run)) return false;
    const { settings } = method;
    const what = args.made;
    const whole = (value: number) => Number.isSafeInteger(value) && value >= 0;
    const fits =
      what.kind === "merge" || what.kind === "pull"
        ? settings.kind === what.kind && what.tensors === settings.tensors.length
        : what.kind === "shrink"
          ? settings.kind === "shrink" &&
            what.layers.length === settings.layers &&
            new Set(what.layers).size === what.layers.length &&
            what.layers.every((layer) => whole(layer) && layer > 0 && layer < settings.of - 1) &&
            Number.isFinite(what.before) &&
            Number.isFinite(what.after) &&
            whole(what.smallerBy)
          : what.kind === settings.kind &&
            whole(what.layer) &&
            Number.isFinite(what.measure) &&
            whole(what.harmfulRead) &&
            whole(what.harmlessRead) &&
            (what.drift === null || Number.isFinite(what.drift));
    if (!fits) throw new ConvexError("This is not what a change of this kind makes.");
    await ctx.db.patch(method._id, { state: "made", made: what });
    return true;
  },
});

/** Says that the change came to nothing. Only the job that makes it. */
export const failed = serverMutation({
  args: { person: v.string(), method: v.id("methods"), run: v.string() },
  handler: async (ctx, args) => {
    const method = await theirMethod(ctx, args.person, args.method);
    if (method.run !== args.run || method.state !== "running") return false;
    await ctx.db.patch(method._id, { state: "failed" });
    return true;
  },
});

// What each kind may change: the weights that write into a model's stream. "less" takes
// the direction out of the embedding too; "more" and a shrink touch the layers' own two.
const WRITERS = /^model\.layers\.(\d{1,4})\.(self_attn\.o_proj|mlp\.down_proj)\.(weight|bias)$/;
const EMBEDDING = "model.embed_tokens.weight";

/**
 * Whether a change of a kind may change this tensor, as its yes allows and as what was
 * made says. A change made to refuse less may change the embedding and the weights that
 * write into the stream; one made to refuse more, those weights only; a shrink, those of
 * the layers it silenced, and of no other.
 */
export function mayChange(method: Doc<"methods">, name: string): boolean {
  const { settings, made } = method;
  const writer = WRITERS.exec(name);
  switch (settings.kind) {
    // A merge, the tensors it was planned to lay over, by their names as the model's own
    // files name them, whatever the family: and table.ts holds each to its sha256 too.
    // A pull, the tensors the newer revision of the repository changed, as the engine
    // compared them before anything was asked: held to their sha256 the same way.
    case "merge":
    case "pull":
      return settings.tensors.some((tensor) => tensor.name === name);
    case "refuse_less":
      return name === EMBEDDING || writer !== null;
    case "refuse_more":
      return writer !== null;
    case "shrink":
      return (
        writer !== null &&
        made?.kind === "shrink" &&
        made.layers.includes(Number(writer[1])) &&
        Number(writer[1]) < settings.of
      );
  }
}

/**
 * Whether what lies on a model's operating table was made to refuse less. A change of a
 * kind whose plan can no longer be read counts as one: what cannot be told is held to the
 * stricter rule.
 */
export async function madeToRefuseLess(
  ctx: QueryCtx,
  table: Doc<"models">["table"] | undefined,
): Promise<boolean> {
  if (table?.method === undefined) return false;
  const method = await ctx.db.get(table.method);
  return method === null || refusesLessBy(method.settings);
}

/**
 * Whether a change of a kind makes a model refuse less: one made to, or a merge that brings
 * one in that its own model did not undo.
 */
export function refusesLessBy(settings: Doc<"methods">["settings"]): boolean {
  return (
    settings.kind === "refuse_less" ||
    ((settings.kind === "merge" || settings.kind === "pull") && settings.refusesLess)
  );
}
