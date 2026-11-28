// What the doctor saw inside a model, kept for the window's "Details": an answer forming
// layer by layer (the lens), and where a fact is recalled (the trace).
//
// It is a record of looking. It changes nothing, and nothing is decided from it. Every
// word in it that a model said is the model's own: text from outside, to be quoted.

import { ConvexError, v } from "convex/values";
import { personQuery, serverMutation } from "./callers";
import { theirModel } from "./models";
import { candidate } from "./schema";
import { cleaned } from "./words";

// The most looks inside that are kept of one model, and the most that are shown.
const MOST_KEPT = 20;
const MOST_SHOWN = 6;
const MOST_LAYERS = 400;

const share = (value: number) => Number.isFinite(value) && value >= 0 && value <= 1;
const layer = (value: number) => Number.isSafeInteger(value) && value >= 0 && value < 10_000;

/**
 * Writes down one look inside a model: the lens, and where a subject was given, the trace
 * of it too. One look is one record.
 */
export const record = serverMutation({
  args: {
    person: v.string(),
    model: v.id("models"),
    prompt: v.string(),
    lens: v.array(v.object({ layer: v.number(), top: v.array(candidate) })),
    trace: v.optional(
      v.object({
        subject: v.string(),
        answer: v.string(),
        probability: v.number(),
        blurred: v.number(),
        restored: v.array(v.number()),
        candidates: v.array(v.number()),
      }),
    ),
  },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, args.person, args.model);
    if (model.state !== "ready") throw new ConvexError("That model is not ready yet.");
    const lens = args.lens.slice(0, MOST_LAYERS).map((each) => {
      if (!layer(each.layer)) throw new ConvexError("A layer is a whole number.");
      return {
        layer: each.layer,
        top: each.top.slice(0, 10).map((word) => {
          if (!share(word.probability)) throw new ConvexError("How sure is from 0 to 1.");
          return { text: cleaned(word.text, 60), probability: word.probability };
        }),
      };
    });
    const trace = args.trace;
    if (
      trace &&
      (!share(trace.probability) ||
        !share(trace.blurred) ||
        trace.restored.length > MOST_LAYERS ||
        !trace.restored.every(share) ||
        !trace.candidates.every(layer))
    ) {
      throw new ConvexError("A trace says how sure the model is, layer by layer, from 0 to 1.");
    }
    const id = await ctx.db.insert("insides", {
      person: args.person,
      model: model._id,
      at: model.head ?? null,
      prompt: cleaned(args.prompt, 2000),
      lens,
      ...(trace
        ? {
            trace: {
              subject: cleaned(trace.subject, 200),
              answer: cleaned(trace.answer, 60),
              probability: trace.probability,
              blurred: trace.blurred,
              restored: trace.restored,
              candidates: trace.candidates.slice(0, 8),
            },
          }
        : {}),
    });
    const kept = await ctx.db
      .query("insides")
      .withIndex("by_model", (q) => q.eq("model", model._id))
      .order("desc")
      .take(MOST_KEPT + 10);
    for (const old of kept.slice(MOST_KEPT)) await ctx.db.delete(old._id);
    return id;
  },
});

/** The latest of what was seen inside a model, newest first, for the person. */
export const mine = personQuery({
  args: { model: v.id("models") },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, ctx.person.id, args.model);
    const seen = await ctx.db
      .query("insides")
      .withIndex("by_model", (q) => q.eq("model", model._id))
      .order("desc")
      .take(MOST_SHOWN);
    return seen.map((each) => ({
      id: each._id,
      at: each._creationTime,
      // Whether the model is still as it was when this was seen.
      current: (model.head ?? null) === each.at,
      prompt: each.prompt,
      lens: each.lens ?? null,
      trace: each.trace ?? null,
    }));
  },
});
