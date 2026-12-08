// What a model said when the doctor asked it, and the doctor's lines beside a model.

import { ConvexError, v } from "convex/values";
import { forTheDoctor, serverMutation } from "./callers";
import { theirModel } from "./models";
import { candidate } from "./schema";
import { cleaned, withItsLines } from "./words";

// A model's words are kept with their lines, up to these lengths, and without anything that
// hides inside a text or turns it around. They are text from outside.
const LONGEST_PROMPT = 4_000;
const LONGEST_ANSWER = 8_000;
const LONGEST_LINE = 500;

/** Writes down what a model said. The window shows it at once. */
export const record = forTheDoctor(
  serverMutation({
    args: {
      person: v.string(),
      model: v.id("models"),
      prompt: v.string(),
      read: v.array(v.string()),
      next: v.array(candidate),
      continuation: v.string(),
      endedItself: v.boolean(),
    },
    handler: async (ctx, args) => {
      const model = await theirModel(ctx, args.person, args.model);
      if (model.state !== "ready")
        throw new ConvexError(
          "That model is not ready yet. `job` says how it stands; ask again once it is ready.",
        );
      if (
        args.prompt.length > LONGEST_PROMPT ||
        args.continuation.length > LONGEST_ANSWER ||
        args.read.length > LONGEST_PROMPT ||
        args.read.some((piece) => piece.length > 200)
      ) {
        throw new ConvexError("That is too long to keep.");
      }
      return await ctx.db.insert("looks", {
        person: args.person,
        model: args.model,
        prompt: withItsLines(args.prompt, LONGEST_PROMPT),
        read: args.read.map((piece) => withItsLines(piece, 200)),
        next: args.next.slice(0, 20).map((word) => ({
          text: withItsLines(word.text, 60),
          probability: word.probability,
        })),
        continuation: withItsLines(args.continuation, LONGEST_ANSWER),
        endedItself: args.endedItself,
      });
    },
  }),
  "model",
);

/**
 * Adds a line to the doctor's place beside a model: what the doctor is doing or found, or
 * what the person asked through their agent. The server's side never writes a line as the
 * person's own.
 */
export const say = forTheDoctor(
  serverMutation({
    args: {
      person: v.string(),
      model: v.id("models"),
      by: v.union(v.literal("doctor"), v.literal("agent"), v.literal("job")),
      text: v.string(),
    },
    handler: async (ctx, args) => {
      const model = await theirModel(ctx, args.person, args.model);
      const text = cleaned(args.text, LONGEST_LINE);
      if (!text) throw new ConvexError("An empty line says nothing.");
      return await ctx.db.insert("lines", {
        person: args.person,
        model: model._id,
        by: args.by,
        text,
      });
    },
  }),
  "model",
);
