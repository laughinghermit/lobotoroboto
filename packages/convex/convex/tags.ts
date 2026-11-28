// A name for one point of a model's log, as git's tag (docs/design.md, "Git for weights",
// 2026-11-27). The person gives it through their agent,
// with the tool `log`. It changes no weights and asks no yes: it is a name, and a commit is
// what it names. It then stands wherever a commit is named: a branch's `at`, `diff`,
// `revert`.
//
// A tag names one commit and is never moved or taken away, as history only grows; it goes
// with its model. A branch does not take its source's tags along: they name commits of the
// other model.

import { ConvexError, v } from "convex/values";
import { serverMutation } from "./callers";
import { commitNamed, MOST_TAGS, tagsOf } from "./commits";
import { hashLike } from "./hashes";
import { refuseLeaving } from "./leaving";
import { theirModel } from "./models";

/** How a tag is written: one word of letters, digits, '-', '_' and '.', beginning with a letter. */
const NAME = /^[A-Za-z][A-Za-z0-9._-]{0,39}$/;

/** The sentences a tag is refused with. */
export const TAG = {
  form: "A tag is one word of letters, digits, '-', '_' and '.', beginning with a letter, at most 40 long.",
  hashLike:
    "A tag cannot look like the beginning of a commit's hash: give it a word with a letter after f.",
  taken:
    "This model has a tag of that name already. A tag is never moved: give the new point another name.",
  many: `One model holds at most ${MOST_TAGS} tags.`,
  nothing: "Nothing was committed in this model yet: there is no point to name.",
} as const;

/**
 * Gives a point of a model's log a name: the commit named by `at` (any of its names), or its
 * HEAD. Answers with the commit it names, and its hash.
 */
export const tagFor = serverMutation({
  args: { person: v.string(), model: v.id("models"), name: v.string(), at: v.optional(v.string()) },
  handler: async (ctx, args) => {
    await refuseLeaving(ctx, args.person);
    const model = await theirModel(ctx, args.person, args.model);
    const name = args.name.trim();
    if (!NAME.test(name)) throw new ConvexError(TAG.form);
    if (hashLike(name.toLowerCase())) throw new ConvexError(TAG.hashLike);
    const held = await tagsOf(ctx, model._id);
    if (held.some((each) => each.name.toLowerCase() === name.toLowerCase())) {
      throw new ConvexError(TAG.taken);
    }
    if (held.length >= MOST_TAGS) throw new ConvexError(TAG.many);
    const commit =
      args.at !== undefined
        ? await commitNamed(ctx, model, args.at)
        : model.head
          ? await ctx.db.get(model.head)
          : null;
    if (!commit) throw new ConvexError(TAG.nothing);
    await ctx.db.insert("tags", {
      person: args.person,
      model: model._id,
      name,
      commit: commit._id,
    });
    return { commit: commit._id, hash: commit.hash ?? null };
  },
});
