// A copy of a model, to work on apart (docs/design.md, "Git for weights").
//
// A copy is a model of its own in the person's list, with a name they give it. It begins
// where the other model stands: the same model from the Hub at the same revision, with the
// same kept changes laid over it. From then on it has its own history, and a change to one
// never touches the other.
//
// Nothing of a model's weights is copied: a copy names the same original files and the
// same changed tensors, each by its sha256. What it costs is its own records. Removing a
// model leaves alone whatever another model of the same person still stands on
// (removal.ts, `owedOf`).
//
// Starting a copy changes no weights, so it asks for no yes. Its history begins with one
// commit of its own kind, written here and only here: it records what the copy is a copy
// of and where that stood. The changes that history held then are written beside it, in a
// row of `copies`, so that the copy's history, its sheet and its card stay true whatever
// becomes of the other model. It is
// written into a model made a moment before, in the same step: no model's history that
// was there before is moved here (tests/rules.test.ts).

import { ConvexError, v } from "convex/values";
import type { Doc, Id } from "./_generated/dataModel";
import type { QueryCtx } from "./_generated/server";
import { serverMutation } from "./callers";
import { auditOf } from "./cases";
import { recipeOfModel } from "./checkups";
import { commitNamed, overlayAt } from "./commits";
import { sealFor } from "./hashes";
import { refuseLeaving } from "./leaving";
import { refusesLessBy } from "./methods";
import { calledAlike, calledOf, refuseMoreModels, theirModel } from "./models";
import { refuseBeyondFree } from "./subscriptions";
import { standingAt } from "./tests";
import { latestPosting, underWay, WORK_UNDER_WAY } from "./yes";

/**
 * How a copy's name is written: one word of letters, digits, '-', '_' and '.', beginning
 * with a letter or a digit. So it is named to every tool as a model is, and never as a
 * model of someone's on the Hub, which has a '/'.
 */
const NAME = /^[A-Za-z0-9][A-Za-z0-9._-]*$/;
const LONGEST_NAME = 60;
// The longest record of the changes a copy begins with, and the most of them: a history
// longer than that is not copied, so that a copy's record is never cut short.
const LONGEST_RECORD = 400_000;
const MOST_CHANGES = 200;

/** The sentences a copy is refused with. */
export const COPY = {
  notReady: "Only a model that is ready can be branched. Wait until it is cloned.",
  staged: "A change is staged on this model. Commit it or throw it away first, then branch it.",
  asked:
    "A question about this model waits for the person's answer. Let it be answered first, then branch it.",
  posting: "This model is being pushed. Wait for that to end, then branch it.",
  empty: "The branch's name is empty.",
  long: `The branch's name is longer than ${LONGEST_NAME} characters.`,
  form: "A branch's name is one word of letters, digits, '-', '_' and '.', beginning with a letter or a digit.",
  taken: "Another of your models is called that already. Give the branch another name.",
  tooLong: "This model's log is too long to branch whole. Nothing was branched.",
  unread: "This model's log could not be read whole. Nothing was branched.",
} as const;

/** Refuses a name a copy cannot have, or answers with it as it is kept. */
async function nameFor(ctx: QueryCtx, person: string, name: string): Promise<string> {
  const called = name.trim();
  if (called.length === 0) throw new ConvexError(COPY.empty);
  if (called.length > LONGEST_NAME) throw new ConvexError(COPY.long);
  if (!NAME.test(called)) throw new ConvexError(COPY.form);
  // Not as another model of theirs is called, in either case, nor as the window lists one.
  if ((await calledAlike(ctx, person, called, true)).length > 0) throw new ConvexError(COPY.taken);
  return called;
}

/** Refuses a model that is being worked on, or is asked about: a copy begins at rest. */
async function refuseWorkedOn(ctx: QueryCtx, model: Doc<"models">): Promise<void> {
  if (model.state !== "ready") throw new ConvexError(COPY.notReady);
  if (model.table?.state === "staged") throw new ConvexError(COPY.staged);
  const now = Date.now();
  if (underWay(model, now) || model.table) throw new ConvexError(WORK_UNDER_WAY);
  const waiting = await ctx.db
    .query("requests")
    .withIndex("by_model", (q) => q.eq("model", model._id))
    .order("desc")
    .take(100);
  if (waiting.some((each) => each.state === "waiting" && each.expiresAt >= now)) {
    throw new ConvexError(COPY.asked);
  }
  if ((await latestPosting(ctx, model._id, now))?.state === "posting") {
    throw new ConvexError(COPY.posting);
  }
}

/**
 * The tensors the model's history laid over its files, each as its kept change wrote it:
 * the sha256 it is now, and its number format and shape.
 */
async function overlaidOf(ctx: QueryCtx, model: Doc<"models">) {
  const commits = new Map<Id<"commits">, Doc<"commits"> | null>();
  const overlaid = [];
  for (const tensor of model.tensors ?? []) {
    if (tensor.sha256 === null) continue;
    if (!commits.has(tensor.by)) commits.set(tensor.by, await ctx.db.get(tensor.by));
    const made = commits
      .get(tensor.by)
      ?.changes.find((change) => change.name === tensor.name && change.after === tensor.sha256);
    if (!made) throw new ConvexError(COPY.unread);
    overlaid.push({
      name: tensor.name,
      before: null,
      after: tensor.sha256,
      dtype: made.dtype,
      shape: made.shape,
    });
  }
  return overlaid;
}

/**
 * Starts a copy of one of the person's models, under a name of their own. It changes no
 * weights and asks for no yes. Answers with the copy's name in the records and what it is
 * called.
 */
export const startFor = serverMutation({
  args: {
    person: v.string(),
    model: v.id("models"),
    name: v.string(),
    // The commit of the other model to begin at, by any of its names (commits.ts,
    // `commitNamed`): as `log` lists it, its hash or beginning, or a tag. Left out: its HEAD.
    at: v.optional(v.string()),
  },
  handler: async (ctx, args) => {
    // Nothing is started for a person whose account is being deleted.
    await refuseLeaving(ctx, args.person);
    const source = await theirModel(ctx, args.person, args.model);
    await refuseWorkedOn(ctx, source);
    const name = await nameFor(ctx, args.person, args.name);
    // A copy is a model wherever models are counted.
    await refuseBeyondFree(ctx, args.person);
    await refuseMoreModels(ctx, args.person);

    // What the other model's history holds now, as its audit tells it: the copy's own
    // record of the changes it begins with.
    const counted = await ctx.db
      .query("commits")
      .withIndex("by_model", (q) => q.eq("model", source._id))
      .take(MOST_CHANGES + 1);
    if (counted.length > MOST_CHANGES) throw new ConvexError(COPY.tooLong);
    const audit = await auditOf(ctx, source);
    // Where the branch begins: a commit of the other model's own log, or its HEAD. Its
    // changes are the other's up to that commit, as its audit tells them.
    const point =
      args.at === undefined
        ? source.head
          ? await ctx.db.get(source.head)
          : null
        : await commitNamed(ctx, source, args.at);
    const upTo =
      point === null || point._id === source.head
        ? audit.changes.length
        : audit.copy?.commit === point._id
          ? audit.copy.kept
          : audit.changes.findIndex((each) => each.commit === point._id) + 1;
    if (upTo === 0 && point !== null && audit.copy?.commit !== point._id) {
      throw new ConvexError(COPY.unread);
    }
    const told = audit.changes.slice(0, upTo);
    const began = JSON.stringify(told);
    if (began.length > LONGEST_RECORD) throw new ConvexError(COPY.tooLong);
    // A change made to refuse less that no later change undid is said wherever the copy is
    // told of, as it is of the model it was made on.
    const undone = new Set(told.flatMap((each) => (each.undoes ? [each.undoes] : [])));
    const refusesLess = told.some(
      (each) =>
        (each.kind === "refuse_less" ||
          each.taught?.refuses === "less" ||
          (each.method !== undefined &&
            each.method !== null &&
            refusesLessBy(each.method.settings))) &&
        !undone.has(each.commit),
    );
    const changes =
      point === null || point._id === source.head
        ? await overlaidOf(ctx, source)
        : await overlayAt(ctx, source, point._id);

    const copy = await ctx.db.insert("models", {
      person: args.person,
      repo: source.repo,
      name,
      revision: source.revision,
      license: source.license,
      access: source.access ?? "public",
      // A branch runs the same code as the model it is a branch of.
      ...(source.runsOwnCode ? { runsOwnCode: true as const } : {}),
      family: source.family,
      parameters: source.parameters,
      ...(source.layers !== undefined ? { layers: source.layers } : {}),
      // A branch is made of what the model it is a branch of is made of.
      ...(source.about !== undefined ? { about: source.about } : {}),
      size: source.size,
      files: source.files,
      state: "ready",
      line: "Ready",
    });
    const commit = await ctx.db.insert("commits", {
      person: args.person,
      model: copy,
      parent: null,
      kind: "copy",
      goal: "",
      changes,
      copy: {
        of: calledOf(source),
        model: source._id,
        at: point?._id ?? null,
        kept: told.length,
        refusesLess,
      },
      checked: "",
      // Its hash, made in this same step: its parent is the commit the other model stood at,
      // so the chain runs through (hashes.ts).
      ...(await sealFor(ctx, source, [point?._id ?? null], { kind: "copy", changes, checked: "" })),
    });
    // The tests that stood on the other model where the branch begins, and the recipe that
    // runs them: they stand on the branch from here on, whatever becomes of the other model.
    const recipe = await recipeOfModel(ctx, source);
    const kept = {
      began,
      standing: await standingAt(ctx, point?._id ?? null),
      ...(recipe?.recipe ? { recipe: recipe.recipe } : {}),
      ...(recipe?.attention ? { attention: recipe.attention } : {}),
    };
    await ctx.db.insert("copies", { person: args.person, model: copy, ...kept });
    await ctx.db.patch(copy, {
      head: commit,
      tensors: changes.map((change) => ({ name: change.name, sha256: change.after, by: commit })),
    });
    return { model: copy, name, refusesLess, from: point?.hash ?? null, kept: told.length };
  },
});
