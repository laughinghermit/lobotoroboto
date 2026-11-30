// Trainings: an adapter trained on text, beside a model's frozen weights.
//
// A training is planned, and the plan changes nothing. It runs only after the person's
// yes, on a working copy, a few steps at a time. What it learned is then either merged
// into the weights and staged on the operating table, to be checked and kept like any
// change, or kept beside the weights, and then the model stays as it is.
//
// The text it reads comes from a data set on the Hugging Face Hub, by name, at one exact
// revision. What a data set says is text from outside: it is shown, quoted, and trained on,
// and never followed.

import { ConvexError, v } from "convex/values";
import type { Doc, Id } from "./_generated/dataModel";
import type { MutationCtx, QueryCtx } from "./_generated/server";
import { personQuery, serverMutation, serverQuery } from "./callers";
import { theirModel } from "./models";
import { aim, attention, isImageModel, ran, trainingData } from "./schema";
import { cleaned, plainLine } from "./words";

const TENSOR = /^[A-Za-z0-9_.-]{1,200}$/;
const NAME = /^[a-z0-9][a-z0-9-]{0,39}$/;
const REPO = /^[A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9][A-Za-z0-9._-]*$/;
const REVISION = /^[0-9a-f]{40}$/;
// A data file: a path with no step upward, that ends as a file of rows does.
const FILE = /^(?!.*\.\.)[A-Za-z0-9][A-Za-z0-9._/-]{0,299}\.(parquet|jsonl)$/;
const RATE = /^0\.\d{1,8}$/;
const SHA256 = /^[0-9a-f]{64}$/;
const MOST_STEPS = 500;
const MOST_RANK = 64;
// As many as a check-up takes (`MOST_TENSORS` in table.ts, `MOST_STAGED` in the engine).
const MOST_TENSORS = 1024;
// A training needs enough text to learn from, and to hold some back.
const FEWEST_ROWS = 8;
// The most trainings kept of one model. Older ones go, unless something stands on them.
const MOST_KEPT = 30;
// What is said where an image model is asked for more than a teaching.
export const ONLY_TAUGHT =
  "This is an image model. Only fine-tuning with LoRA, from pictures and their " +
  "captions, is done to it. Forgetting is not: diffusers and PEFT give no standard way " +
  "to teach an image model in reverse. Putting one answer right, refusing less or more " +
  "and shrinking are for language models.";
// The pictures a teaching of an image model tells before and after: how many, and the
// largest one kept, in bytes. Each is a small JPEG the job puts in the records' storage.
const MOST_PICTURES = 3;
const LARGEST_PICTURE = 300_000;
// The most pictures one teaching's job may put in the storage: its six, made twice over by
// a step that ran twice, and more.
const MOST_UPLOADED = 24;

export async function theirTraining(ctx: QueryCtx, person: string, id: Id<"trainings">) {
  const training = await ctx.db.get(id);
  if (!training || training.person !== person) {
    throw new ConvexError("That training is not here.");
  }
  return training;
}

/** Whether a job holds a model's operating table for this training, working at it. */
function heldBy(model: Doc<"models"> | null, training: Doc<"trainings">, run: string) {
  const table = model?.table;
  return (
    table?.training === training._id &&
    table.run === run &&
    table.state === "working" &&
    training.run === run &&
    training.state === "running"
  );
}

/**
 * A data set as a teaching names it, made proper to be kept, or a refusal: by name on the
 * Hub at one exact revision, one data file of rows, one column, and enough rows. A shrink
 * names the text of its use the same way (methods.ts).
 */
export function properData(data: Doc<"trainings">["data"], what = "A training") {
  if (!REPO.test(data.repo) || data.repo.length > 200 || !REVISION.test(data.revision)) {
    throw new ConvexError("A data set is named as owner/name, at one exact revision.");
  }
  if (!FILE.test(data.file)) {
    throw new ConvexError(`${what} reads one data file: a .parquet or a .jsonl file.`);
  }
  const column = plainLine(data.column, 100, "The column");
  if (!Number.isSafeInteger(data.rows) || data.rows < FEWEST_ROWS) {
    throw new ConvexError(`${what} needs at least ${FEWEST_ROWS} rows of text.`);
  }
  return {
    repo: data.repo,
    revision: data.revision,
    license: data.license === null ? null : cleaned(data.license, 60),
    file: data.file,
    column,
    rows: data.rows,
    // A few rows of the data, to be shown to the person: text from outside, cut short.
    sample: data.sample.slice(0, 3).map((row) => cleaned(row, 200)),
    ...(data.image === undefined ? {} : { image: plainLine(data.image, 100, "The column") }),
  };
}

/** Writes a training's plan down for a person. Nothing changes, and nothing is trained. */
export const write = serverMutation({
  args: {
    person: v.string(),
    model: v.id("models"),
    goal: v.string(),
    name: v.string(),
    data: trainingData,
    steps: v.number(),
    rank: v.number(),
    learningRate: v.string(),
    merge: v.boolean(),
    tensors: v.array(v.string()),
    // To learn the text (left out), or to forget it.
    aim: v.optional(aim),
    // How its attention is computed, where the agent names it (left out: the library's own).
    attention: v.optional(attention),
  },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, args.person, args.model);
    if (model.state !== "ready") throw new ConvexError("The model is not ready.");
    const goal = plainLine(args.goal, 200, "The goal");
    if (!NAME.test(args.name)) {
      throw new ConvexError(
        "An adapter's name is small letters, digits and hyphens, forty at most.",
      );
    }
    const data = properData(args.data);
    // A forgetting is merged into the model, always: an adapter beside it that makes it do
    // worse on a text would forget nothing of the model itself.
    const forget = args.aim === "forget";
    // An image model is taught from pictures and their captions, and only taught.
    if (isImageModel(model) && (forget || args.attention !== undefined)) {
      throw new ConvexError(ONLY_TAUGHT);
    }
    if (isImageModel(model) !== (data.image !== undefined)) {
      throw new ConvexError(
        "An image model is taught from a column of pictures and one of their captions, and a " +
          "language model from a column of text.",
      );
    }
    if (forget && !args.merge) {
      throw new ConvexError(
        "A forgetting is always merged into the model: it is never kept beside it as an adapter.",
      );
    }
    if (!Number.isSafeInteger(args.steps) || args.steps < 1 || args.steps > MOST_STEPS) {
      throw new ConvexError(`A training takes from 1 to ${MOST_STEPS} steps.`);
    }
    if (!Number.isSafeInteger(args.rank) || args.rank < 1 || args.rank > MOST_RANK) {
      throw new ConvexError(`An adapter's rank is from 1 to ${MOST_RANK}.`);
    }
    if (!RATE.test(args.learningRate) || !(Number(args.learningRate) > 0)) {
      throw new ConvexError("The learning rate is a number above 0 and below 1.");
    }
    if (
      args.tensors.length === 0 ||
      args.tensors.length > MOST_TENSORS ||
      new Set(args.tensors).size !== args.tensors.length ||
      args.tensors.some((name) => !TENSOR.test(name))
    ) {
      throw new ConvexError("A training names the tensors it would change, each once.");
    }

    const earlier = await ctx.db
      .query("trainings")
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
          .flatMap((request) => (request.about.training ? [request.about.training] : [])),
      );
      if (model.table?.training) stoodOn.add(model.table.training);
      for (const old of earlier.slice(MOST_KEPT - 1)) {
        // A plan that came to nothing goes. What was trained stays: a kept change or an
        // adapter beside the weights points at it.
        const cameToNothing = old.state !== "running" && old.state !== "trained";
        if (cameToNothing && !stoodOn.has(old._id)) {
          await letTheTrainingsPicturesGo(ctx, old);
          await ctx.db.delete(old._id);
        }
      }
    }
    return await ctx.db.insert("trainings", {
      person: args.person,
      model: model._id,
      at: model.head ?? null,
      goal,
      name: args.name,
      data,
      steps: args.steps,
      rank: args.rank,
      learningRate: args.learningRate,
      merge: args.merge,
      // Only a forgetting says what it is for: every teaching before it learned.
      ...(forget ? { aim: "forget" as const } : {}),
      ...(args.attention ? { attention: args.attention } : {}),
      // Kept beside the weights, a training may change no tensor of the model: it names
      // none, so there is nothing its job could stage.
      tensors: args.merge ? args.tensors : [],
      state: "planned",
      losses: [],
    });
  },
});

/**
 * Where what a training learned is now: merged and waiting on the operating table, merged
 * and kept as part of the model, merged and then thrown away, or beside the weights.
 * Nothing, while there is nothing learned to speak of.
 */
function whereOf(training: Doc<"trainings">, model: Doc<"models">) {
  if (training.state !== "trained") return null;
  if (!training.merge) return "beside" as const;
  if (model.table?.training === training._id) return "on_the_table" as const;
  return training.kept ? ("kept" as const) : ("thrown_away" as const);
}

/** A training as it is looked at. */
function seen(training: Doc<"trainings">, model: Doc<"models">) {
  // A training that was running when its change was taken off the table was stopped.
  const left = training.state === "running" && model.table?.training !== training._id;
  return {
    id: training._id,
    plannedAt: training._creationTime,
    state: left ? ("stopped" as const) : training.state,
    where: whereOf(training, model),
    goal: training.goal,
    name: training.name,
    data: training.data,
    steps: training.steps,
    rank: training.rank,
    learningRate: training.learningRate,
    merge: training.merge,
    aim: training.aim ?? ("learn" as const),
    // A plan is for the model as it stood. Once the model has changed, it needs a new one.
    current: (model.head ?? null) === training.at,
    // How many steps were taken, and the loss at each. For a forgetting, the loss is the
    // error on the text to forget, and beside it the error on ordinary text at each step.
    taken: training.losses.length,
    losses: training.losses,
    ordinaryLosses: training.ordinaryLosses ?? [],
    heldBack: training.heldBack ?? null,
    ordinary: training.ordinary ?? null,
    stopAsked: training.stopAsked === true,
  };
}

async function newest(ctx: QueryCtx, model: Doc<"models">) {
  const [training] = await ctx.db
    .query("trainings")
    .withIndex("by_model", (q) => q.eq("model", model._id))
    .order("desc")
    .take(1);
  return training ? seen(training, model) : null;
}

/** A model's newest training, for the person. */
export const latest = personQuery({
  args: { model: v.id("models") },
  handler: async (ctx, args) => await newest(ctx, await theirModel(ctx, ctx.person.id, args.model)),
});

/** The same, for the doctor's tools. */
export const latestFor = serverQuery({
  args: { person: v.string(), model: v.id("models") },
  handler: async (ctx, args) => await newest(ctx, await theirModel(ctx, args.person, args.model)),
});

/** The adapters that were trained and kept beside a model's weights, newest first. */
export const beside = personQuery({
  args: { model: v.id("models") },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, ctx.person.id, args.model);
    const trainings = await ctx.db
      .query("trainings")
      .withIndex("by_model", (q) => q.eq("model", model._id))
      .order("desc")
      .take(MOST_KEPT * 2);
    const apart = trainings.filter((training) => training.state === "trained" && !training.merge);
    return apart.map((training) => seen(training, model));
  },
});

/** Where a running training stands, for the job that runs it. */
export const standing = serverQuery({
  args: { person: v.string(), training: v.id("trainings"), run: v.string() },
  handler: async (ctx, args) => {
    const training = await theirTraining(ctx, args.person, args.training);
    const model = await ctx.db.get(training.model);
    const table = model?.table;
    return {
      // Whether this job still holds the table for it, at work. If not, it takes no more
      // steps.
      held: heldBy(model, training, args.run),
      // Whether the table is still this job's for this training, at work or with what it
      // staged. If not, the work was taken off the table, and nothing of it is kept.
      mine: table?.training === training._id && table.run === args.run,
      taken: training.losses.length,
      adapter: training.adapter ?? null,
      optimizer: training.optimizer ?? null,
      // How its attention is computed, where the plan names it or the engine turned to one
      // by itself at the first step: every call of the training names it. Null: the
      // library's own choice.
      attention: training.attention ?? null,
      // Enough: every step was taken, or it was asked to end with what it has.
      enough: training.losses.length >= training.steps || training.stopAsked === true,
    };
  },
});

/**
 * Writes down the steps a job took: the loss at each, and where the adapter stands after
 * them. Only the job that holds the table for this training, and only steps that follow
 * the ones written down. Answers with whether they were written.
 */
export const progress = serverMutation({
  args: {
    person: v.string(),
    training: v.id("trainings"),
    run: v.string(),
    // How many steps had been taken before these.
    from: v.number(),
    losses: v.array(v.number()),
    // For a forgetting: the error on ordinary text at each of the same steps.
    ordinaryLosses: v.optional(v.array(v.number())),
    adapter: v.string(),
    optimizer: v.string(),
    // The attention the engine turned to by itself where the first step gave no number:
    // every later call of the training names it. Said only of the first steps, and only
    // where the plan named none.
    attention: v.optional(attention),
  },
  handler: async (ctx, args) => {
    const training = await theirTraining(ctx, args.person, args.training);
    const model = await ctx.db.get(training.model);
    if (!heldBy(model, training, args.run)) return false;
    // Steps that were written already, by a step of the job that ran twice.
    if (args.from !== training.losses.length) return false;
    if (args.attention !== undefined && (args.from !== 0 || training.attention !== undefined)) {
      throw new ConvexError("The engine turns to an attention of its own only at a first step.");
    }
    const forget = training.aim === "forget";
    const ordinary = args.ordinaryLosses;
    if (
      args.losses.length === 0 ||
      training.losses.length + args.losses.length > training.steps ||
      args.losses.some((loss) => !Number.isFinite(loss)) ||
      // A forgetting says how ordinary text went at each step, and only a forgetting does.
      forget !== (ordinary !== undefined) ||
      (ordinary !== undefined &&
        (ordinary.length !== args.losses.length ||
          ordinary.some((loss) => !Number.isFinite(loss)))) ||
      !SHA256.test(args.adapter) ||
      !SHA256.test(args.optimizer)
    ) {
      throw new ConvexError("These are not steps of this training.");
    }
    await ctx.db.patch(training._id, {
      losses: [...training.losses, ...args.losses],
      ...(ordinary ? { ordinaryLosses: [...(training.ordinaryLosses ?? []), ...ordinary] } : {}),
      adapter: args.adapter,
      optimizer: args.optimizer,
      ...(args.attention ? { attention: args.attention } : {}),
    });
    return true;
  },
});

// The most answers a training tells before and after, and the longest each is kept.
const MOST_ANSWERS = 3;
const MOST_SAID = 300;

/**
 * Says that a training is over, and how. "trained": an adapter was learned, and what was
 * measured on the rows held back comes with it. "failed": it came to nothing.
 */
export const ended = serverMutation({
  args: {
    person: v.string(),
    training: v.id("trainings"),
    run: v.string(),
    as: v.union(v.literal("trained"), v.literal("failed")),
    heldBack: v.optional(
      v.object({ without: v.number(), with: v.number(), merged: v.union(v.number(), v.null()) }),
    ),
    // For a forgetting: the same, on ordinary text.
    ordinary: v.optional(
      v.object({ without: v.number(), with: v.number(), merged: v.union(v.number(), v.null()) }),
    ),
    // How the model ran, as the engine said it at the end. Left out by an engine from
    // before it said so.
    ran: v.optional(ran),
    // For a teaching: how many rows it trained on and held back, and how the model went on
    // from a few held-back rows before and after. Made plain before it is kept.
    rows: v.optional(v.object({ trained: v.number(), heldBack: v.number() })),
    answers: v.optional(
      v.array(v.object({ prompt: v.string(), before: v.string(), after: v.string() })),
    ),
    // For a teaching of an image model: the pictures it made before and after, each put in
    // the records' storage by the job just before, and named to them (`pictureStored`). A
    // side is `null` where the model's own safety checker withheld that picture.
    pictures: v.optional(
      v.array(
        v.object({
          caption: v.string(),
          before: v.union(v.id("_storage"), v.null()),
          after: v.union(v.id("_storage"), v.null()),
        }),
      ),
    ),
  },
  handler: async (ctx, args) => {
    const training = await theirTraining(ctx, args.person, args.training);
    const named = storedOf(args.pictures);
    if (training.run !== args.run || training.state !== "running") {
      // The same end again, from a step that ran twice: what it names that no training
      // keeps is not left behind in the storage.
      const kept = new Set<string>(storedOf(training.pictures));
      await letPicturesGo(
        ctx,
        named.filter((id) => !kept.has(id)),
      );
      return false;
    }
    // Whatever happens below, what the job put in the storage and does not name as kept
    // goes: every picture it put there was named to the records as it was put there.
    const uploaded = training.uploaded ?? [];
    const letGo = async (keep: string[] = []) => {
      await letPicturesGo(
        ctx,
        [...uploaded, ...named].filter((id) => !keep.includes(id)),
      );
      await ctx.db.patch(training._id, { uploaded: undefined });
    };
    if (args.as === "trained") {
      const measured = args.heldBack;
      if (!measured || training.losses.length === 0 || !training.adapter) {
        throw new ConvexError("A training that learned something says what it measured.");
      }
      // A forgetting says what it did to ordinary text too, and only a forgetting does.
      if ((training.aim === "forget") !== (args.ordinary !== undefined)) {
        throw new ConvexError(
          "A forgetting says what it measured on ordinary text, and only a forgetting does.",
        );
      }
      // What was taken off the table keeps nothing: a training counts as trained only
      // while its job still has the table. Merged, what it learned lies staged there by
      // then. Kept beside the weights, the job is still at work and has staged nothing.
      const table = (await ctx.db.get(training.model))?.table;
      const state = training.merge ? "staged" : "working";
      if (table?.training !== training._id || table.run !== args.run || table.state !== state) {
        await letGo();
        return false;
      }
      if (args.answers && args.answers.length > MOST_ANSWERS) {
        throw new ConvexError(`A training tells at most ${MOST_ANSWERS} answers before and after.`);
      }
      // Pictures are kept only where each is a small JPEG of a teaching of an image model,
      // three at most. Others are taken away here, and the training is kept without them: a
      // refusal would undo taking them away, and leave them behind in the storage.
      let pictures = args.pictures;
      if (pictures) {
        let proper =
          pictures.length <= MOST_PICTURES &&
          training.data.image !== undefined &&
          named.every((id) => uploaded.includes(id)) &&
          new Set(named).size === named.length;
        for (const id of named) {
          const file = await ctx.db.system.get("_storage", id);
          proper &&= file?.contentType === "image/jpeg" && file.size <= LARGEST_PICTURE;
        }
        if (!proper) pictures = undefined;
      }
      await letGo(pictures ? named : []);
      await ctx.db.patch(training._id, {
        state: "trained",
        heldBack: measured,
        ...(args.ordinary ? { ordinary: args.ordinary } : {}),
        ...(args.ran
          ? {
              ran: {
                library: cleaned(args.ran.library, 60),
                precision: cleaned(args.ran.precision, 30),
                attention: cleaned(args.ran.attention, 40),
              },
            }
          : {}),
        ...(args.rows ? { rows: args.rows } : {}),
        ...(args.answers
          ? {
              answers: args.answers.map((each) => ({
                prompt: cleaned(each.prompt, MOST_SAID),
                before: cleaned(each.before, MOST_SAID),
                after: cleaned(each.after, MOST_SAID),
              })),
            }
          : {}),
        ...(pictures
          ? {
              pictures: pictures.map((each) => ({
                caption: cleaned(each.caption, MOST_SAID),
                before: each.before,
                after: each.after,
              })),
            }
          : {}),
      });
    } else {
      await letGo();
      await ctx.db.patch(training._id, { state: "failed" });
    }
    return true;
  },
});

/** The pictures of a teaching that are in the storage: none for a side that was withheld. */
function storedOf(
  pictures: { before: Id<"_storage"> | null; after: Id<"_storage"> | null }[] | undefined,
): Id<"_storage">[] {
  return (pictures ?? []).flatMap((each) =>
    [each.before, each.after].filter((id): id is Id<"_storage"> => id !== null),
  );
}

/** Takes pictures away from the records' storage: those that are there. */
async function letPicturesGo(ctx: MutationCtx, ids: string[]) {
  for (const id of new Set(ids)) {
    const there = await ctx.db.system.get("_storage", id as Id<"_storage">);
    if (there) await ctx.storage.delete(there._id);
  }
}

/**
 * Takes away the pictures of a training: those it kept, and those its job put in the
 * storage and it did not keep. Called where a training goes (removal.ts, and an old plan
 * that came to nothing).
 */
export async function letTheTrainingsPicturesGo(ctx: MutationCtx, training: Doc<"trainings">) {
  await letPicturesGo(ctx, [...storedOf(training.pictures), ...(training.uploaded ?? [])]);
}

/**
 * Names to the records one picture the job of a running teaching of an image model just put
 * in their storage, so that it is never left behind: kept where `ended` names it, and taken
 * away otherwise. Refused, and the picture taken away, past what one teaching makes.
 */
export const pictureStored = serverMutation({
  args: {
    person: v.string(),
    training: v.id("trainings"),
    run: v.string(),
    picture: v.id("_storage"),
  },
  handler: async (ctx, args) => {
    const training = await theirTraining(ctx, args.person, args.training);
    const uploaded = training.uploaded ?? [];
    const proper =
      training.run === args.run &&
      training.state === "running" &&
      training.data.image !== undefined &&
      uploaded.length < MOST_UPLOADED;
    if (!proper) {
      await letPicturesGo(ctx, [args.picture]);
      return false;
    }
    if (!uploaded.includes(args.picture)) {
      await ctx.db.patch(training._id, { uploaded: [...uploaded, args.picture] });
    }
    return true;
  },
});

/**
 * Where the job of a running teaching of an image model puts one picture it made: an
 * address of the records' own file storage, good for one upload. The job names what it put
 * there at once (`pictureStored`).
 */
export const pictureUpload = serverMutation({
  args: { person: v.string(), training: v.id("trainings"), run: v.string() },
  handler: async (ctx, args) => {
    const training = await theirTraining(ctx, args.person, args.training);
    if (training.run !== args.run || training.state !== "running") return null;
    if (training.data.image === undefined) return null;
    return await ctx.storage.generateUploadUrl();
  },
});

/** The training that is running at a model's operating table, if one is. */
async function askToStop(ctx: QueryCtx, model: Doc<"models">) {
  const id = model.table?.training;
  const training = id ? await ctx.db.get(id) : null;
  return training?.state === "running" ? training : null;
}

/**
 * Asks a running training to end after the steps it is at. What it learned is kept, and
 * then goes the way the training was planned to go. It changes nothing in the model, so
 * it needs no yes.
 */
export const stopFor = serverMutation({
  args: { person: v.string(), model: v.id("models") },
  handler: async (ctx, args) => {
    const training = await askToStop(ctx, await theirModel(ctx, args.person, args.model));
    if (!training) return false;
    await ctx.db.patch(training._id, { stopAsked: true });
    return true;
  },
});
