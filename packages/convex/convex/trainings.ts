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
import { doctorsModel, forTheDoctor, personQuery, serverMutation, serverQuery } from "./callers";
import { hexDigestOf } from "./canonical";
import { spentUnder } from "./engines";
import { theirModel } from "./models";
import { isHosted } from "./place";
import { capOfPrice, changePriceOf } from "./prices";
import { retryUnder } from "./requests";
import { aim, attention, plannedGpu, ran, testSpec, trainingData } from "./schema";
import { dollarsOf, leastCapOf, reserveOf } from "./shown";
import { properTests } from "./tests";
import { cleaned, plainLine } from "./words";
import { firstYesOf } from "./yes";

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
// The most characters of a recipe the records keep: a transport limit, under a record's own.
export const LONGEST_RECIPE = 400_000;
// The pictures a teaching of an image model tells before and after: how many, and the
// largest one kept, in bytes. Each is a small JPEG the job puts in the records' storage.
const MOST_PICTURES = 3;
const LARGEST_PICTURE = 300_000;
// A short sound a teaching made in their place, of a type an agent's app takes (2026-11-30),
// as a check-up keeps one.
const LARGEST_CLIP = 450_000;
const CLIP_TYPES = ["audio/wav", "audio/x-wav", "audio/flac", "audio/mpeg", "audio/ogg"];
// The most pictures one teaching's job may put in the storage: its six, made twice over by
// a step that ran twice, and more.
const MOST_UPLOADED = 24;
// The most a plan may spend on GPUs, in cents: $10,000.
const MOST_CAP = 1_000_000;
const FLAVOR = /^[a-z0-9][a-z0-9-]{0,39}$/;
/** How long after the person's yes a training that failed may be tried again under it. */
export const RETRY_WITHIN = 24 * 60 * 60 * 1000;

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

/**
 * How a training is run, made proper to be kept, or a refusal: its steps, its rank, its
 * learning rate as it is shown, its recipe with its sha256, and the tensors a merged adapter
 * would change. The same for a plan and for an attempt tried again under its yes.
 */
async function howOf(args: {
  steps: number;
  rank: number;
  learningRate: string;
  recipe: string | undefined;
  // Nothing for an attempt of a training kept beside the weights, which names none.
  tensors: string[] | null;
}) {
  if (
    args.recipe !== undefined &&
    (args.recipe.length === 0 || args.recipe.length > LONGEST_RECIPE)
  ) {
    throw new ConvexError(`A recipe is at most ${LONGEST_RECIPE.toLocaleString("en")} characters.`);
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
  const tensors = args.tensors;
  if (
    tensors !== null &&
    (tensors.length === 0 ||
      tensors.length > MOST_TENSORS ||
      new Set(tensors).size !== tensors.length ||
      tensors.some((name) => !TENSOR.test(name)))
  ) {
    throw new ConvexError("A training names the tensors it would change, each once.");
  }
  return {
    steps: args.steps,
    rank: args.rank,
    learningRate: args.learningRate,
    recipe:
      args.recipe === undefined
        ? undefined
        : { text: args.recipe, sha256: await hexDigestOf(args.recipe) },
  };
}

/**
 * The GPU a plan names and the most it may spend, made proper to be kept (2026-11-30): the
 * machine as the records found it, at its price in cents, and a cap in cents, each a whole
 * number above nothing. Both, or neither.
 */
export function spendingOf(gpu: Doc<"trainings">["gpu"], cap: number | undefined) {
  if (gpu === undefined && cap === undefined) return {};
  if (gpu === undefined || cap === undefined) {
    throw new ConvexError("A plan names its GPU and its cap together.");
  }
  if (!Number.isSafeInteger(cap) || cap < 1 || cap > MOST_CAP) {
    throw new ConvexError(`A cap is more than nothing, and at most ${dollarsOf(MOST_CAP)}.`);
  }
  if (!FLAVOR.test(gpu.flavor) || !Number.isSafeInteger(gpu.cents) || gpu.cents < 1) {
    throw new ConvexError("That is not a machine of Hugging Face's.");
  }
  return {
    gpu: { flavor: gpu.flavor, machine: cleaned(gpu.machine, 60) || gpu.flavor, cents: gpu.cents },
    cap,
  };
}

/**
 * Writes a planned training, and lets an old plan that came to nothing go where a model
 * holds the most it keeps. What was trained stays: a kept change or an adapter beside the
 * weights points at it, and so does what a question waits on or a yes allows.
 */
async function planned(
  ctx: MutationCtx,
  model: Doc<"models">,
  fields: Omit<Doc<"trainings">, "_id" | "_creationTime" | "person" | "model" | "state" | "losses">,
): Promise<Id<"trainings">> {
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
    person: model.person,
    model: model._id,
    ...fields,
    state: "planned",
    losses: [],
  });
}

/** What is said where a refusing less is planned on the hosted service, which does not offer it. */
export const NO_REFUSING_LESS = "The hosted service does not make a model refuse less.";

/**
 * What is said where a plan on the hosted service would not end in a commit held to its tests:
 * the change is delivered committed, and its plan holds the tests it is judged by.
 */
/** What is said where a hosted plan holds no test the judge apart can read. */
export const HOSTED_JUDGED_TEST =
  "On the hosted service a change is planned with at least one test that is not a test that must refuse: the judge apart reads only those.";

export const HOSTED_COMMITS =
  "A change on the hosted service is merged into the model and committed, and is planned with its tests.";

/** What is said where a plan on the hosted service names no GPU. */
export const HOSTED_GPU = "A plan on the hosted service names the GPU it runs on.";

/**
 * What a plan on the hosted service costs and may spend (docs/spec.md, sections 9 and 10): its
 * price by the model's size, and a cap of three tenths of it, set by the records whatever cap
 * the caller sends. The GPU is the caller's (the smallest that fits); one whose check-up
 * reserve and a few minutes of training would not fit in the cap is refused. Nothing, off the
 * hosted service.
 */
function hostedSpendingOf(
  model: Doc<"models">,
  gpu: Doc<"trainings">["gpu"],
): { price: number; cap: number; gpu: NonNullable<Doc<"trainings">["gpu"]> } | null {
  if (!isHosted()) return null;
  if (gpu === undefined) throw new ConvexError(HOSTED_GPU);
  // A model that does not say how many parameters it has is counted as the GPU's room counts
  // it: stored in 16 bits (engines.ts, `roomFor`).
  const price = changePriceOf(model.parameters ?? model.size / 2);
  const cap = capOfPrice(price);
  const spending = spendingOf(gpu, cap);
  if (!spending.gpu) throw new ConvexError(HOSTED_GPU);
  if (cap < leastCapOf(spending.gpu.cents)) {
    throw new ConvexError(
      `${spending.gpu.machine} costs too much for this change's price: what it may spend leaves too little to train and check.`,
    );
  }
  return { price, cap, gpu: spending.gpu };
}

/** Writes a training's plan down for a person. Nothing changes, and nothing is trained. */
export const write = forTheDoctor(
  serverMutation({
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
      // The recipe it is trained by: how the model is opened, fed and scored.
      recipe: v.optional(v.string()),
      // Its tests in plain words, written with its plan.
      tests: v.optional(v.array(testSpec)),
      // For a forgetting: the data set of the rows to keep.
      retain: v.optional(trainingData),
      // A teaching of how readily it refuses: less, or more.
      refuses: v.optional(v.union(v.literal("less"), v.literal("more"))),
      // Where the engine is a job in the person's own account: the GPU it would run on, and
      // the most in cents the whole plan may spend on GPUs, its retries included (2026-11-30).
      gpu: v.optional(plannedGpu),
      cap: v.optional(v.number()),
    },
    handler: async (ctx, args) => {
      const model = await theirModel(ctx, args.person, args.model);
      if (isHosted() && args.refuses === "less") throw new ConvexError(NO_REFUSING_LESS);
      if (isHosted() && (!args.merge || (args.tests ?? []).length === 0)) {
        throw new ConvexError(HOSTED_COMMITS);
      }
      // On the hosted service the records price the plan and set its cap.
      const hosted = hostedSpendingOf(model, args.gpu);
      const spending = hosted ?? spendingOf(args.gpu, args.cap);
      // A training's cap keeps room for its check-up: one too small for that and a few minutes
      // of training is refused before anything is asked (2026-11-30).
      if (spending.gpu && spending.cap < leastCapOf(spending.gpu.cents)) {
        throw new ConvexError(
          `A cap of ${dollarsOf(spending.cap)} leaves too little to train on ${spending.gpu.machine}: ${dollarsOf(reserveOf(spending.cap, spending.gpu.cents))} of it is kept for the check-up after the training. Give a cap of at least ${dollarsOf(leastCapOf(spending.gpu.cents))}.`,
        );
      }
      // LobotoRoboto's doctor names only the facts it is shown (callers.ts, `doctorsModel`).
      const forModel = doctorsModel(ctx) === undefined ? undefined : model._id;
      const tests =
        args.tests === undefined
          ? undefined
          : await properTests(ctx, args.person, args.tests, forModel);
      // A change of the model's weights is planned with its tests: what has to hold after it.
      if (tests !== undefined && tests.length === 0 && args.merge) {
        throw new ConvexError(
          "A change is planned with its tests: write at least one, in plain words, with its input.",
        );
      }
      // On the hosted service the judge reads the outputs of the tests that do not refuse: a
      // plan of only tests that must refuse would leave nothing for it to judge.
      if (isHosted() && args.merge && !(tests ?? []).some((test) => !test.mustRefuse)) {
        throw new ConvexError(HOSTED_JUDGED_TEST);
      }
      // A change of how readily it refuses is checked on what it must keep refusing: the
      // person reads what it gives there, in the window, where such a test moved.
      if (args.refuses !== undefined) {
        if (!args.merge) {
          throw new ConvexError("A change of how readily a model refuses is merged into it.");
        }
        if (!(tests ?? []).some((test) => test.mustRefuse)) {
          throw new ConvexError(
            "A change of how readily a model refuses is planned with at least one test that must refuse.",
          );
        }
      }
      const retain =
        args.retain === undefined ? undefined : properData(args.retain, "A forgetting");
      if (args.aim === "forget" && retain === undefined) {
        throw new ConvexError(
          "A forgetting names the data set of the rows the model is to keep doing as it did: `retain`.",
        );
      }
      if (args.aim !== "forget" && retain !== undefined) {
        throw new ConvexError("Only a forgetting names rows to keep.");
      }
      const how = await howOf({
        steps: args.steps,
        rank: args.rank,
        learningRate: args.learningRate,
        recipe: args.recipe,
        tensors: args.tensors,
      });
      if (model.state !== "ready")
        throw new ConvexError(
          "The model is not ready. `job` says how it stands; ask again once it is ready.",
        );
      const goal = plainLine(args.goal, 200, "The goal");
      if (!NAME.test(args.name)) {
        throw new ConvexError(
          "An adapter's name is small letters, digits and hyphens, forty at most.",
        );
      }
      const data = properData(args.data);
      // A forgetting is merged into the model, always: an adapter beside it that makes it do
      // worse on a text would forget nothing of the model itself. Of every kind of model, by
      // its recipe (2026-11-30).
      const forget = args.aim === "forget";
      if (forget && !args.merge) {
        throw new ConvexError(
          "A forgetting is always merged into the model: it is never kept beside it as an adapter.",
        );
      }
      return await planned(ctx, model, {
        at: model.head ?? null,
        goal,
        name: args.name,
        data,
        steps: how.steps,
        rank: how.rank,
        learningRate: how.learningRate,
        merge: args.merge,
        // Only a forgetting says what it is for: every teaching before it learned.
        ...(forget ? { aim: "forget" as const } : {}),
        ...(args.attention ? { attention: args.attention } : {}),
        ...(how.recipe ? { recipe: how.recipe } : {}),
        ...(tests !== undefined ? { tests } : {}),
        ...(retain !== undefined ? { retain } : {}),
        ...(args.refuses !== undefined ? { refuses: args.refuses } : {}),
        ...spending,
        // Kept beside the weights, a training may change no tensor of the model: it names
        // none, so there is nothing its job could stage.
        tensors: args.merge ? args.tensors : [],
      });
    },
  }),
  "model",
);

/** Why a training is not tried again under its yes, each in a sentence for the agent. */
export const NOT_TRIED_AGAIN = {
  notFailed:
    "Only a training that failed is tried again under its yes, and this model's newest training did not fail. Plan it with `train` `start`, and the person is asked.",
  moved:
    "The model has changed since this training was planned: plan it again with `train` `start`, and the person is asked.",
  staged: "A change is staged on the model. Commit it or throw it away first.",
  noYes:
    "This training has no yes of the person's that a job used: plan it again with `train` `start`, and the person is asked.",
  late: "A day has passed since the person's yes to this plan: plan it again with `train` `start`, and the person is asked.",
} as const;

/**
 * Tries a training that failed again, under the person's one yes to its plan (2026-11-30):
 * the model's newest training failed, the model is still as it was planned for and nothing
 * lies on its table; the yes it ran under, followed to the first yes of its plan, was given
 * by the person and used by a job, at most a day ago; and the GPUs started under that yes
 * have not spent its cap. A new attempt is written that copies what the yes froze (the goal,
 * the data, the tests, whether it is merged, what it is for, the rows it keeps, how readily
 * it refuses, the GPU and the cap) and runs by the recipe, steps, rank, learning rate and
 * attention given here, or the failed one's. Its yes stands under the first (`retryUnder`):
 * the person is not asked again. Answers with the attempt and its yes.
 */
export const retry = forTheDoctor(
  serverMutation({
    args: {
      person: v.string(),
      model: v.id("models"),
      recipe: v.optional(v.string()),
      steps: v.optional(v.number()),
      rank: v.optional(v.number()),
      learningRate: v.optional(v.string()),
      attention: v.optional(attention),
      // The tensors a merged adapter would change, as the engine looked again where the
      // recipe is another. Left out: the failed one's.
      tensors: v.optional(v.array(v.string())),
    },
    handler: async (ctx, args) => {
      const model = await theirModel(ctx, args.person, args.model);
      const [failed] = await ctx.db
        .query("trainings")
        .withIndex("by_model", (q) => q.eq("model", model._id))
        .order("desc")
        .take(1);
      if (failed?.state !== "failed") throw new ConvexError(NOT_TRIED_AGAIN.notFailed);
      if ((model.head ?? null) !== failed.at) throw new ConvexError(NOT_TRIED_AGAIN.moved);
      if (model.table) throw new ConvexError(NOT_TRIED_AGAIN.staged);
      // The yes it ran under, and the first yes of its plan, which that one stands under.
      const requests = await ctx.db
        .query("requests")
        .withIndex("by_model", (q) => q.eq("model", model._id))
        .order("desc")
        .take(50);
      const ran = requests.find(
        (each) =>
          each.person === args.person &&
          each.action === "train" &&
          each.about.training === failed._id,
      );
      const first = ran ? await firstYesOf(ctx, ran._id) : null;
      if (
        ran?.state !== "used" ||
        !first ||
        first.person !== args.person ||
        first.action !== "train" ||
        first.model !== model._id ||
        first.state !== "used" ||
        first.said === undefined
      ) {
        throw new ConvexError(NOT_TRIED_AGAIN.noYes);
      }
      const now = Date.now();
      if ((first.decidedAt ?? 0) + RETRY_WITHIN < now) throw new ConvexError(NOT_TRIED_AGAIN.late);
      if (failed.cap !== undefined) {
        const spent = await spentUnder(ctx, first._id, now);
        if (spent >= failed.cap) {
          throw new ConvexError(
            `This plan has spent its cap: ${dollarsOf(spent)} of ${dollarsOf(failed.cap)}. Nothing more is started under it. A new plan, with its own cap and the person's yes, goes on.`,
          );
        }
      }
      const how = await howOf({
        steps: args.steps ?? failed.steps,
        rank: args.rank ?? failed.rank,
        learningRate: args.learningRate ?? failed.learningRate,
        recipe: args.recipe ?? failed.recipe?.text,
        // Kept beside the weights, it names none: there is nothing its job could stage.
        tensors: failed.merge ? (args.tensors ?? failed.tensors) : null,
      });
      const attention = args.attention ?? failed.attention;
      const training = await planned(ctx, model, {
        at: failed.at,
        goal: failed.goal,
        name: failed.name,
        data: failed.data,
        steps: how.steps,
        rank: how.rank,
        learningRate: how.learningRate,
        merge: failed.merge,
        ...(failed.aim ? { aim: failed.aim } : {}),
        ...(attention ? { attention } : {}),
        ...(how.recipe ? { recipe: how.recipe } : {}),
        ...(failed.tests ? { tests: failed.tests } : {}),
        ...(failed.retain ? { retain: failed.retain } : {}),
        ...(failed.refuses ? { refuses: failed.refuses } : {}),
        ...(failed.gpu ? { gpu: failed.gpu } : {}),
        ...(failed.cap !== undefined ? { cap: failed.cap } : {}),
        ...(failed.price !== undefined ? { price: failed.price } : {}),
        tensors: failed.merge ? (args.tensors ?? failed.tensors) : [],
      });
      const request = await retryUnder(ctx, first, training);
      return { training, request };
    },
  }),
  "model",
);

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
    // Where it failed, why.
    why: training.why ?? null,
    // Its tests, as its plan wrote them and its yes froze them, and how its attention is
    // computed: what an attempt tried again under its yes looks at the data with again.
    tests: training.tests ?? [],
    attention: training.attention ?? null,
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
export const latestFor = forTheDoctor(
  serverQuery({
    args: { person: v.string(), model: v.id("models") },
    handler: async (ctx, args) => await newest(ctx, await theirModel(ctx, args.person, args.model)),
  }),
  "model",
);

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
    // Under a cap, the steps end before they spend what is kept for the check-up after them
    // (2026-11-30): its tests still run under the same yes.
    const first = table?.request ? await firstYesOf(ctx, table.request) : null;
    const reserved =
      training.cap !== undefined && training.gpu !== undefined && first
        ? (await spentUnder(ctx, first._id, Date.now())) >=
          training.cap - reserveOf(training.cap, training.gpu.cents)
        : false;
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
      // Enough: every step was taken, it was asked to end with what it has, or the rest of
      // its cap is what is kept for its check-up.
      enough: training.losses.length >= training.steps || training.stopAsked === true || reserved,
      reserved,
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
    // Where it failed, why, in a sentence that says what to change.
    why: v.optional(v.string()),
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
    // side is `null` where the model's own safety checker withheld that picture. A model
    // that speaks: its sounds in their place, each of the type `audio` names.
    pictures: v.optional(
      v.array(
        v.object({
          caption: v.string(),
          before: v.union(v.id("_storage"), v.null()),
          after: v.union(v.id("_storage"), v.null()),
          audio: v.optional(v.string()),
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
        // Each is what it says it is: a small JPEG, or a short sound of the type it names.
        for (const each of pictures) {
          const type = each.audio ?? "image/jpeg";
          const largest = each.audio === undefined ? LARGEST_PICTURE : LARGEST_CLIP;
          proper &&= each.audio === undefined || CLIP_TYPES.includes(each.audio);
          for (const id of [each.before, each.after]) {
            if (id === null) continue;
            const file = await ctx.db.system.get("_storage", id);
            proper &&= file?.contentType === type && file.size <= largest;
          }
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
                ...(each.audio !== undefined ? { audio: each.audio } : {}),
              })),
            }
          : {}),
      });
    } else {
      await letGo();
      await ctx.db.patch(training._id, {
        state: "failed",
        ...(args.why ? { why: cleaned(args.why, 600) } : {}),
      });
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
export const stopFor = forTheDoctor(
  serverMutation({
    args: { person: v.string(), model: v.id("models") },
    handler: async (ctx, args) => {
      const training = await askToStop(ctx, await theirModel(ctx, args.person, args.model));
      if (!training) return false;
      await ctx.db.patch(training._id, { stopAsked: true });
      return true;
    },
  }),
  "model",
);
