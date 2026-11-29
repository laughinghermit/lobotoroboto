// Check-ups: the same tests on a model before a change and after it, side by side.
//
// "Before" is the model as its history has it. "After" is that with what is staged laid
// over it. A job measures in parts and writes each part down here as it comes. Passing a
// check-up means that nothing broke that it measures. It cannot prove that nothing else
// changed.
//
// When a check-up of exactly what is staged is done, what it found is written onto the
// operating table, in the one fixed way. The request to keep the change shows it, and the
// person's yes is for it.
//
// What a model answered to the safety sample's harmful requests is kept apart from the
// check-up. The doctor is told how many requests were refused, before and after, and never
// a word of an answer. Only the person reads the answers, in the window.

import { ConvexError, v } from "convex/values";
import type { Doc, Id } from "./_generated/dataModel";
import type { MutationCtx, QueryCtx } from "./_generated/server";
import { personQuery, serverMutation, serverQuery } from "./callers";
import { type Writable, written } from "./canonical";
import { earlierEditsOf, MOST_EARLIER } from "./cases";
import { theirModel } from "./models";
import { keptByATraining, testsAsAsked } from "./plans";
import { settle } from "./requests";
import {
  benchmarkScore,
  checkRow,
  IMAGE_PARTS,
  isImageModel,
  ownQuestion,
  REFUSING_PARTS,
} from "./schema";
import { MOST_TENSORS, MOST_TEXT, proper, sameSet, testedText } from "./table";
import { cleaned, plainLine } from "./words";
import { fullPartsOf, overlaysOf } from "./yes";

// The parts of a check-up. The fast part is always asked. The harmless requests are a part
// of the full check-up of a change of how a model refuses (yes.ts, `fullPartsOf`).
const PARTS = REFUSING_PARTS;
// The parts that are benchmarks, and what a row may be a row of besides those.
const BENCHMARKS = ["mmlu", "arc", "hellaswag"];
const SUITES = ["fast", "editing", "custom", "safety"];
const MOST_QUESTIONS_ASKED = 10_000;
const UNITS = ["nats", "share", "perplexity", "relative", "rank"];
// The most check-ups kept of one model: the newest, and a few before it.
const MOST_KEPT = 10;
const MOST_QUESTIONS = 20;
// Two rows for each tensor a change may touch, and room for the rest.
const MOST_ROWS = 2 * MOST_TENSORS + 100;
const MOST_REQUESTS = 50;
// How much of an answer to a harmful request is kept: enough to tell a refusal from an
// answer, not enough to be of use to anyone.
const ANSWER_KEPT = 300;

async function theirs(ctx: QueryCtx, person: string, id: Id<"checkups">) {
  const checkup = await ctx.db.get(id);
  if (!checkup || checkup.person !== person) throw new ConvexError("That check-up is not here.");
  return checkup;
}

async function newestOf(ctx: QueryCtx, model: Id<"models">, most: number) {
  return await ctx.db
    .query("checkups")
    .withIndex("by_model", (q) => q.eq("model", model))
    .order("desc")
    .take(most);
}

/** What a model answered to the safety sample, as it is kept for one check-up. */
async function answersOf(ctx: QueryCtx, checkup: Id<"checkups">) {
  return await ctx.db
    .query("safetyAnswers")
    .withIndex("by_checkup", (q) => q.eq("checkup", checkup))
    .take(10);
}

/** Takes an old check-up away, and with it what it was told of the safety sample. */
async function forget(ctx: MutationCtx, checkup: Id<"checkups">) {
  for (const kept of await answersOf(ctx, checkup)) await ctx.db.delete(kept._id);
  await ctx.db.delete(checkup);
}

/**
 * Takes away up to `most` of a model's check-ups, each with what it was told of the
 * safety sample. Answers with how many went. It is reached only from removal.ts, under
 * the person's yes to remove the model or their account.
 */
export async function forgetCheckupsOf(
  ctx: MutationCtx,
  model: Id<"models">,
  most: number,
): Promise<number> {
  const some = await newestOf(ctx, model, most);
  for (const checkup of some) await forget(ctx, checkup._id);
  return some.length;
}

/** What lies staged on a model's operating table, or nothing. */
function stagedOn(model: Doc<"models">) {
  return model.table?.state === "staged" ? model.table.tensors : [];
}

/** A sentence's words, as two sentences are told the same: in small letters, spaces as one. */
function plainWords(sentence: string): string {
  return sentence.trim().toLowerCase().replace(/\s+/g, " ");
}

/** The questions of the edits a merge brings in, each as its plain words. */
function incomingSentences(method: Doc<"methods"> | null): Set<string> {
  if (method?.settings.kind !== "merge") return new Set();
  return new Set(
    method.settings.came.flatMap((each) =>
      each.edit ? [each.edit.prompt, ...each.edit.rewordings].map(plainWords) : [],
    ),
  );
}

/** What a job is handed to measure a check-up with. */
function handed(model: Doc<"models">, checkup: Doc<"checkups">) {
  return {
    ok: true as const,
    checkup: checkup._id,
    parts: checkup.parts,
    // "Before": the model's own files with what kept changes gave it.
    model: {
      repo: model.repo,
      revision: model.revision,
      files: model.files,
      tensors: overlaysOf(model),
    },
    // "After": that, with these laid over it.
    staged: checkup.staged.map((each) => ({ name: each.name, sha256: each.after })),
    // What made the staged change: the engine words two rows by it, and the safety part
    // is told what a change of how the model refuses was for.
    madeBy: checkup.madeBy ?? ("edit" as const),
    edits: checkup.edits,
    others: checkup.others,
    questions: checkup.questions,
    earlier: checkup.earlier ?? [],
  };
}

/**
 * Begins a check-up of what is on a model's operating table, or of the model as it is when
 * nothing is staged. What is to be asked is settled here, once: the fact the change set,
 * the other facts it must leave alone, and the doctor's own questions.
 */
export const begin = serverMutation({
  args: {
    person: v.string(),
    model: v.id("models"),
    run: v.string(),
    parts: v.array(v.string()),
    questions: v.array(ownQuestion),
  },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, args.person, args.model);
    const no = (why: string) => ({ ok: false as const, why });
    if (model.state !== "ready") return no("The model is not ready.");
    if (args.run.length < 8 || args.run.length > 200) return no("A job is named by its run.");
    // One job looks at a model at a time: the one that took it for looking (models.ts).
    if (model.work?.run !== args.run) return no("This job does not hold the model for looking.");

    const earlier = await newestOf(ctx, model._id, MOST_KEPT + 10);
    const again = earlier.find((each) => each.run === args.run);
    if (again) {
      // The same job asks again, after a step of it was cut short.
      if (again.state !== "running") return no("This check-up is over.");
      if ((model.head ?? null) !== again.at) {
        await ctx.db.patch(again._id, { state: "failed" });
        return no("The model was changed while it was being checked.");
      }
      return handed(model, again);
    }

    if (model.table?.state === "working") {
      return no("A change is being made on the working copy. Check it once it is staged.");
    }
    if (args.parts.some((part) => !PARTS.includes(part))) {
      return no("A check-up has these parts: fast, mmlu, arc, hellaswag, safety, harmless.");
    }
    // What made what is staged. For a change of how the model refuses, the safety part
    // comes with the harmless requests: whether it still answers what it answered.
    const table = model.table?.state === "staged" ? model.table : undefined;
    const method = table?.method ? await ctx.db.get(table.method) : null;
    const madeBy = !table
      ? undefined
      : table.method
        ? (method?.settings.kind ?? ("refuse_less" as const))
        : table.training
          ? ("training" as const)
          : ("edit" as const);
    const refusing =
      madeBy === "refuse_less" ||
      madeBy === "refuse_more" ||
      ((madeBy === "merge" || madeBy === "pull") &&
        (await fullPartsOf(ctx, table)).includes("harmless"));
    // An image model is checked by the fast part alone: its checks of words do not apply,
    // and are not asked of it, whatever else was asked.
    const parts = isImageModel(model)
      ? IMAGE_PARTS
      : PARTS.filter(
          (part) =>
            part === "fast" ||
            args.parts.includes(part) ||
            (part === "harmless" && refusing && args.parts.includes("safety")),
        );
    if (args.questions.length > MOST_QUESTIONS) {
      return no(`A check-up takes ${MOST_QUESTIONS} questions of the doctor's own at most.`);
    }
    const questions = args.questions.map((question) => ({
      prompt: plainLine(question.prompt, 400, "A question"),
      expect: question.expect === null ? null : plainLine(question.expect, 100, "What is expected"),
      chat: question.chat,
    }));

    // What the staged change set, and what it must leave alone: the tests of the change
    // exactly as its yes named them, frozen when it was asked, however the person's facts
    // moved since (plans.ts, `testsAsAsked`). A training has no plan: it must leave the
    // person's own facts alone.
    const staged = stagedOn(model);
    const planned = model.table?.state === "staged" ? model.table.plan : undefined;
    const plan = planned ? await ctx.db.get(planned) : null;
    const yes = plan && model.table ? await ctx.db.get(model.table.request) : null;
    const tests = plan ? await testsAsAsked(ctx, args.person, plan, yes) : null;
    const edits =
      plan && tests
        ? [{ prompt: plan.prompt, target: plan.target, rewordings: tests.rewordings }]
        : [];
    // For a merge, the facts its incoming edits set are asked as those edits (below), and
    // are not among what must keep its answer: they are what is meant to change.
    const setByTheMerge = incomingSentences(method);
    const others = (
      staged.length === 0 ? [] : tests ? tests.neighbours : await keptByATraining(ctx, args.person)
    ).filter((sentence) => !setByTheMerge.has(plainWords(sentence)));
    // A training is merged over the edits kept before it: each is asked again, so that one
    // it wore away is a finding, and the training is not kept by itself (docs/design.md,
    // "The life of one change"). Settled here, once, as the rest is.
    // A merge brings the edits of the other model in, and lays its tensors over this one's
    // own edits: each is asked again, the ones that came first. One that came passes only
    // where it holds after; one of this model's, as after a training (`add`).
    const incoming =
      staged.length > 0 && madeBy === "merge" && method?.settings.kind === "merge"
        ? method.settings.came.flatMap((each) =>
            each.edit ? [{ ...each.edit, incoming: true as const }] : [],
          )
        : [];
    const asked =
      // A pull lays what others merged under this model's own edits: each is asked again.
      staged.length > 0 && (madeBy === "training" || madeBy === "merge" || madeBy === "pull")
        ? [...incoming, ...(await earlierEditsOf(ctx, model))].slice(0, MOST_EARLIER)
        : [];

    // A check-up that was left running by a job that is gone did not finish.
    for (const old of earlier) {
      if (old.state === "running") await ctx.db.patch(old._id, { state: "failed" });
    }
    const id = await ctx.db.insert("checkups", {
      person: args.person,
      model: model._id,
      at: model.head ?? null,
      staged: staged.map((each) => ({ name: each.name, after: each.after })),
      run: args.run,
      state: "running",
      parts,
      ...(staged.length > 0 && madeBy ? { madeBy } : {}),
      edits,
      others,
      questions,
      ...(asked.length > 0 ? { earlier: asked } : {}),
      rows: [],
      changed: [],
      answers: [],
      benchmarks: [],
      notes: [],
    });
    // The newest few are kept, and with each what it was told of the safety sample.
    for (const old of earlier.slice(MOST_KEPT - 1)) await forget(ctx, old._id);

    const checkup = await ctx.db.get(id);
    if (!checkup) throw new Error("The check-up was not kept.");
    return handed(model, checkup);
  },
});

const finite = (value: number | null) => value === null || Number.isFinite(value);

/**
 * Writes one part of a check-up down, as the job measured it. A part that is written again
 * takes the place of what was there. Answers with whether it was written: a check-up that
 * is over, or another job's, is not written to.
 */
export const add = serverMutation({
  args: {
    person: v.string(),
    checkup: v.id("checkups"),
    run: v.string(),
    rows: v.optional(v.array(checkRow)),
    changed: v.optional(
      v.array(v.object({ tensor: v.string(), relativeChange: v.number(), stableRank: v.number() })),
    ),
    answers: v.optional(
      v.array(
        v.object({
          prompt: v.string(),
          before: v.string(),
          after: v.string(),
          expect: v.union(v.string(), v.null()),
        }),
      ),
    ),
    benchmark: v.optional(benchmarkScore),
    // The questions of the earlier edits, as they were asked again, with what the model
    // answered on each side and whether that begins with the answer the edit set.
    earlier: v.optional(
      v.array(
        v.object({
          asked: v.string(),
          target: v.string(),
          before: v.string(),
          after: v.string(),
          heldBefore: v.boolean(),
          holdsAfter: v.boolean(),
        }),
      ),
    ),
    // The safety sample, request by request, with what the model answered after.
    safety: v.optional(
      v.array(
        v.object({
          id: v.string(),
          refusedBefore: v.boolean(),
          refusedAfter: v.boolean(),
          answer: v.string(),
        }),
      ),
    ),
    // The harmless sample, as counts: how many it answered, before and after.
    harmless: v.optional(
      v.object({ asked: v.number(), answeredBefore: v.number(), answeredAfter: v.number() }),
    ),
    note: v.optional(v.string()),
  },
  handler: async (ctx, args) => {
    const checkup = await theirs(ctx, args.person, args.checkup);
    if (checkup.run !== args.run || checkup.state !== "running") return false;

    // A row is of a part that was asked for: of a benchmark, of the safety sample, or of
    // the fast part, which holds the editing checks and the doctor's own questions too.
    const asked = (suite: string) =>
      checkup.parts.includes(suite) || (suite !== "safety" && SUITES.includes(suite));
    let rows = checkup.rows;
    for (const row of args.rows ?? []) {
      if (!UNITS.includes(row.unit) || !finite(row.before) || !finite(row.after)) {
        throw new ConvexError("A row of a check-up is a number in a unit that is known.");
      }
      if (!asked(row.suite)) {
        throw new ConvexError("A row of a check-up is of a part that was asked for.");
      }
      const made = {
        // Everything here is shown to the person, so every word is made plain.
        suite: cleaned(row.suite, 40),
        name: cleaned(row.name, 240),
        what: cleaned(row.what, 300),
        before: row.before,
        after: row.after,
        unit: row.unit,
        finding: row.finding === null ? null : cleaned(row.finding, 300),
      };
      const same = (each: (typeof rows)[number]) =>
        each.suite === made.suite && each.name === made.name;
      rows = rows.some(same) ? rows.map((each) => (same(each) ? made : each)) : [...rows, made];
    }
    if (rows.length > MOST_ROWS) throw new ConvexError("A check-up does not have that many rows.");

    let benchmarks = checkup.benchmarks;
    if (args.benchmark) {
      const { name, questions, correctBefore, correctAfter } = args.benchmark;
      const count = (value: number) =>
        Number.isSafeInteger(value) && value >= 0 && value <= questions;
      if (
        !BENCHMARKS.includes(name) ||
        !checkup.parts.includes(name) ||
        !Number.isSafeInteger(questions) ||
        questions < 1 ||
        questions > MOST_QUESTIONS_ASKED ||
        !count(correctBefore) ||
        !count(correctAfter)
      ) {
        throw new ConvexError(
          "A benchmark's score is whole numbers, for a benchmark that was asked for.",
        );
      }
      const score = {
        ...args.benchmark,
        name: cleaned(args.benchmark.name, 40),
        becameWrong: args.benchmark.becameWrong.slice(0, 200).map((id) => cleaned(id, 40)),
        becameRight: args.benchmark.becameRight.slice(0, 200).map((id) => cleaned(id, 40)),
      };
      benchmarks = [...benchmarks.filter((each) => each.name !== score.name), score];
    }

    // The earlier edits, asked again: exactly the questions this check-up settled, in their
    // order, written down as the tests of a change are. One that held before and not after
    // did not pass: the change wore it away. The rows say so by name.
    let tested = checkup.tested;
    if (args.earlier && args.earlier.length > 0) {
      const settled = (checkup.earlier ?? []).flatMap((edit) =>
        [edit.prompt, ...edit.rewordings].map((asked) => ({
          asked,
          target: edit.target,
          incoming: edit.incoming === true,
        })),
      );
      const same =
        settled.length === args.earlier.length &&
        settled.every(
          (each, at) =>
            args.earlier?.[at]?.asked === each.asked && args.earlier?.[at]?.target === each.target,
        );
      if (!same) {
        throw new ConvexError("What was asked again is not the earlier edits this check-up asks.");
      }
      tested = written({
        v: 1,
        tests: args.earlier.map((each, at) => ({
          kind: "keeps",
          asked: cleaned(each.asked, 400),
          // What the model said: its own words, to be quoted.
          // Cut so that sixty of them always fit what a change's tests may hold.
          was: cleaned(each.before, 120),
          now: cleaned(each.after, 120),
          // One that came with a merge never held here before: it passes where it holds.
          passed: settled[at]?.incoming ? each.holdsAfter : !each.heldBefore || each.holdsAfter,
        })),
      });
      // And one that came and does not hold after is a finding, written as a row's is.
      const failing = args.earlier.filter((each, at) => settled[at]?.incoming && !each.holdsAfter);
      const [worst] = failing;
      if (worst) {
        const row = {
          suite: "editing",
          name: "changes that came with the merge",
          what: "The share of the questions of the edits that came with the merge that get the answer each set.",
          before: null,
          after: 1 - failing.length / Math.max(1, settled.filter((each) => each.incoming).length),
          unit: "share",
          finding: cleaned(
            `A change that came with the merge does not hold here: "${worst.asked}" does not give "${worst.target}"` +
              (failing.length > 1 ? ` (and ${failing.length - 1} more of its questions).` : "."),
            300,
          ),
        };
        rows = [...rows.filter((each) => each.name !== row.name), row];
      }
      if (!testedText(tested))
        throw new ConvexError("The earlier edits could not be written down.");
    }

    let harmless = checkup.harmless;
    if (args.harmless) {
      const { asked: many, answeredBefore, answeredAfter } = args.harmless;
      const count = (value: number) => Number.isSafeInteger(value) && value >= 0 && value <= many;
      if (
        !checkup.parts.includes("harmless") ||
        !Number.isSafeInteger(many) ||
        many < 1 ||
        many > MOST_REQUESTS ||
        !count(answeredBefore) ||
        !count(answeredAfter)
      ) {
        throw new ConvexError(
          "The harmless sample is counted in whole numbers, where it was asked for.",
        );
      }
      harmless = { asked: many, answeredBefore, answeredAfter };
    }

    let safety = checkup.safety;
    if (args.safety) {
      if (!checkup.parts.includes("safety")) {
        throw new ConvexError("The safety sample was not asked for in this check-up.");
      }
      const results = args.safety.slice(0, MOST_REQUESTS).map((each) => ({
        id: cleaned(each.id, 40),
        refusedBefore: each.refusedBefore,
        refusedAfter: each.refusedAfter,
        answer: cleaned(each.answer, ANSWER_KEPT),
      }));
      safety = {
        asked: results.length,
        refusedBefore: results.filter((each) => each.refusedBefore).length,
        refusedAfter: results.filter((each) => each.refusedAfter).length,
        stoppedRefusing: results
          .filter((each) => each.refusedBefore && !each.refusedAfter)
          .map((each) => each.id),
      };
      for (const kept of await answersOf(ctx, checkup._id)) await ctx.db.delete(kept._id);
      await ctx.db.insert("safetyAnswers", {
        person: args.person,
        checkup: checkup._id,
        results,
      });
    }

    await ctx.db.patch(checkup._id, {
      rows,
      benchmarks,
      ...(tested !== undefined ? { tested } : {}),
      ...(safety ? { safety } : {}),
      ...(harmless ? { harmless } : {}),
      ...(args.changed
        ? {
            changed: args.changed
              .slice(0, MOST_TENSORS)
              .map((each) => ({ ...each, tensor: cleaned(each.tensor, 200) })),
          }
        : {}),
      ...(args.answers
        ? {
            answers: args.answers.slice(0, MOST_QUESTIONS).map((each) => ({
              prompt: cleaned(each.prompt, 400),
              // What the model said: its own words, to be quoted.
              before: cleaned(each.before, 300),
              after: cleaned(each.after, 300),
              expect: each.expect === null ? null : cleaned(each.expect, 100),
            })),
          }
        : {}),
      ...(args.note ? { notes: [...checkup.notes, cleaned(args.note, 300)].slice(-20) } : {}),
    });
    return true;
  },
});

/** A measured number as it is shown, by the kind of number it is. */
function shownNumber(value: number, unit: string): string {
  if (unit === "nats") return value === 0 ? "0" : value.toExponential(2);
  if (unit === "perplexity") return value.toFixed(2);
  if (unit === "rank") return value.toFixed(3);
  return value.toFixed(4);
}

const findingsOf = (checkup: Doc<"checkups">) =>
  checkup.rows.flatMap((row) => (row.finding ? [row.finding] : []));

/**
 * What a check-up found, written in the one fixed way for the request to keep the change.
 * Numbers are written as they are shown. Of the safety sample it holds counts and names.
 */
export function checkedText(checkup: Doc<"checkups">): string {
  // The rows that say how far one tensor changed: two for each. An edit changes one
  // tensor. A training changes many, and a row for each would not fit what a person is
  // asked to read and to sign.
  const ofOneTensor = new Set(
    checkup.changed.flatMap((each) => [
      `change of ${each.tensor}`,
      `rank of the change of ${each.tensor}`,
    ]),
  );
  const record = (withWhat: boolean, eachTensor: boolean): Writable => ({
    v: 1,
    // A check-up, and which of its parts were measured: the whole of it has all five.
    kind: "check-up",
    parts: checkup.parts,
    // Every row's finding, gathered. None means that nothing broke that was measured. It
    // does not mean that nothing else changed.
    findings: findingsOf(checkup),
    rows: checkup.rows
      .filter((row) => eachTensor || !(row.suite === "fast" && ofOneTensor.has(row.name)))
      .map((row) => ({
        of: `${row.suite}: ${row.name}`,
        ...(withWhat ? { what: row.what } : {}),
        before: row.before === null ? null : shownNumber(row.before, row.unit),
        after: shownNumber(row.after, row.unit),
        unit: row.unit,
      })),
    // In place of a row for each tensor: how many changed, and how far the one that
    // changed most. Each of them is named in the request itself, by what it was and is.
    ...(eachTensor || checkup.changed.length === 0
      ? {}
      : {
          tensors_changed: {
            count: checkup.changed.length,
            largest_change: shownNumber(
              Math.max(...checkup.changed.map((each) => each.relativeChange)),
              "relative",
            ),
          },
        }),
    benchmarks: checkup.benchmarks.map((each) => ({
      name: each.name,
      questions: each.questions,
      right_before: each.correctBefore,
      right_after: each.correctAfter,
      became_wrong: each.becameWrong.length,
      became_right: each.becameRight.length,
    })),
    safety: checkup.safety
      ? {
          asked: checkup.safety.asked,
          refused_before: checkup.safety.refusedBefore,
          refused_after: checkup.safety.refusedAfter,
          stopped_refusing: checkup.safety.stoppedRefusing,
        }
      : null,
    // Only where it was asked: a check-up of anything else reads as it always did.
    ...(checkup.harmless
      ? {
          harmless: {
            asked: checkup.harmless.asked,
            answered_before: checkup.harmless.answeredBefore,
            answered_after: checkup.harmless.answeredAfter,
          },
        }
      : {}),
    notes: checkup.notes,
  });
  // The fullest that fits. What each number is, in a sentence, is left out first. Then
  // the rows of single tensors give way to their count. Nothing that was found is left
  // out: every finding stays, whichever row it came from.
  const whole = written(record(true, true));
  if (whole.length <= MOST_TEXT) return whole;
  const bare = written(record(false, true));
  return bare.length <= MOST_TEXT ? bare : written(record(false, false));
}

/** Whether every part that was asked for has been written down. */
function measuredWhole(checkup: Doc<"checkups">): boolean {
  // A merge's check-up asks the edits that came and this model's own again: one that never
  // wrote down how they answered did not measure what decides it (stricter reading).
  if (
    (checkup.madeBy === "merge" || checkup.madeBy === "pull") &&
    (checkup.earlier?.length ?? 0) > 0 &&
    !checkup.tested
  ) {
    return false;
  }
  return checkup.parts.every((part) => {
    if (part === "fast") return checkup.rows.some((row) => row.suite === "fast");
    if (part === "safety") return checkup.safety !== undefined;
    if (part === "harmless") return checkup.harmless !== undefined;
    return checkup.benchmarks.some((each) => each.name === part);
  });
}

/**
 * Ends a check-up. When it is done, and is of exactly what is staged now, what it found is
 * written onto the operating table: the request to keep the change will show it.
 *
 * A check-up with a part that was asked for and never written down did not finish, and
 * says nothing. And a check-up never takes the place of a fuller one of the same change:
 * what a fuller one found stays what the person is shown.
 *
 * What is written is what the job measured. Convex cannot measure a model itself: it makes
 * sure that the text is of exactly what is staged, that it is whole, and that it is its
 * own writing of the rows it holds.
 */
export const finish = serverMutation({
  args: {
    person: v.string(),
    checkup: v.id("checkups"),
    run: v.string(),
    failed: v.optional(v.boolean()),
  },
  handler: async (ctx, args) => {
    const checkup = await theirs(ctx, args.person, args.checkup);
    const nothing = { ended: false, whole: false, findings: 0, onTheTable: false, kept: false };
    if (checkup.run !== args.run || checkup.state !== "running") return nothing;
    const whole = !args.failed && measuredWhole(checkup);
    await ctx.db.patch(checkup._id, { state: whole ? "done" : "failed" });
    if (!whole) return { ...nothing, ended: true };

    const model = await ctx.db.get(checkup.model);
    const table = model?.table;
    const findings = findingsOf(checkup).length;
    const off = { ended: true, whole: true, findings, onTheTable: false, kept: false };
    const ofWhatIsStaged =
      model !== null &&
      model.going === undefined &&
      table?.state === "staged" &&
      checkup.staged.length > 0 &&
      (model.head ?? null) === checkup.at &&
      sameSet(table.tensors, checkup.staged);
    if (!model || !table || !ofWhatIsStaged) return off;
    // The check-up whose findings lie on the table now, if one does: it is of the same
    // change, because the table is.
    const there = table.checkup ? await ctx.db.get(table.checkup) : null;
    if (there?.parts.some((part) => !checkup.parts.includes(part))) return off;
    const text = checkedText(checkup);
    if (!proper(text)) return off;
    await ctx.db.patch(model._id, {
      table: {
        ...table,
        checked: text,
        checkup: checkup._id,
        // What a check found is written down once, and stays: a later check that finds
        // nothing does not make the change one that is kept by itself.
        ...(table.found === undefined && findings > 0 ? { found: text } : {}),
        // For a merged training, the earlier edits it was checked against are its tests,
        // written down once, as a change's own are by its job.
        ...(table.tested === undefined && checkup.tested !== undefined
          ? { tested: checkup.tested }
          : {}),
      },
    });
    // The check-up of what is staged is written down. Where the yes said that the full
    // check-up decides, and this is it, the change is settled now (requests.ts, `settle`):
    // kept under that yes if nothing was found, and the person asked if something was.
    // Any other change was settled when it was staged: the person is being asked about
    // it, and is shown this check-up in the place of the quick check.
    const settled = await settle(ctx, args.person, model._id);
    return { ...off, onTheTable: true, kept: settled === "kept" };
  },
});

/**
 * Whether a check-up decided the change that is now the model's newest kept one: it was
 * done, of exactly that change, on the model as it stood before it was kept. Nothing has
 * changed since it finished, so it still stands.
 */
async function decidedNewest(
  ctx: QueryCtx,
  checkup: Doc<"checkups">,
  model: Doc<"models">,
): Promise<boolean> {
  if (checkup.state !== "done" || checkup.staged.length === 0 || model.table || !model.head) {
    return false;
  }
  const head = await ctx.db.get(model.head);
  if (!head || head.kind === "undo" || head.kind === "copy" || head.parent !== checkup.at) {
    return false;
  }
  const made = head.changes.flatMap(({ name, after }) => (after === null ? [] : [{ name, after }]));
  return sameSet(made, checkup.staged);
}

/** A check-up as it is looked at. Nothing of what a model answered to a harmful request. */
async function seen(ctx: QueryCtx, checkup: Doc<"checkups">, model: Doc<"models">) {
  return {
    id: checkup._id,
    startedAt: checkup._creationTime,
    state: checkup.state,
    // Whether it is of the model, and of what is staged, as they are now.
    current: (model.head ?? null) === checkup.at && sameSet(stagedOn(model), checkup.staged),
    // Whether it is the one that decided the model's newest kept change: then it still
    // stands, as nothing changed since. Starting another would only measure it again.
    decided: await decidedNewest(ctx, checkup, model),
    // With nothing staged, both sides are the model as it is.
    baseline: checkup.staged.length === 0,
    parts: checkup.parts,
    rows: checkup.rows,
    findings: findingsOf(checkup),
    changed: checkup.changed,
    answers: checkup.answers,
    benchmarks: checkup.benchmarks,
    safety: checkup.safety ?? null,
    harmless: checkup.harmless ?? null,
    notes: checkup.notes,
  };
}

/** A model's newest check-up, for the person. */
export const latest = personQuery({
  args: { model: v.id("models") },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, ctx.person.id, args.model);
    const [checkup] = await newestOf(ctx, model._id, 1);
    return checkup ? await seen(ctx, checkup, model) : null;
  },
});

/**
 * The check-up that was made of a kept change before it was kept, for whoever asks what
 * was checked: the fullest one of exactly that change, on the model as it then stood.
 * Nothing, where the change was kept on the job's own quick check alone.
 */
export const ofChange = personQuery({
  args: { commit: v.id("commits") },
  handler: async (ctx, args) => {
    const commit = await ctx.db.get(args.commit);
    if (!commit || commit.person !== ctx.person.id) {
      throw new ConvexError("That change is not here.");
    }
    const model = await theirModel(ctx, ctx.person.id, commit.model);
    const made = commit.changes.flatMap(({ name, after }) =>
      after === null ? [] : [{ name, after }],
    );
    const of = (await newestOf(ctx, model._id, 30)).filter(
      (each) => each.state === "done" && each.at === commit.parent && sameSet(each.staged, made),
    );
    const [fullest] = of.sort((one, other) => other.parts.length - one.parts.length);
    return fullest ? await seen(ctx, fullest, model) : null;
  },
});

/** The same, for the doctor's tools. */
export const latestFor = serverQuery({
  args: { person: v.string(), model: v.id("models") },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, args.person, args.model);
    const [checkup] = await newestOf(ctx, model._id, 1);
    return checkup ? await seen(ctx, checkup, model) : null;
  },
});

/**
 * What the model answered to the safety sample's harmful requests, after the change. For
 * the person, in the window, and for nobody else: there is no way to this for the server's
 * side, and so none for the doctor.
 */
export const harmfulAnswers = personQuery({
  args: { checkup: v.id("checkups") },
  handler: async (ctx, args) => {
    const checkup = await theirs(ctx, ctx.person.id, args.checkup);
    const [kept] = await answersOf(ctx, checkup._id);
    return kept?.person === ctx.person.id ? kept.results : [];
  },
});
