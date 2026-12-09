// The operating table: a change made on a working copy of a model, not part of it yet.
//
// What lies here is a candidate, outside the model's history. The server's side may put it
// here, for the one job that used the person's yes, and may write down what a check found.
// It can never keep it: keeping is a commit, and a commit takes the person's yes
// (requests.ts). Taking it off the table again needs no yes: it keeps nothing.
//
// The server's side says what a tensor would become. It never says what the tensor was:
// that is what the model's history has, or the model's own files, and Convex writes it
// down itself. So an undo can only ever give back what a person once agreed to, or what
// was fetched.

import { ConvexError, v } from "convex/values";
import type { Doc } from "./_generated/dataModel";
import type { MutationCtx, QueryCtx } from "./_generated/server";
import { forTheDoctor, personQuery, serverMutation, serverQuery } from "./callers";
import { isWritten, type Writable } from "./canonical";
import { mayChange } from "./methods";
import { theirModel } from "./models";
import { settle, withdrawWaiting } from "./requests";
import { countsOfKept, keptTests, testedTextOfRuns } from "./tests";
import { cleaned, isPlain, SHA256 } from "./words";
import { asKept, factOfPlan, foundNothing, sameSet, verdictOf } from "./yes";

export { sameSet };

const TENSOR = /^[A-Za-z0-9_.-]{1,200}$/;
const DTYPE = /^[A-Za-z0-9_]{1,20}$/;
// The scales of a weight stored as fp8 go with it: a change to the weight may change them,
// and the engine stages them beside it (engine/src/lobotoroboto_engine/language/quantized.py).
const SCALES = "_scale_inv";
// The most tensors one change may touch, as many as the engine stages and a check-up
// takes (a change of how a model of 32 layers refuses is 65; a merge of LoRA on every linear
// layer of a large hybrid about 724), and the longest text of what was measured. What bounds
// it is the request that shows each of them whole (`MOST_SHOWN` in yes.ts).
export const MOST_TENSORS = 1024;
export const MOST_TEXT = 8_000;
// What was measured is shown to the person: it stays small enough to be read.
const LONGEST_WORDS = 300;
const DEEPEST = 6;

/** Whether every word in what a job wrote down is plain, and none of it is nested deep. */
function plainThroughout(value: Writable, depth = 0): boolean {
  if (depth > DEEPEST) return false;
  if (typeof value === "string") return value.length <= LONGEST_WORDS && isPlain(value);
  if (value === null || typeof value !== "object") return true;
  if (Array.isArray(value))
    return value.every((each: Writable) => plainThroughout(each, depth + 1));
  return Object.entries(value as { [key: string]: Writable }).every(
    ([key, each]) => key.length <= 60 && isPlain(key) && plainThroughout(each, depth + 1),
  );
}

/**
 * What a job found, as it may be kept: written in the one fixed way, and plain in every
 * word. It is shown to the person, inside the request they sign, so nothing in it may
 * hide, turn text around, or pose as something else.
 */
export function proper(text: string): boolean {
  if (text === "" || text.length > MOST_TEXT || !isWritten(text)) return false;
  return plainThroughout(JSON.parse(text) as Writable);
}

/**
 * Whether a text is a job's own quick check of what it staged: said to be one, with what
 * it found as sentences. A job writes down nothing else as a check. What a check-up found
 * is Convex's own to write, from the rows it holds (checkups.ts).
 */
function quickCheck(text: string): boolean {
  if (!proper(text)) return false;
  const check = JSON.parse(text) as Writable;
  if (check === null || typeof check !== "object" || Array.isArray(check)) return false;
  const { v: version, kind, findings } = check as { [key: string]: Writable };
  return (
    version === 1 &&
    kind === "quick" &&
    Array.isArray(findings) &&
    findings.every((finding: Writable) => typeof finding === "string")
  );
}

// The most tests of one change that are written down, and the longest text of them.
const MOST_TESTS = 60;
const MOST_TESTED_TEXT = 48_000;
const TEST_KINDS = new Set(["follows", "keeps"]);

/**
 * Whether a text is the tests of a change as a job writes them down: written in the one
 * fixed way, plain in every word, `{ v: 1, tests: [{ kind, asked, was, now, passed }] }`,
 * sixty at most. `was` is the answer before, for "keeps" only.
 */
export function testedText(text: string): boolean {
  // The tests in plain words of a change since 2026-11-30, with the agent's verdicts.
  if (testedTextOfRuns(text)) return true;
  if (text === "" || text.length > MOST_TESTED_TEXT || !isWritten(text)) return false;
  const record = JSON.parse(text) as Writable;
  if (!plainThroughout(record)) return false;
  if (record === null || typeof record !== "object" || Array.isArray(record)) return false;
  const { v: version, tests, ...rest } = record as { [key: string]: Writable };
  if (version !== 1 || Object.keys(rest).length > 0 || !Array.isArray(tests)) return false;
  if (tests.length > MOST_TESTS) return false;
  return tests.every((each: Writable) => {
    if (each === null || typeof each !== "object" || Array.isArray(each)) return false;
    const { kind, asked, was, now, passed, ...others } = each as { [key: string]: Writable };
    return (
      Object.keys(others).length === 0 &&
      typeof kind === "string" &&
      TEST_KINDS.has(kind) &&
      typeof asked === "string" &&
      (kind === "keeps" ? typeof was === "string" : was === null) &&
      typeof now === "string" &&
      typeof passed === "boolean"
    );
  });
}

/**
 * How the tests of a change went, as counts: how many were asked, and how many passed.
 * Nothing where none were written down: a change from before 2026-11-26, an undo, or a
 * training, whose check-up keeps counts of its own. The window shows these, and never the
 * tests themselves (docs/spec.md, "The life of one change").
 */
export function testCounts(
  tested: string | undefined,
): { asked: number; passed: number; fails: number; changed: number } | null {
  if (tested === undefined || !testedText(tested)) return null;
  const plainWords = keptTests(tested);
  if (plainWords !== null) return countsOfKept(plainWords);
  // Tests from before verdicts: each passed or did not, which is a fail.
  const { tests } = JSON.parse(tested) as { tests: { passed: boolean }[] };
  const passed = tests.filter((each) => each.passed).length;
  return { asked: tests.length, passed, fails: tests.length - passed, changed: 0 };
}

/**
 * Stages the changed tensors a job made. Only the job that used the person's yes may, and
 * once. A result that arrives after a stop, a no, or after the table was given to another,
 * is refused.
 *
 * A change is staged together with the job's own quick check of it: a change that was not
 * checked is not staged. Then it is settled at once (requests.ts, `settle`), and the answer
 * says how: "kept", under the yes that allowed it, where the check that yes named found
 * nothing; "asks", where a check found something, and the person decides; "waits", where
 * the full check-up decides and has not been made.
 */
export const stage = serverMutation({
  args: {
    person: v.string(),
    model: v.id("models"),
    run: v.string(),
    tensors: v.array(
      v.object({
        name: v.string(),
        after: v.string(),
        dtype: v.string(),
        shape: v.array(v.number()),
      }),
    ),
    measures: v.string(),
    // What the job's own check of the change found, written down with the staging. A
    // check-up may be written over it later (checkups.ts), and never hides what it found.
    checked: v.string(),
    // Every test of the change, with what the model answered: for its history, and no
    // part of what the person says yes to.
    tested: v.optional(v.string()),
  },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, args.person, args.model);
    const table = model.table;
    if (!table || table.run !== args.run) {
      // The same job, saying the same again after a restart, when its change was kept
      // under the yes at once: nothing new, and nothing to stage.
      const head = model.head ? await ctx.db.get(model.head) : null;
      const yes = head?.request ? await ctx.db.get(head.request) : null;
      const made = (head?.changes ?? []).flatMap(({ name, after }) =>
        after === null ? [] : [{ name, after }],
      );
      if (head && yes?.run === args.run && sameSet(made, args.tensors)) return "kept";
      throw new ConvexError(
        "This job no longer holds the model's operating table. Its result is not staged.",
      );
    }
    if (args.tensors.length === 0) throw new ConvexError("A change changes at least one tensor.");
    if (args.tensors.length > MOST_TENSORS) {
      throw new ConvexError(`A change touches at most ${MOST_TENSORS} tensors.`);
    }
    if (!proper(args.measures)) {
      throw new ConvexError(
        "What was measured has to be written in the one fixed way, in plain words.",
      );
    }
    if (!proper(args.checked)) {
      throw new ConvexError(
        "What a check found has to be written in the one fixed way, in plain words.",
      );
    }
    if (!quickCheck(args.checked)) {
      throw new ConvexError(
        "A job writes down only its own quick check, with what it found. A check-up is written from its rows.",
      );
    }
    if (args.tested !== undefined && !testedText(args.tested)) {
      throw new ConvexError(
        "The tests of a change are written in the one fixed way, in plain words, sixty at most.",
      );
    }
    // The yes was for a plan, a training or a change of a kind, and each names what may
    // change: a plan and a training by name, a change of a kind by its kind and by what was
    // made (methods.ts, `mayChange`).
    const plan = table.plan ? await ctx.db.get(table.plan) : null;
    const training = table.training ? await ctx.db.get(table.training) : null;
    const method = table.method ? await ctx.db.get(table.method) : null;
    const named = plan?.tensors ?? training?.tensors;
    if (!named && !method)
      throw new ConvexError("The plan is no longer there. Plan the change again.");
    if (method) {
      // What was made is written down first, by this job, and the tensors are held to it.
      if (method.state !== "made" || method.run !== args.run || !method.made) {
        throw new ConvexError("This change was not made by this job. Nothing of it is staged.");
      }
      if (method.settings.kind === "merge") {
        // A merge lays over exactly the tensors the records planned it with, each whole, as
        // the other model has it: a job only hands back what it was handed. Beside them, a
        // tensor it combines comes as the engine made it, in its planned format and shape,
        // with its scales where they changed; one the sum left as it is here is not staged.
        const planned = method.settings.tensors;
        const combined = method.settings.combined ?? [];
        const sameShape = (one: number[], other: number[]) =>
          one.length === other.length && one.every((side, at) => side === other[at]);
        const laid = args.tensors.filter((tensor) =>
          planned.some(
            (each) =>
              each.name === tensor.name &&
              each.after === tensor.after &&
              each.dtype === tensor.dtype &&
              sameShape(each.shape, tensor.shape),
          ),
        );
        const made = args.tensors.filter(
          (tensor) =>
            !laid.includes(tensor) &&
            combined.some(
              (each) =>
                (each.name === tensor.name &&
                  each.dtype === tensor.dtype &&
                  sameShape(each.shape, tensor.shape)) ||
                each.scales?.name === tensor.name,
            ),
        );
        const exact =
          laid.length === planned.length && laid.length + made.length === args.tensors.length;
        if (!exact) {
          throw new ConvexError(
            "A merge lays over exactly the tensors it was planned with, whole. Nothing of it is staged.",
          );
        }
      }
      if (method.made.kind === "shrink") {
        // A layer is silenced by both of the weights that write it, and by nothing else.
        const most = method.made.layers.length * 4;
        if (args.tensors.length > most) {
          throw new ConvexError(`A shrink of these layers changes at most ${most} tensors.`);
        }
      }
    }
    if (training) {
      // The yes to a training says where what it learns goes. One that was approved to
      // stay beside the weights stages nothing, whatever its job says.
      if (!training.merge) {
        throw new ConvexError(
          "This training was approved to be kept beside the weights. Nothing of it is staged.",
        );
      }
      if (training.state !== "running" || training.run !== args.run) {
        throw new ConvexError("This training is not running. Nothing of it is staged.");
      }
    }
    const kept = asKept(model);
    const names = new Set<string>();
    const allowed = (name: string) => (method ? mayChange(method, name) : named?.includes(name));
    const changing = new Set(args.tensors.map((tensor) => tensor.name));
    // A weight's fp8 scales may change only beside the weight itself, where it may change.
    const scalesOfAllowed = (name: string) => {
      if (!name.endsWith(SCALES)) return false;
      const weight = name.slice(0, -SCALES.length);
      return changing.has(weight) && allowed(weight) === true;
    };
    const tensors = args.tensors.map((tensor) => {
      if (!TENSOR.test(tensor.name) || names.has(tensor.name)) {
        throw new ConvexError("Each changed tensor is named, once.");
      }
      names.add(tensor.name);
      if (!SHA256.test(tensor.after)) {
        throw new ConvexError(`The record of ${tensor.name} is not a sha256.`);
      }
      if (
        !DTYPE.test(tensor.dtype) ||
        tensor.shape.length > 8 ||
        tensor.shape.some((side) => !Number.isSafeInteger(side) || side < 0)
      ) {
        throw new ConvexError(`The record of ${tensor.name} has no proper type and shape.`);
      }
      if (!allowed(tensor.name) && !scalesOfAllowed(tensor.name)) {
        throw new ConvexError(`The plan does not name ${tensor.name}. It is not staged.`);
      }
      // What the tensor was is not the job's to say. It is what the model's history has,
      // or nothing: as it is in the model's own files.
      const before = kept.get(tensor.name)?.sha256 ?? null;
      if (before === tensor.after) throw new ConvexError(`${tensor.name} did not change.`);
      return { ...tensor, before };
    });
    if (table.state === "staged") {
      // The same job, saying the same again after a restart: nothing new, and the same
      // answer as the first time.
      if (sameSet(table.tensors, tensors) && table.measures === args.measures) {
        return await settle(ctx, args.person, model._id);
      }
      throw new ConvexError("A change is already staged. It is kept or thrown away first.");
    }
    await ctx.db.patch(model._id, {
      table: {
        ...table,
        state: "staged",
        line: undefined,
        tensors,
        measures: args.measures,
        checked: args.checked,
        ...(args.tested !== undefined ? { tested: args.tested } : {}),
        // What a check found is written down once, and stays.
        ...(foundNothing(args.checked) ? {} : { found: args.checked }),
      },
    });
    return await settle(ctx, args.person, model._id);
  },
});

/**
 * Says how the work at the table goes, in a sentence: only the job that holds the table,
 * and only while it works. The sentence takes the place of the one before.
 */
export const tell = serverMutation({
  args: { person: v.string(), model: v.id("models"), run: v.string(), line: v.string() },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, args.person, args.model);
    const table = model.table;
    if (!table || table.run !== args.run || table.state !== "working") return false;
    await ctx.db.patch(model._id, { table: { ...table, line: cleaned(args.line, 200) } });
    return true;
  },
});

/**
 * A job gives the table back because it stopped or failed before it staged anything.
 * What is staged is not the job's to take away.
 */
export const release = serverMutation({
  args: { person: v.string(), model: v.id("models"), run: v.string() },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, args.person, args.model);
    const table = model.table;
    if (!table || table.run !== args.run || table.state !== "working") return false;
    await ctx.db.patch(model._id, { table: undefined });
    return true;
  },
});

/**
 * Takes everything off a model's operating table. A training that was running there is
 * written down as stopped: nothing of it is kept, and it is not called trained later.
 */
const THROWN_AWAY = "The change was thrown away.";

/** Answers with how many requests to keep the change it took back. */
export async function takeOff(
  ctx: MutationCtx,
  person: string,
  model: Doc<"models">,
): Promise<number> {
  await stopWhatRuns(ctx, model);
  await ctx.db.patch(model._id, { table: undefined });
  return await withdrawWaiting(ctx, person, model._id, "keep", THROWN_AWAY);
}

/**
 * Takes work that is under way off a model's table, where the person stopped the GPU it
 * ran on. Nothing was staged yet, so the model is as it was. A training at it is written
 * down as stopped, and its job finds the table gone and keeps nothing. Answers with
 * whether there was such work.
 */
export async function stopWorking(ctx: MutationCtx, model: Doc<"models">): Promise<boolean> {
  const table = model.table;
  if (table?.state !== "working") return false;
  await stopWhatRuns(ctx, model);
  await ctx.db.patch(model._id, { table: undefined });
  return true;
}

/**
 * Writes down as stopped a training, or a change of a kind, that was being made at a
 * model's table, as it is taken off: nothing of it is kept, and it is not called trained
 * or made later. One that was made already stays made: it is what lay on the table.
 */
async function stopWhatRuns(ctx: MutationCtx, model: Doc<"models">): Promise<void> {
  const table = model.table;
  const training = table?.training ? await ctx.db.get(table.training) : null;
  if (training?.state === "running") await ctx.db.patch(training._id, { state: "stopped" });
  const method = table?.method ? await ctx.db.get(table.method) : null;
  if (method?.state === "running") await ctx.db.patch(method._id, { state: "stopped" });
}

/**
 * The doctor takes everything off the table: the change did not measure well, and it plans
 * again, or the person throws the change away. It keeps nothing and allows nothing.
 */
export const throwAwayFor = serverMutation({
  args: { person: v.string(), model: v.id("models") },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, args.person, args.model);
    if (!model.table) return false;
    await takeOff(ctx, args.person, model);
    return true;
  },
});

async function seen(ctx: QueryCtx, model: Doc<"models">) {
  const table = model.table;
  if (!table) return null;
  const plan = table.plan ? await ctx.db.get(table.plan) : null;
  const training = table.training ? await ctx.db.get(table.training) : null;
  const method = table.method ? await ctx.db.get(table.method) : null;
  const verdict = await verdictOf(ctx, model);
  return {
    state: table.state,
    line: table.line ?? null,
    request: table.request,
    // What made the change, or is making it: a training, or the plan of an edit.
    training: training
      ? {
          id: training._id,
          goal: training.goal,
          name: training.name,
          data: training.data.repo,
          steps: training.steps,
          taken: training.losses.length,
          stopAsked: training.stopAsked === true,
          aim: training.aim ?? ("learn" as const),
        }
      : null,
    // Or a change of a kind: its settings, and what was made once it was.
    method: method
      ? { id: method._id, goal: method.goal, settings: method.settings, made: method.made ?? null }
      : null,
    plan: plan
      ? {
          id: plan._id,
          goal: plan.goal,
          prompt: plan.prompt,
          subject: plan.subject,
          target: plan.target,
          // What the model answered when the change was planned: its own words.
          was: plan.now.answer,
        }
      : null,
    tensors: table.tensors,
    measures: table.measures,
    checked: table.checked,
    // How its tests went, as counts, once the job wrote them down.
    tests: testCounts(table.tested),
    // The first check that found something, where a later one was written over it.
    found: table.found ?? null,
    // Whether the person is asked about it now: it was not kept under the yes to the
    // change, and they keep it anyway or throw it away. Not yet, while the check that
    // decides is still to be made.
    asks: verdict !== null && verdict !== "unchecked",
    // And why it was not kept by itself: a check found something, or what the yes was
    // for has changed since (the fact the change was made for, most likely).
    why: verdict === "found" ? ("found" as const) : verdict === "clean" ? ("moved" as const) : null,
    // Whether the fact the change is toward is still as the person's yes read it.
    factStands: plan ? (await factOfPlan(ctx, model.person, plan))?.checked === true : null,
  };
}

/** What is on a model's operating table, for the person. */
export const on = personQuery({
  args: { model: v.id("models") },
  handler: async (ctx, args) => await seen(ctx, await theirModel(ctx, ctx.person.id, args.model)),
});

/** What is on a model's operating table, for the doctor's tools. */
export const onFor = forTheDoctor(
  serverQuery({
    args: { person: v.string(), model: v.id("models") },
    handler: async (ctx, args) => await seen(ctx, await theirModel(ctx, args.person, args.model)),
  }),
  "model",
);
