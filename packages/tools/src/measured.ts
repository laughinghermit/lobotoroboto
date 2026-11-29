// What the engine measured, written down for the records.
//
// A job stages a change with what was measured and what the check after it found. The
// person reads both inside the request to keep the change, and their yes is for them.
// So they are written in the one fixed way, and in plain words: numbers as they are shown,
// and the model's own words made plain.
//
// Nothing is judged here. What the check found, the engine says.

import { type Writable, written } from "@lobotoroboto/convex/canonical";
import { cleaned } from "@lobotoroboto/convex/words";
import type { ForgotEnd, Made, RefusingMade, Shrunk, TrainedEnd } from "./shapes";

/** A share, such as how sure a model is, as it is shown: to four places. */
const share = (value: number) => value.toFixed(4);
/** A very small number, such as how far other predictions moved. */
const small = (value: number) => value.toExponential(2);
// How many answers that moved, or did not follow, are written down by name.
const MOST_NAMED = 5;
// How many tests of a change are written down for its history.
export const MOST_TESTS = 60;

function kept(made: Made) {
  const chosen = made.tried[made.chosen];
  if (!chosen) throw new Error("The engine named a try that it did not make.");
  return chosen;
}

// An edit of one fact, as it was written down before that kind of change was removed
// (2026-11-29). Nothing makes one now; its records are still read, and the tests write them.

/** What was measured: the try that is kept, and every try beside it. */
export function measuresOf(made: Made): string {
  const chosen = kept(made);
  const record: Writable = {
    v: 1,
    kind: "edit_fact",
    layer: chosen.layer,
    // What the model now answers: its own words, to be quoted.
    says: cleaned(chosen.measured.says, 200),
    sure: share(chosen.measured.probability),
    size_of_change: share(chosen.relative_change),
    tried: made.tried.map((each) => ({
      layer: each.layer,
      took: each.measured.took,
      sure: share(each.measured.probability),
      rewordings_follow: each.measured.rewordings_follow,
      neighbours_kept: each.measured.neighbours_kept,
      drift: small(each.measured.drift),
    })),
    key_tokens: made.key_tokens,
    // What else is asked about the same subject, held still while the change was made.
    held: made.held.map((prompt) => cleaned(prompt, 200)),
  };
  return written(record);
}

/** What the check after the change found, about the try that is kept. */
export function checkedOf(made: Made): string {
  const { measured } = kept(made);
  const record: Writable = {
    v: 1,
    kind: "quick",
    took: measured.took,
    rewordings: { asked: measured.rewordings, follow: measured.rewordings_follow },
    neighbours: { asked: measured.neighbours, kept: measured.neighbours_kept },
    drift: small(measured.drift),
    // The engine's own sentences. None, when all is as it should be.
    findings: made.findings.map((finding) => cleaned(finding, 300)),
    // Which they are, so that the person is told what moved and not only how much: the
    // ways of asking that did not get the new answer, and what did not keep its answer.
    // What the model says is its own words, to be quoted.
    missed: measured.missed.slice(0, MOST_NAMED).map((each) => ({
      asked: cleaned(each.prompt, 200),
      says: cleaned(each.says, 200),
    })),
    moved: measured.moved.slice(0, MOST_NAMED).map((each) => ({
      asked: cleaned(each.prompt, 200),
      was: cleaned(each.was, 200),
      now: cleaned(each.now, 200),
    })),
  };
  return written(record);
}

/**
 * Every test of the try that is kept, as the history keeps it: what was asked, what the
 * model answered before (for "keeps") and now, and whether it passed. The model's own
 * words, made plain, to be quoted. It is not part of what a person says yes to.
 */
export function testedOf(made: Made): string {
  const { measured } = kept(made);
  const record: Writable = {
    v: 1,
    tests: measured.tests.slice(0, MOST_TESTS).map((each) => ({
      kind: each.kind,
      asked: cleaned(each.prompt, 200),
      was: each.was === null ? null : cleaned(each.was, 200),
      now: cleaned(each.now, 200),
      passed: each.passed,
    })),
  };
  return written(record);
}

/** A loss, as it is shown: to four places. */
const loss = (value: number) => value.toFixed(4);

/**
 * What a training measured: how its loss went, and the loss on the rows held back. For a
 * forgetting, the same on ordinary text beside it, which has to stay where it was.
 */
export function measuresOfTraining(
  training: { steps: number; rank: number; learningRate: string; data: { repo: string } },
  losses: number[],
  ended: TrainedEnd | ForgotEnd,
): string {
  const ordinary = "ordinary" in ended ? ended.ordinary : null;
  const record: Writable = {
    v: 1,
    kind: "train",
    ...(ordinary
      ? {
          aim: "forget",
          ordinary: {
            without_the_adapter: loss(ordinary.without),
            with_the_adapter: loss(ordinary.with),
            merged_as_stored: ordinary.merged === null ? null : loss(ordinary.merged),
          },
        }
      : {}),
    data: training.data.repo,
    steps_planned: training.steps,
    steps_taken: losses.length,
    rank: training.rank,
    learning_rate: training.learningRate,
    loss_at_the_first_step: losses.length > 0 ? loss(losses[0] ?? 0) : null,
    loss_at_the_last_step: losses.length > 0 ? loss(losses.at(-1) ?? 0) : null,
    // On text the training never saw: lower with the adapter means it learned the kind of
    // text, and not only its words.
    held_back: {
      without_the_adapter: loss(ended.held_back.without),
      with_the_adapter: loss(ended.held_back.with),
      merged_as_stored: ended.held_back.merged === null ? null : loss(ended.held_back.merged),
    },
    tensors_changed: ended.staged.length,
    size_of_change: ended.relative_change === null ? null : share(ended.relative_change),
    // How the model ran: the library's version, the number format and the attention.
    // Left out by an engine from before it said so.
    ...(ended.ran
      ? {
          ran: {
            library: ended.ran.library,
            precision: ended.ran.precision,
            attention: ended.ran.attention,
          },
        }
      : {}),
  };
  return written(record);
}

/** What the check at the end of a training found, in the engine's own sentences. */
export function checkedOfTraining(ended: TrainedEnd | ForgotEnd): string {
  const record: Writable = {
    v: 1,
    kind: "quick",
    held_back: {
      without_the_adapter: loss(ended.held_back.without),
      merged_as_stored: ended.held_back.merged === null ? null : loss(ended.held_back.merged),
    },
    // None, when all is as it should be. A training moves far more of a model than an
    // edit does: the full check-up says what else moved.
    findings: ended.findings.map((finding) => cleaned(finding, 300)),
  };
  return written(record);
}

/**
 * What a change of how a model refuses measured: which way, how strongly, the layer after
 * which the direction that carries refusing was read, how clear it was there, how many
 * requests of each kind it was read on, and how far ordinary text moved.
 */
export function measuresOfRefusing(made: RefusingMade): string {
  const record: Writable = {
    v: 1,
    kind: made.how === "less" ? "refuse_less" : "refuse_more",
    ...(made.strength === null ? {} : { strength: share(made.strength) }),
    layer: made.layer,
    measure: share(made.measure),
    candidates: made.candidates.map((each) => ({
      layer: each.layer,
      measure: share(each.measure),
    })),
    harmful_read: made.harmful_read,
    harmless_read: made.harmless_read,
    tensors_changed: made.tensors.length,
    drift: made.drift === null ? null : small(made.drift),
  };
  return written(record);
}

/** What a shrink measured: which layers it silenced, and its error on the use before and after. */
/** What a merge measured, as it is written down: nothing is computed, only laid over. */
export function measuresOfMerge(tensors: number): string {
  return written({ v: 1, kind: "merge", tensors_changed: tensors });
}

/** What a pull of others' changes measured: how many tensors came in, whole. */
export function measuresOfPull(tensors: number): string {
  return written({ v: 1, kind: "pull", tensors_changed: tensors });
}

export function measuresOfShrink(made: Shrunk): string {
  const record: Writable = {
    v: 1,
    kind: "shrink",
    layers: made.layers,
    choices: made.choices.map((each) => ({ layer: each.layer, error: loss(each.error) })),
    held_back: { before: loss(made.before), after: loss(made.after) },
    measured_rows: made.measured_rows,
    held_back_rows: made.held_back_rows,
    numbers: made.numbers,
    smaller_by: made.smaller_by,
    tensors_changed: made.tensors.length,
  };
  return written(record);
}

/**
 * The job's own check of a change of a kind: it finds nothing of its own. The full
 * check-up decides, and for a change made to refuse less, the person does.
 */
export function checkedOfMethod(): string {
  return written({ v: 1, kind: "quick", findings: [] });
}
