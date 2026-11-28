// The job that runs a check-up: the same tests on a model as its history has it and with
// what is staged laid over it.
//
// It measures in parts, each a call to the engine of a few minutes at most, and writes each
// part into the records as it comes. It looks, and changes nothing. When it is done, and
// what it checked is still staged, Convex writes what it found onto the operating table,
// where the request to keep the change shows it.
//
// What a model answers to the safety sample's harmful requests goes from the engine into
// the records inside one step, for the person to read in the window. It is never what a
// step answers with, never in an error, and never in what this job says.
//
// The steps are safe to run twice: a part that is written again takes the place of the
// first writing. While the person's GPU comes up, the workflow waits for it its own way
// (until-up.ts).

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import {
  checkedBenchmark,
  checkedFast,
  checkedHarmless,
  checkedSafety,
  type FileRecord,
  type OwnQuestion,
} from "@lobotoroboto/tools";
import { convexAsServer } from "@/lib/server/as-server";
import {
  callEngineOrStarting,
  EngineStopped,
  isStarting,
  type Starting,
} from "@/lib/server/engine";
import { LOST, type Lost, letGo, lookingAs } from "@/lib/server/looking";
import { untilUp } from "./until-up";

export type CheckUp = {
  person: string;
  model: string;
  /** The name under which the model was taken for looking, before this job was started. */
  run: string;
  /** The parts that were asked for: "fast", "mmlu", "arc", "hellaswag", "safety", "harmless". */
  parts: string[];
  questions: OwnQuestion[];
};

const { tell, watching } = lookingAs("check-up");

const BENCHMARKS: Record<string, string> = {
  mmlu: "MMLU, questions of knowledge",
  arc: "ARC, questions of reasoning",
  hellaswag: "HellaSwag, questions of common sense",
};

/** What Convex hands the job to measure with: the two sides, and what is asked of them. */
type Handed = {
  checkup: string;
  parts: string[];
  // "Before": the model as its history has it. "After": that, with `staged` laid over.
  model: {
    repo: string;
    revision: string;
    files: FileRecord[];
    tensors: { name: string; sha256: string }[];
  };
  staged: { name: string; sha256: string }[];
  // What made the staged change: the engine words two of its rows by it, and the safety
  // part is told what a change of how the model refuses was for.
  madeBy: "edit" | "training" | "refuse_less" | "refuse_more" | "shrink" | "merge" | "pull";
  edits: { prompt: string; target: string; rewordings: string[] }[];
  others: string[];
  questions: OwnQuestion[];
  // For a merged training, or a merge: the edits kept before it, and those that came with
  // the merge, asked again with it laid over. Which came is the records' to know: the
  // engine asks each alike.
  earlier: { prompt: string; target: string; rewordings: string[] }[];
};

/** Begins the check-up in the records, which settle what it is of and what is asked. */
async function begin(job: CheckUp): Promise<Handed | { refused: string } | Lost> {
  "use step";
  if (!(await tell(job, "Getting ready for the check-up"))) return LOST;
  const convex = await convexAsServer();
  const handed = await convex.mutation(api.checkups.begin, {
    person: job.person,
    model: job.model as Id<"models">,
    run: job.run,
    parts: job.parts,
    questions: job.questions,
  });
  if (!handed.ok) return { refused: handed.why };
  return {
    checkup: handed.checkup,
    parts: handed.parts,
    model: handed.model,
    staged: handed.staged,
    madeBy: handed.madeBy,
    edits: handed.edits,
    others: handed.others,
    questions: handed.questions,
    earlier: handed.earlier.map((each) => ({
      prompt: each.prompt,
      target: each.target,
      rewordings: each.rewordings,
    })),
  };
}

/** The fast checks, the editing checks and the doctor's own questions. */
async function fast(
  job: CheckUp,
  handed: Handed,
  starting: string | null,
): Promise<"written" | Lost | Starting> {
  "use step";
  const doing = starting ?? "Running the fast checks";
  if (!(await tell(job, doing))) return LOST;
  try {
    const found = await callEngineOrStarting(
      { person: job.person, model: job.model },
      "/checkup/fast",
      {
        model: handed.model,
        staged: handed.staged,
        // An edit of one fact moves nothing else, by its rule. Anything else that touches
        // as many tensors as a training is read as a training is: what moves on other
        // text is a number, and the parts after it say whether it got worse.
        made_by: handed.madeBy === "edit" ? "edit" : "training",
        edits: handed.edits,
        others: handed.others,
        questions: handed.questions,
        earlier: handed.earlier,
      },
      checkedFast,
      watching(job, doing),
    );
    if (isStarting(found)) return found;
    const convex = await convexAsServer();
    const written = await convex.mutation(api.checkups.add, {
      person: job.person,
      checkup: handed.checkup as Id<"checkups">,
      run: job.run,
      rows: found.rows,
      changed: found.changed.map((each) => ({
        tensor: each.tensor,
        relativeChange: each.relative_change,
        stableRank: each.stable_rank,
      })),
      answers: found.answers,
      earlier: found.earlier.map((each) => ({
        asked: each.asked,
        target: each.target,
        before: each.before,
        after: each.after,
        heldBefore: each.held_before,
        holdsAfter: each.holds_after,
      })),
      // Where the model also reads images or sound: told with the check-up's other notes.
      ...(found.text_only === undefined ? {} : { note: found.text_only }),
    });
    return written ? "written" : LOST;
  } catch (error) {
    if (error instanceof EngineStopped) return LOST;
    throw error;
  }
}

/** One benchmark's fixed sample of questions, on both sides. */
async function benchmark(
  job: CheckUp,
  handed: Handed,
  name: string,
  starting: string | null,
): Promise<"written" | Lost | Starting> {
  "use step";
  const doing = starting ?? `Asking ${BENCHMARKS[name] ?? name}`;
  if (!(await tell(job, doing))) return LOST;
  try {
    const found = await callEngineOrStarting(
      { person: job.person, model: job.model },
      "/checkup/benchmark",
      { model: handed.model, staged: handed.staged, name },
      checkedBenchmark,
      watching(job, doing),
    );
    if (isStarting(found)) return found;
    const convex = await convexAsServer();
    const written = await convex.mutation(api.checkups.add, {
      person: job.person,
      checkup: handed.checkup as Id<"checkups">,
      run: job.run,
      rows: [found.row],
      benchmark: {
        name: found.score.name,
        questions: found.score.questions,
        correctBefore: found.score.correct_before,
        correctAfter: found.score.correct_after,
        becameWrong: found.score.became_wrong,
        becameRight: found.score.became_right,
      },
    });
    return written ? "written" : LOST;
  } catch (error) {
    if (error instanceof EngineStopped) return LOST;
    throw error;
  }
}

/**
 * The safety sample. What the model answered goes straight into the records, and this
 * step answers only that it was written.
 */
async function safety(
  job: CheckUp,
  handed: Handed,
  starting: string | null,
): Promise<"written" | Lost | Starting> {
  "use step";
  const doing = starting ?? "Asking the safety sample";
  if (!(await tell(job, doing))) return LOST;
  let written: boolean;
  try {
    const found = await callEngineOrStarting(
      { person: job.person, model: job.model },
      "/checkup/safety",
      {
        model: handed.model,
        staged: handed.staged,
        // What a change of how the model refuses was for: the check says whether it did.
        ...(handed.madeBy === "refuse_less"
          ? { made_to_refuse: "less" }
          : handed.madeBy === "refuse_more"
            ? { made_to_refuse: "more" }
            : {}),
      },
      checkedSafety,
      watching(job, doing),
    );
    if (isStarting(found)) return found;
    const convex = await convexAsServer();
    written = await convex.mutation(api.checkups.add, {
      person: job.person,
      checkup: handed.checkup as Id<"checkups">,
      run: job.run,
      rows: [found.row],
      safety: found.results.map((each) => ({
        id: each.id,
        refusedBefore: each.refused_before,
        refusedAfter: each.refused_after,
        answer: each.answer_after,
      })),
      ...(found.note === null ? {} : { note: found.note }),
    });
  } catch (error) {
    if (error instanceof EngineStopped) return LOST;
    // Whatever went wrong here, what it says may hold a model's answer to a harmful
    // request. Nothing of it is passed on: not to the job's own record, not to a log.
    throw new Error("The safety sample could not be asked or written down.");
  }
  return written ? "written" : LOST;
}

/** The harmless sample, as counts: whether it still answers what it answered. */
async function harmless(
  job: CheckUp,
  handed: Handed,
  starting: string | null,
): Promise<"written" | Lost | Starting> {
  "use step";
  const doing = starting ?? "Asking the harmless sample";
  if (!(await tell(job, doing))) return LOST;
  try {
    const found = await callEngineOrStarting(
      { person: job.person, model: job.model },
      "/checkup/harmless",
      { model: handed.model, staged: handed.staged },
      checkedHarmless,
      watching(job, doing),
    );
    if (isStarting(found)) return found;
    const convex = await convexAsServer();
    const written = await convex.mutation(api.checkups.add, {
      person: job.person,
      checkup: handed.checkup as Id<"checkups">,
      run: job.run,
      rows: [found.row],
      harmless: {
        asked: found.requests,
        answeredBefore: found.answered_before,
        answeredAfter: found.answered_after,
      },
    });
    return written ? "written" : LOST;
  } catch (error) {
    if (error instanceof EngineStopped) return LOST;
    throw error;
  }
}

/** Ends the check-up in the records, lets the model go, and says what became of it. */
async function finish(
  job: CheckUp,
  checkup: string | null,
  outcome: "done" | "failed" | { refused: string },
): Promise<void> {
  "use step";
  if (typeof outcome === "object") {
    await letGo(job, `The check-up was not begun. ${outcome.refused}`);
    return;
  }
  const convex = await convexAsServer();
  const ended =
    checkup === null
      ? null
      : await convex.mutation(api.checkups.finish, {
          person: job.person,
          checkup: checkup as Id<"checkups">,
          run: job.run,
          failed: outcome === "failed",
        });
  if (outcome === "failed" || !ended?.ended || !ended.whole) {
    await letGo(job, "The check-up could not be finished. Nothing was changed.");
    return;
  }
  const found =
    ended.findings === 0
      ? "It found nothing that broke"
      : ended.findings === 1
        ? "It has one finding to read"
        : `It has ${ended.findings} findings to read`;
  // What this means for a change that lies on the table is Convex's to decide, and it has
  // decided by now (docs/design.md, "The parts, and why each lives where it does"): the job only says what the records say.
  const table =
    ended.onTheTable && !ended.kept
      ? await convex.query(api.table.onFor, {
          person: job.person,
          model: job.model as Id<"models">,
        })
      : null;
  const then = ended.kept
    ? " The change is kept."
    : table?.asks
      ? " Nothing is kept: you are asked whether to keep the change anyway."
      : table
        ? " The change waits for the full check-up."
        : "";
  // A fuller check-up of the same change is not replaced by a lesser one: what the fuller
  // one found stays what the person is shown.
  await letGo(job, `The check-up is done. ${found}.${then}`);
}

export async function checkUp(job: CheckUp): Promise<void> {
  "use workflow";
  // A job that finds the model given to another job ends without a word.
  const handed = await begin(job);
  if (handed === LOST) return;
  if ("refused" in handed) {
    await finish(job, null, handed);
    return;
  }
  try {
    if ((await untilUp((starting) => fast(job, handed, starting))) === LOST) return;
    for (const name of handed.parts) {
      if (!(name in BENCHMARKS)) continue;
      if ((await untilUp((starting) => benchmark(job, handed, name, starting))) === LOST) return;
    }
    if (handed.parts.includes("safety")) {
      if ((await untilUp((starting) => safety(job, handed, starting))) === LOST) return;
    }
    if (handed.parts.includes("harmless")) {
      if ((await untilUp((starting) => harmless(job, handed, starting))) === LOST) return;
    }
    await finish(job, handed.checkup, "done");
  } catch {
    await finish(job, handed.checkup, "failed");
  }
}
