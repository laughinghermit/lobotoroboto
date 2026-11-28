// The job that makes a change, once the person said yes to it.
//
// It starts when the doctor asks, and until the person answers it only waits. It holds
// no yes and can make none. When it is woken, or every so often, it asks Convex how the
// request stands. On a yes it asks Convex to use that yes up for this one job, and Convex
// makes the request's text again from the records before it agrees (docs/design.md,
// "Consent"). Only then is anything touched: the change is made on a working copy,
// measured, checked, and staged on the model's operating table with what the check found.
//
// The job keeps nothing, and has no call that could. One yes is for one change: Convex
// itself keeps the change, under that yes, where the check it named found nothing. Where
// a check found something, the change lies on the table and the window asks the person.
// Where the yes said that the full check-up decides, it lies there until that is done.
//
// The steps are safe to run twice. Convex hands the same job the same work again, takes
// the same staging again with the same answer, and refuses any other job. While the
// person's GPU comes up, the workflow waits for it its own way (until-up.ts).

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import { checkedOf, type FileRecord, made, measuresOf, testedOf } from "@lobotoroboto/tools";
import { ConvexError } from "convex/values";
import { createHook, FatalError, getWorkflowMetadata, sleep } from "workflow";
import { convexAsServer } from "@/lib/server/as-server";
import {
  callEngineOrStarting,
  EngineRefused,
  EngineStopped,
  isStarting,
  type Starting,
} from "@/lib/server/engine";
import { untilUp } from "./until-up";

export type MakeChange = { person: string; model: string; request: string };

/** What a job is handed with the yes: the plan as the records have it, and nothing else. */
type Work = {
  // The model as its history has it: its files, with these tensors laid over.
  model: {
    repo: string;
    revision: string;
    files: FileRecord[];
    tensors: { name: string; sha256: string }[];
  };
  plan: { prompt: string; subject: string; target: string; places: number[] };
  // The tests of the change: written with its plan, and the person's own facts about the
  // same subject and the same matter (Convex's plans.ts, `testsOf`).
  rewordings: string[];
  held: string[];
  neighbours: string[];
};

// How often the job looks by itself, in case the wake from the window was lost.
const LOOK_EVERY = "45s";
// While the engine works, how often the job asks whether the change is still wanted. The
// person, or the doctor, may take it off the table at any moment.
const ASK_EVERY = 3_000;
// A request waits an hour at most. This is a little more than that, in looks.
const MOST_LOOKS = 100;

/** A refusal of Convex's is final: trying again would get the same answer. */
function final(error: unknown): never {
  if (error instanceof ConvexError && typeof error.data === "string") {
    throw new FatalError(error.data);
  }
  throw error;
}

async function standing(job: MakeChange): Promise<string> {
  "use step";
  const convex = await convexAsServer();
  const stands = await convex.query(api.requests.state, {
    person: job.person,
    request: job.request as Id<"requests">,
  });
  return stands.state;
}

async function tell(job: MakeChange, text: string): Promise<void> {
  "use step";
  const convex = await convexAsServer();
  // What became of the job's work is said in lobotoroboto's own words, not the doctor's.
  await convex.mutation(api.looks.say, {
    person: job.person,
    model: job.model as Id<"models">,
    by: "job",
    text,
  });
}

/** Uses the person's yes up for this one job. Answers with the work, or with why not. */
async function spendTheYes(
  job: MakeChange,
  run: string,
): Promise<{ ok: true; work: Work } | { ok: false; why: string }> {
  "use step";
  const convex = await convexAsServer();
  const used = await convex.mutation(api.requests.use, {
    person: job.person,
    request: job.request as Id<"requests">,
    run,
  });
  if (!used.ok) return used;
  return {
    ok: true,
    work: {
      model: {
        repo: used.model.repo,
        revision: used.model.revision,
        files: used.model.files,
        tensors: used.model.tensors,
      },
      plan: {
        prompt: used.plan.prompt,
        subject: used.plan.subject,
        target: used.plan.target,
        places: used.plan.places,
      },
      rewordings: used.rewordings,
      held: used.held,
      neighbours: used.neighbours,
    },
  };
}

/**
 * Has the engine make the change on a working copy, and stages what it made with what
 * was measured and what the check after it found.
 *
 * The engine tries the edit at each planned layer, measures each try, and keeps the best
 * one's tensor in the store, under the sha256 of what it is. It writes to nothing of the
 * model's own. What the tensor was before is not said here at all: the records know.
 *
 * The work goes on only while the change is wanted. If the person or the doctor takes it
 * off the operating table, the call to the engine is ended within a few seconds, and the
 * engine stops its work.
 */
async function change(
  job: MakeChange,
  run: string,
  work: Work,
): Promise<"kept" | "asks" | "waits" | "stopped" | Starting> {
  "use step";
  const convex = await convexAsServer();
  const model = job.model as Id<"models">;
  const onTheTable = () => convex.query(api.table.onFor, { person: job.person, model });

  // What became of this yes's work so far, as the records have it.
  const became = await convex.query(api.requests.became, {
    person: job.person,
    request: job.request as Id<"requests">,
  });
  // Run again after a restart, with the change made already: there is nothing left to do.
  // It was kept, or it lies on the table.
  if (became === "kept" || became === "asks" || became === "waits") return became;
  // Taken off the table before the work began.
  if (became !== "working") return "stopped";

  // The first time it is asked, whether the change is still wanted is asked of the records.
  let asked = 0;
  let wanted = true;
  try {
    const result = await callEngineOrStarting(
      { person: job.person, model: job.model },
      "/change",
      {
        model: work.model,
        prompt: work.plan.prompt,
        subject: work.plan.subject,
        target: work.plan.target,
        places: work.plan.places,
        rewordings: work.rewordings.slice(0, 10),
        held: work.held.slice(0, 8),
        neighbours: work.neighbours.slice(0, 24),
      },
      made,
      {
        // How the work goes right now is said at the operating table, one sentence in the
        // place of the last. It is no part of the model's record.
        onLine: async (line) => {
          await convex.mutation(api.table.tell, { person: job.person, model, run, line });
        },
        stillWanted: async () => {
          if (Date.now() - asked < ASK_EVERY) return wanted;
          asked = Date.now();
          wanted = (await onTheTable())?.request === job.request;
          return wanted;
        },
      },
    );
    if (isStarting(result)) return result;
    // Staged with what the check found, the change is settled by Convex at once: kept,
    // under the person's yes, where the check that yes named found nothing.
    return await convex.mutation(api.table.stage, {
      person: job.person,
      model,
      run,
      // A mixture of experts' edit changes several tensors, and names them all.
      tensors: result.tensors ?? [result.tensor],
      measures: measuresOf(result),
      checked: checkedOf(result),
      // Every test of the change, with what the model answered: for its history.
      tested: testedOf(result),
    });
  } catch (error) {
    if (error instanceof EngineStopped && !wanted) return "stopped";
    // The engine said no, and why. Trying again would get the same answer.
    if (error instanceof EngineRefused) throw new FatalError(error.reason);
    return final(error);
  }
}

/** Gives the operating table back, if this job holds it and staged nothing. */
async function giveBack(job: MakeChange, run: string): Promise<void> {
  "use step";
  const convex = await convexAsServer();
  await convex.mutation(api.table.release, {
    person: job.person,
    model: job.model as Id<"models">,
    run,
  });
}

export async function makeChange(job: MakeChange): Promise<void> {
  "use workflow";
  const run = getWorkflowMetadata().workflowRunId;
  // One job waits on one request. A second one started for the same request ends here.
  const woken = createHook<null>({ token: `yes:${job.request}` });
  if (await woken.getConflict()) return;

  const wakes = woken[Symbol.asyncIterator]();
  let wake = wakes.next();
  let stands = await standing(job);
  for (let looks = 0; stands === "waiting" && looks < MOST_LOOKS; looks++) {
    const first = await Promise.race([
      wake.then(() => "woken" as const),
      sleep(LOOK_EVERY).then(() => "slept" as const),
    ]);
    if (first === "woken") wake = wakes.next();
    stands = await standing(job);
  }
  // A no, a request that was taken back, or one nobody answered: there is nothing to do.
  if (stands !== "approved") return;

  const used = await spendTheYes(job, run);
  if (!used.ok) {
    await tell(job, `The change was not made: ${used.why}`);
    return;
  }
  try {
    // That the change is being made, the operating table says. That it was kept, the
    // model's history says. That a check found something, the table says again. The window
    // reads each there. The job adds a line only for what nothing else tells.
    const how = await untilUp(() => change(job, run, used.work));
    if (how === "stopped") {
      await tell(job, "The change was stopped before it was made. Nothing was changed.");
    }
  } catch (error) {
    await giveBack(job, run);
    const why = error instanceof FatalError ? ` ${error.message}` : "";
    await tell(job, `The change could not be made. Nothing was changed.${why}`);
  }
}
