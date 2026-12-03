// The job that makes a change of a kind, once the person said yes to it: a change of how a
// model refuses, or a shrink for one use (docs/design.md, "The kinds of change").
//
// It waits until the person answers, and holds no yes and can make none. On a yes it asks
// Convex to use that yes up for this one job, and Convex makes the request's text again
// from the records before it agrees. Only then is anything touched: the engine makes the
// change on a working copy, and the job writes down what it made and stages the changed
// tensors on the model's operating table.
//
// The job keeps nothing, and has no call that could. A change of a kind waits on the table
// for the full check-up, and Convex keeps it under the one yes if that finds nothing; one
// made to refuse less it never keeps by itself: only the person does, in the window.
//
// The steps are safe to run twice. Convex hands the same job the same work again, takes
// the same writing and staging again with the same answer, and refuses any other job.
// While the person's GPU comes up, the workflow waits for it its own way (until-up.ts).

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import { NO_DIRECT_EDIT } from "@lobotoroboto/convex/words";
import {
  checkedOfMethod,
  type FileRecord,
  measuresOfMerge,
  measuresOfPull,
  mergeCombined,
  pullCompared,
} from "@lobotoroboto/tools";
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
import { personsToken } from "@/lib/server/hub";
import { untilUp } from "./until-up";

export type ChangeOfAKind = { person: string; model: string; request: string };

/** What a job is handed with the yes: the kind and its settings as the records have them. */
type Work = {
  model: {
    repo: string;
    revision: string;
    files: FileRecord[];
    tensors: { name: string; sha256: string }[];
  };
  method: {
    id: string;
    // A merge: the other model's tensors to lay over, whole, as the records settled them,
    // and each tensor both sides changed, by its three states, for the engine to combine.
    settings:
      | {
          kind: "merge";
          tensors: { name: string; after: string; dtype: string; shape: number[] }[];
          combined?: Combining[];
        }
      // A pull of others' changes: the newer revision and its files, and what comes in as
      // the engine compared it before the yes.
      | {
          kind: "pull";
          to: string;
          files: FileRecord[];
          tensors: { name: string; after: string; dtype: string; shape: number[] }[];
          merged: string[];
        };
  };
};

/** Three states of a tensor, each a sha256, or none: as the model's own files have it. */
type States = { shared: string | null; ours: string | null; theirs: string | null };
/** One tensor a merge combines, with its scales where it is stored as fp8. */
type Combining = States & { name: string; scales?: States & { name: string } };

/** The same tensors, by name and what each becomes, whatever the order. */
function same(
  one: readonly { name: string; after: string }[],
  other: readonly { name: string; after: string }[],
): boolean {
  const key = (list: readonly { name: string; after: string }[]) =>
    list
      .map((each) => `${each.name} ${each.after}`)
      .sort()
      .join("\n");
  return key(one) === key(other);
}

// How often the job looks by itself, in case the wake from the window was lost.
const LOOK_EVERY = "45s";
// While the engine works, how often the job asks whether the change is still wanted.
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

async function standing(job: ChangeOfAKind): Promise<string> {
  "use step";
  const convex = await convexAsServer();
  const stands = await convex.query(api.requests.state, {
    person: job.person,
    request: job.request as Id<"requests">,
  });
  return stands.state;
}

async function tell(job: ChangeOfAKind, text: string): Promise<void> {
  "use step";
  const convex = await convexAsServer();
  // What became of the job's work is said in LobotoRoboto's own words, not the doctor's.
  await convex.mutation(api.looks.say, {
    person: job.person,
    model: job.model as Id<"models">,
    by: "job",
    text,
  });
}

/** Uses the person's yes up for this one job. Answers with the work, or with why not. */
async function spendTheYes(
  job: ChangeOfAKind,
  run: string,
): Promise<{ ok: true; work: Work } | { ok: false; why: string }> {
  "use step";
  const convex = await convexAsServer();
  const used = await convex.mutation(api.requests.useForMethod, {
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
      method: { id: used.method.id, settings: used.method.settings },
    },
  };
}

/**
 * Has the engine make the change on a working copy, writes down what it made, and stages
 * the changed tensors with what was measured. The work goes on only while the change is
 * wanted: taken off the table, the call to the engine is ended within a few seconds, and
 * the engine stops its work. A result that comes after that is refused by the records.
 */
async function make(
  job: ChangeOfAKind,
  run: string,
  work: Work,
): Promise<"kept" | "asks" | "waits" | "stopped" | Starting> {
  "use step";
  const convex = await convexAsServer();
  const model = job.model as Id<"models">;
  const method = work.method.id as Id<"methods">;
  const became = await convex.query(api.requests.became, {
    person: job.person,
    request: job.request as Id<"requests">,
  });
  // Run again after a restart, with the change staged already: there is nothing left to do.
  if (became === "kept" || became === "asks" || became === "waits") return became;
  // Taken off the table before the work began.
  if (became !== "working") return "stopped";

  // The first time it is asked, whether the change is still wanted is asked of the records.
  let asked = 0;
  let wanted = true;
  const options = {
    // How the work goes right now is said at the operating table, one sentence in the
    // place of the last.
    onLine: async (line: string) => {
      await convex.mutation(api.table.tell, { person: job.person, model, run, line });
    },
    stillWanted: async () => {
      if (Date.now() - asked < ASK_EVERY) return wanted;
      asked = Date.now();
      wanted =
        (await convex.query(api.table.onFor, { person: job.person, model }))?.request ===
        job.request;
      return wanted;
    },
  };
  const { settings } = work.method;
  try {
    const stage = (
      tensors: { name: string; after: string; dtype: string; shape: number[] }[],
      measures: string,
    ) =>
      convex.mutation(api.table.stage, {
        person: job.person,
        model,
        run,
        tensors,
        measures,
        checked: checkedOfMethod(),
      });
    if (settings.kind === "merge") {
      // What only the other side changed is laid over whole: the tensors are the other
      // model's, and the engine's store holds them already. What both changed, the engine
      // combines from its three states, and answers each that differs from this model's;
      // the same three states always give the same fingerprints, so a retry stages the same.
      // The records hold what is staged to the plan (table.ts, `stage`). The full check-up,
      // with the tests of both branches, decides.
      const combining = settings.combined ?? [];
      let made: { name: string; after: string; dtype: string; shape: number[] }[] = [];
      if (combining.length > 0) {
        // It reads only the store and the model's own files: no token goes with it.
        const answered = await callEngineOrStarting(
          { person: job.person, model: job.model },
          "/merge/combine",
          { model: work.model, tensors: combining },
          mergeCombined,
          options,
        );
        if (isStarting(answered)) return answered;
        made = answered.combined;
      }
      const tensors = [...settings.tensors, ...made];
      if (tensors.length === 0) {
        throw new FatalError(
          "Added together, the changes both branches made leave this model as it is: there is nothing to merge.",
        );
      }
      await convex.mutation(api.methods.made, {
        person: job.person,
        method,
        run,
        made: {
          kind: "merge",
          tensors: settings.tensors.length,
          ...(combining.length > 0 ? { combined: combining.length } : {}),
        },
      });
      return await stage(tensors, measuresOfMerge(tensors.length, made.length));
    }
    if (settings.kind === "pull") {
      // The engine compares the newer revision again, here where the change is made: what
      // comes in is in its store then, and it is staged only where it is what the yes read.
      const token = await personsToken(job.person);
      const again = await callEngineOrStarting(
        { person: job.person, model: job.model },
        "/pull/compare",
        { model: work.model, revision: settings.to, files: settings.files },
        pullCompared,
        { ...options, ...(token === null ? {} : { hubToken: token }) },
      );
      if (isStarting(again)) return again;
      if (
        again.collisions.length > 0 ||
        !same(again.coming, settings.tensors) ||
        [...again.merged].sort().join("\n") !== [...settings.merged].sort().join("\n")
      ) {
        throw new FatalError(
          "The repository's newer revision did not compare as it did when the yes was given. Ask again.",
        );
      }
      await convex.mutation(api.methods.made, {
        person: job.person,
        method,
        run,
        made: { kind: "pull", tensors: settings.tensors.length },
      });
      return await stage(settings.tensors, measuresOfPull(settings.tensors.length));
    }
    // A direct edit of tensors is no longer made (2026-11-30): the records refuse a yes to
    // one, and a job that finds one makes nothing.
    throw new FatalError(NO_DIRECT_EDIT);
  } catch (error) {
    if (error instanceof EngineStopped && !wanted) return "stopped";
    // The engine said no, and why. Trying again would get the same answer.
    if (error instanceof EngineRefused) throw new FatalError(error.reason);
    return final(error);
  }
}

/** Says that the change came to nothing, and gives the table back if this job holds it. */
async function giveUp(job: ChangeOfAKind, run: string, work: Work): Promise<void> {
  "use step";
  const convex = await convexAsServer();
  await convex.mutation(api.methods.failed, {
    person: job.person,
    method: work.method.id as Id<"methods">,
    run,
  });
  await convex.mutation(api.table.release, {
    person: job.person,
    model: job.model as Id<"models">,
    run,
  });
}

export async function changeOfAKind(job: ChangeOfAKind): Promise<void> {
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
    // That the change is being made, the operating table says. That it waits for the full
    // check-up, the table says too. The job adds a line only for what nothing else tells.
    const how = await untilUp(() => make(job, run, used.work));
    if (how === "stopped") {
      await giveUp(job, run, used.work);
      await tell(job, "The change was stopped before it was made. Nothing was changed.");
    }
  } catch (error) {
    await giveUp(job, run, used.work);
    const why = error instanceof FatalError ? ` ${error.message}` : "";
    await tell(job, `The change could not be made. Nothing was changed.${why}`);
  }
}
