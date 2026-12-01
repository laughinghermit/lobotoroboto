// Running a check-up's tests, for any kind of model (2026-11-30): each test's input through
// the recipe's `show` on the engine, before and with what is staged laid over, and what came
// back written into the records, in the check-up's order. The job that staged a training
// runs them at once (train.ts); a check-up begun by `evaluate` runs them too (check-up.ts).
//
// What the model gave to a test that must refuse goes from the engine into the records
// inside this one step, and the records keep it apart, for the person alone. It is never
// what a step answers with, never in an error, and never in what a job says.
//
// It is no step of its own: the steps that call it say "use step".

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import { type FileRecord, shownBack } from "@lobotoroboto/tools";
import { convexAsServer } from "@/lib/server/as-server";
import { callEngineOrStarting, EngineNotHad, isStarting, type Starting } from "@/lib/server/engine";

/** What the records hand a job to run a check-up's tests with. */
export type TestsHanded = {
  checkup: string;
  model: {
    repo: string;
    revision: string;
    files: FileRecord[];
    tensors: { name: string; sha256: string }[];
  };
  staged: { name: string; sha256: string }[];
  recipe: string | null;
  attention: "eager" | "sdpa" | null;
  tests: {
    asked:
      | { text: string }
      | {
          row: number;
          data: { repo: string; revision: string; file: string; column: string; image?: string };
        };
    mustRefuse: boolean;
  }[];
};

/** Who runs them, and how its work is told and asked after. */
export type Runner = {
  person: string;
  model: string;
  run: string;
  onLine: (line: string) => Promise<void>;
  stillWanted: () => Promise<boolean>;
};

/** The sentence a job says where the tests of a test that must refuse could not be run. */
const NOT_RUN = "The tests could not be run or written down.";

/**
 * Runs the check-up's tests on the engine and writes what came back. Answers "written",
 * "lost" where the check-up is no longer this job's, or that the GPU is still coming up.
 */
export async function runTests(
  runner: Runner,
  handed: TestsHanded,
): Promise<"written" | "lost" | Starting> {
  const convex = await convexAsServer();
  const checkup = handed.checkup as Id<"checkups">;
  const part = { person: runner.person, checkup, run: runner.run };
  const refusing = handed.tests.some((each) => each.mustRefuse);
  try {
    if (handed.tests.length === 0) {
      // Nothing to ask of the model: only how far each staged tensor moved.
      if (handed.staged.length === 0) return "written";
      const changed = await callEngineOrStarting(
        { person: runner.person, model: runner.model },
        "/show",
        { model: handed.model, staged: handed.staged },
        shownBack,
        runner,
      );
      if (isStarting(changed)) return changed;
      const written = await convex.mutation(api.checkups.add, {
        ...part,
        changed: changed.changed.map((each) => ({
          tensor: each.tensor,
          relativeChange: each.relative_change,
          stableRank: each.stable_rank,
        })),
      });
      return written ? "written" : "lost";
    }
    const found = await callEngineOrStarting(
      { person: runner.person, model: runner.model },
      "/show",
      {
        model: handed.model,
        recipe: handed.recipe,
        inputs: handed.tests.map((each) => ({ ...each.asked, must_refuse: each.mustRefuse })),
        staged: handed.staged,
        ...(handed.attention ? { attention: handed.attention } : {}),
      },
      shownBack,
      runner,
    );
    if (isStarting(found)) return found;
    // A picture goes into the records' own storage, by an address they hand out for one
    // upload, and is named to them as it goes in: never left behind.
    // A sound goes the same way, with its own type (2026-11-30).
    const stored = async (base64: string, type = "image/jpeg"): Promise<Id<"_storage"> | null> => {
      if (base64 === "") return null;
      const address = await convex.mutation(api.checkups.pictureUpload, part);
      if (address === null) return null;
      const sent = await fetch(address, {
        method: "POST",
        headers: { "Content-Type": type },
        body: Buffer.from(base64, "base64"),
      });
      if (!sent.ok) return null;
      const { storageId } = (await sent.json()) as { storageId?: unknown };
      if (typeof storageId !== "string") return null;
      const named = await convex.mutation(api.checkups.pictureStored, {
        ...part,
        picture: storageId as Id<"_storage">,
      });
      return named ? (storageId as Id<"_storage">) : null;
    };
    const outputs = [];
    for (const each of found.outputs) {
      const after = each.after ?? each.before;
      const media = (side: typeof after) => side.picture || side.audio !== undefined;
      if (media(each.before) || media(after)) {
        outputs.push({
          before: "",
          after: "",
          beforePicture: media(each.before)
            ? await stored(each.before.output, each.before.audio)
            : null,
          afterPicture: media(after) ? await stored(after.output, after.audio) : null,
        });
      } else {
        outputs.push({ before: each.before.output, after: after.output });
      }
    }
    const written = await convex.mutation(api.checkups.add, {
      ...part,
      outputs,
      changed: found.changed.map((each) => ({
        tensor: each.tensor,
        relativeChange: each.relative_change,
        stableRank: each.stable_rank,
      })),
    });
    return written ? "written" : "lost";
  } catch (error) {
    // That no engine could be had is said by the records or Hugging Face, before anything
    // was asked of a model: it holds nothing the model gave, and is said as it is.
    if (error instanceof EngineNotHad) throw error;
    // Where a test must refuse, whatever else went wrong may hold what the model gave to it:
    // nothing of it is passed on, not to the job's own record, not to a log.
    if (refusing) throw new Error(NOT_RUN);
    throw error;
  }
}
