// The job that runs a check-up begun by `evaluate`, for any kind of model (2026-11-30): the
// tests of what is staged (and every test that stands from the earlier changes), or the
// tests that stand on the model as it is, each through the recipe's `show` before and with
// what is staged laid over, and how far each staged tensor moved.
//
// It looks, and changes nothing. What it found is decided by the records: once the tests'
// outputs are written, a check-up of what is staged waits for the person's agent to judge
// each one (`evaluate` with `verdicts`), and then settles the change.
//
// What a model gives to a test that must refuse goes from the engine into the records inside
// one step, kept apart for the person (tests.ts). The steps are safe to run twice. While the
// person's GPU comes up, the workflow waits for it its own way (until-up.ts).

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import { convexAsServer } from "@/lib/server/as-server";
import { EngineStopped, type Starting } from "@/lib/server/engine";
import { LOST, type Lost, letGo, lookingAs } from "@/lib/server/looking";
import { judgeApart, judgedSaid } from "./judge";
import { runTests, type TestsHanded } from "./tests";
import { untilUp } from "./until-up";

export type CheckUp = {
  person: string;
  model: string;
  /** The name under which the model was taken for looking, before this job was started. */
  run: string;
};

const { tell, watching } = lookingAs("check-up");

/** Begins the check-up in the records, which settle which tests it runs, in which order. */
async function begin(job: CheckUp): Promise<TestsHanded | { refused: string } | Lost> {
  "use step";
  if (!(await tell(job, "Getting ready for the check-up"))) return LOST;
  const convex = await convexAsServer();
  const handed = await convex.mutation(api.checkups.beginTestsFor, {
    person: job.person,
    model: job.model as Id<"models">,
    run: job.run,
  });
  if (!handed.ok) return { refused: handed.why };
  return {
    checkup: handed.checkup,
    model: handed.model,
    staged: handed.staged,
    recipe: handed.recipe,
    attention: handed.attention,
    tests: handed.tests,
  };
}

/** Runs the tests, and writes what the model gave to each. */
async function tests(
  job: CheckUp,
  handed: TestsHanded,
  starting: string | null,
): Promise<"written" | Lost | Starting> {
  "use step";
  const doing =
    starting ??
    (handed.tests.length > 0
      ? `Running ${handed.tests.length === 1 ? "its test" : `its ${handed.tests.length} tests`}`
      : "Measuring what changed");
  if (!(await tell(job, doing))) return LOST;
  const watched = watching(job, doing);
  try {
    const ran = await runTests(
      {
        person: job.person,
        model: job.model,
        run: job.run,
        onLine: async (line) => watched.onLine(line),
        stillWanted: watched.stillWanted,
      },
      handed,
    );
    return ran === "lost" ? LOST : ran;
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
): Promise<"judging" | undefined> {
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
  if ("judging" in ended && ended.judging) return "judging";
  const found =
    ended.findings === 0
      ? "It found nothing that broke"
      : ended.findings === 1
        ? "It has one finding to read"
        : `It has ${ended.findings} findings to read`;
  // What this means for a change that lies on the table is Convex's to decide, and it has
  // decided by now: the job only says what the records say.
  const table =
    ended.onTheTable && !ended.kept
      ? await convex.query(api.table.onFor, {
          person: job.person,
          model: job.model as Id<"models">,
        })
      : null;
  const then = ended.kept
    ? " The change is committed."
    : table?.asks
      ? " Nothing is committed: you are asked whether to commit the change anyway."
      : "";
  await letGo(job, `The check-up is done. ${found}.${then}`);
}

/**
 * The tests ran and wait for their verdicts. On the hosted service the judge apart gives them,
 * in this step of its own (judge.ts), and the records decide; elsewhere the agent judges.
 */
async function judged(job: CheckUp): Promise<void> {
  "use step";
  const apart = await judgeApart(job.person, job.model).catch(() => "not judged" as const);
  if (apart === "not judged") {
    await letGo(job, "The tests ran. The judge apart could not judge them: nothing is committed.");
    return;
  }
  await letGo(
    job,
    apart
      ? judgedSaid("The tests ran", apart)
      : "The tests ran. They wait for the agent to judge each one.",
  );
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
    if ((await untilUp((starting) => tests(job, handed, starting))) === LOST) return;
    if ((await finish(job, handed.checkup, "done")) === "judging") await judged(job);
  } catch {
    await finish(job, handed.checkup, "failed");
  }
}
