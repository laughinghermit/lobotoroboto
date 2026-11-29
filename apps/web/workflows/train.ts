// The job that waits for the person's yes to a training, and then trains.
//
// It trains an adapter on a working copy of the model, a few steps at a time, each a call
// to the engine of a minute or two at most. After each call it writes down how far it is:
// the loss at each step, and where the adapter stands in the engine's store. So a restart
// in the middle goes on from the steps that were written, and nothing is trained twice.
//
// What it learned is then merged into the weights and staged on the operating table, or
// it is kept beside the weights, and the model stays as it is. Merged, it waits there for
// the full check-up, and Convex keeps it under the person's one yes if that finds nothing
// (docs/design.md, "Consent"). The job keeps nothing. Which of the two, how many steps, and on which text: all of that is the
// training as the records have it, and as the person said yes to it. Nothing of it
// comes from what a tool or this job was told.
//
// The job can do nothing before a yes. It asks Convex, and Convex alone says whether there
// is one. While the person's GPU comes up, the workflow waits for it its own way
// (until-up.ts).

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import {
  checkedOfTraining,
  type FileRecord,
  type ForgotEnd,
  type ForgotSteps,
  forgotEnd,
  forgotSteps,
  measuresOfTraining,
  type TrainedEnd,
  trainedEnd,
  trainedSteps,
} from "@lobotoroboto/tools";
import { createHook, getWorkflowMetadata, sleep } from "workflow";
import { convexAsServer } from "@/lib/server/as-server";
import {
  callEngineOrStarting,
  EngineStopped,
  isStarting,
  type Starting,
} from "@/lib/server/engine";
import { untilUp } from "./until-up";

export type Train = { person: string; model: string; request: string };

/** What a job is handed with the yes: the training as the records have it. */
type Work = {
  // The model as its history has it: its files, with these tensors laid over.
  model: {
    repo: string;
    revision: string;
    files: FileRecord[];
    tensors: { name: string; sha256: string }[];
  };
  training: {
    id: string;
    data: { repo: string; revision: string; file: string; column: string; image?: string };
    steps: number;
    rank: number;
    learningRate: string;
    merge: boolean;
    // To learn the text, or to forget it. A forgetting is always merged.
    aim: "learn" | "forget";
  };
};

// How often the job looks by itself, in case the wake from the window was lost.
const LOOK_EVERY = "45s";
// A request waits an hour at most. This is a little more than that, in looks.
const MOST_LOOKS = 100;
// How many steps one call to the engine takes. On a laptop a step of a small model is a
// few seconds, so a call stays well under a few minutes.
const STEPS_AT_A_TIME = 10;
// While the engine works, how often the job asks whether the training is still wanted.
const ASK_EVERY = 3_000;

async function standing(job: Train): Promise<string> {
  "use step";
  const convex = await convexAsServer();
  const stands = await convex.query(api.requests.state, {
    person: job.person,
    request: job.request as Id<"requests">,
  });
  return stands.state;
}

async function tell(job: Train, text: string): Promise<void> {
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
  job: Train,
  run: string,
): Promise<{ ok: true; work: Work } | { ok: false; why: string }> {
  "use step";
  const convex = await convexAsServer();
  const used = await convex.mutation(api.requests.useForTraining, {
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
      training: {
        id: used.training.id,
        data: used.training.data,
        steps: used.training.steps,
        rank: used.training.rank,
        learningRate: used.training.learningRate,
        merge: used.training.merge,
        aim: used.training.aim,
      },
    },
  };
}

/**
 * What the engine is told a training is, the same at every call of one training; and how its
 * attention is computed, as the records have it (`trainings.standing`): named in the plan,
 * or turned to by the engine itself at the first step.
 */
function asTrained(work: Work, attention: "eager" | "sdpa" | null) {
  return {
    model: work.model,
    data: work.training.data,
    rank: work.training.rank,
    learning_rate: Number(work.training.learningRate),
    // A forgetting says so at every call. A teaching that learns is told as it always was.
    ...(work.training.aim === "forget" ? { aim: "forget" } : {}),
    ...(attention ? { attention } : {}),
  };
}

/**
 * Takes the next few steps, from where the records say the training stands, and writes
 * them down. Answers with how it stands then: it goes on, it has taken enough, or the
 * job no longer holds the table and keeps nothing.
 */
async function someSteps(
  job: Train,
  run: string,
  work: Work,
): Promise<"goes on" | "enough" | "lost" | Starting> {
  "use step";
  const convex = await convexAsServer();
  const model = job.model as Id<"models">;
  const training = work.training.id as Id<"trainings">;
  const where = () => convex.query(api.trainings.standing, { person: job.person, training, run });

  const at = await where();
  if (!at.held) return "lost";
  if (at.enough) return "enough";
  // The first time it is asked, whether the training is still wanted is asked of the records.
  let asked = 0;
  let wanted = true;
  const forget = work.training.aim === "forget";
  try {
    const found = await callEngineOrStarting(
      { person: job.person, model: job.model },
      "/train/steps",
      {
        ...asTrained(work, at.attention),
        from: { step: at.taken, adapter: at.adapter, optimizer: at.optimizer },
        steps: Math.min(STEPS_AT_A_TIME, work.training.steps - at.taken),
      },
      // A forgetting also says how ordinary text went at each step.
      forget ? forgotSteps : trainedSteps,
      {
        // How the work goes right now is said at the operating table, one sentence in the
        // place of the last.
        onLine: async (line) => {
          await convex.mutation(api.table.tell, { person: job.person, model, run, line });
        },
        // The person may take the training off the table at any moment. Then the call is
        // ended, and the engine stops.
        stillWanted: async () => {
          if (Date.now() - asked < ASK_EVERY) return wanted;
          asked = Date.now();
          wanted = (await where()).held;
          return wanted;
        },
      },
    );
    if (isStarting(found)) return found;
    await convex.mutation(api.trainings.progress, {
      person: job.person,
      training,
      run,
      from: at.taken,
      losses: found.losses,
      ...(forget ? { ordinaryLosses: (found as ForgotSteps).ordinary_losses } : {}),
      adapter: found.adapter,
      optimizer: found.optimizer,
      // The engine turned to the library's plain attention by itself: it is written down
      // with the training, and every later call names it.
      ...(found.attention ? { attention: found.attention } : {}),
    });
  } catch (error) {
    if (error instanceof EngineStopped) return "lost";
    throw error;
  }
  const now = await where();
  if (!now.held) return "lost";
  return now.enough ? "enough" : "goes on";
}

/**
 * Ends the training: measures the adapter on the rows that were held back and, when it is
 * to be merged, has the engine merge it into a working copy of the weights and stages
 * what that changed. Otherwise the adapter stays beside the weights, and the table is
 * given back with nothing on it.
 */
async function finish(
  job: Train,
  run: string,
  work: Work,
  starting: string | null,
): Promise<{ steps: number; better: boolean } | "lost" | Starting> {
  "use step";
  const convex = await convexAsServer();
  const model = job.model as Id<"models">;
  const training = work.training.id as Id<"trainings">;
  const written = await convex.query(api.trainings.latestFor, { person: job.person, model });
  if (written?.id !== training) return "lost";
  if (written.state === "trained" && written.heldBack) {
    // This step ran before and came to its end. All that may be left is to give the table
    // back, where nothing was staged.
    if (!work.training.merge) {
      await convex.mutation(api.table.release, { person: job.person, model, run });
    }
    return { steps: written.taken, better: didWhatWasAsked(work, written.heldBack) };
  }
  const at = await convex.query(api.trainings.standing, { person: job.person, training, run });
  if (!at.mine || at.adapter === null) return "lost";
  await convex.mutation(api.table.tell, {
    person: job.person,
    model,
    run,
    // While a GPU comes up, its line stays.
    line: starting ?? `Measuring what it learned on ${heldBackOf(work)}`,
  });
  // The first time it is asked, whether the training is still wanted is asked of the records.
  let asked = 0;
  let wanted = true;
  let ended: TrainedEnd | ForgotEnd;
  try {
    const answered = await callEngineOrStarting(
      { person: job.person, model: job.model },
      "/train/finish",
      { ...asTrained(work, at.attention), adapter: at.adapter, merge: work.training.merge },
      work.training.aim === "forget" ? forgotEnd : trainedEnd,
      {
        onLine: async (line) => {
          await convex.mutation(api.table.tell, { person: job.person, model, run, line });
        },
        // Taken off the table while it measures: the call is ended, and nothing is kept.
        stillWanted: async () => {
          if (Date.now() - asked < ASK_EVERY) return wanted;
          asked = Date.now();
          const now = await convex.query(api.trainings.standing, {
            person: job.person,
            training,
            run,
          });
          wanted = now.mine;
          return wanted;
        },
      },
    );
    if (isStarting(answered)) return answered;
    ended = answered;
  } catch (error) {
    if (error instanceof EngineStopped) return "lost";
    throw error;
  }
  // An image model's pictures, before and after, go into the records' own storage, each
  // a small JPEG, and are named to the records with the end of the training.
  const pictures =
    "kind" in ended && ended.kind === "image" ? await stored(job, run, work, ended) : undefined;
  if (work.training.merge) {
    await convex.mutation(api.table.stage, {
      person: job.person,
      model,
      run,
      tensors: ended.staged,
      measures: measuresOfTraining(written, written.losses, ended),
      checked: checkedOfTraining(ended),
    });
  }
  const counted = await convex.mutation(api.trainings.ended, {
    person: job.person,
    training,
    run,
    as: "trained",
    heldBack: ended.held_back,
    // How the model ran, so that the log says exactly what ran.
    ...(ended.ran ? { ran: ended.ran } : {}),
    // A forgetting says what it did to ordinary text beside it. A teaching says how many
    // rows it trained on and held back, and how a few held-back rows go on before and after.
    ...(work.training.aim === "forget"
      ? { ordinary: (ended as ForgotEnd).ordinary }
      : "rows" in ended
        ? {
            rows: { trained: ended.rows.trained, heldBack: ended.rows.held_back },
            answers: ended.answers,
            ...(pictures ? { pictures } : {}),
          }
        : {}),
  });
  // Taken off the table in the meantime: it keeps nothing, and is not called trained.
  if (!counted) return "lost";
  if (!work.training.merge) {
    // Nothing was staged: the adapter is beside the weights, and the model is as it was.
    await convex.mutation(api.table.release, { person: job.person, model, run });
  }
  return { steps: at.taken, better: didWhatWasAsked(work, ended.held_back) };
}

/**
 * Puts the pictures an image model made before and after its training into the records'
 * own file storage, each by an address the records hand out for one upload, and names each
 * to them as it goes in. One they do not keep in the end is taken away by them. What a
 * picture shows is the model's answer: it goes nowhere else, and into no line of the job's.
 */
async function stored(
  job: Train,
  run: string,
  work: Work,
  ended: TrainedEnd,
): Promise<Pictures | undefined> {
  const convex = await convexAsServer();
  const training = work.training.id as Id<"trainings">;
  const one = async (base64: string): Promise<Id<"_storage"> | null> => {
    const address = await convex.mutation(api.trainings.pictureUpload, {
      person: job.person,
      training,
      run,
    });
    if (address === null) return null;
    const sent = await fetch(address, {
      method: "POST",
      headers: { "Content-Type": "image/jpeg" },
      body: Buffer.from(base64, "base64"),
    });
    if (!sent.ok) return null;
    const { storageId } = (await sent.json()) as { storageId?: unknown };
    if (typeof storageId !== "string") return null;
    // Named to the records at once, so that it is never left behind in the storage.
    const named = await convex.mutation(api.trainings.pictureStored, {
      person: job.person,
      training,
      run,
      picture: storageId as Id<"_storage">,
    });
    return named ? (storageId as Id<"_storage">) : null;
  };
  // A picture the model's own safety checker withheld comes as nothing: nothing of it is
  // stored, and the records keep `null` for that side.
  const side = async (base64: string): Promise<Id<"_storage"> | null | undefined> =>
    base64 === "" ? null : ((await one(base64)) ?? undefined);
  const kept: Pictures = [];
  for (const pictured of ended.pictures ?? []) {
    const before = await side(pictured.before);
    const after = await side(pictured.after);
    if (before === undefined || after === undefined) return undefined;
    kept.push({ caption: pictured.caption, before, after });
  }
  return kept;
}

/** The pictures of a teaching as the records keep them: `null` for a side withheld. */
type Pictures = {
  caption: string;
  before: Id<"_storage"> | null;
  after: Id<"_storage"> | null;
}[];

/**
 * Whether it did what it was for, on the rows held back: a teaching that learns predicts
 * them better with the adapter, a forgetting worse.
 */
function didWhatWasAsked(work: Work, held: { without: number; with: number }): boolean {
  return work.training.aim === "forget" ? held.with > held.without : held.with < held.without;
}

/** What a training held back, as the job says it: an image model's pictures, or the text. */
function heldBackOf(work: Work): string {
  return work.training.data.image === undefined
    ? "the text that was held back"
    : "the pictures that were held back";
}

/** Says that the training came to nothing, and gives the table back if it is still held. */
async function giveUp(job: Train, run: string, work: Work): Promise<void> {
  "use step";
  const convex = await convexAsServer();
  await convex.mutation(api.trainings.ended, {
    person: job.person,
    training: work.training.id as Id<"trainings">,
    run,
    as: "failed",
  });
  await convex.mutation(api.table.release, {
    person: job.person,
    model: job.model as Id<"models">,
    run,
  });
}

export async function train(job: Train): Promise<void> {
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
    await tell(job, `The training was not run: ${used.why}`);
    return;
  }
  const { work } = used;
  try {
    // A few steps at a time, until every step is taken or it is asked to end.
    let how: "goes on" | "enough" | "lost" = "goes on";
    for (let calls = 0; how === "goes on" && calls <= work.training.steps; calls++) {
      // Waiting for a GPU to come up takes no call of these.
      how = await untilUp(() => someSteps(job, run, work));
    }
    const ended =
      how === "enough" ? await untilUp((starting) => finish(job, run, work, starting)) : "lost";
    if (ended === "lost") {
      await giveUp(job, run, work);
      await tell(job, "The training was stopped and taken off the table. Nothing was kept.");
      return;
    }
    if (work.training.aim === "forget") {
      const forgot = ended.better
        ? "It predicts the text that was held back worse than before, as was asked."
        : "It does not predict the text that was held back worse than before.";
      await tell(
        job,
        `The forgetting took ${ended.steps} steps. ${forgot} It is merged into a working copy and waits for the full check-up. It is kept if that finds nothing.`,
      );
      return;
    }
    const learned = ended.better
      ? `It predicts ${heldBackOf(work)} better than before.`
      : `It does not predict ${heldBackOf(work)} better than before.`;
    await tell(
      job,
      work.training.merge
        ? `The training took ${ended.steps} steps. ${learned} What it learned is merged into a working copy and waits for the full check-up. It is kept if that finds nothing.`
        : `The training took ${ended.steps} steps. ${learned} The adapter is kept beside the weights. The model is as it was.`,
    );
  } catch {
    await giveUp(job, run, work);
    await tell(job, "The training could not be finished. Nothing was changed.");
  }
}
