// What the jobs that only look at a model share: how one of them holds the model while it
// works, says how its work goes, and learns that the model was given to another.
//
// One job looks at a model at a time. Which one is written in the records (models.ts): a
// job that has said nothing for ten minutes is taken to be gone.

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import { convexAsServer } from "./as-server";

/** A job that looks at a model: whose model, which, and the name it was taken under. */
export type Looking = { person: string; model: string; run: string };

/** What a step answers when the model was meanwhile given to another job. */
export const LOST = "lost";
export type Lost = typeof LOST;

// While the engine is at work and says nothing new, the records are still told that the
// job is alive, this often.
const TELL_EVERY = 30_000;

/** The two ways a job of one kind keeps the records told of its work. */
export function lookingAs(kind: string) {
  /**
   * Says how the job's work goes right now. One sentence takes the place of the last.
   * Answers with whether the model is still this job's to look at.
   */
  async function tell(job: Looking, line: string): Promise<boolean> {
    const convex = await convexAsServer();
    return await convex.mutation(api.models.working, {
      person: job.person,
      model: job.model as Id<"models">,
      kind,
      run: job.run,
      line,
    });
  }

  /**
   * Watches one call to the engine, for a step that has just told the records what it is
   * about to do. What the engine says of its work is passed on at once, and while it says
   * nothing new the records are still told that the job is alive. Once they answer that
   * the model was given to another job, the call is ended.
   */
  function watching(job: Looking, first: string) {
    let line = first;
    let told = Date.now();
    let mine = true;
    return {
      onLine(said: string) {
        line = said;
        told = 0;
      },
      async stillWanted() {
        if (Date.now() - told < TELL_EVERY) return mine;
        told = Date.now();
        mine = await tell(job, line);
        return mine;
      },
    };
  }

  return { tell, watching };
}

/**
 * Takes a model for looking, here and now, under a new name, and starts the job that goes
 * by that name. Of two asked in the same breath only one is started. Answers with whether
 * it was.
 */
export async function takenFor(
  person: string,
  model: string,
  kind: string,
  begin: (run: string) => Promise<unknown>,
): Promise<boolean> {
  const run = crypto.randomUUID();
  const convex = await convexAsServer();
  const at = { person, model: model as Id<"models">, run };
  const taken = await convex.mutation(api.models.working, {
    ...at,
    kind,
    line: "Waiting to start",
  });
  if (!taken) return false;
  try {
    await begin(run);
  } catch (error) {
    // A job that could not be started must not keep the model.
    await convex.mutation(api.models.worked, at);
    throw error;
  }
  return true;
}

/** Lets the model go, and says what became of the work, in lobotoroboto's own words. */
export async function letGo(job: Looking, line: string): Promise<void> {
  const convex = await convexAsServer();
  const model = job.model as Id<"models">;
  await convex.mutation(api.models.worked, { person: job.person, model, run: job.run });
  await convex.mutation(api.looks.say, { person: job.person, model, by: "job", text: line });
}
