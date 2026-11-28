// The job that cleans up outside the records after a yes that removed a model of the
// person's, or their account: it cancels on Hugging Face, as the person, the GPUs' jobs
// that the yes ended, and has the engine forget what the removed models left in its store
// (lib/server/gpu.ts). The records wrote both down at the yes (removal.ts, engines.ts),
// and each is written off there once it is done.
//
// It is started right after the yes, by the window or the door (lib/server/wake.ts,
// `cleanUpAfter`); one runs for a person at a time, and a second start ends at once, its
// word passed on to the one that runs. Its two steps are safe to run twice: each asks the
// records what is still owed, and a job that is cancelled already, or files that are gone
// already, are written off all the same. Where a step fails in a way that trying again may
// mend, the workflow's own retries try again a little later.
//
// It does all of it as the person, with their sign-in, and a deleted account's sign-in is
// kept only for `CANCEL_WITHIN` after the yes (packages/convex/convex/cleanUp.ts). So no
// step asks anything outside the records after `until`, which ends well inside that time,
// and what could not be done by then stays where the records keep what is owed: for a
// removed model, the next GPU of the person's tries again (gpu.ts, `reach`); for a deleted
// account, the records take it away with the account, and a job nobody could cancel ends
// itself after five idle minutes.

import { CANCEL_WITHIN } from "@lobotoroboto/convex/cleanUp";
import { createHook, FatalError, RetryableError, sleep } from "workflow";
import type { Forgotten } from "../lib/server/forget";
import { type Cancelled, cancelLeftJobs, forgetOwed } from "../lib/server/gpu";

/** Whose clean-up, and until when anything may be asked outside the records for it. */
export type CleanUp = { person: string; until: number };

/** How long a step waits before it tries again. */
export const TRY_AGAIN_AFTER = 15_000;
/**
 * How much of `CANCEL_WITHIN` is kept back from the tries: the moments between the yes and
 * the start, and the longest one call outside the records may take once it was begun (a
 * call to the engine to forget is given a minute).
 */
export const KEPT_BACK = 2 * 60 * 1000;
/** How long the job stays, once done, for a word that more was left by another yes. */
const STAYS = "5s";

/** The name a person's clean-up goes by: one runs for a person at a time. */
export function cleanUpOf(person: string): string {
  return `clean-up:${person}`;
}

/** Until when a clean-up that starts now may ask anything outside the records. */
export function untilFromNow(): number {
  return Date.now() + CANCEL_WITHIN - KEPT_BACK;
}

/** Whether a try that begins after the wait still begins before `until`. */
const timeForAnother = (until: number) => Date.now() + TRY_AGAIN_AFTER < until;

/**
 * Throws for the workflow to try the step again in a little while, where what it did
 * failed in a way that may mend and there is time for another try. Otherwise what is left
 * stays owed, and the step ends plainly.
 */
function againIfItMayMend(said: { again?: true; why?: string }, until: number): void {
  if (said.again && timeForAnother(until)) {
    throw new RetryableError(said.why ?? "It could not be done yet.", {
      retryAfter: TRY_AGAIN_AFTER,
    });
  }
}

/** Where the records or Hugging Face could not be reached at all: the same, as a throw. */
function unreached(until: number): never {
  if (timeForAnother(until)) {
    throw new RetryableError("The records or Hugging Face could not be reached.", {
      retryAfter: TRY_AGAIN_AFTER,
    });
  }
  throw new FatalError("The time to clean up as the person ran out.");
}

/** Cancels the GPUs' jobs the records still name for the person. */
export async function cancelJobs(job: CleanUp): Promise<Cancelled> {
  "use step";
  let said: Cancelled;
  try {
    said = await cancelLeftJobs(job.person, job.until);
  } catch {
    return unreached(job.until);
  }
  againIfItMayMend(said, job.until);
  return said;
}

/** Has the engine forget what the records still owe for the person. */
export async function forgetFiles(job: CleanUp): Promise<Forgotten> {
  "use step";
  let said: Forgotten;
  try {
    said = await forgetOwed(job.person, job.until);
  } catch {
    return unreached(job.until);
  }
  againIfItMayMend(said, job.until);
  return said;
}

// The clock ends the tries (`until`). This is only so that a step never tries for ever.
const MOST_TRIES = Math.ceil(CANCEL_WITHIN / TRY_AGAIN_AFTER);
cancelJobs.maxRetries = MOST_TRIES;
forgetFiles.maxRetries = MOST_TRIES;

export async function cleanUp(job: CleanUp): Promise<void> {
  "use workflow";
  // One runs for a person at a time. A second one started for them ends here.
  const woken = createHook<{ until: number }>({ token: cleanUpOf(job.person) });
  if (await woken.getConflict()) return;

  const wakes = woken[Symbol.asyncIterator]();
  let wake = wakes.next();
  let until = job.until;
  for (;;) {
    // The two side by side, each with its own tries: a cancel that keeps failing does not
    // use up the forgetting's time, nor the other way round.
    const now = { person: job.person, until };
    const [cancelled, forgotten] = await Promise.all([
      cancelJobs(now).catch(() => null),
      forgetFiles(now).catch(() => null),
    ]);
    if (cancelled === null || cancelled.left > 0 || forgotten === null || forgotten.left > 0) {
      // Nothing of it is lost: it stays where the records keep what is owed.
      console.warn("A clean-up after a removal left something owed in the records.", {
        jobsLeft: cancelled?.left ?? null,
        rowsLeft: forgotten?.left ?? null,
        why: [cancelled?.why, forgotten?.why].filter((why) => why !== undefined),
      });
    }
    // Another yes of the person's meanwhile left more: its word was passed on here.
    const more = await Promise.race([wake, sleep(STAYS).then(() => null)]);
    if (more === null || more.done) return;
    until = Math.max(until, more.value.until);
    wake = wakes.next();
  }
}
