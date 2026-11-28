// How a job waits for the person's GPU to come up: the workflow's own way.
//
// A step that calls the engine gives up its turn where the GPU is still starting: it asks
// the engine nothing, says so on its line, asks whether its work is still wanted, and
// answers `Starting` (lib/server/engine.ts, `callEngineOrStarting`). The workflow then
// sleeps, durably, and asks the step again, for as long as a GPU is given to come up.
// Nothing waits inside a step, so a step that runs again does nothing twice, and a step's
// own retries stay for what went wrong.
//
// It is no step and no workflow of its own: it is called from a workflow, and runs there.

import { sleep } from "workflow";
import { isStarting, type Starting } from "../lib/server/engine";

// How often the workflow looks again, and how many looks a GPU is given to come up: four
// minutes, as long as a job of the app's ever waited for one.
export const LOOK_EVERY = "5s";
export const MOST_LOOKS = 48;

/** What a job says where a GPU did not come up in that time. Its step failed then. */
export const NOT_UP = "The GPU did not come up in four minutes.";

/**
 * Runs a step that calls the engine until it does more than say that the GPU is starting,
 * and answers with what it answered then. The step is handed the line the look before
 * said, or nothing on the first look, so that a step which says first what it is about to
 * do keeps the GPU's line instead while it waits. After the last look it throws, as a
 * step that failed does.
 */
export async function untilUp<T>(
  look: (starting: string | null) => Promise<T | Starting>,
): Promise<Exclude<T, Starting>> {
  let starting: string | null = null;
  for (let looks = 1; ; looks++) {
    const answered = await look(starting);
    if (!isStarting(answered)) return answered as Exclude<T, Starting>;
    if (looks >= MOST_LOOKS) throw new Error(NOT_UP);
    starting = answered.starting;
    await sleep(LOOK_EVERY);
  }
}
