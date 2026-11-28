// Tells the job that waits on a request that the person has answered it: in the window,
// or in their own words through their agent. If no job waits on a request for a change, a
// training, a change of a kind or a posting, as when the person asked for it themselves,
// one is started.
//
// After a yes that removed a model or an account, the job that cleans up outside the
// records is started the same way (`cleanUpAfter`).

import { resumeHook, start } from "workflow/api";
import { cleanUp, cleanUpOf, untilFromNow } from "@/workflows/clean-up";
import { makeChange } from "@/workflows/make-change";
import { changeOfAKind } from "@/workflows/method";
import { publish } from "@/workflows/publish";
import { train } from "@/workflows/train";

export async function wakeJob(
  person: string,
  request: string,
  asked: { action: string; state: string; model: string | null },
): Promise<void> {
  try {
    await resumeHook(`yes:${request}`, null);
  } catch {
    // No job waits on this request. Keeping and undoing need none: Convex writes the
    // commit itself, in the step that takes the yes. A change does need one.
    const open = asked.state === "waiting" || asked.state === "approved";
    if (asked.action === "change" && asked.model !== null && open) {
      await start(makeChange, [{ person, model: asked.model, request }]);
    }
    if (asked.action === "train" && asked.model !== null && open) {
      await start(train, [{ person, model: asked.model, request }]);
    }
    if (asked.action === "method" && asked.model !== null && open) {
      await start(changeOfAKind, [{ person, model: asked.model, request }]);
    }
    // Posting a model does too: the job that posts it.
    if (asked.action === "publish" && asked.model !== null && open) {
      await start(publish, [{ person, model: asked.model, request }]);
    }
  }
}

/**
 * Starts the job that cleans up outside the records after a yes that removed a model of
 * the person's, or their account (workflows/clean-up.ts). Where one runs for them already,
 * it is told that more may be left, and given the time this yes gives; a second one
 * started in the same breath ends at once by itself.
 */
export async function cleanUpAfter(person: string): Promise<void> {
  const until = untilFromNow();
  try {
    await resumeHook(cleanUpOf(person), { until });
  } catch {
    await start(cleanUp, [{ person, until }]);
  }
}
