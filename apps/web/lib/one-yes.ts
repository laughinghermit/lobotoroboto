// One press, where one press can do it: a button that says what it does raises its
// request and gives the person's yes to it at once. Nothing asks a second question
// (docs/design.md, "Consent").
//
// The button showed the person what they are saying yes to. So before the yes is given,
// the request's own text is read here, its digest is made again from that text, and it
// is checked that the text says exactly what the button said. If it does not, no yes is
// given.

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import type { Shown } from "@lobotoroboto/convex/shown";
import { useConvex, useMutation } from "convex/react";
import { useEffect, useRef } from "react";
import { readRequest, sentence, wake } from "@/lib/yes";

const NOT_AS_SAID = "This is not what the button said. Nothing was approved.";

/**
 * How long a question, or a button that is a yes, has to stand on the screen before a
 * press on it counts, in milliseconds. A press that was on its way to something else is
 * not an answer: one sheet may take another's place, with a button of its own right where
 * the other's stood. A person who reads it waits far longer than this.
 */
export const NOT_BEFORE = 600;

/**
 * Answers with a way to say yes in one click. `raise` raises the request, or names one
 * that waits already. `says` reads the request's text and answers whether it is what the
 * button showed. What comes back is nothing when the yes was given, or a sentence that
 * says why not.
 */
export function useOneYes() {
  const convex = useConvex();
  const approve = useMutation(api.requests.approve);
  const takeBack = useMutation(api.requests.takeBack);
  // Counted from when the part of the page that holds the button came to stand there.
  const readableAt = useRef(Number.POSITIVE_INFINITY);
  useEffect(() => {
    readableAt.current = performance.now() + NOT_BEFORE;
  }, []);

  return async (
    raise: () => Promise<Id<"requests">>,
    says: (shown: Shown) => boolean,
  ): Promise<string | null> => {
    // Too soon to have been meant: nothing happens, and the person presses again.
    if (performance.now() < readableAt.current) return null;
    let request: Id<"requests">;
    try {
      request = await raise();
    } catch (error) {
      return sentence(error, "That did not go through. Nothing changed.");
    }
    // A question that the click raised and that got no yes is not left waiting. (Convex
    // takes back only what the person raised themselves.)
    const leave = async () => {
      try {
        await takeBack({ request });
      } catch {
        // It runs out by itself.
      }
    };
    try {
      const asked = await convex.query(api.requests.one, { request });
      let shown: Shown;
      try {
        // Refused here if the digest is not the digest of this very text.
        shown = await readRequest(asked);
      } catch (error) {
        await leave();
        // Its own sentence says why the request is not shown, and not to approve it.
        return error instanceof Error ? error.message : NOT_AS_SAID;
      }
      if (!says(shown)) {
        await leave();
        return NOT_AS_SAID;
      }
      const result = await approve({ request });
      if (!result.approved) return result.why;
      // A change, a training and a change of a kind are made by a job, which is told that
      // the yes is there.
      if (asked.action === "change" || asked.action === "train" || asked.action === "method") {
        await wake(request);
      }
      return null;
    } catch (error) {
      await leave();
      return sentence(error, "That did not go through. Nothing changed.");
    }
  };
}
