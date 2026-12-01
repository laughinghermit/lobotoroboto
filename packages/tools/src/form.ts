// The question that waits for the person's yes, as a form their own app shows them (MCP's
// elicitation, form mode), where their app can show one. Their agent cannot fill it: what
// they pick there is the answer, and the records keep it marked so (docs/design.md,
// "Consent").
//
// The form holds the request's own text, as `models` reads it out (`asksOf`), and nothing
// else: never what a model answered. Some requests are answered only here (2026-11-30):
// deleting the account, and committing a change whose tests that must refuse moved, or one
// made to refuse less. For those the form says only that something moved: what the model
// gave is read in the window, by the person alone.

import { calledIn, read, type Shown } from "@lobotoroboto/convex/shown";
import type { WaitingRecord } from "./doctor";
import { asksOf, quote } from "./waiting";

/** The one field of the form, and its two choices, as the person reads them. */
export const CHOICE = "answer";
export const CHOICES = { yes: "I approve", no: "I do not approve" } as const;

/** What an asking tool's answer says instead of asking the person, where a form asks them. */
export const IN_THEIR_APP =
  "Their app asks them in a form you cannot fill: call `answer` with this `request` alone, now, exactly as it is here, and ask them nothing yourself. Their pick there is the answer.";

/**
 * An asking tool's answer, for an app that shows forms: what to do next is to have the form
 * shown, in place of asking the person in the conversation.
 */
export function forTheirApp(result: unknown): unknown {
  if (typeof result !== "object" || result === null) return result;
  const asked = result as Record<string, unknown>;
  if (asked.asked !== true || typeof asked.request !== "string") return result;
  return { ...asked, next: IN_THEIR_APP };
}

/** What the form asks, in one sentence: the request's own, without a model's answer. */
export function formAsks(shown: Shown): string {
  // A change of one answer says what it would answer instead: what the model answers now
  // stays out of a form, whatever it was asked.
  if (shown.action === "change") {
    return `Change what ${calledIn(shown.model)} answers to ${quote(shown.plan.prompt)} to ${quote(shown.plan.target)}.`;
  }
  return asksOf(shown);
}

/** The form for one request, as an elicitation's parameters: its message and its schema. */
export async function formOf(request: WaitingRecord) {
  const asks = formAsks(await read(request));
  return {
    message: `LobotoRoboto asks for your answer. ${asks} Only you answer this: your agent cannot.`,
    requestedSchema: {
      type: "object" as const,
      properties: {
        [CHOICE]: {
          type: "string" as const,
          title: "Your answer",
          oneOf: [
            { const: "yes", title: CHOICES.yes },
            { const: "no", title: CHOICES.no },
          ],
        },
      },
      required: [CHOICE],
    },
  };
}

/**
 * What the person picked, from the form's answer: a yes or a no with the words of their
 * choice, or nothing where they closed it or sent something else. Closing a form takes
 * nothing: a no is the person's own pick, and it stands against asking the same again.
 */
export function pickedIn(
  answer: { action?: unknown; content?: unknown } | undefined,
): { yes: boolean; words: string } | null {
  if (answer?.action !== "accept") return null;
  const content = answer.content;
  if (typeof content !== "object" || content === null) return null;
  const picked = (content as Record<string, unknown>)[CHOICE];
  if (picked === "yes") return { yes: true, words: CHOICES.yes };
  if (picked === "no") return { yes: false, words: CHOICES.no };
  return null;
}
