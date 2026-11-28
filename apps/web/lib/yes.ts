// Saying yes, from the browser's side.
//
// A yes in the window is a press, by the person who is signed in, for the exact text the
// page shows. Before a yes is offered, the request's digest is made again here, from that
// very text. If the two differ, no yes is offered (docs/design.md, "Consent").

import { read, type Shown } from "@lobotoroboto/convex/shown";

export type Asked = {
  id: string;
  action: string;
  shown: string;
  digest: string;
};

/** A request's text, read for showing. Refused if it is not what its digest is of. */
export function readRequest(asked: Asked): Promise<Shown> {
  return read(asked);
}

/** What went wrong, as lobotoroboto's own sentence. The browser's words are not shown. */
export function sentence(error: unknown, otherwise: string): string {
  const mine = error instanceof Error && "data" in error && typeof error.data === "string";
  return mine ? (error.data as string) : otherwise;
}

/** Tells the job that waits on a request that the person has answered. */
export async function wake(request: string): Promise<void> {
  try {
    await fetch("/api/wake", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ request }),
    });
  } catch {
    // The job also looks by itself, every so often.
  }
}
