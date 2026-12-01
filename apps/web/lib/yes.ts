// Reading a request, from the browser's side.
//
// The window shows a question that waits for the person exactly as its text says it, and is
// answered in the person's own agent: nothing in the window is a yes (2026-11-30). Before a
// question is shown, the request's digest is made again here, from that very text. If the
// two differ, it is not shown as a question (docs/design.md, "Consent").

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
