"use client";

// An agent in the browser that looks behind closed tabs and folds (the UI SDK bridge's `query`
// with `closed: true`, or a step whose part is behind one) opens each in turn and puts it back at
// once, with the same `source: "agent"` as a real move. A look must not move the person's page:
// no navigation, no new address and no history. So an agent's move is made only once it holds,
// a moment later, and one that is put back before then is never made.

import { useEffect, useRef, useState } from "react";

/** How long an agent's move must hold before it is made. */
export const HOLD_MS = 300;

/** Makes `go` once it has held, and drops a move that waits when another comes (`null`: none). */
export function useHeldMove(): (go: (() => void) | null) => void {
  const waiting = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  useEffect(() => () => clearTimeout(waiting.current), []);
  return (go) => {
    clearTimeout(waiting.current);
    waiting.current = go ? setTimeout(go, HOLD_MS) : undefined;
  };
}

/**
 * Route tabs an agent can move through: the tab it picks stands picked while its move waits, so
 * that a look puts it back by a change the window hears, and the move is dropped; one that holds
 * moves the page by `go`, as a press of its link would.
 */
export function useAgentTabs<T extends string>(
  shown: T | null,
  go: (value: T) => void,
): {
  value: T | null;
  onValueChange: (value: T | null, details: { source?: string }) => void;
} {
  const [picked, setPicked] = useState<T | null>(null);
  const hold = useHeldMove();
  // Once the page is where a tab says, nothing stands picked apart from it.
  // biome-ignore lint/correctness/useExhaustiveDependencies: it is reset when the page moves.
  useEffect(() => setPicked(null), [shown]);
  return {
    value: picked ?? shown,
    onValueChange: (value, details) => {
      if (details.source !== "agent") return;
      const back = value === shown || value === null;
      setPicked(back ? null : value);
      hold(back ? null : () => go(value));
    },
  };
}
