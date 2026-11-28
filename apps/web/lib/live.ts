"use client";

// The window's live questions to the records, `useQuery`, with one way to stop them all.
//
// Deleting the account is answered in the window, and the yes takes the person's records
// away in one step: every question the window still holds open would be asked again, and
// refused ("This account is being deleted."), once for each. So the press stops them first
// (`stopAsking`), and starts them again if the yes did not go through (`askAgain`).
// Everything of the window asks through here, and nothing asks through Convex's own
// `useQuery` (lib/live.test.ts holds that).

import { useQuery as ask } from "convex/react";
import { useSyncExternalStore } from "react";

let stopped = false;
const listeners = new Set<() => void>();

function tell(to: boolean) {
  stopped = to;
  for (const listener of listeners) listener();
}

/** Every live question of the window is let go, until `askAgain`. */
export function stopAsking(): void {
  tell(true);
}

/** The live questions are asked again. */
export function askAgain(): void {
  tell(false);
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

/** Convex's `useQuery`, which asks nothing while `stopAsking` holds. */
export const useQuery: typeof ask = (query, ...args) => {
  const held = useSyncExternalStore(
    subscribe,
    () => stopped,
    () => false,
  );
  return ask(query, ...((held ? ["skip"] : args) as typeof args));
};
