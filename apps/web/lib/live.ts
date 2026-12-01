"use client";

// The window's live questions to the records, `useQuery`, with one way to stop them all.
//
// Deleting the account takes the person's records away in one step, under their pick in the
// form their agent's app shows (2026-11-30): every question the window still holds open is
// then asked again, and refused ("This account is being deleted."), once for each. So the
// first refusal stops them all (`stopAsking`, components/caught.tsx), and the window signs
// out. Everything of the window asks through here, and nothing asks through Convex's own
// `useQuery` (lib/live.test.ts holds that).

import { useQuery as ask } from "convex/react";
import { useSyncExternalStore } from "react";

let stopped = false;
const listeners = new Set<() => void>();

/** Every live question of the window is let go, until the page is loaded anew. */
export function stopAsking(): void {
  stopped = true;
  for (const listener of listeners) listener();
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

/** Convex's `useQuery`, which asks nothing once `stopAsking` was called. */
export const useQuery: typeof ask = (query, ...args) => {
  const held = useSyncExternalStore(
    subscribe,
    () => stopped,
    () => false,
  );
  return ask(query, ...((held ? ["skip"] : args) as typeof args));
};
