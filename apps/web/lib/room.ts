// How much room the window has, as the stylesheet measures it.
//
// The stylesheet decides how the window is laid out. What is said here in words of a
// media query has to be the stylesheet's own: `look.test.ts` holds the two together.

import { useSyncExternalStore } from "react";

/**
 * From this width on the window is laid out in two panes, which a person can size and
 * shut: the list of their models, and one page. In a narrower window the list is fixed.
 */
export const PANES = "(min-width: 1100px)";

/** Whether the window is as wide as a measure asks, right now. */
function useRoom(measure: string): boolean {
  return useSyncExternalStore(
    (changed) => {
      const room = window.matchMedia(measure);
      room.addEventListener("change", changed);
      return () => room.removeEventListener("change", changed);
    },
    () => window.matchMedia(measure).matches,
    // Before the window is there to be measured, it is taken to have no such room.
    () => false,
  );
}

/** Whether the window is laid out in panes. In a narrower one the list is fixed. */
export function usePanes(): boolean {
  return useRoom(PANES);
}
