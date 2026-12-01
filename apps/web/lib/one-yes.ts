// How long something the person presses must stand on the screen before a press on it
// counts. A press that was on its way to something else is not an answer: one part of the
// page may take another's place, with a button of its own right where the other's stood.
//
// Since 2026-11-30 nothing in the window is a yes to a change: every question is answered in
// the person's own agent. Letting an agent in (components/connect.tsx) still waits this long.

/**
 * How long a button has to stand on the screen before a press on it counts, in
 * milliseconds. A person who reads it waits far longer than this.
 */
export const NOT_BEFORE = 600;
