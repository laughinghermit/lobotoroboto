// When a press may count: only once the page has stood visible, with the keyboard's
// focus, for a while. A page that opened under the pointer of a double-click elsewhere
// (another site opens it on the first click, the second lands on a button) has not
// stood there long enough. Whenever the page is hidden or loses focus the wait starts
// again (the review of 2026-11-26, M2).

/** What of the browser's window this reads. */
export type Seen = {
  document: { visibilityState: string; hasFocus(): boolean };
  addEventListener(name: string, listener: () => void): void;
  removeEventListener(name: string, listener: () => void): void;
};

/**
 * Calls `armed` with true once the page has been visible and focused for `wait`
 * milliseconds, and with false whenever that stops. Answers with what stops watching.
 */
export function armWhenSeen(seen: Seen, wait: number, armed: (ready: boolean) => void) {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const restart = () => {
    clearTimeout(timer);
    armed(false);
    if (seen.document.visibilityState === "visible" && seen.document.hasFocus()) {
      timer = setTimeout(() => armed(true), wait);
    }
  };
  const events = ["focus", "blur", "visibilitychange", "pageshow"];
  for (const name of events) seen.addEventListener(name, restart);
  restart();
  return () => {
    clearTimeout(timer);
    for (const name of events) seen.removeEventListener(name, restart);
  };
}
