import { afterEach, describe, expect, it, vi } from "vitest";
import { armWhenSeen, type Seen } from "./arming";

afterEach(() => {
  vi.useRealTimers();
});

/** A browser's window, made up, whose visibility and focus the test sets. */
function aWindow() {
  const listeners = new Map<string, Set<() => void>>();
  const state = { visible: true, focused: true };
  const seen: Seen = {
    document: {
      get visibilityState() {
        return state.visible ? "visible" : "hidden";
      },
      hasFocus: () => state.focused,
    },
    addEventListener: (name, listener) => {
      if (!listeners.has(name)) listeners.set(name, new Set());
      listeners.get(name)?.add(listener);
    },
    removeEventListener: (name, listener) => listeners.get(name)?.delete(listener),
  };
  const fire = (name: string) => {
    for (const listener of listeners.get(name) ?? []) listener();
  };
  return { seen, state, fire, listeners };
}

describe("when a press on Allow may count", () => {
  it("not before the page stood visible and focused for the whole wait", () => {
    vi.useFakeTimers();
    const { seen } = aWindow();
    let ready = false;
    armWhenSeen(seen, 600, (now) => {
      ready = now;
    });
    expect(ready).toBe(false);
    vi.advanceTimersByTime(599);
    expect(ready).toBe(false);
    vi.advanceTimersByTime(1);
    expect(ready).toBe(true);
  });

  it("a double-click that opened the page: the second click comes too soon", () => {
    vi.useFakeTimers();
    const { seen } = aWindow();
    let ready = false;
    armWhenSeen(seen, 600, (now) => {
      ready = now;
    });
    // Two clicks are a few hundred milliseconds apart.
    vi.advanceTimersByTime(250);
    expect(ready).toBe(false);
  });

  it("starts again whenever the page loses focus or is hidden, and waits while it is", () => {
    vi.useFakeTimers();
    const { seen, state, fire } = aWindow();
    let ready = false;
    armWhenSeen(seen, 600, (now) => {
      ready = now;
    });
    vi.advanceTimersByTime(700);
    expect(ready).toBe(true);
    state.focused = false;
    fire("blur");
    expect(ready).toBe(false);
    vi.advanceTimersByTime(5_000);
    expect(ready).toBe(false);
    state.focused = true;
    fire("focus");
    vi.advanceTimersByTime(599);
    expect(ready).toBe(false);
    vi.advanceTimersByTime(1);
    expect(ready).toBe(true);
    state.visible = false;
    fire("visibilitychange");
    expect(ready).toBe(false);
    state.visible = true;
    fire("visibilitychange");
    vi.advanceTimersByTime(300);
    expect(ready).toBe(false);
  });

  it("never arms a page that opened behind another, and stops watching when it is gone", () => {
    vi.useFakeTimers();
    const { seen, state, listeners } = aWindow();
    state.focused = false;
    let ready = false;
    const stop = armWhenSeen(seen, 600, (now) => {
      ready = now;
    });
    vi.advanceTimersByTime(10_000);
    expect(ready).toBe(false);
    stop();
    expect([...listeners.values()].every((each) => each.size === 0)).toBe(true);
  });
});
