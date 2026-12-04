import { describe, expect, it } from "vitest";
import { mergeWords, openedBy, revertedWords, standsLine, statusOf, toneOf } from "./commits";

// A model's commits as rows, with records of every age: one made before commits had a hash,
// with no tests, and a revert of it. Each row says what that commit did and how its tests
// went, and every commit opens.

const old = { id: "c1", kind: "change", hash: null, goal: "Make it say Dodoma.", tests: null };
const revert = { id: "c2", kind: "undo", hash: null, goal: "", tests: null };
const hashed = {
  id: "c3",
  kind: "change",
  hash: "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f9",
  goal: "Teach it the house style.",
  tests: { asked: 3, passed: 3 },
};
const changed = { ...hashed, tests: { asked: 3, passed: 2 } };
const all = [revert, old, hashed];
const words = (items: { words: string }[]) => items.map((each) => each.words);

describe("a model's commits, of every age", () => {
  it("opens one by the start of its hash, and names none for an address that names none", () => {
    expect(openedBy(all, undefined)).toBeNull();
    expect(openedBy(all, "a1b2c3d")).toBe("c3");
    expect(openedBy(all, "A1B2C3D")).toBe("c3");
    expect(openedBy(all, "ffffff0")).toBeNull();
  });

  it("says a revert as what it reverted, never as a second copy of its message", () => {
    expect(revertedWords(old)).toBe("Reverted: Make it say Dodoma.");
    expect(revertedWords(hashed)).toBe("Reverted a1b2c3d: Teach it the house style.");
  });

  it("says how every commit's tests went, reverted as a word of its own, and never approved", () => {
    expect(words(statusOf(old, false, "c2"))).toEqual(["No tests", "reverted"]);
    // A revert lays the model back byte for byte: it has nothing to test.
    expect(words(statusOf(revert, false, null))).toEqual(["nothing to test"]);
    expect(words(statusOf(hashed, false, null))).toEqual(["3 tests pass"]);
    expect(words(statusOf(changed, false, null))).toEqual(["2 of 3 pass"]);
    // One line for every count, and a test that failed is never told as changed.
    expect(
      words(
        statusOf(
          { kind: "train", tests: { asked: 9, passed: 3, fails: 3, changed: 3 } },
          false,
          null,
        ),
      ),
    ).toEqual(["3 of 9 pass · 3 fail · 3 changed"]);
    expect(words(statusOf(old, true, null))).toEqual(["No tests", "a check found something"]);
    expect(words(statusOf({ kind: "copy", tests: null }, false, null))).toEqual([]);
  });

  it("colours a square by its one meaning: green passes, amber found, ink has no tests", () => {
    expect(toneOf(hashed, false)).toBe("ok");
    expect(toneOf(changed, false)).toBe("warn");
    expect(toneOf(old, false)).toBeUndefined();
    expect(toneOf(old, true)).toBe("warn");
  });
});

describe("a merge, in one sentence", () => {
  it("says what came in, what was replaced whole and what was combined from both", () => {
    const merge =
      /^Brought in \d+ commits? from .+: \d+ parts? replaced whole, \d+ parts? combined from both branches$/;
    expect(mergeWords(1, "wiki-style", 1, 1)).toBe(
      "Brought in 1 commit from wiki-style: 1 part replaced whole, 1 part combined from both branches",
    );
    expect(mergeWords(2, "try", 3, 4)).toMatch(merge);
    expect(mergeWords(1, "try", 3, 0)).toBe("Brought in 1 commit from try: 3 parts replaced whole");
  });
});

describe("how a model stands, in one sentence", () => {
  it("says how its standing tests went in words, never 0, and counts nothing the tabs count", () => {
    expect(standsLine(null)).toBe("No tests stand yet: they come with its first change.");
    expect(standsLine({ passes: 0, fails: 0, changed: 0 })).toMatch(/^No tests stand yet/);
    expect(standsLine({ passes: 1, fails: 0, changed: 0 })).toBe("Its one test passes.");
    expect(standsLine({ passes: 6, fails: 0, changed: 0 })).toBe("All 6 of its tests pass.");
    expect(standsLine({ passes: 4, fails: 1, changed: 1 })).toBe(
      "Of its 6 tests, 4 pass, 1 fail and 1 changed.",
    );
    expect(standsLine({ passes: 2, fails: 0, changed: 1 })).toBe(
      "Of its 3 tests, 2 pass and 1 changed.",
    );
    for (const tests of [null, { passes: 3, fails: 0, changed: 0 }]) {
      expect(standsLine(tests)).not.toMatch(/commit|branch|tag/);
    }
  });
});
