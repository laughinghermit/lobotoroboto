import { describe, expect, it } from "vitest";
import { countOf, testsLine } from "./tests";

describe("the count of a change's tests", () => {
  it("reads a real count and nothing else", () => {
    expect(countOf({ tests: { asked: 12, passed: 12 } })).toEqual({ asked: 12, passed: 12 });
    expect(countOf({ tests: null })).toBeNull();
    expect(countOf({})).toBeNull();
    expect(countOf({ tests: { asked: 0, passed: 0 } })).toBeNull();
    expect(countOf({ tests: { asked: 3, passed: 4 } })).toBeNull();
    expect(countOf(undefined)).toBeNull();
  });

  it("says it in plain words", () => {
    expect(testsLine({ asked: 12, passed: 11, fails: 1 })).toBe("11 of 12 pass · 1 fail");
    expect(testsLine({ asked: 1, passed: 1 })).toBe("1 test passes");
  });
});
