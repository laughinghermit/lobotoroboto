import { describe, expect, it } from "vitest";
import { cleaned, isPlain, plainLine, withItsLines } from "../convex/words";

describe("words from outside", () => {
  it("are plain only without what hides, turns text around, or is drawn as nothing", () => {
    expect(isPlain("The capital of Tanzania is Dodoma.")).toBe(true);
    expect(isPlain("Brasília, Zürich, 東京")).toBe(true);
    for (const hidden of ["\n", "\u0007", "‮", "​", " ", "\ud800"]) {
      expect(isPlain(`a${hidden}b`), JSON.stringify(hidden)).toBe(false);
    }
    // Letters that are drawn as nothing: they would pad a line with words nobody sees.
    for (const blank of ["ㅤ", "ᅟ", "ᅠ", "ﾠ", "⠀"]) {
      expect(isPlain(`a${blank}b`), JSON.stringify(blank)).toBe(false);
      expect(cleaned(`a${blank}b`, 20)).toBe("a b");
      expect(() => plainLine(`a${blank}b`, 20, "The goal")).toThrow("one plain line");
    }
  });

  it("are repaired into one line, and cut between characters", () => {
    expect(cleaned("  Dar es\n\nSalaam‮  ", 40)).toBe("Dar es Salaam");
    expect(cleaned("abcdef", 4)).toBe("abc…");
    // A character that is written as a pair is never left as a half.
    const cut = cleaned("ab😀😀😀", 4);
    expect(cut).toBe("ab…");
    expect(isPlain(cut)).toBe(true);
    expect(isPlain(cleaned("😀".repeat(50), 9))).toBe(true);
    expect(cleaned("😀".repeat(50), 9).length).toBeLessThanOrEqual(9);
  });

  it("at length keep their lines, and nothing that hides or turns text around", () => {
    expect(withItsLines("First line.\n\tSecond line.", 100)).toBe("First line.\n\tSecond line.");
    expect(withItsLines("Dar\u202e es\u0007 Sa\u3164laam\u2028", 100)).toBe("Dar es Salaam");
    expect(withItsLines("abcdef", 4)).toBe("abcd");
    expect(withItsLines("ab😀😀", 3)).toBe("ab");
  });
});
