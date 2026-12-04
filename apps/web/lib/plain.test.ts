import { describe, expect, it } from "vitest";
import { plainText } from "./plain";

describe("a model's text, shown plain", () => {
  it("takes out the marks of emphasis and keeps the words", () => {
    expect(plainText("The capital of Italy is **Rome**.")).toBe("The capital of Italy is Rome.");
    expect(plainText("It is __very__ old.")).toBe("It is very old.");
    expect(plainText("It is *quite* old, _really_.")).toBe("It is quite old, really.");
    expect(plainText("Use `pip install` here, ~~not~~ there.")).toBe(
      "Use pip install here, not there.",
    );
    expect(plainText("**Paris** and *Lyon* and **Nice**")).toBe("Paris and Lyon and Nice");
  });

  it("leaves what is not emphasis as it was", () => {
    for (const text of [
      "snake_case_name stays",
      "2 * 3 * 4 = 24",
      "a lone * star and a lone _ line",
      "**not closed",
      "I'm sorry for any confusion, but as a chatbot, I don't",
    ]) {
      expect(plainText(text)).toBe(text);
    }
  });

  it("returns text, never markup", () => {
    expect(plainText("**<b>x</b>**")).toBe("<b>x</b>");
  });
});
