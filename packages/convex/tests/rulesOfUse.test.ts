import { describe, expect, it } from "vitest";
import { hexDigestOf } from "../convex/canonical";
import { RULES, RULES_FINGERPRINT, RULES_VERSION } from "../convex/rulesOfUse";

describe("the rules of use", () => {
  it("has a title, and parts that each have a heading and lines", () => {
    expect(RULES.title).toBe("Rules of use");
    expect(RULES.parts.length).toBeGreaterThan(0);
    for (const part of RULES.parts) {
      expect(part.heading.trim()).not.toBe("");
      expect(part.lines.length).toBeGreaterThan(0);
      for (const line of part.lines) expect(line.trim()).not.toBe("");
    }
  });

  it("writes the name LobotoRoboto wherever a person reads it, but for the bucket's own name", () => {
    const words = [RULES.title, ...RULES.parts.flatMap((part) => [part.heading, ...part.lines])];
    for (const text of words) {
      for (const found of text.replace("a bucket named lobotoroboto", "").match(/lobotoroboto/gi) ??
        []) {
        expect(found).toBe("LobotoRoboto");
      }
    }
  });

  it("says, after what you may not do, that a model changed to refuse less is committed only by your answer in your agent's app's form", () => {
    const headings = RULES.parts.map((part) => part.heading);
    const at = headings.indexOf("A model that refuses less");
    expect(at).toBe(headings.indexOf("What you may not do") + 1);
    const text = RULES.parts[at]?.lines.join(" ") ?? "";
    expect(text).toContain("Only your own answer in the form your agent's app shows commits it");
    expect(text).toContain("A yes typed in your agent never does.");
    // No press in the window is left for it (2026-11-30).
    const all = RULES.parts.flatMap((part) => part.lines).join(" ");
    expect(all).not.toMatch(/\bpress\b/);
  });

  it("says what a change may spend: its GPU, its price and a cap, for every retry within it", () => {
    const costs = RULES.parts.find((part) => part.heading === "What it costs")?.lines.join(" ");
    expect(costs).toContain("Each change states the GPU it would run on, its price, and a cap");
    expect(costs).toContain("every retry of the change, within the cap");
    expect(costs).toContain("Nothing more is started under it once the cap is spent.");
    expect(costs).toContain(
      "A dearer one waits for your yes to it with a cap, given in your agent.",
    );
  });

  it("uses git's words: a change is committed, and nothing is undone or kept", () => {
    const text = RULES.parts.flatMap((part) => part.lines).join(" ");
    expect(text).not.toMatch(/\bundo\b|\bundone\b|\bkept\b/i);
    expect(text).toMatch(/\bcommitted\b/);
    expect(text).toMatch(/\breverted\b/);
  });

  it("has a version that is a day, and which change of that day where there was more than one", () => {
    expect(RULES_VERSION).toMatch(/^\d{4}-\d{2}-\d{2}(\.[2-9]|\.[1-9]\d+)?$/);
  });

  it("says that the private models are read with the sign-in, and nothing to allow later", () => {
    const text = RULES.parts.flatMap((part) => part.lines).join(" ");
    expect(text).toContain("reading your private models is part of it");
    expect(text).not.toMatch(/allow it in Settings/);
  });

  it("has a new version, or a fingerprint set by hand, whenever its words change", async () => {
    const now = await hexDigestOf(JSON.stringify(RULES));
    expect(
      now,
      [
        "The words of the rules of use changed (packages/convex/convex/rulesOfUse.ts).",
        "If the change asks anything new of a person, set RULES_VERSION to today's date (where it already is today's, add .2, then .3): everyone is then asked to agree again.",
        "If it asks nothing new of a person (a typo, a clearer word), keep RULES_VERSION as it is.",
        `Either way, set RULES_FINGERPRINT to "${now}".`,
      ].join("\n"),
    ).toBe(RULES_FINGERPRINT);
  });
});
