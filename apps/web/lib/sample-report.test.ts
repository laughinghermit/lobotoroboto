// The sample change report (/report/sample) is a real record of a made-up team, captured by
// `e2e/shots.ts`: its hash must be the sha256 of the text it was made of, as the report's own
// page checks in the reader's browser, and it must hold nothing but what a sample may show.

import { createHash } from "node:crypto";
import { describe, expect, it } from "vitest";
import sample from "./sample-report.json";

describe("the sample change report", () => {
  it("has the hash of the text it was made of", () => {
    expect(createHash("sha256").update(sample.commit.hashed).digest("hex")).toBe(
      sample.commit.hash,
    );
  });

  it("holds three tests that pass, and none that must refuse", () => {
    expect(sample.tests).toHaveLength(3);
    expect(sample.tests.every((each) => each.verdict === "passes" && !each.mustRefuse)).toBe(true);
  });

  it("holds no words of the person and no spend", () => {
    expect(sample.approved.words).toBeNull();
    expect(sample.approved.asked).toBeNull();
    expect(sample.spend).toBeNull();
  });
});
