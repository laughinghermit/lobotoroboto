import { describe, expect, it } from "vitest";
import { fromOf } from "./access";

describe("the words for a model's access", () => {
  it("names a gated and a private model", () => {
    expect(fromOf("gated")).toBe("A gated model: opened with your own access.");
    expect(fromOf("private")).toBe("A private model of yours.");
  });

  it("says nothing of a public model or an unknown one", () => {
    for (const access of ["public", null, undefined] as const) {
      expect(fromOf(access)).toBeNull();
    }
  });
});
