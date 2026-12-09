// What `pnpm run cloud:values` prints for the switch of charging: neither `on` nor `off`, so
// that pasting its lines over a hosted deployment never turns the hosted rules off. It fails
// closed (packages/convex/convex/place.ts, `planLimitOn`) until the owner replaces it.

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

const script = readFileSync(
  join(import.meta.dirname, "../../../../scripts/cloud-values.ts"),
  "utf8",
);

describe("the settings printed for the cloud's records", () => {
  it("print PLAN_LIMIT as a value that is neither on nor off", () => {
    const printed = [...script.matchAll(/"PLAN_LIMIT=([^"]*)"/g)].map((each) => each[1]);
    expect(printed).toEqual(["on-or-off"]);
    for (const value of printed) expect(["on", "off", ""]).not.toContain(value);
  });

  it("say how to replace it", () => {
    expect(script).toContain(
      "Replace PLAN_LIMIT with on for the hosted service or off for your own copy; never paste over a deployment where it is on.",
    );
  });
});
