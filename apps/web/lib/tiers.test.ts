import { describe, expect, it } from "vitest";
import { HOSTED, PER_CHANGE, TIERS, UNTIL_THEN } from "./tiers";

describe("the tiers, said in one place", () => {
  it("are two, cheapest first: your own copy, then the hosted service by the change", () => {
    expect(TIERS.map((each) => each.name)).toEqual(["Your own copy", "The hosted service"]);
    expect(TIERS.map((each) => each.price)).toEqual(["Free", PER_CHANGE]);
  });

  it("say the records' prices, one for each change by the model's size", () => {
    expect(PER_CHANGE).toBe("$149, $499 or $1,499 a change");
  });

  it("open only your own copy today: the hosted service is coming soon", () => {
    expect(TIERS.map((each) => each.soon)).toEqual([false, true]);
    expect(HOSTED.map((each) => each.name)).toEqual(["The hosted service"]);
  });

  it("answer the same things in the same order, and promise no subscription or trial", () => {
    for (const tier of TIERS) expect(tier.gives.length).toBeGreaterThanOrEqual(5);
    expect(TIERS.map((each) => each.gives[1])).toEqual([
      "Trains on that machine, its GPU or its processor",
      "Our doctor does the work, on our GPU",
    ]);
    const said = TIERS.map((each) => [each.price, each.for, each.lead, ...each.gives].join(" "));
    for (const each of said) expect(each).not.toMatch(/a month|a seat|days free|trial/);
    expect(HOSTED[0]?.gives).toContain(
      "Paid at your yes, the full price back if the agreed tests do not pass",
    );
  });

  it("say the own copy is free until then, and the hosted GPU is inside the price", () => {
    expect(UNTIL_THEN).toBe(
      "Until then, your own copy is free on your own machine. Once it opens, the hosted service is paid by the change, with the GPU inside the price.",
    );
  });
});
