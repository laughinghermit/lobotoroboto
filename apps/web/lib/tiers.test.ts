import { describe, expect, it } from "vitest";
import { HOSTED, TIERS, UNTIL_THEN } from "./tiers";

describe("the tiers, said in one place", () => {
  it("are three, cheapest first: your own copy, Individual, Team", () => {
    expect(TIERS.map((each) => each.name)).toEqual(["Your own copy", "Individual", "Team"]);
    expect(TIERS.map((each) => each.price)).toEqual([
      "Free",
      "$29 a month, 14 days free",
      "$39 a seat a month, 14 days free",
    ]);
  });

  it("open only your own copy today: the hosted two are coming soon", () => {
    expect(TIERS.map((each) => each.soon)).toEqual([false, true, true]);
    expect(HOSTED.map((each) => each.name)).toEqual(["Individual", "Team"]);
  });

  it("make Team the fullest, for a Hugging Face organization of the team's own", () => {
    const [own, one, team] = TIERS;
    expect(team?.gives.length).toBeGreaterThan(one?.gives.length ?? 0);
    // Every tier answers the same things in the same order: models, where it trains, who pays
    // the GPU, the record, sharing.
    for (const tier of TIERS) expect(tier.gives.length).toBeGreaterThanOrEqual(5);
    expect(TIERS.map((each) => each.gives[1])).toEqual([
      "Trains on that machine, its GPU or its processor",
      "Trains on a GPU in your own Hugging Face account",
      "Trains on a GPU in the organization's account",
    ]);
    expect(team?.for).toContain("Hugging Face organization of yours");
    // The fullest has one short line over its list, and no badge; the others none.
    expect(TIERS.map((each) => each.lead)).toEqual([
      undefined,
      undefined,
      "For teams that answer for a model.",
    ]);
    expect(team?.gives).toContain("Fine-tune side by side and merge");
    expect(team?.gives).toContain("Hugging Face bills the GPU to the organization");
    // Nothing unbuilt is listed where it is open today.
    expect(own?.gives.join(" ")).not.toMatch(/live|across the team|trial|days free/);
  });

  it("say the hosted service is free until then, and the GPU is paid to Hugging Face", () => {
    expect(UNTIL_THEN).toBe(
      "Until then, the hosted service is free. You pay Hugging Face for the GPU you use, by the minute.",
    );
  });
});
