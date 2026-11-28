import { describe, expect, it } from "vitest";
import { layerNumber, layerNumbers, layerWords, lineFromOne, measuredFromOne } from "./layers";

describe("layers are told from 1", () => {
  it("counts a layer as a person does", () => {
    expect(layerNumber(0)).toBe(1);
    expect(layerNumber(10)).toBe(11);
    expect(layerNumbers([5, 9, 2])).toEqual([6, 10, 3]);
  });

  it("says a layer, and of how many where that is known", () => {
    expect(layerWords(10)).toBe("layer 11");
    expect(layerWords(10, 32)).toBe("layer 11 of 32");
    expect(layerWords(0, null)).toBe("layer 1");
  });

  it("changes only layers in what was measured, and leaves the rest and the original alone", () => {
    const stored = { kind: "edit_fact", layer: 0, tried: [{ layer: 0, took: 2 }], sure: "0.9" };
    expect(measuredFromOne(stored, 12)).toEqual({
      kind: "edit_fact",
      layer: 1,
      tried: [{ layer: 1, took: 2 }],
      sure: "0.9",
      of_layers: 12,
    });
    expect(stored.layer).toBe(0);
    expect(measuredFromOne({ says: "Dodoma" }, 12)).toEqual({ says: "Dodoma" });
    expect(measuredFromOne(null, 12)).toBeNull();
  });
});

describe("a job's line tells its layer from 1", () => {
  it("changes the layers the engine names and not a count of rounds", () => {
    expect(lineFromOne("Trying the edit at layer 10")).toBe("Trying the edit at layer 11");
    expect(lineFromOne("Layer 20 is silenced: the use needs it least")).toBe(
      "Layer 21 is silenced: the use needs it least",
    );
    expect(lineFromOne("The direction is clearest after layer 0")).toBe(
      "The direction is clearest after layer 1",
    );
    expect(lineFromOne("Choosing layer 1 of 2: measured 1 of 30")).toBe(
      "Choosing layer 1 of 2: measured 1 of 30",
    );
    expect(lineFromOne("Ready")).toBe("Ready");
  });
});
