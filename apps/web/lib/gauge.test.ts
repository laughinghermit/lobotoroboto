import { describe, expect, it } from "vitest";
import { BESIDE, type Cell, gaugeOf, laidBack, layerOf, MOST_CELLS, said } from "./gauge";

const llama = (layer: number) => `model.layers.${layer}.mlp.down_proj.weight`;
const count = (cells: Cell[] | null, state: Cell) => cells?.filter((each) => each === state).length;
const at = (cells: Cell[] | null, state: Cell) =>
  (cells ?? []).flatMap((each, layer) => (each === state ? [layer] : []));

describe("the layer a tensor belongs to", () => {
  it("is the first whole number between dots in its name", () => {
    expect(layerOf("model.layers.10.mlp.down_proj.weight")).toBe(10);
    expect(layerOf("transformer.h.6.mlp.c_proj.weight")).toBe(6);
    expect(layerOf("gpt_neox.layers.0.attention.dense.weight")).toBe(0);
  });

  it("is none for a tensor that belongs to no layer", () => {
    expect(layerOf("model.embed_tokens.weight")).toBeNull();
    expect(layerOf("lm_head.weight")).toBeNull();
    // A number inside a word is no layer.
    expect(layerOf("model.norm2.weight")).toBeNull();
  });
});

describe("the gauge of a kept change", () => {
  it("draws one dark cell, and says one place, for a fact put right in one layer", () => {
    const gauge = gaugeOf({ kind: "edit_fact", tensors: [llama(10)], layers: 32 });
    expect(gauge.way).toBe("Edited directly");
    expect(gauge.cells).toHaveLength(32);
    expect(at(gauge.cells, "edited")).toEqual([10]);
    expect(count(gauge.cells, "plain")).toBe(31);
    // Counted from 1, as a person counts.
    expect(gauge.breadth).toBe("layer 11 of 32");
  });

  it("counts a layer once, however many tensors of it were written", () => {
    const gauge = gaugeOf({
      kind: "edit_fact",
      tensors: [llama(10), "model.layers.10.self_attn.o_proj.weight"],
      layers: 32,
    });
    expect(at(gauge.cells, "edited")).toEqual([10]);
    expect(gauge.breadth).toBe("layer 11 of 32");
  });

  it("says which layers: one, two, a run, and only how many when they are no run", () => {
    const run = gaugeOf({
      kind: "refuse_less",
      tensors: [9, 10, 11, 12].map(llama),
      layers: 32,
    });
    expect(run.breadth).toBe("layers 10 to 13 of 32");
    expect(at(run.cells, "edited")).toEqual([9, 10, 11, 12]);
    const apart = gaugeOf({ kind: "edit_fact", tensors: [3, 9, 20].map(llama), layers: 32 });
    expect(apart.breadth).toBe("3 layers of 32");
    const two = gaugeOf({ kind: "edit_fact", tensors: [4, 5].map(llama), layers: 32 });
    expect(two.breadth).toBe("layers 5 and 6 of 32");
  });

  it("says every layer when a direct edit wrote into all of them", () => {
    const gauge = gaugeOf({
      kind: "refuse_more",
      tensors: Array.from({ length: 12 }, (_, layer) => llama(layer)),
      layers: 12,
    });
    expect(gauge.way).toBe("Edited directly");
    expect(count(gauge.cells, "edited")).toBe(12);
    expect(gauge.breadth).toBe("all 12 layers");
    // A model of one layer has one place, and that is all it has.
    expect(gaugeOf({ kind: "edit_fact", tensors: [llama(0)], layers: 1 }).breadth).toBe(
      "layer 1 of 1",
    );
  });

  it("shades a fine-tuning lightly in every layer it moved, and says so", () => {
    const every = gaugeOf({
      kind: "train",
      tensors: Array.from({ length: 32 }, (_, layer) => llama(layer)),
      layers: 32,
    });
    expect(every.way).toBe("Fine-tuned with LoRA");
    expect(count(every.cells, "tuned")).toBe(32);
    expect(count(every.cells, "edited")).toBe(0);
    expect(every.breadth).toBe("all 32 layers, lightly");
    const some = gaugeOf({ kind: "train", tensors: [20, 21, 22].map(llama), layers: 32 });
    expect(at(some.cells, "tuned")).toEqual([20, 21, 22]);
    expect(some.breadth).toBe("layers 21 to 23 of 32, lightly");
    expect(gaugeOf({ kind: "train", tensors: [llama(4)], layers: 32 }).breadth).toBe(
      "layer 5 of 32, lightly",
    );
  });

  it("leaves a shrink's silenced layers hollow, by what the shrink recorded", () => {
    const gauge = gaugeOf({
      kind: "shrink",
      tensors: [llama(5), llama(20)],
      // The shrink knows how many layers it was made of: the model's own count is not needed.
      layers: null,
      silenced: { layers: [20, 5], of: 32 },
    });
    expect(gauge.way).toBe("Edited directly");
    expect(gauge.cells).toHaveLength(32);
    expect(at(gauge.cells, "left")).toEqual([5, 20]);
    expect(count(gauge.cells, "edited")).toBe(0);
    expect(gauge.breadth).toBe("layers 6 and 21 left out");
    expect(
      gaugeOf({ kind: "shrink", tensors: [], layers: 32, silenced: { layers: [7], of: 32 } })
        .breadth,
    ).toBe("layer 8 left out");
  });

  it("draws nothing it cannot know: no count, or tensors with no layer", () => {
    // A model brought in before its layers were asked.
    expect(gaugeOf({ kind: "edit_fact", tensors: [llama(10)], layers: null })).toEqual({
      way: "Edited directly",
      cells: null,
      breadth: null,
      where: null,
    });
    expect(gaugeOf({ kind: "train", tensors: [llama(10)], layers: null })).toEqual({
      way: "Fine-tuned with LoRA",
      cells: null,
      breadth: null,
      where: null,
    });
    // Only the word table was written: it belongs to no layer, and lights no cell.
    expect(
      gaugeOf({ kind: "edit_fact", tensors: ["model.embed_tokens.weight"], layers: 32 }).cells,
    ).toBeNull();
    expect(gaugeOf({ kind: "edit_fact", tensors: [], layers: 32 }).breadth).toBeNull();
    // A layer past the count: the records and the count disagree, so nothing is drawn.
    expect(gaugeOf({ kind: "edit_fact", tensors: [llama(40)], layers: 32 }).cells).toBeNull();
    expect(
      gaugeOf({ kind: "shrink", tensors: [], layers: 32, silenced: { layers: [40], of: 32 } })
        .cells,
    ).toBeNull();
    // A shrink with nothing recorded.
    expect(gaugeOf({ kind: "shrink", tensors: [], layers: 32 }).cells).toBeNull();
  });

  it("ignores the layers' own tensors that carry no layer, and the word table among them", () => {
    const gauge = gaugeOf({
      kind: "edit_fact",
      tensors: ["lm_head.weight", llama(3), "model.embed_tokens.weight"],
      layers: 12,
    });
    expect(at(gauge.cells, "edited")).toEqual([3]);
    expect(gauge.breadth).toBe("layer 4 of 12");
  });

  it("draws 12, 32 and 80 layers, and for more than the most says the words alone", () => {
    for (const layers of [12, 32, 80, MOST_CELLS]) {
      const gauge = gaugeOf({ kind: "edit_fact", tensors: [llama(1)], layers });
      expect(gauge.cells).toHaveLength(layers);
    }
    const huge = gaugeOf({ kind: "edit_fact", tensors: [3, 4, 5].map(llama), layers: 200 });
    expect(huge.cells).toBeNull();
    expect(huge.breadth).toBe("layers 4 to 6 of 200");
  });

  it("says the strip to a screen reader as it says the words", () => {
    expect(said("layers 9 to 24 of 32")).toBe("Layers 9 to 24 of 32");
    expect(said("all 32 layers, lightly")).toBe("All 32 layers, lightly");
  });

  it("says that a teaching kept beside the model stands beside it, with no strip", () => {
    const gauge = gaugeOf({ kind: "beside", tensors: [], layers: 32 });
    expect(gauge).toEqual({
      way: "Fine-tuned with LoRA",
      cells: null,
      breadth: BESIDE,
      where: null,
    });
    expect(laidBack(gauge)).toBeNull();
  });

  it("draws a merged forgetting as a fine-tuning, a teaching with its aim reversed", () => {
    // A forgetting is a teaching in the records: the commit's kind is `train`.
    const gauge = gaugeOf({ kind: "train", tensors: [2, 3].map(llama), layers: 4 });
    expect(gauge.way).toBe("Fine-tuned with LoRA");
    expect(at(gauge.cells, "tuned")).toEqual([2, 3]);
  });

  it("draws refusing more over the fewer tensors the records hold of it", () => {
    const less = gaugeOf({
      kind: "refuse_less",
      tensors: Array.from({ length: 24 }, (_, layer) => llama(layer)),
      layers: 24,
    });
    const more = gaugeOf({ kind: "refuse_more", tensors: [14, 15].map(llama), layers: 24 });
    expect(less.breadth).toBe("all 24 layers");
    expect(more.breadth).toBe("layers 15 and 16 of 24");
    expect(more.way).toBe("Edited directly");
  });

  it("says in a few words what an undo laid back: the same layers", () => {
    // An undo is told by what it wrote (the same tensors) and what it undid.
    expect(laidBack(gaugeOf({ kind: "edit_fact", tensors: [llama(9)], layers: 32 }))).toBe(
      "Laid back: layer 10 of 32.",
    );
    expect(laidBack(gaugeOf({ kind: "train", tensors: [0, 1, 2].map(llama), layers: 3 }))).toBe(
      "Laid back: all 3 layers.",
    );
    expect(
      laidBack(
        gaugeOf({
          kind: "shrink",
          tensors: [],
          layers: null,
          silenced: { layers: [4, 19], of: 32 },
        }),
      ),
    ).toBe("Laid back: layers 5 and 20.");
    // Where the records cannot say which, the line says nothing more.
    expect(laidBack(gaugeOf({ kind: "edit_fact", tensors: [llama(9)], layers: null }))).toBeNull();
    expect(laidBack(null)).toBeNull();
  });
});

describe("one place for how a change was done", () => {
  it("is the tools' own gauge, which the exported log reads too: the window and the log cannot differ", async () => {
    const tools = await import("@lobotoroboto/tools/gauge");
    expect(gaugeOf).toBe(tools.gaugeOf);
    expect(laidBack).toBe(tools.laidBack);
  });
});

describe("the gauge of a pull that brought in others' changes", () => {
  it("says how it was done in its own words, and draws the layers what came in lies in", () => {
    const names = ["h.2.mlp.c_proj.weight", "gpt_neox.layers.5.mlp.dense_4h_to_h.weight", llama(7)];
    const drawn = gaugeOf({ kind: "pull", tensors: names, layers: 8 });
    expect(drawn.way).toBe("Pulled from the Hub");
    expect(at(drawn.cells, "edited")).toEqual([2, 5, 7]);
    expect(drawn.breadth).toBe(drawn.where);
  });
});

describe("the gauge of a merge that laid another branch's tensors over whole", () => {
  it("says how it was done in the words the sheet uses, and draws the layers they lie in", () => {
    const names = [llama(1), llama(6)];
    const drawn = gaugeOf({ kind: "merge", tensors: names, layers: 8 });
    expect(drawn.way).toBe("Merged from another branch");
    expect(at(drawn.cells, "edited")).toEqual([1, 6]);
    expect(drawn.breadth).toBe("layers 2 and 7 of 8");
    expect(drawn.breadth).toBe(drawn.where);
  });
});
