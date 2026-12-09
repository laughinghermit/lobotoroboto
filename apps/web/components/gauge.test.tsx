import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { BesideLine, drawnFor, LaidBack, LayersOfModel, Reading } from "./gauge";

const edit = {
  kind: "edit_fact",
  tensors: ["model.layers.9.mlp.down_proj.weight"],
  method: null,
};

describe("the gauge's line", () => {
  it("draws the way, a strip of one cell for each layer, and the words", () => {
    const drawn = drawnFor(edit, 32);
    expect(drawn).not.toBeNull();
    if (!drawn) return;
    const html = renderToStaticMarkup(<Reading drawn={drawn} />);
    expect(html).toContain("Edited directly");
    expect(html).toContain("layer 10 of 32");
    // The strip draws what the words beside it say: a screen reader reads the words once.
    // One hidden strip, its 32 cells inside it.
    expect(html).toMatch(
      /<span class="grid[^"]*" aria-hidden="true"[^>]*>(<span data-cell="[a-z]+"[^>]*><\/span>){32}<\/span>/,
    );
    expect(html).not.toContain('role="img"');
    expect(html.match(/data-cell="/g)).toHaveLength(32);
    expect(html.match(/data-cell="edited"/g)).toHaveLength(1);
    // Nothing is pressed and nothing opens.
    expect(html).not.toMatch(/<button|<a |aria-expanded/);
  });

  it("is words alone where the records cannot say which layers", () => {
    const drawn = drawnFor(edit, null);
    expect(drawn).not.toBeNull();
    if (!drawn) return;
    const html = renderToStaticMarkup(<Reading drawn={drawn} />);
    expect(html).toContain("Edited directly");
    expect(html).not.toContain("aria-hidden");
    expect(html).not.toContain("data-cell");
  });

  it("draws a merge as a pull is drawn: the layers of the tensors laid over whole", () => {
    const drawn = drawnFor(
      {
        kind: "merge",
        tensors: ["model.layers.2.mlp.down_proj.weight", "model.layers.5.mlp.down_proj.weight"],
        method: { settings: { kind: "merge" }, made: null },
      },
      8,
    );
    expect(drawn?.way).toBe("Merged from another branch");
    if (!drawn) return;
    const html = renderToStaticMarkup(<Reading drawn={drawn} />);
    expect(html).toContain("Merged from another branch");
    expect(html).toContain("layers 3 and 6 of 8");
    expect(html.match(/data-cell="/g)).toHaveLength(8);
    expect(html.match(/data-cell="edited"/g)).toHaveLength(2);
  });

  it("is a shrink's hollow cells, by the layers it recorded", () => {
    const drawn = drawnFor(
      {
        kind: "shrink",
        tensors: [],
        method: {
          settings: { kind: "shrink", of: 12 },
          made: { kind: "shrink", layers: [4, 19 - 12] },
        },
      },
      null,
    );
    expect(drawn?.breadth).toBe("layers 5 and 8 left out");
    const html = renderToStaticMarkup(
      <Reading
        drawn={drawn ?? { way: "Edited directly", cells: null, breadth: null, where: null }}
      />,
    );
    expect(html.match(/data-cell="left"/g)).toHaveLength(2);
  });

  it("draws nothing for what is no kept change of layers", () => {
    // An undo is told in its one closing line, and a copy's first line changed nothing.
    expect(drawnFor({ kind: "undo", tensors: [], method: null }, 32)).toBeNull();
    expect(drawnFor({ kind: "copy", tensors: [], method: null }, 32)).toBeNull();
    expect(drawnFor(undefined, 32)).toBeNull();
  });

  it("says a teaching kept beside the model stands beside it, and draws no strip", () => {
    const html = renderToStaticMarkup(<BesideLine />);
    expect(html).toContain("Fine-tuned with LoRA");
    expect(html).toContain("stands beside the model");
    expect(html).not.toContain("aria-hidden");
  });

  it("says in a few words what an undo laid back, and nothing where it cannot", () => {
    const back = { tensors: edit.tensors, was: "edit_fact", method: null };
    const said = (layers: number | null) =>
      renderToStaticMarkup(
        <LayersOfModel.Provider value={layers}>
          <LaidBack back={back} />
        </LayersOfModel.Provider>,
      );
    expect(said(32)).toBe(" Restored layer 10 of 32.");
    expect(said(null)).toBe("");
    expect(renderToStaticMarkup(<LaidBack back={{ ...back, was: null }} />)).toBe("");
  });
});
