// A gauge of how much of a model a commit touched (docs/design.md, "The window"). It is a picture of what the records hold of
// the change and nothing more: how it was done, one cell for each of the model's layers,
// and a few words of breadth. Which layer it was is a mechanic's: the words never give a
// number, and no tensor is named.
//
// Nothing here decides anything or reads the records: it is handed a kept change's kind,
// the names of the tensors it changed, and how many layers the model has, and it answers
// with what is drawn. Where the records cannot say which layers a change touched, there is
// no strip, and the line is how it was done, in words alone.

/**
 * How a change was made: edited directly, moved a little by a merged fine-tuning, or
 * brought in whole from the Hub or from another branch.
 */
export type Way =
  | "Edited directly"
  | "Fine-tuned with LoRA"
  | "Pulled from the Hub"
  | "Merged from another branch";

/**
 * What a layer is shown as: changed by a direct edit (dark), moved a little by a
 * fine-tuning (lightly shaded), left out by a shrink (hollow), or not touched.
 */
export type Cell = "edited" | "tuned" | "left" | "plain";

export type Gauge = {
  way: Way;
  /** One cell for each layer, or none where the records cannot say which were touched. */
  cells: Cell[] | null;
  /** Which layers and how much, in words. Nothing where the records cannot say. */
  breadth: string | null;
  /** Only which layers, with no word of how it was done: what an undo says it laid back. */
  where: string | null;
};

/** A kept change's kind, as the model's history holds it. */
export type Kind =
  | "edit_fact"
  | "train"
  | "refuse_less"
  | "refuse_more"
  | "shrink"
  | "pull"
  | "merge";

/** What stands beside the model and changes none of its layers: a teaching kept apart. */
export const BESIDE = "stands beside the model";

/**
 * The most layers a strip is drawn for. One cell for each layer is told in the reading
 * column (60 letters), and a cell is never narrower than half a letter: past this there is
 * no strip, and the words say it alone.
 */
export const MOST_CELLS = 128;

import { layerOf } from "@lobotoroboto/convex/words";

/** The layer a tensor belongs to, as the records read it (`@lobotoroboto/convex/words`). */
export { layerOf };

/** The layers a change's tensors lie in, each once, in order. */
function layersOfTensors(tensors: readonly string[]): number[] {
  const found = new Set<number>();
  for (const name of tensors) {
    const layer = layerOf(name);
    if (layer !== null) found.add(layer);
  }
  return [...found].sort((a, b) => a - b);
}

/** Whether the layers are one unbroken run, such as 9 to 24. */
function runs(layers: readonly number[]): boolean {
  const first = layers[0];
  const last = layers.at(-1);
  return first !== undefined && last !== undefined && last - first + 1 === layers.length;
}

/**
 * Which layers, as a person counts them, from 1: "layer 10", "layers 5 and 20",
 * "layers 9 to 24", and for several that are no run, how many, without listing them.
 */
function which(layers: readonly number[]): string {
  const places = layers.map((layer) => layer + 1);
  const [first] = places;
  if (places.length === 1) return `layer ${first}`;
  if (places.length === 2) return `layers ${first} and ${places[1]}`;
  if (runs(layers)) return `layers ${first} to ${places.at(-1)}`;
  return `${places.length} layers`;
}

/**
 * What a kept change drew. A teaching kept beside the model is `beside`: no strip, and
 * the words say that it stands beside the model. What is no change of layers at all (a
 * model brought in, a look, a check-up, a diff, a copy's first line, a change thrown away
 * before it was kept) is never asked of this: it has no gauge.
 *
 * - `tensors`: the names of the tensors the change wrote.
 * - `layers`: how many layers the model has, where the records say. Never guessed.
 * - `silenced`: for a shrink, the layers it left out, and `of` how many the model had.
 */
export function gaugeOf(change: {
  kind: Kind | "beside";
  tensors: readonly string[];
  layers: number | null;
  silenced?: { layers: readonly number[]; of: number };
}): Gauge {
  const { kind } = change;
  const way: Way =
    kind === "train" || kind === "beside"
      ? "Fine-tuned with LoRA"
      : kind === "pull"
        ? "Pulled from the Hub"
        : kind === "merge"
          ? "Merged from another branch"
          : "Edited directly";
  const words = (cells: Cell[] | null, breadth: string | null, where: string | null): Gauge => ({
    way,
    cells: cells !== null && cells.length <= MOST_CELLS ? cells : null,
    breadth,
    where,
  });
  const nothing = words(null, null, null);
  // A teaching kept beside the model changes no layer: no strip, and the words say so.
  if (kind === "beside") return words(null, BESIDE, null);

  if (kind === "shrink") {
    const silenced = change.silenced;
    if (!silenced) return nothing;
    const left = [...new Set(silenced.layers)].sort((a, b) => a - b);
    // A layer that the model does not have says the records and the count disagree.
    if (left.length === 0 || left.some((layer) => layer < 0 || layer >= silenced.of)) {
      return nothing;
    }
    const cells = Array.from(
      { length: silenced.of },
      (_, at): Cell => (left.includes(at) ? "left" : "plain"),
    );
    return words(cells, `${which(left)} left out`, which(left));
  }

  const count = change.layers;
  if (count === null || count < 1) return nothing;
  const touched = layersOfTensors(change.tensors);
  if (touched.length === 0 || touched.some((layer) => layer >= count)) return nothing;
  const cells = Array.from(
    { length: count },
    (_, at): Cell => (touched.includes(at) ? (kind === "train" ? "tuned" : "edited") : "plain"),
  );
  const every = touched.length === count && count > 1;
  const where = every ? `all ${count} layers` : `${which(touched)} of ${count}`;
  return words(cells, kind === "train" ? `${where}, lightly` : where, where);
}

/** What a screen reader is told of the strip: the same as the words. */
export function said(breadth: string): string {
  return `${breadth.charAt(0).toUpperCase()}${breadth.slice(1)}`;
}

/**
 * What an undo says it put back, in a few words for its one closing line: the same layers
 * the change touched, laid back. Nothing where the records cannot say which they were.
 */
export function laidBack(gauge: Gauge | null): string | null {
  return gauge?.where ? `Laid back: ${gauge.where}.` : null;
}
