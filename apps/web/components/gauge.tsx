// The gauge of a kept change: one line, how it was done, a strip with one cell for each of
// the model's layers, and a few words of breadth (lib/gauge.ts). It is a picture and a
// reading, and nothing here is pressed or opens. The words and the strip say the same: the
// strip is told to a screen reader as the words are.

import { type CSSProperties, createContext, useContext } from "react";
import { type Gauge as Drawn, gaugeOf, type Kind, laidBack } from "../lib/gauge";

/** How many layers the model whose page it is has, where the records say. */
export const LayersOfModel = createContext<number | null>(null);

type Change = {
  /** The kept change's kind as the model's history holds it. */
  kind: string;
  /** The names of the tensors it wrote. */
  tensors: readonly string[];
  /** A shrink's own record of the layers it left out, and how many there were. */
  method: {
    settings: { kind: string; of?: number };
    made: { kind: string; layers?: number[] } | null;
  } | null;
};

// A pull and a merge are drawn too: the layers the tensors they brought in whole lie in.
const KINDS: readonly string[] = [
  "edit_fact",
  "train",
  "refuse_less",
  "refuse_more",
  "shrink",
  "pull",
  "merge",
];

/** What a kept change draws, from the records of the change and of its model. */
export function drawnFor(change: Change | undefined, layers: number | null): Drawn | null {
  if (!change || !KINDS.includes(change.kind)) return null;
  const { method } = change;
  // A pull of this model's own merged work changed nothing of the weights: no line.
  if (change.kind === "pull" && method?.settings.kind !== "pull") return null;
  const shrunk =
    method?.settings.kind === "shrink" && method.made?.kind === "shrink" ? method : null;
  return gaugeOf({
    kind: change.kind as Kind,
    tensors: change.tensors,
    layers,
    ...(shrunk?.made?.layers && shrunk.settings.of !== undefined
      ? { silenced: { layers: shrunk.made.layers, of: shrunk.settings.of } }
      : {}),
  });
}

/**
 * The line of one change that was made, or nothing where it is no layer's. With `words`, the
 * words alone, no strip: where it is read as a sentence among others (a commit's Details).
 */
export function GaugeLine({ words, ...change }: Change & { words?: boolean }) {
  const layers = useContext(LayersOfModel);
  const drawn = drawnFor(change, layers);
  if (!drawn) return null;
  if (words) return <>{[drawn.way, drawn.breadth].filter(Boolean).join(", ")}</>;
  return <Reading drawn={drawn} />;
}

/**
 * What an undo put back, in a few words at the end of its one closing line: the layers of
 * the change it undid, laid back. Nothing where the records cannot say which they were.
 */
export function LaidBack({ back }: { back: Omit<Change, "kind"> & { was: string | null } }) {
  const layers = useContext(LayersOfModel);
  const words = laidBack(drawnFor(back.was ? { ...back, kind: back.was } : undefined, layers));
  return words ? <> {words}</> : null;
}

/** A teaching kept beside the model: how it was done and that it stands beside it, no strip. */
export function BesideLine() {
  return <Reading drawn={gaugeOf({ kind: "beside", tensors: [], layers: null })} />;
}

/** A layer's cell, by how the change touched it: written whole, tuned, left out, or as it was. */
const CELL: Record<string, string> = {
  edited: "bg-foreground",
  tuned: "bg-muted-foreground",
  left: "border border-border bg-background",
  plain: "bg-border",
};

/** How it was done, the strip where the records can say which layers, and the breadth. */
export function Reading({ drawn }: { drawn: Drawn }) {
  const { cells, breadth } = drawn;
  return (
    <div className="mb-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-muted-foreground">
      <span className="text-foreground">{drawn.way}</span>
      {cells && breadth ? (
        <span
          className="grid w-[min(100%,24rem,calc(var(--n)*1rem))] grid-cols-[repeat(var(--n),minmax(0,1fr))] gap-px"
          // The words beside it say what it draws: a screen reader reads them, not the strip.
          aria-hidden="true"
          style={{ "--n": cells.length } as CSSProperties}
        >
          {cells.map((state, layer) => (
            // A layer is told by its place, which is its only name here.
            // biome-ignore lint/suspicious/noArrayIndexKey: one cell for each layer, in order
            <span key={layer} data-cell={state} className={`h-3 ${CELL[state]}`} />
          ))}
        </span>
      ) : null}
      {breadth ? <span>{breadth}</span> : null}
    </div>
  );
}
