// One way of numbering layers for whoever is told of them. The engine and the records count
// a model's layers from 0, as the model's own tensors do (`model.layers.0.`). A person counts
// from 1, and the window does ("layer 11 of 32"). Every place where a tool's answer, the
// exported sheet or a posted model's card tells a layer to an agent goes through here, so
// that an agent never tells the person a number the window does not show. Nothing stored
// and nothing the engine answers changes: only what is told.

/** A layer's index (from 0) as a person counts it, from 1. */
export function layerNumber(index: number): number {
  return index + 1;
}

/** Layer indexes (from 0) as they are told, from 1. */
export function layerNumbers(indexes: readonly number[]): number[] {
  return indexes.map(layerNumber);
}

/** "layer 11", or "layer 11 of 32" where the model's count is known. */
export function layerWords(index: number, of?: number | null): string {
  return of ? `layer ${layerNumber(index)} of ${of}` : `layer ${layerNumber(index)}`;
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value);

const whole = (value: unknown): value is number => Number.isInteger(value);

/**
 * What a change measured, as it is stored (layers from 0), told with its layers from 1:
 * the layer an edit was kept at and each one tried, the layer a direction was read after
 * and its candidates, the layers a shrink silenced and its choices. `of_layers` says how
 * many layers the model has where that is known. Anything else is handed back as it is.
 */
export function measuredFromOne(stored: unknown, of?: number | null): unknown {
  if (!isRecord(stored)) return stored;
  const each = (list: unknown): unknown =>
    Array.isArray(list)
      ? list.map((item) =>
          isRecord(item) && whole(item.layer) ? { ...item, layer: layerNumber(item.layer) } : item,
        )
      : list;
  const told: Record<string, unknown> = { ...stored };
  if (whole(stored.layer)) told.layer = layerNumber(stored.layer);
  if (Array.isArray(stored.layers) && stored.layers.every(whole)) {
    told.layers = layerNumbers(stored.layers as number[]);
  }
  for (const key of ["tried", "candidates", "choices"]) {
    if (key in stored) told[key] = each(stored[key]);
  }
  const touched = "layer" in stored || "layers" in stored;
  if (touched && of) told.of_layers = of;
  return told;
}

/**
 * A line of how a job goes, as the engine wrote it ("Trying the edit at layer 10", "Layer 20
 * is silenced: the use needs it least"), with its layer told from 1. "Choosing layer 1 of 2"
 * counts rounds, not layers, and stays as it is.
 */
export function lineFromOne(line: string): string {
  return line.replace(
    /\b([Ll]ayer) (\d+)\b(?! of \d)/g,
    (_all, word: string, index: string) => `${word} ${layerNumber(Number(index))}`,
  );
}
