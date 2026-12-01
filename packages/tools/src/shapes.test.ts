// What a training's end may hand on of what it made before and after (2026-11-30): a picture
// a small JPEG, a sound a short clip of the type it names, each kept as `/show` keeps it.

import { describe, expect, it } from "vitest";
import { PICTURE_CHARACTERS, trainedEnd } from "./shapes";

const ended = (pictures: unknown) => ({
  held_back: { without: 1, with: 0.5, merged: 0.5 },
  rows: { trained: 20, held_back: 4 },
  answers: [],
  staged: [],
  relative_change: 0.01,
  findings: [],
  pictures,
});

describe("the end of a training", () => {
  it("keeps a sound's type, as `/show` does", () => {
    const sound = "UklGRg".padEnd(PICTURE_CHARACTERS + 10, "A");
    const read = trainedEnd.parse(
      ended([{ caption: "Paris", before: sound, after: sound, audio: "audio/wav" }]),
    );
    expect(read.pictures?.[0]?.audio).toBe("audio/wav");
  });

  it("takes a picture only as a small JPEG, and a sound only of a type an agent's app takes", () => {
    const large = "A".repeat(PICTURE_CHARACTERS + 10);
    expect(
      trainedEnd.safeParse(ended([{ caption: "a cat", before: large, after: "" }])).success,
    ).toBe(false);
    expect(
      trainedEnd.safeParse(ended([{ caption: "a", before: "A", after: "A", audio: "video/mp4" }]))
        .success,
    ).toBe(false);
    expect(
      trainedEnd.safeParse(ended([{ caption: "a cat", before: "A", after: "" }])).success,
    ).toBe(true);
  });
});
