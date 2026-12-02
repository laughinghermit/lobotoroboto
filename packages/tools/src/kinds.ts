// The types of AI LobotoRoboto fine-tunes, said once (the owner's word, 2026-11-30: "lets
// support all of these"; 2026-12-01: "add the types of ai supported", and "group them in the
// best way possible, maybe by type of AI ... Just have a general example for the group").
// They are Hugging Face's own categories of its tasks, each with the kinds inside it and the
// general example that trains them (vision has two: what reads pictures, and the diffusers
// pipelines that make them). The rules, the design, the README and the `train` skill name them
// in these words and this order; the first screen says the types in one line, and the site's
// llms.txt names them with their kinds.

import type { Example } from "./nearest";

type Group = {
  /** The type, as the first screen says it. */
  brief: string;
  /** Hugging Face's own name for the category of its tasks. */
  hub: string;
  /** The general examples that train it. */
  recipes: readonly Example[];
  /** The kinds inside it, in plain words. */
  kinds: readonly string[];
};

/** The types, in the order they are said. */
export const KINDS: readonly Group[] = [
  {
    brief: "text",
    hub: "Natural Language Processing",
    recipes: ["text"],
    kinds: [
      "language",
      "translation and summarizing",
      "filling in a missing word",
      "embeddings and search ranking",
      "classifying text and each word",
      "answering from a passage",
    ],
  },
  {
    brief: "vision",
    hub: "Computer Vision",
    recipes: ["vision", "diffusion"],
    kinds: [
      "classifying pictures",
      "finding objects",
      "outlining what is in a picture",
      "depth from a picture",
      "matching pictures and words",
      "making and editing pictures",
      "video",
    ],
  },
  {
    brief: "audio",
    hub: "Audio",
    recipes: ["audio"],
    kinds: ["speech to text", "classifying sounds", "text to speech", "sound and music"],
  },
  {
    brief: "multimodal",
    hub: "Multimodal",
    recipes: ["multimodal"],
    kinds: ["reading pictures and answering in text"],
  },
  {
    brief: "forecasting",
    hub: "Tabular",
    recipes: ["tabular"],
    kinds: ["time-series forecasting"],
  },
  {
    brief: "robots",
    hub: "Reinforcement Learning",
    recipes: ["robots"],
    kinds: ["a robot's policy"],
  },
];

/** The types with their kinds in full, as the rules and the design name them. */
export const KINDS_SAID = `${KINDS.map((group) => `${group.brief} (${group.kinds.join(", ")})`).join("; ")}; and anything else LoRA can fine-tune`;

/** The types, as the first screen says them in one line. */
export const KINDS_BRIEF = (() => {
  const line = KINDS.map((group) => group.brief).join(", ");
  return `${line.charAt(0).toUpperCase()}${line.slice(1)}: any model LoRA can fine-tune.`;
})();
