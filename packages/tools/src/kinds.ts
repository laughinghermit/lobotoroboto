// The kinds of AI LobotoRoboto fine-tunes, said once (the owner's word, 2026-11-30: "lets
// support all of these"). The rules, the design, the README and the `train` skill name them
// in these words and this order; the first screen says them briefly, and the site's
// llms.txt in full. Each is trained by an example recipe of the `train` skill.

import type { Example } from "./nearest";

type Kind = { said: string; recipe: Example };

/** The kinds, in groups as the first screen says them briefly. */
export const KINDS: readonly { brief: string; kinds: readonly Kind[] }[] = [
  { brief: "language", kinds: [{ said: "language", recipe: "language" }] },
  {
    brief: "vision-language",
    kinds: [
      { said: "vision-language (reads pictures, answers in text)", recipe: "vision_language" },
    ],
  },
  {
    brief: "embeddings and ranking",
    kinds: [{ said: "embeddings and search ranking", recipe: "embedding" }],
  },
  {
    brief: "classifiers",
    kinds: [{ said: "classifiers (text, each word, pictures)", recipe: "classifier" }],
  },
  {
    brief: "speech both ways",
    kinds: [
      { said: "speech to text", recipe: "speech" },
      { said: "text to speech", recipe: "text_to_speech" },
    ],
  },
  {
    brief: "image generation and editing",
    kinds: [
      { said: "image generation", recipe: "image" },
      { said: "image editing", recipe: "image_edit" },
    ],
  },
  { brief: "video", kinds: [{ said: "video", recipe: "video" }] },
  { brief: "forecasting", kinds: [{ said: "time-series forecasting", recipe: "time_series" }] },
  { brief: "a robot's policy", kinds: [{ said: "a robot's policy", recipe: "policy" }] },
];

/** The kinds in full, as the rules and the design name them. */
export const KINDS_SAID = `${KINDS.flatMap((group) => group.kinds.map((kind) => kind.said)).join("; ")}; and anything else LoRA can fine-tune`;

/** The kinds briefly, as the first screen says them. */
export const KINDS_BRIEF = (() => {
  const line = KINDS.map((group) => group.brief).join(", ");
  return `${line.charAt(0).toUpperCase()}${line.slice(1)}: any model LoRA can fine-tune.`;
})();
