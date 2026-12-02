// The types of AI LobotoRoboto fine-tunes, said once: any AI that can be fine-tuned with LoRA
// (the owner's word, 2026-12-02: "I just want to be as agnostic as possible"), with the
// categories as Hugging Face names them, to help a person recognise theirs, one plain line
// each, and no word of what was tested. The rules, the design, the README and the `train`
// skill name them in these words and this order; the landing page says the claim and the
// types in one line, and the window's guide and the site's llms.txt name them in full.

type Group = {
  /** The type, in a word, as the first screen says it. */
  brief: string;
  /** Hugging Face's own name for the category of its tasks. */
  hub: string;
  /** What it holds, in one plain line. */
  line: string;
};

/** The types, in the order they are said. */
export const KINDS: readonly Group[] = [
  {
    brief: "text",
    hub: "Natural Language Processing",
    line: "language models, translation, embeddings and classifiers of text",
  },
  {
    brief: "vision",
    hub: "Computer Vision",
    line: "models that read pictures, and those that make pictures and video",
  },
  { brief: "audio", hub: "Audio", line: "speech to text, text to speech, and sound" },
  {
    brief: "multimodal",
    hub: "Multimodal",
    line: "models that read pictures or sound and answer in text",
  },
  { brief: "tabular", hub: "Tabular", line: "forecasting a series" },
  { brief: "robots", hub: "Reinforcement Learning", line: "a robot's policy" },
  { brief: "others", hub: "Other", line: "anything else LoRA can fine-tune" },
];

/** The types with their lines in full, as the rules and the design name them. */
export const KINDS_SAID = KINDS.map(
  (group, at) => `${at === KINDS.length - 1 ? "and " : ""}${group.brief} (${group.line})`,
).join("; ");

/** The claim and the types, as the landing page says them in one line. */
export const KINDS_BRIEF = `Any AI LoRA can fine-tune: ${KINDS.slice(0, -1)
  .map((group) => group.brief)
  .join(", ")} and more.`;
