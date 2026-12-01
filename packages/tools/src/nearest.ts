// The raw facts of a model that an agent writes a recipe from (the owner's word, 2026-11-30:
// "agnostic... meant for AI agents to use"), and the shipped example nearest to it.
//
// Both looks at a model, the engine's on a laptop and the app's own in the cloud, hand the
// same raw facts (`ModelFacts` in ./shapes): the configuration file as it is, how many of its
// parameters are stored in each number format, and the files at the top of its repository.
// What is made of them is made here, once: the configuration trimmed for an answer, the
// library classes it names, and which example of the `train` skill is nearest. No kind of
// model is listed: the rule reads the classes and files the model names itself.

import type { ModelFacts } from "./shapes";

/** The examples that ship with the `train` skill (`skills/train/recipes/`), by name. */
export const EXAMPLES = [
  "language",
  "image",
  "image_edit",
  "video",
  "speech",
  "embedding",
  "policy",
  "vision_language",
  "text_to_speech",
  "classifier",
  "time_series",
] as const;
export type Example = (typeof EXAMPLES)[number];

/** Where an example's text is, among the skill's files. */
export const examplePath = (example: Example) => `train/recipes/${example}.py`;

// How much of a configuration an answer holds: every top-level key, two levels deep, a long
// text or list cut.
const LONGEST_TEXT = 200;
const MOST_ITEMS = 16;
const MOST_KEYS = 120;

function trimmedValue(value: unknown, depth: number): unknown {
  if (typeof value === "string") {
    return value.length > LONGEST_TEXT ? `${value.slice(0, LONGEST_TEXT)}…` : value;
  }
  if (value === null || typeof value !== "object") return value;
  if (Array.isArray(value)) {
    const kept = value.slice(0, MOST_ITEMS).map((each) => trimmedValue(each, depth + 1));
    return value.length > MOST_ITEMS ? [...kept, `… ${value.length - MOST_ITEMS} more`] : kept;
  }
  const entries = Object.entries(value as Record<string, unknown>);
  if (depth >= 2) return `{… ${entries.length} keys}`;
  const kept = Object.fromEntries(
    entries.slice(0, MOST_KEYS).map(([key, each]) => [key, trimmedValue(each, depth + 1)]),
  );
  return entries.length > MOST_KEYS
    ? { ...kept, "…": `${entries.length - MOST_KEYS} more keys` }
    : kept;
}

/** A model's configuration, trimmed for an answer: every top-level key, long values cut. */
export function trimmedSettings(
  settings: Record<string, unknown> | null,
): Record<string, unknown> | null {
  return settings === null ? null : (trimmedValue(settings, 0) as Record<string, unknown>);
}

/**
 * The library classes a model names itself: the architectures of its configuration, and for a
 * pipeline (model_index.json) its own class and each part's, in the order the file gives them.
 */
export function classesOf(facts: Pick<ModelFacts, "configuration" | "settings">): string[] {
  const settings = facts.settings ?? {};
  const found: string[] = [];
  const add = (name: unknown) => {
    if (typeof name === "string" && name.length > 0 && !found.includes(name)) found.push(name);
  };
  const architectures = settings.architectures;
  if (Array.isArray(architectures)) for (const each of architectures) add(each);
  if (facts.configuration === "model_index.json") {
    add(settings._class_name);
    for (const [key, part] of Object.entries(settings)) {
      if (key.startsWith("_")) continue;
      // A part is named as [library, class]: ["diffusers", "UNet2DConditionModel"].
      if (Array.isArray(part) && part.length === 2) add(part[1]);
    }
  }
  return found;
}

// Files that say a model is a sentence-transformers encoder of text.
const SENTENCE_FILES = [
  "modules.json",
  "config_sentence_transformers.json",
  "sentence_bert_config.json",
];

// What a configuration says of a model that speaks: a speaker's voice it is handed, or a
// vocoder's steps up from frames to a waveform.
const SPEAKS = ["speaker_embedding_dim", "upsample_rates"];

/**
 * The shipped example nearest to a model, and how it was chosen, by one plain rule on what
 * the model names itself: a pipeline's index (image, or image_edit where its call takes a
 * picture to edit, which its index does not say), whose denoiser works in three dimensions,
 * time among them (video); a classifier's class (classifier); the files of an
 * encoder of sentences (embedding); a configuration that speaks (text_to_speech) or reads
 * sound (speech); one that reads so many numbers and foretells so many (time_series); one
 * with a picture encoder and a language model (vision_language); a class that writes text
 * from what came before (language); an encoder's own class (embedding); otherwise a network
 * of its own (policy), whose example opens one from its configuration with plain PyTorch.
 */
export function nearestExample(facts: ModelFacts): { example: Example; why: string } {
  const files = new Set(facts.repository.map((each) => each.path));
  const classes = classesOf(facts);
  const settings = facts.settings ?? {};
  if (facts.configuration === "model_index.json" || files.has("model_index.json")) {
    // A denoiser in three dimensions (a 3-D UNet or transformer, as diffusers names them)
    // makes clips.
    const clips = classes.find((name) => /3D(Condition)?Model$/.test(name));
    if (clips !== undefined) {
      return {
        example: "video",
        why: `It has model_index.json and names ${clips}: a diffusers pipeline of clips, whose denoiser LoRA trains.`,
      };
    }
    // A pipeline that edits a picture names the same parts as one that makes pictures from
    // words; only its call, which takes the picture to edit, tells them apart, and neither look
    // reads a call. So it is said, and the engine judges it once the pipeline is open.
    return {
      example: "image",
      why: "It has model_index.json: a diffusers pipeline, whose denoiser LoRA trains. If its call takes a picture to edit (it edits a picture by an instruction), image_edit is the example: its parts alone do not say which, and the engine refuses edits to a pipeline that takes no picture.",
    };
  }
  const sorts = classes.find((name) => /For(Sequence|Token|Image)Classification$/.test(name));
  if (sorts !== undefined) {
    return {
      example: "classifier",
      why: `It names ${sorts}: a classifier with its own head, trained on its labels (a reranker is one of one label).`,
    };
  }
  const sentence = SENTENCE_FILES.find((name) => files.has(name));
  if (sentence !== undefined) {
    return {
      example: "embedding",
      why: `It has ${sentence}: an encoder of sentences, trained on pairs that mean the same.`,
    };
  }
  const speaks = SPEAKS.find((key) => key in settings);
  if (speaks !== undefined) {
    return {
      example: "text_to_speech",
      why: `Its configuration says ${speaks}: it speaks a text.`,
    };
  }
  if ("num_mel_bins" in settings || classes.some((name) => /SpeechSeq2Seq|ForCTC/.test(name))) {
    return {
      example: "speech",
      why: "Its configuration reads sound (num_mel_bins, or a class for speech): it writes what is said.",
    };
  }
  const ahead = ["prediction_length", "horizon_length"].find((key) => key in settings);
  if (ahead !== undefined && "context_length" in settings) {
    return {
      example: "time_series",
      why: `Its configuration says context_length and ${ahead}: it reads so many numbers of a series and foretells so many.`,
    };
  }
  if ("vision_config" in settings && "text_config" in settings) {
    return {
      example: "vision_language",
      why: "Its configuration names a vision_config and a text_config: it reads pictures and text and answers in text.",
    };
  }
  const writes = classes.find((name) =>
    /(ForCausalLM|LMHeadModel|ForConditionalGeneration)$/.test(name),
  );
  if (writes !== undefined) {
    return {
      example: "language",
      why: `It names ${writes}: it writes text from the text before it.`,
    };
  }
  const encoder = classes.find((name) => /(Model|ForMaskedLM)$/.test(name));
  if (encoder !== undefined) {
    return {
      example: "embedding",
      why: `It names ${encoder}: an encoder, whose last layer's mean is a sentence's embedding.`,
    };
  }
  return {
    example: "policy",
    why:
      classes.length === 0
        ? "It names no class of a library: a network of its own, opened from its configuration with plain PyTorch, as the policy example opens one. Open yours with its own library in `open`."
        : `It names ${classes.join(", ")}, which writes no text and reads no sound: open it with its own library in \`open\`, as the policy example opens a plain network.`,
  };
}
