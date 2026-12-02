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

/**
 * The examples that ship with the `train` skill (`skills/train/recipes/`), by name: one general
 * example for each type of AI, grouped as Hugging Face groups its tasks (the owner's word,
 * 2026-12-01), the vision of Hugging Face in two (what reads pictures, and the diffusers
 * pipelines that make them).
 */
export const EXAMPLES = [
  "text",
  "vision",
  "diffusion",
  "audio",
  "multimodal",
  "tabular",
  "robots",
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

// What a configuration says of a model that speaks: a speaker's voice it is handed, a
// vocoder's steps up from frames to a waveform, a codec it speaks in, or the delay between the
// codebooks it writes.
const SPEAKS = ["speaker_embedding_dim", "upsample_rates", "codec_config", "delay_pattern"];

// What a configuration says of a model that hears: the bands of a spectrogram it reads, or
// the convolutions that read a waveform.
const HEARS = ["num_mel_bins", "conv_dim", "feat_extract_norm"];

/**
 * The group example nearest to a model (one general example for each type of AI, grouped as
 * Hugging Face groups its tasks), and which kind inside it was recognised, by one plain rule
 * on what the model names itself:
 *
 * - diffusion: a pipeline's index; its kind (image, image_edit, video) is read from its call
 *   once it is open, and a denoiser in three dimensions is said to make clips;
 * - vision: a class that finds objects, outlines a picture, tells its depth or classifies a
 *   picture, or a picture encoder and a text encoder under a class that writes no text
 *   (matching pictures and words);
 * - audio: a class that classifies sounds, a configuration that hears (speech), a codec it
 *   writes sound in (sound) or one that speaks (text_to_speech);
 * - tabular: one that reads so many numbers of a series and foretells so many;
 * - multimodal: a picture encoder and a language model, or a picture encoder and a text
 *   decoder;
 * - text: a classifier of texts, an encoder and a decoder of text, a class that writes text
 *   from what came before, a head that fills in a missing word, an encoder of sentences;
 * - robots: otherwise, a network of its own, opened from its configuration with plain PyTorch.
 */
export function nearestExample(facts: ModelFacts): { example: Example; why: string } {
  const files = new Set(facts.repository.map((each) => each.path));
  const classes = classesOf(facts);
  const settings = facts.settings ?? {};
  const named = (pattern: RegExp) => classes.find((name) => pattern.test(name));
  if (facts.configuration === "model_index.json" || files.has("model_index.json")) {
    const clips = named(/3D(Condition)?Model$/);
    if (clips !== undefined) {
      return {
        example: "diffusion",
        why: `It has model_index.json and names ${clips}: a diffusers pipeline of clips (the kind video), whose denoiser LoRA trains; where its call takes a picture, each clip is taught from its own first frame.`,
      };
    }
    // A pipeline of sounds names a vocoder, or an autoencoder of sound, among its parts.
    if ("vocoder" in settings || named(/Oobleck/) !== undefined) {
      return {
        example: "diffusion",
        why: "It has model_index.json and makes sound (it names a vocoder, or an autoencoder of sound): a diffusers pipeline of sounds, which no shipped example trains. Its recipe is written in the shape of diffusion.py, reading clips and their captions as its own pipeline prepares them; the engine's denoising helpers read pictures and clips of frames only.",
      };
    }
    return {
      example: "diffusion",
      why: "It has model_index.json: a diffusers pipeline, whose denoiser LoRA trains. The diffusion example reads its kind from its call once it is open: a picture made from words (the kind image), or a picture edited by an instruction where its call takes one (the kind image_edit).",
    };
  }
  const finds = named(/ForObjectDetection$/);
  if (finds !== undefined) {
    return {
      example: "vision",
      why: `It names ${finds}: it finds objects in pictures (the kind object_detection), with its own head of classes and boxes.`,
    };
  }
  const outlines = named(/For(Semantic|Universal|Instance)?Segmentation$/);
  if (outlines !== undefined) {
    return {
      example: "vision",
      why: `It names ${outlines}: it outlines what is in a picture (the kind segmentation), with its own head of classes.`,
    };
  }
  const depth = named(/ForDepthEstimation$/);
  if (depth !== undefined) {
    return {
      example: "vision",
      why: `It names ${depth}: it tells depth from a picture (the kind depth).`,
    };
  }
  const pictures = named(/ForImageClassification$/);
  if (pictures !== undefined) {
    return {
      example: "vision",
      why: `It names ${pictures}: a classifier of pictures (the kind classifier), trained on its labels.`,
    };
  }
  const hears = HEARS.find((key) => key in settings);
  const sounds =
    named(/ForAudioClassification$/) ??
    (hears !== undefined ? named(/ForSequenceClassification$/) : undefined);
  if (sounds !== undefined) {
    return {
      example: "audio",
      why: `It names ${sounds}${hears !== undefined ? ` and its configuration says ${hears}` : ""}: a classifier of sounds (the kind classifier), trained on its labels.`,
    };
  }
  const answers = named(/ForQuestionAnswering$/);
  if (answers !== undefined) {
    return {
      example: "text",
      why: `It names ${answers}: it answers a question by pointing to the words of a passage (the kind answers).`,
    };
  }
  const texts = named(/For(Sequence|Token)Classification$/);
  if (texts !== undefined) {
    return {
      example: "text",
      why: `It names ${texts}: a classifier of texts or of each word (the kind classifier), trained on its labels (a reranker is one of one label).`,
    };
  }
  const sentence = SENTENCE_FILES.find((name) => files.has(name));
  if (sentence !== undefined) {
    return {
      example: "text",
      why: `It has ${sentence}: an encoder of sentences (the kind embedding), trained on pairs that mean the same.`,
    };
  }
  if ("audio_encoder" in settings && "decoder" in settings) {
    return {
      example: "audio",
      why: "Its configuration names an audio_encoder and a decoder: it writes a sound from a text in the codes of a codec it holds (the kind sound: music, or any sound).",
    };
  }
  const speaks = SPEAKS.find((key) => key in settings);
  if (speaks !== undefined) {
    return {
      example: "audio",
      why: `Its configuration says ${speaks}: it speaks a text (the kind text_to_speech).`,
    };
  }
  if (hears !== undefined || named(/SpeechSeq2Seq|ForCTC|SpeechEncoderDecoder/)) {
    return {
      example: "audio",
      why: "Its configuration reads sound (num_mel_bins, or a class for speech): it writes what is said (the kind speech).",
    };
  }
  const ahead = ["prediction_length", "horizon_length"].find((key) => key in settings);
  if (ahead !== undefined && "context_length" in settings) {
    return {
      example: "tabular",
      why: `Its configuration says context_length and ${ahead}: it reads so many numbers of a series and foretells so many.`,
    };
  }
  // A picture encoder and a text encoder under a class that writes no text match pictures and
  // words (CLIP, SigLIP): the model's own class is the pair itself.
  const pair = named(/(Model|ForImageTextRetrieval)$/);
  const writesText = named(/(ForCausalLM|LMHeadModel|ForConditionalGeneration)$/) !== undefined;
  if ("vision_config" in settings && "text_config" in settings && pair && !writesText) {
    return {
      example: "vision",
      why: `Its configuration names a vision_config and a text_config, and it names ${pair}, which writes no text: it matches pictures and words (the kind matching).`,
    };
  }
  if ("vision_config" in settings && "text_config" in settings) {
    return {
      example: "multimodal",
      why: "Its configuration names a vision_config and a text_config: it reads pictures and text and answers in text.",
    };
  }
  const sees = named(/VisionEncoderDecoder/);
  if (sees !== undefined) {
    return {
      example: "multimodal",
      why: `It names ${sees}: a picture encoder and a text decoder, which read a picture and write text. The multimodal example is nearest; its recipe opens this one by its own class.`,
    };
  }
  if (settings.is_encoder_decoder === true) {
    return {
      example: "text",
      why: "Its configuration says is_encoder_decoder: an encoder reads a text and a decoder writes another (the kind text_to_text: translation, summarizing).",
    };
  }
  const writes = named(/(ForCausalLM|LMHeadModel|ForConditionalGeneration)$/);
  if (writes !== undefined) {
    return {
      example: "text",
      why: `It names ${writes}: it writes text from the text before it (the kind language).`,
    };
  }
  const fills = named(/ForMaskedLM$/);
  if (fills !== undefined) {
    return {
      example: "text",
      why: `It names ${fills}: it fills in a missing word (the kind fill_mask), and learns a text's words by guessing those hidden from it.`,
    };
  }
  const encoder = named(/Model$/);
  if (encoder !== undefined) {
    return {
      example: "text",
      why: `It names ${encoder}: an encoder, whose last layer's mean is a sentence's embedding (the kind embedding).`,
    };
  }
  return {
    example: "robots",
    why:
      classes.length === 0
        ? "It names no class of a library: a network of its own, opened from its configuration with plain PyTorch, as the robots example opens a policy. Open yours with its own library in `open`."
        : `It names ${classes.join(", ")}, which writes no text and reads no sound: open it with its own library in \`open\`, as the robots example opens a plain network.`,
  };
}
