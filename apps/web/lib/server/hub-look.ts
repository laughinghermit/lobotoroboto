// A look at a model on the Hugging Face Hub, by the app itself.
//
// Before any job runs, somebody has to say what a model is: its exact revision, its
// files, its size, its license. On a laptop the engine says it. In the cloud no engine
// runs before a model is chosen, so the app asks the Hub, with Hugging Face's own
// library, and says the same things in the same words (engine/.../hub.py and
// families.py; a test reads both and holds the two together).
//
// Whether a model can really be opened stays the engine's to decide: it judges again,
// from the model's own files, when it checks them. And nothing of a model is fetched
// here. Only what the Hub says about it is read: with the person's own token where there
// is one, so that a gated model whose makers let them in, and a private model of theirs,
// are seen as their sign-in sees them; with nobody's where their sign-in has run out, and
// then only what everyone can see.
//
// A model's name, its license and what its configuration names are text from outside.

import {
  datasetInfo,
  downloadFile,
  fileExists,
  HubApiError,
  listCommits,
  listFiles,
  modelInfo,
  parseSafetensorsMetadata,
} from "@huggingface/hub";
import {
  type Access,
  type DataLooked,
  LOG_FOLDER,
  type Look,
  look,
  MOST_ENTRIES,
  MOST_ENTRY_BYTES,
} from "@lobotoroboto/tools";
import { ConvexError } from "convex/values";
import { EngineRefused } from "./engine";
import KINDS from "./library-kinds.json";

/** The only files of a model that are ever read. The weights are `model.safetensors`, or its parts. */
export const SMALL = [
  "config.json",
  "generation_config.json",
  "tokenizer.json",
  "tokenizer_config.json",
  "special_tokens_map.json",
  "chat_template.jinja",
  // Where a model that also reads images keeps its processor's chat format.
  "chat_template.json",
  "model.safetensors.index.json",
  // A model that also reads images keeps how it reads them here. The engine reads none.
  "preprocessor_config.json",
  "processor_config.json",
  "video_preprocessor_config.json",
  // The words of a tokenizer kept the older way, as BERT's and Whisper's are: a recipe reads them.
  "vocab.json",
  "vocab.txt",
  "merges.txt",
  "added_tokens.json",
  "normalizer.json",
  // A SentencePiece tokenizer's words, as T5's, Llama's first and SpeechT5's are kept, and as
  // XLM-RoBERTa's, NLLB's and mBART's, DeBERTa's and Marian's (one for each language).
  "spiece.model",
  "tokenizer.model",
  "spm_char.model",
  "sentencepiece.bpe.model",
  "spm.model",
  "source.spm",
  "target.spm",
];
/** The weights, named as the library names them or as Qwen 3.5's own repositories do. */
export const WEIGHTS =
  /^(?:model(-\d{5,6}-of-\d{5,6})?\.safetensors|model\.safetensors-\d{5,6}-of-\d{5,6}\.safetensors)$/;
/**
 * A model's own code: a file of Python at the top of its repository (`CODE` in hub.py).
 * Read only for a model that only its own code opens.
 */
export const CODE = /^(?:[A-Za-z0-9_][A-Za-z0-9_.-]*\.py)$/;
/**
 * A file of weights a model's index names, at the top of its repository, whatever it is
 * called (`INDEXED` in hub.py), as Apertus 1.5's are.
 */
export const INDEXED = /^(?:[A-Za-z0-9_][A-Za-z0-9_.-]*\.safetensors)$/;
/** A model's index: which file holds each of its tensors. */
const INDEX = "model.safetensors.index.json";
/** The largest index that is read: a model of a trillion parameters has one of a few MB. */
const LARGEST_INDEX = 50 * 1024 * 1024;
/** A file's hash as the Hub records it. */
const SHA256 = /^[0-9a-f]{64}$/;
/** What a model's configuration names when it reads more than text, as the engine reads it. */
export const MORE_THAN_TEXT = ["vision_config", "audio_config", "speech_config", "text_config"];
/** What a whole model's configuration names beside its language model (`OTHER_PARTS` in whole.py). */
export const OTHER_PARTS = ["vision_config", "audio_config", "speech_config"];

/**
 * What is said where a person's sign-in sees no repository of a name: a private one of
 * theirs is read with the sign-in itself, but a sign-in made before that was asked for
 * (2026-11-28) holds no such permission until the person signs in again (auth.ts,
 * `scopeOnSignIn`).
 */
export const PRIVATE_AGAIN =
  "If it is a private one of yours, sign out in Settings in the window and sign in again: " +
  "a sign-in from before LobotoRoboto read private models cannot see it.";

/**
 * Of the ways of storing quantized that are not opened, what is said of one that no
 * published library reads yet (`AWAITED` in quantized.py). Checked on 2026-11-29.
 */
export const AWAITED: Readonly<Record<string, string>> = {
  modelopt:
    " No published library reads it yet: transformers 5.24.1, its newest release, does " +
    "not know modelopt, and nvidia-modelopt 0.48.0 opens only a model it saved itself. " +
    "It opens once a transformers release reads it.",
};

// An image model (text to image) is a pipeline of parts, each in a folder of its own, with
// `model_index.json` at the top naming each part's library and class (image/pipeline.py).
export const PIPELINE_INDEX = "model_index.json";
/** The slots diffusers gives the part that removes noise, which LoRA sits on. */
export const DENOISERS = ["unet", "transformer"];
/** A part's files that are read: its settings, its tokenizer's files. */
export const PART_SETTINGS = [
  "config.json",
  "scheduler_config.json",
  "preprocessor_config.json",
  "generation_config.json",
  "tokenizer_config.json",
  "special_tokens_map.json",
  "added_tokens.json",
  "tokenizer.json",
  "vocab.json",
  "vocab.txt",
  "merges.txt",
  "spiece.model",
  "tokenizer.model",
];
/** A part's weights, whole or in parts, never another variant of them (`.fp16`). */
export const PART_WEIGHTS =
  /^(?:(diffusion_pytorch_model|model)(-\d{5}-of-\d{5})?\.safetensors|(diffusion_pytorch_model|model)\.safetensors\.index\.json)$/;
/**
 * A part's weights in another copy only, of one variant (`.fp16`): read where the part has no
 * plain copy (`_VARIANT` in image/pipeline.py).
 */
export const PART_VARIANT =
  /^(?:(?:diffusion_pytorch_model|model)\.([a-z0-9_]+)(?:-\d{5}-of-\d{5})?\.safetensors|(?:diffusion_pytorch_model|model)\.safetensors\.index\.([a-z0-9_]+)\.json)$/;
const OTHER_WEIGHTS = [".bin", ".ckpt", ".pt", ".pth", ".msgpack", ".h5", ".onnx", ".safetensors"];
const LIBRARY = /^[a-z][a-z0-9_]*$/;
const LARGEST_PIPELINE_INDEX = 1_000_000;

/** What is said of an image model, in the engine's own words (hub.py, image/pipeline.py). */
export const SAID_OF_IMAGES = {
  notInSafetensors: (part: string) =>
    `This image model's ${part} is not in safetensors, so it is not opened.`,
  ownCode: (part: string) =>
    `This image model names code of its own for its ${part}, and its ${part} folder holds no ` +
    "file of that code, so diffusers cannot open it from its files.",
  noDenoiser:
    "This image model has no denoiser where diffusers keeps one (unet or transformer), so " +
    "LoRA has nowhere to sit.",
  unreadable: `This image model's ${PIPELINE_INDEX} cannot be read.`,
  noPipeline: `This image model's ${PIPELINE_INDEX} names no pipeline.`,
  notTrained:
    "LobotoRoboto trains image and video models that make a picture or a clip from words in " +
    "an autoencoder's latents: a denoiser, an autoencoder, a text encoder and a scheduler of " +
    "the noise. This one is not built that way, so it is not opened.",
  twoVariants: (kinds: string) =>
    `This image model keeps some parts' weights only in copies of different kinds (${kinds}), ` +
    "and diffusers opens a model from one kind of copy: it is not opened.",
  notAFolder: `This image model's ${PIPELINE_INDEX} names a part that is not a plain folder.`,
};

/**
 * The parts `model_index.json` names, each a slot (its folder): read as plain data, as the
 * engine reads it (`read_index`). A sentence where it cannot be opened.
 */
export function partsOf(
  said: unknown,
): { kind: string; parts: string[]; code: string[]; notTrained: string | null } | { why: string } {
  if (typeof said !== "object" || said === null || Array.isArray(said)) {
    return { why: SAID_OF_IMAGES.unreadable };
  }
  const named = said as Record<string, unknown>;
  const parts: string[] = [];
  // The files of the model's own code that open it, as diffusers reads them: a part's whose
  // library is neither diffusers nor transformers, in its folder, and the pipeline's own file
  // where its index names one (`Pipeline.own_code` in pipeline.py).
  const code: string[] = [];
  let kind = named._class_name;
  if (Array.isArray(kind) && kind.length === 2) {
    const [file, cls] = kind;
    if (typeof file !== "string" || typeof cls !== "string" || !LIBRARY.test(file)) {
      return { why: SAID_OF_IMAGES.noPipeline };
    }
    code.push(`${file}.py`);
    kind = cls;
  }
  for (const [slot, value] of Object.entries(named)) {
    if (slot.startsWith("_") || !Array.isArray(value)) continue;
    if (value.length !== 2 || value[0] === null || value[1] === null) continue;
    const [library, cls] = value;
    if (typeof library !== "string" || typeof cls !== "string" || !LIBRARY.test(library)) {
      return { why: SAID_OF_IMAGES.ownCode(slot) };
    }
    if (slot.includes("/") || slot.startsWith(".")) return { why: SAID_OF_IMAGES.notAFolder };
    parts.push(slot);
    if (library !== "diffusers" && library !== "transformers") code.push(`${slot}/${library}.py`);
  }
  if (typeof kind !== "string" || parts.length === 0) return { why: SAID_OF_IMAGES.noPipeline };
  if (!parts.some((part) => DENOISERS.includes(part))) return { why: SAID_OF_IMAGES.noDenoiser };
  // Whether it is built as a model that is trained, from its index alone (`not_trained` in
  // pipeline.py): how its pipeline prepares a step is judged once it is open.
  const trained = ["vae", "text_encoder", "scheduler"].every((part) => parts.includes(part));
  return { kind, parts, code, notTrained: trained ? null : SAID_OF_IMAGES.notTrained };
}

/**
 * Of everything an image model's repository holds, the files that are read: its index, and
 * for each part its settings and its safetensors weights (`wanted` in image/pipeline.py).
 */
export function wantedOfImageModel(
  listing: Look["files"],
  parts: string[],
  code: string[] = [],
): Look["files"] | { why: string } {
  const chosen = listing.filter((file) => file.path === PIPELINE_INDEX);
  const kinds = new Set<string>();
  for (const part of parts) {
    const inside = listing.filter((file) => file.path.startsWith(`${part}/`));
    const name = (file: Look["files"][number]) => file.path.slice(part.length + 1);
    let weights = inside.filter((file) => PART_WEIGHTS.test(name(file)));
    if (!weights.some((file) => file.path.endsWith(".safetensors"))) {
      // No plain copy: the one variant it keeps in safetensors, where it keeps one.
      const copies = inside.filter((file) => PART_VARIANT.test(name(file)));
      const found = new Set(
        copies.map((file) => {
          const match = PART_VARIANT.exec(name(file));
          return match?.[1] ?? match?.[2] ?? "";
        }),
      );
      if (found.size === 1) {
        for (const kind of found) kinds.add(kind);
        weights = copies;
      }
    }
    const settings = inside.filter((file) => PART_SETTINGS.includes(name(file)));
    const other = inside.some(
      (file) => !name(file).includes("/") && OTHER_WEIGHTS.some((end) => name(file).endsWith(end)),
    );
    if (other && !weights.some((file) => file.path.endsWith(".safetensors"))) {
      return { why: SAID_OF_IMAGES.notInSafetensors(part) };
    }
    // A part of the model's own code: its file, in its folder.
    const own = inside.filter((file) => code.includes(file.path));
    chosen.push(
      ...[...settings, ...weights, ...own].sort((a, b) =>
        a.path < b.path ? -1 : a.path > b.path ? 1 : 0,
      ),
    );
  }
  chosen.push(...listing.filter((file) => !file.path.includes("/") && code.includes(file.path)));
  if (kinds.size > 1) return { why: SAID_OF_IMAGES.twoVariants([...kinds].sort().join(", ")) };
  return chosen;
}

/** What is said of a model that cannot be opened, in the engine's own words. */
export const SAID = {
  /** The engine's own words, where it is one computer's own and opens public models only. */
  gated:
    "Gated and private models are opened only where the engine runs in your own Hugging Face account.",
  /** A gated model whose makers have not let this person in. */
  notLetIn: "This model is gated. Ask for access on its page on Hugging Face, then get it here.",
  /** A gated model, looked at with nobody's token: whether the person is let in is not known. */
  gatedSignIn:
    "This model is gated. Your sign-in with Hugging Face has run out: sign in again in the " +
    "window, then get it here.",
  /** Nothing of that name that this person's sign-in may read. */
  notFoundForYou: (repo: string) =>
    `No model named ${repo} was found on Hugging Face that your sign-in may read. ${PRIVATE_AGAIN}`,
  noSafetensors:
    "This model has no weights in safetensors at the top of its repository, where the library " +
    "reads them, so it is not opened.",
  /** Weights with no configuration beside them, as a single file is (`NO_CONFIGURATION`). */
  noConfiguration:
    "This repository holds weights with no configuration beside them (no config.json, nor " +
    "an image model's model_index.json), as a single file made for ComfyUI or A1111 is: the " +
    "library opens a model from its configuration, so it is not opened.",
  notFound: (repo: string) => `No public model named ${repo} was found on Hugging Face.`,
  noAnswer: (repo: string) => `Hugging Face did not answer for ${repo}. Try again later.`,
  noRevision: (repo: string) => `Hugging Face did not name a revision for ${repo}.`,
  /** What is said of a model that also reads images or sound, whose language model is opened alone. */
  languageModelOnly:
    "This model also reads images or sound. LobotoRoboto works on its language model alone " +
    "and leaves the rest of it exactly as it is.",
  noKind: "This model's configuration does not say what kind of model it is.",
  quantized: (method: string) =>
    `This model's weights are stored quantized (${method}). LobotoRoboto changes weights ` +
    "stored as bf16, f16 or f32, or quantized as fp8, mxfp4 or compressed-tensors (packed): " +
    "a copy of the model in one of those can be opened." +
    (AWAITED[method] ?? ""),
  compressedFormat: (format: string) =>
    `This model's weights are stored as compressed-tensors in the format ${format}. ` +
    "LobotoRoboto opens compressed-tensors packed in whole numbers (pack-quantized) only.",
  expertsAs: (experts: string) =>
    `This model's experts are stored quantized as ${experts} inside fp8. LobotoRoboto opens ` +
    "experts stored as fp8, or packed in four bits (fp4).",
  fp8Kind: (kind: string) =>
    `This model's weights are stored as fp8 of the kind ${kind}. LobotoRoboto opens fp8 ` +
    "weights of the kind e4m3 only.",
  notOnlyText: (kind: string) =>
    `This model (${kind}) is not one that only writes text: it reads more than text or is ` +
    "built in two halves. LobotoRoboto opens language models that write text.",
};

/**
 * The kind of the language model inside a whole model, where its configuration holds one
 * told apart (`text_config`, with a kind) beside what reads images or sound: nothing
 * otherwise (`text_kind` in whole.py).
 */
export function textKind(config: Record<string, unknown>): string | null {
  const text = config.text_config;
  if (typeof text !== "object" || text === null || Array.isArray(text)) return null;
  if (!OTHER_PARTS.some((key) => key in config)) return null;
  const kind = (text as Record<string, unknown>).model_type;
  return typeof kind === "string" && kind !== "" ? kind : null;
}

/** The ways of storing quantized that the engine opens (`OPENED` in quantized.py). */
export const QUANTIZED_OPENED = ["fp8", "mxfp4", "compressed-tensors"];
/**
 * Of those, the ways a change is not stored back into: such a model is fine-tuned on its
 * weights stored plainly only (`NOT_STORED_BACK` in quantized.py).
 */
export const QUANTIZED_NOT_STORED_BACK = ["mxfp4", "compressed-tensors"];

/**
 * Whether a whole model's configuration writes its language model's at the top, with no
 * text configuration of its own, as Qwen2-VL's and Qwen2.5-VL's files do: its layers and
 * width said there beside what reads images (`flat` in whole.py). Which kind its language
 * model is, only the library can say: the engine reads it so.
 */
export function isFlat(config: Record<string, unknown>): boolean {
  return (
    !("text_config" in config) &&
    OTHER_PARTS.some((key) => key in config) &&
    config.is_encoder_decoder !== true &&
    ["num_hidden_layers", "hidden_size"].every((key) => key in config)
  );
}

/**
 * How a model's configuration says its weights are stored quantized, with what it says of
 * it, or nothing (`method_of` in quantized.py).
 */
function quantization(
  config: Record<string, unknown>,
): { method: string; said: Record<string, unknown> } | null {
  const text = config.text_config;
  for (const said of [config, typeof text === "object" && text !== null ? text : {}]) {
    const found = (said as Record<string, unknown>).quantization_config;
    if (typeof found === "object" && found !== null && !Array.isArray(found)) {
      const method = (found as Record<string, unknown>).quant_method;
      return {
        method: typeof method === "string" && method !== "" ? method : "a quantization",
        said: found as Record<string, unknown>,
      };
    }
  }
  return null;
}

/**
 * Why a model stored quantized is not opened, or nothing where it is: one stored as fp8 is
 * (`refuse_what_is_not_opened` in quantized.py).
 */
function quantizedWhy(config: Record<string, unknown>): string | null {
  const found = quantization(config);
  if (found === null) return null;
  if (!QUANTIZED_OPENED.includes(found.method)) return SAID.quantized(found.method);
  if (found.method === "compressed-tensors" && found.said.format !== "pack-quantized") {
    return SAID.compressedFormat(String(found.said.format ?? "none"));
  }
  if (QUANTIZED_NOT_STORED_BACK.includes(found.method)) return null;
  const experts = String(found.said.expert_dtype ?? config.expert_dtype ?? "fp8");
  if (experts !== "fp8" && experts !== "fp4") return SAID.expertsAs(experts);
  const kind = found.said.fmt ?? "e4m3";
  if (kind !== "e4m3") return SAID.fp8Kind(String(kind));
  return null;
}

/**
 * The family a model belongs to, or the sentence that says why it is not opened: what can
 * be told from its configuration alone. Whether the standard library has a class that
 * writes text for its kind is the engine's to say, which judges again when it checks the
 * files: where that is all that is left, nothing is said against the model here.
 */
export function familyOf(
  config: Record<string, unknown> | null,
): { family: string | null; alone?: true } | { why: string } {
  if (config === null) return { family: null };
  const quantized = quantizedWhy(config);
  if (quantized !== null) return { why: quantized };
  const kind = config.model_type;
  if (typeof kind !== "string" || kind === "") return { why: SAID.noKind };
  // A model that also reads images or sound: its language model is opened alone where the
  // library has a class that writes text for it, which only the engine can say.
  const inside = textKind(config);
  if (config.is_encoder_decoder !== true && inside !== null) {
    return { family: inside, alone: true };
  }
  if (isFlat(config)) return { family: kind, alone: true };
  if (readsWhole(config)) return { family: kind, alone: true };
  // Any other model (built in two halves, or reading more than text) is its own kind: a
  // recipe trains it (`any_kind` in hub.py).
  return { family: kind };
}

/**
 * Whether only a model's own code opens it: its configuration names code of its own
 * (`auto_map`), and the standard library has no class of its own that opens it, judged as
 * the engine judges it (`needs_own_code` in families.py), from the library's own tables
 * (library-kinds.json, held equal to the pinned library's by the engine's tests).
 */
export function needsOwnCode(config: Record<string, unknown> | null): boolean {
  if (config === null || !("auto_map" in config)) return false;
  if (quantizedWhy(config) !== null) return false;
  const kind = config.model_type;
  if (typeof kind !== "string" || kind === "") return false;
  const inside = textKind(config);
  const causal = KINDS.causal as Record<string, string>;
  if (config.is_encoder_decoder !== true && inside !== null) {
    const writes =
      inside in causal ||
      (KINDS.image_text_to_text.includes(kind) && KINDS.base.includes(inside)) ||
      // Where the library writes text with the whole model, it is opened whole.
      readsWhole(config);
    return !writes;
  }
  if (config.is_encoder_decoder === true || MORE_THAN_TEXT.some((key) => key in config)) {
    return false;
  }
  const known = causal[kind];
  if (known === undefined) return true;
  const named = config.architectures;
  return Array.isArray(named) && named.length > 0 && !named.includes(known);
}

/**
 * Whether a model that also reads images is opened whole and fine-tuned on text, where its
 * language model's configuration is held apart but names no kind of its own (`reads_whole`
 * and `opened_whole` in whole.py): the library writes text with the whole model.
 */
export function readsWhole(config: Record<string, unknown>): boolean {
  const kind = config.model_type;
  const text = config.text_config;
  return (
    typeof kind === "string" &&
    KINDS.image_text_to_text.includes(kind) &&
    config.is_encoder_decoder !== true &&
    typeof text === "object" &&
    text !== null &&
    !Array.isArray(text) &&
    "num_hidden_layers" in text
  );
}

/** Who may read a model, as the Hub says it. A private model is its owner's, gated or not. */
export function accessOnTheHub(info: { private?: boolean; gated?: unknown }): Access {
  if (info.private === true) return "private";
  // Where the Hub does not say, it is taken to be gated: the safer of the two.
  return info.gated === false ? "public" : "gated";
}

/** The longest configuration file that is read for its layers: they are small. */
const LONGEST_CONFIG = 1_000_000;

/**
 * How many layers a model's configuration says it has, as the engine reads it
 * (`layers_of` in families.py): `num_hidden_layers`, or `n_layer` where the file is
 * written the older way. A whole number above nothing, or nothing: it is never guessed.
 */
export function layersOf(config: Record<string, unknown>): number | null {
  for (const key of ["num_hidden_layers", "n_layer"]) {
    const count = config[key];
    if (typeof count === "number" && Number.isSafeInteger(count) && count > 0) return count;
  }
  // A model that also reads images says it of its language model, which is what is opened.
  const inside = config.text_config;
  if (OTHER_PARTS.some((key) => key in config) && typeof inside === "object" && inside !== null) {
    return layersOf(inside as Record<string, unknown>);
  }
  return null;
}

/**
 * A model's small configuration file at the revision that was named: what the Hub's own
 * summary of a model leaves out (its layers, and the language model of one that also reads
 * images). Nothing where the file cannot be read: a model is not turned away for that, and
 * the window then draws no strip.
 */
async function configOnTheHub(
  repo: string,
  revision: string,
  size: number,
  token: string | null,
): Promise<Record<string, unknown> | null> {
  if (size > LONGEST_CONFIG) return null;
  try {
    const file = await downloadFile({
      repo: { type: "model", name: repo },
      path: "config.json",
      revision,
      ...(token === null ? {} : { accessToken: token }),
    });
    const config: unknown = file ? JSON.parse(await file.text()) : null;
    return typeof config === "object" && config !== null && !Array.isArray(config)
      ? (config as Record<string, unknown>)
      : null;
  } catch {
    // The token is never said: not in a sentence, and not in an error.
    return null;
  }
}

/**
 * The files of weights a model's index names, read as plain data: nothing where it
 * cannot be read (`indexed_in` in hub.py). Only its names are kept.
 */
async function indexOnTheHub(
  repo: string,
  revision: string,
  size: number,
  token: string | null,
): Promise<Set<string>> {
  if (size > LARGEST_INDEX) return new Set();
  try {
    const file = await downloadFile({
      repo: { type: "model", name: repo },
      path: INDEX,
      revision,
      ...(token === null ? {} : { accessToken: token }),
    });
    const said: unknown = file ? JSON.parse(await file.text()) : null;
    const map =
      typeof said === "object" && said !== null
        ? (said as { weight_map?: unknown }).weight_map
        : null;
    if (typeof map !== "object" || map === null) return new Set();
    return new Set(Object.values(map as Record<string, unknown>).map(String));
  } catch {
    // The token is never said: not in a sentence, and not in an error.
    return new Set();
  }
}

/**
 * Whether the person's own token is let into a gated model: whether its makers granted
 * them access. The Hub says it by answering a request for one of its files: as it is, or
 * with a refusal (401 or 403). Only the answer's status is read: nothing is fetched.
 */
async function letIn(repo: string, revision: string, token: string): Promise<boolean> {
  try {
    await fileExists({
      repo: { type: "model", name: repo },
      path: "config.json",
      revision,
      accessToken: token,
    });
    return true;
  } catch (error) {
    if (error instanceof HubApiError && (error.statusCode === 401 || error.statusCode === 403)) {
      return false;
    }
    throw error;
  }
}

/**
 * Looks at a model on the Hub: its exact revision, its files, its license, who may read
 * it, and whether it can be opened. With `token`, the person's own, as their sign-in sees
 * it; without, as everyone does. Throws `EngineRefused` where there is no such model to
 * look at. The token is never said: not in a sentence, and not in an error.
 */
export async function lookOnTheHub(repo: string, token: string | null = null): Promise<Look> {
  const asWho = token === null ? {} : { accessToken: token };
  let info: Awaited<ReturnType<typeof asked>>;
  const files: Look["files"] = [];
  // Its code files, read only where only its own code opens it.
  const code: Look["files"] = [];
  // Files of weights named otherwise, read only where its index names them.
  const named: Look["files"] = [];
  let granted = true;
  // To whoever was not let into a gated model, the Hub shows a file's hash as stars.
  let hidden = false;
  // An image model: its index, at the top of its repository.
  let pipeline: Look["files"][number] | null = null;
  // Whether it holds any file of weights in safetensors at its top, of whatever name.
  let loose = false;
  // The files and folders at the top of its repository, for its raw facts.
  const top: { path: string; size: number }[] = [];
  const folders: string[] = [];
  try {
    info = await asked(repo, token);
    if (typeof info.sha !== "string") throw new EngineRefused(SAID.noRevision(repo));
    // The few files that matter all lie at the top of a model's repository.
    for await (const entry of listFiles({
      repo: { type: "model", name: repo },
      revision: info.sha,
      ...asWho,
    })) {
      if (entry.type === "directory") folders.push(entry.path);
      if (entry.type !== "file") continue;
      top.push({ path: entry.path, size: entry.lfs?.size ?? entry.size });
      if (entry.path.endsWith(".safetensors")) loose = true;
      if (entry.path === PIPELINE_INDEX) {
        pipeline = { path: entry.path, size: entry.size, sha256: null, blob: entry.oid ?? "" };
      }
      const isCode = CODE.test(entry.path);
      const isNamed = !WEIGHTS.test(entry.path) && INDEXED.test(entry.path);
      if (!SMALL.includes(entry.path) && !WEIGHTS.test(entry.path) && !isCode && !isNamed) {
        continue;
      }
      const hash = entry.lfs?.oid ?? null;
      if (hash !== null && !SHA256.test(hash)) hidden = true;
      (isCode ? code : isNamed ? named : files).push({
        path: entry.path,
        size: entry.lfs?.size ?? entry.size,
        // The Hub records a sha256 for large files only, and git's own name for every file.
        sha256: hash !== null && SHA256.test(hash) ? hash : null,
        blob: entry.oid ?? "",
      });
    }
    if (token !== null && accessOnTheHub(info) === "gated") {
      granted = await letIn(repo, info.sha, token);
    }
    const index = files.find((file) => file.path === INDEX);
    if (named.length > 0 && index !== undefined && granted && !hidden) {
      const indexed = await indexOnTheHub(repo, info.sha, index.size, token);
      files.push(...named.filter((file) => indexed.has(file.path)));
    }
  } catch (error) {
    if (error instanceof EngineRefused) throw error;
    if (error instanceof HubApiError && error.statusCode === 403) {
      throw new EngineRefused(token === null ? SAID.gatedSignIn : SAID.notLetIn);
    }
    if (error instanceof HubApiError && (error.statusCode === 401 || error.statusCode === 404)) {
      throw new EngineRefused(token === null ? SAID.notFound(repo) : SAID.notFoundForYou(repo));
    }
    throw new EngineRefused(SAID.noAnswer(repo));
  }

  const access = accessOnTheHub(info);
  const gated = info.gated !== false;
  if (pipeline !== null) {
    return await lookAtAnImageModel(repo, info, token, {
      index: pipeline,
      access,
      gated,
      refused:
        gated && token === null
          ? SAID.gatedSignIn
          : (gated && !granted) || hidden
            ? SAID.notLetIn
            : null,
    });
  }
  const config = (info.config ?? null) as Record<string, unknown> | null;
  let family: string | null = null;
  let alone = false;
  let whyNot: string | null = null;
  // Without the person's token, whether they are let into a gated model is not known.
  if (gated && token === null) whyNot = SAID.gatedSignIn;
  else if ((gated && !granted) || hidden) whyNot = SAID.notLetIn;
  else if (loose && !files.some((file) => file.path === "config.json")) {
    whyNot = SAID.noConfiguration;
  } else if (!files.some((file) => file.path.endsWith(".safetensors"))) {
    whyNot = SAID.noSafetensors;
  } else {
    const judged = familyOf(config);
    if ("family" in judged) {
      family = judged.family;
      alone = judged.alone === true;
    } else whyNot = judged.why;
  }
  const configuration = files.find((file) => file.path === "config.json");
  const written =
    family !== null && configuration !== undefined
      ? await configOnTheHub(repo, info.sha, configuration.size, token)
      : null;
  // The Hub's summary does not hold the whole file: where the file names a language model
  // apart from what reads images or sound, that is the one that is opened, as the engine does.
  const inside = written === null ? null : textKind(written);
  if (inside !== null && written?.is_encoder_decoder !== true) {
    family = inside;
    alone = true;
  }
  if (written !== null && isFlat(written)) alone = true;
  // A model only its own code opens: its own code opens it whole, and its code files are
  // read with it.
  const judged = written ?? config;
  const ownCode = whyNot === null && needsOwnCode(judged);
  if (ownCode) {
    const kind = judged?.model_type;
    if (typeof kind === "string") family = kind;
    alone = false;
    files.push(...code);
  }
  const layers = written === null ? null : layersOf(written);
  const license = (info.cardData as { license?: unknown } | undefined)?.license;
  const total = (info.safetensors as { total?: unknown } | undefined)?.total;
  // Its configuration as it is, for its raw facts, where the person may read it.
  const shut = whyNot === SAID.gatedSignIn || whyNot === SAID.notLetIn;
  const settings =
    shut || configuration === undefined
      ? null
      : (written ?? (await configOnTheHub(repo, info.sha, configuration.size, token)));
  // In the plain order of their names, which is the same on every computer.
  files.sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));
  return look.parse({
    repo,
    revision: info.sha,
    license: typeof license === "string" ? license : null,
    gated,
    files,
    size: files.reduce((sum, file) => sum + file.size, 0),
    parameters: typeof total === "number" ? total : null,
    family,
    why_not: whyNot,
    access,
    layers,
    ...(alone ? { language_model_only: SAID.languageModelOnly } : {}),
    ...(ownCode ? { runs_own_code: true as const } : {}),
    facts: factsOf(settings === null ? null : "config.json", settings, info, top, folders),
  });
}

/** The most files and folders at the top of a repository that a look names (hub.py's own). */
const MOST_TOP = 200;
/** The largest configuration a look hands on as it is (`LARGEST_SETTINGS` in hub.py). */
const LARGEST_SETTINGS = 200_000;

/**
 * A model's raw facts, as the engine's look reads them (hub.py, `facts_of`): its configuration
 * as it is, its parameters in each number format as the Hub counts them, and the files and
 * folders at the top of its repository.
 */
function factsOf(
  configuration: "config.json" | "model_index.json" | null,
  settings: Record<string, unknown> | null,
  info: { safetensors?: unknown },
  top: { path: string; size: number }[],
  folders: string[],
): Look["facts"] {
  const counted = (info.safetensors as { parameters?: unknown } | undefined)?.parameters;
  const formats = Object.fromEntries(
    Object.entries(typeof counted === "object" && counted !== null ? counted : {}).filter(
      (entry): entry is [string, number] => Number.isSafeInteger(entry[1]) && entry[1] >= 0,
    ),
  );
  const fits = settings !== null && JSON.stringify(settings).length <= LARGEST_SETTINGS;
  const byPath = (a: { path: string }, b: { path: string }) =>
    a.path < b.path ? -1 : a.path > b.path ? 1 : 0;
  return {
    configuration,
    settings: fits ? settings : null,
    formats,
    repository: [...top]
      .sort(byPath)
      .slice(0, MOST_TOP)
      .map((file) => ({ path: file.path, size: file.size })),
    folders: [...new Set(folders)].sort().slice(0, MOST_TOP),
  };
}

/**
 * What is known of an image model before its weights are fetched: its `model_index.json`
 * is read, a small file, and each part's files are listed in its folder.
 */
async function lookAtAnImageModel(
  repo: string,
  info: Awaited<ReturnType<typeof asked>>,
  token: string | null,
  seen: { index: Look["files"][number]; access: Access; gated: boolean; refused: string | null },
): Promise<Look> {
  const revision = info.sha as string;
  const asWho = token === null ? {} : { accessToken: token };
  let whyNot = seen.refused;
  let files: Look["files"] = [];
  let family: string | null = null;
  // Its index as it is, and its whole listing, for its raw facts.
  let index: Record<string, unknown> | null = null;
  const listing: Look["files"] = [];
  // Every part's parameters and its denoiser's, from their files' headers.
  let counted: { every: number; denoiser: number } | null = null;
  if (whyNot === null) {
    let said: unknown = null;
    try {
      if (seen.index.size <= LARGEST_PIPELINE_INDEX) {
        const file = await downloadFile({
          repo: { type: "model", name: repo },
          path: PIPELINE_INDEX,
          revision,
          ...asWho,
        });
        said = file ? JSON.parse(await file.text()) : null;
      }
    } catch {
      // The token is never said: not in a sentence, and not in an error.
      said = null;
    }
    index = typeof said === "object" && said !== null ? (said as Record<string, unknown>) : null;
    const parts = partsOf(said);
    if ("why" in parts) whyNot = parts.why;
    else {
      try {
        for await (const entry of listFiles({
          repo: { type: "model", name: repo },
          revision,
          recursive: true,
          ...asWho,
        })) {
          if (entry.type !== "file") continue;
          const hash = entry.lfs?.oid ?? null;
          listing.push({
            path: entry.path,
            size: entry.lfs?.size ?? entry.size,
            sha256: hash !== null && SHA256.test(hash) ? hash : null,
            blob: entry.oid ?? "",
          });
        }
      } catch {
        throw new EngineRefused(SAID.noAnswer(repo));
      }
      const wanted = wantedOfImageModel(listing, parts.parts, parts.code);
      if ("why" in wanted) whyNot = wanted.why;
      else {
        files = wanted;
        family = parts.kind;
        whyNot = parts.notTrained;
        const denoiser = parts.parts.find((part) => DENOISERS.includes(part));
        counted =
          denoiser === undefined
            ? null
            : await partsCounted(repo, revision, files, denoiser, token);
      }
    }
  }
  const license = (info.cardData as { license?: unknown } | undefined)?.license;
  const total = (info.safetensors as { total?: unknown } | undefined)?.total;
  files.sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));
  return look.parse({
    repo,
    revision,
    license: typeof license === "string" ? license : null,
    gated: seen.gated,
    files,
    size: files.reduce((sum, file) => sum + file.size, 0),
    parameters: counted?.every ?? (typeof total === "number" ? total : null),
    family,
    why_not: whyNot,
    access: seen.access,
    layers: null,
    kind: "image",
    ...(counted ? { denoiser_parameters: counted.denoiser } : {}),
    // Where only its own code opens it, that code is among its files, run as published.
    ...(files.some((file) => file.path.endsWith(".py")) ? { runs_own_code: true as const } : {}),
    facts: factsOf(
      index === null ? null : "model_index.json",
      index,
      info,
      listing.filter((file) => !file.path.includes("/")),
      listing.flatMap((file) => (file.path.includes("/") ? [file.path.split("/")[0] ?? ""] : [])),
    ),
  });
}

/**
 * How many parameters a pipeline's parts hold together, and how many of them its denoiser's
 * (the files in its folder), from each of its files of weights' header alone: a range of its
 * first bytes, as the Hub allows, never its weights (`parts_counted` in hub.py). The Hub's own
 * count of a pipeline is its denoiser's alone. Nothing where a header could not be read.
 */
export async function partsCounted(
  repo: string,
  revision: string,
  files: { path: string }[],
  denoiser: string,
  token: string | null,
): Promise<{ every: number; denoiser: number } | null> {
  let every = 0;
  let there = 0;
  for (const file of files) {
    if (!file.path.endsWith(".safetensors")) continue;
    try {
      const said = await parseSafetensorsMetadata({
        repo: { type: "model", name: repo },
        path: file.path,
        revision,
        computeParametersCount: true,
        ...(token === null ? {} : { accessToken: token }),
      });
      const count = Object.values(said.parameterCount).reduce((sum, each) => sum + (each ?? 0), 0);
      every += count;
      if (file.path.startsWith(`${denoiser}/`)) there += count;
    } catch {
      // The token is never said: not in a sentence, and not in an error.
      return null;
    }
  }
  return there > 0 ? { every, denoiser: there } : null;
}

function asked(repo: string, token: string | null) {
  return modelInfo({
    name: repo,
    additionalFields: ["sha", "config", "cardData", "safetensors", "tags"],
    ...(token === null ? {} : { accessToken: token }),
  });
}

/**
 * The repository a pull request is to be opened on, as the person's own sign-in sees it:
 * whether it is public, so that the yes says who can read what goes. Nothing is fetched of
 * it. Refused in a sentence where the person's sign-in sees no model repository of that name.
 */
export async function pullRequestTarget(repo: string, token: string): Promise<{ public: boolean }> {
  try {
    const info = await modelInfo({ name: repo, accessToken: token });
    return { public: info.private !== true };
  } catch (error) {
    if (error instanceof HubApiError && [401, 403, 404].includes(error.statusCode)) {
      throw new ConvexError(
        `No model repository named ${repo} was found on Hugging Face that your sign-in may see. ` +
          PRIVATE_AGAIN,
      );
    }
    throw error;
  }
}

/**
 * The paths of the repository's own log at one revision: the files of its folder
 * (`lobotoroboto-log/`), read with the person's own sign-in where the engine runs in their
 * account. None where that revision holds none. Only the folder's own files are listed, and
 * at most so many.
 */
export async function logPathsOnTheHub(
  repo: string,
  revision: string,
  token: string | null,
): Promise<{ path: string; size: number }[]> {
  const found: { path: string; size: number }[] = [];
  try {
    for await (const entry of listFiles({
      repo: { type: "model", name: repo },
      revision,
      path: LOG_FOLDER,
      ...(token === null ? {} : { accessToken: token }),
    })) {
      if (entry.type !== "file" || !entry.path.startsWith(`${LOG_FOLDER}/`)) continue;
      found.push({ path: entry.path, size: entry.size });
      if (found.length >= MOST_ENTRIES) break;
    }
  } catch (error) {
    if (error instanceof HubApiError && error.statusCode === 404) return [];
    if (error instanceof HubApiError && [401, 403].includes(error.statusCode)) {
      throw new EngineRefused(SAID.notFoundForYou(repo));
    }
    throw error;
  }
  return found;
}

/**
 * The repository's own log at one revision, every file of its folder, as text from outside.
 * A file too long to be one commit's is not read: it is handed empty, and the strict reader
 * (`@lobotoroboto/tools`, `readRepositoryLog`) tells it as not ours.
 */
export async function logOnTheHub(
  repo: string,
  revision: string,
  token: string | null,
): Promise<{ path: string; text: string }[]> {
  const files: { path: string; text: string }[] = [];
  for (const each of await logPathsOnTheHub(repo, revision, token)) {
    if (each.size > MOST_ENTRY_BYTES) {
      files.push({ path: each.path, text: "" });
      continue;
    }
    const file = await downloadFile({
      repo: { type: "model", name: repo },
      path: each.path,
      revision,
      ...(token === null ? {} : { accessToken: token }),
    });
    files.push({ path: each.path, text: file ? await file.text() : "" });
  }
  return files;
}

/** One file of a revision a model needs, as the Hub records it: git's name, and an LFS sha256. */
export type HubFile = { path: string; size: number; sha256: string | null; blob: string };

/**
 * A revision of a model's repository for a pull: its commit (the newest of its main branch,
 * or the one named), and the files of it a model needs, as `lookOnTheHub` picks them. Nothing
 * of them is fetched.
 */
export async function revisionOnTheHub(
  repo: string,
  revision: string | null,
  token: string | null,
): Promise<{ revision: string; files: HubFile[] }> {
  const asWho = token === null ? {} : { accessToken: token };
  try {
    // Where main stands is read from its list of commits, as the engine reads it
    // (posting.py, `history`): the model's summary lagged by seconds after a merge
    // (2026-11-28), which would make a pull request after it refused as "moved on".
    const sha =
      revision === null
        ? await mainHeadOnTheHub(repo, asWho)
        : (
            (await modelInfo({ name: repo, additionalFields: ["sha"], revision, ...asWho })) as {
              sha?: unknown;
            }
          ).sha;
    if (typeof sha !== "string" || !/^[0-9a-f]{40}$/.test(sha)) {
      throw new EngineRefused(SAID.noRevision(repo));
    }
    return { revision: sha, files: await filesAt(repo, sha, token) };
  } catch (error) {
    if (error instanceof HubApiError && [401, 403, 404].includes(error.statusCode)) {
      throw new EngineRefused(
        revision === null
          ? SAID.notFoundForYou(repo)
          : `${repo} has no revision ${revision} that your sign-in may see.`,
      );
    }
    throw error;
  }
}

/** The newest commit of a repository's main branch, from its list of commits. */
async function mainHeadOnTheHub(
  repo: string,
  asWho: { accessToken?: string },
): Promise<string | undefined> {
  for await (const commit of listCommits({
    repo: { type: "model", name: repo },
    revision: "main",
    batchSize: 1,
    ...asWho,
  })) {
    return commit.oid;
  }
  return undefined;
}

/** The files of one revision a model needs, as the Hub records them. */
export async function filesAt(repo: string, revision: string, token: string | null) {
  const asWho = token === null ? {} : { accessToken: token };
  const all: HubFile[] = [];
  // Every file, in its folder too: an image model keeps each of its parts in one.
  for await (const entry of listFiles({
    repo: { type: "model", name: repo },
    revision,
    recursive: true,
    ...asWho,
  })) {
    if (entry.type !== "file") continue;
    const hash = entry.lfs?.oid ?? null;
    all.push({
      path: entry.path,
      size: entry.lfs?.size ?? entry.size,
      sha256: hash !== null && SHA256.test(hash) ? hash : null,
      blob: entry.oid ?? "",
    });
  }
  const index = all.find((file) => file.path === PIPELINE_INDEX);
  if (index === undefined) {
    return all.filter((file) => SMALL.includes(file.path) || WEIGHTS.test(file.path));
  }
  // An image model: its index, and each part's files, as its look reads them. Where they
  // cannot be read, its index alone, so that a pull is refused as one of other files.
  let said: unknown = null;
  try {
    if (index.size <= LARGEST_PIPELINE_INDEX) {
      const file = await downloadFile({
        repo: { type: "model", name: repo },
        path: PIPELINE_INDEX,
        revision,
        ...asWho,
      });
      said = file ? JSON.parse(await file.text()) : null;
    }
  } catch {
    // The token is never said: not in a sentence, and not in an error.
    said = null;
  }
  const parts = partsOf(said);
  const wanted = "why" in parts ? [index] : wantedOfImageModel(all, parts.parts, parts.code);
  return ("why" in wanted ? [index] : wanted).sort((a, b) =>
    a.path < b.path ? -1 : a.path > b.path ? 1 : 0,
  );
}

// ---------------------------------------------------------------------------------------
// A data set, before any of it is fetched (2026-11-30)

/** The kinds of file a data set keeps its rows in, and the most of them an answer names. */
const DATA_KINDS = [".parquet", ".jsonl", ".json", ".csv", ".arrow", ".txt"];
const MOST_DATA_FILES = 100;
/** The Hub's dataset viewer, which reads each data set's columns once, for everyone. */
const VIEWER = "https://datasets-server.huggingface.co";
/** How long one question to the viewer may take, in milliseconds. */
const VIEWER_WAITS = 10_000;

/** A column's type as a person reads it: its own name, or its kind, as the Hub writes it. */
function typeOf(feature: unknown): string {
  if (typeof feature === "string") return feature;
  if (typeof feature !== "object" || feature === null) return "unknown";
  const named = feature as { dtype?: unknown; _type?: unknown };
  if (typeof named.dtype === "string") return named.dtype;
  if (typeof named._type === "string") return named._type;
  return JSON.stringify(feature).slice(0, 120);
}

/** The columns a card's `dataset_info` names, by configuration and split. */
function featuresOfCard(card: unknown): DataLooked["features"] {
  const info = (card as { dataset_info?: unknown } | undefined)?.dataset_info;
  const each = Array.isArray(info) ? info : info === undefined ? [] : [info];
  const found: NonNullable<DataLooked["features"]> = [];
  for (const one of each) {
    const said = one as { config_name?: unknown; features?: unknown };
    if (!Array.isArray(said.features)) continue;
    const columns: Record<string, string> = {};
    for (const feature of said.features) {
      const named = feature as { name?: unknown };
      if (typeof named.name === "string") columns[named.name] = typeOf(feature);
    }
    found.push({
      config: typeof said.config_name === "string" ? said.config_name : "default",
      split: null,
      columns,
    });
  }
  return found.length > 0 ? found : null;
}

/** Asks the Hub's dataset viewer one question: its JSON answer, or nothing. */
async function askViewer(path: string, token: string | null): Promise<unknown> {
  try {
    const answer = await fetch(new URL(path, VIEWER), {
      headers: token === null ? {} : { authorization: `Bearer ${token}` },
      signal: AbortSignal.timeout(VIEWER_WAITS),
    });
    return answer.ok ? await answer.json() : null;
  } catch {
    // The token is never said: not in a sentence, and not in an error.
    return null;
  }
}

/** The columns of a data set's first split, as the Hub's dataset viewer read them. */
async function featuresOfViewer(
  repo: string,
  token: string | null,
): Promise<DataLooked["features"]> {
  const named = encodeURIComponent(repo);
  const splits = (await askViewer(`/splits?dataset=${named}`, token)) as {
    splits?: { config?: unknown; split?: unknown }[];
  } | null;
  const first = splits?.splits?.[0];
  if (typeof first?.config !== "string" || typeof first.split !== "string") return null;
  const rows = (await askViewer(
    `/first-rows?dataset=${named}&config=${encodeURIComponent(first.config)}&split=${encodeURIComponent(first.split)}`,
    token,
  )) as { features?: { name?: unknown; type?: unknown }[] } | null;
  if (!Array.isArray(rows?.features)) return null;
  const columns: Record<string, string> = {};
  for (const feature of rows.features) {
    if (typeof feature.name === "string") columns[feature.name] = typeOf(feature.type);
  }
  return [{ config: first.config, split: first.split, columns }];
}

/**
 * What the Hub says of a data set before any of it is fetched, for an agent to write a recipe
 * for it: its revision, license, whether it is gated, its data files by path and size, and its
 * columns with their types, as its card says them or else as the Hub's dataset viewer read
 * them. The person's own token reads a gated or private one, where it is handed. Nothing is
 * fetched, and no GPU starts.
 */
export async function dataOnTheHub(repo: string, token: string | null): Promise<DataLooked> {
  const asWho = token === null ? {} : { accessToken: token };
  const none = (why: string): DataLooked => ({
    repo,
    revision: null,
    license: null,
    gated: false,
    files: [],
    count: 0,
    features: null,
    why,
  });
  let info: Awaited<ReturnType<typeof datasetInfo<"cardData" | "sha">>>;
  try {
    info = await datasetInfo({ name: repo, additionalFields: ["cardData", "sha"], ...asWho });
  } catch (error) {
    if (error instanceof HubApiError && [401, 403, 404].includes(error.statusCode)) {
      return none(
        `No data set named ${repo} was found on Hugging Face that ${token === null ? "everyone" : "your sign-in"} may read.`,
      );
    }
    return none(`Hugging Face did not answer for the data set ${repo}. Try again later.`);
  }
  const files: { path: string; size: number }[] = [];
  let count = 0;
  try {
    for await (const entry of listFiles({
      repo: { type: "dataset", name: repo },
      revision: info.sha,
      recursive: true,
      ...asWho,
    })) {
      if (entry.type !== "file" || !DATA_KINDS.some((kind) => entry.path.endsWith(kind))) continue;
      count += 1;
      if (files.length < MOST_DATA_FILES) {
        files.push({ path: entry.path, size: entry.lfs?.size ?? entry.size });
      }
    }
  } catch {
    return {
      ...none(`The files of the data set ${repo} could not be listed.`),
      revision: info.sha,
    };
  }
  const card = info.cardData as { license?: unknown } | undefined;
  const license = Array.isArray(card?.license) ? card.license.join(", ") : card?.license;
  const features = featuresOfCard(card) ?? (await featuresOfViewer(repo, token));
  return {
    repo,
    revision: info.sha,
    license: typeof license === "string" ? license : null,
    gated: info.gated !== false,
    files,
    count,
    features,
    why:
      features === null
        ? "Neither its card nor the Hub's dataset viewer says its columns: `train` reads a file of it with the recipe and says what it reads."
        : null,
  };
}
