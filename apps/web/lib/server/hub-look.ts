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
  downloadFile,
  fileExists,
  HubApiError,
  listCommits,
  listFiles,
  modelInfo,
} from "@huggingface/hub";
import {
  type Access,
  LOG_FOLDER,
  type Look,
  look,
  MOST_ENTRIES,
  MOST_ENTRY_BYTES,
} from "@lobotoroboto/tools";
import { ConvexError } from "convex/values";
import { EngineRefused } from "./engine";

/** The only files of a model that are ever read. The weights are `model.safetensors`, or its parts. */
export const SMALL = [
  "config.json",
  "generation_config.json",
  "tokenizer.json",
  "tokenizer_config.json",
  "special_tokens_map.json",
  "chat_template.jinja",
  "model.safetensors.index.json",
  // A model that also reads images keeps how it reads them here. The engine reads none.
  "preprocessor_config.json",
  "processor_config.json",
  "video_preprocessor_config.json",
];
/** The weights, named as the library names them or as Qwen 3.5's own repositories do. */
export const WEIGHTS =
  /^(?:model(-\d{5,6}-of-\d{5,6})?\.safetensors|model\.safetensors-\d{5,6}-of-\d{5,6}\.safetensors)$/;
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
  noSafetensors: "This model's weights are not in safetensors, so it is not opened.",
  noConfiguration: "This model has no configuration file, so it cannot be opened.",
  /** Said by the engine of a model that only code of its own could open: never by the app,
   * which cannot know whether the library has a class of its own for it. */
  ownCode:
    "This model needs code from its own repository to run. lobotoroboto never runs such code.",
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
    "stored as bf16, f16 or f32, or quantized as fp8 or mxfp4: a copy of the model in one " +
    "of those can be opened.",
  /** A model that also reads images, stored as fp8: its language model is not opened alone. */
  quantizedWhole:
    "This model also reads images, and its weights are stored quantized (fp8). LobotoRoboto " +
    "opens the language model inside such a model alone only where its weights are stored " +
    "as bf16, f16 or f32.",
  fourBitExperts:
    "This model's experts are stored quantized in four bits inside fp8. LobotoRoboto changes " +
    "weights stored as bf16, f16 or f32, or quantized as fp8 throughout.",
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
export const QUANTIZED_OPENED = ["fp8", "mxfp4"];
/**
 * Of those, the ways a change is not stored back into: such a model is fine-tuned on its
 * weights stored plainly only (`NOT_STORED_BACK` in quantized.py).
 */
export const QUANTIZED_NOT_STORED_BACK = ["mxfp4"];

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
 * How a model's configuration says its weights are stored quantized, or nothing
 * (`quantized_as` in families.py).
 */
export function quantizedAs(config: Record<string, unknown>): string | null {
  return quantization(config)?.method ?? null;
}

/**
 * Why a model stored quantized is not opened, or nothing where it is: one stored as fp8 is
 * (`refuse_what_is_not_opened` in quantized.py).
 */
function quantizedWhy(config: Record<string, unknown>): string | null {
  const found = quantization(config);
  if (found === null) return null;
  if (!QUANTIZED_OPENED.includes(found.method)) return SAID.quantized(found.method);
  if (QUANTIZED_NOT_STORED_BACK.includes(found.method)) return null;
  if ((found.said.expert_dtype ?? "fp8") !== "fp8") return SAID.fourBitExperts;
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
  if (inside !== null && quantizedAs(config) !== null) return { why: SAID.quantizedWhole };
  if (config.is_encoder_decoder !== true && inside !== null) {
    return { family: inside, alone: true };
  }
  if (isFlat(config)) return { family: kind, alone: true };
  if (config.is_encoder_decoder === true || MORE_THAN_TEXT.some((key) => key in config)) {
    return { why: SAID.notOnlyText(kind) };
  }
  return { family: kind };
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
  if (textKind(config) !== null && typeof inside === "object" && inside !== null) {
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
  let granted = true;
  // To whoever was not let into a gated model, the Hub shows a file's hash as stars.
  let hidden = false;
  try {
    info = await asked(repo, token);
    if (typeof info.sha !== "string") throw new EngineRefused(SAID.noRevision(repo));
    // The few files that matter all lie at the top of a model's repository.
    for await (const entry of listFiles({
      repo: { type: "model", name: repo },
      revision: info.sha,
      ...asWho,
    })) {
      if (entry.type !== "file") continue;
      if (!SMALL.includes(entry.path) && !WEIGHTS.test(entry.path)) continue;
      const hash = entry.lfs?.oid ?? null;
      if (hash !== null && !SHA256.test(hash)) hidden = true;
      files.push({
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
  const config = (info.config ?? null) as Record<string, unknown> | null;
  let family: string | null = null;
  let alone = false;
  let whyNot: string | null = null;
  // Without the person's token, whether they are let into a gated model is not known.
  if (gated && token === null) whyNot = SAID.gatedSignIn;
  else if ((gated && !granted) || hidden) whyNot = SAID.notLetIn;
  else if (!files.some((file) => WEIGHTS.test(file.path))) whyNot = SAID.noSafetensors;
  else if (!files.some((file) => file.path === "config.json")) whyNot = SAID.noConfiguration;
  else {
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
  const layers = written === null ? null : layersOf(written);
  const license = (info.cardData as { license?: unknown } | undefined)?.license;
  const total = (info.safetensors as { total?: unknown } | undefined)?.total;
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
  });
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
  const files: HubFile[] = [];
  for await (const entry of listFiles({
    repo: { type: "model", name: repo },
    revision,
    ...(token === null ? {} : { accessToken: token }),
  })) {
    if (entry.type !== "file") continue;
    if (!SMALL.includes(entry.path) && !WEIGHTS.test(entry.path)) continue;
    const hash = entry.lfs?.oid ?? null;
    files.push({
      path: entry.path,
      size: entry.lfs?.size ?? entry.size,
      sha256: hash !== null && SHA256.test(hash) ? hash : null,
      blob: entry.oid ?? "",
    });
  }
  return files;
}
