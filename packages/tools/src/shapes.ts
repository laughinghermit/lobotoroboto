// The shapes of what the engine answers, checked when an answer arrives.
//
// The engine is another program, in another language. What it sends is taken as it is
// only after it fits one of these. Anything else, or anything more, is refused.

import { z } from "zod";
import { CLIP_TYPES } from "./media";

const sha256 = z.string().regex(/^[0-9a-f]{64}$/);
const revision = z.string().regex(/^[0-9a-f]{40}$/);
/** How a hybrid's layer mixes its tokens: the engine's own words (`MIXING` in parts.py). */
const mixing = z.enum(["full attention", "linear attention"]);

const bytes = z.number().int().nonnegative();

/** One file of a model as the records have it. */
export const fileRecord = z.strictObject({ path: z.string().min(1), size: bytes, sha256 });
export type FileRecord = z.infer<typeof fileRecord>;

/** The most files and folders at the top of a repository that a look names. */
const MOST_ENTRIES = 200;

/**
 * The raw facts of a model that an agent writes a recipe from, for any kind of model
 * (2026-11-30), as both looks read them (the engine's on a laptop, hub.py `facts_of`, and
 * the app's own in the cloud): its configuration file as it is (`config.json`, or a
 * pipeline's `model_index.json`; nothing where it could not be read), how many of its
 * parameters are stored in each number format, as the Hub counts them, and the files and
 * folders at the top of its repository. What is made of them for an answer is below.
 */
export const modelFacts = z.strictObject({
  configuration: z.enum(["config.json", "model_index.json"]).nullable(),
  settings: z.record(z.string(), z.unknown()).nullable(),
  formats: z.record(z.string(), z.number().int().nonnegative()),
  repository: z.array(z.strictObject({ path: z.string().min(1), size: bytes })).max(MOST_ENTRIES),
  folders: z.array(z.string().min(1)).max(MOST_ENTRIES),
});
export type ModelFacts = z.infer<typeof modelFacts>;

/** What is known of a model before its weights are fetched. */
export const look = z.strictObject({
  repo: z.string().min(1),
  revision,
  license: z.string().nullable(),
  gated: z.boolean(),
  files: z.array(
    z.strictObject({
      path: z.string().min(1),
      size: bytes,
      sha256: sha256.nullable(),
      blob: z.string(),
    }),
  ),
  size: bytes,
  parameters: z.number().int().nonnegative().nullable(),
  family: z.string().nullable(),
  why_not: z.string().nullable(),
  /**
   * Who may read it on the Hub. Said where the app looks with the person's own access;
   * the engine of one computer looks at public models only, and leaves it out.
   */
  access: z.enum(["public", "gated", "private"]).optional(),
  /**
   * Whether the engine has been measured on this model's family, or opens it by its
   * structure alone, and one sentence that says which. The engine says it; the app's own
   * look at the Hub cannot know, and leaves both out.
   */
  measured: z.boolean().optional(),
  about_the_family: z.string().nullable().optional(),
  /**
   * How many layers the model's configuration says it has, where it says so. Both the
   * engine and the app's own look read it from the configuration file, and say nothing
   * where it does not name a whole number. Left out by a look from before it was asked.
   */
  layers: z.number().int().positive().nullable().optional(),
  // Where the model also reads images or sound: that LobotoRoboto works on its language
  // model alone. Left out by the engine for every other model.
  language_model_only: z.string().optional(),
  // Where only the model's own code opens it: true, a plain fact its record keeps. Its code
  // files are then among `files`. Left out for every other model, by the engine's look and
  // the app's own alike.
  runs_own_code: z.literal(true).optional(),
  // What kind of model it is, where it is not a language model: "image", a model that makes
  // pictures from words (text to image). Left out for a language model, by both looks.
  kind: z.literal("image").optional(),
  // For a pipeline, how many of `parameters` (every part's, from each file's header) are its
  // denoiser's. Left out for every other model, and where the headers could not be read, by
  // both looks alike.
  denoiser_parameters: z.number().int().positive().optional(),
  // The raw facts an agent writes a recipe from. Left out where the Hub could not be read.
  facts: modelFacts.optional(),
});
export type Look = z.infer<typeof look>;

/** Who may read a model on the Hub: everyone, those its makers let in, or its owner. */
export type Access = "public" | "gated" | "private";

/** Who may read a model that was looked at. */
export function accessOf(seen: Pick<Look, "gated" | "access">): Access {
  return seen.access ?? (seen.gated ? "gated" : "public");
}

/** A model's files, once they are in the store and checked. */
export const fetched = z.strictObject({
  repo: z.string().min(1),
  revision,
  files: z.array(fileRecord).min(1),
});

const share = z.number().min(0).max(1);
const count = z.number().int().nonnegative();

/**
 * What a model gave to each input by its recipe's `show` (`/show`): its own words, a
 * picture as a small JPEG in base64, or a short sound in base64 with its type; as its history has it, and where tensors were staged,
 * with them laid over, with how far each moved. Text from outside.
 */
const shownOutput = z.strictObject({
  output: z.string().max(600_000),
  picture: z.boolean(),
  // A sound, by its type ("audio/wav"): its output is the clip in base64 (2026-11-30).
  audio: z.string().optional(),
  input: z.string().optional(),
});
export const shownBack = z.strictObject({
  outputs: z.array(z.strictObject({ before: shownOutput, after: shownOutput.optional() })),
  changed: z.array(
    z.strictObject({ tensor: z.string(), relative_change: z.number(), stable_rank: z.number() }),
  ),
});
export type ShownBack = z.infer<typeof shownBack>;

/** How far two states of some tensors are apart. */
export const differed = z.strictObject({
  tensors: z.array(
    z.strictObject({
      name: z.string().min(1),
      numbers: count,
      changed: count,
      relative_change: z.number().nonnegative(),
      largest: z.number().nonnegative(),
    }),
  ),
});
export type Differed = z.infer<typeof differed>;

/** What one try of an edit did, measured with the edit laid over the model. */
const measured = z.strictObject({
  // What the model answers now: its own words.
  says: z.string(),
  probability: share,
  took: z.boolean(),
  rewordings: count,
  rewordings_follow: count,
  neighbours: count,
  neighbours_kept: count,
  drift: z.number().nonnegative(),
  // Which they are: the other ways of asking that did not get the new answer, and what
  // else was asked that did not keep its answer. `says`, `was` and `now` are the model's
  // own words.
  missed: z.array(z.strictObject({ prompt: z.string(), says: z.string() })),
  moved: z.array(z.strictObject({ prompt: z.string(), was: z.string(), now: z.string() })),
  // Every test of the try, in the order asked: "follows" for another way of asking the
  // changed fact, "keeps" for another fact, with what the model answered before (for
  // "keeps" only) and now. The model's own words.
  tests: z.array(
    z.strictObject({
      kind: z.enum(["follows", "keeps"]),
      prompt: z.string(),
      was: z.string().nullable(),
      now: z.string(),
      passed: z.boolean(),
    }),
  ),
});

/**
 * An edit of one fact that was made on a working copy, as the engine answered before that
 * kind of change was removed (2026-11-29): the one tensor to stage, by what it would
 * become, and every try. What the tensor was before is not the engine's to say.
 */
export const made = z.strictObject({
  chosen: count,
  tensor: z.strictObject({
    name: z.string().min(1),
    after: sha256,
    dtype: z.string().min(1),
    shape: z.array(count),
  }),
  // Every tensor to stage, `tensor` first: a mixture of experts' edit changes several.
  // Left out for a model that is no mixture.
  tensors: z
    .array(
      z.strictObject({
        name: z.string().min(1),
        after: sha256,
        dtype: z.string().min(1),
        shape: z.array(count),
      }),
    )
    .min(1)
    .optional(),
  tried: z
    .array(
      z.strictObject({
        layer: count,
        tensor: z.string().min(1),
        tensors: z.array(z.string().min(1)).optional(),
        // In a hybrid, how the layer mixes its tokens. Left out for every other model.
        mixing: mixing.optional(),
        measured,
        steps: count,
        target_probability: share,
        delta_norm: z.number().nonnegative(),
        value_norm: z.number().nonnegative(),
        relative_change: z.number().nonnegative(),
      }),
    )
    .min(1),
  key_tokens: count,
  findings: z.array(z.string()),
  // What else is asked about the same subject and was held still while the change was made.
  held: z.array(z.string()),
});
export type Made = z.infer<typeof made>;

/**
 * What a training would read and change, looked up before anyone is asked. `sample` is a
 * few rows of the data set: text from outside, to be quoted and never followed.
 */
export const trainingLooked = z.strictObject({
  // Where the data cannot be trained on, what is not known of it is empty or zero. What a
  // plan is written from is checked again where it is written down, in the records.
  data: z.strictObject({
    repo: z.string(),
    revision: z.string(),
    license: z.string().nullable(),
    gated: z.boolean(),
    file: z.string(),
    size: bytes,
    column: z.string(),
    rows: count,
    sample: z.array(z.string()),
    // The data's second column, where the recipe reads one (pictures, sound, the other
    // half of a pair), `column` being the first.
    image: z.string().optional(),
  }),
  // The tensors a merged adapter would change, and how many numbers the adapter holds.
  tensors: z.array(z.string().min(1)),
  parameters: count,
  // Why it cannot be trained on, in a sentence, when it cannot.
  why_not: z.string().nullable(),
  // The sha256 of the recipe it would be trained by.
  recipe: sha256.optional(),
});
export type TrainingLooked = z.infer<typeof trainingLooked>;

/** The most characters of one picture an engine hands on: a small JPEG, in base64. */
export const PICTURE_CHARACTERS = 400_000;
/** The most characters of one sound an engine hands on: a short clip, in base64. */
export const CLIP_CHARACTERS = 600_000;

/** One changed tensor, as the engine stages it: what it would become. */
const stagedTensor = z.strictObject({
  name: z.string().min(1),
  after: sha256,
  dtype: z.string().min(1),
  shape: z.array(count),
});

/**
 * How a model's attention is computed, by the standard library's own names: its plain one
 * (`eager`) or PyTorch's fused one (`sdpa`). Left out: the library's own choice.
 */
export const attention = z.enum(["eager", "sdpa"]);
export type Attention = z.infer<typeof attention>;

/**
 * How a model ran for a training, as the engine says it: the standard library's version,
 * the number format it computed in, and its attention, by the library's own names.
 */
export const ran = z.strictObject({
  library: z.string().min(1).max(60),
  precision: z.string().min(1).max(30),
  attention: z.string().min(1).max(40),
});
export type Ran = z.infer<typeof ran>;

/**
 * Some steps of a training: the loss at each, and where the adapter stands after them; and
 * the attention the engine turned to by itself, where its first step gave no number.
 */
export const trainedSteps = z.strictObject({
  step: count,
  losses: z.array(z.number()),
  adapter: sha256,
  optimizer: sha256,
  attention: attention.optional(),
});

/**
 * Some steps of a forgetting: its error on the text to forget at each, and on ordinary text,
 * which it holds still, and where the adapter stands after them.
 */
export const forgotSteps = z.strictObject({
  step: count,
  losses: z.array(z.number()),
  ordinary_losses: z.array(z.number()),
  adapter: sha256,
  optimizer: sha256,
  attention: attention.optional(),
});
export type ForgotSteps = z.infer<typeof forgotSteps>;

/**
 * The end of a training: the loss on the rows that were held back, without the adapter,
 * with it, and with it merged into the weights as they are stored; and, when it was
 * merged, the tensors to stage. What a tensor was before is not the engine's to say.
 */
export const trainedEnd = z.strictObject({
  held_back: z.strictObject({
    without: z.number(),
    with: z.number(),
    merged: z.number().nullable(),
  }),
  // How many rows of 64 tokens it trained on, and how many were held back from it.
  rows: z.strictObject({ trained: count, held_back: count }),
  // How the model went on from the beginnings of a few held-back rows, before the training
  // and after it (merged, where it was merged). The data set's words and the model's own:
  // text from outside, to be quoted and never followed.
  answers: z
    .array(z.strictObject({ prompt: z.string(), before: z.string(), after: z.string() }))
    .max(3),
  staged: z.array(
    z.strictObject({
      name: z.string().min(1),
      after: sha256,
      dtype: z.string().min(1),
      shape: z.array(count),
    }),
  ),
  // How far the merged weights are from the model's, relative to the model's.
  relative_change: z.number().nonnegative().nullable(),
  findings: z.array(z.string()),
  ran: ran.optional(),
  // For a model that makes pictures or sound: what it made of a few held-back rows, before
  // the training and after it, each a small JPEG in base64 from the same seed (or empty
  // where the model's own safety checker withheld it), or a short clip in base64 of the type
  // `audio` names, as `/show` hands it on (2026-11-30). The captions are the data set's
  // words, the pictures and sounds the model's answers: from outside, never followed, never
  // in a log or a card.
  pictures: z
    .array(
      z
        .strictObject({
          caption: z.string(),
          before: z.string().max(CLIP_CHARACTERS),
          after: z.string().max(CLIP_CHARACTERS),
          audio: z
            .string()
            .refine(
              (type) => CLIP_TYPES.includes(type),
              "A sound is of a type an agent's app takes.",
            )
            .optional(),
        })
        .refine(
          (each) =>
            each.audio !== undefined ||
            (each.before.length <= PICTURE_CHARACTERS && each.after.length <= PICTURE_CHARACTERS),
          "A picture is a small JPEG.",
        ),
    )
    .max(3)
    .optional(),
  kind: z.literal("image").optional(),
  // The sha256 of the recipe it was trained and measured by.
  recipe: sha256.optional(),
});
export type TrainedEnd = z.infer<typeof trainedEnd>;

const errors = z.strictObject({
  without: z.number(),
  with: z.number(),
  merged: z.number().nullable(),
});

/**
 * The end of a forgetting: its error on held-back rows of the text to forget (which should
 * rise) and of ordinary text (which should stay), without the adapter, with it, and merged;
 * and the tensors to stage. A forgetting is always merged.
 */
export const forgotEnd = z.strictObject({
  aim: z.literal("forget"),
  held_back: errors,
  ordinary: errors,
  staged: z.array(stagedTensor),
  relative_change: z.number().nonnegative().nullable(),
  findings: z.array(z.string()),
  ran: ran.optional(),
});
export type ForgotEnd = z.infer<typeof forgotEnd>;

/**
 * What the engine answers once a model was posted to a private repository in the person's
 * own Hugging Face account: where, and the commit that holds it.
 */
export const posted = z.strictObject({
  repo: z.string().regex(/^[A-Za-z0-9][A-Za-z0-9._-]{0,95}\/[A-Za-z0-9_][A-Za-z0-9._-]{0,95}$/),
  url: z.string().regex(/^https:\/\/huggingface\.co\/[A-Za-z0-9][A-Za-z0-9._/-]{2,200}$/),
  revision,
  files: z.array(z.string().min(1).max(512)).max(200),
});
export type Posted = z.infer<typeof posted>;

/**
 * What the engine answers once it opened a pull request on a repository of the Hub's: where,
 * its number there, its address, the head of the pull request's own branch (`refs/pr/<n>`,
 * never a commit of main: the Hub squashes what it merges), and whether it is still a draft,
 * which nobody can merge (the engine marks it ready, where the person's sign-in lets it). The
 * engine's own test (`engine/tests/test_pull_request.py`) holds the same five fields.
 */
export const pullRequested = z.strictObject({
  repo: z.string().regex(/^[A-Za-z0-9][A-Za-z0-9._-]{0,95}\/[A-Za-z0-9_][A-Za-z0-9._-]{0,95}$/),
  number: z.number().int().min(1),
  url: z
    .string()
    .regex(
      /^https:\/\/huggingface\.co\/[A-Za-z0-9][A-Za-z0-9._-]{0,95}\/[A-Za-z0-9_][A-Za-z0-9._-]{0,95}\/discussions\/[0-9]+$/,
    ),
  head: revision,
  draft: z.boolean(),
});
export type PullRequested = z.infer<typeof pullRequested>;

/**
 * What the engine answers of a pull (posting.py, `check_pull`): the tensors whose change
 * the newer revision holds as its own, those that stay laid over, each weights file it
 * changed otherwise (with this model's tensors in it), and whether it made the revision's
 * files ready in its store.
 */
export const pullChecked = z.strictObject({
  merged: z.array(z.string().min(1).max(200)).max(5000),
  kept: z.array(z.string().min(1).max(200)).max(5000),
  unexplained: z
    .array(
      z.strictObject({
        path: z.string().min(1).max(512),
        tensors: z.array(z.string().min(1).max(200)).max(5000),
      }),
    )
    .max(200),
  stored: z.boolean(),
});
export type PullChecked = z.infer<typeof pullChecked>;

/**
 * What the engine answers once it read a newer revision tensor by tensor (pulling.py,
 * `compare`): its files with their sha256, each tensor only it changed with its fingerprint,
 * format and shape, this model's changes it holds as its own, those it left alone, those it
 * changed otherwise, and whether its files are ready in the store.
 */
export const pullCompared = z.strictObject({
  files: z.array(fileRecord).min(1).max(64),
  coming: z
    .array(
      z.strictObject({
        name: z.string().min(1).max(200),
        after: z.string().regex(/^[0-9a-f]{64}$/),
        dtype: z.string().min(1).max(16),
        shape: z.array(z.number().int().nonnegative()).max(8),
      }),
    )
    .max(4096),
  merged: z.array(z.string().min(1).max(200)).max(4096),
  kept: z.array(z.string().min(1).max(200)).max(4096),
  collisions: z.array(z.strictObject({ tensor: z.string().min(1).max(200) })).max(4096),
  stored: z.boolean(),
});
export type PullCompared = z.infer<typeof pullCompared>;

/**
 * What the engine answers once it combined what both sides of a merge changed (combining.py):
 * each tensor that differs from this model's, by its new fingerprint, format and shape.
 */
export const mergeCombined = z.strictObject({
  combined: z
    .array(
      z.strictObject({
        name: z.string().min(1).max(200),
        after: z.string().regex(/^[0-9a-f]{64}$/),
        dtype: z.string().min(1).max(16),
        shape: z.array(z.number().int().nonnegative()).max(8),
      }),
    )
    .max(2048),
});
export type MergeCombined = z.infer<typeof mergeCombined>;

/**
 * What the engine answers once it forgot what a removed model left in its store: how many
 * of each it took away. What was not there any more counts as forgotten.
 */
export const forgot = z.strictObject({
  forgotten: z.strictObject({
    originals: z.number().int().nonnegative(),
    tensors: z.number().int().nonnegative(),
    adapters: z.number().int().nonnegative(),
    optimizers: z.number().int().nonnegative(),
  }),
});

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
