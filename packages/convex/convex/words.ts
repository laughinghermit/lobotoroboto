// Words that came from outside lobotoroboto: what the doctor wrote, what a person typed,
// what a model said.
//
// They are kept as one plain line of a known length. So they can be shown whole, inside
// quotation marks, and can never pose as lobotoroboto's own words (docs/design.md,
// "Consent").

import { ConvexError } from "convex/values";

// What a plain line may not hold: control characters, the invisible characters that turn
// the direction of text around or hide inside it, line breaks of every kind, what is no
// character at all, and the few letters that are drawn as nothing (the Hangul fillers and
// the blank Braille pattern), which could pad a line with words that are not seen.
const HIDDEN =
  "\\p{Cc}\\p{Cf}\\p{Zl}\\p{Zp}\\p{Co}\\p{Cs}\\p{Cn}\\u115F\\u1160\\u3164\\uFFA0\\u2800";
const NOT_PLAIN = new RegExp(`[${HIDDEN}]`, "u");
const NOT_PLAIN_EACH = new RegExp(`[${HIDDEN}]+`, "gu");

// The longest a person's own words may be, as their agent passes them on: a yes or a no
// (requests.ts, `answerFor`), and a fact they stated (facts.ts, `sayFor`).
export const MOST_WORDS = 280;

/** What the records answer where the person's no, passed on by their agent, was taken. */
export const NO_TAKEN = "The person said no. Nothing changed.";

/**
 * What a person whose account is being deleted is told, whatever they ask (leaving.ts). The
 * window, which may still be open when their agent took the yes, signs out on it.
 */
export const BEING_DELETED = "This account is being deleted.";

/**
 * What the doctor or a person wrote, as one plain line, or a refusal that says what is
 * wrong with it. It is refused and not repaired: whoever wrote it can write it again.
 */
export function plainLine(text: string, most: number, what: string): string {
  const line = text.trim();
  if (line.length === 0) throw new ConvexError(`${what} is empty.`);
  if (line.length > most) throw new ConvexError(`${what} is longer than ${most} characters.`);
  if (NOT_PLAIN.test(line)) throw new ConvexError(`${what} has to be one plain line of text.`);
  return line;
}

/** Whether a text is plain: nothing in it that hides, turns text around, or breaks a line. */
export function isPlain(text: string): boolean {
  return !NOT_PLAIN.test(text);
}

/**
 * What a model said, made into one plain line and cut to a length. A model cannot be
 * asked to say it again another way, so its words are repaired and not refused.
 */
export function cleaned(text: string, most: number): string {
  const line = text.replace(NOT_PLAIN_EACH, " ").replace(/ {2,}/g, " ").trim();
  if (line.length <= most) return line;
  // Cut between characters: a character written as a pair is never left as a half.
  const cut = line.slice(0, most - 1).replace(/[\uD800-\uDBFF]$/, "");
  return `${cut.trimEnd()}…`;
}

// As above, but for a text that keeps its lines: a line feed and a tab may stay.
const HIDDEN_IN_LINES =
  /(?:(?![\n\t])\p{Cc}|[\p{Cf}\p{Zl}\p{Zp}\p{Co}\p{Cs}\p{Cn}\u115F\u1160\u3164\uFFA0\u2800])+/gu;

/**
 * What a model said at length, kept with its lines: in a longer answer a line break means
 * something. What hides inside a text or turns it around is taken out all the same, and it
 * is cut to a length, between characters.
 */
export function withItsLines(text: string, most: number): string {
  const kept = text.replace(HIDDEN_IN_LINES, "");
  return kept.length <= most ? kept : kept.slice(0, most).replace(/[\uD800-\uDBFF]$/, "");
}

/** Letters and digits in lower case, each run of anything else as one space. */
export function plain(text: string): string {
  return text
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .trim();
}

/** Whether two texts are the same words: " Paris.\n" and "paris" are. */
export function sameWords(one: string, other: string): boolean {
  return plain(one) === plain(other);
}

/** A way to ask, with the subject put in where `{}` stands. */
export function askedWith(prompt: string, subject: string): string {
  return prompt.replace("{}", () => subject);
}

/** A sha256 as lobotoroboto writes one: 64 small hexadecimal digits. */
export const SHA256 = /^[0-9a-f]{64}$/;

// A person's name on Hugging Face, as its own door gives it (apps/web/lib/server/hugging-face.ts).
const HUB_PERSON = /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$/;
// A repository's own name, by Hugging Face's rules (huggingface_hub's `validate_repo_id`):
// letters, digits, "-", "_" and "."; it begins and ends with a letter, a digit or "_"; at
// most 96 characters; never "--" or ".."; never ending in ".git".
const HUB_REPOSITORY = /^[A-Za-z0-9_](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9_])?$/;

/** Whether a name is one Hugging Face takes for a person's account. */
export function isHubPerson(name: string): boolean {
  return HUB_PERSON.test(name) && !name.includes("--") && !name.includes("..");
}

/** Whether a name is one Hugging Face takes for a repository of its own. */
export function isRepositoryName(name: string): boolean {
  return (
    HUB_REPOSITORY.test(name) &&
    !name.includes("--") &&
    !name.includes("..") &&
    !name.endsWith(".git")
  );
}

/** Whether a whole name is a repository in a person's account: `<their name>/<name>`. */
export function isRepository(repo: string): boolean {
  const [person, name, ...more] = repo.split("/");
  return (
    more.length === 0 &&
    person !== undefined &&
    name !== undefined &&
    isHubPerson(person) &&
    isRepositoryName(name)
  );
}

/** The repository a changed model is posted to when no name is given: its own, marked. */
export function postedNameOf(modelRepo: string): string {
  const MARK = "-lobotoroboto";
  const short = (modelRepo.split("/").pop() ?? "model")
    .slice(0, 96 - MARK.length)
    .replace(/[-.]+$/, "");
  return `${short || "model"}${MARK}`;
}

/**
 * What a plan is refused with when its tests are not given: the doctor writes the tests of
 * each change (docs/design.md, "The life of one change"). The records refuse it so (plans.ts), and the tool `plan` before it asks the
 * engine anything.
 */
export const TESTS_NEEDED =
  "A plan needs the tests of its change. Give `other_ways`: one to five sentences to " +
  "continue that ask the same thing in other words, with the subject written out and the " +
  'answer coming next, such as "Tanzania\'s seat of government is in the city of". And give ' +
  "`must_keep`: three to twenty sentences to continue about things near the change whose " +
  "answer has to stay as it is, the same subject asked about other matters and the same " +
  'matter asked about nearby subjects, such as "The official language of Tanzania is" and ' +
  '"The capital of Kenya is".';

/**
 * The layer a tensor belongs to, by its name as the engine writes names: the first whole
 * number between dots (`model.layers.10.mlp.down_proj.weight`, `h.6.mlp.c_proj.weight`).
 * Nothing for a tensor with none, such as the word table: it belongs to no layer. The one
 * reading of it: the window's gauge and what a pull is said to bring both use it.
 */
export function layerOf(name: string): number | null {
  for (const part of name.split(".")) {
    if (/^\d{1,5}$/.test(part)) return Number(part);
  }
  return null;
}

/** The layers some tensors lie in, each once, in order, and how many lie in none. */
export function layersOfNames(names: readonly string[]): { layers: number[]; outside: number } {
  const found = new Set<number>();
  let outside = 0;
  for (const name of names) {
    const layer = layerOf(name);
    if (layer === null) outside += 1;
    else found.add(layer);
  }
  return { layers: [...found].sort((a, b) => a - b), outside };
}

/**
 * Why a direct edit of named tensors (a refusal direction taken out or strengthened, layers
 * silenced) is not made: it is no longer made, for any model (the owner's word, 2026-11-30).
 * Its commits made before stay readable and revertible. Said by the records and by the
 * doctor's tools alike.
 */
export const NO_DIRECT_EDIT =
  "A direct edit of tensors is no longer made. How readily a model refuses is taught from a data set of the behaviour wanted: `train` with `refuses`; a specialist is taught for its use with `train`. Commits made that way before stay in the log, and can be reverted.";
