// One exact way to write down what a person is asked to say yes to.
//
// A yes is for one exact text, known by its digest. The digest is the sha256 of the text,
// and the text is everything the request is for, written in one fixed way. The window
// shows the request from that same text, so what a person reads is what their yes is for
// (docs/design.md, "Consent").
//
// The fixed way: JSON with every object's keys in order, no spaces, and no numbers that
// could be written in two ways. A measured number, such as how sure a model is, is kept as
// text, as it was shown.

/** What may be written down: text, whole numbers, yes or no, nothing, lists and records. */
export type Writable =
  | string
  | number
  | boolean
  | null
  | readonly Writable[]
  | { readonly [key: string]: Writable };

/** The one text for a value. The same value always gives the same text. */
export function written(value: Writable): string {
  if (value === null || typeof value === "boolean" || typeof value === "string") {
    return JSON.stringify(value);
  }
  if (typeof value === "number") {
    if (!Number.isSafeInteger(value)) {
      throw new Error("Only whole numbers are written as numbers. Write a measure as text.");
    }
    return String(value);
  }
  if (Array.isArray(value)) {
    return `[${value.map((each: Writable) => written(each)).join(",")}]`;
  }
  const record = value as { readonly [key: string]: Writable };
  const parts = Object.keys(record)
    .sort()
    .map((key) => `${JSON.stringify(key)}:${written(record[key] as Writable)}`);
  return `{${parts.join(",")}}`;
}

export function base64url(bytes: Uint8Array): string {
  let binary = "";
  for (const byte of bytes) binary += String.fromCharCode(byte);
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

/** The digest of a text: its sha256, in base64url. A request is known by it. */
export async function digestOf(text: string): Promise<string> {
  const hashed = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return base64url(new Uint8Array(hashed));
}

/** A number that was measured, written as text in one fixed way, to four places. */
export function measure(value: number): string {
  if (!Number.isFinite(value)) throw new Error("A measure has to be a finite number.");
  return value.toFixed(4);
}

/** Whether a text is written in the one fixed way: read and written again, it is the same. */
export function isWritten(text: string): boolean {
  try {
    return written(JSON.parse(text) as Writable) === text;
  } catch {
    return false;
  }
}

/**
 * What a check found, each as its sentence, from the text it was written in: a job's quick
 * check of an edit or of a training (measured.ts in the tools), or a check-up
 * (checkups.ts, `checkedText`). Each holds its findings as sentences. An undo was checked by
 * nothing, and found nothing. Null where the text is not a check.
 */
export function findingsOf(checked: string): string[] | null {
  if (checked.trim() === "") return [];
  try {
    const { findings } = JSON.parse(checked) as { findings?: unknown };
    if (!Array.isArray(findings)) return null;
    return findings.filter((each): each is string => typeof each === "string");
  } catch {
    return null;
  }
}

/** The sha256 of a text, in hex, as git writes a commit's hash. */
export async function hexDigestOf(text: string): Promise<string> {
  const hashed = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(hashed)].map((byte) => byte.toString(16).padStart(2, "0")).join("");
}

/**
 * One fingerprint for all the tensors a commit changed, so that a long list can be checked
 * at once (the exported log, "Checking this log"): the sha256, in hex, of the UTF-8 text made
 * of one line for each tensor, `<its name> <its sha256 after>` (or `none` where it went back
 * to the model's own file) and a line feed, the lines in the order of the names' UTF-8 bytes.
 * No part of a commit's hash: what it is made of is in the hash already.
 */
export async function tensorsFingerprint(
  tensors: readonly { name: string; after: string | null }[],
): Promise<string> {
  const encoder = new TextEncoder();
  const byBytes = (a: string, b: string) => {
    const [x, y] = [encoder.encode(a), encoder.encode(b)];
    for (let at = 0; at < Math.min(x.length, y.length); at++) {
      const step = (x[at] as number) - (y[at] as number);
      if (step !== 0) return step;
    }
    return x.length - y.length;
  };
  const lines = [...tensors]
    .sort((a, b) => byBytes(a.name, b.name))
    .map((each) => `${each.name} ${each.after ?? "none"}\n`);
  return await hexDigestOf(lines.join(""));
}

/**
 * A parent of a commit, as its hash is made from it: the parent's own hash; for the first
 * commit of a model, the model on the Hub it was cloned from, by repo and revision; and for a
 * parent committed before commits had a hash, that parent by its name in the records. A
 * commit never takes a hash after the fact, so the chain says where it begins.
 */
export type CommitParent =
  | { hash: string }
  | { hub: string; revision: string }
  | { unhashed: string };

/** Everything a commit's hash is made of (docs/design.md, "Git for weights"). */
export type CommitHashed = {
  parents: CommitParent[];
  kind: string;
  /** Each tensor it changed, by name, with its sha256 after: null where it went back to the model's own file. */
  tensors: { name: string; after: string | null }[];
  /** The digest of what the yes said: the request's digest, base64url. None for a branch's beginning. */
  yes: string | null;
  /** The digest of its tests with their outcomes, as the records keep them. None where none were written. */
  tests: string | null;
  /** The digest of what its check found, as the records keep it. None where nothing checked it. */
  checked: string | null;
  /** When it was committed, in milliseconds since 1970, UTC. */
  time: number;
};

/**
 * The one text a commit's hash is the sha256 of: written in the one fixed way (keys in
 * order, no spaces), so that anyone can make it again from the exported log and check it.
 */
export function hashedText(commit: CommitHashed): string {
  return written({
    v: 1,
    parents: commit.parents,
    kind: commit.kind,
    tensors: commit.tensors.map((each) => ({ name: each.name, after: each.after })),
    yes: commit.yes,
    tests: commit.tests,
    checked: commit.checked,
    time: commit.time,
  });
}
