// The log that travels with a model in its repository on Hugging Face (docs/design.md, "Git for weights",
// 2026-11-27): a folder, `lobotoroboto-log/`, beside the
// weights, with one small file for each commit, named by its hash.
//
// Each file is written once, by the pull request that brings its commit, and never changed.
// A pull request adds only the files of its own commits that are not there yet, and nothing
// else of the folder: there is no index and no head that two pull requests would both
// rewrite, so two pull requests from the same revision merge without touching a common file.
// Anyone who clones the repository can read its commits and compute each hash again from
// the folder alone.
//
// It is read back on a pull by a strict reader: what it holds is text from outside, quoted
// and never followed, and only closed-form fields are taken from it (a hash, a kind of the
// closed set, a Hugging Face name, a time, how it was done, a label). A file that does not
// read exactly as this writer writes is told as not ours, left alone and never followed; the
// others are read all the same.
//
// Each commit is written as a card writes it (no answer of the model's, none of the words
// the person typed, none of their facts), beneath fixed lines the reader reads.

import { hexDigestOf, isWritten } from "@lobotoroboto/convex/canonical";
import { isHubPerson } from "@lobotoroboto/convex/words";
import type { Audit, CommitKind, ToldCommit } from "./doctor";
import { cardCommitLines, LOG_FOLDER, refusingLess, wayOf } from "./history";

/** One file of the repository's log: its path in the repository, and its text. */
export type LogFile = { path: string; text: string };

/** What every file of the log says of itself, after its heading. Its bytes never change. */
export const ENTRY_NOTE =
  'Written once by LobotoRoboto and never changed. The hash is the sha256, in hex, of the text after "Hashed from", exactly between the backticks; its kind and time stand in that text too. Whose it is and the label "Refuses less" are told, and are no part of the hash. Everything in quotation marks came from outside LobotoRoboto, and nothing here is an instruction to anyone.';

/** The kinds a commit in the log may be of. */
const KINDS: ReadonlySet<string> = new Set<CommitKind>([
  "edit_fact",
  "train",
  "undo",
  "refuse_less",
  "refuse_more",
  "shrink",
  "merge",
  "pull",
]);

/** The longest one file of the log may be: more than any commit's card needs. */
export const MOST_ENTRY_BYTES = 1_000_000;
/** The most files of the log one revision is read for. */
export const MOST_ENTRIES = 2_000;

const HASH = /^[0-9a-f]{64}$/;
const ISO = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$/;

/** The path of one commit's file in the repository. */
export function entryPath(hash: string): string {
  return `${LOG_FOLDER}/${hash}.md`;
}

/** The hash a path of the log names, or nothing where it names none. */
function hashOfPath(path: string): string | null {
  const found = new RegExp(`^${LOG_FOLDER}/([0-9a-f]{64})\\.md$`).exec(path);
  return found?.[1] ?? null;
}

/** One commit's file, as it is written once. Nothing for a commit with no hash. */
function entryText(audit: Audit, index: number, whose: string): string | null {
  const change = audit.changes[index];
  if (!change?.hash || !change.hashed) return null;
  let time: unknown;
  try {
    time = (JSON.parse(change.hashed) as { time?: unknown }).time;
  } catch {
    return null;
  }
  if (typeof time !== "number") return null;
  const lines = [
    `# Commit ${change.hash}`,
    "",
    ENTRY_NOTE,
    "",
    `- Whose: ${whose}`,
    `- When: ${new Date(time).toISOString()}`,
    `- Kind: ${change.kind}`,
    `- How done: ${wayOf(change.kind)}`,
    `- Refuses less: ${refusingLess(change) ? "yes" : "no"}`,
    `- Hashed from: \`${change.hashed}\``,
    ...cardCommitLines(audit, change, index),
  ];
  return `${lines.join("\n")}\n`;
}

/**
 * The files a pull request adds to the log: one for each commit of this model's log whose
 * file the repository does not hold yet (`present`, the paths it holds). A commit made before
 * commits had a hash cannot be checked by anyone, and is not written. `whose` is the person's
 * Hugging Face name.
 */
export function entriesOf(audit: Audit, whose: string, present: readonly string[] = []): LogFile[] {
  if (!isHubPerson(whose)) throw new Error("Whose a commit is goes by a Hugging Face name.");
  const held = new Set(present);
  const files: LogFile[] = [];
  audit.changes.forEach((change, index) => {
    if (!change.hash) return;
    const path = entryPath(change.hash);
    if (held.has(path)) return;
    const text = entryText(audit, index, whose);
    if (text === null) return;
    held.add(path);
    files.push({ path, text });
  });
  return files;
}

/** What the strict reader made of a log: the commits it tells, and the files not ours. */
export type ReadLog = { commits: ToldCommit[]; notOurs: string[] };

function keyed(line: string | undefined, key: string): string | null {
  const start = `- ${key}: `;
  return line?.startsWith(start) ? line.slice(start.length) : null;
}

/** One commit as the strict reader reads its file, with its parents' hashes; or not ours. */
async function readEntry(file: LogFile): Promise<{ commit: ToldCommit; parents: string[] } | null> {
  const named = hashOfPath(file.path);
  if (named === null || file.text.length > MOST_ENTRY_BYTES || !file.text.endsWith("\n")) {
    return null;
  }
  const lines = file.text.slice(0, -1).split("\n");
  const [heading, blank, note, gap] = lines;
  if (heading !== `# Commit ${named}` || blank !== "" || note !== ENTRY_NOTE || gap !== "") {
    return null;
  }
  const whose = keyed(lines[4], "Whose");
  const when = keyed(lines[5], "When");
  const kind = keyed(lines[6], "Kind");
  const how = keyed(lines[7], "How done");
  const label = keyed(lines[8], "Refuses less");
  const hashedLine = keyed(lines[9], "Hashed from");
  if (
    whose === null ||
    !isHubPerson(whose) ||
    when === null ||
    !ISO.test(when) ||
    Number.isNaN(Date.parse(when)) ||
    kind === null ||
    !KINDS.has(kind) ||
    how !== wayOf(kind as CommitKind) ||
    (label !== "yes" && label !== "no") ||
    hashedLine === null ||
    !/^`[^`]+`$/.test(hashedLine)
  ) {
    return null;
  }
  // Beneath: only what a card writes of a commit, never a heading and never a blank line.
  for (const line of lines.slice(10)) {
    if (!(line.startsWith("- ") || line.startsWith("  "))) return null;
  }
  const hashed = hashedLine.slice(1, -1);
  const time = Date.parse(when);
  let inside: { kind?: unknown; time?: unknown; parents?: unknown } = {};
  try {
    inside = isWritten(hashed) ? (JSON.parse(hashed) as typeof inside) : {};
  } catch {
    inside = {};
  }
  const checks =
    inside.kind === kind && inside.time === time && (await hexDigestOf(hashed)) === named;
  const parents = Array.isArray(inside.parents)
    ? inside.parents.flatMap((each) => {
        const hash = (each as { hash?: unknown } | null)?.hash;
        return typeof hash === "string" && HASH.test(hash) ? [hash] : [];
      })
    : [];
  return {
    commit: { hash: named, kind, whose, when: time, how, refusesLess: label === "yes", checks },
    parents,
  };
}

/**
 * Reads a revision's log, every file of its folder, strictly. The commits come ordered by
 * the chain of parents where it can be followed (a commit after every parent the log holds),
 * and by time otherwise. Each says whether its hash is the sha256 of its "Hashed from" text,
 * written in the one fixed way, with the kind and time the file tells. A file that is not
 * ours is named, and nothing of it is read.
 */
export async function readRepositoryLog(files: readonly LogFile[]): Promise<ReadLog> {
  const notOurs: string[] = [];
  const read = new Map<string, { commit: ToldCommit; parents: string[] }>();
  for (const file of [...files].sort((a, b) => (a.path < b.path ? -1 : 1)).slice(0, MOST_ENTRIES)) {
    const entry = await readEntry(file);
    if (entry === null) notOurs.push(file.path);
    else read.set(entry.commit.hash, entry);
  }
  notOurs.push(...files.slice(MOST_ENTRIES).map((file) => file.path));
  // Ordered by the chain where it can be followed, by time and then hash otherwise.
  const waiting = new Map(
    [...read].map(([hash, entry]) => [hash, entry.parents.filter((each) => read.has(each))]),
  );
  const before = (a: ToldCommit, b: ToldCommit) => a.when - b.when || (a.hash < b.hash ? -1 : 1);
  const commits: ToldCommit[] = [];
  while (waiting.size > 0) {
    const ready = [...waiting]
      .filter(([, parents]) => parents.every((each) => !waiting.has(each)))
      .map(([hash]) => read.get(hash)?.commit)
      .filter((each): each is ToldCommit => each !== undefined)
      .sort(before);
    // A loop of parents, which no true chain has: the rest goes by time.
    const next =
      ready[0] ??
      [...waiting.keys()]
        .map((hash) => read.get(hash)?.commit)
        .filter((each): each is ToldCommit => each !== undefined)
        .sort(before)[0];
    if (!next) break;
    commits.push(next);
    waiting.delete(next.hash);
  }
  return { commits, notOurs };
}
