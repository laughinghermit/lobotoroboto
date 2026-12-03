// A model's commits as rows: what each says of itself, of every age (one made before commits
// had a hash, or before they had tests, among them).

import { shortHash } from "@lobotoroboto/tools/git";
import { some } from "./signed";
import { countOf } from "./tests";

/** The mark and words of one item of a row's status (chain.tsx draws it). */
type Proof = { mark: "ok" | "warn" | "waits" | "back" | null; words: string };

/** What of a commit its row reads. */
type Row = { kind: string; tests?: { asked: number; passed: number } | null };

/** What a revert says it did: the commit it reverted, by its hash where it has one. */
export function revertedWords(undone: { hash: string | null; goal: string } | undefined): string {
  const its = shortHash(undone?.hash ?? null);
  return `Reverted${its ? ` ${its}` : ""}${undone ? `: ${undone.goal.trim() || "a commit"}` : ""}`;
}

/**
 * A commit row's status: how its tests went, always ("No tests" for one that had none, as a
 * revert or an older commit), then a word where a check found something, and "reverted" where
 * a later commit reverted it. Every commit was approved: that is said inside it, not on some
 * rows only.
 */
export function statusOf(commit: Row, anyway: boolean, reverted: string | null): Proof[] {
  if (commit.kind === "copy") return [];
  const tests = countOf(commit);
  return [
    tests === null
      ? { mark: null, words: "No tests" }
      : tests.passed === tests.asked
        ? { mark: "ok", words: some(tests.asked, "test passes", "tests pass") }
        : { mark: "warn", words: `${tests.asked - tests.passed} of ${tests.asked} changed` },
    ...(anyway ? [{ mark: "warn" as const, words: "a check found something" }] : []),
    ...(reverted ? [{ mark: "back" as const, words: "reverted" }] : []),
  ];
}

/**
 * A commit's square, by the one meaning of each colour: green where its tests pass, amber
 * where a test changed or a check found something, the ink where it has no tests.
 */
export function toneOf(commit: Row, anyway: boolean): "ok" | "warn" | undefined {
  const tests = countOf(commit);
  if (anyway || (tests !== null && tests.passed < tests.asked)) return "warn";
  return tests !== null && commit.kind !== "copy" ? "ok" : undefined;
}

/** The commit an address names, by the beginning of its hash: none where it names none. */
export function openedBy(
  commits: readonly { id: string; hash: string | null }[],
  address: string | undefined,
): string | null {
  if (!address) return null;
  return commits.find((each) => each.hash?.startsWith(address.toLowerCase()))?.id ?? null;
}

/**
 * What a merge did, in one sentence: how many commits came in from which branch, how many parts
 * were replaced whole, and how many both branches changed and were combined from both.
 */
export function mergeWords(
  came: number,
  called: string,
  replaced: number,
  combined: number,
): string {
  return `Brought in ${some(came, "commit", "commits")} from ${called}: ${some(replaced, "part", "parts")} replaced whole${combined > 0 ? `, ${some(combined, "part", "parts")} combined from both branches` : ""}`;
}
