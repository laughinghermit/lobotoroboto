// A model's commits as rows: what each says of itself, of every age (one made before commits
// had a hash, or before they had tests, among them).

import { shortHash } from "@lobotoroboto/tools/git";
import { some } from "./signed";
import { type Count, countOf, testsLine } from "./tests";

/** The mark and words of one item of a row's status (chain.tsx draws it). */
type Proof = { mark: "ok" | "warn" | "waits" | "back" | null; words: string };

/** What of a commit its row reads. */
type Row = { kind: string; tests?: Count | null };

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
      ? { mark: null, words: commit.kind === "undo" ? "nothing to test" : "No tests" }
      : tests.passed === tests.asked
        ? { mark: "ok", words: testsLine(tests) }
        : { mark: "warn", words: testsLine(tests) },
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

/** What a merge did, in one plain sentence: how many commits came in from which branch. */
export function mergeWords(came: number, called: string): string {
  return `Brought in ${some(came, "commit", "commits")} from ${called}`;
}

/**
 * How a merge's parts came in, for whoever opens it: how many were replaced whole, and how many
 * both branches changed and were combined from both.
 */
export function partsWords(replaced: number, combined: number): string {
  return `${some(replaced, "part", "parts")} replaced whole${combined > 0 ? `, ${some(combined, "part", "parts")} combined from both branches` : ""}.`;
}

/**
 * How a model stands, in the one sentence under its name: how the tests that stand went, as
 * counts in words, nothing said as "0". Its commits and branches are counted beside their tabs,
 * and its tags stand in its About column, so the sentence counts neither again.
 */
export function standsLine(
  tests: { passes: number; fails: number; changed: number } | null | undefined,
): string {
  const asked = tests ? tests.passes + tests.fails + tests.changed : 0;
  if (!tests || asked === 0) return "No tests stand yet: they come with its first change.";
  if (tests.passes === asked) {
    return asked === 1 ? "Its one test passes." : `All ${asked} of its tests pass.`;
  }
  return `Of its ${asked} tests, ${[
    `${tests.passes} pass`,
    ...(tests.fails ? [`${tests.fails} fail`] : []),
    ...(tests.changed ? [`${tests.changed} changed`] : []),
  ]
    .join(", ")
    .replace(/, ([^,]*)$/, " and $1")}.`;
}
