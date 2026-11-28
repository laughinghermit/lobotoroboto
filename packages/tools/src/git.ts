// Git's own words, in one place (docs/design.md, "What it is",
// 2026-11-27): "use git words so developers are familiar". The tools, the window,
// the sheet and the card take their words from here, so that none of them can call one
// thing by two names. What git has no word for keeps the product's own plain word: the yes,
// a test, a check-up, a finding, a fact.
//
// The records keep their own names for what they store ("copy", "undo", "publish"): those
// are names in rows already written, read by a machine. Only what a person or an agent
// reads speaks git.

import type { CommitKind } from "./doctor";

export type { CommitKind };

/** The words, each for one thing. */
export const GIT = {
  /** Bring a model in from the Hub. */
  clone: "clone",
  /** A change kept under the person's yes, after its check: the noun and the verb. */
  commit: "commit",
  /** The heading of a finished change. */
  committed: "Committed",
  /** Made, and waiting for its check or for the person. */
  staged: "staged",
  /** A new commit that lays an earlier one's tensors back. */
  revert: "revert",
  reverted: "Reverted",
  /** The history of a model's commits. */
  log: "log",
  /** What differs between two points. */
  diff: "diff",
  /** A model of its own that began from another at one of its commits. */
  branch: "branch",
  /** A name for a point of the log. */
  tag: "tag",
  /** Bringing another branch's commits in. */
  merge: "merge",
  /** Posting to Hugging Face. */
  push: "push",
  pushed: "Pushed",
  /** A push to a repository of the Hub's for its people to review and merge there. */
  pullRequest: "pull request",
  /** Bringing a model up to a newer revision of its repository on the Hub. */
  pull: "pull",
  /** Where a branch stands. */
  head: "HEAD",
} as const;

/**
 * A commit's kind, in a word: a direct edit and a fine-tuning with LoRA are both commits,
 * so the kind is said beside the word. A forgetting is a teaching held as one, and says so.
 */
export function kindWord(kind: CommitKind, forgot = false): string {
  if (forgot) return "forget";
  switch (kind) {
    case "edit_fact":
      return "fact";
    case "train":
      return "fine-tune";
    case "refuse_less":
      return "refuse less";
    case "refuse_more":
      return "refuse more";
    case "shrink":
      return "shrink";
    case "merge":
      return "merge";
    case "undo":
      return "revert";
    case "copy":
      return "branch";
    case "pull":
      return "pull";
  }
}

/**
 * Which of the four verbs of `docs/design.md` a commit falls under: an edit, a fine-tuning, a
 * change of how it refuses, a shrink and a merge update the weights; a revert and a
 * forgetting delete (`docs/design.md`, "What it is"). A branch is created.
 */
export function verbOf(kind: CommitKind, forgot = false): "update" | "delete" | "create" {
  if (forgot || kind === "undo") return "delete";
  if (kind === "copy") return "create";
  return "update";
}

/** A commit's hash as git shows it: its first seven letters. Nothing for one without. */
export function shortHash(hash: string | null | undefined): string | null {
  return typeof hash === "string" && hash.length >= 7 ? hash.slice(0, 7) : null;
}

/**
 * The words the product used before it spoke git, which nothing a person or an agent reads
 * may use any more for the same things. A test holds the tools' descriptions, the server's
 * instructions and the records' refusals to it.
 */
export const BEFORE_GIT = [/\bcopy_as\b/, /`history`/, /`publish`/] as const;
