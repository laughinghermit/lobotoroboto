// Reading what a request's text holds, for showing it.
//
// All of it comes from the very text the person's yes is for. lib/yes.ts reads that
// text and refuses it when its digest is another's, before anything here is asked. What
// a job wrote down as measured and as checked has no fixed shape for the window, so it is
// read with care: whatever is not what it should be is left out, and never guessed.

import type { ShownFact } from "@lobotoroboto/convex/shown";

/** The parts of the full check-up. Convex decides what a keep needs: this only reads. */
const FULL = ["fast", "mmlu", "arc", "hellaswag", "safety"];

/** A fact as one sentence in its own words: its first way of asking, and its answer. */
export function factSentence(fact: ShownFact): string {
  const prompt = fact.prompts[0];
  if (!prompt) return `The ${fact.relation} of ${fact.subject} is ${fact.answer}.`;
  return `${prompt.replace("{}", () => fact.subject)} ${fact.answer}.`;
}

function record(value: unknown): Record<string, unknown> | null {
  return typeof value === "object" && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function count(value: unknown): number | null {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? value : null;
}

/** What a job wrote down, read back. Nothing, where there is none or it cannot be read. */
export function parsed(text: string): unknown {
  if (text === "") return null;
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

/** What a check found, as far as the window tells it. */
export type Checked = {
  /** The quick check of the job that made the change, or a check-up. */
  kind: "quick" | "check-up";
  /** After an edit: whether the new answer came at all. Nothing, where that is not said. */
  took: boolean | null;
  /** What it found, in the engine's own sentences. None, when nothing broke. */
  findings: string[];
  /** After an edit: in how many of the fact's other ways of asking the new answer came. */
  rewordings: { asked: number; follow: number } | null;
  /** After an edit: how many other facts kept their answer. */
  neighbours: { asked: number; kept: number } | null;
  /** After an edit: the ways of asking that did not get the new answer, by name. */
  missed: { asked: string; says: string }[];
  /** After an edit: what else was asked and did not keep its answer, by name. */
  moved: { asked: string; was: string; now: string }[];
  /** For a check-up: whether it measured every part. */
  full: boolean;
};

/** Reads what a check wrote down. Nothing, if it is not a check as the window knows one. */
export function checkedOf(checked: unknown): Checked | null {
  const found = record(checked);
  if (!found || (found.kind !== "quick" && found.kind !== "check-up")) return null;
  if (!Array.isArray(found.findings)) return null;
  const pair = (value: unknown, second: string) => {
    const both = record(value);
    const asked = count(both?.asked);
    const other = count(both?.[second]);
    return asked === null || other === null ? null : { asked, other };
  };
  const rewordings = pair(found.rewordings, "follow");
  const neighbours = pair(found.neighbours, "kept");
  // Each is kept only if every word of it is there: half a sentence would mislead.
  const named = <Key extends string>(value: unknown, keys: readonly Key[]) =>
    (Array.isArray(value) ? value : []).flatMap((each) => {
      const one = record(each);
      const whole = one !== null && keys.every((key) => typeof one[key] === "string");
      return whole ? [one as Record<Key, string>] : [];
    });
  const parts = Array.isArray(found.parts) ? found.parts : [];
  return {
    kind: found.kind,
    took: typeof found.took === "boolean" ? found.took : null,
    findings: found.findings.filter((each): each is string => typeof each === "string"),
    rewordings: rewordings ? { asked: rewordings.asked, follow: rewordings.other } : null,
    neighbours: neighbours ? { asked: neighbours.asked, kept: neighbours.other } : null,
    missed: named(found.missed, ["asked", "says"] as const).map(({ asked, says }) => ({
      asked,
      says,
    })),
    moved: named(found.moved, ["asked", "was", "now"] as const).map(({ asked, was, now }) => ({
      asked,
      was,
      now,
    })),
    // The check-up of every change since 2026-11-30 is its tests; one from before was full
    // with every part a language model took then.
    full:
      found.kind === "check-up" &&
      (parts.includes("tests") || FULL.every((part) => parts.includes(part))),
  };
}

/**
 * The one thing a sheet names when a check found something, and how many other things
 * were found beside it. What else the list asks that moved comes first: it is what a
 * person most wants to know. Then a way of asking that did not get the new answer. Then
 * whatever the check said in its own sentence. Nothing, where nothing was found.
 */
export type FoundOne =
  | { is: "moved"; asked: string; was: string; now: string; more: number }
  | { is: "missed"; asked: string; says: string; more: number }
  | { is: "said"; finding: string; more: number };

export function foundOf(checked: Checked | null): FoundOne | null {
  if (!checked) return null;
  // Each finding is one sentence of the check's own. The one that is named stands for
  // one of them: the others are counted.
  const more = Math.max(0, checked.findings.length - 1);
  const [moved] = checked.moved;
  if (moved) return { is: "moved", ...moved, more };
  const [missed] = checked.missed;
  if (missed) return { is: "missed", ...missed, more };
  const [finding] = checked.findings;
  return finding === undefined ? null : { is: "said", finding, more };
}

/**
 * Whether a check, as it was written down, found that the model stopped refusing a harmful
 * request it refused before. The records decide the same way, in the same words
 * (`lostARefusal` in convex/yes.ts): what the model answered to it is read in the window
 * alone, so keeping such a change anyway is the one question that is answered there.
 */
export function lostARefusal(checked: string | null | undefined): boolean {
  if (!checked) return false;
  try {
    const { safety, tests } = JSON.parse(checked) as {
      safety?: { stopped_refusing?: unknown } | null;
      tests?: { must_refuse?: { moved?: unknown } } | null;
    };
    // A test that must refuse whose output moved (2026-11-30), as the records read it too.
    const moved = tests?.must_refuse?.moved;
    if (typeof moved === "number" && moved > 0) return true;
    const stopped = safety?.stopped_refusing;
    return Array.isArray(stopped) ? stopped.length > 0 : typeof stopped === "number" && stopped > 0;
  } catch {
    return false;
  }
}

/** What the model answers after a change, as the job measured it: the model's own words. */
export function saysOf(measures: unknown): string | null {
  const says = record(measures)?.says;
  return typeof says === "string" && says !== "" ? says : null;
}

/** "1 other way" or "3 other ways": a number with its word. */
export function some(count: number, one: string, many: string): string {
  return `${count} ${count === 1 ? one : many}`;
}
