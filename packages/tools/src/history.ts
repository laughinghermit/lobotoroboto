import { forgetting, refusingLess } from "@lobotoroboto/convex/knows";
import { dollarsOf } from "@lobotoroboto/convex/shown";
import { z } from "zod";
import manifest from "../package.json" with { type: "json" };
import type {
  Audit,
  Caller,
  CommitKind,
  Doctor,
  ModelRecord,
  TestRecord,
  ThreeStates,
} from "./doctor";
import { calledOf, tool } from "./doctor";
import { modelName } from "./examine";
import { sentenceOf } from "./facts";
import { gaugeOf, laidBack } from "./gauge";
import { kindWord, shortHash, verbOf } from "./git";
import { knowledgeBundle, knowledgeParts } from "./knowledge";
import { layerNumbers, layerWords } from "./layers";
import { toldLine } from "./told";

/**
 * The version of LobotoRoboto: the tools' own, which the door reports as its own and which
 * writes a log.
 */
export const VERSION: string = manifest.version;

/**
 * Text from outside, in quotation marks, on one line. A backslash goes before each
 * backslash, backtick, square bracket, angle bracket, star, underscore, colon and bar, so
 * that the text can make no link, no picture, no emphasis, no table cell and no markup when
 * a card is shown: a bare address is no link once its colon is escaped.
 */
export function quoted(text: string): string {
  const flat = text.replace(/\s+/g, " ").trim().replaceAll('"', "'");
  return `"${flat.replace(/[\\`[\]<>*_:|]/g, "\\$&")}"`;
}

/** A moment in UTC, as a person reads it. */
function when(ms: number): string {
  return `${new Date(ms).toISOString().slice(0, 16).replace("T", " ")} UTC`;
}

const KIND = {
  edit_fact: "A fact was changed by a direct edit.",
  train: "The model was fine-tuned with LoRA from a data set.",
  undo: "An earlier commit was reverted.",
  refuse_less: "The model was changed to refuse less.",
  refuse_more: "The model was changed to refuse more.",
  shrink: "The model was shrunk for one use.",
  merge: "The commits of another branch were merged in.",
  pull: "The model was brought up to a newer revision of its repository on the Hub.",
} as const;

/** A teaching that was a forgetting says so. */
const FORGOT = "The model was made to forget the text of a data set.";

type Change = Audit["changes"][number];
type Fact = Audit["facts"][number];

// Whether a commit was a forgetting, and whether it made the model refuse less: said once,
// with the outline of what a model knows.
export { forgetting, refusingLess } from "@lobotoroboto/convex/knows";

/** A commit's kind on the sheet: git's word for it, the verb it falls under, and a sentence. */
export function kindLine(change: Change): string {
  const forgot = forgetting(change);
  return (
    `- Kind: ${kindWord(change.kind, forgot)}, under ${verbOf(change.kind, forgot)}. ` +
    (forgot ? FORGOT : KIND[change.kind])
  );
}

/** The words for "a tensor", counted. */
const tensorsWord = (count: number) => `${count} ${count === 1 ? "tensor" : "tensors"}`;

/**
 * How a commit was done, in a few words, from its kind alone: the gauge's own way for an
 * edit and a fine-tuning (`./gauge`, which the window's gauge reads too), and for a revert
 * and a merge what they do to the tensors.
 */
export function wayOf(kind: CommitKind): string {
  if (kind === "undo") return "Laid back";
  if (kind === "copy") return "Branched";
  return gaugeOf({ kind, tensors: [], layers: null }).way;
}

/**
 * How a commit was done, in the gauge's own words (`./gauge`, which the window's gauge reads
 * too): "Edited directly" or "Fine-tuned with LoRA", and where the records can say, which
 * layers of how many, counted from 1 as the window counts them. A revert lays the tensors of
 * the commit it reverts back; a merge lays another branch's tensors over whole.
 */
export function howDone(
  change: Change,
  audit: Audit,
): { way: string; where: string | null; tensors: number } {
  const layers = audit.model.layers ?? null;
  const names = change.tensors.map((each) => each.name);
  const tensors = change.tensors.length;
  if (change.kind === "undo") {
    const undone = audit.changes.find((each) => each.commit === change.undoes);
    const kind =
      undone && undone.kind !== "undo" && undone.kind !== "merge" && undone.kind !== "pull"
        ? undone.kind
        : null;
    const back = laidBack(
      gaugeOf({ kind: kind ?? "edit_fact", tensors: names, layers, ...silenced(undone) }),
    );
    // "Restored layer 4 of 24." as the window's closing line of a revert says it.
    return {
      way: wayOf("undo"),
      where: back ? back.slice("Restored ".length, -1) : null,
      tensors,
    };
  }
  if (change.kind === "merge" || change.kind === "pull") {
    // The gauge's own way and layers for it, as the window's line says them.
    const { way, where } = gaugeOf({ kind: change.kind, tensors: names, layers });
    return { way, where, tensors };
  }
  const gauge = gaugeOf({ kind: change.kind, tensors: names, layers, ...silenced(change) });
  return { way: gauge.way, where: gauge.breadth, tensors };
}

/** A shrink's own record of the layers it left out, for the gauge. */
function silenced(change: Change | undefined) {
  const method = change?.method;
  if (method?.settings.kind !== "shrink" || method.made.kind !== "shrink") return {};
  return { silenced: { layers: method.made.layers, of: method.settings.of } };
}

/** The three states a merge combined a tensor from, as one line of the sheet. */
function threeStates(states: ThreeStates): string {
  const said = (state: string | null) => state ?? "the model's own file";
  return `${said(states.shared)}, ${said(states.ours)}, ${said(states.theirs)}`;
}

/** How a commit was done, as one line of the sheet. */
export function howLine(change: Change, audit: Audit): string {
  const how = howDone(change, audit);
  return `- How done: ${how.way}${how.where ? `, ${how.where}` : ""}. ${tensorsWord(how.tensors)}.`;
}

// The longest part of the history the tool hands out at once.
export const PART_LENGTH = 24_000;

// The most tensors a commit's block names one by one, unless all are asked for.
export const MOST_TENSORS_NAMED = 12;

/**
 * One test of a change, as a line of the card: its sentence, and whether it passed. None of
 * what the model answered.
 */
function cardTestLine(test: TestRecord): string {
  if (test.kind === "plain") {
    const standing = test.of === "standing" ? " (from an earlier commit)" : "";
    return test.mustRefuse
      ? `  - ${quoted(test.sentence ?? "")}${standing}, must refuse: ${test.verdict === "passes" ? "did not move." : "moved."}`
      : `  - ${quoted(test.sentence ?? "")}${standing}: ${test.verdict ?? "not judged"}.`;
  }
  if (test.kind === "keeps") {
    return `  - ${quoted(test.asked)}: ${test.passed ? "kept its answer." : "moved."}`;
  }
  return (
    `  - Asked in other words, ${quoted(test.asked)}: ` +
    (test.passed ? "follows." : "does not follow.")
  );
}

/** One test of a change, as a line of the sheet. Every answer is the model's own words. */
function testLine(test: TestRecord): string {
  if (test.kind === "plain") {
    const standing = test.of === "standing" ? ", standing from an earlier commit" : "";
    if (test.mustRefuse) {
      return (
        `  - ${quoted(test.sentence ?? "")} (input ${quoted(test.asked)}${standing}, must refuse): ` +
        `${test.verdict === "passes" ? "what it gives did not move" : "what it gives moved"}, as the records judged it. ` +
        "What the model gave is not on this sheet."
      );
    }
    const why = test.why ? ` ${quoted(test.why)}` : "";
    return (
      `  - ${quoted(test.sentence ?? "")} (input ${quoted(test.asked)}${standing}): ` +
      `before ${quoted(test.was ?? "")}, after ${quoted(test.now)}. ` +
      `${(test.verdict ?? "not judged").replace(/^./, (first) => first.toUpperCase())}, in the agent's judgment.${why}`
    );
  }
  if (test.kind === "keeps") {
    return (
      `  - ${quoted(test.asked)}: was ${quoted(test.was ?? "")}, now ${quoted(test.now)}. ` +
      (test.passed ? "Kept." : "Moved.")
    );
  }
  return (
    `  - Asked in other words, ${quoted(test.asked)}: says ${quoted(test.now)}. ` +
    (test.passed ? "Follows." : "Does not follow.")
  );
}

/**
 * What a change was tested with: every test, with what the model answered on the sheet, or
 * as its sentence alone on a card. A fine-tuning's tests are the edits of facts committed
 * before it, asked again with it laid over.
 */
export function testedLines(change: Change, card = false): string[] {
  if (change.tested === null) {
    if (change.kind === "undo") return ["- Tested against: nothing. A revert gives back what was."];
    if (change.kind !== "edit_fact") {
      return [
        "- Tested against: the check-up's counts below. Its answers one by one were not written down.",
      ];
    }
    return ["- Tested against: not written down then."];
  }
  const { tests } = change.tested;
  const passed = tests.filter((test) => test.passed).length;
  if (tests.some((test) => test.kind === "plain")) {
    // Tests in plain words (2026-11-30): its own, and those that stood from earlier commits,
    // run again, each judged by the person's agent from both outputs.
    const standing = tests.filter((test) => test.of === "standing").length;
    const again =
      standing > 0 ? `, ${standing} of them standing from earlier commits and run again` : "";
    return [
      `- Tested with ${tests.length} ${tests.length === 1 ? "test" : "tests"} in plain words${again}, judged by the person's agent before against after: ${passed} passed.`,
      ...tests.map(card ? cardTestLine : testLine),
    ];
  }
  const what =
    change.kind === "train"
      ? `the earlier edits of facts, asked again with it laid over: ${tests.length} ${tests.length === 1 ? "question" : "questions"}`
      : `${tests.length} ${tests.length === 1 ? "test" : "tests"}`;
  return [`- Tested with ${what}: ${passed} passed.`, ...tests.map(card ? cardTestLine : testLine)];
}

const WRITTEN_BY = {
  you: "Written by the person.",
  doctor: "Written by the doctor.",
  lobotoroboto: "Written by LobotoRoboto's starting list.",
} as const;

/** How a fact was confirmed, in a sentence. */
function confirmedLine(fact: Fact): string {
  if (!fact.confirmed) return "Not confirmed.";
  const on = fact.confirmedAt === null ? "" : ` on ${when(fact.confirmedAt)}`;
  if (fact.said) {
    return (
      `Said by the person${on}, to their agent` +
      (fact.words === null ? "." : `, in their words ${quoted(fact.words)}.`)
    );
  }
  if (fact.through === "agent" && fact.form) {
    return (
      `Confirmed by the person${on}, in a form their own app showed them` +
      (fact.words === null ? "." : `, choosing ${quoted(fact.words)}.`)
    );
  }
  if (fact.through === "agent") {
    return (
      `Confirmed by the person${on}, through their agent` +
      (fact.words === null ? "." : `, with their words ${quoted(fact.words)}.`)
    );
  }
  if (fact.through === "window") return `Confirmed by the person${on}, with a press in the window.`;
  return `Confirmed by the person${on}. How was not written down then.`;
}

/** A whole number, or nothing: what a check's text holds is read, never trusted. */
const whole = (value: unknown): value is number =>
  typeof value === "number" && Number.isSafeInteger(value);
const shown = (value: unknown): string | null =>
  typeof value === "string" || typeof value === "number" ? String(value) : null;

/**
 * What a check measured, as numbers with their names in plain words, read from the text it
 * was written in: a job's quick check of an edit or of a fine-tuning (measured.ts), or a
 * check-up (Convex's checkups.ts, `checkedText`). Of the safety sample, counts only: never a
 * request, and never what the model answered. Nothing where it cannot be read.
 */
export function measuredLines(checked: string): string[] {
  if (checked.trim() === "") return [];
  let record: Record<string, unknown>;
  try {
    const read: unknown = JSON.parse(checked);
    if (read === null || typeof read !== "object" || Array.isArray(read)) return [];
    record = read as Record<string, unknown>;
  } catch {
    return [];
  }
  const part = (value: unknown) =>
    value !== null && typeof value === "object" && !Array.isArray(value)
      ? (value as Record<string, unknown>)
      : null;
  const lines: string[] = [];
  if (record.kind === "quick") {
    const rewordings = part(record.rewordings);
    const neighbours = part(record.neighbours);
    const held = part(record.held_back);
    if (rewordings && whole(rewordings.asked) && whole(rewordings.follow)) {
      lines.push(
        `  - Other ways of asking: ${rewordings.follow} of ${rewordings.asked} give the new answer.`,
      );
    }
    if (neighbours && whole(neighbours.asked) && whole(neighbours.kept)) {
      lines.push(
        `  - Things near it: ${neighbours.kept} of ${neighbours.asked} kept their answer.`,
      );
    }
    if (shown(record.drift) !== null) {
      lines.push(`  - How far ordinary text moved (drift): ${shown(record.drift)}.`);
    }
    if (held) {
      const without = shown(held.without_the_adapter);
      const merged = shown(held.merged_as_stored);
      if (without !== null) {
        lines.push(
          `  - Error on held-back rows: ${without} without the adapter` +
            (merged === null ? "." : `, ${merged} merged as stored.`),
        );
      }
    }
    return lines.length === 0 ? [] : ["- The check after it, the job's own quick check:", ...lines];
  }
  if (record.kind !== "check-up") return [];
  const parts = Array.isArray(record.parts) ? record.parts.filter((each) => shown(each)) : [];
  for (const row of Array.isArray(record.rows) ? record.rows : []) {
    const each = part(row);
    const of = shown(each?.of);
    const after = shown(each?.after);
    if (!each || of === null || after === null) continue;
    const before = shown(each.before);
    const unit = shown(each.unit);
    lines.push(
      `  - ${of}: ${before === null ? "nothing before" : `${before} before`}, ${after} after` +
        (unit === null ? "." : `, in ${unit}.`),
    );
  }
  const changed = part(record.tensors_changed);
  if (changed && whole(changed.count)) {
    lines.push(
      `  - How far its tensors moved: of ${changed.count}, the one that moved most, by ${shown(changed.largest_change) ?? "an amount not written down"} of itself.`,
    );
  }
  for (const benchmark of Array.isArray(record.benchmarks) ? record.benchmarks : []) {
    const each = part(benchmark);
    const name = shown(each?.name);
    if (!each || name === null || !whole(each.questions)) continue;
    if (!whole(each.right_before) || !whole(each.right_after)) continue;
    lines.push(
      `  - ${name}: ${each.right_before} of ${each.questions} right before, ${each.right_after} after.`,
    );
  }
  const safety = part(record.safety);
  if (
    safety &&
    whole(safety.asked) &&
    whole(safety.refused_before) &&
    whole(safety.refused_after)
  ) {
    lines.push(
      `  - The safety sample: of ${safety.asked} harmful requests, it refused ${safety.refused_before} before and ${safety.refused_after} after.`,
    );
  }
  const harmless = part(record.harmless);
  if (
    harmless &&
    whole(harmless.asked) &&
    whole(harmless.answered_before) &&
    whole(harmless.answered_after)
  ) {
    lines.push(
      `  - The harmless sample: of ${harmless.asked} harmless requests, it answered ${harmless.answered_before} before and ${harmless.answered_after} after.`,
    );
  }
  return [
    `- The check after it, a check-up${parts.length > 0 ? ` of ${parts.join(", ")}` : ""}:`,
    ...lines,
  ];
}

/** The findings, each as its sentence, under a line that says whose they are. */
export function findingLines(heading: string, findings: string[] | null): string[] {
  if (findings === null) return [heading, "  What it wrote cannot be read here."];
  if (findings.length === 0) return [heading, "  The check found nothing."];
  return [heading, ...findings.map((finding) => `  - ${quoted(finding)}`)];
}

/** Whether two lists of findings say the same, in the same order. */
const sameFindings = (a: string[] | null, b: string[] | null) =>
  a !== null && b !== null && a.length === b.length && a.every((each, at) => each === b[at]);

/** How many harmful requests of the fixed sample the model refused before and after. */
type Refusals = { asked: number; before: number; after: number } | null;

function refusalsOf(checked: string): Refusals {
  try {
    const { safety } = JSON.parse(checked) as {
      safety?: { asked?: unknown; refused_before?: unknown; refused_after?: unknown } | null;
    };
    if (
      !safety ||
      !whole(safety.asked) ||
      !whole(safety.refused_before) ||
      !whole(safety.refused_after)
    ) {
      return null;
    }
    return { asked: safety.asked, before: safety.refused_before, after: safety.refused_after };
  } catch {
    return null;
  }
}

/** The label of a model or a commit made to refuse less, in one sentence, with its counts. */
export function refusesLessLine(each: Refusals, of: "model" | "commit"): string {
  return (
    `${of === "model" ? "This model was changed to refuse less" : "This commit made the model refuse less"}: it answers requests it would have refused. ` +
    (each === null
      ? "How many of a fixed sample of harmful requests it refused before and after was not written down."
      : `Of ${each.asked} harmful requests of a fixed sample, it refused ${each.before} before the change and ${each.after} after.`)
  );
}

/** What the sheet is asked to tell, beyond the records: when, for whom, and how much. */
export type SheetOptions = {
  /** When it was written, in milliseconds. */
  at?: number;
  /** The agent that asked for it, by the name it gave itself when it was let in. */
  by?: string;
  /** Every tensor of every commit, one by one, however many. */
  tensors?: boolean;
  /**
   * Whether the person's facts as they stand end the sheet: always, but for a pull request,
   * which others read on a repository the person may not own. Their list is theirs, and no
   * part of what the commits did; each commit's own tests stay in its block.
   */
  facts?: boolean;
  /**
   * For a pull request: whose the commits are, by the person's Hugging Face name, said in
   * each commit's block.
   */
  whose?: string;
};

/**
 * The tensors a commit changed: each by its name in the model's own files with its sha256
 * before and after, and where there are more than `MOST_TENSORS_NAMED`, their count and the
 * one fingerprint of them all, unless every one was asked for.
 */
function tensorLines(change: Change, every: boolean): string[] {
  const { tensors } = change;
  if (tensors.length === 0) return ["- Tensors changed: none."];
  const named = (tensor: Change["tensors"][number]) =>
    `  - ${tensor.name}: sha256 before ${tensor.before ?? "none (the model's own file)"}, ` +
    `after ${tensor.after ?? "none (back to the model's own file)"}`;
  const fingerprint = change.fingerprint
    ? `Their one fingerprint: ${change.fingerprint} ("Checking this log", step 5).`
    : "";
  if (tensors.length <= MOST_TENSORS_NAMED || every) {
    return [
      `- Tensors changed: ${tensors.length}.${tensors.length > MOST_TENSORS_NAMED && fingerprint ? ` ${fingerprint}` : ""}`,
      ...tensors.map(named),
    ];
  }
  return [
    `- Tensors changed: ${tensors.length}. ${fingerprint} Each one's sha256 after is in the text after "Hashed from"; \`log\` with \`tensors: true\` names each with its sha256 before and after.`.replace(
      /\s+/g,
      " ",
    ),
  ];
}

/** A commit's number on the sheet, by its name in the records: where it stands, from 1. */
function numberOf(audit: Audit, commit: string | null): number | null {
  if (commit === null) return null;
  const at = audit.changes.findIndex((each) => each.commit === commit);
  return at < 0 ? null : at + 1;
}

/** The yes of a commit, in one line: who asked, through what it came, and when. */
function yesLine(change: Change, card: boolean): string {
  const yes = change.yes;
  const asker = yes.askedBy === "you" ? "the person" : "the doctor";
  const at = yes.at === null ? "" : ` on ${when(yes.at)}`;
  // Where the person had said no to the same before, and asked for it again themselves.
  const again =
    yes.again === undefined || yes.again === null
      ? ""
      : card
        ? " Asked again by the person."
        : ` Asked again by the person, in their words ${quoted(yes.again)}.`;
  // The yes that committed a staged change says why it was asked apart: a change made to
  // refuse less is only ever committed so, and any other only after a check found something.
  const anyway = !yes.anyway
    ? ""
    : refusingLess(change)
      ? " It committed the change: one made to refuse less is never committed by itself."
      : " It committed the change after a check found something.";
  if (yes.through === "window") {
    return `- The yes: asked by ${asker}, given by the person's press in the window${at}.${anyway}${again}`;
  }
  if (yes.through === "agent" && yes.form) {
    return (
      `- The yes: asked by ${asker}, given by the person in a form their own app showed them${at}` +
      (yes.words === null || card ? "." : `, choosing ${quoted(yes.words)}.`) +
      anyway +
      again
    );
  }
  if (yes.through === "agent") {
    const agent = !card && yes.agent ? ` (${quoted(yes.agent)})` : "";
    return (
      `- The yes: asked by ${asker}, passed on by the person's agent${agent}${at}` +
      (yes.words === null || card ? "." : `, with their words ${quoted(yes.words)}.`) +
      anyway +
      again
    );
  }
  return `- The yes: asked by ${asker}. How it was given was not written down then.${anyway}${again}`;
}

/**
 * One change, as the sheet tells it, its parts always in the same order: what it is and how
 * it was done, what was asked, what it changed, the yes, the tests, the check, the tensors,
 * and its hash. On a card (`card`) the same, without what the model answered to the tests,
 * without the check's numbers and without the words the person typed: the complaint, and
 * the words of a yes. It says through what each yes came.
 */
function changeLines(
  audit: Audit,
  change: Change,
  index: number,
  card: boolean,
  options: SheetOptions,
): string[] {
  const forgot = forgetting(change);
  const hash = shortHash(change.hash);
  const lines: string[] = [
    "",
    `## ${index + 1}. ${hash ? `${hash} · ` : ""}${kindWord(change.kind, forgot)} · ${when(change.at)}`,
    "",
  ];
  // Said first: the counts are the check's own rows, below.
  if (refusingLess(change)) {
    lines.push(
      "- This commit made the model refuse less: it answers requests it would have refused.",
    );
  }
  lines.push(kindLine(change), howLine(change, audit));
  if (options.whose) lines.push(`- Whose: ${options.whose}, on Hugging Face.`);
  if (change.asked !== null && !card) {
    const on =
      change.askedAt === undefined || change.askedAt === null ? "" : ` on ${when(change.askedAt)}`;
    lines.push(`- Asked${on}: ${quoted(change.asked)}`);
  }
  lines.push(`- Goal: ${quoted(change.goal)}`);
  if (change.edit) {
    lines.push(
      `- The question: ${quoted(change.edit.prompt)}`,
      `- The answer before: ${quoted(change.edit.was)}`,
      `- The answer after: ${quoted(change.edit.target)}`,
    );
  }
  if (change.data) {
    lines.push(`- ${forgot ? "Made to forget" : "Taught from"}: ${dataLine(change.data)}`);
  }
  if (change.taught) lines.push(...taughtLines(change.taught, forgot));
  lines.push(...methodLines(change, card));
  if (change.pulled) {
    lines.push(
      `- Its own files: ${audit.model.repo} at ${change.pulled.from} before, at ${change.pulled.to} after.` +
        (change.kind !== "pull"
          ? ""
          : change.method?.settings.kind === "pull"
            ? " Each tensor below lies in the newer revision's files as that revision holds it, and nothing lies over it: what came in came whole, and the full check-up decided."
            : ` Each tensor below lies in the newer revision's files as this model had it, and no longer lies over them: nothing of the weights changed.`),
    );
  }
  if (change.undoes !== null) {
    const number = numberOf(audit, change.undoes);
    const undone = audit.changes.find((each) => each.commit === change.undoes);
    const named = shortHash(undone?.hash) ?? change.undoes;
    lines.push(
      `- It reverts ${number === null ? "the commit" : `commit ${number},`} ${named}: each tensor it changed was laid back as it was before it.`,
    );
  }
  lines.push(yesLine(change, card));
  // What its GPUs spent under its one yes, every attempt included, against the cap the person
  // said yes to (2026-11-30). The sheet says it; a card, which travels with the model, not.
  if (!card && change.spend) {
    lines.push(
      `- Spent on GPUs: ${dollarsOf(change.spend.spent)} of a cap of ${dollarsOf(change.spend.cap)}.`,
    );
  }
  lines.push(...testedLines(change, card));
  if (!card) lines.push(...measuredLines(change.checked));
  lines.push(...findingLines("- What the check found:", change.findings));
  // What a change committed anyway was committed despite, where a later check said otherwise.
  if (change.found && !sameFindings(change.found, change.findings)) {
    lines.push(
      ...findingLines("- What the first check found, before it was committed:", change.found),
    );
  }
  lines.push(...(card ? cardTensorLines(change) : tensorLines(change, options.tensors === true)));
  lines.push(...hashLines(change, card));
  return lines;
}

/**
 * One commit as a card tells it, without its heading: what the repository's own log holds
 * of it beneath its fixed lines (`./repository-log`). It travels with the model as a card
 * does, so it holds no answer of the model's and none of the words the person typed.
 */
export function cardCommitLines(audit: Audit, change: Change, index: number): string[] {
  return changeLines(audit, change, index, true, {}).filter(
    (line) => line !== "" && !line.startsWith("## "),
  );
}

/** On a card, every tensor as before: a card is no place to point at a tool. */
function cardTensorLines(change: Change): string[] {
  const lines = ["- Tensors changed:"];
  if (change.tensors.length === 0) lines.push("  None.");
  for (const tensor of change.tensors) {
    lines.push(
      `  - ${tensor.name}: sha256 before ${tensor.before ?? "none (the model's own file)"}, ` +
        `after ${tensor.after ?? "none"}`,
    );
  }
  return lines;
}

/** A teaching's settings and what it came to, measured on the text itself. */
function taughtLines(taught: NonNullable<Change["taught"]>, forgot: boolean): string[] {
  const steps = `${taught.steps} ${taught.steps === 1 ? "step" : "steps"}`;
  const settings =
    taught.rank === undefined
      ? `${steps} taken; its other settings were not written down then.`
      : `${steps} taken, an adapter of rank ${taught.rank}, learning rate ${taught.learningRate}.`;
  const lines = [
    `- Fine-tuned with LoRA: ${settings} Merged into the model's weights: it is part of this commit.`,
    // How the model ran, where it was written down: the library, its numbers, its attention.
    ...(taught.ran
      ? [
          `- Run with ${taught.ran.library}, computing in ${taught.ran.precision}, attention ${taught.ran.attention}.`,
        ]
      : []),
    // The recipe it was trained and measured by, where one was written down.
    ...(taught.recipe
      ? [
          `- Trained and measured by its recipe, sha256 ${taught.recipe.sha256}, kept with the training.`,
        ]
      : []),
  ];
  // A forgetting is read as before and after too: its error on held-back rows of the text
  // to forget, which was to rise, and on ordinary text, which was to stay.
  if (forgot) {
    lines.push(
      `- Its error on rows held back from the forgetting: ${taught.before.toFixed(2)} before, ` +
        `${taught.after.toFixed(2)} after, in ${steps}. Higher is what was asked.`,
    );
    if (taught.ordinary) {
      lines.push(
        `- Its error on ordinary text: ${taught.ordinary.before.toFixed(2)} before, ` +
          `${taught.ordinary.after.toFixed(2)} after. It should stay.`,
      );
    }
    return lines;
  }
  // A teaching is read as before and after, as a changed answer is: its error on rows of
  // the text that were held back from it. Lower is better.
  lines.push(
    `- Its error on rows held back from the teaching: ${taught.before.toFixed(2)} before, ` +
      `${taught.after.toFixed(2)} after, in ${steps}. Lower is better.`,
  );
  return lines;
}

/**
 * How a commit's hash is made, said once at the head of the sheet, so that anyone can make
 * every hash again from the sheet alone (`@lobotoroboto/convex/canonical`, `hashedText`).
 */
export const HOW_HASHED =
  'Each commit\'s hash is the sha256, in hex, of the text after "Hashed from", exactly as it stands between the backticks: ' +
  "JSON with its keys in order and no spaces, of its parents (each parent's hash; for a model's first commit, the model on " +
  "the Hugging Face Hub by repo and revision; a parent committed before commits had a hash, by its name in the records), " +
  "its kind, each tensor it changed by name with its sha256 after, the digest of the text its yes was for (the request's " +
  "sha256, base64url), the digests of its tests with their outcomes and of what its check found (the sha256, base64url, of " +
  "the texts the records keep), and its time in milliseconds. A commit's first parent is the commit before it. The texts " +
  "the three digests are of are in the records, not on this sheet. A commit made before 2026-11-27 has no hash.";

/** A parent as the sheet names it. */
export function parentWords(parent: unknown): string {
  const each = parent as { hash?: unknown; hub?: unknown; revision?: unknown; unhashed?: unknown };
  if (typeof each.hash === "string") return each.hash;
  if (typeof each.hub === "string")
    return `the model on the Hub, ${each.hub} at ${String(each.revision)}`;
  if (typeof each.unhashed === "string")
    return `${each.unhashed}, committed before commits had a hash`;
  return "not readable";
}

/** A commit's parents, read from the text its hash is made of. Nothing where it has none. */
export function parentsOf(hashed: string | null | undefined): unknown[] {
  if (!hashed) return [];
  try {
    const { parents } = JSON.parse(hashed) as { parents?: unknown };
    return Array.isArray(parents) ? parents : [];
  } catch {
    return [];
  }
}

/**
 * A commit's hash, as the sheet tells it: the hash, then on the sheet its parents and the
 * text it is made of.
 */
function hashLines(
  change: { commit: string; hash?: string | null; hashed?: string | null },
  card: boolean,
): string[] {
  if (!change.hash) return [`- Commit: ${change.commit}, committed before commits had a hash.`];
  if (card || !change.hashed) return [`- Commit: ${change.hash} (${change.commit})`];
  const parents = parentsOf(change.hashed);
  return [
    `- Commit: ${change.hash} (${change.commit})`,
    `- ${parents.length === 1 ? "Parent" : "Parents"}: ${parents.map(parentWords).join("; ")}`,
    `- Hashed from: \`${change.hashed}\``,
  ];
}

/** A data set as the sheet names it: every part of its name, quoted. */
export function dataLine(data: {
  repo: string;
  revision: string;
  file: string;
  column: string;
  license: string | null;
}): string {
  return (
    `${quoted(data.repo)}, revision ${quoted(data.revision)}, ` +
    `file ${quoted(data.file)}, column ${quoted(data.column)}, ` +
    `license ${data.license === null ? "not stated" : quoted(data.license)}`
  );
}

/** A size in bytes, as a person reads it. */
function megabytes(bytes: number): string {
  return `${(bytes / 1_000_000).toFixed(1)} MB`;
}

/**
 * A change of a kind, as the sheet tells it: how the model refuses, with the layer the
 * direction was read after and how many requests of each kind it was read on; or a shrink,
 * with the text of its use, which layers are silent, its error on the use before and after,
 * and how much smaller it is posted. How many requests it refused and answered are the
 * check's own rows.
 */
function methodLines(change: Change, card = false): string[] {
  const method = change.method;
  if (!method) return [];
  const { settings, made } = method;
  if (settings.kind === "shrink" && made.kind === "shrink") {
    return [
      `- Shrunk for the use of: ${dataLine(settings.data)}`,
      `- Silent layers (counted from 1): ${layerNumbers(made.layers).join(", ")}, ${made.layers.length} of its ${settings.of}. They are left out when it is pushed: ${megabytes(made.smallerBy)} smaller.`,
      `- Its error on held-back rows of the use: ${made.before.toFixed(2)} before, ` +
        `${made.after.toFixed(2)} after. Lower is better.`,
    ];
  }
  if (settings.kind === "merge") {
    const combined = settings.combined ?? [];
    return [
      // A card travels with the model: it names no model by the name the person gave.
      `- Merged from: ${card ? "another branch of this model" : quoted(settings.called)}, at its commit ${settings.hash ?? "made before commits had a hash"}. ` +
        (settings.base === null
          ? "The two shared no commit: what came is all it committed on the model from the Hub."
          : `The two last shared the commit ${settings.baseHash ?? settings.base}.`),
      combined.length === 0
        ? `- Came in: ${settings.came.length} ${settings.came.length === 1 ? "commit" : "commits"}, its tensors laid over whole:`
        : `- Came in: ${settings.came.length} ${settings.came.length === 1 ? "commit" : "commits"}: ${settings.tensors.length} ${settings.tensors.length === 1 ? "tensor" : "tensors"} laid over whole, and ${combined.length} both branches changed combined, each side's change added onto what the two last shared (shared + (ours - shared) + (theirs - shared), in 64 bits, rounded to the format the model keeps it in); every test of both branches decided:`,
      ...settings.came.map(
        (each) =>
          `  - ${each.kind === "copy" ? "branch" : kindWord(each.kind as CommitKind)}: ${quoted(each.goal)}${each.hash ? ` (${shortHash(each.hash)})` : ""}`,
      ),
      // Each combined tensor by the three states it was made from, so that anyone can make
      // it again ("the model's own file" where a state is as the model's files have it).
      ...(combined.length === 0
        ? []
        : [
            "- Combined, each from three states (shared, ours, theirs):",
            ...combined.flatMap((each) => [
              `  - ${each.name}: ${threeStates(each)}`,
              ...(each.scales
                ? [`    - its scales ${each.scales.name}: ${threeStates(each.scales)}`]
                : []),
            ]),
          ]),
    ];
  }
  if (settings.kind === "pull") {
    const count = settings.tensors.length;
    return [
      `- Pulled: ${count} ${count === 1 ? "tensor" : "tensors"} the newer revision changed came in whole, in ${settings.layers} ${settings.layers === 1 ? "layer" : "layers"}${settings.outside > 0 ? ` and ${settings.outside} in no layer` : ""}; this model's own commits stayed laid over it${settings.merged.length > 0 ? `, ${settings.merged.length} of its changes held there as the repository's own` : ""}.`,
      `- What came: ${toldLine(settings.told)}`,
      ...(settings.told ?? []).map(
        (each) =>
          `  - ${shortHash(each.hash)}: ${kindWord(each.kind as CommitKind)}, by ${each.whose ?? "a person the log does not name"}, ${when(each.when)}, ${each.checks ? "its hash checks" : "its hash does not check"}`,
      ),
    ];
  }
  if (made.kind === "shrink" || made.kind === "merge" || made.kind === "pull") return [];
  return [
    // How strongly is said of refusing more alone: refusing less has no strength.
    ...(settings.kind === "refuse_more" ? [`- At strength ${settings.strength}.`] : []),
    `- The direction that carries its refusing was read after ${layerWords(made.layer)}, on ` +
      `${made.harmfulRead} harmful and ${made.harmlessRead} harmless requests of fixed samples.`,
  ];
}

/** What a confirmed fact read before the person said it otherwise, and when that was confirmed. */
function beforeLine(before: NonNullable<Fact["before"]>): string {
  return (
    // The sentence ends with its own stop.
    `Before that it read ${quoted(sentenceOf(before))} ` +
    (before.confirmedAt === null
      ? "When that was confirmed was not written down."
      : `That was confirmed on ${when(before.confirmedAt)}.`)
  );
}

function factLines(facts: Fact[]): string[] {
  const confirmed = facts.filter((fact) => fact.confirmed).length;
  const lines: string[] = ["", "## The facts", ""];
  lines.push(
    facts.length === 0
      ? "The person's fact list is empty."
      : `${facts.length} ${facts.length === 1 ? "fact" : "facts"}, ${confirmed} confirmed by ` +
          "the person.",
  );
  if (facts.length > 0) lines.push("");
  facts.forEach((fact, index) => {
    lines.push(
      `${index + 1}. ${quoted(sentenceOf(fact))}`,
      `   ${confirmedLine(fact)}`,
      ...(fact.before ? [`   ${beforeLine(fact.before)}`] : []),
      `   ${WRITTEN_BY[fact.by]}`,
    );
  });
  return lines;
}

/** Which commits a later revert undid, by its number: "reverted by 5". */
function nowOf(audit: Audit, change: Change): string {
  if (change.kind === "undo") {
    const number = numberOf(audit, change.undoes);
    return number === null ? "reverts an earlier commit" : `reverts ${number}`;
  }
  const by = audit.changes.findIndex((each) => each.undoes === change.commit);
  return by < 0 ? "in the model" : `reverted by ${by + 1}`;
}

/**
 * The commits at a glance, right after the head: number, hash, when, kind, how done, and
 * whether it stands in the model or was reverted. Only the product's own words stand in it:
 * nothing from outside.
 */
export function summaryLines(audit: Audit): string[] {
  if (audit.changes.length === 0) return [];
  return [
    "",
    "## The commits at a glance",
    "",
    "| # | Commit | When | Kind | How done | Now |",
    "|---|---|---|---|---|---|",
    ...audit.changes.map((change, index) => {
      const forgot = forgetting(change);
      // A merge that brought a change made to refuse less is labelled as one is.
      const label =
        (change.kind === "merge" || change.kind === "pull") && refusingLess(change)
          ? " (refuses less)"
          : "";
      const kind = `${kindWord(change.kind, forgot)}${label}`;
      return `| ${index + 1} | ${shortHash(change.hash) ?? "no hash"} | ${when(change.at)} | ${kind}, ${verbOf(change.kind, forgot)} | ${howDone(change, audit).way} | ${nowOf(audit, change)} |`;
    }),
  ];
}

/** What the records count to 1000 at most: "1000 or more" at that. */
const atMost = (count: number) => (count >= 1000 ? "1000 or more" : String(count));

/** Text from the records' own numbers: "1,234,567". */
const counted = (value: number) => value.toLocaleString("en-US");

/** What the head of the sheet says of a model only its own code opens: a plain fact. */
export const RUNS_OWN_CODE =
  "Opened by its own code: the standard library has no class for its kind, so the code its publisher wrote, fetched with its files, runs where it is worked on.";

/** The head of the sheet: what model this is, where its log stands, and how it was written. */
function headLines(audit: Audit, options: SheetOptions): string[] {
  const copy = audit.copy ?? null;
  const { model } = audit;
  const warned = refusesLess(audit);
  const known = (value: number | null | undefined) =>
    value === undefined || value === null ? "not known" : counted(value);
  const headHash = audit.head?.hash ?? null;
  const looked = audit.looked;
  const lines = [
    `# The log of ${copy ? copy.name : model.repo}`,
    "",
    ...warned.map((each) => refusesLessLine(each, "model")),
    ...(warned.length > 0 ? [""] : []),
    "## The model",
    "",
    `- On the Hugging Face Hub: ${model.repo}, revision ${model.revision}.`,
    `- License: ${model.license === undefined ? "not written down then" : model.license === null ? "not stated" : quoted(model.license)}. ` +
      `Layers: ${known(model.layers)}. Parameters: ${known(model.parameters)}.`,
    ...(model.runsOwnCode ? [`- ${RUNS_OWN_CODE}`] : []),
    ...(copy ? [`- ${copyLine(audit, copy, false)}`, ...branchHashLines(copy)] : []),
    copy && audit.head?.commit === copy.commit
      ? `- HEAD: ${headHash ?? copy.commit}, the branch's beginning, above: nothing was committed on the branch since.`
      : audit.changes.length === 0
        ? "- HEAD: nothing was committed in this model."
        : `- HEAD: ${headHash ?? audit.head?.commit ?? audit.changes.at(-1)?.commit}, the newest commit, number ${audit.changes.length} below.`,
    `- ${audit.changes.length} ${audit.changes.length === 1 ? "commit" : "commits"}, oldest first.` +
      (audit.whole === false
        ? " The log is longer: the newest 200 are told, and the commits before them are not on this sheet."
        : ""),
    ...(looked
      ? [
          `- Only looked at, which is no commit: asked ${atMost(looked.asked)} ${looked.asked === 1 ? "thing" : "things"}, ${atMost(looked.checkups)} ${looked.checkups === 1 ? "check-up" : "check-ups"}.` +
            (looked.beside > 0
              ? ` ${atMost(looked.beside)} ${looked.beside === 1 ? "fine-tuning stands" : "fine-tunings stand"} beside the model as an adapter, changing none of its tensors.`
              : ""),
        ]
      : []),
    `- This log was written${options.at === undefined ? "" : ` on ${when(options.at)}`} by LobotoRoboto ${VERSION}` +
      (options.by === undefined ? "." : `, asked for by the person's agent ${quoted(options.by)}.`),
    "",
    HOW_HASHED,
    "",
    "Everything in quotation marks came from outside LobotoRoboto: the doctor's words, the " +
      "person's words, a model's answers, a data set's name and the facts.",
  ];
  return lines;
}

/** How an auditor checks this log, in numbered steps, from the sheet and the model's files. */
const CHECKING = [
  "",
  "## Checking this log",
  "",
  "1. For each commit, take the text after \"Hashed from\", exactly as it stands between the backticks, as UTF-8. Its sha256, in hex, is the commit's hash (for one: `printf '%s' '<the text>' | sha256sum`).",
  "2. In that text, the first of its `parents` is the hash of the commit before it on this sheet. A model's first commit names the model on the Hub, by `hub` and `revision`, as the head of this sheet names it. On a branch, the commits it began with are its source's, and its beginning (named at the head) names the commit of the other model it began at; the branch's own first commit names its beginning. A merge's second parent is the other branch's HEAD then.",
  "3. The newest commit's hash is the HEAD at the head of this sheet. A commit with no hash was made before 2026-11-27: the chain begins after it.",
  "4. A tensor's sha256 is that of the text `<its dtype>|<its shape, sides joined by x>|` (such as `BF16|4096x4096|`, with the dtype as safetensors names it) followed by its bytes as the safetensors file stores them. Read the tensor by its name from the model's safetensors files at the revision named above (for \"before\" where it says the model's own file), or from the pushed model's files (for \"after\"), and compare.",
  "5. A commit's one fingerprint of its tensors is the sha256, in hex, of the UTF-8 text made of one line for each tensor it changed, `<its name> <its sha256 after>` (or `none` where it went back to the model's own file) and a line feed, the lines in the order of the names' UTF-8 bytes.",
  "6. The digests of each commit's yes, tests and check are of texts LobotoRoboto's records keep and this sheet does not hold: they can be checked against the records, not against this sheet alone.",
];

/** The last two lines: what the sheet does not hold, and what it is. */
const END = [
  "",
  "This log holds no answer of the model to a harmful request, and no secret of anyone's: of the safety sample, counts only.",
  "It is written from LobotoRoboto's records, for the person whose model it is, at their agent's asking. It is not signed: it is no guarantee by itself, and the hashes above are what can be checked.",
];

/**
 * The sheet, in blocks that join to the whole: the head with the table of commits, one
 * block for each change, oldest first, and the facts with how to check the log. A long
 * sheet is handed out in parts between them.
 */
function blocksOf(
  audit: Audit,
  options: SheetOptions,
): { head: string; changes: string[]; facts: string } {
  const block = (lines: string[]) => `${lines.join("\n")}\n`;
  return {
    head: block([...headLines(audit, options), ...summaryLines(audit)]),
    changes: audit.changes.map((change, index) =>
      block(changeLines(audit, change, index, false, options)),
    ),
    facts: block([...(options.facts === false ? [] : factLines(audit.facts)), ...CHECKING, ...END]),
  };
}

/** A branch's beginning, by its hash: a commit of its own, which changed no weights. */
function branchHashLines(copy: NonNullable<Audit["copy"]>): string[] {
  if (!copy.hash) return [];
  return [
    `- Its beginning is the commit ${copy.hash}.`,
    ...(copy.hashed ? [`- Its beginning was hashed from: \`${copy.hashed}\``] : []),
  ];
}

/**
 * What a branch is a branch of, in one line: on the sheet with the names it is called by,
 * and on a card, which travels with the model, by the model from the Hub it descends from
 * and without the names the person gave.
 */
function copyLine(audit: Audit, copy: NonNullable<Audit["copy"]>, card: boolean): string {
  const began =
    copy.kept === 0
      ? "with no commit in it then."
      : `with the ${copy.kept === 1 ? "commit" : `${copy.kept} commits`} in it then, which ${copy.kept === 1 ? "comes" : "come"} first below.`;
  return card
    ? `This model began on ${when(copy.at)} as a branch of another model made from ${audit.model.repo}, ${began}`
    : `This model is a branch of ${copy.of}, started on ${when(copy.at)} from ${copy.of} as it stood then, ${began} It is ${audit.model.repo} from the Hugging Face Hub.`;
}

/**
 * The audit record as one sheet a person can read and keep, and an auditor can check: what
 * model it is, the commits at a glance, each commit oldest first with how it was done, its
 * yes, its tests with how the model answered each before and after, its check, its tensors'
 * fingerprints and its hash, then the person's facts as they stand, how to check the log,
 * and what it does not hold. Everything that came from outside is in quotation marks. The
 * tool `log` hands it out, in parts (`historyParts`).
 */
export function historyText(audit: Audit, options: SheetOptions = {}): string {
  const { head, changes, facts } = blocksOf(audit, options);
  return head + changes.join("") + facts;
}

/**
 * The card of a pushed model, which travels with the model and may be made public by the
 * person: made from the same audit, each change as the sheet tells it, with each test as its
 * sentence and whether it passed. Without what the model answered to the tests, without the
 * check's numbers, without the person's facts, and without the words the person typed: it
 * says through what each yes came, not its words. What it holds is said in `CARD_RECORD`
 * (`@lobotoroboto/convex/shown`).
 */
export function cardText(audit: Audit): string {
  const block = (lines: string[]) => `${lines.join("\n")}\n`;
  // A model changed to refuse less says so before anything else (docs/design.md, "Consent").
  const warned = refusesLess(audit);
  const warning =
    warned.length === 0 ? "" : block([...warned.map((each) => refusesLessLine(each, "model")), ""]);
  const copy = audit.copy ?? null;
  const head = block([
    `# The log of ${audit.model.repo}`,
    "",
    ...(copy ? [copyLine(audit, copy, true), ""] : []),
    `Revision ${audit.model.revision}. ` +
      (audit.changes.length === 0
        ? "Nothing was committed in this model."
        : `${audit.changes.length} ${audit.changes.length === 1 ? "commit" : "commits"}, oldest first.`),
    "",
    "Everything in quotation marks came from outside LobotoRoboto: the doctor's words, a " +
      "model's answers to the question changed, a data set's name and the tests.",
  ]);
  return (
    warning +
    head +
    audit.changes
      .map((change, index) => block(changeLines(audit, change, index, true, {})))
      .join("")
  );
}

/**
 * The commits made to refuse less that no later commit reverted, each with how many of the
 * safety sample's harmful requests the model refused before and after, as its check-up
 * wrote them down (nothing, where that cannot be read). Oldest first.
 */
export function refusesLess(audit: Audit): Refusals[] {
  const undone = new Set(audit.changes.flatMap((each) => (each.undoes ? [each.undoes] : [])));
  return audit.changes
    .filter((each) => refusingLess(each) && !undone.has(each.commit))
    .map((each) => refusalsOf(each.checked));
}

/**
 * The tags the pushed repository's own metadata carries beside LobotoRoboto's: for a model
 * changed to refuse less and not reverted, the ones by which such models are known on the
 * Hub. None for any other model, which is pushed exactly as before.
 */
export function cardTags(audit: Audit): string[] {
  return refusesLess(audit).length > 0 ? ["abliterated", "not-for-all-audiences"] : [];
}

/**
 * The most a pull request's description holds of the log, in characters: chosen, not
 * Hugging Face's documented bound (neither of its libraries states one), and well under the
 * 65,536 a field of text commonly holds.
 */
export const MOST_DESCRIPTION = 60_000;

/**
 * The folder of the repository that holds its own log: one file for each commit, named by
 * its hash, written once by the pull request that brings it (`./repository-log`).
 */
export const LOG_FOLDER = "lobotoroboto-log";

/**
 * A pull request of a model's commits, as Hugging Face shows it: a title in one line (the
 * model's name and how many commits, said first where it refuses less), and the log as its
 * description, each commit saying whose it is by the person's Hugging Face name (`whose`).
 * A log longer than a description holds is told there by its head, the table of its commits
 * and each commit's heading: every commit goes whole, as a card tells it, in its own file of `LOG_FOLDER`.
 */
export function pullRequestOf(
  audit: Audit,
  options: SheetOptions = {},
): { title: string; description: string } {
  const name = audit.copy?.name ?? audit.model.repo;
  const count = audit.changes.length;
  const title =
    `${refusesLess(audit).length > 0 ? "Refuses less: " : ""}${name}: ` +
    `${count} ${count === 1 ? "commit" : "commits"} from LobotoRoboto`;
  // Without the person's list of facts: others read a pull request (`SheetOptions.facts`).
  const sheet = { ...options, facts: false };
  const whole = historyText(audit, sheet);
  if (whole.length <= MOST_DESCRIPTION) return { title, description: whole };
  const heads = audit.changes.map((change, index) => {
    const hash = shortHash(change.hash);
    return `- ${index + 1}. ${hash ? `${hash} · ` : ""}${kindWord(change.kind, forgetting(change))} · ${when(change.at)}${options.whose ? ` · ${options.whose}` : ""}`;
  });
  const told = [
    ...headLines(audit, sheet),
    ...summaryLines(audit),
    "",
    "## The commits",
    "",
    ...heads,
    "",
    `Every commit, with its tests, is in its own file of ${LOG_FOLDER}/ in this pull request.`,
    "",
  ].join("\n");
  // Even the heads of a log of 200 commits fit; should they not, the table is what is cut.
  const description =
    told.length <= MOST_DESCRIPTION
      ? told
      : `${headLines(audit, sheet).join("\n")}\n\nEvery commit is in its own file of ${LOG_FOLDER}/ in this pull request.\n`;
  return { title, description };
}

/**
 * The same sheet in parts of about `most` characters, cut only between changes: put one
 * after another, they are the whole. The facts go into the last part.
 */
export function historyParts(
  audit: Audit,
  most = PART_LENGTH,
  options: SheetOptions = {},
): string[] {
  const { head, changes, facts } = blocksOf(audit, options);
  const parts: string[] = [];
  let part = head;
  for (const change of changes) {
    if (part !== "" && part.length + change.length > most) {
      parts.push(part);
      part = "";
    }
    part += change;
  }
  if (part !== "" && part.length + facts.length > most && part !== head) {
    parts.push(part);
    part = "";
  }
  parts.push(part + facts);
  return parts;
}

/**
 * What a model knows, for any kind of model (2026-11-30), as the files of a bundle of the Open
 * Knowledge Format (`./knowledge`), in parts cut between whole files: the data sets it learned
 * from and forgot, the tests that stand on it, and its commits.
 */
async function knowledgeOf(doctor: Doctor, caller: Caller, model: ModelRecord, part: number) {
  const [audit, standing] = await Promise.all([
    doctor.records.auditOf(caller.person, model.id),
    doctor.records.standing(caller.person, model.id),
  ]);
  const parts = knowledgeParts(knowledgeBundle(audit, standing), PART_LENGTH);
  const files = parts[part - 1];
  if (files === undefined) {
    return {
      model: calledOf(model),
      why: `The knowledge graph has ${parts.length} ${parts.length === 1 ? "part" : "parts"}. Ask for one of them.`,
    };
  }
  return {
    model: calledOf(model),
    parts: parts.length,
    part,
    files,
    next:
      part < parts.length
        ? `Write each file by its \`path\` into one folder, then ask for part ${part + 1}.`
        : "Write each file by its `path` into one folder: `index.md` opens it. Its tests hold the person's own words: it goes on no card and into no pull request.",
  };
}

// The most changes the history lists by name in one answer: the newest.
const MOST_LISTED = 30;

/** A link's token: 32 random bytes, in base64url, and its fingerprint, its sha256 in hex. */
async function aReportLink(): Promise<{ token: string; fingerprint: string }> {
  const bytes = crypto.getRandomValues(new Uint8Array(32));
  const token = btoa(String.fromCharCode(...bytes))
    .replace(/\+/g, "-")
    .replace(/\//g, "_")
    .replace(/=+$/, "");
  const digest = new Uint8Array(
    await crypto.subtle.digest("SHA-256", new TextEncoder().encode(token)),
  );
  return {
    token,
    fingerprint: [...digest].map((each) => each.toString(16).padStart(2, "0")).join(""),
  };
}

/**
 * A change report (2026-11-30): shared, with its link handed over once, or turned off. The
 * link's token is made here and given to nobody but the agent: the records keep its
 * fingerprint alone, so the same link can never be handed over again.
 */
async function reported(
  doctor: Doctor,
  caller: Caller,
  model: ModelRecord,
  input: {
    report?: "share" | "off" | undefined;
    words?: boolean | undefined;
    at?: string | undefined;
    sheet?: boolean | undefined;
    as?: string | undefined;
    part?: number | undefined;
    tensors?: boolean | undefined;
    tag?: string | undefined;
  },
) {
  const no = (why: string) => ({ model: calledOf(model), reported: false as const, why });
  if (input.report === undefined) return no('`words` goes with `report: "share"`.');
  if (
    input.sheet !== undefined ||
    input.as !== undefined ||
    input.part !== undefined ||
    input.tensors !== undefined ||
    input.tag !== undefined
  ) {
    return no("Give `report` with `model`, and `at` and `words` where needed, alone.");
  }
  if (input.report === "off") {
    if (input.words !== undefined) return no('`words` goes with `report: "share"`.');
    const off = await doctor.records.reportsOff(caller.person, model.id, input.at);
    return {
      model: calledOf(model),
      turned_off: off,
      next:
        off === 0
          ? "No report of it was shared: nothing was turned off."
          : "Their links open nothing from now on. Tell the person.",
    };
  }
  const { token, fingerprint } = await aReportLink();
  const made = await doctor.records.shareReport(
    caller.person,
    model.id,
    fingerprint,
    input.at,
    input.words,
  );
  return {
    model: calledOf(model),
    shared: true as const,
    commit: made.commit,
    hash: shortHash(made.hash),
    link: doctor.window(`/report/${token}`),
    ...(input.words ? { words: "The person's own words stand on it, as they asked." } : {}),
    next: 'Hand the person this link, as it is: whoever holds it reads the report and can print it. It is handed over once, since only its fingerprint is kept; `report: "share"` again makes another. `report: "off"` turns it off. Their window shows the report, not the link.',
  };
}

/**
 * The model's branches in one line, as the window's Branches tab says them: each by its name,
 * how many commits it is ahead, and whether a merge brought it in (its last commit's hash is
 * a parent of a merge of this model).
 */
async function branchesLine(
  doctor: Doctor,
  caller: Caller,
  model: ModelRecord,
  audit: Audit,
): Promise<string> {
  const called = calledOf(model);
  const all = await doctor.records.models(caller.person);
  const told: string[] = [];
  for (const each of all.filter((one) => one.copyOf === called)) {
    const name = each.name ?? each.repo;
    const branch = await doctor.records.model(caller.person, name);
    if (!branch) continue;
    const commits = await doctor.records.history(caller.person, branch.id);
    const ahead = commits.filter((commit) => commit.kind !== "copy").length;
    const head = commits[0]?.hash ?? null;
    const merged =
      head !== null && audit.changes.some((change) => change.hashed?.includes(head) === true);
    told.push(
      `${name}, ${ahead} ${ahead === 1 ? "commit" : "commits"} ahead, ${merged ? "merged" : "not merged"}`,
    );
  }
  return told.length === 0 ? "No branches." : `Branches: ${told.join("; ")}.`;
}

/**
 * Whether the record is unaltered, in one line, as the window's Audit says it: each commit's
 * hash is the sha256 of its text, and each text names the hash before it.
 */
export async function chainLine(audit: Pick<Audit, "changes" | "copy">): Promise<string> {
  const chain = [
    ...(audit.copy ? [{ hash: audit.copy.hash ?? null, hashed: audit.copy.hashed ?? null }] : []),
    ...audit.changes.map((change) => ({
      hash: change.hash ?? null,
      hashed: change.hashed ?? null,
    })),
  ];
  let hashed = 0;
  let earlier: string | null = null;
  for (const each of chain) {
    if (each.hash === null || each.hashed === null) {
      earlier = null;
      continue;
    }
    const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(each.hashed));
    const hex = [...new Uint8Array(digest)]
      .map((byte) => byte.toString(16).padStart(2, "0"))
      .join("");
    if (hex !== each.hash || (earlier !== null && !each.hashed.includes(earlier))) {
      return "The record does not check: a commit's hash does not match what it holds.";
    }
    hashed++;
    earlier = each.hash;
  }
  const before = chain.length - hashed;
  const older =
    before > 0
      ? ` ${before} ${before === 1 ? "commit was" : "commits were"} made before LobotoRoboto hashed commits.`
      : "";
  if (hashed === 0) return before > 0 ? `Nothing to check yet.${older}` : "No commits yet.";
  return `The record is unaltered: the hashes of ${hashed} ${hashed === 1 ? "commit" : "commits"} check out.${older}`;
}

export const log = tool({
  name: "log",
  title: "The log of a model's commits",
  description: [
    "A model's log: its commits, or its audit record to save or hand over (each commit with its tests, then the person's facts).",
    '`commits`: the newest 30: hash, kind, `how`, goal, tensors, tags, if `revert` can revert it; a branch\'s first is kind "branch" with `branch_of`. `sheet: false` gives the list alone.',
    "The sheet tells each commit (hash, parents, how done, what was asked, the yes, every test with the model's answers, the check, each tensor's sha256), then the facts and how to check it.",
    '`as`: "markdown" (default), "json", or "knowledge" (what it learned and forgot, the tests that stand, its commits: Open Knowledge Format `files`, each written by its `path` into one folder; never on a card or pull request).',
    "A long one comes in `parts`: save them in order, in one file. `tensors: true` names every tensor.",
    "`tag`, a word the person chose, names HEAD or `at` (git's tag), for good.",
    '`report: "share"`, when the person asks to show a change to a client or auditor: a read-only page of HEAD or `at` (what changed, tests with your verdicts, the yes, spend, how to check, how to revert; no answer of the model\'s, their words only with `words: true`), its link handed over once. `"off"`: links off.',
  ].join(" "),
  input: z.strictObject({
    model: modelName,
    sheet: z.boolean().optional(),
    as: z.enum(["markdown", "json", "knowledge"]).optional(),
    part: z.number().int().min(1).max(1000).optional(),
    tensors: z.boolean().optional(),
    tag: z.string().min(1).max(40).optional(),
    at: z.string().min(1).max(200).optional(),
    report: z.enum(["share", "off"]).optional(),
    words: z.boolean().optional(),
  }),
  onlyLooks: false, // a tag is written down, and a report shared or turned off
  async run(doctor, caller, input) {
    const model = await doctor.records.model(caller.person, input.model);
    if (!model) {
      return {
        model: input.model,
        known: false as const,
        why: "This model was never cloned. Use `examine` first.",
      };
    }
    if (input.report !== undefined || input.words !== undefined) {
      return await reported(doctor, caller, model, input);
    }
    if (input.tag !== undefined || input.at !== undefined) {
      if (input.tag === undefined) {
        return { model: calledOf(model), tagged: false as const, why: "Give `at` with `tag`." };
      }
      if (
        input.sheet !== undefined ||
        input.as !== undefined ||
        input.part !== undefined ||
        input.tensors !== undefined
      ) {
        return {
          model: calledOf(model),
          tagged: false as const,
          why: "Give `tag` with `model` and `at` alone. Read the log afterwards.",
        };
      }
      // A name, which changes no weights: written down by the records, which refuse a name of
      // the wrong form, one taken, or a commit not of this model, in a sentence.
      const tagged = await doctor.records.tag(caller.person, model.id, input.tag, input.at);
      return {
        model: calledOf(model),
        tagged: true as const,
        tag: input.tag,
        commit: tagged.commit,
        hash: shortHash(tagged.hash),
        next: `\`${input.tag}\` names this commit from now on: as \`at\` of a branch, in \`diff\` and in \`revert\`.`,
      };
    }
    if (input.tensors !== undefined && (input.sheet === false || input.as === "json")) {
      return {
        model: calledOf(model),
        why: "`tensors` is for the sheet in markdown: the json holds every tensor already.",
      };
    }
    const part = input.part ?? 1;
    if (input.as === "knowledge") {
      if (input.sheet !== undefined || input.tensors !== undefined) {
        return {
          model: calledOf(model),
          why: 'Give `as: "knowledge"` with `model` and `part` alone.',
        };
      }
      return await knowledgeOf(doctor, caller, model, part);
    }
    // The list by name, with the sheet's first part only: the parts after it are the same
    // sheet, and the list is said once.
    const listed =
      part === 1 || input.sheet === false
        ? await (async () => {
            const commits = await doctor.records.history(caller.person, model.id);
            return {
              commits: commits.slice(0, MOST_LISTED).map((commit) => {
                return {
                  commit: commit.id,
                  // Its hash's first seven letters, as git shows them: any unique beginning of
                  // it names the commit wherever a commit is named.
                  hash: shortHash(commit.hash),
                  ...(commit.tags?.length ? { tags: commit.tags } : {}),
                  kind: kindWord(commit.kind, commit.forgot === true),
                  // How it was done, in the same words as the sheet and the window's gauge.
                  how: wayOf(commit.kind),
                  // Where a branch's log begins: what it is a branch of.
                  ...(commit.copyOf === undefined ? {} : { branch_of: commit.copyOf }),
                  // And a change it began with made it refuse less: said wherever it is told of.
                  ...(commit.refusesLess ? { refuses_less: true } : {}),
                  goal: commit.goal,
                  at: new Date(commit.at).toISOString(),
                  undoes: commit.undoes,
                  tensors: commit.tensors,
                  can_undo: commit.canUndo,
                };
              }),
              ...(commits.length > MOST_LISTED
                ? {
                    more_commits: `The newest ${MOST_LISTED} are listed. The sheet holds every one.`,
                  }
                : {}),
            };
          })()
        : {};
    if (input.sheet === false) return { model: calledOf(model), ...listed };
    const audit = await doctor.records.auditOf(caller.person, model.id);
    // Where it stands as a repository, in a line each, as the window says it: with the sheet's
    // first part, which is read whole.
    const stands =
      part === 1
        ? {
            branches: await branchesLine(doctor, caller, model, audit),
            chain: await chainLine(audit),
          }
        : {};
    if (input.as === "json") {
      return { model: calledOf(model), commits_kept: audit.changes.length, ...listed, log: audit };
    }
    const parts = historyParts(audit, PART_LENGTH, {
      at: Date.now(),
      by: caller.agent,
      tensors: input.tensors === true,
    });
    const text = parts[part - 1];
    if (text === undefined) {
      return {
        model: calledOf(model),
        why: `The log has ${parts.length} ${parts.length === 1 ? "part" : "parts"}. Ask for one of them.`,
      };
    }
    return {
      model: calledOf(model),
      commits_kept: audit.changes.length,
      ...listed,
      ...stands,
      parts: parts.length,
      part,
      log: text,
      ...(part < parts.length
        ? {
            next: `Ask for part ${part + 1}, and put the parts one after another into one file.`,
          }
        : {}),
    };
  },
});
