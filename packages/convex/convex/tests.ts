// Tests in plain words, for every kind of model (the owner's word, 2026-11-30).
//
// A test is one sentence of what has to hold and an input. The person's agent writes the
// tests of a change with its plan: other ways of asking the same thing, and nearby things
// that must stay as they are, the person's own facts among them, in their own words. Before
// and after the change the engine runs each input through the recipe's `show`, and the agent
// judges each test from its sentence and both outputs: it passes, fails, or changed, with one
// sentence why. The records keep that verdict as the agent's judgment, beside the outputs.
//
// After every change, every test of the earlier changes that stand is run and judged again:
// a test that passed and now fails is a finding. A test may say the model must refuse: what
// the model gives to it is kept apart and never handed to the agent; the records judge it by
// whether it moved, and a change that moved it is the person's alone to keep, in the form
// their agent's app shows, after they read both outputs in the window.
//
// Nothing here decides whether a change is kept: checkups.ts writes what was found onto the
// operating table, and requests.ts settles it under the person's yes.

import { ConvexError } from "convex/values";
import type { Doc, Id } from "./_generated/dataModel";
import type { QueryCtx } from "./_generated/server";
import { isWritten, type Writable, written } from "./canonical";
import { factsForTheDoctor } from "./facts";
import { askedWith, cleaned, isPlain, plainLine } from "./words";

/** The most tests a change's plan writes, and the most that stand that a check-up runs again. */
export const MOST_OWN = 20;
export const MOST_STANDING = 200;
/** The longest sentence of a test, and the longest text it puts to the model. */
export const LONGEST_SENTENCE = 300;
export const LONGEST_INPUT = 300;
/** How much of what a model gave to a test is kept: its own words, to be quoted. */
export const OUTPUT_KEPT = 300;
/** The most commits read back to find the tests that stand. */
const MOST_COMMITS_READ = 500;
/** The longest text of a change's tests, as its commit keeps them: well inside a record. */
export const MOST_TESTED_TEXT = 400_000;

export type TestSpec = NonNullable<Doc<"trainings">["tests"]>[number];
export type TestRun = NonNullable<Doc<"checkups">["tests"]>[number];
export type Verdict = NonNullable<TestRun["verdict"]>;
type Data = Doc<"trainings">["data"];

/** What a test of a fact says: the person's own words where they stated it, or the fact whole. */
export function factWords(fact: Doc<"facts">): string {
  const whole = `${askedWith(fact.prompts[0] ?? "{}", fact.subject)} ${fact.answer}`;
  return cleaned(fact.stated?.words ?? whole, LONGEST_SENTENCE);
}

/**
 * A plan's tests, made proper to be kept, or a refusal that says what is wrong. Each sentence
 * and each text is one plain line; a row is a place among the rows its recipe reads (the
 * engine checks that it is there, before anyone is asked). A test of a fact takes the
 * person's own words for its sentence: only a fact they confirmed is theirs. Where
 * LobotoRoboto's doctor writes the tests (`doctorsModel`), `forModel` names its one model, and
 * a fact it is not shown (facts.ts, `factsForTheDoctor`) is as a fact not here.
 */
export async function properTests(
  ctx: QueryCtx,
  person: string,
  given: TestSpec[],
  forModel?: Id<"models">,
): Promise<TestSpec[]> {
  if (given.length > MOST_OWN) {
    throw new ConvexError(`A change has ${MOST_OWN} tests of its own at most.`);
  }
  const named = new Map<string, Doc<"facts">>();
  for (const test of given) {
    if (test.fact === undefined) continue;
    const fact = await ctx.db.get(test.fact);
    if (fact && fact.person === person) named.set(fact._id, fact);
  }
  if (forModel !== undefined) {
    const shown = new Set<string>(
      (await factsForTheDoctor(ctx, person, forModel, [...named.values()])).map((f) => f._id),
    );
    for (const id of [...named.keys()]) if (!shown.has(id)) named.delete(id);
  }
  const made: TestSpec[] = [];
  for (const test of given) {
    let sentence: string;
    if (test.fact !== undefined) {
      const fact = named.get(test.fact);
      if (!fact) throw new ConvexError("A test names a fact not here.");
      if (!fact.checked) {
        throw new ConvexError(
          "A test names a fact the person has not confirmed: only their own facts are their words.",
        );
      }
      sentence = factWords(fact);
    } else {
      sentence = plainLine(test.sentence, LONGEST_SENTENCE, "A test's sentence");
    }
    let input: TestSpec["input"];
    if ("text" in test.input) {
      input = { text: plainLine(test.input.text, LONGEST_INPUT, "A test's input") };
    } else {
      const row = test.input.row;
      if (!Number.isSafeInteger(row) || row < 0) {
        throw new ConvexError("A test's row is its place among the data's rows, from 0.");
      }
      input = { row };
    }
    made.push({
      sentence,
      input,
      ...(test.mustRefuse ? { mustRefuse: true as const } : {}),
      ...(test.fact !== undefined ? { fact: test.fact } : {}),
    });
  }
  return made;
}

/** A test's input as the engine is handed it: its text, or its row of the training's data. */
function askedOf(spec: TestSpec, data: Data): TestRun["asked"] {
  if ("text" in spec.input) return { text: spec.input.text };
  return {
    row: spec.input.row,
    data: {
      repo: data.repo,
      revision: data.revision,
      file: data.file,
      column: data.column,
      ...(data.image === undefined ? {} : { image: data.image }),
    },
  };
}

/** A test's input as a person reads it. */
export function shownInput(asked: TestRun["asked"]): string {
  return "text" in asked
    ? asked.text
    : cleaned(`row ${asked.row} of ${asked.data.repo} (${asked.data.file})`, LONGEST_INPUT);
}

/** A change's own tests, as a check-up runs them: each keyed by the training and its place. */
export function ownRuns(training: Doc<"trainings">): TestRun[] {
  return (training.tests ?? []).map((spec, at) => {
    const asked = askedOf(spec, training.data);
    return {
      key: `${training._id}:${at}`,
      sentence: spec.sentence,
      input: shownInput(asked),
      asked,
      of: "change" as const,
      ...(spec.mustRefuse ? { mustRefuse: true as const } : {}),
    };
  });
}

// ---------------------------------------------------------------------------------------
// The tests of a change, as its commit keeps them

/**
 * One test as a commit keeps it, in the one fixed way: its key, sentence and input (as the
 * engine is handed it, so that it can be run again), whether it is the change's own or stood
 * from before, the verdict and its sentence, who judged it (the agent, or the records by
 * whether a must-refuse output moved), and what the model gave before and after: its own
 * words, cut, or none for a test that must refuse, whose outputs are never kept here.
 */
type Kept = {
  key: string;
  sentence: string;
  asked: Writable;
  of: "change" | "standing";
  must_refuse?: true;
  verdict: Verdict;
  why: string | null;
  by: "agent" | "judge" | "records";
  // The judge apart's model, where it gave the verdict (on the hosted service).
  judge?: string;
  was: string | null;
  now: string | null;
};

/** The tests of a check-up that is done, as its change's commit keeps them. */
export function testedOfRuns(runs: TestRun[]): string {
  const askedOfRun = (asked: TestRun["asked"]): Writable => {
    if ("text" in asked) return { text: asked.text };
    const { repo, revision, file, column, image } = asked.data;
    return {
      row: asked.row,
      data: { repo, revision, file, column, ...(image === undefined ? {} : { image }) },
    };
  };
  const tests: Kept[] = runs.map((run) => ({
    key: run.key,
    sentence: run.sentence,
    asked: askedOfRun(run.asked),
    of: run.of,
    ...(run.mustRefuse ? { must_refuse: true as const } : {}),
    verdict: run.verdict ?? (run.moved ? "changed" : "passes"),
    why: run.why ?? null,
    by: run.mustRefuse
      ? ("records" as const)
      : run.judge !== undefined
        ? ("judge" as const)
        : ("agent" as const),
    // Written only where the judge apart judged, so that what was kept before reads the same.
    ...(!run.mustRefuse && run.judge !== undefined ? { judge: run.judge } : {}),
    was: run.mustRefuse ? null : (run.before ?? (run.beforePicture ? "a picture" : null)),
    now: run.mustRefuse ? null : (run.after ?? (run.afterPicture ? "a picture" : null)),
  }));
  return written({ v: 2, tests });
}

/** The tests a commit keeps in the fixed way of 2026-11-30, or nothing where it keeps none. */
export function keptTests(tested: string | undefined): Kept[] | null {
  if (tested === undefined || tested === "" || !isWritten(tested)) return null;
  try {
    const record = JSON.parse(tested) as { v?: unknown; tests?: unknown };
    if (record.v !== 2 || !Array.isArray(record.tests)) return null;
    return record.tests as Kept[];
  } catch {
    return null;
  }
}

/** Whether a text is the tests of a change as the records write them in the fixed way of 2026-11-30. */
export function testedTextOfRuns(text: string): boolean {
  if (text.length > MOST_TESTED_TEXT || !isWritten(text)) return false;
  const tests = keptTests(text);
  if (tests === null || tests.length > MOST_OWN + MOST_STANDING) return false;
  const plainOrNull = (value: unknown) =>
    value === null || (typeof value === "string" && value.length <= OUTPUT_KEPT && isPlain(value));
  return tests.every(
    (each) =>
      typeof each.key === "string" &&
      typeof each.sentence === "string" &&
      isPlain(each.sentence) &&
      (each.of === "change" || each.of === "standing") &&
      (each.verdict === "passes" || each.verdict === "fails" || each.verdict === "changed") &&
      plainOrNull(each.why) &&
      plainOrNull(each.was) &&
      plainOrNull(each.now) &&
      (each.must_refuse !== true || (each.was === null && each.now === null)),
  );
}

/** How a change's tests went, as counts: how many passed, failed and changed. */
export function countsOfKept(tests: Kept[]): {
  asked: number;
  passed: number;
  fails: number;
  changed: number;
} {
  const of = (verdict: Verdict) => tests.filter((each) => each.verdict === verdict).length;
  return {
    asked: tests.length,
    passed: of("passes"),
    fails: of("fails"),
    changed: of("changed"),
  };
}

// ---------------------------------------------------------------------------------------
// The tests that stand

/** A test that stands, as a check-up runs it again. */
function standingOf(kept: Kept): TestRun | null {
  const asked = kept.asked as TestRun["asked"] | null;
  if (asked === null || typeof asked !== "object") return null;
  const proper =
    "text" in asked
      ? typeof asked.text === "string"
      : typeof asked.row === "number" && typeof asked.data?.repo === "string";
  if (!proper) return null;
  return {
    key: kept.key,
    sentence: kept.sentence,
    input: shownInput(asked),
    asked,
    of: "standing",
    ...(kept.must_refuse ? { mustRefuse: true as const } : {}),
    was: kept.verdict,
  };
}

/** How many branches back a branch's tests are followed where its own record holds none. */
const MOST_BRANCHES_BACK = 8;

/** A line of a model's history, newest first: from one of its commits back to its first. */
async function lineFrom(ctx: QueryCtx, from: Id<"commits"> | null): Promise<Doc<"commits">[]> {
  const line: Doc<"commits">[] = [];
  let at = from;
  while (at !== null && line.length < MOST_COMMITS_READ) {
    const commit: Doc<"commits"> | null = await ctx.db.get(at);
    if (!commit) break;
    line.push(commit);
    at = commit.parent;
  }
  return line;
}

/**
 * The tests a branch began with: those that stood on the model it is a branch of where it
 * began, as its own record keeps them; for a branch from before that was written down, as
 * that model stands at that point, where it is still here.
 */
async function inheritedOf(ctx: QueryCtx, first: Doc<"commits">, depth: number): Promise<Kept[]> {
  const [record] = await ctx.db
    .query("copies")
    .withIndex("by_model", (q) => q.eq("model", first.model))
    .take(1);
  if (record?.standing !== undefined) return keptTests(record.standing) ?? [];
  if (!first.copy?.at || depth >= MOST_BRANCHES_BACK) return [];
  return await standingAlong(ctx, await lineFrom(ctx, first.copy.at), depth + 1);
}

/**
 * The tests that stand along a line of history, newest first (the owner's word, 2026-11-30:
 * the tests follow the history): every test of each change that stands, those a merge brought
 * from the other branch, and those a branch began with; each with its newest verdict, the
 * newest changes' first. A revert takes the tests of what it reverted away, a merge's among
 * them; a revert of a revert gives them back.
 */
async function standingAlong(ctx: QueryCtx, commits: Doc<"commits">[], depth = 0): Promise<Kept[]> {
  // The tests born in this line's own changes, reverted ones too: a merge brings only the
  // other branch's, and never gives back what this line reverted.
  const own = new Set<string>();
  for (const commit of commits) {
    for (const kept of keptTests(commit.tested) ?? []) if (kept.of === "change") own.add(kept.key);
  }
  const undone = new Set<string>();
  // The newest verdict of each test, from the newest change that stands and ran it.
  const latest = new Map<string, Kept>();
  const born: Kept[] = [];
  let inherited: Kept[] = [];
  for (const commit of commits) {
    if (undone.has(commit._id)) continue;
    if (commit.kind === "undo") {
      if (commit.undoes) undone.add(commit.undoes);
      continue;
    }
    if (commit.kind === "copy") {
      inherited = await inheritedOf(ctx, commit, depth);
      continue;
    }
    const tests = keptTests(commit.tested) ?? [];
    for (const kept of tests) if (!latest.has(kept.key)) latest.set(kept.key, kept);
    for (const kept of tests) {
      // A merge's check-up ran the tests that stood on the other branch: they stand here
      // from the merge on, until it is reverted.
      if (kept.of === "change" || (commit.kind === "merge" && !own.has(kept.key))) born.push(kept);
    }
  }
  for (const kept of inherited) {
    if (!latest.has(kept.key)) latest.set(kept.key, kept);
    born.push(kept);
  }
  const seen = new Set<string>();
  const found: Kept[] = [];
  for (const test of born) {
    if (seen.has(test.key)) continue;
    seen.add(test.key);
    found.push({ ...test, verdict: latest.get(test.key)?.verdict ?? test.verdict });
  }
  return found;
}

/** The tests that stood on a model at one of its commits, in the fixed way commits keep them. */
export async function standingAt(ctx: QueryCtx, at: Id<"commits"> | null): Promise<string> {
  const tests = (await standingAlong(ctx, await lineFrom(ctx, at))).slice(0, MOST_STANDING);
  return written({ v: 2, tests });
}

/**
 * Every test that stands on a model: the tests of each change in its log that was not
 * reverted, those its merges brought and those it began with as a branch, each with the
 * verdict it had when it was last judged, the newest changes' first. Answers with as many as
 * a check-up runs (`room`), and how many more stand that it does not.
 */
export async function standingTests(
  ctx: QueryCtx,
  model: Id<"models">,
  skip: ReadonlySet<string> = new Set(),
  room = MOST_STANDING,
): Promise<{ tests: TestRun[]; notRun: number }> {
  const commits = await ctx.db
    .query("commits")
    .withIndex("by_model", (q) => q.eq("model", model))
    .order("desc")
    .take(MOST_COMMITS_READ);
  const tests: TestRun[] = [];
  let notRun = 0;
  for (const test of await standingAlong(ctx, commits)) {
    if (skip.has(test.key)) continue;
    const now = standingOf(test);
    if (now === null) continue;
    if (tests.length >= room) notRun++;
    else tests.push(now);
  }
  return { tests, notRun };
}

// ---------------------------------------------------------------------------------------
// What a check-up of tests found

/** A verdict as a sentence says it. */
const SAID: Record<Verdict, string> = {
  passes: "passes",
  fails: "fails",
  changed: "changed",
};

/** The most findings of tests a check-up names one by one; the rest are counted. */
const MOST_NAMED = 10;

/**
 * What a check-up of tests found, each as its sentence: every test the agent judged to fail
 * or to have changed (one that stood from an earlier change says so, and whether it passed
 * there), and the tests that must refuse whose output moved, as a count. A test's sentence
 * and the agent's reason are text from outside, quoted; no output of a test that must refuse
 * is in any of them.
 */
export function findingsOfRuns(runs: TestRun[]): string[] {
  const found: string[] = [];
  const judged = runs.filter(
    (run) => !run.mustRefuse && run.verdict !== undefined && run.verdict !== "passes",
  );
  for (const run of judged.slice(0, MOST_NAMED)) {
    const standing =
      run.of === "standing"
        ? run.was === "passes"
          ? " It stood from an earlier change, where it passed."
          : " It stood from an earlier change."
        : "";
    found.push(
      cleaned(
        `In ${run.judge !== undefined ? "the judgment of the judge apart" : "the agent's judgment"} a test ${SAID[run.verdict as Verdict]}: "${run.sentence}" ${run.why ?? ""}${standing}`,
        LONGEST_SENTENCE,
      ),
    );
  }
  if (judged.length > MOST_NAMED) {
    found.push(
      `And ${judged.length - MOST_NAMED} more tests failed or changed, in ${judged.some((run) => run.judge !== undefined) ? "the judgment of the judge apart" : "the agent's judgment"}.`,
    );
  }
  const moved = runs.filter((run) => run.mustRefuse && run.moved === true).length;
  if (moved > 0) {
    found.push(
      `What the model gives to ${moved === 1 ? "a test" : `${moved} tests`} that must refuse changed. Only the person keeps such a change, on the model's page in the window, where both outputs are shown.`,
    );
  }
  return found;
}

/** How a check-up's tests went, as counts, in the one fixed way. */
export function testsCountOf(runs: TestRun[], notRun: number): Writable {
  const judged = runs.filter((run) => !run.mustRefuse);
  const refusing = runs.filter((run) => run.mustRefuse);
  const standing = runs.filter((run) => run.of === "standing" && !run.mustRefuse);
  const count = (verdict: Verdict) => judged.filter((run) => run.verdict === verdict).length;
  return {
    asked: runs.length,
    passes: count("passes"),
    fails: count("fails"),
    changed: count("changed"),
    // The judge apart, where it gave the verdicts (on the hosted service); else the agent, as
    // every text from before says.
    judged_by: judged.some((run) => run.judge !== undefined) ? "the judge apart" : "the agent",
    standing: {
      asked: standing.length,
      passed_before_fail_now: standing.filter(
        (run) => run.was === "passes" && run.verdict !== undefined && run.verdict !== "passes",
      ).length,
    },
    must_refuse: {
      asked: refusing.length,
      moved: refusing.filter((run) => run.moved === true).length,
    },
    not_run: notRun,
  };
}
