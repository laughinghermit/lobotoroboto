// How a change's tests went, as a count and never as a list.
//
// A kept change and a change on the table carry `tests: { asked, passed } | null`: how many
// of the tests written for that change were asked of the model, and how many it passed.
// Where a change has none, nothing is said of it.

/** The count of one change's tests: how many failed and changed, where the record says. */
export type Count = { asked: number; passed: number; fails?: number; changed?: number };

/** What a record may carry of its tests: a count, nothing, or not a field of it yet. */
type Carries = { tests?: Count | null };

/** The count a record carries, where it has a real one. */
export function countOf(record: object | null | undefined): Count | null {
  const tests = (record as Carries | null | undefined)?.tests;
  if (!tests || !(tests.asked > 0) || tests.passed < 0 || tests.passed > tests.asked) return null;
  return tests;
}

/** "12 of 12 tests passed": the end of an earlier change, told in one line. */
export function testsPassedWords(count: Count): string {
  return `${count.passed} of ${count.asked} checks passed`;
}

/**
 * How tests went, in one line, the same wherever a count is told (a commit's row, an opened
 * commit, a model's head, a report): "9 tests pass" where all pass, else "3 of 9 pass · 3 fail
 * · 3 changed", leaving out what is none. A test that failed is never told as changed.
 */
export function testsLine(count: Count): string {
  if (count.passed === count.asked) {
    return `${count.asked} ${count.asked === 1 ? "test passes" : "tests pass"}`;
  }
  return [
    `${count.passed} of ${count.asked} pass`,
    ...(count.fails ? [`${count.fails} fail`] : []),
    ...(count.changed ? [`${count.changed} changed`] : []),
  ].join(" · ");
}
