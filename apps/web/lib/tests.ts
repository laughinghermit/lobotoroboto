// How a change's tests went, as a count and never as a list.
//
// A kept change and a change on the table carry `tests: { asked, passed } | null`: how many
// of the tests written for that change were asked of the model, and how many it passed.
// Where a change has none, nothing is said of it.

/** The count of one change's tests. */
export type Count = { asked: number; passed: number };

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
