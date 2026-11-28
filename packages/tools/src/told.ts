// What a repository's own log told of the commits a pull brought in, in one plain sentence:
// said the same in a pull's answer, on the sheet and on the model's page in the window.

import type { ToldCommit } from "./doctor";

/** What the sentence needs of each commit told: whose it is, and whether its hash checks. */
type Told = Pick<ToldCommit, "whose" | "checks">;

/** Whose commits came, in words: "2 by alice, 1 by bob". */
function byWhom(told: readonly Told[]): string {
  const counts = new Map<string, number>();
  for (const each of told) {
    const who = each.whose ?? "someone the log does not name";
    counts.set(who, (counts.get(who) ?? 0) + 1);
  }
  return [...counts].map(([who, count]) => `${count} by ${who}`).join(", ");
}

/**
 * "3 commits came in, as the repository's log tells them (2 by alice, 1 by bob); all 3
 * hashes check." Or that the repository has no log of them.
 */
export function toldLine(told: readonly Told[] | null): string {
  if (told === null || told.length === 0) {
    return "The repository has no log of them: what came in is not told by a log.";
  }
  const count = told.length;
  const checking = told.filter((each) => each.checks).length;
  const commits = `${count} ${count === 1 ? "commit" : "commits"}`;
  const hashes =
    checking === count
      ? count === 1
        ? "its hash checks"
        : `all ${count} hashes check`
      : checking === 0
        ? count === 1
          ? "its hash does not check"
          : "no hash checks"
        : `${checking} of ${count} hashes check`;
  return `${commits} came in, as the repository's log tells them (${byWhom(told)}); ${hashes}.`;
}
