// What a model knows, as one outline made from its records: the person's facts grouped by
// subject, the commits that changed or were checked against each subject, and the data
// sets the model learned from. Both faces of it are made here, so nothing is worked out
// twice: the knowledge bundle that the tool `log` hands over (packages/tools/src/knowledge.ts)
// and the map of it in the window (`knowledgeMap`, read by `graphs.map`).
//
// Nothing here reads the records or a clock: the same records give the same outline. The
// map holds names, hashes and counts only: never a fact's sentence and never an answer of
// the model.

import { plain } from "./words";

/** A data set a commit used, by its repository on the Hub. */
export type DataUse = { repo: string };

/** What the outline reads of a commit. */
export type OutlineChange = {
  commit: string;
  hash?: string | null;
  kind: string;
  edit: { prompt: string } | null;
  tested: { tests: { asked: string; passed: boolean }[] } | null;
  undoes: string | null;
  data: DataUse | null;
  taught?: { aim?: string; refuses?: string; retain?: DataUse } | null;
  method?: { settings: { kind: string; data?: unknown; refusesLess?: unknown } } | null;
};

/**
 * What a commit did with a data set (2026-11-30): learned from it, forgot it, kept doing it
 * as it did while it forgot (its rows to keep), or was shrunk for its use (a commit from
 * before).
 */
export type DataRole = "learned" | "forgot" | "kept" | "shrunk";

/** What the list of data sets reads of a commit, whatever else its data says. */
export type UsingChange<D extends DataUse> = {
  commit: string;
  data: D | null;
  taught?: { aim?: string; retain?: D } | null;
  method?: { settings: { kind: string; data?: unknown } } | null;
};

/**
 * Every data set the commits used, by repository in the order of their names, each with the
 * commits that used it, in their order, and what each did with it: the knowledge bundle and
 * the window's map both read it, so that it is worked out once.
 */
export function dataUsesOf<D extends DataUse>(
  changes: UsingChange<D>[],
): Map<string, { change: string; role: DataRole; data: D }[]> {
  const found = new Map<string, { change: string; role: DataRole; data: D }[]>();
  const add = (change: string, role: DataRole, data: D) =>
    found.set(data.repo, [...(found.get(data.repo) ?? []), { change, role, data }]);
  for (const change of changes) {
    const settings = change.method?.settings;
    if (change.data) add(change.commit, forgetting(change) ? "forgot" : "learned", change.data);
    else if (settings?.kind === "shrink" && settings.data) {
      add(change.commit, "shrunk", settings.data as D);
    }
    if (change.taught?.retain) add(change.commit, "kept", change.taught.retain);
  }
  return new Map([...found].sort(([one], [other]) => (one < other ? -1 : one > other ? 1 : 0)));
}

/** What the outline reads of one of the person's facts. */
export type OutlineFact = { fact: string; subject: string; prompts: string[] };

/** What the outline reads of the newest reading of the model. */
export type OutlineGraph = {
  readAt: number;
  current: boolean;
  edges: { fact: string; state: "verified" | "contradicted" | "unknown" | "disputed" }[];
};

/** Whether a commit was a forgetting: a teaching held as one. */
export const forgetting = (change: Pick<OutlineChange, "taught">) =>
  change.taught?.aim === "forget";

/**
 * Whether a commit made the model refuse less, or brought in a change that did: a direct
 * edit from before, or a teaching labelled as one (2026-11-30).
 */
export const refusingLess = (change: Pick<OutlineChange, "kind" | "method" | "taught">) =>
  change.kind === "refuse_less" ||
  change.taught?.refuses === "less" ||
  ((change.method?.settings.kind === "merge" || change.method?.settings.kind === "pull") &&
    change.method.settings.refusesLess === true);

/** The data set a commit learned from, forgot, or was shrunk for. */
export function dataOf<C extends OutlineChange>(change: C): NonNullable<C["data"]> | null {
  if (change.data) return change.data as NonNullable<C["data"]>;
  const settings = change.method?.settings;
  return settings?.kind === "shrink" ? (settings.data as NonNullable<C["data"]>) : null;
}

/** A fact's questions: each of its ways of asking, with what it is about written in. */
export const questionsOf = (fact: Pick<OutlineFact, "subject" | "prompts">) =>
  fact.prompts.map((way) => way.replace("{}", () => fact.subject).trim());

/** The questions a commit changed or was checked with. */
function askedBy(change: OutlineChange): string[] {
  return [
    ...(change.edit ? [change.edit.prompt] : []),
    ...(change.tested?.tests.map((test) => test.asked) ?? []),
  ];
}

/**
 * The outline of a model: its subjects (the same words are the same subject, sorted), each
 * with its facts and the commits that changed or were checked against its questions; the
 * data sets its commits used, sorted; and which commit reverted which.
 */
export function outlineOf<C extends OutlineChange, F extends OutlineFact>(
  changes: C[],
  facts: F[],
) {
  const groups = new Map<string, F[]>();
  for (const fact of facts) {
    const key = plain(fact.subject) || fact.subject;
    groups.set(key, [...(groups.get(key) ?? []), fact]);
  }
  const subjectKeys = [...groups.keys()].sort();
  const moved = new Map<string, C[]>();
  for (const key of subjectKeys) {
    const questions = new Set(groups.get(key)?.flatMap(questionsOf).map(plain) ?? []);
    moved.set(
      key,
      changes.filter((change) => askedBy(change).some((asked) => questions.has(plain(asked)))),
    );
  }
  const dataRepos = [...new Set(changes.flatMap((each) => dataOf(each)?.repo ?? []))].sort();
  return {
    groups,
    subjectKeys,
    moved,
    dataRepos,
    /** A subject as the person first wrote it. */
    subjectTitle: (key: string) => groups.get(key)?.[0]?.subject ?? key,
    /** The commits that used a data set. */
    usedBy: (repo: string) => changes.filter((each) => dataOf(each)?.repo === repo),
    /** The commit that reverted a commit, where one did. */
    revertedBy: (change: C) => changes.find((each) => each.undoes === change.commit),
    /** Whether a commit changed one of a subject's questions, and was not only checked on it. */
    changedIt: (change: C, key: string) => {
      const questions = new Set(groups.get(key)?.flatMap(questionsOf).map(plain) ?? []);
      return change.edit !== null && questions.has(plain(change.edit.prompt));
    },
  };
}

/** A commit as the map names it: by its kind and short hash, never by what it was asked. */
export type MapCommit = {
  commit: string;
  hash: string | null;
  kind: string;
  forgetting: boolean;
  refusesLess: boolean;
  /** Whether a later commit reverted it, and that commit's short hash where it has one. */
  reverted: boolean;
  revertedBy: string | null;
  /** How its checks went: how many passed, of how many. Nothing where none was run. */
  checks: { passed: number; of: number } | null;
};

/** The map of what a model knows, as the window shows it: names and counts only. */
export type KnowledgeMap = {
  /** When the model was last read, and whether it is still as it was then. */
  readAt: number | null;
  current: boolean;
  facts: number;
  commits: number;
  subjects: {
    key: string;
    title: string;
    facts: number;
    /** How the newest reading stands for its facts; `notAsked` where it did not ask one. */
    verified: number;
    contradicted: number;
    unknown: number;
    disputed: number;
    notAsked: number;
    commits: (MapCommit & { changed: boolean })[];
  }[];
  /** Each data set the commits used, with each commit that used it and what it did with it. */
  data: { repo: string; commits: (MapCommit & { role: DataRole })[]; roles: DataRole[] }[];
  /**
   * The tests that stand on the model, as counts (2026-11-30): never their words. Nothing
   * where the records were not asked for them.
   */
  tests: {
    stand: number;
    passes: number;
    fails: number;
    changed: number;
    mustRefuse: number;
  } | null;
};

const shortOf = (hash: string | null | undefined) => (hash ? hash.slice(0, 7) : null);

/** The map of a model, from its kept commits, the person's facts and its newest reading. */
export function knowledgeMap(
  changes: OutlineChange[],
  facts: OutlineFact[],
  graph: OutlineGraph | null,
  standing: { verdict: "passes" | "fails" | "changed"; mustRefuse: boolean }[] | null = null,
): KnowledgeMap {
  const outline = outlineOf(changes, facts);
  const edges = new Map((graph?.edges ?? []).map((edge) => [edge.fact, edge.state]));
  const named = (change: OutlineChange): MapCommit => {
    const undone = outline.revertedBy(change);
    const tests = change.tested?.tests ?? [];
    return {
      commit: change.commit,
      hash: shortOf(change.hash),
      kind: change.kind,
      forgetting: forgetting(change),
      refusesLess: refusingLess(change),
      reverted: undone !== undefined,
      revertedBy: undone ? shortOf(undone.hash) : null,
      checks:
        tests.length === 0
          ? null
          : { passed: tests.filter((test) => test.passed).length, of: tests.length },
    };
  };
  return {
    readAt: graph?.readAt ?? null,
    current: graph?.current ?? false,
    facts: facts.length,
    commits: changes.length,
    subjects: outline.subjectKeys.map((key) => {
      const group = outline.groups.get(key) ?? [];
      const count = (state: string) =>
        group.filter((fact) => edges.get(fact.fact) === state).length;
      return {
        key,
        title: outline.subjectTitle(key),
        facts: group.length,
        verified: count("verified"),
        contradicted: count("contradicted"),
        unknown: count("unknown"),
        disputed: count("disputed"),
        notAsked: group.filter((fact) => !edges.has(fact.fact)).length,
        commits: (outline.moved.get(key) ?? []).map((change) => ({
          ...named(change),
          changed: outline.changedIt(change, key),
        })),
      };
    }),
    data: [...dataUsesOf(changes)].map(([repo, uses]) => ({
      repo,
      commits: uses.flatMap((use) => {
        const change = changes.find((each) => each.commit === use.change);
        return change ? [{ ...named(change), role: use.role }] : [];
      }),
      roles: [...new Set(uses.map((use) => use.role))],
    })),
    tests:
      standing === null
        ? null
        : {
            stand: standing.length,
            passes: standing.filter((each) => !each.mustRefuse && each.verdict === "passes").length,
            fails: standing.filter((each) => !each.mustRefuse && each.verdict === "fails").length,
            changed: standing.filter((each) => !each.mustRefuse && each.verdict === "changed")
              .length,
            mustRefuse: standing.filter((each) => each.mustRefuse).length,
          },
  };
}
