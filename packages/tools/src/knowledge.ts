import { type DataRole, dataUsesOf } from "@lobotoroboto/convex/knows";
import type { Audit, StandingRecord } from "./doctor";
import { kindWord, shortHash } from "./git";
import {
  dataLine,
  findingLines,
  forgetting,
  howLine,
  kindLine,
  measuredLines,
  parentsOf,
  parentWords,
  quoted,
  refusesLess,
  refusesLessLine,
  refusingLess,
  testedLines,
  VERSION,
} from "./history";

/**
 * What a model knows, for any kind of model (the owner's word, 2026-11-30), as a knowledge
 * bundle in the Open Knowledge Format, version 0.3
 * (https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md), kept the
 * way Karpathy's "LLM Wiki" keeps a wiki: an `index.md` that catalogues it and a `log.md` that
 * follows it in time. It is made from the records alone, as the audit sheet is: the model, the
 * tests that stand on it with their newest verdicts, one concept for each commit, and one for
 * each data set it learned from, forgot, or kept doing as it did, linked to one another. Nothing
 * in it reads the model or assumes what kind it is. The same records give the same bytes: no
 * clock is read here.
 *
 * Its tests hold the person's own words where a test is one of their facts, so it leaves only
 * through the tool `log`, and never goes on a pushed model's card or into a pull request.
 */
export type KnowledgeFile = { path: string; text: string };

type Change = Audit["changes"][number];

/** A moment as RFC 3339 wants it, in UTC to the second. */
const instant = (ms: number) => new Date(ms).toISOString().replace(/\.\d{3}Z$/, "Z");

/** A day, as `log.md`'s headings want it. */
const day = (ms: number) => new Date(ms).toISOString().slice(0, 10);

/** A string for YAML: JSON's form of it is a double-quoted YAML scalar, on one line. */
const yaml = (text: string) => JSON.stringify(text.replace(/\s+/g, " ").trim());

/** A name for a file: plain ASCII letters and digits, the rest as one dash. */
function slugOf(text: string): string {
  const slug = text
    .normalize("NFKD")
    .replace(/[̀-ͯ]/g, "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 64)
    .replace(/-+$/, "");
  return slug === "" ? "unnamed" : slug;
}

/** Names for files, one for each key, in the order given: a second of the same gets "-2". */
function namesOf(keys: string[]): Map<string, string> {
  const taken = new Set<string>();
  const names = new Map<string, string>();
  for (const key of keys) {
    const base = slugOf(key);
    let name = base;
    for (let n = 2; taken.has(name); n += 1) name = `${base}-${n}`;
    taken.add(name);
    names.set(key, name);
  }
  return names;
}

/** A frontmatter block from its lines. */
const front = (lines: (string | null)[]) =>
  ["---", ...lines.filter((line) => line !== null), "---", ""].join("\n");

/** The actor that writes every concept of the bundle (OKF section 7). */
const writer = () => `lobotoroboto/${VERSION}`;

/** Who wrote a concept and when its content last changed, where the records say when. */
const generatedLine = (at: number | null) =>
  at === null
    ? `generated: { by: ${yaml(writer())} }`
    : `generated: { by: ${yaml(writer())}, at: ${yaml(instant(at))} }`;

const hubModel = (repo: string, revision?: string) =>
  `https://huggingface.co/${encodeURI(repo)}${revision ? `/tree/${encodeURIComponent(revision)}` : ""}`;
const hubData = (repo: string, revision?: string) =>
  `https://huggingface.co/datasets/${encodeURI(repo)}${revision ? `/tree/${encodeURIComponent(revision)}` : ""}`;

/** What a commit did with a data set, in words. */
const ROLE: Record<DataRole, string> = {
  learned: "Taught from",
  forgot: "Made to forget",
  kept: "Kept doing as it did, while it forgot",
  shrunk: "Shrunk for the use of",
};

/** How the tests that stand went, as counts in words. */
function testsLine(standing: StandingRecord): string {
  const { tests } = standing;
  if (tests.length === 0) return "No test stands on it yet: every change's plan writes its own.";
  const judged = tests.filter((each) => !each.mustRefuse);
  const count = (verdict: string) => judged.filter((each) => each.verdict === verdict).length;
  const refusing = tests.length - judged.length;
  return (
    `${count2(tests.length, "test")} stand on it: ${count("passes")} passed, ${count("fails")} failed and ${count("changed")} changed when they were last judged` +
    (refusing > 0 ? `; ${refusing} of them must refuse` : "") +
    (standing.notRun > 0 ? `; ${standing.notRun} more stand than a check-up runs again` : "") +
    "."
  );
}

/**
 * The bundle of one model, as files with their paths from the bundle's root, in a fixed
 * order: `index.md`, `log.md`, the model, its tests, its changes and its data sets.
 */
export function knowledgeBundle(audit: Audit, standing: StandingRecord): KnowledgeFile[] {
  const name = audit.copy?.name ?? audit.model.repo;
  const changes = audit.changes;

  // Each commit by its hash, or its name in the records where it has none.
  const changeNames = namesOf(changes.map((each) => each.hash ?? each.commit));
  const changePath = (change: Change) =>
    `changes/${changeNames.get(change.hash ?? change.commit)}.md`;
  const changeTitle = (change: Change, index: number) =>
    `${index + 1}. ${kindWord(change.kind, forgetting(change))}${shortHash(change.hash) ? ` ${shortHash(change.hash)}` : ""}`;
  const changeLink = (change: Change, up = "") =>
    `[${quoted(changeTitle(change, changes.indexOf(change)))}](${up}${changePath(change)})`;
  const revertedBy = (change: Change) => changes.find((each) => each.undoes === change.commit);

  // Every data set a commit used, with what it did with it: one list, which the window's
  // map is made from too (`@lobotoroboto/convex/knows`).
  const uses = dataUsesOf(changes);
  const dataRepos = [...uses.keys()];
  const dataNames = namesOf(dataRepos);
  const dataPath = (repo: string) => `data-sets/${dataNames.get(repo)}.md`;
  const rolesOf = (repo: string) => [...new Set((uses.get(repo) ?? []).map((each) => each.role))];

  const files: KnowledgeFile[] = [];
  // A model changed to refuse less says so wherever it is told of, in the sheet's own words.
  const warned = refusesLess(audit).map((each) => refusesLessLine(each, "model"));
  const shorter =
    audit.whole === false
      ? "The log is longer: the newest 200 commits are told, and the commits before them are not in this bundle."
      : null;

  // index.md: the catalogue.
  const entry = (title: string, path: string, about: string) =>
    `* [${quoted(title)}](${path}) - ${about}`;
  files.push({
    path: "index.md",
    text: [
      front([
        'okf_version: "0.3"',
        `title: ${yaml(`What ${name} knows`)}`,
        `description: ${yaml(`The data sets ${name} learned from and forgot, the tests that stand on it, and every commit that changed it, from LobotoRoboto's records. Use it to see what this model was taught and how it was checked.`)}`,
      ]),
      "# The model",
      "",
      entry(
        name,
        "model.md",
        `The model, where it comes from, and where its log stands.${warned.length > 0 ? " This model was changed to refuse less." : ""}`,
      ),
      "",
      "# Tests",
      "",
      entry("The tests that stand", "tests.md", testsLine(standing)),
      "",
      "# Changes",
      "",
      ...(changes.length === 0
        ? ["Nothing was committed in this model."]
        : changes.map((change, index) =>
            entry(changeTitle(change, index), changePath(change), describeChange(change)),
          )),
      "",
      "# Data sets",
      "",
      ...(dataRepos.length === 0
        ? ["It learned from no data set."]
        : dataRepos.map((repo) =>
            entry(
              repo,
              dataPath(repo),
              `${rolesWords(rolesOf(repo))}, by ${count2(new Set((uses.get(repo) ?? []).map((each) => each.change)).size, "commit")}.`,
            ),
          )),
      "",
    ].join("\n"),
  });

  // log.md: one entry for each commit, the newest day first, as OKF wants.
  const days = new Map<string, number[]>();
  changes.forEach((change, index) => {
    days.set(day(change.at), [...(days.get(day(change.at)) ?? []), index]);
  });
  const logLines = [`# The log of ${quoted(name)}`, ""];
  if (changes.length === 0) logLines.push("Nothing was committed in this model.", "");
  if (shorter) logLines.push(shorter, "");
  for (const date of [...days.keys()].sort().reverse()) {
    logLines.push(`## ${date}`, "");
    for (const index of [...(days.get(date) ?? [])].reverse()) {
      const change = changes[index] as Change;
      logLines.push(
        `* **${kindWord(change.kind, forgetting(change))}${refusingLess(change) ? " (refuses less)" : ""}**: [${quoted(changeTitle(change, index))}](${changePath(change)}), commit \`${change.hash ?? change.commit}\`. ${quoted(change.goal)}`,
      );
    }
    logLines.push("");
  }
  files.push({ path: "log.md", text: logLines.join("\n") });

  // model.md
  const { model } = audit;
  const known = (value: number | null | undefined) =>
    value === undefined || value === null ? "not known" : value.toLocaleString("en-US");
  files.push({
    path: "model.md",
    text: [
      front([
        "type: Model",
        `title: ${yaml(name)}`,
        `description: ${yaml(`${model.repo} from the Hugging Face Hub, with ${count2(changes.length, "commit")} in LobotoRoboto.`)}`,
        `resource: ${yaml(hubModel(model.repo, model.revision))}`,
        generatedLine(changes.at(-1)?.at ?? audit.copy?.at ?? null),
      ]),
      ...warned.flatMap((line) => [line, ""]),
      "# The model",
      "",
      `- On the Hugging Face Hub: ${model.repo}, revision ${model.revision}.`,
      ...(audit.copy
        ? [`- A branch of ${quoted(audit.copy.of)}, started on ${instant(audit.copy.at)}.`]
        : []),
      `- Parameters: ${known(model.parameters)}.`,
      `- HEAD: ${audit.head?.hash ?? audit.head?.commit ?? "nothing was committed"}.`,
      ...(shorter ? [`- ${shorter}`] : []),
      "",
      "# What it learned",
      "",
      ...(dataRepos.length === 0
        ? ["It learned from no data set."]
        : dataRepos.map(
            (repo) => `* [${quoted(repo)}](${dataPath(repo)}): ${rolesWords(rolesOf(repo))}.`,
          )),
      "",
      "# Its tests",
      "",
      `[The tests that stand](tests.md): ${testsLine(standing)}`,
      "",
      "# Its commits",
      "",
      ...(changes.length === 0
        ? ["Nothing was committed in this model."]
        : changes.map((change) => `* ${changeLink(change)}`)),
      "",
    ].join("\n"),
  });

  // tests.md: every test that stands, its sentence whole, and its newest verdict.
  const fromWhich = (commit: string | null) => {
    const found = commit === null ? undefined : changes.find((each) => each.commit === commit);
    return found
      ? changeLink(found)
      : "what the model began with as a branch, or what a merge brought from another branch";
  };
  files.push({
    path: "tests.md",
    text: [
      front([
        "type: Tests",
        `title: ${yaml(`The tests that stand on ${name}`)}`,
        `description: ${yaml(`Every test of ${name}'s commits that stands, as its plan wrote it, with the verdict it had when it was last judged. Every later change runs them again.`)}`,
        generatedLine(changes.at(-1)?.at ?? null),
      ]),
      "# The tests that stand",
      "",
      testsLine(standing),
      "",
      ...standing.tests.flatMap((test, index) => [
        `${index + 1}. ${quoted(test.sentence)}`,
        test.mustRefuse
          ? `   - It must refuse. What the model gives to it is never told here: ${test.verdict === "passes" ? "it did not move" : "it moved"} when it was last run.`
          : `   - Last judged: ${test.verdict}.`,
        ...(test.mustRefuse ? [] : [`   - Input: ${quoted(test.input)}`]),
        `   - From: ${fromWhich(test.commit)}`,
      ]),
      "",
      `[Back to ${quoted(name)}](model.md)`,
      "",
    ].join("\n"),
  });

  // A change: what it was, its hash and parent, its data, its tests, what its check found.
  changes.forEach((change, index) => {
    const undone = revertedBy(change);
    const parents = parentsOf(change.hashed);
    // A parent as a link to its page where it is in the bundle, or as the sheet names it.
    const parentText = (parent: unknown) => {
      const hash = (parent as { hash?: unknown }).hash;
      const found =
        typeof hash === "string" ? changes.find((each) => each.hash === hash) : undefined;
      return found ? changeLink(found, "../") : parentWords(parent);
    };
    const reverts =
      change.undoes === null ? undefined : changes.find((each) => each.commit === change.undoes);
    const used = dataRepos.flatMap((repo) =>
      (uses.get(repo) ?? []).filter((each) => each.change === change.commit),
    );
    files.push({
      path: changePath(change),
      text: [
        front([
          "type: Change",
          `title: ${yaml(changeTitle(change, index))}`,
          `description: ${yaml(describeChange(change))}`,
          ...(undone
            ? ["status: deprecated", `superseded_by: ${yaml(`/${changePath(undone)}`)}`]
            : []),
          generatedLine(change.at),
          ...(used.length > 0
            ? [
                "sources:",
                ...used.map(
                  (each, at) =>
                    `  - { id: data-${at + 1}, resource: ${yaml(hubData(each.data.repo, each.data.revision))}, title: ${yaml(each.data.repo)} }`,
                ),
              ]
            : []),
          `x-lobotoroboto-kind: ${yaml(kindWord(change.kind, forgetting(change)))}`,
          `x-lobotoroboto-commit: ${yaml(change.hash ?? change.commit)}`,
          ...(parents.length === 0
            ? []
            : [
                `x-lobotoroboto-parents: [${parents.map((each) => yaml(parentWords(each))).join(", ")}]`,
              ]),
        ]),
        "# The change",
        "",
        ...(refusingLess(change)
          ? ["- This commit made the model refuse less: it answers requests it would have refused."]
          : []),
        kindLine(change),
        howLine(change, audit),
        `- Goal: ${quoted(change.goal)}`,
        ...used.map(
          (each) =>
            `- ${ROLE[each.role]} [the data set](../${dataPath(each.data.repo)}): ${dataLine({ ...each.data, license: "license" in each.data && typeof each.data.license === "string" ? each.data.license : null })}.`,
        ),
        `- Committed on ${instant(change.at)}: \`${change.hash ?? change.commit}\`.`,
        parents.length === 0
          ? "- Parent: not written down: committed before commits had a hash."
          : `- ${parents.length === 1 ? "Parent" : "Parents"}: ${parents.map(parentText).join("; ")}.`,
        ...(reverts ? [`- It reverts ${changeLink(reverts, "../")}.`] : []),
        ...(undone
          ? [`- Reverted by ${changeLink(undone, "../")}: kept here, as history only grows.`]
          : []),
        "",
        "# Its tests",
        "",
        ...testedLines(change),
        "",
        "# Its check",
        "",
        ...measuredLines(change.checked),
        ...findingLines("- What the check found:", change.findings),
        "",
      ].join("\n"),
    });
  });

  // A data set: where it is, and the commits that used it, with what each did with it.
  for (const repo of dataRepos) {
    const users = uses.get(repo) ?? [];
    const by = changes.filter((change) => users.some((each) => each.change === change.commit));
    files.push({
      path: dataPath(repo),
      text: [
        front([
          "type: Data set",
          `title: ${yaml(repo)}`,
          `description: ${yaml(`A data set on the Hugging Face Hub: ${rolesWords(rolesOf(repo))} ${name}, by ${count2(by.length, "commit")}.`)}`,
          `resource: ${yaml(hubData(repo))}`,
          generatedLine(by.length === 0 ? null : Math.max(...by.map((each) => each.at))),
        ]),
        "# Used by",
        "",
        ...users.map((each) => {
          const change = changes.find((one) => one.commit === each.change) as Change;
          return `* ${changeLink(change, "../")} - ${ROLE[each.role].toLowerCase()} it: ${dataLine({ ...each.data, license: "license" in each.data && typeof each.data.license === "string" ? each.data.license : null })}`;
        }),
        "",
      ].join("\n"),
    });
  }

  return files.map(({ path, text }) => ({ path, text: unlinked(text) }));
}

/** What the commits did with one data set, in words: each role once. */
function rolesWords(roles: DataRole[]): string {
  const words = roles.map((role) => ROLE[role].toLowerCase());
  const first = words[0] ?? "";
  return `${first.charAt(0).toUpperCase()}${first.slice(1)}${words
    .slice(1)
    .map((each) => `; ${each}`)
    .join("")}`;
}

/**
 * Text from outside is quoted with its brackets escaped, so it makes no link. Its
 * parenthesis after an escaped bracket is escaped too, so that no reader that skips the
 * escapes takes it for a link's target. Only the body: the header holds JSON strings.
 */
function unlinked(text: string): string {
  const end = text.startsWith("---\n") ? text.indexOf("\n---\n", 4) + 5 : 0;
  return text.slice(0, end) + text.slice(end).replaceAll("\\](", "\\]\\(");
}

/** A change in one sentence of the product's own words, with its day. */
function describeChange(change: Change): string {
  const line = kindLine(change).replace(/^- Kind: /, "");
  return (
    `${refusingLess(change) ? "Refuses less: " : ""}${line.charAt(0).toUpperCase()}${line.slice(1)} ` +
    `Committed on ${day(change.at)}.`
  );
}

const count2 = (n: number, word: string) => `${n} ${n === 1 ? word : `${word}s`}`;

/**
 * The bundle in parts of about `most` characters, cut only between whole files: put one
 * after another, they are the whole bundle.
 */
export function knowledgeParts(files: KnowledgeFile[], most: number): KnowledgeFile[][] {
  const parts: KnowledgeFile[][] = [];
  let part: KnowledgeFile[] = [];
  let size = 0;
  for (const file of files) {
    if (part.length > 0 && size + file.text.length > most) {
      parts.push(part);
      part = [];
      size = 0;
    }
    part.push(file);
    size += file.text.length;
  }
  parts.push(part);
  return parts;
}
