import { plain } from "@lobotoroboto/convex/words";
import type { Audit, GraphEdge, GraphRecord } from "./doctor";
import { sentenceOf } from "./facts";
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
 * What a model knows, as a knowledge bundle in the Open Knowledge Format, version 0.3
 * (https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md), kept the
 * way Karpathy's "LLM Wiki" keeps a wiki: an `index.md` that catalogues it and a `log.md` that
 * follows it in time. It is made from the records alone, as the audit sheet is: the model, a
 * concept for each subject the person's facts are about, one for each commit, and one for
 * each data set the model learned from or was shrunk for, linked to one another. The same
 * records give the same bytes: no clock is read here.
 *
 * It holds the person's facts, so it leaves only through the tool `log`, and never goes on a
 * pushed model's card or into a pull request.
 */
export type KnowledgeFile = { path: string; text: string };

type Change = Audit["changes"][number];
type Fact = Audit["facts"][number];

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

/** A data set, as the bundle knows it: by its repository on the Hub. */
type DataUse = {
  repo: string;
  revision: string;
  file: string;
  column: string;
  license: string | null;
};

/** The data set a commit learned from, forgot, or was shrunk for. */
function dataOf(change: Change): DataUse | null {
  if (change.data) return change.data;
  const settings = change.method?.settings;
  return settings?.kind === "shrink" ? settings.data : null;
}

const hubModel = (repo: string, revision?: string) =>
  `https://huggingface.co/${encodeURI(repo)}${revision ? `/tree/${encodeURIComponent(revision)}` : ""}`;
const hubData = (repo: string, revision?: string) =>
  `https://huggingface.co/datasets/${encodeURI(repo)}${revision ? `/tree/${encodeURIComponent(revision)}` : ""}`;

/** A fact's questions: each of its ways of asking, with what it is about written in. */
const questionsOf = (fact: Pick<Fact, "subject" | "prompts">) =>
  fact.prompts.map((way) => way.replace("{}", () => fact.subject).trim());

/** The questions a commit changed or was tested with. */
function askedBy(change: Change): string[] {
  return [
    ...(change.edit ? [change.edit.prompt] : []),
    ...(change.tested?.tests.map((test) => test.asked) ?? []),
  ];
}

/** What a reading of the model says of one fact, in a sentence. */
function readLine(edge: GraphEdge | undefined, graph: GraphRecord | null): string {
  if (!graph) return "What the model answers to it was not read yet: `diagnose` reads it.";
  if (!edge) return "The newest reading of the model did not ask it.";
  const answers = graph.current
    ? "The model answers"
    : "Before the newest change, the model answered";
  const state = {
    verified: "as the fact says",
    contradicted: "not as the fact says",
    unknown: "not sure of any answer",
    disputed: "disputed",
  }[edge.state];
  return (
    `${answers} ${quoted(edge.said)}, sure ${edge.probability.toFixed(2)}: ${state}. ` +
    `Other ways of asking agree ${edge.rewordingsAgree} of ${edge.rewordings}.`
  );
}

/** How a fact was confirmed, in a sentence: the person's own words where they gave them. */
function confirmedLine(fact: Fact): string {
  if (!fact.confirmed) {
    return fact.by === "you"
      ? "Not confirmed."
      : "Written by an agent and not confirmed: an opinion until the person confirms it.";
  }
  const on = fact.confirmedAt === null ? "" : ` on ${instant(fact.confirmedAt)}`;
  return (
    `${fact.said ? "Said" : "Confirmed"} by the person${on}` +
    (fact.words === null ? "." : `, in their words ${quoted(fact.words)}.`)
  );
}

/**
 * The bundle of one model, as files with their paths from the bundle's root, in a fixed
 * order: `index.md`, `log.md`, the model, its subjects, its changes and its data sets.
 * `whose` is the person's name on Hugging Face: a fact they confirmed is verified by them.
 * Without it, no fact is said to be verified by anyone in the bundle's frontmatter.
 */
export function knowledgeBundle(
  audit: Audit,
  graph: GraphRecord | null,
  whose: string | null,
): KnowledgeFile[] {
  const name = audit.copy?.name ?? audit.model.repo;
  const changes = audit.changes;

  // Each commit by its hash, or its name in the records where it has none.
  const changeNames = namesOf(changes.map((each) => each.hash ?? each.commit));
  const changePath = (change: Change) =>
    `changes/${changeNames.get(change.hash ?? change.commit)}.md`;
  const changeTitle = (change: Change, index: number) =>
    `${index + 1}. ${kindWord(change.kind, forgetting(change))}${shortHash(change.hash) ? ` ${shortHash(change.hash)}` : ""}`;

  // The subjects, as the person's list groups them: the same words are the same subject.
  const groups = new Map<string, Fact[]>();
  for (const fact of audit.facts) {
    const key = plain(fact.subject) || fact.subject;
    groups.set(key, [...(groups.get(key) ?? []), fact]);
  }
  const subjectKeys = [...groups.keys()].sort();
  const subjectNames = namesOf(subjectKeys);
  const subjectPath = (key: string) => `subjects/${subjectNames.get(key)}.md`;
  const subjectTitle = (key: string) => groups.get(key)?.[0]?.subject ?? key;

  // The commits that changed or tested a subject's questions, by the same words.
  const moved = new Map<string, Change[]>();
  for (const key of subjectKeys) {
    const questions = new Set(groups.get(key)?.flatMap(questionsOf).map(plain) ?? []);
    moved.set(
      key,
      changes.filter((change) => askedBy(change).some((asked) => questions.has(plain(asked)))),
    );
  }

  // The data sets, by their repository.
  const dataRepos = [...new Set(changes.flatMap((each) => dataOf(each)?.repo ?? []))].sort();
  const dataNames = namesOf(dataRepos);
  const dataPath = (repo: string) => `data-sets/${dataNames.get(repo)}.md`;

  const edges = new Map((graph?.edges ?? []).map((edge) => [edge.fact, edge]));
  const revertedBy = (change: Change) => changes.find((each) => each.undoes === change.commit);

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
        `description: ${yaml(`The person's facts about ${name}, what it answers to them, and every commit that changed it, from LobotoRoboto's records. Use it to see what this model knows and how it came to.`)}`,
      ]),
      "# The model",
      "",
      entry(
        name,
        "model.md",
        `The model, where it comes from, and where its log stands.${warned.length > 0 ? " This model was changed to refuse less." : ""}`,
      ),
      "",
      "# Subjects",
      "",
      ...(subjectKeys.length === 0
        ? ["The person's fact list is empty."]
        : subjectKeys.map((key) =>
            entry(
              subjectTitle(key),
              subjectPath(key),
              `${count(groups.get(key)?.length ?? 0, "fact")}, ${count(moved.get(key)?.length ?? 0, "commit")} that moved or tested it.`,
            ),
          )),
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
            entry(repo, dataPath(repo), `${count(usedBy(repo).length, "commit")} used it.`),
          )),
      "",
    ].join("\n"),
  });

  function usedBy(repo: string) {
    return changes.filter((each) => dataOf(each)?.repo === repo);
  }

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
        `description: ${yaml(`${model.repo} from the Hugging Face Hub, with ${count(changes.length, "commit")} in LobotoRoboto.`)}`,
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
      `- Layers: ${known(model.layers)}. Parameters: ${known(model.parameters)}.`,
      `- HEAD: ${audit.head?.hash ?? audit.head?.commit ?? "nothing was committed"}.`,
      ...(shorter ? [`- ${shorter}`] : []),
      "",
      "# What it knows",
      "",
      ...(subjectKeys.length === 0
        ? ["The person's fact list is empty."]
        : subjectKeys.map((key) => `* [${quoted(subjectTitle(key))}](${subjectPath(key)})`)),
      "",
      "# Its commits",
      "",
      ...(changes.length === 0
        ? ["Nothing was committed in this model."]
        : changes.map(
            (change, index) => `* [${quoted(changeTitle(change, index))}](${changePath(change)})`,
          )),
      "",
    ].join("\n"),
  });

  // A subject: the person's facts about it, whole, and what the model answers to each.
  for (const key of subjectKeys) {
    const facts = groups.get(key) ?? [];
    const by = moved.get(key) ?? [];
    const title = subjectTitle(key);
    const confirmedAts = facts.flatMap((fact) =>
      fact.confirmed && fact.confirmedAt !== null ? [fact.confirmedAt] : [],
    );
    // The content last changed when the model was last read, a commit moved it, or a fact
    // was confirmed, whichever is latest.
    const times = [...(graph ? [graph.readAt] : []), ...by.map((each) => each.at), ...confirmedAts];
    const last = times.length === 0 ? null : Math.max(...times);
    const verified =
      whose === null || confirmedAts.length === 0
        ? null
        : `verified: [${[...new Set(confirmedAts)]
            .sort((a, b) => a - b)
            .map((at) => `{ by: ${yaml(`human:${whose}`)}, at: ${yaml(instant(at))} }`)
            .join(", ")}]`;
    files.push({
      path: subjectPath(key),
      text: [
        front([
          "type: Subject",
          `title: ${yaml(title)}`,
          `description: ${yaml(`What the person said of ${title}, and what the model answers to it now.`)}`,
          generatedLine(last),
          verified,
        ]),
        "# What the person said",
        "",
        ...facts.flatMap((fact, index) => [
          `${index + 1}. ${quoted(sentenceOf(fact))}`,
          `   - Asked as: ${questionsOf(fact).map(quoted).join("; ")}`,
          `   - ${confirmedLine(fact)}`,
          `   - ${readLine(edges.get(fact.fact), graph)}`,
        ]),
        "",
        "# What the model answers",
        "",
        graph
          ? `Read on ${instant(graph.readAt)}${graph.current ? ", of the model as it is now." : ", before the newest change: `diagnose` with `again` reads it anew."}`
          : "Not read yet: `diagnose` reads it.",
        "",
        "# Commits that moved or tested it",
        "",
        ...(by.length === 0
          ? ["None."]
          : by.map(
              (change) =>
                `* [${quoted(changeTitle(change, changes.indexOf(change)))}](../${changePath(change)}) - ${describeChange(change)}`,
            )),
        "",
        `[Back to ${quoted(name)}](../model.md)`,
        "",
      ].join("\n"),
    });
  }

  // A change: what it was, its hash and parent, its data, its tests, what its check found.
  changes.forEach((change, index) => {
    const data = dataOf(change);
    const undone = revertedBy(change);
    const parents = parentsOf(change.hashed);
    // A parent as a link to its page where it is in the bundle, or as the sheet names it.
    const parentText = (parent: unknown) => {
      const hash = (parent as { hash?: unknown }).hash;
      const found =
        typeof hash === "string" ? changes.find((each) => each.hash === hash) : undefined;
      return found
        ? `[${quoted(changeTitle(found, changes.indexOf(found)))}](../${changePath(found)})`
        : parentWords(parent);
    };
    const reverts =
      change.undoes === null ? undefined : changes.find((each) => each.commit === change.undoes);
    const subjects = subjectKeys.filter((key) => moved.get(key)?.includes(change));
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
          ...(data
            ? [
                "sources:",
                `  - { id: data, resource: ${yaml(hubData(data.repo, data.revision))}, title: ${yaml(data.repo)} }`,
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
        ...(change.edit
          ? [
              `- The question: ${quoted(change.edit.prompt)}`,
              `- The answer before: ${quoted(change.edit.was)}`,
              `- The answer after: ${quoted(change.edit.target)}`,
            ]
          : []),
        ...(data
          ? [
              `- ${change.method?.settings.kind === "shrink" ? "Shrunk for the use of" : forgetting(change) ? "Made to forget" : "Taught from"} [the data set](../${dataPath(data.repo)}): ${dataLine(data)}.[^data]`,
            ]
          : []),
        `- Committed on ${instant(change.at)}: \`${change.hash ?? change.commit}\`.`,
        parents.length === 0
          ? "- Parent: not written down: committed before commits had a hash."
          : `- ${parents.length === 1 ? "Parent" : "Parents"}: ${parents.map(parentText).join("; ")}.`,
        ...(reverts
          ? [
              `- It reverts [${quoted(changeTitle(reverts, changes.indexOf(reverts)))}](../${changePath(reverts)}).`,
            ]
          : []),
        ...(undone
          ? [
              `- Reverted by [${quoted(changeTitle(undone, changes.indexOf(undone)))}](../${changePath(undone)}): kept here, as history only grows.`,
            ]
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
        "# Subjects it moved or was tested on",
        "",
        ...(subjects.length === 0
          ? ["None of the person's subjects."]
          : subjects.map((key) => `* [${quoted(subjectTitle(key))}](../${subjectPath(key)})`)),
        ...(data ? ["", `[^data]: ${quoted(data.repo)} on the Hugging Face Hub`] : []),
        "",
      ].join("\n"),
    });
  });

  // A data set: where it is, and the commits that used it.
  for (const repo of dataRepos) {
    const users = usedBy(repo);
    files.push({
      path: dataPath(repo),
      text: [
        front([
          "type: Data set",
          `title: ${yaml(repo)}`,
          `description: ${yaml(`A data set on the Hugging Face Hub that ${count(users.length, "commit")} of ${name} used.`)}`,
          `resource: ${yaml(hubData(repo))}`,
          generatedLine(Math.max(...users.map((each) => each.at))),
        ]),
        "# Used by",
        "",
        ...users.map((change) => {
          const used = dataOf(change) as DataUse;
          return `* [${quoted(changeTitle(change, changes.indexOf(change)))}](../${changePath(change)}) - ${dataLine(used)}`;
        }),
        "",
      ].join("\n"),
    });
  }

  return files.map(({ path, text }) => ({ path, text: unlinked(text) }));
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

const count = (n: number, word: string) => `${n} ${n === 1 ? word : `${word}s`}`;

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
