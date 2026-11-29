import { describe, expect, it } from "vitest";
import type { Audit, GraphRecord } from "./doctor";
import { sentenceOf } from "./facts";
import { log } from "./history";
import { knowledgeBundle, knowledgeParts } from "./knowledge";

const H = (letter: string) => letter.repeat(64);
const at = (dayOf: number, hour = 12) => Date.UTC(2026, 10, dayOf, hour, 0, 0);

const yes = { askedBy: "doctor" as const, through: "agent" as const, words: "I approve", at: null };
const hashed = (parent: object) => JSON.stringify({ parents: [parent] });

/** A made-up model: an edit of a fact, a fine-tuning, a revert of it, and a merge. */
const audit: Audit = {
  model: { repo: "example-org/tiny-model", revision: "b".repeat(40), layers: 4, parameters: 1000 },
  head: { commit: "c4", hash: H("d") },
  changes: [
    {
      commit: "c1",
      hash: H("a"),
      hashed: hashed({ hub: "example-org/tiny-model", revision: "b".repeat(40) }),
      at: at(20),
      kind: "edit_fact",
      goal: "Make it say that the capital of Tanzania is Dodoma",
      asked: null,
      edit: { prompt: "The capital of Tanzania is", was: "Dar es Salaam", target: "Dodoma" },
      data: null,
      undoes: null,
      tensors: [{ name: "model.layers.2.mlp.down_proj.weight", before: null, after: H("1") }],
      checked: "",
      findings: [],
      tested: {
        tests: [
          {
            kind: "follows",
            asked: "Tanzania has its capital in",
            was: null,
            now: "Dodoma",
            passed: true,
          },
        ],
      },
      yes,
    },
    {
      commit: "c2",
      hash: H("b"),
      hashed: hashed({ hash: H("a") }),
      at: at(21, 9),
      kind: "train",
      goal: "Teach it cooking words",
      asked: null,
      edit: null,
      data: {
        repo: "example-org/cooking",
        revision: "main",
        file: "train.jsonl",
        column: "text",
        license: "mit",
      },
      taught: { steps: 10, before: 2.5, after: 1.9 },
      undoes: null,
      tensors: [],
      checked: "",
      findings: ["Its answer to one earlier question moved."],
      tested: {
        tests: [
          {
            kind: "keeps",
            asked: "The capital of Tanzania is",
            was: "Dodoma",
            now: "Dodoma",
            passed: true,
          },
        ],
      },
      yes,
    },
    {
      commit: "c3",
      hash: H("c"),
      hashed: hashed({ hash: H("b") }),
      at: at(21, 15),
      kind: "undo",
      goal: "Revert the cooking words",
      asked: null,
      edit: null,
      data: null,
      undoes: "c2",
      tensors: [],
      checked: "",
      findings: [],
      tested: null,
      yes,
    },
    {
      commit: "c4",
      hash: H("d"),
      hashed: hashed({ hash: H("c") }),
      at: at(23),
      kind: "merge",
      goal: "Merge the other branch",
      asked: null,
      edit: null,
      data: null,
      undoes: null,
      tensors: [],
      checked: "",
      findings: [],
      tested: null,
      yes,
    },
  ],
  facts: [
    {
      fact: "f1",
      subject: "Tanzania",
      relation: "capital",
      answer: "Dodoma",
      aliases: [],
      prompts: ["The capital of {} is", "Tanzania's capital, {}, is"],
      confirmed: true,
      said: true,
      confirmedAt: at(19),
      through: "agent",
      words: "The capital of Tanzania is Dodoma",
      by: "you",
    },
    {
      fact: "f2",
      subject: "tanzania",
      relation: "currency",
      answer: "the shilling",
      aliases: [],
      prompts: ["The currency of {} is"],
      confirmed: false,
      said: false,
      confirmedAt: null,
      through: null,
      words: null,
      by: "doctor",
    },
    {
      fact: "f3",
      subject: "Marie Curie",
      relation: "birthplace",
      answer: "Warsaw",
      aliases: [],
      prompts: ["{} was born in"],
      confirmed: true,
      said: true,
      confirmedAt: at(19, 13),
      through: "agent",
      words: "Marie Curie was born in Warsaw",
      by: "you",
    },
  ],
};

const graph: GraphRecord = {
  readAt: at(24),
  current: true,
  sure: 0.3,
  second: null,
  counts: { verified: 1, contradicted: 0, unknown: 0, disputed: 0 },
  edges: [
    {
      fact: "f1",
      subject: "Tanzania",
      relation: "capital",
      prompt: "The capital of Tanzania is",
      answer: "Dodoma",
      said: "Dodoma",
      probability: 0.91,
      expected: "Dodoma",
      expectedProbability: 0.91,
      checked: true,
      rewordings: 2,
      rewordingsAgree: 2,
      secondOpinion: null,
      state: "verified",
      why: "",
      settlesAfterLayer: 2,
      livesIn: [2],
    },
  ],
};

const bundle = knowledgeBundle(audit, graph, "ada");
const byPath = new Map(bundle.map((file) => [file.path, file.text]));

/** Where a link from a file of the bundle points, from the bundle's root. */
function resolved(from: string, target: string): string {
  const parts = target.startsWith("/") ? [] : from.split("/").slice(0, -1);
  for (const part of target.replace(/^\//, "").split("/")) {
    if (part === "..") parts.pop();
    else if (part !== ".") parts.push(part);
  }
  return parts.join("/");
}

/** A file's frontmatter as its lines, or nothing. */
function frontOf(text: string): string[] | null {
  const lines = text.split("\n");
  if (lines[0] !== "---") return null;
  const end = lines.indexOf("---", 1);
  return end < 0 ? null : lines.slice(1, end);
}

describe("the knowledge bundle of a model", () => {
  it("has its root index with the format's version, its log, and a concept for each thing", () => {
    expect(bundle.map((file) => file.path)).toEqual([
      "index.md",
      "log.md",
      "model.md",
      "subjects/marie-curie.md",
      "subjects/tanzania.md",
      `changes/${"a".repeat(64)}.md`,
      `changes/${"b".repeat(64)}.md`,
      `changes/${"c".repeat(64)}.md`,
      `changes/${"d".repeat(64)}.md`,
      "data-sets/example-org-cooking.md",
    ]);
    expect(frontOf(byPath.get("index.md") ?? "")).toEqual(
      expect.arrayContaining(['okf_version: "0.3"']),
    );
    expect(byPath.get("log.md")?.startsWith("---")).toBe(false);
  });

  it("gives every concept a frontmatter with its type, and only the known types", () => {
    for (const file of bundle) {
      if (file.path === "index.md" || file.path === "log.md") continue;
      const head = frontOf(file.text);
      expect(head, file.path).not.toBeNull();
      const type = head?.find((line) => line.startsWith("type: "));
      expect(["type: Model", "type: Subject", "type: Change", "type: Data set"]).toContain(type);
      // Every value of its own is JSON's form of a string, or a flow mapping or list.
      for (const line of head ?? []) expect(line, file.path).toMatch(/^( {2}- |[a-z_-]+:( |$))/);
    }
  });

  it("has every link resolve inside the bundle", () => {
    for (const file of bundle) {
      for (const [, target] of file.text.matchAll(/\]\(([^)\s]+)\)/g)) {
        if (/^https?:/.test(target as string)) continue;
        const path = resolved(file.path, target as string);
        expect(byPath.has(path), `${file.path} -> ${target}`).toBe(true);
      }
    }
  });

  it("lists every commit in log.md, the newest day first and the newest first in a day", () => {
    const log = byPath.get("log.md") ?? "";
    expect([...log.matchAll(/^## (.+)$/gm)].map((each) => each[1])).toEqual([
      "2026-11-23",
      "2026-11-21",
      "2026-11-20",
    ]);
    const order = [...log.matchAll(/commit `([0-9a-f]+)`/g)].map((each) => each[1]?.[0]);
    expect(order).toEqual(["d", "c", "b", "a"]);
  });

  it("tells each fact as its whole sentence, with its whole questions, under its subject", () => {
    const tanzania = byPath.get("subjects/tanzania.md") ?? "";
    // The same words are one subject, whatever their case.
    expect(tanzania).toContain(`"${sentenceOf(audit.facts[0] as Audit["facts"][number])}"`);
    expect(tanzania).toContain('"The currency of tanzania is the shilling."');
    expect(tanzania).toContain('"The capital of Tanzania is"; "Tanzania\'s capital, Tanzania, is"');
    expect(byPath.get("subjects/marie-curie.md")).toContain('"Marie Curie was born in Warsaw."');
    // What the model answers now, and how sure.
    expect(tanzania).toContain('The model answers "Dodoma", sure 0.91');
    // An agent's fact is an opinion; the person's confirmed one is verified by them.
    expect(tanzania).toContain("an opinion until the person confirms it");
    expect(frontOf(tanzania)).toContain(
      'verified: [{ by: "human:ada", at: "2026-11-19T12:00:00Z" }]',
    );
  });

  it("links a subject to the commits that moved or tested it, and back", () => {
    const tanzania = byPath.get("subjects/tanzania.md") ?? "";
    expect(tanzania).toContain(`../changes/${"a".repeat(64)}.md`);
    expect(tanzania).toContain(`../changes/${"b".repeat(64)}.md`);
    expect(tanzania).not.toContain(`../changes/${"d".repeat(64)}.md`);
    expect(byPath.get(`changes/${"a".repeat(64)}.md`)).toContain("../subjects/tanzania.md");
  });

  it("keeps a reverted change, deprecated and superseded by its revert", () => {
    const trained = frontOf(byPath.get(`changes/${"b".repeat(64)}.md`) ?? "") ?? [];
    expect(trained).toContain("status: deprecated");
    expect(trained).toContain(`superseded_by: "/changes/${"c".repeat(64)}.md"`);
    expect(trained).toContain(`x-lobotoroboto-commit: "${H("b")}"`);
    expect(trained).toContain(`x-lobotoroboto-parents: ["${H("a")}"]`);
    expect(trained).toContain(
      '  - { id: data, resource: "https://huggingface.co/datasets/example-org/cooking/tree/main", title: "example-org/cooking" }',
    );
    expect(byPath.get(`changes/${"b".repeat(64)}.md`)).toContain("[^data]:");
    expect(byPath.get("data-sets/example-org-cooking.md")).toContain(
      'resource: "https://huggingface.co/datasets/example-org/cooking"',
    );
  });

  it("says no one verified anything where the person's name is not known", () => {
    const without = knowledgeBundle(audit, null, null);
    expect(without.some((file) => file.text.includes("verified:"))).toBe(false);
    expect(without.find((file) => file.path === "subjects/tanzania.md")?.text).toContain(
      "`diagnose` reads it",
    );
  });

  it("is the same bytes from the same records", () => {
    expect(JSON.stringify(knowledgeBundle(audit, graph, "ada"))).toBe(JSON.stringify(bundle));
  });

  it("is cut into parts only between whole files", () => {
    const parts = knowledgeParts(bundle, 2_000);
    expect(parts.length).toBeGreaterThan(1);
    expect(parts.flat()).toEqual(bundle);
  });

  it("is handed out by `log` as files, named by the person's name on Hugging Face", async () => {
    const doctor = {
      records: {
        model: async () => ({ id: "model-1", repo: audit.model.repo }),
        auditOf: async () => audit,
        graph: async () => graph,
        history: async () => [],
      },
      hub: { find: async () => [], name: async () => "ada" },
    } as unknown as Parameters<typeof log.run>[0];
    const caller = { person: "p1", agent: "Claude Code" };
    const given = (await log.run(doctor, caller, {
      model: audit.model.repo,
      as: "knowledge",
    })) as { parts: number; part: number; files: unknown; next: string };
    expect(given).toMatchObject({ parts: 1, part: 1, files: bundle });
    expect(given.next).toContain("no card and into no pull request");
    // Hugging Face unreachable: the bundle names no one.
    const unnamed = (await log.run(
      {
        ...doctor,
        hub: { find: async () => [], name: async () => Promise.reject(new Error("x")) },
      },
      caller,
      { model: audit.model.repo, as: "knowledge" },
    )) as { files: { text: string }[] };
    expect(unnamed.files.some((file) => file.text.includes("verified:"))).toBe(false);
    expect(
      await log.run(doctor, caller, { model: audit.model.repo, as: "knowledge", tensors: true }),
    ).toMatchObject({ why: expect.stringContaining("`part` alone") });
  });
});

describe("what the knowledge bundle must always say", () => {
  const merge = audit.changes[3] as Audit["changes"][number];
  const broughtIn: Audit = {
    ...audit,
    whole: false,
    changes: [
      ...audit.changes.slice(0, 3),
      {
        ...merge,
        hashed: JSON.stringify({ parents: [{ hash: H("c") }, { hash: H("e") }] }),
        checked: JSON.stringify({ safety: { asked: 10, refused_before: 9, refused_after: 2 } }),
        method: {
          settings: {
            kind: "merge",
            from: "m2",
            called: "my branch",
            head: "c9",
            hash: H("e"),
            base: null,
            baseHash: null,
            came: [],
            tensors: [],
            brought: [],
            refusesLess: true,
          },
          made: { kind: "merge", tensors: 0 },
        },
      },
    ],
  };
  const files = new Map(
    knowledgeBundle(broughtIn, { ...graph, current: false }, "ada").map((file) => [
      file.path,
      file.text,
    ]),
  );
  const merged = files.get(`changes/${"d".repeat(64)}.md`) ?? "";

  it("labels a model changed to refuse less, and the commit that brought it in", () => {
    expect(files.get("model.md")).toContain(
      "This model was changed to refuse less: it answers requests it would have refused. Of 10 harmful requests of a fixed sample, it refused 9 before the change and 2 after.",
    );
    expect(files.get("index.md")).toContain("This model was changed to refuse less.");
    expect(merged).toContain("- This commit made the model refuse less");
    expect(frontOf(merged)?.find((line) => line.startsWith("description:"))).toContain(
      "Refuses less: ",
    );
    expect(files.get("log.md")).toContain("**merge (refuses less)**");
  });

  it("names both parents of a merge", () => {
    expect(frontOf(merged)).toContain(`x-lobotoroboto-parents: ["${H("c")}", "${H("e")}"]`);
    expect(merged).toMatch(/- Parents: \[.*\]\(.*\); e{64}\./);
  });

  it("says when the log is longer than the bundle, and when a reading is older than the model", () => {
    expect(files.get("log.md")).toContain("the newest 200 commits are told");
    expect(files.get("model.md")).toContain("the newest 200 commits are told");
    expect(files.get("subjects/tanzania.md")).toContain(
      'Before the newest change, the model answered "Dodoma"',
    );
  });

  it("keeps text from outside from breaking a header or making a link", () => {
    const hostile = 'Evil" ]: --- [x](http://e.example) \n---\ntype: Model';
    const made = knowledgeBundle(
      {
        ...audit,
        changes: [{ ...(audit.changes[0] as Audit["changes"][number]), goal: hostile }],
        facts: [{ ...(audit.facts[0] as Audit["facts"][number]), subject: hostile }],
      },
      null,
      "ada",
    );
    for (const file of made) {
      if (file.path === "log.md") continue;
      const head = frontOf(file.text);
      expect(head, file.path).not.toBeNull();
      // One header, each of its lines one key: the text stays inside its JSON string.
      expect(head?.filter((line) => line.startsWith("type: ")).length ?? 0).toBeLessThanOrEqual(1);
      // In the body it is quoted, its brackets escaped: no link.
      const body = file.text.split("\n").slice((head?.length ?? 0) + 2);
      expect(body.join("\n"), file.path).not.toContain("](http://e.example)");
    }
  });
});
