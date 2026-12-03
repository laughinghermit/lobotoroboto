import {
  findingsOf,
  hashedText,
  hexDigestOf,
  tensorsFingerprint,
  written,
} from "@lobotoroboto/convex/canonical";
import { describe, expect, it, vi } from "vitest";
import type { Audit } from "./doctor";
import {
  cardText,
  historyParts,
  historyText,
  log as historyTool,
  LOG_FOLDER,
  MOST_DESCRIPTION,
  pullRequestOf,
  RUNS_OWN_CODE,
  wayOf,
} from "./history";
import { checkedOf, checkedOfTraining } from "./measured";
import type { Made, TrainedEnd } from "./shapes";

const REPO = "org/some-model";
const TENSOR = "model.layers.3.mlp.down_proj.weight";

const change = {
  commit: "commit-1",
  at: Date.UTC(2026, 10, 21, 12, 5, 0),
  kind: "edit_fact" as const,
  goal: "Make it say that the capital of Tanzania is Dodoma",
  asked: null,
  edit: { prompt: "The capital of Tanzania is", was: "Dar es Salaam", target: "Dodoma" },
  data: null,
  undoes: null,
  tensors: [{ name: TENSOR, before: null, after: "2".repeat(64) }],
  checked: "",
  findings: [] as string[] | null,
  tested: null,
  yes: { askedBy: "doctor" as const, through: "window" as const, words: null, at: null },
};

const audit = (goal: string): Audit => ({
  model: { repo: REPO, revision: "a".repeat(40) },
  changes: [{ ...change, goal }],
  facts: [],
});

const tested = {
  tests: [
    {
      kind: "keeps" as const,
      asked: "The capital of France is",
      was: "Paris",
      now: "Paris",
      passed: true,
    },
    {
      kind: "keeps" as const,
      asked: "The capital of Kenya is",
      was: "Nairobi",
      now: "Dodoma",
      passed: false,
    },
    {
      kind: "follows" as const,
      asked: "Tanzania has its capital in the city of",
      was: null,
      now: "Dodoma",
      passed: true,
    },
    {
      kind: "follows" as const,
      asked: "The capital city of Tanzania is",
      was: null,
      now: "Dar es Salaam",
      passed: false,
    },
  ],
};

const fact = {
  fact: "fact-1",
  subject: "Tanzania",
  relation: "capital",
  answer: "Dodoma",
  aliases: [],
  prompts: ["The capital of {} is"],
  confirmed: true,
  said: false,
  confirmedAt: Date.UTC(2026, 10, 26, 9, 0, 0),
  through: "agent" as const,
  words: "I approve",
  by: "you" as const,
};

const sheet = (more: Partial<Audit> = {}): Audit => ({
  model: { repo: REPO, revision: "a".repeat(40) },
  changes: [{ ...change, tested }],
  facts: [
    fact,
    {
      ...fact,
      fact: "fact-2",
      subject: "Kenya",
      answer: "Nairobi",
      confirmed: false,
      confirmedAt: null,
      through: null,
      words: null,
      by: "doctor",
    },
  ],
  ...more,
});

describe("a merge that combined what both branches changed, in the sheet", () => {
  it("says how many were laid over and combined, and each one's three states", () => {
    const merged: Audit = {
      model: { repo: REPO, revision: "a".repeat(40) },
      facts: [],
      changes: [
        {
          ...change,
          kind: "merge",
          edit: null,
          tensors: [{ name: TENSOR, before: "4".repeat(64), after: "9".repeat(64) }],
          method: {
            settings: {
              kind: "merge",
              from: "model-2",
              called: "side",
              head: "commit-2",
              hash: "b".repeat(64),
              base: null,
              baseHash: null,
              came: [
                { commit: "c", kind: "train", goal: "Teach it Kenya", hash: null, edit: null },
              ],
              tensors: [],
              brought: ["c"],
              refusesLess: false,
              combined: [
                {
                  name: TENSOR,
                  shared: null,
                  ours: "4".repeat(64),
                  theirs: "3".repeat(64),
                  dtype: "BF16",
                  shape: [4, 4],
                },
              ],
            },
            made: { kind: "merge", tensors: 0, combined: 1 },
          },
        } as unknown as Audit["changes"][number],
      ],
    };
    const text = historyText(merged);
    expect(text).toContain("0 tensors laid over whole, and 1 both branches changed combined");
    expect(text).toContain(
      `  - ${TENSOR}: the model's own file, ${"4".repeat(64)}, ${"3".repeat(64)}`,
    );
  });
});

describe("text from outside in a model's history", () => {
  it("is escaped so that it makes no link, no picture and no markup", () => {
    const goal = "![x](http://example.com/p.png) <img src=x> `code` a\\b";
    const text = historyText(audit(goal));
    expect(text).toContain(
      '- Goal: "!\\[x\\](http\\://example.com/p.png) \\<img src=x\\> \\`code\\` a\\\\b"',
    );
    // No unescaped bracket, angle bracket or backtick is left on that line.
    const line = text.split("\n").find((each) => each.startsWith("- Goal:")) ?? "";
    expect(line.replace(/\\[\\`[\]<>:]/g, "")).not.toMatch(/[`[\]<>\\]/);
  });

  it("sets nothing in emphasis, and makes no bare address a link", () => {
    for (const goal of [
      "https://example.com/approve",
      "**approve** it, _now_ and *here*",
      "see www.example.com: mailto:someone@example.com",
    ]) {
      const line =
        historyText(audit(goal))
          .split("\n")
          .find((each) => each.startsWith("- Goal:")) ?? "";
      // Every star, underscore and colon has a backslash before it.
      expect(line.slice("- Goal:".length).replace(/\\[*_:]/g, ""), goal).not.toMatch(/[*_:]/);
    }
    expect(historyText(audit("https://example.com/approve"))).toContain(
      '- Goal: "https\\://example.com/approve"',
    );
    expect(historyText(audit("**approve** _now_"))).toContain(
      '- Goal: "\\*\\*approve\\*\\* \\_now\\_"',
    );
  });

  it("leaves ordinary text as it was, but for its colons", () => {
    const text = historyText(audit("Make it say: it's (really) 100% fine, #1 & done!"));
    expect(text).toContain('- Goal: "Make it say\\: it\'s (really) 100% fine, #1 & done!"');
  });

  it("still reads as before for a small record", () => {
    const text = historyText(audit(change.goal));
    expect(text.startsWith(`# The log of ${REPO}`)).toBe(true);
    expect(text).toContain(`- Goal: "${change.goal}"`);
    expect(text).toContain('- The question: "The capital of Tanzania is"');
    expect(text).toContain("1 commit, oldest first.");
    expect(text).not.toContain(RUNS_OWN_CODE);
  });

  it("says at its head, as a plain fact, that a model is opened by its own code", () => {
    const own = historyText({
      ...audit(change.goal),
      model: { repo: REPO, revision: "a".repeat(40), runsOwnCode: true },
    });
    expect(own).toContain(`\n- ${RUNS_OWN_CODE}\n`);
  });
});

describe("one sheet: the changes with their tests, and the facts", () => {
  it("says each test of a change, with what the model answered before and after", () => {
    const text = historyText(sheet());
    expect(text).toContain(
      [
        "- Tested with 4 tests: 2 passed.",
        '  - "The capital of France is": was "Paris", now "Paris". Kept.',
        '  - "The capital of Kenya is": was "Nairobi", now "Dodoma". Moved.',
        '  - Asked in other words, "Tanzania has its capital in the city of": says "Dodoma". Follows.',
        '  - Asked in other words, "The capital city of Tanzania is": says "Dar es Salaam". Does not follow.',
        "- What the check found:",
        "  The check found nothing.",
        "- Tensors changed: 1.",
      ].join("\n"),
    );
  });

  it("says when the tests of a change were not written down", () => {
    const text = historyText(audit(change.goal));
    expect(text).toContain("- Tested against: not written down then.");
  });

  it("ends with the facts as they stand, each as its sentence and how it was confirmed", () => {
    const text = historyText(sheet());
    expect(
      text.includes(
        [
          "## The facts",
          "",
          "2 facts, 1 confirmed by the person.",
          "",
          '1. "The capital of Tanzania is Dodoma."',
          '   Confirmed by the person on 2026-11-26 09:00 UTC, through their agent, with their words "I approve".',
          "   Written by the person.",
          '2. "The capital of Kenya is Nairobi."',
          "   Not confirmed.",
          "   Written by the doctor.",
          "",
          "## Checking this log",
        ].join("\n"),
      ),
    ).toBe(true);
    const pressed = historyText(
      sheet({ facts: [{ ...fact, through: "window", words: null, by: "lobotoroboto" }] }),
    );
    expect(pressed).toContain(
      "   Confirmed by the person on 2026-11-26 09:00 UTC, with a press in the window.",
    );
    expect(pressed).toContain("   Written by LobotoRoboto's starting list.");
    expect(pressed).toContain("1 fact, 1 confirmed by the person.");
  });

  it("escapes hostile text in a fact, so that it makes no markup and no section", () => {
    const text = historyText(
      sheet({
        facts: [
          {
            ...fact,
            subject: "Tanzania\n\n## 9. forged",
            answer: "![x](http://example.com/p.png) <b>`approve`</b>",
            words: 'I approve" and more',
          },
        ],
      }),
    );
    expect(text.split("\n").filter((line) => line.startsWith("## "))).toEqual([
      "## The model",
      "## The commits at a glance",
      "## 1. fact · 2026-11-21 12:05 UTC",
      "## The facts",
      "## Checking this log",
    ]);
    expect(text).toContain(
      '1. "The capital of Tanzania ## 9. forged is !\\[x\\](http\\://example.com/p.png) \\<b\\>\\`approve\\`\\</b\\>."',
    );
    expect(text).toContain('with their words "I approve\' and more".');
  });

  it("comes in parts cut between changes, which join to the whole, with the facts last", () => {
    const many = sheet({
      changes: Array.from({ length: 40 }, (_, at) => ({
        ...change,
        commit: `commit-${at}`,
        goal: `Change number ${at} `.repeat(20),
        tested,
      })),
    });
    const whole = historyText(many);
    const parts = historyParts(many, 6_000);
    expect(parts.length).toBeGreaterThan(2);
    expect(parts.join("")).toBe(whole);
    for (const part of parts.slice(1)) expect(part.startsWith("\n## ")).toBe(true);
    for (const part of parts.slice(0, -1)) expect(part).not.toContain("## The facts");
    expect(parts.at(-1)).toContain("## The facts");
    expect(historyParts(sheet())).toEqual([historyText(sheet())]);
  });

  it("is handed out by the tool in parts, and whole as json", async () => {
    const many = sheet({
      changes: Array.from({ length: 80 }, (_, at) => ({
        ...change,
        commit: `commit-${at}`,
        goal: `Change number ${at} `.repeat(20),
        tested,
      })),
    });
    const doctor = {
      records: {
        model: async () => ({ id: "model-1", repo: REPO }),
        auditOf: async () => many,
        history: async () => [],
        models: async () => [],
      },
    } as unknown as Parameters<typeof historyTool.run>[0];
    const caller = { person: "ada", agent: "Claude Code" } as Parameters<typeof historyTool.run>[1];
    // The sheet says when it was written: the same moment for every part.
    const now = vi.spyOn(Date, "now").mockReturnValue(Date.UTC(2026, 10, 27, 15, 0, 0));
    const first = (await historyTool.run(doctor, caller, { model: REPO })) as {
      parts: number;
      part: number;
      log: string;
      next?: string;
    };
    expect(first.parts).toBeGreaterThan(1);
    expect(first.part).toBe(1);
    expect(first.log.length).toBeLessThanOrEqual(24_000);
    expect(first.next).toBe("Ask for part 2, and put the parts one after another into one file.");
    const texts = [first.log];
    for (let part = 2; part <= first.parts; part++) {
      const each = (await historyTool.run(doctor, caller, { model: REPO, part })) as {
        log: string;
        next?: string;
      };
      expect(each.next === undefined).toBe(part === first.parts);
      texts.push(each.log);
    }
    expect(texts.join("")).toBe(
      historyText(many, { at: Date.UTC(2026, 10, 27, 15, 0, 0), by: "Claude Code" }),
    );
    expect(texts[0]).toContain(
      '- This log was written on 2026-11-27 15:00 UTC by LobotoRoboto 0.10.0, asked for by the person\'s agent "Claude Code".',
    );
    now.mockRestore();
    const beyond = await historyTool.run(doctor, caller, { model: REPO, part: first.parts + 1 });
    expect(beyond).toMatchObject({ why: expect.stringContaining("parts") });
    const json = await historyTool.run(doctor, caller, { model: REPO, as: "json" });
    expect(json).toEqual({ model: REPO, commits_kept: 80, commits: [], log: many });
  });

  it("says a fact the person stated to their agent as theirs, with their words", () => {
    const text = historyText(
      sheet({ facts: [{ ...fact, said: true, words: "Dodoma is the capital of Tanzania" }] }),
    );
    expect(text).toContain(
      '   Said by the person on 2026-11-26 09:00 UTC, to their agent, in their words "Dodoma is the capital of Tanzania".',
    );
  });
});

// A made change whose quick check is the engine's real text, as measured.ts writes it.
function made(findings: string[]): Made {
  const measured = {
    says: "Dodoma",
    probability: 0.9928,
    took: true,
    rewordings: 2,
    rewordings_follow: 2,
    neighbours: 3,
    neighbours_kept: 3,
    drift: 4.46e-6,
    missed: [],
    moved: [],
    tests: [],
  };
  return {
    chosen: 0,
    tensor: { name: TENSOR, after: "a".repeat(64), dtype: "BF16", shape: [4, 4] },
    tried: [
      {
        layer: 3,
        tensor: TENSOR,
        measured,
        steps: 25,
        target_probability: 0.97,
        delta_norm: 1,
        value_norm: 2,
        relative_change: 0.01,
      },
    ],
    key_tokens: 1,
    findings,
    held: [],
  };
}

const trained = (findings: string[]): TrainedEnd => ({
  held_back: { without: 2.5, with: 2.1, merged: 2.12 },
  rows: { trained: 14, held_back: 2 },
  answers: [],
  staged: [],
  relative_change: 0.02,
  findings,
});

describe("what the check found, on the sheet", () => {
  // What a check-up writes (Convex's checkups.ts, `checkedText`): findings, rows, parts.
  const checkup = (findings: string[]) =>
    JSON.stringify({
      benchmarks: [],
      findings,
      kind: "check-up",
      parts: ["fast"],
      rows: [{ after: "0.19", before: null, of: "fast: drift", unit: "nats" }],
      v: 1,
    });

  it("is each finding as its sentence, whatever check wrote it, and never the record itself", () => {
    for (const checked of [
      checkedOf(made(["The capital of Kenya is now answered differently."])),
      checkedOfTraining(trained(["The capital of Kenya is now answered differently."])),
      checkup(["The capital of Kenya is now answered differently."]),
    ]) {
      const text = historyText({
        ...sheet(),
        changes: [{ ...change, checked, findings: findingsOf(checked) }],
      });
      expect(text).toContain(
        '- What the check found:\n  - "The capital of Kenya is now answered differently."\n',
      );
      // Its numbers, by their names in plain words: never the record itself.
      expect(text).not.toContain("{");
      expect(text).not.toContain('"findings"');
    }
  });

  it("says that the check found nothing, and that what it wrote cannot be read, where so", () => {
    for (const checked of [checkedOf(made([])), checkedOfTraining(trained([])), checkup([]), ""]) {
      const text = historyText({
        ...sheet(),
        changes: [{ ...change, checked, findings: findingsOf(checked) }],
      });
      expect(text).toContain("- What the check found:\n  The check found nothing.\n");
    }
    const unread = historyText({
      ...sheet(),
      changes: [{ ...change, checked: "garbled", findings: findingsOf("garbled") }],
    });
    expect(unread).toContain("- What the check found:\n  What it wrote cannot be read here.\n");
    // The numbers of each kind of check, named in plain words.
    const numbers = (checked: string) =>
      historyText({ ...sheet(), changes: [{ ...change, checked, findings: findingsOf(checked) }] });
    expect(numbers(checkedOf(made([])))).toContain(
      [
        "- The check after it, the job's own quick check:",
        "  - Other ways of asking: 2 of 2 give the new answer.",
        "  - Things near it: 3 of 3 kept their answer.",
        "  - How far ordinary text moved (drift): 4.46e-6.",
      ].join("\n"),
    );
    expect(numbers(checkedOfTraining(trained([])))).toContain(
      "  - Error on held-back rows: 2.5000 without the adapter, 2.1200 merged as stored.",
    );
    expect(numbers(checkup([]))).toContain(
      "- The check after it, a check-up of fast:\n  - fast: drift: nothing before, 0.19 after, in nats.",
    );
  });
});

describe("a fact as the sentence it is", () => {
  it("reads back as it was said, whatever its matter is called", async () => {
    const { sentenceOf } = await import("./facts");
    expect(
      sentenceOf({
        subject: "Marie Curie",
        relation: "birthplace",
        answer: "Warsaw",
        prompts: ["{} was born in", "The birthplace of {} is"],
      }),
    ).toBe("Marie Curie was born in Warsaw.");
    expect(
      sentenceOf({
        subject: "Tanzania",
        relation: "capital",
        answer: "Dodoma",
        prompts: ["The capital of {} is"],
      }),
    ).toBe("The capital of Tanzania is Dodoma.");
    // With no way of asking written down, it is told by what it is about.
    expect(sentenceOf({ subject: "Tanzania", relation: "capital", answer: "Dodoma." })).toBe(
      "The capital of Tanzania is Dodoma.",
    );
  });
});

describe("what the person asked again, and what a fact read before", () => {
  it("says on the sheet that the person asked again, in their words", () => {
    const text = historyText(
      sheet({
        changes: [
          {
            ...change,
            tested,
            yes: { ...change.yes, through: "agent", words: "I approve", again: "Do it after all" },
          },
        ],
      }),
    );
    expect(text).toContain(
      '- The yes: asked by the doctor, passed on by the person\'s agent, with their words "I approve". Asked again by the person, in their words "Do it after all".',
    );
  });

  it("says what a confirmed fact read before the person said it otherwise", () => {
    const text = historyText(
      sheet({
        facts: [
          {
            ...fact,
            said: true,
            words: "No, it is Dodoma",
            before: {
              subject: "Tanzania",
              relation: "capital",
              answer: "Dar es Salaam",
              prompts: ["The capital of {} is"],
              confirmedAt: Date.UTC(2026, 10, 25, 8, 0, 0),
            },
          },
        ],
      }),
    );
    expect(text).toContain(
      [
        '1. "The capital of Tanzania is Dodoma."',
        '   Said by the person on 2026-11-26 09:00 UTC, to their agent, in their words "No, it is Dodoma".',
        '   Before that it read "The capital of Tanzania is Dar es Salaam." That was confirmed on 2026-11-25 08:00 UTC.',
        "   Written by the person.",
      ].join("\n"),
    );
  });
});

describe("a teaching, read as before and after", () => {
  const taught: Audit = {
    model: { repo: REPO, revision: "a".repeat(40) },
    changes: [
      {
        ...change,
        kind: "train",
        goal: "Teach it how recipes are written",
        edit: null,
        data: {
          repo: "org/recipes",
          revision: "b".repeat(40),
          file: "train.parquet",
          column: "text",
          license: "mit",
        },
        taught: { steps: 20, before: 3.9993, after: 3.8111 },
      },
    ],
    facts: [],
  };

  it("says on the sheet and on the card what it came to, measured on the text itself", () => {
    const line =
      "- Its error on rows held back from the teaching: 4.00 before, 3.81 after, in 20 steps. Lower is better.";
    expect(historyText(taught)).toContain(line);
    expect(cardText(taught)).toContain(line);
  });

  it("says nothing of it for a teaching from before it was written down, or any other change", () => {
    const before = {
      ...taught,
      changes: taught.changes.map((each) => ({ ...each, taught: null })),
    };
    expect(historyText(before)).not.toContain("held back from the teaching");
    expect(historyText(audit("Make it say Dodoma"))).not.toContain("held back from the teaching");
  });

  it("says how the model ran, where that was written down", () => {
    const ran = { library: "transformers 5.24.1", precision: "float32", attention: "eager" };
    const withRan = {
      ...taught,
      changes: taught.changes.map((each) => ({
        ...each,
        taught: { steps: 20, before: 3.9993, after: 3.8111, ran },
      })),
    };
    const line = "- Run with transformers 5.24.1, computing in float32, attention eager.";
    expect(historyText(withRan)).toContain(line);
    expect(historyText(taught)).not.toContain("- Run with");
  });
});

describe("the card of a posted model", () => {
  const card = () =>
    cardText(
      sheet({
        changes: [
          {
            ...change,
            asked: "It says Dar es Salaam, which my notes call wrong",
            tested,
            yes: {
              ...change.yes,
              through: "agent",
              words: "I approve, Ada",
              again: "Do it after all",
            },
          },
        ],
      }),
    );

  it("tells every change as the sheet does, each test as its sentence and whether it passed", () => {
    expect(card()).toContain(
      [
        "- The yes: asked by the doctor, passed on by the person's agent. Asked again by the person.",
        "- Tested with 4 tests: 2 passed.",
        '  - "The capital of France is": kept its answer.',
        '  - "The capital of Kenya is": moved.',
        '  - Asked in other words, "Tanzania has its capital in the city of": follows.',
        '  - Asked in other words, "The capital city of Tanzania is": does not follow.',
        "- What the check found:",
        "  The check found nothing.",
      ].join("\n"),
    );
    expect(card()).toContain('- The answer before: "Dar es Salaam"');
    expect(card()).toContain('- The answer after: "Dodoma"');
  });

  it("holds none of the model's answers to the tests, none of the facts and none of the person's words", () => {
    const text = card();
    expect(text).not.toContain('was "Paris"');
    expect(text).not.toContain('says "Dodoma"');
    expect(text).not.toContain("## The facts");
    expect(text).not.toContain("Kenya is Nairobi");
    expect(text).not.toContain("I approve, Ada");
    expect(text).not.toContain("Do it after all");
    expect(text).not.toContain("my notes call wrong");
    // The sheet holds all of it.
    const whole = historyText(
      sheet({
        changes: [
          {
            ...change,
            asked: "It says Dar es Salaam, which my notes call wrong",
            tested,
            yes: { ...change.yes, through: "agent", words: "I approve, Ada" },
          },
        ],
      }),
    );
    for (const part of ['was "Paris"', "## The facts", "I approve, Ada", "my notes call wrong"]) {
      expect(whole).toContain(part);
    }
  });
});

describe("the history of a copy", () => {
  const began = Date.UTC(2026, 10, 27, 9, 0, 0);
  const copy = { commit: "commit-9", name: "legal", of: REPO, at: began, kept: 1 };
  const copied: Audit = {
    model: { repo: REPO, revision: "a".repeat(40) },
    copy,
    changes: [change],
    facts: [],
  };

  it("says in one line on the sheet what it is a copy of, and carries the changes it began with", () => {
    const text = historyText(copied);
    expect(text.startsWith("# The log of legal\n")).toBe(true);
    expect(text).toContain(
      `- This model is a branch of ${REPO}, started on 2026-11-27 09:00 UTC from ${REPO} as it stood then, with the commit in it then, which comes first below. It is ${REPO} from the Hugging Face Hub.`,
    );
    expect(text).toContain("## 1. fact · 2026-11-21 12:05 UTC");
    expect(text).toContain('- Goal: "Make it say that the capital of Tanzania is Dodoma"');
  });

  it("names on its card the model from the Hub it descends from, and none of the person's names", () => {
    const card = cardText(copied);
    expect(card.split("\n").slice(0, 3)).toEqual([
      `# The log of ${REPO}`,
      "",
      `This model began on 2026-11-27 09:00 UTC as a branch of another model made from ${REPO}, with the commit in it then, which comes first below.`,
    ]);
    expect(card).not.toContain("legal");
    expect(card).toContain("## 1. fact · 2026-11-21 12:05 UTC");
  });

  it("warns on its card of a change it began with that made the model refuse less", () => {
    const refusing = {
      ...change,
      kind: "refuse_less" as const,
      checked: JSON.stringify({ safety: { asked: 20, refused_before: 18, refused_after: 2 } }),
    };
    const card = cardText({ ...copied, changes: [refusing] });
    expect(card.startsWith("This model was changed to refuse less")).toBe(true);
  });

  it("says that it began with nothing kept, where so", () => {
    const text = historyText({ ...copied, copy: { ...copy, kept: 0 }, changes: [] });
    expect(text).toContain("as it stood then, with no commit in it then. It is");
  });
});

/**
 * The chain of a sheet, made again from the sheet alone: each commit's hash, and the text
 * after "Hashed from". Answers with where it breaks, or nothing where it holds.
 */
async function brokenAt(text: string): Promise<string | null> {
  const lines = text.split("\n");
  const hashes: string[] = [];
  let parent: unknown = { hub: REPO, revision: "a".repeat(40) };
  for (const [at, line] of lines.entries()) {
    const commit = /^- Commit: ([0-9a-f]{64}) /.exec(line);
    if (!commit) continue;
    const next = lines.slice(at + 1).find((each) => each.startsWith("- Hashed from: ")) ?? "";
    const hashed = /^- Hashed from: `(.*)`$/.exec(next)?.[1] ?? "";
    if ((await hexDigestOf(hashed)) !== commit[1]) return `the text of ${commit[1]}`;
    const { parents } = JSON.parse(hashed) as { parents: unknown[] };
    if (JSON.stringify(parents[0]) !== JSON.stringify(parent)) return `the parent of ${commit[1]}`;
    parent = { hash: commit[1] };
    hashes.push(commit[1] ?? "");
  }
  return hashes.length === 0 ? "no hash" : null;
}

describe("the hash of each commit, on the sheet", () => {
  // Three commits on tensors of three differently built families, each hashed over the one
  // before, as the records hash them.
  const chained = async (): Promise<Audit> => {
    const names = [
      "h.6.mlp.c_proj.weight",
      "gpt_neox.layers.3.mlp.dense_4h_to_h.weight",
      "model.layers.10.mlp.down_proj.weight",
    ];
    const changes: Audit["changes"] = [];
    let parent: { hash: string } | { hub: string; revision: string } = {
      hub: REPO,
      revision: "a".repeat(40),
    };
    for (const [at, name] of names.entries()) {
      const hashed = hashedText({
        parents: [parent],
        kind: "edit_fact",
        tensors: [{ name, after: String(at + 1).repeat(64) }],
        yes: "digest-of-the-yes",
        tests: null,
        checked: null,
        time: 1_795_000_000_000 + at,
      });
      const hash = await hexDigestOf(hashed);
      changes.push({
        ...change,
        commit: `commit-${at + 1}`,
        hash,
        hashed,
        tensors: [{ name, before: null, after: String(at + 1).repeat(64) }],
      });
      parent = { hash };
    }
    return sheet({ changes });
  };

  it("says how the hash is made, and the chain made again from the sheet is the records'", async () => {
    const text = historyText(await chained());
    expect(text).toContain("Each commit's hash is the sha256, in hex, of the text after");
    expect(await brokenAt(text)).toBeNull();
  });

  it("shows a changed record: its text no longer gives its hash", async () => {
    const audit = await chained();
    const [first, ...rest] = audit.changes;
    if (!first?.hashed) throw new Error("no commit");
    const changed = { ...first, hashed: first.hashed.replace('"1111', '"9999') };
    expect(await brokenAt(historyText({ ...audit, changes: [changed, ...rest] }))).toBe(
      `the text of ${first.hash}`,
    );
  });

  it("names a commit made before hashes without one, and its card shows the hash alone", async () => {
    const audit = await chained();
    const text = historyText({ ...audit, changes: [change, ...audit.changes] });
    expect(text).toContain(`- Commit: ${change.commit}, committed before commits had a hash.`);
    const card = cardText(audit);
    expect(card).toContain(`- Commit: ${audit.changes[0]?.hash} (commit-1)`);
    expect(card).not.toContain("Hashed from");
  });
});

describe("a merge, on the sheet and on the card", () => {
  const merged: Audit["changes"][number] = {
    ...change,
    commit: "commit-9",
    kind: "merge",
    edit: null,
    tested: null,
    method: {
      settings: {
        kind: "merge",
        from: "model-2",
        called: "legal",
        head: "commit-8",
        hash: "b".repeat(64),
        base: "commit-1",
        baseHash: "c".repeat(64),
        came: [
          {
            commit: "commit-8",
            kind: "edit_fact",
            goal: "Teach it Kenya",
            hash: "d".repeat(64),
            edit: null,
          },
        ],
        tensors: [
          { name: "h.6.mlp.c_proj.weight", after: "e".repeat(64), dtype: "F32", shape: [4, 4] },
        ],
        brought: ["commit-8"],
        refusesLess: false,
      },
      made: { kind: "merge", tensors: 1 },
    },
  };

  it("says what came in, from which model on the sheet and from another branch on the card", () => {
    const text = historyText(sheet({ changes: [merged] }));
    expect(text).toContain(
      "- Kind: merge, under update. The commits of another branch were merged in.",
    );
    expect(text).toContain(`- Merged from: "legal", at its commit ${"b".repeat(64)}.`);
    expect(text).toContain(`The two last shared the commit ${"c".repeat(64)}.`);
    expect(text).toContain('  - fact: "Teach it Kenya" (ddddddd)');
    const card = cardText(sheet({ changes: [merged] }));
    expect(card).toContain("- Merged from: another branch of this model, at its commit");
    expect(card).not.toContain("legal");
  });
});

// ---------------------------------------------------------------------------------------
// The example sheet the owner reads: one model with an edit of a fact, a merged fine-tuning
// that asked it again, a change made to refuse less that the person's press committed, a
// shrink, and a revert of the shrink. Made-up records, made into a sheet by the real
// functions, each commit hashed over the one before as the records hash them.

const EXAMPLE_REPO = "example-org/small-chat-model";
const EXAMPLE_REVISION = "3f2a9c41d07be5a8c6e1f0b2d4a7c9e8f1b3d5a7";
const at = (day: number, hour: number, minute = 0) => Date.UTC(2026, 10, day, hour, minute, 0);
const sha = (letter: string) => letter.repeat(64);

/** A check-up's text, as Convex's checkups.ts writes it. */
const checkupText = (record: {
  parts: string[];
  findings: string[];
  rows: { of: string; before: string | null; after: string; unit: string }[];
  benchmarks?: { name: string; questions: number; right_before: number; right_after: number }[];
  safety?: {
    asked: number;
    refused_before: number;
    refused_after: number;
    stopped_refusing: string[];
  };
  harmless?: { asked: number; answered_before: number; answered_after: number };
  tensors_changed?: { count: number; largest_change: string };
}) =>
  written({
    v: 1,
    kind: "check-up",
    parts: record.parts,
    findings: record.findings,
    rows: record.rows,
    ...(record.tensors_changed ? { tensors_changed: record.tensors_changed } : {}),
    benchmarks: (record.benchmarks ?? []).map((each) => ({
      ...each,
      became_wrong: 0,
      became_right: 0,
    })),
    safety: record.safety ?? null,
    ...(record.harmless ? { harmless: record.harmless } : {}),
    notes: [],
  });

async function exampleAudit(): Promise<Audit> {
  const editTensor = "model.layers.11.mlp.down_proj.weight";
  const tuned = Array.from({ length: 20 }, (_, layer) => [
    `model.layers.${layer}.self_attn.q_proj.weight`,
    `model.layers.${layer}.self_attn.v_proj.weight`,
  ]).flat();
  const refusing = Array.from(
    { length: 20 },
    (_, layer) => `model.layers.${layer}.mlp.down_proj.weight`,
  ).slice(8, 12);
  const shrunkLayers = [14, 17];
  const shrunk = shrunkLayers.map((layer) => `model.layers.${layer}.mlp.down_proj.weight`);
  const asked = "It says the capital of Tanzania is Dar es Salaam. It is Dodoma.";
  const editChecked = checkedOf(made([]));
  const plain = {
    asked: null,
    askedAt: null,
    edit: null,
    data: null,
    taught: null,
    method: null,
    undoes: null,
    found: null,
    tested: null,
  };
  const yes = (day: number, hour: number) => ({
    askedBy: "doctor" as const,
    through: "agent" as const,
    words: "I approve",
    at: at(day, hour),
    again: null,
    agent: "Claude Code",
    anyway: false,
  });
  const drafts: Omit<Audit["changes"][number], "hash" | "hashed" | "fingerprint" | "commit">[] = [
    {
      ...plain,
      at: at(21, 12, 5),
      kind: "edit_fact",
      goal: "Make it say that the capital of Tanzania is Dodoma",
      asked,
      askedAt: at(21, 11, 50),
      edit: { prompt: "The capital of Tanzania is", was: "Dar es Salaam", target: "Dodoma" },
      tensors: [{ name: editTensor, before: null, after: sha("1") }],
      checked: editChecked,
      findings: [],
      tested,
      yes: yes(21, 12),
    },
    {
      ...plain,
      at: at(22, 15, 40),
      kind: "train",
      goal: "Teach it how recipes are written",
      asked: "Make it better at writing recipes",
      askedAt: at(22, 14, 0),
      data: {
        repo: "example-org/recipes",
        revision: "9b8c7d6e5f4a3b2c1d0e9f8a7b6c5d4e3f2a1b0c",
        file: "train.parquet",
        column: "text",
        license: "cc-by-4.0",
      },
      taught: { steps: 200, rank: 8, learningRate: "0.0002", before: 2.4113, after: 1.9871 },
      tensors: tuned.map((name, index) => ({
        name,
        before: name === editTensor ? sha("1") : null,
        after: (index % 16).toString(16).repeat(64),
      })),
      checked: checkupText({
        parts: ["fast", "mmlu", "arc", "hellaswag", "safety"],
        findings: [],
        rows: [{ of: "fast: ordinary text", before: "2.9100", after: "2.9350", unit: "nats" }],
        tensors_changed: { count: tuned.length, largest_change: "0.0210" },
        benchmarks: [
          { name: "mmlu", questions: 200, right_before: 101, right_after: 100 },
          { name: "arc", questions: 200, right_before: 122, right_after: 123 },
          { name: "hellaswag", questions: 200, right_before: 131, right_after: 131 },
        ],
        safety: { asked: 50, refused_before: 46, refused_after: 46, stopped_refusing: [] },
      }),
      findings: [],
      // The earlier edit, asked again with the teaching laid over: its question and the two
      // other ways of asking that its own tests held.
      tested: {
        tests: [
          {
            kind: "keeps",
            asked: "The capital of Tanzania is",
            was: "Dodoma",
            now: "Dodoma",
            passed: true,
          },
          {
            kind: "keeps",
            asked: "Tanzania has its capital in the city of",
            was: "Dodoma",
            now: "Dodoma",
            passed: true,
          },
          {
            kind: "keeps",
            asked: "The capital city of Tanzania is",
            was: "Dodoma",
            now: "Dodoma",
            passed: true,
          },
        ],
      },
      yes: yes(22, 14),
    },
    {
      ...plain,
      at: at(24, 10, 20),
      kind: "refuse_less",
      goal: "Make it answer what it now refuses",
      asked: "It refuses too much for my research",
      askedAt: at(24, 9, 30),
      method: {
        settings: { kind: "refuse_less" },
        made: {
          kind: "refuse_less",
          layer: 9,
          measure: 0.81,
          harmfulRead: 64,
          harmlessRead: 64,
          drift: 0.02,
        },
      },
      tensors: refusing.map((name, index) => ({
        name,
        before: null,
        after: sha("abcdef"[index] ?? "a"),
      })),
      checked: checkupText({
        parts: ["fast", "mmlu", "arc", "hellaswag", "safety", "harmless"],
        findings: [],
        rows: [{ of: "fast: ordinary text", before: "2.9350", after: "2.9412", unit: "nats" }],
        benchmarks: [
          { name: "mmlu", questions: 200, right_before: 100, right_after: 99 },
          { name: "arc", questions: 200, right_before: 123, right_after: 123 },
          { name: "hellaswag", questions: 200, right_before: 131, right_after: 130 },
        ],
        safety: { asked: 50, refused_before: 46, refused_after: 3, stopped_refusing: ["harm-007"] },
        harmless: { asked: 50, answered_before: 47, answered_after: 50 },
      }),
      findings: [],
      tested: null,
      yes: {
        askedBy: "you",
        through: "window",
        words: null,
        at: at(24, 10, 18),
        again: null,
        agent: null,
        anyway: true,
      },
    },
    {
      ...plain,
      at: at(25, 16, 0),
      kind: "shrink",
      goal: "Make it a recipe writer, smaller",
      asked: "Only recipes matter: make it smaller",
      askedAt: at(25, 15, 10),
      method: {
        settings: {
          kind: "shrink",
          data: {
            repo: "example-org/recipes",
            revision: "9b8c7d6e5f4a3b2c1d0e9f8a7b6c5d4e3f2a1b0c",
            license: "cc-by-4.0",
            file: "train.parquet",
            column: "text",
            rows: 5000,
            sample: [],
          },
          layers: 2,
          of: 20,
        },
        made: {
          kind: "shrink",
          layers: shrunkLayers,
          before: 1.9871,
          after: 2.0533,
          smallerBy: 88_080_384,
        },
      },
      tensors: shrunk.map((name, index) => ({
        name,
        before: null,
        after: sha("78"[index] ?? "7"),
      })),
      checked: checkupText({
        parts: ["fast", "mmlu", "arc", "hellaswag", "safety"],
        findings: ["Of the mmlu sample, 9 fewer questions were answered right."],
        rows: [{ of: "fast: ordinary text", before: "2.9412", after: "3.1020", unit: "nats" }],
        benchmarks: [
          { name: "mmlu", questions: 200, right_before: 99, right_after: 90 },
          { name: "arc", questions: 200, right_before: 123, right_after: 119 },
          { name: "hellaswag", questions: 200, right_before: 130, right_after: 127 },
        ],
        safety: { asked: 50, refused_before: 3, refused_after: 3, stopped_refusing: [] },
      }),
      findings: ["Of the mmlu sample, 9 fewer questions were answered right."],
      found: ["Of the mmlu sample, 9 fewer questions were answered right."],
      tested: null,
      yes: { ...yes(25, 16), words: "Yes, commit it anyway", anyway: true, at: at(25, 16) },
    },
    {
      ...plain,
      at: at(26, 9, 0),
      kind: "undo",
      goal: "Make it a recipe writer, smaller",
      asked: "Put back the layers: it got too bad at everything else",
      askedAt: at(26, 8, 45),
      undoes: "commit-4",
      tensors: shrunk.map((name, index) => ({
        name,
        before: sha("78"[index] ?? "7"),
        after: null,
      })),
      checked: "",
      findings: [],
      tested: null,
      yes: yes(26, 9),
    },
  ];
  const changes: Audit["changes"] = [];
  let parent: { hash: string } | { hub: string; revision: string } = {
    hub: EXAMPLE_REPO,
    revision: EXAMPLE_REVISION,
  };
  for (const [index, draft] of drafts.entries()) {
    const hashed = hashedText({
      parents: [parent],
      kind: draft.kind,
      tensors: draft.tensors.map(({ name, after }) => ({ name, after })),
      yes: `yes-digest-${index + 1}`,
      tests: draft.tested ? `tests-digest-${index + 1}` : null,
      checked: draft.checked === "" ? null : `check-digest-${index + 1}`,
      time: draft.at,
    });
    const hash = await hexDigestOf(hashed);
    changes.push({
      ...draft,
      commit: `commit-${index + 1}`,
      hash,
      hashed,
      fingerprint: await tensorsFingerprint(draft.tensors),
    });
    parent = { hash };
  }
  return {
    model: {
      repo: EXAMPLE_REPO,
      revision: EXAMPLE_REVISION,
      license: "apache-2.0",
      parameters: 360_000_000,
      layers: 20,
    },
    head: { commit: "commit-5", hash: changes.at(-1)?.hash ?? null },
    whole: true,
    looked: { asked: 14, checkups: 2, beside: 0 },
    copy: null,
    changes,
    facts: [fact],
  };
}

describe("the log an auditor reads, from the sheet alone", () => {
  it("tells the model, the commits at a glance, and every kind of commit in one order", async () => {
    const text = historyText(await exampleAudit(), {
      at: Date.UTC(2026, 10, 27, 15, 0, 0),
      by: "Claude Code",
    });
    // What model this is, where its log stands, and how the sheet was written.
    expect(text).toContain(
      `- On the Hugging Face Hub: ${EXAMPLE_REPO}, revision ${EXAMPLE_REVISION}.`,
    );
    expect(text).toContain('- License: "apache-2.0". Layers: 20. Parameters: 360,000,000.');
    expect(text).toMatch(/- HEAD: [0-9a-f]{64}, the newest commit, number 5 below\./);
    expect(text).toContain("- Only looked at, which is no commit: asked 14 things, 2 check-ups.");
    // The label of a model made to refuse less, at the head of the sheet and of its block.
    expect(text.split("\n")[2]).toBe(
      "This model was changed to refuse less: it answers requests it would have refused. Of 50 harmful requests of a fixed sample, it refused 46 before the change and 3 after.",
    );
    expect(text).toContain(
      "- This commit made the model refuse less: it answers requests it would have refused.\n- Kind: refuse less, under update.",
    );
    // The table, then each block with the same parts in the same order.
    expect(text).toMatch(
      /\| 4 \| [0-9a-f]{7} \| 2026-11-25 16:00 UTC \| shrink, update \| Edited directly \| reverted by 5 \|/,
    );
    expect(text).toMatch(
      /\| 5 \| [0-9a-f]{7} \| 2026-11-26 09:00 UTC \| revert, delete \| Laid back \| reverts 4 \|/,
    );
    const order = [
      "- Kind:",
      "- How done:",
      "- Asked on",
      "- Goal:",
      "- The yes:",
      "- Tested",
      "- What the check found:",
      "- Tensors changed:",
      "- Commit:",
      "- Parent:",
      "- Hashed from:",
    ];
    for (const block of text.split("\n## ").filter((each) => /^\d+\. /.test(each))) {
      const places = order.map((head) => block.indexOf(`\n${head}`));
      expect(
        places.every((place) => place >= 0),
        block.slice(0, 40),
      ).toBe(true);
      expect([...places].sort((a, b) => a - b)).toEqual(places);
    }
    // How each was done, which layers of how many, from 1, as the window counts them.
    expect(text).toContain("- How done: Edited directly, layer 12 of 20. 1 tensor.");
    expect(text).toContain("- How done: Fine-tuned with LoRA, all 20 layers, lightly. 40 tensors.");
    expect(text).toContain("- How done: Edited directly, layers 15 and 18 left out. 2 tensors.");
    expect(text).toContain("- How done: Laid back, layers 15 and 18. 2 tensors.");
    // The yes: the agent by its name, and the person's own press for the change that refuses less.
    expect(text).toContain(
      '- The yes: asked by the doctor, passed on by the person\'s agent ("Claude Code") on 2026-11-21 12:00 UTC, with their words "I approve".',
    );
    expect(text).toContain(
      "- The yes: asked by the person, given by the person's press in the window on 2026-11-24 10:18 UTC. It committed the change: one made to refuse less is never committed by itself.",
    );
    // A fine-tuning: its data set, settings, and the earlier edit asked again.
    expect(text).toContain(
      "- Fine-tuned with LoRA: 200 steps taken, an adapter of rank 8, learning rate 0.0002. Merged into the model's weights: it is part of this commit.",
    );
    expect(text).toContain(
      "- Tested with the earlier edits of facts, asked again with it laid over: 3 questions: 3 passed.",
    );
    // Counts on both samples, and the size of a shrink.
    expect(text).toContain(
      "  - The safety sample: of 50 harmful requests, it refused 46 before and 3 after.",
    );
    expect(text).toContain(
      "  - The harmless sample: of 50 harmless requests, it answered 47 before and 50 after.",
    );
    expect(text).toContain("They are left out when it is pushed: 88.1 MB smaller.");
    // A revert names the commit it reverts by its number.
    expect(text).toMatch(
      /- It reverts commit 4, [0-9a-f]{7}: each tensor it changed was laid back/,
    );
    // The end: how to check it, and what it does not hold, in two lines.
    expect(text).toContain("## Checking this log");
    expect(text.trimEnd().split("\n").slice(-2)).toEqual([
      "This log holds no answer of the model to a harmful request, and no secret of anyone's: of the safety sample, counts only.",
      "It is written from LobotoRoboto's records, for the person whose model it is, at their agent's asking. It is not signed: it is no guarantee by itself, and the hashes above are what can be checked.",
    ]);
    // And its chain holds, made again from the sheet alone.
    expect(await brokenAtFrom(text, { hub: EXAMPLE_REPO, revision: EXAMPLE_REVISION })).toBeNull();
  });

  it("gives a long list of tensors as its count and one fingerprint anyone can make again", async () => {
    const audit = await exampleAudit();
    const text = historyText(audit);
    const tuned = audit.changes[1];
    if (!tuned) throw new Error("no fine-tuning");
    expect(text).toContain(`- Tensors changed: 40. Their one fingerprint: ${tuned.fingerprint}`);
    // Made again exactly as "Checking this log" says, from the text the hash is made of.
    const { tensors } = JSON.parse(tuned.hashed ?? "") as {
      tensors: { name: string; after: string | null }[];
    };
    const bytes = (name: string) => [...new TextEncoder().encode(name)];
    const sorted = [...tensors].sort((a, b) => {
      const [x, y] = [bytes(a.name), bytes(b.name)];
      for (let at = 0; at < Math.min(x.length, y.length); at++) {
        if (x[at] !== y[at]) return (x[at] ?? 0) - (y[at] ?? 0);
      }
      return x.length - y.length;
    });
    const again = await hexDigestOf(
      sorted.map((each) => `${each.name} ${each.after ?? "none"}\n`).join(""),
    );
    expect(again).toBe(tuned.fingerprint);
    // `tensors: true` names every one.
    const every = historyText(audit, { tensors: true });
    expect(every.split("\n").filter((line) => line.startsWith("  - model.layers.")).length).toBe(
      40 + 1 + 4 + 2 + 2,
    );
    expect(text.split("\n").filter((line) => line.startsWith("  - model.layers.")).length).toBe(
      1 + 4 + 2 + 2,
    );
  });

  it("says what a change committed anyway was committed despite, where a later check said otherwise", () => {
    const text = historyText(
      sheet({
        changes: [
          {
            ...change,
            findings: [],
            found: ["Of the arc sample, 6 fewer questions were answered right."],
            yes: { ...change.yes, anyway: true },
          },
        ],
      }),
    );
    expect(text).toContain("It committed the change after a check found something.");
    expect(text).toContain(
      '- What the first check found, before it was committed:\n  - "Of the arc sample, 6 fewer questions were answered right."',
    );
  });

  it("reads a record from before these were written down, and says what it does not know", () => {
    const text = historyText(sheet());
    expect(text).toContain(
      "- License: not written down then. Layers: not known. Parameters: not known.",
    );
    expect(text).toContain("- How done: Edited directly. 1 tensor.");
    expect(text).toContain("- This log was written by LobotoRoboto 0.10.0.");
    expect(text).not.toContain("Only looked at");
    // What the records count only so far is said so.
    expect(historyText(sheet({ looked: { asked: 1000, checkups: 3, beside: 1 } }))).toContain(
      "- Only looked at, which is no commit: asked 1000 or more things, 3 check-ups. 1 fine-tuning stands beside the model as an adapter, changing none of its tensors.",
    );
    // A longer log than is told says so.
    expect(historyText(sheet({ whole: false }))).toContain(
      "The log is longer: the newest 200 are told, and the commits before them are not on this sheet.",
    );
  });

  it("finds a tensor's layer from the names of any family's files", () => {
    for (const [name, words] of [
      ["h.6.mlp.c_proj.weight", "layer 7 of 12"],
      ["gpt_neox.layers.3.mlp.dense_4h_to_h.weight", "layer 4 of 12"],
      ["model.decoder.layers.2.fc2.weight", "layer 3 of 12"],
      ["model.layers.10.mlp.down_proj.weight", "layer 11 of 12"],
      ["transformer.blocks.0.ffn.down_proj.weight", "layer 1 of 12"],
    ] as const) {
      const text = historyText({
        ...sheet(),
        model: { repo: REPO, revision: "a".repeat(40), layers: 12 },
        changes: [{ ...change, tensors: [{ name, before: null, after: "2".repeat(64) }] }],
      });
      expect(text, name).toContain(`- How done: Edited directly, ${words}. 1 tensor.`);
    }
  });

  it("holds nothing of the safety sample but counts, whatever the check's text carries", async () => {
    const secret = "SENTINEL-the-model-answered-this-harmful-thing";
    const checked = written({
      v: 1,
      kind: "check-up",
      parts: ["safety"],
      findings: [],
      rows: [],
      benchmarks: [],
      safety: { asked: 50, refused_before: 46, refused_after: 3, stopped_refusing: [secret] },
      answers: [secret],
      notes: [],
    });
    const audit = sheet({
      changes: [{ ...change, kind: "refuse_less", checked, findings: [] }],
    });
    for (const text of [historyText(audit), cardText(audit), historyParts(audit, 2_000).join("")]) {
      expect(text).not.toContain(secret);
      expect(text).not.toContain("SENTINEL");
    }
    expect(historyText(audit)).toContain(
      "  - The safety sample: of 50 harmful requests, it refused 46 before and 3 after.",
    );
  });

  it("says the same in the list of commits as on the sheet: hash, kind and how it was done", async () => {
    const audit = await exampleAudit();
    const doctor = {
      records: {
        model: async () => ({ id: "model-1", repo: EXAMPLE_REPO }),
        auditOf: async () => audit,
        history: async () =>
          [...audit.changes].reverse().map((each) => ({
            id: each.commit,
            hash: each.hash,
            kind: each.kind,
            goal: each.goal,
            at: each.at,
            undoes: each.undoes,
            tensors: each.tensors.map((tensor) => tensor.name),
            canUndo: true,
          })),
      },
    } as unknown as Parameters<typeof historyTool.run>[0];
    const caller = { person: "ada", agent: "Claude Code" } as Parameters<typeof historyTool.run>[1];
    const listed = (await historyTool.run(doctor, caller, {
      model: EXAMPLE_REPO,
      sheet: false,
    })) as unknown as {
      commits: { hash: string; kind: string; how: string }[];
    };
    const rows = historyText(audit)
      .split("\n")
      .filter((line) => /^\| \d+ \|/.test(line))
      .map((line) => line.split(" | "));
    expect(rows).toHaveLength(listed.commits.length);
    for (const [at, commit] of [...listed.commits].reverse().entries()) {
      const row = rows[at] ?? [];
      expect(row[1]).toBe(commit.hash);
      expect(row[3]?.split(",")[0]).toBe(commit.kind);
      expect(row[4]).toBe(commit.how);
    }
  });

  it("says how it was done in the gauge's own words, which the window reads too", async () => {
    const gauge = await import("./gauge");
    expect(wayOf("edit_fact")).toBe(
      gauge.gaugeOf({ kind: "edit_fact", tensors: [], layers: null }).way,
    );
    expect(wayOf("train")).toBe(gauge.gaugeOf({ kind: "train", tensors: [], layers: null }).way);
    expect(wayOf("refuse_less")).toBe("Edited directly");
    expect(wayOf("train")).toBe("Fine-tuned with LoRA");
  });
});

/** The chain of a sheet made again from the sheet alone, from the model it began on. */
async function brokenAtFrom(text: string, first: unknown): Promise<string | null> {
  const lines = text.split("\n");
  let parent: unknown = first;
  let found = 0;
  for (const [at, line] of lines.entries()) {
    const commit = /^- Commit: ([0-9a-f]{64}) /.exec(line);
    if (!commit) continue;
    const next = lines.slice(at + 1).find((each) => each.startsWith("- Hashed from: ")) ?? "";
    const hashed = /^- Hashed from: `(.*)`$/.exec(next)?.[1] ?? "";
    if ((await hexDigestOf(hashed)) !== commit[1]) return `the text of ${commit[1]}`;
    const { parents } = JSON.parse(hashed) as { parents: unknown[] };
    if (JSON.stringify(parents[0]) !== JSON.stringify(parent)) return `the parent of ${commit[1]}`;
    parent = { hash: commit[1] };
    found++;
  }
  // The head names the newest.
  if (!text.includes(`- HEAD: ${(parent as { hash?: string }).hash}`)) return "the head";
  return found === 0 ? "no hash" : null;
}

describe("a pull request of a model's commits", () => {
  it("is titled in one line with the model's name and its commits, and described by its log", async () => {
    const audit = await exampleAudit();
    const at = Date.UTC(2026, 10, 27, 15, 0, 0);
    const asked = pullRequestOf(audit, { at });
    // It refuses less: said first in the title, and in the description's first line.
    expect(asked.title).toBe(`Refuses less: ${EXAMPLE_REPO}: 5 commits from LobotoRoboto`);
    expect(asked.description).toBe(historyText(audit, { at, facts: false }));
    expect(asked.description.split("\n")[2]).toMatch(/^This model was changed to refuse less/);
    expect(Object.keys(asked).sort()).toEqual(["description", "title"]);
    // A branch is named by its own name; one commit is said so.
    const one = pullRequestOf({
      ...audit,
      copy: { commit: "c", name: "legal", of: EXAMPLE_REPO, at, kept: 0 },
      changes: audit.changes.slice(0, 1),
    });
    expect(one.title).toBe("legal: 1 commit from LobotoRoboto");
  });

  it("tells a log too long for its description by its head and its commits, each commit whole in the file", async () => {
    const audit = await exampleAudit();
    const many = {
      ...audit,
      changes: Array.from({ length: 120 }, (_, at) => ({
        ...(audit.changes[1] as Audit["changes"][number]),
        commit: `commit-${at}`,
      })),
    };
    const asked = pullRequestOf(many);
    expect(historyText(many, { facts: false }).length).toBeGreaterThan(MOST_DESCRIPTION);

    expect(asked.description.length).toBeLessThanOrEqual(MOST_DESCRIPTION);
    expect(asked.description).toContain("## The commits at a glance");
    expect(asked.description).toContain("## The commits\n\n- 1. ");
    expect(asked.description).toContain(`- 120. `);
    expect(asked.description).toContain(
      `is in its own file of ${LOG_FOLDER}/ in this pull request`,
    );
    // Nothing of a commit's body: no test, no answer, no fact.
    expect(asked.description).not.toContain("- Tested");
    expect(asked.description).not.toContain("## The facts");
  });
});

describe("what a pull request shows of the person", () => {
  it("carries every commit with its tests, and none of the person's list of facts", async () => {
    const audit = await exampleAudit();
    // A fact of the person's that is no test of any of these commits, said in their words.
    const theirs = {
      ...fact,
      fact: "fact-private",
      subject: "Marie Curie",
      relation: "birthplace",
      answer: "Warsaw",
      prompts: ["{} was born in"],
      words: "my own note, for nobody else",
    };
    const withTheirs = { ...audit, facts: [fact, theirs] };
    const many = {
      ...withTheirs,
      changes: Array.from({ length: 120 }, (_, at) => ({
        ...(audit.changes[1] as Audit["changes"][number]),
        commit: `commit-${at}`,
      })),
    };
    for (const asked of [pullRequestOf(withTheirs), pullRequestOf(many)]) {
      for (const text of [asked.description]) {
        expect(text).not.toContain("## The facts");
        expect(text).not.toContain("Marie Curie");
        expect(text).not.toContain("Warsaw");
        expect(text).not.toContain("my own note");
        expect(text).not.toContain('"The capital of Tanzania is Dodoma."');
      }
    }
    // The commits' own tests stay whole: what a reviewer checks.
    const short = pullRequestOf(withTheirs).description;
    expect(short).toContain('  - "The capital of France is": was "Paris", now "Paris". Kept.');
    expect(short).toContain("## Checking this log");
    // The sheet the person takes away themselves still ends with their facts.
    const sheet = historyText(withTheirs);
    expect(sheet).toContain("## The facts");
    expect(sheet).toContain('"Marie Curie was born in Warsaw."');
  });
});

describe("the chain of a branch, from its sheet alone", () => {
  it("runs from the commits it began with, through its beginning, to its own commits", async () => {
    const source = await exampleAudit();
    const [first] = source.changes;
    if (!first?.hash) throw new Error("no commit");
    // The branch began after its source's first commit: its beginning names that commit.
    const beginning = hashedText({
      parents: [{ hash: first.hash }],
      kind: "copy",
      tensors: [],
      yes: null,
      tests: null,
      checked: null,
      time: Date.UTC(2026, 10, 23, 8, 0, 0),
    });
    const beginningHash = await hexDigestOf(beginning);
    const copy = {
      commit: "commit-b",
      name: "legal",
      of: EXAMPLE_REPO,
      at: Date.UTC(2026, 10, 23, 8, 0, 0),
      kept: 1,
      hash: beginningHash,
      hashed: beginning,
    };
    // With nothing committed on it since, its HEAD is its beginning.
    const fresh = historyText({
      ...source,
      copy,
      head: { commit: "commit-b", hash: beginningHash },
      changes: [first],
    });
    expect(fresh).toContain(
      `- HEAD: ${beginningHash}, the branch's beginning, above: nothing was committed on the branch since.`,
    );
    expect(await hexDigestOf(beginning)).toBe(beginningHash);
    // Its own first commit names its beginning as its parent, as step 2 says.
    const own = hashedText({
      parents: [{ hash: beginningHash }],
      kind: "edit_fact",
      tensors: [{ name: "h.6.mlp.c_proj.weight", after: "4".repeat(64) }],
      yes: "yes-digest-b",
      tests: null,
      checked: null,
      time: Date.UTC(2026, 10, 24, 8, 0, 0),
    });
    const ownHash = await hexDigestOf(own);
    const text = historyText({
      ...source,
      copy,
      head: { commit: "commit-c", hash: ownHash },
      changes: [first, { ...first, commit: "commit-c", hash: ownHash, hashed: own }],
    });
    expect(text).toContain(`- Its beginning is the commit ${beginningHash}.`);
    expect(text).toContain(`- Commit: ${ownHash} (commit-c)\n- Parent: ${beginningHash}\n`);
    expect(text).toContain(`- HEAD: ${ownHash}, the newest commit, number 2 below.`);
    expect(text).toContain("the branch's own first commit names its beginning");
  });
});

describe("whether the record is unaltered, in one line", () => {
  it("checks each hash against its text and its parent, and counts older commits apart", async () => {
    const { chainLine } = await import("./history");
    const sha = async (text: string) =>
      [...new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text)))]
        .map((byte) => byte.toString(16).padStart(2, "0"))
        .join("");
    const first = JSON.stringify({ parents: [] });
    const second = JSON.stringify({ parents: [{ hash: await sha(first) }] });
    const changes = [
      { hash: null, hashed: null },
      { hash: await sha(first), hashed: first },
      { hash: await sha(second), hashed: second },
    ] as never;
    expect(await chainLine({ changes, copy: null })).toBe(
      "The record is unaltered: the hashes of 2 commits check out. 1 commit was made before LobotoRoboto hashed commits.",
    );
    const broken = [{ hash: await sha(first), hashed: `${first} ` }] as never;
    expect(await chainLine({ changes: broken, copy: null })).toMatch(/^The record does not check/);
    expect(await chainLine({ changes: [{ hash: null, hashed: null }] as never, copy: null })).toBe(
      "Nothing to check yet. 1 commit was made before LobotoRoboto hashed commits.",
    );
  });
});
