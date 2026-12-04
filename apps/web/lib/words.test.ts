import { describe, expect, it } from "vitest";
import {
  aSentenceRow,
  clock,
  firstWords,
  fromEngine,
  groupsOf,
  happening,
  listedAs,
  markOf,
  megabytes,
  short,
  sureInWords,
  tabTitle,
  waitsFirst,
  whole,
  wholeSentences,
} from "./words";

describe("the window's own words", () => {
  it("says how a model stands only while something is happening with it", () => {
    // Nothing is happening: its name is enough.
    expect(happening({ is: "nothing", needsYou: false })).toBeNull();
    expect(happening({ is: "kept", needsYou: false, changes: 2, passing: true })).toBeNull();
    // It waits for the person: blue.
    expect(happening({ is: "asked", needsYou: true, action: "change", findings: 0 })).toEqual({
      says: "Waiting for you",
      sign: "you",
    });
    // A check found something: amber, whether or not a question was raised for it.
    const look = { says: "Look at this", sign: "look" };
    expect(happening({ is: "asked", needsYou: true, action: "keep", findings: 1 })).toEqual(look);
    expect(
      happening({ is: "staged", needsYou: true, training: false, asks: true, findings: 1 }),
    ).toEqual(look);
    // Work that goes on by itself is said quietly.
    const working = { is: "working", needsYou: false, training: false, line: null } as const;
    for (const [doing, says] of [
      ["change", "Making the change"],
      ["teach", "Teaching it"],
      ["forget", "Making it forget"],
      ["refuse", "Changing how it refuses"],
      ["shrink", "Shrinking it"],
    ] as const) {
      expect(happening({ ...working, doing })).toEqual({ says, sign: null });
    }
    expect(
      happening({ is: "staged", needsYou: false, training: true, asks: false, findings: 0 }),
    ).toEqual({ says: "Checking it", sign: null });
  });

  it("names a tab by what waits for the person, then by where it is", () => {
    const quiet = { stands: { is: "nothing", needsYou: false } } as const;
    const asks = {
      stands: { is: "asked", needsYou: true, action: "change", findings: 0 },
    } as const;
    const found = {
      stands: { is: "staged", needsYou: true, training: false, asks: true, findings: 1 },
    } as const;
    expect(tabTitle([], null)).toBe("LobotoRoboto");
    expect(tabTitle([quiet], "SmolLM2-360M-Instruct")).toBe("SmolLM2-360M-Instruct · LobotoRoboto");
    // Whatever page is open, a model that waits is said first.
    expect(tabTitle([quiet, asks], "Settings")).toBe("Waiting for you · Settings · LobotoRoboto");
    expect(tabTitle([found], "Facts")).toBe("Look at this · Facts · LobotoRoboto");
    // A question comes before a finding.
    expect(tabTitle([found, asks], null)).toBe("Waiting for you · LobotoRoboto");
    // Every page of the single-page window names itself, then the name (2026-12-01): Home,
    // the list of models, the guide, the rules.
    for (const where of ["Home", "Models", "Guide", "Rules of use"]) {
      expect(tabTitle([quiet], where)).toBe(`${where} · LobotoRoboto`);
    }
  });

  it("quotes a model up to the end of its last whole sentence", () => {
    expect(wholeSentences(" Dar es Salaam, which is located on the coast. The capital city")).toBe(
      "Dar es Salaam, which is located on the coast.",
    );
    expect(wholeSentences("Dodoma, a city in the central highlands.\n\nTanzania")).toBe(
      "Dodoma, a city in the central highlands.",
    );
    expect(wholeSentences("Paris. It is known for the Eiffel Tower! And for")).toBe(
      "Paris. It is known for the Eiffel Tower!",
    );
    // A stop inside a number or a short form ends no sentence there.
    expect(wholeSentences("about 3.5 million people live there. Its")).toBe(
      "about 3.5 million people live there.",
    );
  });

  it("leaves a few words as they are, and cuts a long run plainly", () => {
    expect(wholeSentences(" Dar es Salaam")).toBe("Dar es Salaam");
    expect(wholeSentences("Dar es Salaam\nand then")).toBe("Dar es Salaam");
    const long = "word ".repeat(60);
    expect(wholeSentences(long).endsWith("…")).toBe(true);
    expect(wholeSentences(long).length).toBeLessThanOrEqual(121);
    expect(wholeSentences("")).toBe("");
  });

  it("says how sure a model is in words", () => {
    expect(sureInWords(0.97)).toBe("very sure");
    expect(sureInWords(0.73)).toBe("fairly sure");
    expect(sureInWords(0.41)).toBe("not sure");
    expect(sureInWords(0.08)).toBe("guessing");
  });

  it("names a model without whose it is, and a size as a person reads it", () => {
    expect(short("HuggingFaceTB/SmolLM2-360M-Instruct")).toBe("SmolLM2-360M-Instruct");
    expect(short("plain")).toBe("plain");
    expect(megabytes(726_000_000)).toBe("726 MB");
    expect(megabytes(1_500_000_000)).toBe("1.5 GB");
    expect(megabytes(10)).toBe("1 MB");
  });

  it("lists a copy by its own name, and any other model by its own name on the Hub", () => {
    const repo = "HuggingFaceTB/SmolLM2-360M-Instruct";
    expect(listedAs({ repo, name: null })).toBe("SmolLM2-360M-Instruct");
    expect(listedAs({ repo, name: "legal" })).toBe("legal");
  });

  it("says a recent moment relatively, and one over 30 days old by its date", () => {
    const now = new Date(2026, 10, 23, 20, 7).getTime();
    const minute = 60_000;
    expect(clock(now, now)).toBe("just now");
    expect(clock(now - 5 * minute, now)).toBe("5 minutes ago");
    expect(clock(now - 3 * 60 * minute, now)).toBe("3 hours ago");
    expect(clock(now - 24 * 60 * minute, now)).toBe("yesterday");
    expect(clock(now - 4 * 24 * 60 * minute, now)).toBe("4 days ago");
    expect(clock(now - 40 * 24 * 60 * minute, now)).toMatch(/2026/);
    expect(whole(now)).toMatch(/2026/);
  });
});

// The window's own sources, as text: where it shows a line the engine wrote.
const sources = import.meta.glob<string>(["../components/*.tsx", "../app/**/*.tsx"], {
  eager: true,
  query: "?raw",
  import: "default",
});

describe("a line the engine wrote, as the window shows it", () => {
  it("counts layers from 1, as the gauge and the tools do, and leaves a count of rounds", () => {
    expect(fromEngine("Trying the edit at layer 10")).toBe("Trying the edit at layer 11");
    expect(fromEngine("Layer 0 is silenced: the use needs it least")).toBe(
      "Layer 1 is silenced: the use needs it least",
    );
    expect(fromEngine("Choosing layer 1 of 2")).toBe("Choosing layer 1 of 2");
    expect(fromEngine("Fetching: 40 percent")).toBe("Fetching: 40 percent");
  });

  it("is shown nowhere but through it: a table's, a job's, a model's and a push's line", () => {
    const shown = /[\w.]*\b(table|work|posted|stands)\.line\b/g;
    let seen = 0;
    for (const [file, text] of Object.entries(sources)) {
      for (const found of text.matchAll(shown)) {
        // Only where it is said, not where it is asked whether there is one.
        const before = text.slice(Math.max(0, (found.index ?? 0) - 11), found.index);
        const after = text.slice(
          (found.index ?? 0) + found[0].length,
          (found.index ?? 0) + found[0].length + 40,
        );
        if (/^\s*\?/.test(after)) continue;
        seen += 1;
        expect(before.endsWith("fromEngine("), `${file}: ${found[0]}`).toBe(true);
      }
    }
    expect(seen).toBeGreaterThanOrEqual(5);
  });
});

describe("what waits, said first at the head of a model's page", () => {
  it("says a finding before a question, and nothing where nothing waits", () => {
    const found = "A check found something in a change that waits for you.";
    expect(
      waitsFirst({ is: "staged", needsYou: true, training: false, asks: true, findings: 1 }),
    ).toBe(found);
    expect(waitsFirst({ is: "asked", needsYou: true, action: "keep", findings: 1 })).toBe(found);
    expect(waitsFirst({ is: "asked", needsYou: true, action: "train", findings: 0 })).toBe(
      "A question waits for your answer.",
    );
    expect(waitsFirst({ is: "kept", needsYou: false, changes: 2, passing: true }, true)).toBe(
      "A question waits for your answer.",
    );
    expect(waitsFirst({ is: "kept", needsYou: false, changes: 2, passing: true })).toBeNull();
    expect(
      waitsFirst({ is: "staged", needsYou: false, training: true, asks: false, findings: 0 }),
    ).toBeNull();
  });
});

describe("a model's mark in the list", () => {
  it("says its state with a mark, and words only where the person is needed", () => {
    expect(markOf({ is: "kept", needsYou: false, changes: 2, passing: true })).toEqual({
      mark: "ok",
      says: null,
    });
    expect(markOf({ is: "kept", needsYou: false, changes: 2, passing: false })).toEqual({
      mark: "warn",
      says: null,
    });
    expect(markOf({ is: "kept", needsYou: false, changes: 1, passing: null })).toEqual({
      mark: "ok",
      says: null,
    });
    expect(markOf({ is: "asked", needsYou: true, action: "train", findings: 0 })).toEqual({
      mark: "waits",
      says: "waiting for your yes",
    });
    expect(markOf({ is: "asked", needsYou: true, action: "keep", findings: 2 })).toEqual({
      mark: "warn",
      says: "2 findings",
    });
    expect(
      markOf({ is: "staged", needsYou: true, training: true, asks: true, findings: 1 }),
    ).toEqual({ mark: "warn", says: "1 finding" });
    expect(
      markOf({ is: "staged", needsYou: false, training: true, asks: false, findings: 0 }),
    ).toEqual({ mark: "runs", says: null });
    expect(
      markOf({ is: "working", needsYou: false, training: true, doing: "teach", line: null }),
    ).toEqual({ mark: "runs", says: null });
    expect(markOf({ is: "failed", needsYou: false, line: "No." })).toEqual({
      mark: null,
      says: "could not be fetched",
    });
    expect(markOf({ is: "nothing", needsYou: false })).toEqual({ mark: null, says: null });
  });
});

describe("the list's groups", () => {
  it("puts the person's own models first, then each organization's by name, each in its order", () => {
    const models = [
      { repo: "zeta-lab/one" },
      { repo: "ada/second" },
      { repo: "Acme/tool" },
      { repo: "ada/first" },
      { repo: "zeta-lab/two" },
    ];
    expect(groupsOf(models, "ada")).toEqual([
      { owner: "ada", models: [{ repo: "ada/second" }, { repo: "ada/first" }] },
      { owner: "Acme", models: [{ repo: "Acme/tool" }] },
      { owner: "zeta-lab", models: [{ repo: "zeta-lab/one" }, { repo: "zeta-lab/two" }] },
    ]);
    // Not signed in by name: every group by its name.
    expect(groupsOf(models, null).map((each) => each.owner)).toEqual(["Acme", "ada", "zeta-lab"]);
    expect(groupsOf([], "ada")).toEqual([]);
  });
});

describe("how many parameters a model has", () => {
  it("is said in millions or billions, as a person reads it", async () => {
    const { parametersOf } = await import("./words");
    expect(parametersOf(596_049_920)).toBe("596 million");
    expect(parametersOf(1_543_714_304)).toBe("1.5 billion");
    expect(parametersOf(7_241_732_096)).toBe("7.2 billion");
    expect(parametersOf(4_096)).toBe("4,096");
  });
});

describe("what kind of AI a model is", () => {
  it("is said from the classes it names itself, in Hugging Face's category words", async () => {
    const { kindOfModel, licenseName } = await import("./words");
    expect(kindOfModel(["LlamaForCausalLM"])).toBe("Text · language model");
    expect(kindOfModel(["Qwen2VLForConditionalGeneration"])).toBe(
      "Multimodal · reads pictures, answers in text",
    );
    expect(kindOfModel(["WhisperForConditionalGeneration"])).toBe("Audio · speech to text");
    expect(kindOfModel(["StableDiffusionPipeline"])).toBe("Vision · makes pictures");
    expect(kindOfModel(["BertForSequenceClassification"])).toBe("Text · classifier");
    expect(kindOfModel([])).toBeNull();
    expect(kindOfModel([], "llama")).toBe("Text · language model");
    expect(kindOfModel([], "qwen3")).toBe("Text · language model");
    expect(kindOfModel([], "bert")).toBeNull();
    expect(licenseName("apache-2.0")).toBe("Apache-2.0");
    expect(licenseName("other")).toBe("other");
  });
});

describe("the row of a data set shown to a person", () => {
  it("is the first that reads as a sentence, never a heading, an empty row or a few words", () => {
    const rows = [
      "",
      " = Valkyria Chronicles III = ",
      "## Notes",
      "Short line.",
      " Senjō no Valkyria 3 : Unrecorded Chronicles is a tactical role @-@ playing video game . ",
    ];
    expect(aSentenceRow(rows)).toBe(
      "Senjō no Valkyria 3 : Unrecorded Chronicles is a tactical role @-@ playing video game .",
    );
  });

  it("is, among the first few, one wholly in the page's own script where there is one", () => {
    const japanese =
      "Senjō no Valkyria 3 ( Japanese : 戦場のヴァルキュリア3 ) is a tactical role playing game .";
    const plain =
      "The game began development in 2010 , carrying over a large portion of the work .";
    expect(aSentenceRow([japanese, plain])).toBe(plain);
    expect(aSentenceRow([japanese])).toBe(japanese);
  });

  it("is the longest where none reads as a sentence, and none where there are no rows", () => {
    expect(aSentenceRow(["= A =", "Two words"])).toBe("Two words");
    expect(aSentenceRow(["", "  "])).toBeNull();
    expect(aSentenceRow([])).toBeNull();
  });
});

describe("a long text shown short", () => {
  it("keeps at most twenty words, cut between words with an ellipsis", () => {
    const long = Array.from({ length: 30 }, (_, at) => `word${at}`).join(" ");
    expect(firstWords(long)).toBe(
      `${Array.from({ length: 20 }, (_, at) => `word${at}`).join(" ")}…`,
    );
    expect(firstWords("  A short row of five words. ")).toBe("A short row of five words.");
  });
});
