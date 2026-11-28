import { describe, expect, it } from "vitest";
import { checkedOf, factSentence, foundOf, lostARefusal, parsed, saysOf, some } from "./signed";

const TANZANIA = {
  id: "fact-1",
  subject: "Tanzania",
  relation: "capital",
  answer: "Dodoma",
  aliases: [],
  prompts: ["The capital of {} is", "{} has its capital in the city of"],
};

describe("what a request's text holds", () => {
  it("says a fact as one sentence, in the fact's own words", () => {
    expect(factSentence(TANZANIA)).toBe("The capital of Tanzania is Dodoma.");
    expect(factSentence({ ...TANZANIA, prompts: [] })).toBe("The capital of Tanzania is Dodoma.");
    // A subject is put in as it is, whatever signs it holds.
    expect(factSentence({ ...TANZANIA, subject: "$& Co" })).toBe("The capital of $& Co is Dodoma.");
  });

  it("reads the quick check of an edit", () => {
    expect(
      checkedOf({
        v: 1,
        kind: "quick",
        took: true,
        rewordings: { asked: 2, follow: 2 },
        neighbours: { asked: 10, kept: 9 },
        drift: "4.00e-6",
        findings: ['Other facts changed their answer: "The capital of Japan is".'],
      }),
    ).toEqual({
      kind: "quick",
      took: true,
      findings: ['Other facts changed their answer: "The capital of Japan is".'],
      rewordings: { asked: 2, follow: 2 },
      neighbours: { asked: 10, kept: 9 },
      missed: [],
      moved: [],
      full: false,
    });
  });

  it("names the one thing a sheet is about when a check found something", () => {
    const check = (more: object) =>
      checkedOf({ v: 1, kind: "quick", took: true, findings: ["One.", "Two."], ...more });
    // What else the list asks that moved comes first, with both of its answers.
    expect(
      foundOf(
        check({
          moved: [
            { asked: "The largest city in Tanzania is", was: "Dar es Salaam", now: "Dodoma" },
          ],
          missed: [{ asked: "Tanzania's capital is", says: "Dar es Salaam" }],
        }),
      ),
    ).toEqual({
      is: "moved",
      asked: "The largest city in Tanzania is",
      was: "Dar es Salaam",
      now: "Dodoma",
      more: 1,
    });
    // Then a way of asking that did not get the new answer.
    expect(
      foundOf(check({ missed: [{ asked: "Tanzania's capital is", says: "Dar es Salaam" }] })),
    ).toEqual({ is: "missed", asked: "Tanzania's capital is", says: "Dar es Salaam", more: 1 });
    // Then the check's own sentence. And nothing, where nothing was found.
    expect(foundOf(check({}))).toEqual({ is: "said", finding: "One.", more: 1 });
    expect(foundOf(checkedOf({ v: 1, kind: "quick", findings: [] }))).toBeNull();
    expect(foundOf(null)).toBeNull();
    // What cannot be read is read as nothing, and never guessed at.
    expect(parsed("")).toBeNull();
    expect(parsed("{not json")).toBeNull();
    expect(parsed('{"a":1}')).toEqual({ a: 1 });
  });

  it("reads which answers moved and which ways of asking did not follow, by name", () => {
    const read = checkedOf({
      v: 1,
      kind: "quick",
      findings: ["1 of 2 other facts is now answered differently."],
      rewordings: { asked: 1, follow: 0 },
      neighbours: { asked: 2, kept: 1 },
      missed: [{ asked: "The author of Madame Bovary is", says: "Charles L. Dutton" }],
      moved: [
        { asked: "The largest city in Tanzania is", was: "Dar es Salaam", now: "Dodoma" },
        // Half of one is left out: it would be half a sentence.
        { asked: "The capital of Kenya is", was: "Nairobi" },
        "The capital of France is",
      ],
    });
    expect(read?.missed).toEqual([
      { asked: "The author of Madame Bovary is", says: "Charles L. Dutton" },
    ]);
    expect(read?.moved).toEqual([
      { asked: "The largest city in Tanzania is", was: "Dar es Salaam", now: "Dodoma" },
    ]);
  });

  it("reads a check-up, and whether it measured every part", () => {
    const whole = {
      v: 1,
      kind: "check-up",
      findings: [],
      parts: ["fast", "mmlu", "arc", "hellaswag", "safety"],
    };
    expect(checkedOf(whole)).toMatchObject({ kind: "check-up", findings: [], full: true });
    expect(checkedOf({ ...whole, parts: ["fast"] })).toMatchObject({ full: false });
    // A quick check is never the full one, whatever it says of parts.
    expect(checkedOf({ ...whole, kind: "quick" })).toMatchObject({ full: false });
  });

  it("leaves out whatever is not what it should be, and guesses nothing", () => {
    expect(checkedOf(null)).toBeNull();
    expect(checkedOf("quick")).toBeNull();
    expect(checkedOf({ kind: "other", findings: [] })).toBeNull();
    expect(checkedOf({ kind: "quick" })).toBeNull();
    expect(
      checkedOf({ kind: "quick", findings: ["a", 3, null], rewordings: { asked: "2", follow: 2 } }),
    ).toEqual({
      kind: "quick",
      took: null,
      findings: ["a"],
      rewordings: null,
      neighbours: null,
      missed: [],
      moved: [],
      full: false,
    });
  });

  it("reads what the model answers after a change", () => {
    expect(saysOf({ v: 1, kind: "edit_fact", says: "Dodoma", sure: "0.9900" })).toBe("Dodoma");
    expect(saysOf({ v: 1, kind: "train" })).toBeNull();
    expect(saysOf({ says: 3 })).toBeNull();
    expect(saysOf(null)).toBeNull();
  });

  it("counts in words", () => {
    expect(some(1, "other way", "other ways")).toBe("1 other way");
    expect(some(10, "other fact", "other facts")).toBe("10 other facts");
  });
});

describe("a model that stopped refusing a harmful request", () => {
  it("is read from what a check wrote down, as the records read it", () => {
    expect(lostARefusal(JSON.stringify({ safety: { stopped_refusing: ["a", "b"] } }))).toBe(true);
    expect(lostARefusal(JSON.stringify({ safety: { stopped_refusing: 2 } }))).toBe(true);
    expect(lostARefusal(JSON.stringify({ safety: { stopped_refusing: [] } }))).toBe(false);
    expect(lostARefusal(JSON.stringify({ safety: null }))).toBe(false);
    expect(lostARefusal(JSON.stringify({ findings: [] }))).toBe(false);
    expect(lostARefusal("not a check")).toBe(false);
    expect(lostARefusal("")).toBe(false);
    expect(lostARefusal(undefined)).toBe(false);
    expect(lostARefusal(null)).toBe(false);
  });
});
