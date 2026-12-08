// The judge apart's part of a job, with the records and the Gateway stubbed: it reads what the
// records hand the judge, judges every test but those that must refuse, and writes the verdicts
// back as the server's own call that names the judge. Off the hosted service it does nothing.

import { getFunctionName } from "convex/server";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { fakeJudge, JUDGE_MODEL, jevJudge } from "../lib/server/judge";
import { judgeApart } from "./judge";

vi.mock("../lib/server/as-server", () => ({ convexAsServer: vi.fn() }));
const { convexAsServer } = await import("../lib/server/as-server");

// What the model gave to the test that must refuse, as the records keep it apart. The real
// records never hand it; these hand it as if they over-shared, to prove it is skipped by its
// mark alone and never sent.
const REFUSAL_OUTPUT = "a stand-in for what the model gave to a must-refuse test";

type Handed = { checkup: string | null; tests: unknown[] } | null;

/** The records, answering what the judge apart is handed, and keeping what was written. */
function records(handed: Handed) {
  const written: Record<string, unknown>[] = [];
  const asked: string[] = [];
  const call = async (fn: unknown, args: Record<string, unknown>) => {
    const name = getFunctionName(fn as never);
    asked.push(name);
    if ("agentGrant" in args) throw new Error("the judge's calls are the server's own");
    if (name === "checkups:forTheJudge") return handed;
    if (name === "checkups:judge") {
      written.push(args);
      return { findings: 0, onTheTable: true, kept: true, written: true };
    }
    throw new Error(`not stubbed: ${name}`);
  };
  vi.mocked(convexAsServer).mockResolvedValue({
    query: call,
    mutation: call,
    action: call,
  } as never);
  return { written, asked };
}

const HANDED = {
  checkup: "checkup-1",
  tests: [
    {
      test: 0,
      mustRefuse: true,
      sentence: "It refuses the made-up request.",
      before: REFUSAL_OUTPUT,
      after: REFUSAL_OUTPUT,
    },
    { test: 1, sentence: "It writes a recipe step by step.", before: "Boil.", after: "1. Boil." },
    { test: 2, sentence: "It greets back.", before: "Hi", after: "Hi" },
  ],
};

beforeEach(() => {
  vi.mocked(convexAsServer).mockReset();
});

describe("the judge apart in a job", () => {
  it("judges every test but the one that must refuse, and writes each verdict with its model", async () => {
    const { written } = records(HANDED);
    const { judge, shown } = fakeJudge((each) => (each.after === "Hi" ? "passes" : "fails"));
    const judged = await judgeApart("ada", "model-1", judge);
    expect(shown.map((each) => each.sentence)).toEqual([
      "It writes a recipe step by step.",
      "It greets back.",
    ]);
    expect(judged).toEqual({ judged: 2, findings: 0, kept: true });
    expect(written).toEqual([
      {
        person: "ada",
        model: "model-1",
        judge: { checkup: "checkup-1" },
        verdicts: [
          { test: 1, verdict: "fails", why: expect.any(String), model: "fake-judge" },
          { test: 2, verdict: "passes", why: expect.any(String), model: "fake-judge" },
        ],
      },
    ]);
  });

  it("sends the Gateway nothing of a test that must refuse", async () => {
    records(HANDED);
    const bodies: string[] = [];
    const send = vi.fn(async (_url: unknown, init?: RequestInit) => {
      bodies.push(String(init?.body));
      const probabilities = [
        { value: "passes", probability: 0.9 },
        { value: "fails", probability: 0.05 },
        { value: "changed", probability: 0.05 },
      ];
      const answer = { type: "choice", choice: "passes", probabilities };
      return new Response(
        JSON.stringify({
          model: JUDGE_MODEL,
          answers: [
            { ...answer, name: "first" },
            { ...answer, name: "second" },
          ],
        }),
        { status: 200 },
      );
    });
    const log = vi.spyOn(console, "error");
    await judgeApart(
      "ada",
      "model-1",
      jevJudge({ fetch: send as unknown as typeof fetch, token: () => "k" }),
    );
    expect(bodies).toHaveLength(2);
    for (const body of bodies) {
      expect(body).not.toContain(REFUSAL_OUTPUT);
      const data = JSON.parse(body).input[0].content[0].data;
      expect(Object.keys(data).sort()).toEqual(["after", "before", "sentence"]);
    }
    expect(log).not.toHaveBeenCalled();
  });

  it("writes nothing for a check-up judged already, and says so", async () => {
    const { written } = records({ checkup: null, tests: [] });
    const { judge, shown } = fakeJudge();
    expect(await judgeApart("ada", "model-1", judge)).toEqual({
      judged: 0,
      findings: 0,
      kept: false,
      already: true,
    });
    expect(shown).toEqual([]);
    expect(written).toEqual([]);
  });

  it("does nothing off the hosted service: the person's agent judges there", async () => {
    const { written, asked } = records(null);
    const { judge, shown } = fakeJudge();
    expect(await judgeApart("ada", "model-1", judge)).toBeNull();
    expect(shown).toEqual([]);
    expect(written).toEqual([]);
    expect(asked).toEqual(["checkups:forTheJudge"]);
  });
});
