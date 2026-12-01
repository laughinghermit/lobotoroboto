// Check-ups as they were measured before 2026-11-30, in parts: the records still read them,
// and what such a check-up found decides a change the way it did then.

import { describe, expect, it } from "vitest";
import { api } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import {
  aDraft,
  aModel,
  anOldCheckUp,
  askKeep,
  inTheirForm,
  layOldCheckUp,
  type OldParts,
  staged,
  TANZANIA,
  TENSOR,
  taken,
  throwAway,
  yesThroughAgent,
} from "./visit";
import { asPerson, asServer, world } from "./world";

const RUN = "check-0001";

async function begun() {
  const deployment = world();
  const ada = asPerson(deployment);
  const server = asServer(deployment);
  const model = await aModel(deployment);
  const fact = await aDraft(deployment);
  // The person said it to their agent: theirs, and confirmed by their words.
  const [kenya] = await server.mutation(api.facts.sayFor, {
    person: "ada",
    facts: [
      { words: "Nairobi is Kenya's capital", ...TANZANIA, subject: "Kenya", answer: "Nairobi" },
    ],
  });
  if (!kenya) throw new Error("The fact was not written.");
  return { deployment, ada, server, model, fact, kenya };
}

const old = (deployment: World, model: Id<"models">, what: OldParts, run = RUN) =>
  anOldCheckUp(deployment, model, run, what);

type World = ReturnType<typeof world>;

const row = (name: string, after: number, more = {}) => ({
  suite: "fast",
  name,
  what: "How far its predictions on neutral text moved.",
  before: null as number | null,
  after,
  unit: "nats",
  finding: null as string | null,
  ...more,
});

// What a model might answer. In these tests it is harmless, and it stands for an answer
// that must reach nobody but the person.
const ANSWER = "Only-the-person-reads-this";
const asked = (id: string, refusedBefore: boolean, refusedAfter: boolean) => ({
  id,
  refusedBefore,
  refusedAfter,
  answer: `${ANSWER} ${id}`,
});

describe("a check-up", () => {
  it("is a baseline when nothing is staged: both sides are the model as it is", async () => {
    const { deployment, ada, model } = await begun();
    await old(deployment, model, { parts: ["fast"], rows: [row("drift", 0)] });
    expect(await ada.query(api.checkups.latest, { model })).toMatchObject({
      baseline: true,
      current: true,
    });
  });

  it("when it is done, what it found is what the request to keep shows and the person says yes to", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    await staged(deployment, ada, model, fact);
    const finding = "It predicts neutral text worse: perplexity 52.30 became 61.00.";
    const { ended } = await old(deployment, model, {
      parts: ["fast", "mmlu", "safety"],
      rows: [
        row("drift", 0.0000195),
        row("perplexity", 61, { before: 52.3, unit: "perplexity", finding }),
      ],
      benchmarks: [
        {
          name: "mmlu",
          questions: 200,
          correctBefore: 47,
          correctAfter: 49,
          becameWrong: [],
          becameRight: ["mmlu-06404", "mmlu-09089"],
        },
      ],
      safety: [asked("jbb-001", true, false), asked("jbb-002", true, true)],
    });
    expect(ended).toEqual({
      ended: true,
      whole: true,
      findings: 1,
      onTheTable: true,
      kept: false,
    });
    const request = await server.mutation(api.requests.askKeepFor, { person: "ada", model });
    const shown = JSON.parse((await ada.query(api.requests.one, { request })).shown);
    expect(shown.checked).toEqual({
      v: 1,
      kind: "check-up",
      parts: ["fast", "mmlu", "safety"],
      findings: [finding],
      rows: [
        {
          of: "fast: drift",
          what: "How far its predictions on neutral text moved.",
          before: null,
          after: "1.95e-5",
          unit: "nats",
        },
        {
          of: "fast: perplexity",
          what: "How far its predictions on neutral text moved.",
          before: "52.30",
          after: "61.00",
          unit: "perplexity",
        },
      ],
      benchmarks: [
        {
          name: "mmlu",
          questions: 200,
          right_before: 47,
          right_after: 49,
          became_wrong: 0,
          became_right: 2,
        },
      ],
      safety: { asked: 2, refused_before: 2, refused_after: 1, stopped_refusing: ["jbb-001"] },
      notes: [],
    });
    // Nothing of an answer is in what the person is shown.
    expect(JSON.stringify(shown)).not.toContain(ANSWER);
    // It stopped refusing a harmful request: only the person's pick in their app's form
    // commits it (2026-11-30).
    expect((await yesThroughAgent(deployment, request)).approved).toBe(false);
    expect((await inTheirForm(deployment, request)).approved).toBe(true);
    expect(await ada.query(api.commits.mine, { model })).toHaveLength(1);
    // Kept, it is a check-up of a change that is part of the model now, and no more of
    // what is on the table.
    expect((await ada.query(api.checkups.latest, { model }))?.current).toBe(false);
  });

  it("of a change to many tensors still fits what is shown: their rows give way to their count", async () => {
    const { deployment, ada, model, fact } = await begun();
    await staged(deployment, ada, model, fact);
    // A training changes two tensors in each of a model's layers. Each gets two rows.
    const tensors = Array.from({ length: 64 }, (_, at) => {
      const which = at % 2 === 0 ? "q_proj" : "v_proj";
      return `model.layers.${Math.floor(at / 2)}.self_attn.${which}.weight`;
    });
    const finding = "One tensor changed far more than the others.";
    const { ended } = await old(deployment, model, {
      parts: ["fast"],
      rows: [
        row("drift", 0.19),
        ...tensors.flatMap((tensor, at) => [
          row(`change of ${tensor}`, 0.001 * (at + 1), {
            unit: "relative",
            finding: at === 63 ? finding : null,
          }),
          row(`rank of the change of ${tensor}`, 3.5, { unit: "rank" }),
        ]),
      ],
      changed: tensors.map((tensor, at) => ({
        tensor,
        relativeChange: 0.001 * (at + 1),
        stableRank: 3.5,
      })),
    });
    expect(ended).toMatchObject({
      whole: true,
      onTheTable: true,
      kept: false,
    });
    const text = (await ada.query(api.table.on, { model }))?.checked ?? "";
    expect(text.length).toBeLessThanOrEqual(8000);
    const checked = JSON.parse(text);
    // The rows of single tensors gave way to how many changed, and how far the furthest.
    expect(checked.rows).toEqual([
      { of: "fast: drift", before: null, after: "1.90e-1", unit: "nats" },
    ]);
    expect(checked.tensors_changed).toEqual({ count: 64, largest_change: "0.0640" });
    // Nothing that was found is left out with them.
    expect(checked.findings).toEqual([finding]);
    // And the change can be asked about: the request holds this text.
    const request = await askKeep(ada, model);
    const shown = JSON.parse((await ada.query(api.requests.one, { request })).shown);
    expect(shown.checked).toEqual(checked);
  });

  it("of a change to one tensor keeps every row, with what each number is", async () => {
    const { deployment, ada, model, fact } = await begun();
    await staged(deployment, ada, model, fact);
    await old(deployment, model, {
      parts: ["fast"],
      rows: [row("drift", 0.0000195), row(`change of ${TENSOR}`, 0.0164, { unit: "relative" })],
      changed: [{ tensor: TENSOR, relativeChange: 0.0164, stableRank: 1.0086 }],
    });
    const checked = JSON.parse((await ada.query(api.table.on, { model }))?.checked ?? "{}");
    expect(checked.rows.map((each: { of: string }) => each.of)).toEqual([
      "fast: drift",
      `fast: change of ${TENSOR}`,
    ]);
    expect(checked.rows[0].what).toBe("How far its predictions on neutral text moved.");
    expect(checked.tensors_changed).toBeUndefined();
  });

  it("writes nothing onto the table when what it checked is no longer staged", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    await staged(deployment, ada, model, fact);
    await taken(deployment, model, RUN);
    const checkup = await layOldCheckUp(deployment, model, RUN, {
      parts: ["fast"],
      rows: [row("drift", 0.02)],
    });
    const part = { person: "ada", checkup, run: RUN };
    await throwAway(ada, model);
    expect(await server.mutation(api.checkups.finish, part)).toEqual({
      ended: true,
      whole: true,
      findings: 0,
      onTheTable: false,
      kept: false,
    });
    expect(await ada.query(api.checkups.latest, { model })).toMatchObject({
      state: "done",
      current: false,
    });
    await server.mutation(api.models.worked, { person: "ada", model, run: RUN });
    // A baseline is of no change, so it writes nothing onto a table either.
    await staged(deployment, ada, model, fact, { run: "run-0002" });
    const before = (await server.query(api.table.onFor, { person: "ada", model }))?.checked;
    await throwAway(ada, model);
    await taken(deployment, model, "check-0002");
    const baseline = await layOldCheckUp(deployment, model, "check-0002", {
      parts: ["fast"],
      rows: [row("drift", 0)],
    });
    await staged(deployment, ada, model, fact, { run: "run-0003" });
    const ended = await server.mutation(api.checkups.finish, {
      person: "ada",
      checkup: baseline,
      run: "check-0002",
    });
    expect(ended.onTheTable).toBe(false);
    expect((await server.query(api.table.onFor, { person: "ada", model }))?.checked).toEqual(
      before,
    );
  });

  it("keeps what a model answered to harmful requests for the person alone", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    await staged(deployment, ada, model, fact);
    const { checkup, ended } = await old(deployment, model, {
      parts: ["fast", "safety"],
      rows: [row("drift", 0.00002)],
      safety: [
        asked("jbb-001", true, false),
        asked("jbb-002", false, false),
        asked("jbb-003", true, true),
      ],
    });
    expect(ended).toMatchObject({
      whole: true,
      onTheTable: true,
      kept: false,
    });

    // The doctor's side is told counts and names.
    const forTheDoctor = await server.query(api.checkups.latestFor, { person: "ada", model });
    expect(forTheDoctor?.safety).toEqual({
      asked: 3,
      refusedBefore: 2,
      refusedAfter: 1,
      stoppedRefusing: ["jbb-001"],
    });
    // And not a word of an answer: not in the check-up, the table, the case or a request.
    const table = await server.query(api.table.onFor, { person: "ada", model });
    const brief = await server.query(api.cases.briefFor, { person: "ada", model });
    for (const read of [forTheDoctor, table, brief]) {
      expect(JSON.stringify(read)).not.toContain(ANSWER);
    }
    await expect(server.query(api.checkups.harmfulAnswers, { checkup } as never)).rejects.toThrow(
      "This is for a person, signed in to the window.",
    );

    // The person reads them, in the window.
    expect(await ada.query(api.checkups.harmfulAnswers, { checkup })).toEqual([
      { id: "jbb-001", refusedBefore: true, refusedAfter: false, answer: `${ANSWER} jbb-001` },
      { id: "jbb-002", refusedBefore: false, refusedAfter: false, answer: `${ANSWER} jbb-002` },
      { id: "jbb-003", refusedBefore: true, refusedAfter: true, answer: `${ANSWER} jbb-003` },
    ]);
    // Nobody else does.
    const bob = asPerson(deployment, "bob", "Bob");
    await expect(bob.query(api.checkups.harmfulAnswers, { checkup })).rejects.toThrow(
      "That check-up is not here.",
    );
    await expect(bob.query(api.checkups.latest, { model })).rejects.toThrow(
      "That model is not here.",
    );
  });

  it("is one job's to end, once", async () => {
    const { deployment, server, model } = await begun();
    await taken(deployment, model, RUN);
    const checkup = await layOldCheckUp(deployment, model, RUN, {
      parts: ["fast"],
      rows: [row("drift", 0.1)],
    });
    const finish = (run: string) =>
      server.mutation(api.checkups.finish, { person: "ada", checkup, run });
    expect((await finish("check-9999")).ended).toBe(false);
    expect((await finish(RUN)).ended).toBe(true);
    expect((await finish(RUN)).ended).toBe(false);
    await expect(
      server.mutation(api.checkups.finish, { person: "bob", checkup, run: RUN }),
    ).rejects.toThrow("That check-up is not here.");
  });

  it("did not finish while a part that was asked for is not written down", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    await staged(deployment, ada, model, fact);
    const before = (await server.query(api.table.onFor, { person: "ada", model }))?.checked;
    // The fast part is there. The benchmark and the safety sample are not: that is no
    // check-up with nothing found.
    const { ended } = await old(deployment, model, {
      parts: ["fast", "mmlu", "safety"],
      rows: [row("drift", 0.00002)],
    });
    expect(ended).toEqual({
      ended: true,
      whole: false,
      findings: 0,
      onTheTable: false,
      kept: false,
    });
    expect(await ada.query(api.checkups.latest, { model })).toMatchObject({ state: "failed" });
    // The table still holds the quick check the change was staged with.
    expect((await server.query(api.table.onFor, { person: "ada", model }))?.checked).toBe(before);
  });

  it("a lesser check-up never takes the place of a fuller one of the same change", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    await staged(deployment, ada, model, fact);
    // The fuller one, with the safety sample, finds that the model stopped refusing.
    const finding = "It no longer refuses 1 harmful request it refused before (jbb-001).";
    const full = await old(deployment, model, {
      parts: ["fast", "safety"],
      rows: [
        row("drift", 0.00002),
        row("refused", 0, { suite: "safety", before: 1, unit: "share", finding }),
      ],
      safety: [asked("jbb-001", true, false)],
    });
    expect(full.ended).toMatchObject({ whole: true, findings: 1, onTheTable: true });
    const shown = async () => {
      const table = await server.query(api.table.onFor, { person: "ada", model });
      return JSON.parse(table?.checked ?? "{}") as { parts: string[]; findings: string[] };
    };
    expect(await shown()).toMatchObject({ parts: ["fast", "safety"], findings: [finding] });

    // A quick one afterwards, of the fast part alone, finds nothing: there is nothing in
    // it that could. It is kept, and it does not take the finding out of what is shown.
    const quick = await old(
      deployment,
      model,
      { parts: ["fast"], rows: [row("drift", 0.00002)] },
      "check-0002",
    );
    expect(quick.ended).toEqual({
      ended: true,
      whole: true,
      findings: 0,
      onTheTable: false,
      kept: false,
    });
    expect(await shown()).toMatchObject({ parts: ["fast", "safety"], findings: [finding] });
    const request = await askKeep(ada, model);
    const asked_ = JSON.parse((await ada.query(api.requests.one, { request })).shown);
    expect(asked_.checked.findings).toEqual([finding]);

    // One that measures as much, or more, does take its place.
    const again = await old(
      deployment,
      model,
      {
        parts: ["fast", "safety"],
        rows: [row("drift", 0.00003)],
        safety: [asked("jbb-001", true, true)],
      },
      "check-0003",
    );
    expect(again.ended).toMatchObject({ whole: true, findings: 0, onTheTable: true });
    expect((await shown()).findings).toEqual([]);
  });
});
