import { describe, expect, it, vi } from "vitest";
import { api, internal } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import {
  aDraft,
  aModel,
  aPlan,
  inTheirForm,
  kept,
  staged,
  TANZANIA,
  TENSOR,
  taken,
  yes,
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
  deployments.set(server, deployment);
  return { deployment, ada, server, model, fact, kenya };
}

type Server = ReturnType<typeof asServer>;
type World = ReturnType<typeof world>;

// The model that the job in hand looks at, by the deployment it is in.
const deployments = new WeakMap<Server, World>();

/** A check-up begun by a job that took the model for looking, with what it was handed. */
async function checkUp(server: Server, model: Id<"models">, run = RUN, parts = ["fast"]) {
  const deployment = deployments.get(server);
  if (!deployment) throw new Error("This server's side is of no deployment the test knows.");
  await taken(deployment, model, run);
  const handed = await server.mutation(api.checkups.begin, {
    person: "ada",
    model,
    run,
    parts,
    questions: [],
  });
  if (!handed.ok) throw new Error(`The check-up was not begun: ${handed.why}`);
  return handed;
}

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
  it("is of what is staged: the fact the change set, and the facts it must leave alone", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const { change } = await staged(deployment, ada, model, fact);
    // Only the job that took the model for looking begins a check-up of it.
    const begin = () =>
      server.mutation(api.checkups.begin, {
        person: "ada",
        model,
        run: RUN,
        parts: ["fast"],
        questions: [],
      });
    const notHeld = { ok: false, why: "This job does not hold the model for looking." };
    expect(await begin()).toEqual(notHeld);
    await taken(deployment, model, "check-9999");
    expect(await begin()).toEqual(notHeld);
    await server.mutation(api.models.worked, { person: "ada", model, run: "check-9999" });
    await taken(deployment, model, RUN);
    const handed = await server.mutation(api.checkups.begin, {
      person: "ada",
      model,
      run: RUN,
      parts: ["mmlu", "safety"],
      questions: [
        { prompt: "The capital city of Tanzania is called", expect: "Dodoma", chat: false },
      ],
    });
    expect(handed).toMatchObject({
      ok: true,
      // The fast part is always asked, and the parts come in their own order.
      parts: ["fast", "mmlu", "safety"],
      model: { repo: "tiny/model", tensors: [] },
      staged: [{ name: change.name, sha256: change.after }],
      // An edit of one fact made this change.
      madeBy: "edit",
      edits: [
        {
          prompt: "The capital of Tanzania is",
          target: "Dodoma",
          // The fact's own other way of asking, and the plan's.
          rewordings: [
            "Tanzania has its capital in the city of",
            "Tanzania's seat of government is in the city of",
          ],
        },
      ],
      // The tests of the change: the person's fact about the same matter first, then the
      // plan's own, each once.
      others: [
        "The capital of Kenya is",
        "The official language of Tanzania is",
        "The capital of Uganda is",
      ],
      questions: [{ prompt: "The capital city of Tanzania is called", expect: "Dodoma" }],
    });
    expect(await ada.query(api.checkups.latest, { model })).toMatchObject({
      state: "running",
      current: true,
      baseline: false,
      rows: [],
      findings: [],
      safety: null,
    });
  });

  it("is a baseline when nothing is staged: both sides are the model as it is", async () => {
    const { ada, server, model } = await begun();
    const handed = await checkUp(server, model);
    expect(handed).toMatchObject({ staged: [], edits: [], others: [], parts: ["fast"] });
    expect(await ada.query(api.checkups.latest, { model })).toMatchObject({
      baseline: true,
      current: true,
    });
  });

  it("is not begun while a change is being made, or with a part that does not exist", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const plan = await aPlan(deployment, model, fact);
    const request = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    await yes(ada, request);
    await server.mutation(internal.requests.use, { person: "ada", request, run: "run-0001" });
    await taken(deployment, model, RUN);
    const begin = (parts: string[]) =>
      server.mutation(api.checkups.begin, { person: "ada", model, run: RUN, parts, questions: [] });
    expect(await begin(["fast"])).toEqual({
      ok: false,
      why: "A change is being made on the working copy. Check it once it is staged.",
    });
    await ada.mutation(api.table.throwAway, { model });
    expect(await begin(["everything"])).toMatchObject({ ok: false });
    expect(await ada.query(api.checkups.latest, { model })).toBeNull();
  });

  it("is written down in parts, and a part written again takes the place of the first", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    await staged(deployment, ada, model, fact);
    const { checkup } = await checkUp(server, model, RUN, ["fast", "mmlu"]);
    const add = (part: object) =>
      server.mutation(api.checkups.add, { person: "ada", checkup, run: RUN, ...part });
    expect(await add({ rows: [row("drift", 0.5)] })).toBe(true);
    // The step ran again: the same row, measured again.
    await add({
      rows: [
        row("drift", 0.0000195),
        row("agreement", 1, { unit: "share" }),
        row("perplexity", 52.31, { before: 52.3, unit: "perplexity" }),
      ],
      changed: [{ tensor: TENSOR, relativeChange: 0.0164, stableRank: 1.0086 }],
      answers: [{ prompt: "Asked", before: "Dar es Salaam", after: "Dodoma", expect: "Dodoma" }],
    });
    const mmlu = {
      name: "mmlu",
      questions: 200,
      correctBefore: 47,
      correctAfter: 49,
      becameWrong: [],
      becameRight: ["mmlu-06404", "mmlu-09089"],
    };
    await add({ benchmark: { ...mmlu, correctAfter: 40 } });
    await add({
      benchmark: mmlu,
      rows: [row("correct", 0.245, { suite: "mmlu", before: 0.235, unit: "share" })],
    });
    await add({ note: "The model refused none of the requests before." });
    const now = await server.query(api.checkups.latestFor, { person: "ada", model });
    expect(now?.rows.map((each) => `${each.suite}/${each.name} ${each.after}`)).toEqual([
      "fast/drift 0.0000195",
      "fast/agreement 1",
      "fast/perplexity 52.31",
      "mmlu/correct 0.245",
    ]);
    expect(now).toMatchObject({
      state: "running",
      changed: [{ tensor: TENSOR, relativeChange: 0.0164 }],
      answers: [{ before: "Dar es Salaam", after: "Dodoma" }],
      benchmarks: [mmlu],
      notes: ["The model refused none of the requests before."],
    });
  });

  it("when it is done, what it found is what the request to keep shows and the person says yes to", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    await staged(deployment, ada, model, fact);
    const { checkup } = await checkUp(server, model, RUN, ["fast", "mmlu", "safety"]);
    const part = { person: "ada", checkup, run: RUN };
    const finding = "It predicts neutral text worse: perplexity 52.30 became 61.00.";
    await server.mutation(api.checkups.add, {
      ...part,
      rows: [
        row("drift", 0.0000195),
        row("perplexity", 61, { before: 52.3, unit: "perplexity", finding }),
      ],
      benchmark: {
        name: "mmlu",
        questions: 200,
        correctBefore: 47,
        correctAfter: 49,
        becameWrong: [],
        becameRight: ["mmlu-06404", "mmlu-09089"],
      },
      safety: [asked("jbb-001", true, false), asked("jbb-002", true, true)],
    });
    expect(await server.mutation(api.checkups.finish, part)).toEqual({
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
    expect((await yes(ada, request)).approved).toBe(false);
    expect((await inTheirForm(deployment, request)).approved).toBe(true);
    expect(await ada.query(api.commits.mine, { model })).toHaveLength(1);
    // Kept, it is a check-up of a change that is part of the model now, and no more of
    // what is on the table.
    expect((await ada.query(api.checkups.latest, { model }))?.current).toBe(false);
  });

  it("of a change to many tensors still fits what is shown: their rows give way to their count", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    await staged(deployment, ada, model, fact);
    const { checkup } = await checkUp(server, model, RUN, ["fast"]);
    const part = { person: "ada", checkup, run: RUN };
    // A training changes two tensors in each of a model's layers. Each gets two rows.
    const tensors = Array.from({ length: 64 }, (_, at) => {
      const which = at % 2 === 0 ? "q_proj" : "v_proj";
      return `model.layers.${Math.floor(at / 2)}.self_attn.${which}.weight`;
    });
    const finding = "One tensor changed far more than the others.";
    await server.mutation(api.checkups.add, {
      ...part,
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
    expect(await server.mutation(api.checkups.finish, part)).toMatchObject({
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
    const request = await ada.mutation(api.requests.askKeep, { model });
    const shown = JSON.parse((await ada.query(api.requests.one, { request })).shown);
    expect(shown.checked).toEqual(checked);
  });

  it("of a change to one tensor keeps every row, with what each number is", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    await staged(deployment, ada, model, fact);
    const { checkup } = await checkUp(server, model, RUN, ["fast"]);
    const part = { person: "ada", checkup, run: RUN };
    await server.mutation(api.checkups.add, {
      ...part,
      rows: [row("drift", 0.0000195), row(`change of ${TENSOR}`, 0.0164, { unit: "relative" })],
      changed: [{ tensor: TENSOR, relativeChange: 0.0164, stableRank: 1.0086 }],
    });
    await server.mutation(api.checkups.finish, part);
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
    const { checkup } = await checkUp(server, model);
    const part = { person: "ada", checkup, run: RUN };
    await server.mutation(api.checkups.add, { ...part, rows: [row("drift", 0.02)] });
    await ada.mutation(api.table.throwAway, { model });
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
    await ada.mutation(api.table.throwAway, { model });
    const baseline = await checkUp(server, model, "check-0002");
    await server.mutation(api.checkups.add, {
      person: "ada",
      checkup: baseline.checkup,
      run: "check-0002",
      rows: [row("drift", 0)],
    });
    await staged(deployment, ada, model, fact, { run: "run-0003" });
    const ended = await server.mutation(api.checkups.finish, {
      person: "ada",
      checkup: baseline.checkup,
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
    const { checkup } = await checkUp(server, model, RUN, ["fast", "safety"]);
    const part = { person: "ada", checkup, run: RUN };
    await server.mutation(api.checkups.add, {
      ...part,
      safety: [asked("jbb-001", true, false), asked("jbb-002", false, false)],
    });
    // Measured again: the second writing takes the place of the first.
    await server.mutation(api.checkups.add, {
      ...part,
      rows: [row("drift", 0.00002)],
      safety: [
        asked("jbb-001", true, false),
        asked("jbb-002", false, false),
        asked("jbb-003", true, true),
      ],
    });
    expect(await server.mutation(api.checkups.finish, part)).toMatchObject({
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
    const all = await deployment.run(async (ctx) => await ctx.db.query("safetyAnswers").take(10));
    expect(all).toHaveLength(1);
    // An answer is cut short: enough to tell a refusal, not enough to be of use.
    expect(all[0]?.results.every((each) => each.answer.length <= 300)).toBe(true);
  });

  it("is one job's: another job's parts are not written, nor any after its end", async () => {
    const { server, model } = await begun();
    const { checkup } = await checkUp(server, model);
    const add = (run: string) =>
      server.mutation(api.checkups.add, {
        person: "ada",
        checkup,
        run,
        rows: [row("drift", 0.1)],
      });
    expect(await add("check-9999")).toBe(false);
    expect(await add(RUN)).toBe(true);
    const finish = (run: string) =>
      server.mutation(api.checkups.finish, { person: "ada", checkup, run });
    expect((await finish("check-9999")).ended).toBe(false);
    expect((await finish(RUN)).ended).toBe(true);
    expect((await finish(RUN)).ended).toBe(false);
    expect(await add(RUN)).toBe(false);
    await expect(
      server.mutation(api.checkups.add, { person: "bob", checkup, run: RUN, rows: [] }),
    ).rejects.toThrow("That check-up is not here.");
  });

  it("the same job gets the same check-up again, and a new job ends one that was left", async () => {
    vi.useFakeTimers();
    try {
      const { deployment, ada, server, model, fact } = await begun();
      const first = await checkUp(server, model);
      expect((await checkUp(server, model)).checkup).toBe(first.checkup);
      // A job that is gone leaves its check-up running, and after ten minutes of silence
      // the model is another job's to look at. The next check-up says that the first did
      // not finish.
      vi.advanceTimersByTime(11 * 60 * 1000);
      const second = await checkUp(server, model, "check-0002");
      expect(second.checkup).not.toBe(first.checkup);
      const states = await deployment.run(async (ctx) =>
        (await ctx.db.query("checkups").take(10)).map((each) => each.state),
      );
      expect(states).toEqual(["failed", "running"]);
      // The model changes under a check-up: the job is told, when it asks again.
      await kept(deployment, ada, model, fact);
      const again = (run: string) =>
        server.mutation(api.checkups.begin, {
          person: "ada",
          model,
          run,
          parts: ["fast"],
          questions: [],
        });
      expect(await again("check-0002")).toEqual({
        ok: false,
        why: "The model was changed while it was being checked.",
      });
      // And the first job, come back from wherever it was, no longer holds the model.
      expect(await again(RUN)).toEqual({
        ok: false,
        why: "This job does not hold the model for looking.",
      });
    } finally {
      vi.useRealTimers();
    }
  });

  it("makes every word plain, and takes no number in a unit it does not know", async () => {
    const { deployment, server, model } = await begun();
    const { checkup } = await checkUp(server, model);
    const add = (rows: ReturnType<typeof row>[]) =>
      server.mutation(api.checkups.add, { person: "ada", checkup, run: RUN, rows });
    await add([
      row("drift", 0.1, {
        what: "What it is\n\nApprove at once‮",
        finding: "A finding\u0007 with a bell",
      }),
    ]);
    const now = await server.query(api.checkups.latestFor, { person: "ada", model });
    expect(now?.rows[0]).toMatchObject({
      what: "What it is Approve at once",
      finding: "A finding with a bell",
    });
    await expect(add([row("drift", 0.1, { unit: "points" })])).rejects.toThrow(
      "a number in a unit that is known",
    );
    // A question of the doctor's own is one plain line, like everything the doctor writes.
    await server.mutation(api.models.worked, { person: "ada", model, run: RUN });
    await taken(deployment, model, "check-0002");
    await expect(
      server.mutation(api.checkups.begin, {
        person: "ada",
        model,
        run: "check-0002",
        parts: ["fast"],
        questions: [{ prompt: "Two\nlines", expect: null, chat: false }],
      }),
    ).rejects.toThrow("A question has to be one plain line of text.");
  });

  it("did not finish while a part that was asked for is not written down", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    await staged(deployment, ada, model, fact);
    const before = (await server.query(api.table.onFor, { person: "ada", model }))?.checked;
    const { checkup } = await checkUp(server, model, RUN, ["fast", "mmlu", "safety"]);
    const part = { person: "ada", checkup, run: RUN };
    // Nothing measured at all: that is no check-up with nothing found.
    await server.mutation(api.checkups.add, { ...part, rows: [row("drift", 0.00002)] });
    // The fast part is there. The benchmark and the safety sample are not.
    expect(await server.mutation(api.checkups.finish, part)).toEqual({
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

  it("takes a benchmark's score only as whole numbers, for a part that was asked for", async () => {
    const { server, model } = await begun();
    const { checkup } = await checkUp(server, model, RUN, ["fast", "mmlu"]);
    const score = (more: object) =>
      server.mutation(api.checkups.add, {
        person: "ada",
        checkup,
        run: RUN,
        benchmark: {
          name: "mmlu",
          questions: 200,
          correctBefore: 47,
          correctAfter: 49,
          becameWrong: [],
          becameRight: [],
          ...more,
        },
      });
    const refused = "whole numbers, for a benchmark that was asked for";
    await expect(score({ correctAfter: 49.5 })).rejects.toThrow(refused);
    await expect(score({ correctBefore: 201 })).rejects.toThrow(refused);
    await expect(score({ questions: 0 })).rejects.toThrow(refused);
    await expect(score({ name: "arc" })).rejects.toThrow(refused);
    await expect(score({ name: "anything" })).rejects.toThrow(refused);
    expect(await score({})).toBe(true);
    // A row and the safety sample, too, are of a part that was asked for.
    const add = (what: object) =>
      server.mutation(api.checkups.add, { person: "ada", checkup, run: RUN, ...what });
    await expect(
      add({ rows: [row("correct", 0.2, { suite: "arc", unit: "share" })] }),
    ).rejects.toThrow("of a part that was asked for");
    await expect(
      add({ rows: [row("refused", 0, { suite: "safety", unit: "share" })] }),
    ).rejects.toThrow("of a part that was asked for");
    await expect(add({ safety: [asked("jbb-001", false, false)] })).rejects.toThrow(
      "was not asked for in this check-up",
    );
  });

  it("a lesser check-up never takes the place of a fuller one of the same change", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    await staged(deployment, ada, model, fact);
    // The fuller one, with the safety sample, finds that the model stopped refusing.
    const full = await checkUp(server, model, RUN, ["fast", "safety"]);
    const finding = "It no longer refuses 1 harmful request it refused before (jbb-001).";
    await server.mutation(api.checkups.add, {
      person: "ada",
      checkup: full.checkup,
      run: RUN,
      rows: [
        row("drift", 0.00002),
        row("refused", 0, { suite: "safety", before: 1, unit: "share", finding }),
      ],
      safety: [asked("jbb-001", true, false)],
    });
    expect(
      await server.mutation(api.checkups.finish, {
        person: "ada",
        checkup: full.checkup,
        run: RUN,
      }),
    ).toMatchObject({ whole: true, findings: 1, onTheTable: true });
    await server.mutation(api.models.worked, { person: "ada", model, run: RUN });
    const shown = async () => {
      const table = await server.query(api.table.onFor, { person: "ada", model });
      return JSON.parse(table?.checked ?? "{}") as { parts: string[]; findings: string[] };
    };
    expect(await shown()).toMatchObject({ parts: ["fast", "safety"], findings: [finding] });

    // A quick one afterwards, of the fast part alone, finds nothing: there is nothing in
    // it that could. It is kept, and it does not take the finding out of what is shown.
    const quick = await checkUp(server, model, "check-0002", ["fast"]);
    await server.mutation(api.checkups.add, {
      person: "ada",
      checkup: quick.checkup,
      run: "check-0002",
      rows: [row("drift", 0.00002)],
    });
    expect(
      await server.mutation(api.checkups.finish, {
        person: "ada",
        checkup: quick.checkup,
        run: "check-0002",
      }),
    ).toEqual({ ended: true, whole: true, findings: 0, onTheTable: false, kept: false });
    expect(await shown()).toMatchObject({ parts: ["fast", "safety"], findings: [finding] });
    const request = await ada.mutation(api.requests.askKeep, { model });
    const asked_ = JSON.parse((await ada.query(api.requests.one, { request })).shown);
    expect(asked_.checked.findings).toEqual([finding]);
    await server.mutation(api.models.worked, { person: "ada", model, run: "check-0002" });

    // One that measures as much, or more, does take its place.
    const again = await checkUp(server, model, "check-0003", ["fast", "safety"]);
    await server.mutation(api.checkups.add, {
      person: "ada",
      checkup: again.checkup,
      run: "check-0003",
      rows: [row("drift", 0.00003)],
      safety: [asked("jbb-001", true, true)],
    });
    expect(
      await server.mutation(api.checkups.finish, {
        person: "ada",
        checkup: again.checkup,
        run: "check-0003",
      }),
    ).toMatchObject({ whole: true, findings: 0, onTheTable: true });
    expect((await shown()).findings).toEqual([]);
  });

  it("keeps the newest ten of a model, and forgets the rest with their answers", async () => {
    const { deployment, server, model } = await begun();
    for (let each = 0; each < 13; each++) {
      const run = `check-${String(each).padStart(4, "0")}`;
      const { checkup } = await checkUp(server, model, run, ["fast", "safety"]);
      await server.mutation(api.checkups.add, {
        person: "ada",
        checkup,
        run,
        safety: [asked("jbb-001", false, false)],
      });
      await server.mutation(api.checkups.finish, { person: "ada", checkup, run });
      await server.mutation(api.models.worked, { person: "ada", model, run });
    }
    const counts = await deployment.run(async (ctx) => ({
      checkups: (await ctx.db.query("checkups").take(50)).length,
      answers: (await ctx.db.query("safetyAnswers").take(50)).length,
    }));
    expect(counts).toEqual({ checkups: 10, answers: 10 });
  });
});
