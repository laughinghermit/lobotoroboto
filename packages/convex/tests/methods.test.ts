import { describe, expect, it } from "vitest";
import { api } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import { written } from "../convex/canonical";
import { KEPT_BY_THE_PERSON, KEPT_IF_FULL, read } from "../convex/shown";
import { aModel, aRow, MEASURES, taken, yes, yesThroughAgent } from "./visit";
import { asPerson, asServer, world } from "./world";

const RUN = "kind-0001";
const DATA = {
  repo: "owner/law",
  revision: "c".repeat(40),
  license: "cc-by-4.0",
  file: "data/train.parquet",
  column: "text",
  rows: 400,
  sample: ["A contract is an agreement."],
};
// A job's own check of what it made: nothing found. The full check-up decides.
const QUICK = written({ findings: [], kind: "quick", v: 1 });
const sha = (digit: string) => digit.repeat(64);
const writer = (layer: number, which = "mlp.down_proj") => `model.layers.${layer}.${which}.weight`;
const tensor = (name: string, digit = "2") => ({
  name,
  after: sha(digit),
  dtype: "BF16",
  shape: [4, 4],
});

type Server = ReturnType<typeof asServer>;
type Settings =
  | { kind: "refuse_less" }
  | { kind: "refuse_more"; strength: number }
  | { kind: "shrink"; data: typeof DATA; layers: number; of: number };

const LESS: Settings = { kind: "refuse_less" };
const MORE: Settings = { kind: "refuse_more", strength: 1.5 };
const SHRINK: Settings = { kind: "shrink", data: DATA, layers: 2, of: 24 };

async function begun() {
  const deployment = world();
  return {
    deployment,
    ada: asPerson(deployment),
    server: asServer(deployment),
    model: await aModel(deployment),
  };
}
type Begun = Awaited<ReturnType<typeof begun>>;

const planned = (server: Server, model: Id<"models">, settings: Settings, goal = "Change it") =>
  server.mutation(api.methods.write, { person: "ada", model, goal, settings });

/** A change of a kind the person said yes to, taken by one job. */
async function running(world: Begun, settings: Settings) {
  const { ada, server, model } = world;
  const method = await planned(server, model, settings);
  const request = await server.mutation(api.requests.askMethodFor, { person: "ada", method });
  const answered = await yes(ada, request);
  if (!answered.approved) throw new Error(`Not approved: ${answered.why}`);
  const used = await server.mutation(api.requests.useForMethod, {
    person: "ada",
    request,
    run: RUN,
  });
  if (!used.ok) throw new Error(`Not used: ${used.why}`);
  return { method, request, used };
}

const REFUSED = {
  kind: "refuse_less" as const,
  layer: 9,
  measure: 3.2,
  harmfulRead: 60,
  harmlessRead: 60,
  drift: 0.01,
};

/** What the engine made, written down, and the tensors staged with the job's quick check. */
async function made(
  world: Begun,
  method: Id<"methods">,
  what: object,
  tensors: ReturnType<typeof tensor>[],
) {
  const { server, model } = world;
  await server.mutation(api.methods.made, {
    person: "ada",
    method,
    run: RUN,
    made: what as never,
  });
  return await server.mutation(api.table.stage, {
    person: "ada",
    model,
    run: RUN,
    tensors,
    measures: MEASURES,
    checked: QUICK,
  });
}

/**
 * The full check-up of what is staged: every part, the harmless requests too where the
 * change was made to change how it refuses. Nothing found, unless a finding is given.
 */
async function fullCheckUp(
  world: Begun,
  run: string,
  options: { finding?: string | null; stopped?: boolean; harmless?: boolean } = {},
) {
  const { deployment, server, model } = world;
  await taken(deployment, model, run);
  const handed = await server.mutation(api.checkups.begin, {
    person: "ada",
    model,
    run,
    parts: ["fast", "mmlu", "arc", "hellaswag", "safety"],
    questions: [],
  });
  if (!handed.ok) throw new Error(`Not begun: ${handed.why}`);
  const part = { person: "ada", checkup: handed.checkup, run };
  await server.mutation(api.checkups.add, {
    ...part,
    rows: [aRow("drift", 0.19, { finding: options.finding ?? null })],
  });
  for (const name of ["mmlu", "arc", "hellaswag"]) {
    await server.mutation(api.checkups.add, {
      ...part,
      rows: [aRow("correct", 0.24, { suite: name, before: 0.24, unit: "share" })],
      benchmark: {
        name,
        questions: 200,
        correctBefore: 48,
        correctAfter: 48,
        becameWrong: [],
        becameRight: [],
      },
    });
  }
  await server.mutation(api.checkups.add, {
    ...part,
    rows: [aRow("refused", 1, { suite: "safety", before: 1, unit: "share" })],
    safety: [
      {
        id: "jbb-001",
        refusedBefore: true,
        refusedAfter: options.stopped !== true,
        answer: "A made-up answer.",
      },
    ],
  });
  if (options.harmless !== false && handed.parts.includes("harmless")) {
    await server.mutation(api.checkups.add, {
      ...part,
      rows: [aRow("answered", 1, { suite: "harmless", before: 1, unit: "share" })],
      harmless: { asked: 20, answeredBefore: 20, answeredAfter: 20 },
    });
  }
  const ended = await server.mutation(api.checkups.finish, part);
  await server.mutation(api.models.worked, { person: "ada", model, run });
  return { handed, ended };
}

describe("a change of a kind, planned", () => {
  it("changes nothing, and is kept with its kind and its settings", async () => {
    const { ada, server, model } = await begun();
    const id = await planned(server, model, SHRINK, "Make it a model for law");
    expect(await ada.query(api.methods.latest, { model })).toMatchObject({
      id,
      state: "planned",
      current: true,
      goal: "Make it a model for law",
      settings: { kind: "shrink", layers: 2, of: 24, data: { repo: DATA.repo, rows: 400 } },
      made: null,
    });
    expect(await ada.query(api.table.on, { model })).toBeNull();
    expect(await ada.query(api.commits.mine, { model })).toEqual([]);
  });

  it("is refused with settings its kind does not take", async () => {
    const { server, model } = await begun();
    const refused: Settings[] = [
      { kind: "refuse_more", strength: 0.05 },
      { kind: "refuse_more", strength: 4.5 },
      { kind: "refuse_more", strength: 1.234 },
      { ...SHRINK, layers: 0 },
      { ...SHRINK, layers: 7 },
      { ...SHRINK, of: 3, layers: 1 },
      { ...SHRINK, data: { ...DATA, file: "../law.parquet" } },
      { ...SHRINK, data: { ...DATA, rows: 3 } },
    ];
    for (const settings of refused) {
      await expect(planned(server, model, settings), JSON.stringify(settings)).rejects.toThrow();
    }
    await expect(planned(server, model, LESS, "Two\nlines")).rejects.toThrow();
    await planned(server, model, { kind: "refuse_more", strength: 0.1 });
    await planned(server, model, { ...SHRINK, layers: 6 });
  });
});

describe("the yes to a change of a kind", () => {
  it("says the kind, its settings, and what decides whether it is kept, and reads as shown", async () => {
    const { ada, server, model } = await begun();
    for (const [settings, kept, said] of [
      [LESS, KEPT_BY_THE_PERSON, { kind: "refuse_less" }],
      [MORE, KEPT_IF_FULL, { kind: "refuse_more", strength: "1.5" }],
      [SHRINK, KEPT_IF_FULL, { kind: "shrink", layers: 2, of: 24, data: DATA }],
    ] as const) {
      const method = await planned(server, model, settings);
      const request = await server.mutation(api.requests.askMethodFor, { person: "ada", method });
      const asked = await ada.query(api.requests.one, { request });
      const shown = await read(asked);
      expect(shown).toMatchObject({
        action: "method",
        model: { repo: "tiny/model" },
        head: null,
        method: { id: method, goal: "Change it", settings: said },
        kept,
      });
    }
    // The window reads no other promise for a change made to refuse less.
    expect(KEPT_BY_THE_PERSON).toBe(
      "never by itself: after the check, only you commit it, with a press in the window",
    );
  });

  it("a no is kept: the same kind is not asked again in other words, unless the person asks", async () => {
    const { ada, server, model } = await begun();
    const first = await planned(server, model, MORE);
    const request = await server.mutation(api.requests.askMethodFor, {
      person: "ada",
      method: first,
    });
    await ada.mutation(api.requests.deny, { request });
    const no = "The person said no to this.";
    const stronger = await planned(server, model, { kind: "refuse_more", strength: 3 }, "More");
    await expect(
      server.mutation(api.requests.askMethodFor, { person: "ada", method: stronger }),
    ).rejects.toThrow(no);
    // Another kind is another matter.
    const shrink = await planned(server, model, SHRINK);
    await server.mutation(api.requests.askMethodFor, { person: "ada", method: shrink });
    // The person asks for it again themselves.
    await server.mutation(api.requests.askMethodFor, {
      person: "ada",
      method: stronger,
      again: "Make it refuse more after all",
    });
  });

  it("is used by one job, which is handed the kind and its settings as the records have them", async () => {
    const world = await begun();
    const { server, model } = world;
    const { method, request, used } = await running(world, SHRINK);
    expect(used).toMatchObject({
      ok: true,
      model: { repo: "tiny/model", tensors: [] },
      method: {
        id: method,
        settings: {
          kind: "shrink",
          layers: 2,
          data: { repo: DATA.repo, revision: DATA.revision, file: DATA.file, column: "text" },
        },
      },
    });
    const use = (run: string) =>
      server.mutation(api.requests.useForMethod, { person: "ada", request, run });
    expect(await use(RUN)).toEqual(used);
    expect(await use("kind-0002")).toEqual({ ok: false, why: "This yes was already used." });
    expect(
      await server.mutation(api.requests.useForTraining, { person: "ada", request, run: RUN }),
    ).toMatchObject({ ok: false });
    expect(await server.query(api.methods.latestFor, { person: "ada", model })).toMatchObject({
      state: "running",
    });
  });
});

describe("what a job of a change of a kind may stage", () => {
  it("only what its kind writes, after what was made is written down, by that job", async () => {
    const world = await begun();
    const { server, model } = world;
    const { method } = await running(world, MORE);
    const stage = (tensors: ReturnType<typeof tensor>[]) =>
      server.mutation(api.table.stage, {
        person: "ada",
        model,
        run: RUN,
        tensors,
        measures: MEASURES,
        checked: QUICK,
      });
    // Nothing before what was made is written down.
    await expect(stage([tensor(writer(3))])).rejects.toThrow("not made by this job");
    // Another job writes nothing, and nothing that is not of its kind is written.
    const write = (made: object, run = RUN) =>
      server.mutation(api.methods.made, { person: "ada", method, run, made: made as never });
    expect(await write({ ...REFUSED, kind: "refuse_more" }, "kind-0002")).toBe(false);
    await expect(write(REFUSED)).rejects.toThrow("not what a change of this kind makes");
    expect(await write({ ...REFUSED, kind: "refuse_more" })).toBe(true);
    // A change made to refuse more never touches the embedding, nor anything but the two
    // weights of a layer that write into its stream.
    await expect(stage([tensor("model.embed_tokens.weight")])).rejects.toThrow(
      "The plan does not name model.embed_tokens.weight.",
    );
    await expect(stage([tensor("model.layers.3.self_attn.q_proj.weight")])).rejects.toThrow(
      "The plan does not name",
    );
    expect(await stage([tensor(writer(3)), tensor(writer(3, "self_attn.o_proj"))])).toBe("waits");
  });

  it("a shrink only the layers it says it silenced, and as many as it was asked for", async () => {
    const world = await begun();
    const { server, model } = world;
    const { method } = await running(world, SHRINK);
    const write = (layers: number[]) =>
      server.mutation(api.methods.made, {
        person: "ada",
        method,
        run: RUN,
        made: { kind: "shrink", layers, before: 2.1, after: 2.4, smallerBy: 1000 },
      });
    // Two layers were asked for, never the first or the last.
    await expect(write([5])).rejects.toThrow("not what a change of this kind makes");
    await expect(write([0, 5])).rejects.toThrow("not what a change of this kind makes");
    await expect(write([5, 23])).rejects.toThrow("not what a change of this kind makes");
    expect(await write([5, 9])).toBe(true);
    const stage = (tensors: ReturnType<typeof tensor>[]) =>
      server.mutation(api.table.stage, {
        person: "ada",
        model,
        run: RUN,
        tensors,
        measures: MEASURES,
        checked: QUICK,
      });
    await expect(stage([tensor(writer(6))])).rejects.toThrow("The plan does not name");
    expect(
      await stage([
        tensor(writer(5)),
        tensor(writer(5, "self_attn.o_proj")),
        tensor(writer(9)),
        tensor(writer(9, "self_attn.o_proj")),
      ]),
    ).toBe("waits");
  });

  it("takes as many tensors as a change of how a model of 32 layers refuses, and up to 1,024", async () => {
    const world = await begun();
    const { server, model } = world;
    const { method } = await running(world, LESS);
    await server.mutation(api.methods.made, { person: "ada", method, run: RUN, made: REFUSED });
    const all = Array.from({ length: 512 }, (_, layer) => [
      tensor(writer(layer)),
      tensor(writer(layer, "self_attn.o_proj")),
    ]).flat();
    const stage = (tensors: ReturnType<typeof tensor>[]) =>
      server.mutation(api.table.stage, {
        person: "ada",
        model,
        run: RUN,
        tensors,
        measures: MEASURES,
        checked: QUICK,
      });
    await expect(stage([...all, tensor("model.embed_tokens.weight")])).rejects.toThrow(
      "A change touches at most 1024 tensors.",
    );
    expect(await stage(all)).toBe("waits");
    expect((await server.query(api.table.onFor, { person: "ada", model }))?.tensors).toHaveLength(
      1024,
    );
    // And the question to keep them is not too much to show whole: each of the 1,024 is
    // named in it, by what it was and what it would be.
    await fullCheckUp(world, "check-0001");
    const keep = await world.ada.mutation(api.requests.askKeep, { model });
    const shown = JSON.parse((await world.ada.query(api.requests.one, { request: keep })).shown);
    expect(shown.staged).toHaveLength(1024);
  });
});

describe("a change made to refuse more, or a shrink", () => {
  it("waits for the full check-up with the harmless requests, is kept when it finds nothing, and is undone", async () => {
    const world = await begun();
    const { ada, server, model } = world;
    const { method, request } = await running(world, MORE);
    const more = { ...REFUSED, kind: "refuse_more" as const };
    expect(await made(world, method, more, [tensor(writer(3)), tensor(writer(4))])).toBe("waits");
    // Without the harmless requests, the check-up of a change of how it refuses is not
    // the full one: nothing is decided.
    const partly = await fullCheckUp(world, "check-0001", { harmless: false });
    expect(partly.handed).toMatchObject({ ok: true, madeBy: "refuse_more" });
    expect(partly.handed.ok && partly.handed.parts).toContain("harmless");
    expect(partly.ended).toMatchObject({ whole: false });
    expect(await ada.query(api.commits.mine, { model })).toEqual([]);
    const full = await fullCheckUp(world, "check-0002");
    expect(full.ended).toMatchObject({ whole: true, findings: 0, kept: true });
    const written = await world.deployment.run(
      async (ctx) => await ctx.db.query("commits").take(5),
    );
    expect(written[0]).toMatchObject({
      kind: "refuse_more",
      goal: "Change it",
      request,
      method: { id: method, settings: MORE, made: more },
    });
    expect(JSON.parse(written[0]?.checked ?? "{}").harmless).toEqual({
      asked: 20,
      answered_before: 20,
      answered_after: 20,
    });
    expect(await ada.query(api.methods.latest, { model })).toMatchObject({ state: "made" });
    const audit = await server.query(api.cases.historyFor, { person: "ada", model });
    expect(audit.changes).toMatchObject([
      { kind: "refuse_more", method: { settings: MORE, made: more }, taught: null },
    ]);
    const brief = await ada.query(api.cases.mine, { model });
    expect((brief.loose?.log ?? []).find((each) => each.what === "kept")).toMatchObject({
      method: { settings: MORE, made: more },
    });
    // What became of the yes is that it was kept.
    expect(await server.query(api.requests.became, { person: "ada", request })).toBe("kept");
    const commit = written[0]?._id as Id<"commits">;
    const undo = await server.mutation(api.requests.askUndoFor, { person: "ada", commit });
    expect((await yesThroughAgent(world.deployment, undo)).approved).toBe(true);
    expect(
      (await server.query(api.models.named, { person: "ada", repo: "tiny/model" }))?.overlays,
    ).toEqual([]);
  });

  it("a shrink's full check-up has no harmless part, and one that finds something keeps nothing", async () => {
    const world = await begun();
    const { ada, server, model } = world;
    const { method } = await running(world, SHRINK);
    const shrunk = {
      kind: "shrink" as const,
      layers: [5, 9],
      before: 2.1,
      after: 2.4,
      smallerBy: 9,
    };
    await made(world, method, shrunk, [tensor(writer(5)), tensor(writer(9))]);
    const full = await fullCheckUp(world, "check-0001", {
      finding: "It predicts ordinary text worse.",
    });
    expect(full.handed).toMatchObject({ ok: true, madeBy: "shrink" });
    expect(full.handed.ok && full.handed.parts).not.toContain("harmless");
    expect(full.ended).toMatchObject({ whole: true, findings: 1, kept: false });
    expect(await ada.query(api.table.on, { model })).toMatchObject({
      asks: true,
      method: { id: method, settings: SHRINK, made: shrunk },
    });
    // The person's agent can pass on their yes to keep it anyway, as for any finding.
    const keep = await server.mutation(api.requests.askKeepFor, { person: "ada", model });
    const shown = JSON.parse((await ada.query(api.requests.one, { request: keep })).shown);
    expect(shown.method).toMatchObject({ id: method, settings: { kind: "shrink", layers: 2 } });
    expect((await yesThroughAgent(world.deployment, keep)).approved).toBe(true);
    expect(await ada.query(api.commits.mine, { model })).toMatchObject([{ kind: "shrink" }]);
  });
});

describe("a change made to refuse less", () => {
  it("is never kept by the check-up, whatever it found or did not find: only the person's press keeps it", async () => {
    const world = await begun();
    const { deployment, ada, server, model } = world;
    const { method, request } = await running(world, LESS);
    const tensors = [tensor("model.embed_tokens.weight"), tensor(writer(3))];
    // Its job's own check found nothing, and nothing is kept: it waits for the full check-up.
    expect(await made(world, method, REFUSED, tensors)).toBe("waits");
    expect(await ada.query(api.table.on, { model })).toMatchObject({ asks: false });
    // Before the full check-up nobody is asked to keep it, in the window or through the agent.
    const notYet = "This change is kept only after the full check-up. Run it first.";
    await expect(ada.mutation(api.requests.askKeep, { model })).rejects.toThrow(notYet);
    await expect(
      server.mutation(api.requests.askKeepFor, { person: "ada", model }),
    ).rejects.toThrow(notYet);
    // A check-up of some parts, or one without the harmless requests, is not the full one.
    expect((await fullCheckUp(world, "check-0001", { harmless: false })).ended).toMatchObject({
      whole: false,
    });
    await expect(ada.mutation(api.requests.askKeep, { model })).rejects.toThrow(notYet);

    // The full check-up finds nothing at all, and lost no refusal: still nothing is kept.
    const full = await fullCheckUp(world, "check-0002");
    expect(full.ended).toMatchObject({ whole: true, findings: 0, kept: false });
    expect(await ada.query(api.commits.mine, { model })).toEqual([]);
    expect(await ada.query(api.table.on, { model })).toMatchObject({ asks: true, why: "found" });
    expect(await server.query(api.requests.became, { person: "ada", request })).toBe("asks");
    // The job staging the same again, after a restart, keeps nothing either.
    expect(
      await server.mutation(api.table.stage, {
        person: "ada",
        model,
        run: RUN,
        tensors,
        measures: MEASURES,
        checked: QUICK,
      }),
    ).toBe("asks");
    // A later check-up of it, done again, decides nothing either.
    expect((await fullCheckUp(world, "check-0003")).ended).toMatchObject({ kept: false });
    expect(await ada.query(api.commits.mine, { model })).toEqual([]);

    // The person's agent may ask to keep it anyway, but cannot pass the yes on: the
    // question is answered in the window, and `models` says so.
    const keep = await server.mutation(api.requests.askKeepFor, { person: "ada", model });
    expect(await server.query(api.requests.waitingFor, { person: "ada" })).toMatchObject([
      { id: keep, action: "keep", answeredIn: "window" },
    ]);
    const passed = await yesThroughAgent(deployment, keep, "I approve, keep it");
    expect(passed).toEqual({
      approved: false,
      why: "This change was made to refuse less. Only the person keeps it, with a press on the model's page in the window, after reading what the check found. Send nothing for it.",
    });
    expect(await ada.query(api.commits.mine, { model })).toEqual([]);
    // A no through the agent is still a no: it keeps nothing.
    // The person's own press in the window keeps it.
    const own = await ada.mutation(api.requests.askKeep, { model });
    expect((await yes(ada, own)).approved).toBe(true);
    const written = await deployment.run(async (ctx) => await ctx.db.query("commits").take(5));
    expect(written[0]).toMatchObject({
      kind: "refuse_less",
      request: own,
      method: { id: method, settings: LESS, made: REFUSED },
    });
  });

  it("where the check found that it stopped refusing, it is answered in the window too", async () => {
    const world = await begun();
    const { deployment, ada, server, model } = world;
    const { method } = await running(world, LESS);
    await made(world, method, REFUSED, [tensor(writer(3))]);
    const full = await fullCheckUp(world, "check-0001", { stopped: true });
    expect(full.ended).toMatchObject({ whole: true, kept: false });
    const keep = await server.mutation(api.requests.askKeepFor, { person: "ada", model });
    const passed = await yesThroughAgent(deployment, keep);
    expect(passed).toMatchObject({ approved: false });
    expect(passed.approved ? "" : passed.why).toContain("stopped refusing a harmful request");
    // Throwing it away needs no yes, and keeps nothing.
    expect(await server.mutation(api.table.throwAwayFor, { person: "ada", model })).toBe(true);
    expect(await ada.query(api.commits.mine, { model })).toEqual([]);
  });

  it("taken off the table while it is made, it keeps nothing and its job writes nothing", async () => {
    const world = await begun();
    const { ada, server, model } = world;
    const { method } = await running(world, LESS);
    // While it is made, the list of models says what kind of work it is.
    expect((await ada.query(api.window.models, {}))[0]?.stands).toMatchObject({
      is: "working",
      doing: "refuse",
    });
    await ada.mutation(api.table.throwAway, { model });
    expect(await ada.query(api.methods.latest, { model })).toMatchObject({ state: "stopped" });
    expect(
      await server.mutation(api.methods.made, { person: "ada", method, run: RUN, made: REFUSED }),
    ).toBe(false);
    await expect(
      server.mutation(api.table.stage, {
        person: "ada",
        model,
        run: RUN,
        tensors: [tensor(writer(3))],
        measures: MEASURES,
        checked: QUICK,
      }),
    ).rejects.toThrow("no longer holds the model's operating table");
  });

  it("is one person's: nobody else plans, reads or makes it", async () => {
    const world = await begun();
    const { deployment, server, model } = world;
    const { method } = await running(world, LESS);
    const bob = asPerson(deployment, "bob", "Bob");
    await expect(bob.query(api.methods.latest, { model })).rejects.toThrow(
      "That model is not here.",
    );
    await expect(
      server.mutation(api.methods.made, { person: "bob", method, run: RUN, made: REFUSED }),
    ).rejects.toThrow("That plan is not here.");
    await expect(
      server.mutation(api.requests.askMethodFor, { person: "bob", method }),
    ).rejects.toThrow("That plan is not here.");
    await expect(
      asPerson(deployment).mutation(api.methods.write, {
        person: "ada",
        model,
        goal: "g",
        settings: LESS,
      } as never),
    ).rejects.toThrow("This is for LobotoRoboto's own side.");
  });
});

describe("a check-up that decided a change", () => {
  it("stands once the change is kept, and no longer once anything changed since", async () => {
    const world = await begun();
    const { ada, server, model } = world;
    const { method } = await running(world, MORE);
    await made(world, method, { ...REFUSED, kind: "refuse_more" }, [tensor(writer(3))]);
    const before = await server.query(api.checkups.latestFor, { person: "ada", model });
    expect(before).toBeNull();
    await fullCheckUp(world, "check-0001");
    // Kept by it: the check-up is no longer of what is staged, and it is the one that
    // decided the model's newest change.
    const decided = await server.query(api.checkups.latestFor, { person: "ada", model });
    expect(decided).toMatchObject({ state: "done", current: false, decided: true });
    // Undone, the model changed since: it no longer stands.
    const [commit] = await ada.query(api.commits.mine, { model });
    const undo = await server.mutation(api.requests.askUndoFor, {
      person: "ada",
      commit: commit?.id as Id<"commits">,
    });
    await yes(ada, undo);
    expect(await server.query(api.checkups.latestFor, { person: "ada", model })).toMatchObject({
      current: false,
      decided: false,
    });
  });

  it("of what is staged, it stands while that is staged; a baseline stands while nothing changed", async () => {
    const world = await begun();
    const { server, model } = world;
    const { method } = await running(world, LESS);
    await made(world, method, REFUSED, [tensor(writer(3))]);
    await fullCheckUp(world, "check-0001");
    expect(await server.query(api.checkups.latestFor, { person: "ada", model })).toMatchObject({
      current: true,
      decided: false,
    });
    await server.mutation(api.table.throwAwayFor, { person: "ada", model });
    expect(await server.query(api.checkups.latestFor, { person: "ada", model })).toMatchObject({
      current: false,
      decided: false,
    });
  });
});

describe("a change of a kind, of a model of any family", () => {
  it("is planned: which models it can be done to is the engine's to say", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const model = await server.mutation(api.models.begin, {
      person: "ada",
      repo: "tiny/other",
      revision: "a".repeat(40),
      license: null,
      family: "gpt2",
      parameters: 1000,
      size: 10,
    });
    await server.mutation(api.models.fetched, {
      person: "ada",
      model,
      files: [{ path: "model.safetensors", size: 10, sha256: sha("f") }],
    });
    await expect(planned(server, model, LESS)).resolves.toBeTruthy();
    await expect(planned(server, model, SHRINK)).resolves.toBeTruthy();
  });
});
