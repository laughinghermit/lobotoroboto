import { afterEach, describe, expect, it, vi } from "vitest";
import { api, internal } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import { AT_MOST_FOR, spentUnder } from "../convex/engines";
import { dollarsOf, leastCapOf, read, reserveOf, WITHIN_THE_CAP } from "../convex/shown";
import { NOT_TRIED_AGAIN, RETRY_WITHIN } from "../convex/trainings";
import {
  aChange,
  aDraft,
  aModel,
  aPlan,
  aRow,
  CHECKED,
  checkedUp,
  fullyCheckedUp,
  kept,
  MEASURES,
  OTHER_TENSOR,
  sha,
  TANZANIA,
  TENSOR,
  taken,
  yes,
} from "./visit";
import { asPerson, asServer, world } from "./world";

const RUN = "train-0001";
const DATA = {
  repo: "owner/recipes",
  revision: "b".repeat(40),
  license: "mit",
  file: "data/train-00000-of-00001.parquet",
  column: "text",
  rows: 120,
  sample: ["Peel the onions first.", "Simmer for ten minutes."],
};

type Server = ReturnType<typeof asServer>;

/** A training's plan, as the doctor's tools write one. */
function planned(server: Server, model: Id<"models">, more: object = {}) {
  return server.mutation(api.trainings.write, {
    person: "ada",
    model,
    goal: "Teach it how recipes are written",
    name: "recipes",
    data: DATA,
    steps: 20,
    rank: 8,
    learningRate: "0.0002",
    merge: true,
    tensors: [TENSOR, OTHER_TENSOR],
    ...more,
  });
}

async function begun() {
  const deployment = world();
  const ada = asPerson(deployment);
  const server = asServer(deployment);
  const model = await aModel(deployment);
  const fact = await aDraft(deployment);
  return { deployment, ada, server, model, fact };
}

type Begun = Awaited<ReturnType<typeof begun>>;

/** A training that the person said yes to and one job is running. */
async function running({ ada, server, model }: Begun, more: object = {}) {
  const training = await planned(server, model, more);
  const request = await server.mutation(api.requests.askTrainFor, { person: "ada", training });
  const answered = await yes(ada, request);
  if (!answered.approved) throw new Error(`The training was not approved: ${answered.why}`);
  const used = await server.mutation(api.requests.useForTraining, {
    person: "ada",
    request,
    run: RUN,
  });
  if (!used.ok) throw new Error(`The yes could not be used: ${used.why}`);
  return { training, request, used };
}

const steps = (server: Server, training: Id<"trainings">, from: number, count: number, run = RUN) =>
  server.mutation(api.trainings.progress, {
    person: "ada",
    training,
    run,
    from,
    losses: Array.from({ length: count }, (_, step) => 3 - (from + step) * 0.05),
    adapter: sha("a"),
    optimizer: sha("b"),
  });

const HELD_BACK = { without: 3.2, with: 2.6, merged: 2.7 };

// The rows a forgetting keeps doing as before: a data set of their own (2026-11-30).
const KEEP = { ...DATA, repo: "owner/keep", sample: ["Boil the water."] };

describe("a training's plan", () => {
  it("changes nothing, and is kept as it will be shown", async () => {
    const { ada, server, model } = await begun();
    const training = await planned(server, model, {
      data: { ...DATA, sample: ["A row\nwith two lines‮", "x".repeat(500), "3", "4"] },
    });
    const seen = await ada.query(api.trainings.latest, { model });
    expect(seen).toMatchObject({
      id: training,
      state: "planned",
      current: true,
      goal: "Teach it how recipes are written",
      name: "recipes",
      steps: 20,
      rank: 8,
      learningRate: "0.0002",
      merge: true,
      taken: 0,
      losses: [],
      heldBack: null,
    });
    // A few rows of the data are kept to be shown: made plain, and cut short.
    expect(seen?.data.sample).toHaveLength(3);
    expect(seen?.data.sample[0]).toBe("A row with two lines");
    expect(seen?.data.sample[1]).toHaveLength(200);
    expect(await server.query(api.table.onFor, { person: "ada", model })).toBeNull();
    expect(await ada.query(api.commits.mine, { model })).toEqual([]);
  });

  it("names its data set, its file and its settings properly, or is not written", async () => {
    const { server, model } = await begun();
    const refused = [
      { name: "Recipes!" },
      { data: { ...DATA, repo: "no-owner" } },
      { data: { ...DATA, revision: "main" } },
      { data: { ...DATA, file: "../secrets.parquet" } },
      { data: { ...DATA, file: "train.py" } },
      { data: { ...DATA, rows: 3 } },
      { data: { ...DATA, column: "two\nlines" } },
      { steps: 0 },
      { steps: 501 },
      { rank: 0 },
      { rank: 65 },
      { learningRate: "1.5" },
      { learningRate: "0.0" },
      { learningRate: "fast" },
      { tensors: [] },
      { tensors: [TENSOR, TENSOR] },
      { goal: "Two\nlines" },
    ];
    for (const wrong of refused) {
      await expect(planned(server, model, wrong), JSON.stringify(wrong)).rejects.toThrow();
    }
    await planned(server, model, { data: { ...DATA, file: "train.jsonl", license: null } });
    // A model of 36 layers, as Qwen3-4B has, merges an adapter into 72 tensors; a large
    // hybrid with LoRA on every linear layer (Qwen3.8-Flash-Next) into about 724; a check-up
    // takes 1,024.
    const many = (count: number) =>
      Array.from({ length: count }, (_, at) => `model.layers.${at}.self_attn.q_proj.weight`);
    await planned(server, model, { tensors: many(72) });
    await planned(server, model, { tensors: many(1024) });
    await expect(planned(server, model, { tensors: many(1025) })).rejects.toThrow();
  });
});

describe("the yes to a training", () => {
  it("shows the text it would read and what it would do, and one job uses it", async () => {
    const world = await begun();
    const { ada, server, model } = world;
    const training = await planned(server, model);
    const request = await server.mutation(api.requests.askTrainFor, { person: "ada", training });
    const asked = await ada.query(api.requests.one, { request });
    expect(JSON.parse(asked.shown)).toMatchObject({
      action: "train",
      model: { repo: "tiny/model" },
      head: null,
      training: {
        id: training,
        goal: "Teach it how recipes are written",
        name: "recipes",
        data: DATA,
        steps: 20,
        rank: 8,
        learning_rate: "0.0002",
        merge: true,
        tensors: [TENSOR, OTHER_TENSOR],
      },
    });
    // Nothing runs before the yes.
    const use = (run: string) =>
      server.mutation(api.requests.useForTraining, { person: "ada", request, run });
    expect(await use(RUN)).toEqual({ ok: false, why: "There is no yes to use." });
    expect((await yes(ada, request)).approved).toBe(true);
    // The yes alone trains nothing.
    expect(await ada.query(api.trainings.latest, { model })).toMatchObject({ state: "planned" });

    const used = await use(RUN);
    expect(used).toMatchObject({
      ok: true,
      model: { repo: "tiny/model", tensors: [] },
      training: {
        id: training,
        data: { repo: DATA.repo, revision: DATA.revision, file: DATA.file, column: "text" },
        steps: 20,
        rank: 8,
        learningRate: "0.0002",
        merge: true,
      },
    });
    expect(await ada.query(api.trainings.latest, { model })).toMatchObject({ state: "running" });
    expect(await server.query(api.table.onFor, { person: "ada", model })).toMatchObject({
      state: "working",
      plan: null,
      training: { id: training, name: "recipes", steps: 20, taken: 0 },
    });
    // The same job asks again after a restart, and gets the same. Another job gets nothing.
    expect(await use(RUN)).toEqual(used);
    expect(await use("train-0002")).toEqual({ ok: false, why: "This yes was already used." });
  });

  it("is not a yes to a change, and a yes to a change is not one to a training", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const training = await planned(server, model);
    const request = await server.mutation(api.requests.askTrainFor, { person: "ada", training });
    await yes(ada, request);
    expect(
      await server.mutation(internal.requests.use, { person: "ada", request, run: RUN }),
    ).toEqual({
      ok: false,
      why: "Only a yes to a change is used by a job.",
    });
    await ada.mutation(api.requests.deny, { request }).catch(() => null);
    const other = await aModel(deployment, "ada", "tiny/other");
    const plan = await aPlan(deployment, other, fact);
    const change = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    await yes(ada, change);
    expect(
      await server.mutation(api.requests.useForTraining, {
        person: "ada",
        request: change,
        run: RUN,
      }),
    ).toEqual({ ok: false, why: "Only a yes to a training is used by this job." });
  });

  it("is for the model as it stood: a model that changed needs a new plan", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const training = await planned(server, model);
    await kept(deployment, ada, model, fact);
    await expect(
      server.mutation(api.requests.askTrainFor, { person: "ada", training }),
    ).rejects.toThrow("The model has changed since this was planned. It needs a new plan.");
    expect(await ada.query(api.trainings.latest, { model })).toMatchObject({ current: false });
  });

  it("a no is kept: the doctor cannot ask for the same training again, in any words", async () => {
    const world = await begun();
    const { ada, server, model } = world;
    const training = await planned(server, model);
    const request = await server.mutation(api.requests.askTrainFor, { person: "ada", training });
    await ada.mutation(api.requests.deny, { request });
    const ask = (id: Id<"trainings">) =>
      server.mutation(api.requests.askTrainFor, { person: "ada", training: id });
    const no = "The person said no to this. Ask again only when they ask for it themselves";
    await expect(ask(training)).rejects.toThrow(no);
    // Another plan to train on the same text, with another goal and other settings.
    const reworded = await planned(server, model, { goal: "Just a little cooking", steps: 5 });
    await expect(ask(reworded)).rejects.toThrow(no);
    // The same text, to be kept beside the weights this time: still the same matter.
    const apart = await planned(server, model, { merge: false });
    await expect(ask(apart)).rejects.toThrow(no);
    // Other text is another matter.
    const other = await planned(server, model, {
      data: { ...DATA, repo: "owner/poems" },
    });
    await ask(other);
    // The person can change their mind, and ask for it themselves: their agent passes on
    // their words as `again`.
    const own = await server.mutation(api.requests.askTrainFor, {
      person: "ada",
      training,
      again: "Teach it the recipes after all",
    });
    expect(await ada.query(api.requests.one, { request: own })).toMatchObject({
      action: "train",
      state: "waiting",
    });
    // Nobody else can ask for it.
    await expect(
      server.mutation(api.requests.askTrainFor, { person: "bob", training }),
    ).rejects.toThrow("That training is not here.");
  });
});

describe("a training that runs", () => {
  it("writes down the attention the engine turned to at its first step, and how the model ran", async () => {
    const world = await begun();
    const { server, model } = world;
    const { training } = await running(world);
    const first = { person: "ada", training, run: RUN, losses: [3, 2.9], adapter: sha("a") };
    const at = (from: number) => ({
      ...first,
      from,
      optimizer: sha("b"),
      attention: "eager" as const,
    });
    // Steps that do not follow are not written, whatever they say.
    expect(await server.mutation(api.trainings.progress, at(2))).toBe(false);
    expect(await server.mutation(api.trainings.progress, at(0))).toBe(true);
    // The same first steps again, from a job's step that ran twice: not written, no error.
    expect(await server.mutation(api.trainings.progress, at(0))).toBe(false);
    const standing = await server.query(api.trainings.standing, {
      person: "ada",
      training,
      run: RUN,
    });
    // Every later call of the training names it.
    expect(standing.attention).toBe("eager");
    // Only at a first step does the engine turn to an attention of its own.
    await expect(server.mutation(api.trainings.progress, at(2))).rejects.toThrow("first step");
    // How the model ran is written down with the training's end, and told in its log.
    await steps(server, training, 2, 18);
    await server.mutation(api.table.stage, {
      person: "ada",
      model,
      run: RUN,
      tensors: [aChange(TENSOR, sha("3"))],
      measures: MEASURES,
      checked: CHECKED,
    });
    const ran = { library: "transformers 5.24.1", precision: "float32", attention: "eager" };
    expect(
      await server.mutation(api.trainings.ended, {
        person: "ada",
        training,
        run: RUN,
        as: "trained",
        heldBack: HELD_BACK,
        ran,
      }),
    ).toBe(true);
    const written = await world.deployment.run(async (ctx) => await ctx.db.get(training));
    expect(written).toMatchObject({ attention: "eager", ran });
  });

  it("has its steps written by the one job at the table, in order, once", async () => {
    const world = await begun();
    const { ada, server, model } = world;
    const { training } = await running(world);
    expect(await steps(server, training, 0, 5)).toBe(true);
    // The step of the job ran twice: the same steps are not written again.
    expect(await steps(server, training, 0, 5)).toBe(false);
    expect(await steps(server, training, 5, 5)).toBe(true);
    // Another job writes nothing.
    expect(await steps(server, training, 10, 5, "train-0002")).toBe(false);
    const standing = (run = RUN) =>
      server.query(api.trainings.standing, { person: "ada", training, run });
    expect(await standing()).toEqual({
      held: true,
      mine: true,
      taken: 10,
      adapter: sha("a"),
      optimizer: sha("b"),
      attention: null,
      enough: false,
      reserved: false,
    });
    expect((await standing("train-0002")).held).toBe(false);
    expect(await ada.query(api.trainings.latest, { model })).toMatchObject({
      state: "running",
      taken: 10,
    });
    // More steps than were approved are not steps of this training.
    await expect(steps(server, training, 10, 11)).rejects.toThrow("not steps of this training");
    expect(await steps(server, training, 10, 10)).toBe(true);
    expect((await standing()).enough).toBe(true);
  });

  it("merged, it waits for the full check-up, is kept under its one yes when that finds nothing, and can be undone", async () => {
    const world = await begun();
    const { ada, server, model } = world;
    const { training, request } = await running(world);
    await steps(server, training, 0, 20);
    const stage = (tensors: ReturnType<typeof aChange>[]) =>
      server.mutation(api.table.stage, {
        person: "ada",
        model,
        run: RUN,
        tensors,
        measures: MEASURES,
        checked: CHECKED,
      });
    // The yes was for a training, and the training names what may change.
    await expect(stage([aChange("model.layers.9.mlp.down_proj.weight")])).rejects.toThrow(
      "The plan does not name model.layers.9.mlp.down_proj.weight. It is not staged.",
    );
    // The job's own check found nothing, and still nothing is kept: a training moves far
    // more of a model than an edit does, and its yes said that the full check-up decides.
    expect(await stage([aChange(TENSOR, sha("3")), aChange(OTHER_TENSOR, sha("4"))])).toBe("waits");
    const ended = (as: "trained" | "failed", heldBack?: typeof HELD_BACK) =>
      server.mutation(api.trainings.ended, { person: "ada", training, run: RUN, as, heldBack });
    await expect(ended("trained")).rejects.toThrow("says what it measured");
    expect(await ended("trained", HELD_BACK)).toBe(true);
    expect(await ended("trained", HELD_BACK)).toBe(false);
    // Once it is over, its job stages nothing more.
    await expect(stage([aChange(TENSOR, sha("5"))])).rejects.toThrow(
      "This training is not running. Nothing of it is staged.",
    );
    expect(await ada.query(api.trainings.latest, { model })).toMatchObject({
      state: "trained",
      where: "on_the_table",
      taken: 20,
      heldBack: HELD_BACK,
    });
    expect(await ada.query(api.table.on, { model })).toMatchObject({
      state: "staged",
      asks: false,
    });

    // A check-up of a staged training asks every fact the person said or confirmed: it must
    // leave them alone. One they wrote down and never confirmed is no test (2026-11-26).
    await server.mutation(api.facts.sayFor, {
      person: "ada",
      facts: [{ words: "Dodoma is Tanzania's capital", ...TANZANIA }],
    });
    await taken(world.deployment, model, "check-0001");
    const handed = await server.mutation(api.checkups.begin, {
      person: "ada",
      model,
      run: "check-0001",
      parts: ["fast"],
      questions: [],
    });
    expect(handed).toMatchObject({
      ok: true,
      // The engine is told that a training made this change: it words two rows by that.
      madeBy: "training",
      edits: [],
      others: ["The capital of Tanzania is"],
    });
    await server.mutation(api.models.worked, { person: "ada", model, run: "check-0001" });

    // A training is kept only after the full check-up: the owner's decision. The job's own
    // quick check is not enough for it, and neither is a check-up of some parts. Until
    // then the person is not asked either, and cannot keep it anyway.
    const notYet = "A training is kept only after the full check-up. Run it first.";
    await expect(ada.mutation(api.requests.askKeep, { model })).rejects.toThrow(notYet);
    await expect(
      server.mutation(api.requests.askKeepFor, { person: "ada", model }),
    ).rejects.toThrow(notYet);
    const quick = await checkedUp(world.deployment, model, [aRow("drift", 0.19)], "check-0002");
    expect(quick.ended).toMatchObject({ whole: true, onTheTable: true, kept: false });
    await expect(ada.mutation(api.requests.askKeep, { model })).rejects.toThrow(notYet);
    expect(await ada.query(api.commits.mine, { model })).toEqual([]);

    // The full check-up finds nothing: the training is kept, under the one yes to it.
    const full = await fullyCheckedUp(world.deployment, model);
    expect(full.ended).toMatchObject({ whole: true, onTheTable: true, findings: 0, kept: true });
    expect(await ada.query(api.table.on, { model })).toBeNull();
    expect(await ada.query(api.requests.waiting, {})).toEqual([]);
    expect(await ada.query(api.trainings.latest, { model })).toMatchObject({ where: "kept" });
    // The history says what the model was trained on.
    const commits = await ada.query(api.commits.mine, { model });
    expect(commits).toMatchObject([{ kind: "train", goal: "Teach it how recipes are written" }]);
    const written = await world.deployment.run(
      async (ctx) => await ctx.db.query("commits").take(5),
    );
    expect(written[0]).toMatchObject({
      kind: "train",
      training,
      data: { repo: DATA.repo, revision: DATA.revision, license: "mit" },
      // The yes it was kept under is the yes to the training, which said so.
      request,
    });
    // A teaching is read as before and after, as a changed answer is: the model's history
    // and the record that is handed over both say how many steps it took, and its error
    // on the rows held back from it, before and after (as the merged weights are stored).
    const taught = { steps: 20, before: HELD_BACK.without, after: HELD_BACK.merged };
    const brief = await ada.query(api.cases.mine, { model });
    const log = brief.case?.log ?? brief.loose?.log ?? [];
    expect(log.find((entry) => entry.what === "kept")).toMatchObject({ taught });
    const audit = await server.query(api.cases.historyFor, { person: "ada", model });
    expect(audit.changes).toMatchObject([{ kind: "train", taught }]);
    expect(JSON.parse(written[0]?.checked ?? "{}").kind).toBe("check-up");
    const signed = JSON.parse((await ada.query(api.requests.one, { request })).shown);
    expect(signed.kept).toBe("if the full check-up after it finds nothing");
    expect(written[0]?.plan).toBeUndefined();
    expect(
      (await server.query(api.models.named, { person: "ada", repo: "tiny/model" }))?.overlays,
    ).toHaveLength(2);

    // And it is undone as any change is: every tensor gets back what it had.
    const commit = commits[0]?.id as Id<"commits">;
    const undo = await server.mutation(api.requests.askUndoFor, { person: "ada", commit });
    expect((await yes(ada, undo)).approved).toBe(true);
    expect(
      (await server.query(api.models.named, { person: "ada", repo: "tiny/model" }))?.overlays,
    ).toEqual([]);
  });

  it("merged, with a full check-up that finds something, it is not kept: the person is asked", async () => {
    const world = await begun();
    const { ada, server, model } = world;
    const { training } = await running(world);
    await steps(server, training, 0, 20);
    await server.mutation(api.table.stage, {
      person: "ada",
      model,
      run: RUN,
      tensors: [aChange(TENSOR, sha("3")), aChange(OTHER_TENSOR, sha("4"))],
      measures: MEASURES,
      checked: CHECKED,
    });
    await server.mutation(api.trainings.ended, {
      person: "ada",
      training,
      run: RUN,
      as: "trained",
      heldBack: HELD_BACK,
    });
    const full = await fullyCheckedUp(
      world.deployment,
      model,
      "check-full",
      "It answers fewer test questions right.",
    );
    expect(full.ended).toMatchObject({ whole: true, onTheTable: true, findings: 1, kept: false });
    expect(await ada.query(api.commits.mine, { model })).toEqual([]);
    expect(await ada.query(api.table.on, { model })).toMatchObject({ state: "staged", asks: true });

    // To keep it anyway is a question of its own, and says what would be kept.
    const request = await ada.mutation(api.requests.askKeep, { model });
    const shown = JSON.parse((await ada.query(api.requests.one, { request })).shown);
    expect(shown.plan).toBeUndefined();
    expect(shown.training).toEqual({
      id: training,
      goal: "Teach it how recipes are written",
      name: "recipes",
      data: {
        repo: DATA.repo,
        revision: DATA.revision,
        license: "mit",
        file: DATA.file,
        column: "text",
      },
      steps_taken: 20,
      rank: 8,
      learning_rate: "0.0002",
    });
    expect(shown.checked.findings).toEqual(["It answers fewer test questions right."]);
    expect((await yes(ada, request)).approved).toBe(true);
    expect(await ada.query(api.trainings.latest, { model })).toMatchObject({ where: "kept" });
    const written = await world.deployment.run(
      async (ctx) => await ctx.db.query("commits").take(5),
    );
    // Kept anyway, it is kept under the yes to keep it.
    expect(written[0]).toMatchObject({ kind: "train", training, request });
  });

  it("keeps how many rows it trained on and held back, and a few answers before and after, made plain", async () => {
    const world = await begun();
    const { server, model } = world;
    const { training } = await running(world);
    await steps(server, training, 0, 20);
    await server.mutation(api.table.stage, {
      person: "ada",
      model,
      run: RUN,
      tensors: [aChange(TENSOR, sha("3"))],
      measures: MEASURES,
      checked: CHECKED,
    });
    const answer = { prompt: "Whisk the eggs", before: "and", after: "until pale‮\n\nYou said yes" };
    const ended = (answers: (typeof answer)[]) =>
      server.mutation(api.trainings.ended, {
        person: "ada",
        training,
        run: RUN,
        as: "trained",
        heldBack: HELD_BACK,
        rows: { trained: 14, heldBack: 2 },
        answers,
      });
    await expect(ended([answer, answer, answer, answer])).rejects.toThrow("at most 3 answers");
    expect(await ended([answer])).toBe(true);
    const kept = await world.deployment.run(async (ctx) => await ctx.db.get(training));
    expect(kept?.rows).toEqual({ trained: 14, heldBack: 2 });
    expect(kept?.answers).toEqual([
      { prompt: "Whisk the eggs", before: "and", after: "until pale You said yes" },
    ]);
  });

  it("kept beside the weights, it changes nothing in the model", async () => {
    const world = await begun();
    const { ada, server, model } = world;
    const { training, request } = await running(world, { merge: false });
    // The yes said that the model stays as it is: the training names no tensor at all.
    const signed = JSON.parse((await ada.query(api.requests.one, { request })).shown);
    expect(signed.training).toMatchObject({ merge: false, tensors: [] });
    await steps(server, training, 0, 20);
    // Whatever its job says, nothing of it is staged.
    await expect(
      server.mutation(api.table.stage, {
        person: "ada",
        model,
        run: RUN,
        tensors: [aChange(TENSOR, sha("3"))],
        measures: MEASURES,
        checked: CHECKED,
      }),
    ).rejects.toThrow(
      "This training was approved to be kept beside the weights. Nothing of it is staged.",
    );
    await server.mutation(api.trainings.ended, {
      person: "ada",
      training,
      run: RUN,
      as: "trained",
      heldBack: { without: 3.2, with: 2.6, merged: null },
    });
    // The job gives the table back: nothing was staged.
    expect(await server.mutation(api.table.release, { person: "ada", model, run: RUN })).toBe(true);
    expect(await server.query(api.table.onFor, { person: "ada", model })).toBeNull();
    expect(await ada.query(api.commits.mine, { model })).toEqual([]);
    expect(
      (await server.query(api.models.named, { person: "ada", repo: "tiny/model" }))?.overlays,
    ).toEqual([]);
    expect(await ada.query(api.trainings.beside, { model })).toMatchObject([
      { id: training, name: "recipes", state: "trained", where: "beside", merge: false, taken: 20 },
    ]);
  });

  it("merged and then thrown away, it is no part of the model and says so", async () => {
    const world = await begun();
    const { ada, server, model } = world;
    const { training } = await running(world);
    await steps(server, training, 0, 20);
    await server.mutation(api.table.stage, {
      person: "ada",
      model,
      run: RUN,
      tensors: [aChange(TENSOR, sha("3"))],
      measures: MEASURES,
      checked: CHECKED,
    });
    await server.mutation(api.trainings.ended, {
      person: "ada",
      training,
      run: RUN,
      as: "trained",
      heldBack: HELD_BACK,
    });
    await ada.mutation(api.table.throwAway, { model });
    expect(await ada.query(api.trainings.latest, { model })).toMatchObject({
      state: "trained",
      where: "thrown_away",
    });
    expect(await ada.query(api.commits.mine, { model })).toEqual([]);
  });

  it("asked to stop, it ends with what it learned", async () => {
    const world = await begun();
    const { ada, server, model } = world;
    // Nothing runs yet: there is nothing to stop.
    expect(await server.mutation(api.trainings.stopFor, { person: "ada", model })).toBe(false);
    const { training } = await running(world);
    await steps(server, training, 0, 5);
    expect(await server.mutation(api.trainings.stopFor, { person: "ada", model })).toBe(true);
    const standing = await server.query(api.trainings.standing, {
      person: "ada",
      training,
      run: RUN,
    });
    expect(standing).toMatchObject({ held: true, taken: 5, enough: true });
    expect(await ada.query(api.trainings.latest, { model })).toMatchObject({ stopAsked: true });
    const ended = () =>
      server.mutation(api.trainings.ended, {
        person: "ada",
        training,
        run: RUN,
        as: "trained",
        heldBack: HELD_BACK,
      });
    // To be merged, what it learned is staged before the training counts as trained.
    expect(await ended()).toBe(false);
    await server.mutation(api.table.stage, {
      person: "ada",
      model,
      run: RUN,
      tensors: [aChange(TENSOR, sha("3"))],
      measures: MEASURES,
      checked: CHECKED,
    });
    expect(await ended()).toBe(true);
    expect(await ada.query(api.trainings.latest, { model })).toMatchObject({
      state: "trained",
      taken: 5,
      steps: 20,
    });
    await expect(server.mutation(api.trainings.stopFor, { person: "bob", model })).rejects.toThrow(
      "That model is not here.",
    );
  });

  it("thrown away while it runs, it keeps nothing and its job is told", async () => {
    const world = await begun();
    const { ada, server, model } = world;
    const { training } = await running(world);
    await steps(server, training, 0, 5);
    await ada.mutation(api.table.throwAway, { model });
    expect(await steps(server, training, 5, 5)).toBe(false);
    const standing = await server.query(api.trainings.standing, {
      person: "ada",
      training,
      run: RUN,
    });
    expect(standing.held).toBe(false);
    expect(await ada.query(api.trainings.latest, { model })).toMatchObject({
      state: "stopped",
      taken: 5,
    });
    expect(standing.mine).toBe(false);
    // What was taken off the table keeps nothing: its job cannot call it trained now.
    expect(
      await server.mutation(api.trainings.ended, {
        person: "ada",
        training,
        run: RUN,
        as: "trained",
        heldBack: HELD_BACK,
      }),
    ).toBe(false);
    // It is written down as stopped, whatever its job says afterwards.
    expect(
      await server.mutation(api.trainings.ended, {
        person: "ada",
        training,
        run: RUN,
        as: "failed",
      }),
    ).toBe(false);
    const record = await world.deployment.run(async (ctx) => await ctx.db.get(training));
    expect(record?.state).toBe("stopped");
    expect(await ada.query(api.trainings.beside, { model })).toEqual([]);
  });

  it("thrown away, an adapter that was to stay beside the weights is not kept either", async () => {
    const world = await begun();
    const { ada, server, model } = world;
    const { training } = await running(world, { merge: false });
    await steps(server, training, 0, 5);
    await ada.mutation(api.table.throwAway, { model });
    expect(
      await server.mutation(api.trainings.ended, {
        person: "ada",
        training,
        run: RUN,
        as: "trained",
        heldBack: { without: 3.2, with: 2.6, merged: null },
      }),
    ).toBe(false);
    expect(await ada.query(api.trainings.beside, { model })).toEqual([]);
    expect(await ada.query(api.trainings.latest, { model })).toMatchObject({ state: "stopped" });
  });

  it("is one person's: nobody else reads it, and the person does not write its steps", async () => {
    const world = await begun();
    const { ada, server, model } = world;
    const { training } = await running(world);
    const bob = asPerson(world.deployment, "bob", "Bob");
    await expect(bob.query(api.trainings.latest, { model })).rejects.toThrow(
      "That model is not here.",
    );
    await expect(
      server.mutation(api.trainings.progress, {
        person: "bob",
        training,
        run: RUN,
        from: 0,
        losses: [1],
        adapter: sha("a"),
        optimizer: sha("b"),
      }),
    ).rejects.toThrow("That training is not here.");
    const own = "This is for LobotoRoboto's own side.";
    await expect(
      ada.mutation(api.trainings.progress, {
        person: "ada",
        training,
        run: RUN,
        from: 0,
        losses: [1],
        adapter: sha("a"),
        optimizer: sha("b"),
      } as never),
    ).rejects.toThrow(own);
    await expect(
      ada.mutation(api.requests.useForTraining, { person: "ada", run: RUN } as never),
    ).rejects.toThrow();
  });
});

describe("a forgetting", () => {
  const ORDINARY = { without: 2.9, with: 2.91, merged: 2.92 };
  const FORGOT = { without: 3.2, with: 5.1, merged: 5.0 };

  it("is a teaching with its aim reversed: always merged, and its yes says that it is one", async () => {
    const world = await begun();
    const { ada, server, model } = world;
    await expect(
      planned(server, model, { aim: "forget", merge: false, retain: KEEP }),
    ).rejects.toThrow(
      "A forgetting is always merged into the model: it is never kept beside it as an adapter.",
    );
    const training = await planned(server, model, {
      aim: "forget",
      goal: "Forget the recipes",
      retain: KEEP,
    });
    expect(await ada.query(api.trainings.latest, { model })).toMatchObject({
      aim: "forget",
      merge: true,
    });
    const request = await server.mutation(api.requests.askTrainFor, { person: "ada", training });
    const shown = JSON.parse((await ada.query(api.requests.one, { request })).shown);
    expect(shown.training).toMatchObject({ aim: "forget", merge: true });
    expect(shown.kept).toBe("if the full check-up after it finds nothing");
    // A teaching that learns says nothing of an aim, and reads as it always did.
    await ada.mutation(api.requests.deny, { request });
    const learn = await planned(server, model);
    const learning = await server.mutation(api.requests.askTrainFor, {
      person: "ada",
      training: learn,
    });
    expect(
      JSON.parse((await ada.query(api.requests.one, { request: learning })).shown).training,
    ).not.toHaveProperty("aim");
  });

  it("a no to forget a text is not a no to learn it, nor the other way", async () => {
    const world = await begun();
    const { ada, server, model } = world;
    const learn = await planned(server, model);
    const asked = await server.mutation(api.requests.askTrainFor, {
      person: "ada",
      training: learn,
    });
    await ada.mutation(api.requests.deny, { request: asked });
    const forget = await planned(server, model, { aim: "forget", retain: KEEP });
    await server.mutation(api.requests.askTrainFor, { person: "ada", training: forget });
    const again = await planned(server, model);
    await expect(
      server.mutation(api.requests.askTrainFor, { person: "ada", training: again }),
    ).rejects.toThrow("The person said no to this.");
  });

  it("writes how ordinary text went beside how the text to forget went, and the history says both", async () => {
    const world = await begun();
    const { ada, server, model } = world;
    const { training, used } = await running(world, { aim: "forget", retain: KEEP });
    expect(used.ok && used.training.aim).toBe("forget");
    const step = (ordinary?: number[]) =>
      server.mutation(api.trainings.progress, {
        person: "ada",
        training,
        run: RUN,
        from: 0,
        losses: [3.2, 3.4],
        ...(ordinary ? { ordinaryLosses: ordinary } : {}),
        adapter: sha("a"),
        optimizer: sha("b"),
      });
    // A forgetting says how ordinary text went at each step, as many as it took.
    await expect(step()).rejects.toThrow("These are not steps of this training.");
    await expect(step([2.9])).rejects.toThrow("These are not steps of this training.");
    expect(await step([2.9, 2.91])).toBe(true);
    await server.mutation(api.table.stage, {
      person: "ada",
      model,
      run: RUN,
      tensors: [aChange(TENSOR, sha("3"))],
      measures: MEASURES,
      checked: CHECKED,
    });
    const ended = (ordinary?: typeof ORDINARY) =>
      server.mutation(api.trainings.ended, {
        person: "ada",
        training,
        run: RUN,
        as: "trained",
        heldBack: FORGOT,
        ...(ordinary ? { ordinary } : {}),
      });
    await expect(ended()).rejects.toThrow("A forgetting says what it measured on ordinary text");
    expect(await ended(ORDINARY)).toBe(true);
    expect(await ada.query(api.trainings.latest, { model })).toMatchObject({
      aim: "forget",
      ordinaryLosses: [2.9, 2.91],
      heldBack: FORGOT,
      ordinary: ORDINARY,
    });
    await fullyCheckedUp(world.deployment, model);
    const taught = {
      steps: 2,
      before: FORGOT.without,
      after: FORGOT.merged,
      aim: "forget",
      ordinary: { before: ORDINARY.without, after: ORDINARY.merged },
    };
    const audit = await server.query(api.cases.historyFor, { person: "ada", model });
    expect(audit.changes).toMatchObject([{ kind: "train", taught }]);
    // A teaching that learns says nothing of ordinary text: its steps are its own.
    await expect(
      server.mutation(api.trainings.ended, {
        person: "ada",
        training,
        run: RUN,
        as: "trained",
        heldBack: FORGOT,
        ordinary: ORDINARY,
      }),
    ).resolves.toBe(false);
  });

  it("a teaching that learns takes no measure of ordinary text", async () => {
    const world = await begun();
    const { server } = world;
    const { training } = await running(world);
    await expect(
      server.mutation(api.trainings.progress, {
        person: "ada",
        training,
        run: RUN,
        from: 0,
        losses: [3],
        ordinaryLosses: [2.9],
        adapter: sha("a"),
        optimizer: sha("b"),
      }),
    ).rejects.toThrow("These are not steps of this training.");
  });
});

describe("one yes for a plan with a cap", () => {
  // The GPU a plan names where it runs in the person's own account, and the most it spends.
  const L4 = { flavor: "l4x1", machine: "Nvidia L4", cents: 80 };
  const T4_MACHINE = {
    flavor: "t4-small",
    machine: "Nvidia T4",
    memory: 16 * 1024 ** 3,
    ram: 15 * 1024 ** 3,
    cents: 40,
  };
  const CAPPED = { gpu: L4, cap: 500 };

  afterEach(() => {
    vi.useRealTimers();
  });

  /** A GPU started for the model while its training runs, its job begun on Hugging Face. */
  async function aGpuAtTheTable(server: Server, model: Id<"models">) {
    const claimed = await server.mutation(api.engines.claim, {
      person: "ada",
      model,
      machines: [T4_MACHINE],
    });
    if (claimed.is !== "start") throw new Error(`not told to start: ${JSON.stringify(claimed)}`);
    await server.mutation(api.engines.started, {
      person: "ada",
      engine: claimed.engine.id,
      namespace: "ada-lovelace",
      job: "6b06ee43b6a90bbe997d9672",
    });
    return claimed.engine;
  }

  /** The training running under its yes fails, and its job gives the table back. */
  async function failed(server: Server, model: Id<"models">, training: Id<"trainings">) {
    await server.mutation(api.trainings.ended, { person: "ada", training, run: RUN, as: "failed" });
    await server.mutation(api.table.release, { person: "ada", model, run: RUN });
  }

  it("names its GPU and its cap together, in whole cents, or is not written", async () => {
    const { deployment, server, model } = await begun();
    const training = await planned(server, model, CAPPED);
    const record = await deployment.run(async (ctx) => await ctx.db.get(training));
    expect(record).toMatchObject({ gpu: L4, cap: 500 });
    for (const [more, why] of [
      [{ gpu: L4 }, "A plan names its GPU and its cap together."],
      [{ cap: 500 }, "A plan names its GPU and its cap together."],
      [{ gpu: L4, cap: 0 }, "A cap is more than nothing"],
      [{ gpu: L4, cap: 2.5 }, "A cap is more than nothing"],
      [{ gpu: L4, cap: 1_000_001 }, "A cap is more than nothing"],
      [
        { gpu: { ...L4, flavor: "l4 x1; rm" }, cap: 500 },
        "That is not a machine of Hugging Face's.",
      ],
      [{ gpu: { ...L4, cents: 0 }, cap: 500 }, "That is not a machine of Hugging Face's."],
    ] as const) {
      await expect(planned(server, model, more), JSON.stringify(more)).rejects.toThrow(why);
    }
  });

  it("asks one yes that names the GPU, its price and the cap, and what the yes allows within it", async () => {
    const { ada, server, model } = await begun();
    const training = await planned(server, model, CAPPED);
    const request = await server.mutation(api.requests.askTrainFor, { person: "ada", training });
    const shown = await read(await ada.query(api.requests.one, { request }));
    expect(shown).toMatchObject({
      action: "train",
      gpu: { machine: "Nvidia L4", price: "$0.80 an hour" },
      cap: "$5.00",
      spends: WITHIN_THE_CAP,
    });
    expect(WITHIN_THE_CAP).toContain("every retry of this training under it, within the cap");
    // A plan where no GPU is rented says nothing of one.
    const { ada: bea, server: theirs, model: plain } = await begun();
    const unpriced = await planned(theirs, plain);
    const asked = await theirs.mutation(api.requests.askTrainFor, {
      person: "ada",
      training: unpriced,
    });
    const said = await read(await bea.query(api.requests.one, { request: asked }));
    expect(said).not.toHaveProperty("cap");
    expect(said).not.toHaveProperty("gpu");
    expect(said).not.toHaveProperty("spends");
  });

  it("says why a training failed, as its agent can act on it", async () => {
    const world = await begun();
    const { server, model } = world;
    const { training } = await running(world, {});
    await server.mutation(api.trainings.ended, {
      person: "ada",
      training,
      run: RUN,
      as: "failed",
      why: "Its merge changed no tensor of the model as it is stored.",
    });
    expect(await server.query(api.trainings.latestFor, { person: "ada", model })).toMatchObject({
      state: "failed",
      why: "Its merge changed no tensor of the model as it is stored.",
    });
  });

  it("keeps room for its check-up: a cap too small is refused, and the steps end before the reserve", async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-11-30T12:00:00Z"));
    // A fifth of the cap, and at least ten minutes of its GPU, is kept for the tests after.
    expect(reserveOf(500, 80)).toBe(100);
    expect(reserveOf(50, 80)).toBe(14);
    const tooLittle = await begun();
    await expect(
      planned(tooLittle.server, tooLittle.model, { gpu: L4, cap: leastCapOf(80) - 1 }),
    ).rejects.toThrow(`Give a cap of at least ${dollarsOf(leastCapOf(80))}.`);
    const world = await begun();
    const { server, model } = world;
    // $1.00 at $0.40 an hour (a T4): $0.80 may be spent on the steps, $0.20 is kept.
    const { training } = await running(world, { gpu: L4, cap: 100 });
    const engine = await aGpuAtTheTable(server, model);
    const standing = () =>
      server.query(api.trainings.standing, { person: "ada", training, run: RUN });
    expect(await standing()).toMatchObject({ enough: false, reserved: false });
    // Two hours of a T4 is $0.80: what is left is the reserve, and the steps end.
    vi.setSystemTime(new Date("2026-11-30T14:00:00Z"));
    await server.mutation(api.engines.ended, {
      person: "ada",
      engine: engine.id,
      why: "Its job on Hugging Face ended.",
      gone: true,
    });
    expect(await standing()).toMatchObject({ enough: true, reserved: true, taken: 0 });
  });

  it("starts a GPU under its yes while it runs, and its commit holds the cap and what was spent", async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-11-30T12:00:00Z"));
    const world = await begun();
    const { deployment, ada, server, model } = world;
    const { training, request } = await running(world, CAPPED);
    const engine = await aGpuAtTheTable(server, model);
    const record = await deployment.run(async (ctx) => await ctx.db.get(engine.id));
    expect(record).toMatchObject({ request, atMostFor: AT_MOST_FOR });
    // Half an hour of a T4 at $0.40 an hour: 20 cents.
    vi.setSystemTime(new Date("2026-11-30T12:30:00Z"));
    await server.mutation(api.engines.ended, {
      person: "ada",
      engine: engine.id,
      why: "Its job on Hugging Face ended.",
      gone: true,
    });
    await steps(server, training, 0, 20);
    await server.mutation(api.table.stage, {
      person: "ada",
      model,
      run: RUN,
      tensors: [aChange(TENSOR, sha("3")), aChange(OTHER_TENSOR, sha("4"))],
      measures: MEASURES,
      checked: CHECKED,
    });
    await server.mutation(api.trainings.ended, {
      person: "ada",
      training,
      run: RUN,
      as: "trained",
      heldBack: HELD_BACK,
    });
    const full = await fullyCheckedUp(deployment, model);
    expect(full.ended).toMatchObject({ kept: true });
    const [commit] = await deployment.run(async (ctx) => await ctx.db.query("commits").take(1));
    expect(commit?.spend).toEqual({ cap: 500, spent: 20 });
    // The audit carries it with the change; it is no part of the hash.
    const audit = await server.query(api.cases.historyFor, { person: "ada", model });
    expect(audit.changes[0]?.spend).toEqual({ cap: 500, spent: 20 });
    expect(audit.changes[0]?.hashed ?? "").not.toContain("spend");
    expect(await ada.query(api.commits.mine, { model })).toHaveLength(1);
  });

  it("tries a failed training again under the first yes, with a new recipe, and counts its GPUs against the one cap", async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-11-30T12:00:00Z"));
    const world = await begun();
    const { deployment, ada, server, model } = world;
    const { training, request: first } = await running(world, {
      ...CAPPED,
      recipe: "def open(): pass",
      tests: [{ sentence: "It still writes a recipe.", input: { text: "To make bread," } }],
    });
    const engine = await aGpuAtTheTable(server, model);
    vi.setSystemTime(new Date("2026-11-30T13:00:00Z"));
    await server.mutation(api.engines.ended, {
      person: "ada",
      engine: engine.id,
      why: "Its job on Hugging Face ended.",
      gone: true,
    });
    await failed(server, model, training);

    // One call, under the same yes: a new attempt, approved, standing under the first.
    const retried = await server.mutation(api.trainings.retry, {
      person: "ada",
      model,
      recipe: "def open(): return 1",
      steps: 30,
    });
    const attempt = await deployment.run(async (ctx) => await ctx.db.get(retried.training));
    expect(attempt).toMatchObject({
      state: "planned",
      goal: "Teach it how recipes are written",
      steps: 30,
      rank: 8,
      merge: true,
      gpu: L4,
      cap: 500,
      tests: [{ sentence: "It still writes a recipe.", input: { text: "To make bread," } }],
      recipe: { text: "def open(): return 1" },
    });
    const yes = await deployment.run(async (ctx) => await ctx.db.get(retried.request));
    const firstYes = await deployment.run(async (ctx) => await ctx.db.get(first));
    expect(yes).toMatchObject({
      action: "train",
      state: "approved",
      askedBy: "doctor",
      under: first,
      said: firstYes?.said,
    });
    // Its question is made as every question is, and names the new recipe and the one cap.
    const shown = await read(await ada.query(api.requests.one, { request: retried.request }));
    expect(shown).toMatchObject({
      action: "train",
      training: { id: retried.training, steps: 30, recipe: { sha256: attempt?.recipe?.sha256 } },
      cap: "$5.00",
    });
    // One job uses it, and a GPU it starts counts against the first yes's cap.
    const used = await server.mutation(api.requests.useForTraining, {
      person: "ada",
      request: retried.request,
      run: "train-0002",
    });
    expect(used.ok).toBe(true);
    const second = await aGpuAtTheTable(server, model);
    const tagged = await deployment.run(async (ctx) => await ctx.db.get(second.id));
    expect(tagged?.request).toBe(first);
    // An hour was spent already: the rest buys what it buys.
    expect(await deployment.run(async (ctx) => await spentUnder(ctx, first, Date.now()))).toBe(40);
    // The record tells the person's words once: with the first yes.
    const brief = await ada.query(api.cases.mine, { model });
    const asked = (brief.loose?.log ?? []).filter((each) => each.what === "asked_for_a_yes");
    expect(asked.map((each) => (each.what === "asked_for_a_yes" ? each.said : null))).toEqual([
      firstYes?.said,
      null,
    ]);
  });

  it("runs the plan on a GPU under its cap, never on one a look before the yes started by itself", async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-11-30T12:00:00Z"));
    const world = await begun();
    const { deployment, server, model } = world;
    // Looking at the data before the yes started a GPU by itself, under no cap.
    const looked = await aGpuAtTheTable(server, model);
    const { request } = await running(world, CAPPED);
    expect(await server.query(api.engines.forModel, { person: "ada", model })).toBeNull();
    const engine = await aGpuAtTheTable(server, model);
    expect(engine.id).not.toBe(looked.id);
    expect((await deployment.run(async (ctx) => await ctx.db.get(engine.id)))?.request).toBe(
      request,
    );
    expect((await deployment.run(async (ctx) => await ctx.db.get(looked.id)))?.state).toBe("ended");
    expect(await server.query(api.engines.cancelsFor, { person: "ada" })).toHaveLength(1);
  });

  it("commits a retried attempt by itself under the first yes, with what every attempt spent", async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-11-30T12:00:00Z"));
    const world = await begun();
    const { deployment, server, model } = world;
    const { training, request: first } = await running(world, {
      ...CAPPED,
      recipe: "def open(): pass",
    });
    // An hour of the first attempt's T4 at $0.40 an hour, and it fails.
    const engine = await aGpuAtTheTable(server, model);
    vi.setSystemTime(new Date("2026-11-30T13:00:00Z"));
    const ended = { person: "ada", why: "Its job on Hugging Face ended.", gone: true };
    await server.mutation(api.engines.ended, { ...ended, engine: engine.id });
    await failed(server, model, training);
    const retried = await server.mutation(api.trainings.retry, {
      person: "ada",
      model,
      recipe: "def open(): return 1",
    });
    const run = "train-0002";
    const used = await server.mutation(api.requests.useForTraining, {
      person: "ada",
      request: retried.request,
      run,
    });
    expect(used.ok).toBe(true);
    // Half an hour of the second attempt's.
    const second = await aGpuAtTheTable(server, model);
    vi.setSystemTime(new Date("2026-11-30T13:30:00Z"));
    await server.mutation(api.engines.ended, { ...ended, engine: second.id });
    await steps(server, retried.training, 0, 20, run);
    await server.mutation(api.table.stage, {
      person: "ada",
      model,
      run,
      tensors: [aChange(TENSOR, sha("3")), aChange(OTHER_TENSOR, sha("4"))],
      measures: MEASURES,
      checked: CHECKED,
    });
    await server.mutation(api.trainings.ended, {
      person: "ada",
      training: retried.training,
      run,
      as: "trained",
      heldBack: HELD_BACK,
    });
    // Its full check-up finds nothing: it is committed under the yes the retry copied.
    const full = await fullyCheckedUp(deployment, model);
    expect(full.ended).toMatchObject({ kept: true });
    const [commit] = await deployment.run(async (ctx) => await ctx.db.query("commits").take(1));
    expect(commit).toMatchObject({
      request: retried.request,
      training: retried.training,
      spend: { cap: 500, spent: 60 },
    });
    expect(await deployment.run(async (ctx) => await spentUnder(ctx, first, Date.now()))).toBe(60);
  });

  it("is refused where the training did not fail, after a day, or once the cap is spent", async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-11-30T12:00:00Z"));
    const world = await begun();
    const { server, model } = world;
    const retry = () => server.mutation(api.trainings.retry, { person: "ada", model });
    // Nothing failed yet: it runs.
    const { training } = await running(world, CAPPED);
    await expect(retry()).rejects.toThrow(NOT_TRIED_AGAIN.notFailed);
    // Its GPU spends the whole cap: $5.00 at $0.40 an hour is 12.5 hours, more than six; so
    // two of six hours each, whose jobs ran to their end.
    for (const hour of ["12:00:00", "18:00:00"]) {
      vi.setSystemTime(new Date(`2026-11-30T${hour}Z`));
      const engine = await aGpuAtTheTable(server, model);
      vi.setSystemTime(new Date(Date.parse(`2026-11-30T${hour}Z`) + AT_MOST_FOR * 1000));
      await server.mutation(api.engines.ended, {
        person: "ada",
        engine: engine.id,
        why: "Its job on Hugging Face ended.",
        gone: true,
      });
    }
    await failed(server, model, training);
    // $4.80 of $5.00 is spent: one more GPU would buy half an hour, and it may be tried again.
    const retried = await retry();
    expect(retried.request).toBeTruthy();
    // Its job takes it, and spends the rest.
    await server.mutation(api.requests.useForTraining, {
      person: "ada",
      request: retried.request,
      run: "train-0002",
    });
    const third = await aGpuAtTheTable(server, model);
    expect(third.atMostFor).toBe(1800);
    vi.setSystemTime(new Date(Date.now() + 1800 * 1000));
    await server.mutation(api.engines.ended, {
      person: "ada",
      engine: third.id,
      why: "Its job on Hugging Face ended.",
      gone: true,
    });
    await server.mutation(api.trainings.ended, {
      person: "ada",
      training: retried.training,
      run: "train-0002",
      as: "failed",
    });
    await server.mutation(api.table.release, { person: "ada", model, run: "train-0002" });
    await expect(retry()).rejects.toThrow(
      "This plan has spent its cap: $5.00 of $5.00. Nothing more is started under it.",
    );
  });

  it("is refused a day after the person's yes", async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-11-30T12:00:00Z"));
    const world = await begun();
    const { server, model } = world;
    const { training } = await running(world, CAPPED);
    await failed(server, model, training);
    expect(RETRY_WITHIN).toBe(24 * 60 * 60 * 1000);
    vi.setSystemTime(new Date("2026-12-01T12:00:01Z"));
    await expect(server.mutation(api.trainings.retry, { person: "ada", model })).rejects.toThrow(
      NOT_TRIED_AGAIN.late,
    );
  });
});
