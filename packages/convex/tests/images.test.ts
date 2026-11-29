// An image model (text to image) in the records: it is taught from pictures and their
// captions and only taught, its full check-up is the fast part alone, the pictures it made
// before and after are kept in the records' own file storage, and they go with the model.

import { afterEach, describe, expect, it, vi } from "vitest";
import { api } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import { written } from "../convex/canonical";
import { ONLY_TAUGHT } from "../convex/trainings";
import { aChange, aRow, CHECKED, MEASURES, REVISION, sha, taken, yes } from "./visit";
import { asPerson, asServer, world } from "./world";

type World = ReturnType<typeof world>;

const RUN = "train-0001";
const DATA = {
  repo: "owner/pictures",
  revision: "b".repeat(40),
  license: "cc-by-4.0",
  file: "data/train-00000-of-00001.parquet",
  column: "text",
  rows: 120,
  sample: ["a drawing of a cat", "a drawing of a dog"],
  image: "image",
};
const TENSOR = "down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q.weight";

afterEach(() => {
  vi.useRealTimers();
});

/** A tiny image model, brought in: `model_index.json` at its top, a folder for each part. */
async function anImageModel(deployment: World) {
  const server = asServer(deployment);
  const model = await server.mutation(api.models.begin, {
    person: "ada",
    repo: "tiny/image",
    revision: REVISION,
    license: "creativeml-openrail-m",
    family: "StableDiffusionPipeline",
    parameters: 1000,
    size: 10,
  });
  await server.mutation(api.models.fetched, {
    person: "ada",
    model,
    files: [
      { path: "model_index.json", size: 1, sha256: sha("1") },
      { path: "unet/config.json", size: 1, sha256: sha("2") },
      { path: "unet/diffusion_pytorch_model.safetensors", size: 10, sha256: sha("f") },
    ],
  });
  return model;
}

function planned(deployment: World, model: Id<"models">, more: object = {}) {
  return asServer(deployment).mutation(api.trainings.write, {
    person: "ada",
    model,
    goal: "Teach it this style of drawing",
    name: "drawings",
    data: DATA,
    steps: 20,
    rank: 4,
    learningRate: "0.0001",
    merge: true,
    tensors: [TENSOR],
    ...more,
  });
}

/** A picture the job puts in the records' storage, and names to them at once. */
async function aPicture(
  deployment: World,
  training: Id<"trainings">,
  type = "image/jpeg",
  size = 100,
) {
  const picture = await deployment.run(
    async (ctx) => await ctx.storage.store(new Blob([new Uint8Array(size)], { type })),
  );
  await asServer(deployment).mutation(api.trainings.pictureStored, {
    person: "ada",
    training,
    run: RUN,
    picture,
  });
  return picture;
}

const files = async (deployment: World) =>
  await deployment.run(async (ctx) => (await ctx.db.system.query("_storage").collect()).length);

/** A teaching of the image model, said yes to, trained, merged and staged. */
async function trainedAndStaged(deployment: World, model: Id<"models">, checked = CHECKED) {
  const ada = asPerson(deployment);
  const server = asServer(deployment);
  const training = await planned(deployment, model);
  const request = await server.mutation(api.requests.askTrainFor, { person: "ada", training });
  expect((await yes(ada, request)).approved).toBe(true);
  const used = await server.mutation(api.requests.useForTraining, {
    person: "ada",
    request,
    run: RUN,
  });
  if (!used.ok) throw new Error(used.why);
  // The job is told which column holds the pictures.
  expect(used.training.data).toMatchObject({ column: "text", image: "image" });
  await server.mutation(api.trainings.progress, {
    person: "ada",
    training,
    run: RUN,
    from: 0,
    losses: Array.from({ length: 20 }, () => 0.1),
    adapter: sha("a"),
    optimizer: sha("b"),
  });
  await server.mutation(api.table.stage, {
    person: "ada",
    model,
    run: RUN,
    tensors: [aChange(TENSOR, sha("3"))],
    measures: MEASURES,
    checked,
  });
  return training;
}

describe("an image model", () => {
  it("is only taught, and from a column of pictures", async () => {
    const deployment = world();
    const model = await anImageModel(deployment);
    await expect(planned(deployment, model, { aim: "forget" })).rejects.toThrow(ONLY_TAUGHT);
    await expect(planned(deployment, model, { attention: "eager" })).rejects.toThrow(ONLY_TAUGHT);
    const { image: _image, ...text } = DATA;
    await expect(planned(deployment, model, { data: text })).rejects.toThrow("column of pictures");
    expect(await planned(deployment, model)).toBeDefined();
  });

  it("keeps the pictures a teaching made, is kept by its fast check-up, and lets them go with the model", async () => {
    vi.useFakeTimers();
    const deployment = world();
    const ada = asPerson(deployment);
    const server = asServer(deployment);
    const model = await anImageModel(deployment);
    const training = await trainedAndStaged(deployment, model);

    // An address for one upload, only to the job of the running teaching.
    const upload = { person: "ada", training, run: RUN };
    expect(await server.mutation(api.trainings.pictureUpload, upload)).toEqual(expect.any(String));
    expect(
      await server.mutation(api.trainings.pictureUpload, { ...upload, run: "other-run" }),
    ).toBe(null);
    // A step that ran twice put a first picture there that is never named as kept.
    await aPicture(deployment, training);
    const pictures = [];
    for (let index = 0; index < 3; index++) {
      pictures.push({
        caption: `a caption\nnumber ${index}`,
        before: await aPicture(deployment, training),
        after: await aPicture(deployment, training),
      });
    }
    expect(await files(deployment)).toBe(7);
    const ended = {
      person: "ada",
      training,
      run: RUN,
      as: "trained" as const,
      heldBack: { without: 0.12, with: 0.1, merged: 0.1 },
      rows: { trained: 660, heldBack: 94 },
      answers: [],
      pictures,
    };
    expect(await server.mutation(api.trainings.ended, ended)).toBe(true);
    const written = await deployment.run(async (ctx) => await ctx.db.get(training));
    expect(written?.pictures).toHaveLength(3);
    expect(written?.pictures?.[0]?.caption).toBe("a caption number 0");
    // What was put there and not kept is gone.
    expect(await files(deployment)).toBe(6);
    expect(written?.uploaded).toBeUndefined();

    // The same end again, from a step that ran twice: nothing is taken twice, and a picture
    // put there after the end is not kept at all.
    expect(await server.mutation(api.trainings.ended, ended)).toBe(false);
    await aPicture(deployment, training);
    expect(await files(deployment)).toBe(6);

    // Its full check-up is the fast part alone, whatever else is asked.
    await taken(deployment, model, "check-0001");
    const handed = await server.mutation(api.checkups.begin, {
      person: "ada",
      model,
      run: "check-0001",
      parts: ["fast", "mmlu", "arc", "hellaswag", "safety"],
      questions: [],
    });
    if (!handed.ok) throw new Error(handed.why);
    expect(handed.parts).toEqual(["fast"]);
    const part = { person: "ada", checkup: handed.checkup, run: "check-0001" };
    await server.mutation(api.checkups.add, { ...part, rows: [aRow("drift", 0.01)] });
    const finished = await server.mutation(api.checkups.finish, part);
    expect(finished).toMatchObject({ whole: true, onTheTable: true, findings: 0, kept: true });
    await server.mutation(api.models.worked, { person: "ada", model, run: "check-0001" });
    expect(await ada.query(api.commits.mine, { model })).toHaveLength(1);

    // Removed, the model takes its pictures with it.
    const request = await server.mutation(api.requests.askRemoveModelFor, { person: "ada", model });
    expect((await yes(ada, request)).approved).toBe(true);
    await deployment.finishAllScheduledFunctions(vi.runAllTimers);
    expect(await files(deployment)).toBe(0);
  });

  it("is not kept by its fast check-up where its training's own check found something", async () => {
    const deployment = world();
    const ada = asPerson(deployment);
    const server = asServer(deployment);
    const model = await anImageModel(deployment);
    const found = written({
      findings: ["The loss on the held-back pictures is not lower with the adapter."],
      kind: "quick",
      v: 1,
    });
    const training = await trainedAndStaged(deployment, model, found);
    await server.mutation(api.trainings.ended, {
      person: "ada",
      training,
      run: RUN,
      as: "trained",
      heldBack: { without: 0.1, with: 0.11, merged: 0.11 },
    });
    await taken(deployment, model, "check-0001");
    const handed = await server.mutation(api.checkups.begin, {
      person: "ada",
      model,
      run: "check-0001",
      parts: ["fast"],
      questions: [],
    });
    if (!handed.ok) throw new Error(handed.why);
    const part = { person: "ada", checkup: handed.checkup, run: "check-0001" };
    await server.mutation(api.checkups.add, { ...part, rows: [aRow("drift", 0.01)] });
    const finished = await server.mutation(api.checkups.finish, part);
    expect(finished).toMatchObject({ whole: true, findings: 0, kept: false });
    expect(await ada.query(api.commits.mine, { model })).toEqual([]);
    expect(await ada.query(api.table.on, { model })).toMatchObject({ asks: true });
  });

  it("keeps a teaching without pictures that are not small JPEGs, and lets those go", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const model = await anImageModel(deployment);
    const training = await trainedAndStaged(deployment, model);
    const ended = await server.mutation(api.trainings.ended, {
      person: "ada",
      training,
      run: RUN,
      as: "trained",
      heldBack: { without: 0.12, with: 0.1, merged: 0.1 },
      pictures: [
        {
          caption: "a",
          before: await aPicture(deployment, training, "text/html"),
          after: await aPicture(deployment, training),
        },
      ],
    });
    expect(ended).toBe(true);
    const written = await deployment.run(async (ctx) => await ctx.db.get(training));
    expect(written?.state).toBe("trained");
    expect(written?.pictures).toBeUndefined();
    expect(await files(deployment)).toBe(0);
  });

  it("keeps null for a picture the model's own safety checker withheld, and tells the pictures to the person alone", async () => {
    vi.useFakeTimers();
    const deployment = world();
    const ada = asPerson(deployment);
    const server = asServer(deployment);
    const model = await anImageModel(deployment);
    const training = await trainedAndStaged(deployment, model);
    const pictures = [
      { caption: "a cat", before: await aPicture(deployment, training), after: null },
      { caption: "a dog", before: null, after: await aPicture(deployment, training) },
    ];
    expect(
      await server.mutation(api.trainings.ended, {
        person: "ada",
        training,
        run: RUN,
        as: "trained",
        heldBack: { without: 0.12, with: 0.1, merged: 0.1 },
        rows: { trained: 660, heldBack: 94 },
        answers: [],
        pictures,
      }),
    ).toBe(true);
    const written = await deployment.run(async (ctx) => await ctx.db.get(training));
    expect(written?.pictures).toEqual(pictures);
    expect(await files(deployment)).toBe(2);

    await taken(deployment, model, "check-0001");
    const handed = await server.mutation(api.checkups.begin, {
      person: "ada",
      model,
      run: "check-0001",
      parts: ["fast"],
      questions: [],
    });
    if (!handed.ok) throw new Error(handed.why);
    const part = { person: "ada", checkup: handed.checkup, run: "check-0001" };
    await server.mutation(api.checkups.add, { ...part, rows: [aRow("drift", 0.01)] });
    expect(await server.mutation(api.checkups.finish, part)).toMatchObject({ kept: true });
    await server.mutation(api.models.worked, { person: "ada", model, run: "check-0001" });

    // The person's own page has each picture by its address, and null where it was withheld.
    const keptOf = (brief: { loose: { log: { what: string }[] } | null }) =>
      brief.loose?.log.find((entry) => entry.what === "kept") as
        | { taught: { pictures?: unknown } | null }
        | undefined;
    const mine = keptOf(await ada.query(api.cases.mine, { model }));
    expect(mine?.taught?.pictures).toEqual([
      { caption: "a cat", before: expect.any(String), after: null },
      { caption: "a dog", before: null, after: expect.any(String) },
    ]);
    // The agent's tools are told no picture.
    const told = keptOf(await server.query(api.cases.briefFor, { person: "ada", model }));
    expect(told?.taught).toBeTruthy();
    expect(told?.taught?.pictures).toBeUndefined();

    // Removed, the model takes the pictures that were stored with it.
    const request = await server.mutation(api.requests.askRemoveModelFor, { person: "ada", model });
    expect((await yes(ada, request)).approved).toBe(true);
    await deployment.finishAllScheduledFunctions(vi.runAllTimers);
    expect(await files(deployment)).toBe(0);
  });
});
