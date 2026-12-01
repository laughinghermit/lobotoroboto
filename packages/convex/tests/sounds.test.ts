// A model that speaks, in the records: the sounds a teaching made of a few held-back rows
// before and after are kept in the records' own file storage as sounds, of the type the
// engine named (as `/show` hands it on), told to the person alone, and a file that is not
// what it says it is is let go.

import { describe, expect, it } from "vitest";
import { api } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import { aChange, CHECKED, MEASURES, REVISION, sha, yes } from "./visit";
import { asPerson, asServer, world } from "./world";

type World = ReturnType<typeof world>;

const RUN = "train-0001";
const TENSOR = "speech_decoder_postnet.feat_out.weight";
const DATA = {
  repo: "owner/spoken",
  revision: "b".repeat(40),
  license: "cc-by-4.0",
  file: "data/train-00000-of-00001.parquet",
  column: "text",
  rows: 120,
  sample: ["The capital of France is Paris."],
  // The column of clips, as a plan names a recipe's second column.
  image: "audio",
};

/** A tiny model that speaks, brought in. */
async function aSpeaker(deployment: World) {
  const server = asServer(deployment);
  const model = await server.mutation(api.models.begin, {
    person: "ada",
    repo: "tiny/speaker",
    revision: REVISION,
    license: "mit",
    family: "SpeechT5ForTextToSpeech",
    parameters: 1000,
    size: 10,
  });
  await server.mutation(api.models.fetched, {
    person: "ada",
    model,
    files: [
      { path: "config.json", size: 1, sha256: sha("1") },
      { path: "model.safetensors", size: 10, sha256: sha("f") },
    ],
  });
  return model;
}

/** A teaching of it, said yes to, trained, merged and staged. */
async function trainedAndStaged(deployment: World, model: Id<"models">) {
  const ada = asPerson(deployment);
  const server = asServer(deployment);
  const training = await server.mutation(api.trainings.write, {
    person: "ada",
    model,
    goal: "Teach it to say these texts",
    name: "spoken",
    data: DATA,
    steps: 20,
    rank: 4,
    learningRate: "0.01",
    merge: true,
    tensors: [TENSOR],
  });
  const request = await server.mutation(api.requests.askTrainFor, { person: "ada", training });
  expect((await yes(ada, request)).approved).toBe(true);
  const used = await server.mutation(api.requests.useForTraining, {
    person: "ada",
    request,
    run: RUN,
  });
  if (!used.ok) throw new Error(used.why);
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
    checked: CHECKED,
  });
  return training;
}

/** A file the job puts in the records' storage, and names to them at once. */
async function aFile(deployment: World, training: Id<"trainings">, type: string, size = 100) {
  const stored = await deployment.run(
    async (ctx) => await ctx.storage.store(new Blob([new Uint8Array(size)], { type })),
  );
  await asServer(deployment).mutation(api.trainings.pictureStored, {
    person: "ada",
    training,
    run: RUN,
    picture: stored,
  });
  return stored;
}

const files = async (deployment: World) =>
  await deployment.run(async (ctx) => (await ctx.db.system.query("_storage").collect()).length);

describe("a model that speaks", () => {
  it("keeps the sounds a teaching made before and after as sounds of their type", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const model = await aSpeaker(deployment);
    const training = await trainedAndStaged(deployment, model);
    const pictures = [
      {
        caption: "The capital of France is Paris.",
        before: await aFile(deployment, training, "audio/wav", 400_000),
        after: await aFile(deployment, training, "audio/wav", 400_000),
        audio: "audio/wav",
      },
    ];
    expect(
      await server.mutation(api.trainings.ended, {
        person: "ada",
        training,
        run: RUN,
        as: "trained",
        heldBack: { without: 0.12, with: 0.1, merged: 0.1 },
        rows: { trained: 20, heldBack: 4 },
        answers: [],
        pictures,
      }),
    ).toBe(true);
    const written = await deployment.run(async (ctx) => await ctx.db.get(training));
    expect(written?.pictures).toEqual(pictures);
    expect(await files(deployment)).toBe(2);
  });

  it("keeps no sound that is not of the type it names, nor a picture said to be a sound, and lets them go", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const model = await aSpeaker(deployment);
    const training = await trainedAndStaged(deployment, model);
    expect(
      await server.mutation(api.trainings.ended, {
        person: "ada",
        training,
        run: RUN,
        as: "trained",
        heldBack: { without: 0.12, with: 0.1, merged: 0.1 },
        pictures: [
          {
            caption: "a",
            // Stored as a JPEG, said to be a sound.
            before: await aFile(deployment, training, "image/jpeg"),
            after: await aFile(deployment, training, "audio/wav"),
            audio: "audio/wav",
          },
        ],
      }),
    ).toBe(true);
    const written = await deployment.run(async (ctx) => await ctx.db.get(training));
    expect(written?.state).toBe("trained");
    expect(written?.pictures).toBeUndefined();
    expect(await files(deployment)).toBe(0);
  });
});
