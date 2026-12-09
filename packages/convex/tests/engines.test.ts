import { afterEach, describe, expect, it, vi } from "vitest";
import { api, internal } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import {
  AT_MOST_FOR,
  computesInHalf,
  IDLE_FOR,
  LEAST_LEFT,
  LOOKING_LASTS,
  MOST_AT_ONCE,
  ONE_AT_A_TIME,
  priceOf,
  roomFor,
  smallestThatFits,
  spentUnder,
} from "../convex/engines";
import { BY_ITSELF_UP_TO, GPU_FOR_LOOKING, read } from "../convex/shown";
import {
  aChange,
  aDraft,
  aModel,
  aPlan,
  FOUND,
  MEASURES,
  REVISION,
  yes,
  yesThroughAgent,
} from "./visit";
import { asPerson, asServer, asStranger, signedIn, world } from "./world";

const GB = 1024 ** 3;

// The machines with one GPU that Hugging Face offered for jobs on 2026-11-25, with what
// each costs an hour in cents.
const T4 = { flavor: "t4-small", machine: "Nvidia T4", memory: 16 * GB, ram: 15 * GB, cents: 40 };
const MACHINES = [
  T4,
  { flavor: "t4-medium", machine: "Nvidia T4", memory: 16 * GB, ram: 30 * GB, cents: 60 },
  { flavor: "l4x1", machine: "Nvidia L4", memory: 24 * GB, ram: 30 * GB, cents: 80 },
  { flavor: "a10g-small", machine: "Nvidia A10G", memory: 24 * GB, ram: 15 * GB, cents: 100 },
  { flavor: "a10g-large", machine: "Nvidia A10G", memory: 24 * GB, ram: 46 * GB, cents: 150 },
  { flavor: "l40sx1", machine: "Nvidia L40S", memory: 48 * GB, ram: 62 * GB, cents: 180 },
  { flavor: "a100-large", machine: "Nvidia A100", memory: 80 * GB, ram: 142 * GB, cents: 250 },
  { flavor: "h200", machine: "Nvidia H200", memory: 141 * GB, ram: 256 * GB, cents: 500 },
  // Several GPUs, a model spread over them: the memory of all of them together.
  { flavor: "l40sx4", machine: "4 × Nvidia L40S", memory: 192 * GB, ram: 382 * GB, cents: 830 },
  { flavor: "h200x8", machine: "8 × Nvidia H200", memory: 1128 * GB, ram: 2048 * GB, cents: 4000 },
];

const of = (parameters: number) => ({ parameters, size: parameters * 2 });

/** A model of a person's with this many parameters, fetched and ready. */
async function aModelOf(
  deployment: ReturnType<typeof world>,
  parameters: number,
  repo: string,
  person = "ada",
) {
  const server = asServer(deployment);
  const model = await server.mutation(api.models.begin, {
    person,
    repo,
    revision: REVISION,
    license: null,
    family: "llama",
    parameters,
    size: parameters * 2,
  });
  await server.mutation(api.models.fetched, {
    person,
    model,
    files: [{ path: "model.safetensors", size: parameters * 2, sha256: "f".repeat(64) }],
  });
  return model;
}

afterEach(() => {
  vi.useRealTimers();
  Reflect.deleteProperty(process.env, "ENGINE_ON");
  Reflect.deleteProperty(process.env, "PLAN_LIMIT");
});

describe("which GPU a model gets", () => {
  it("is the cheapest one with room for it", () => {
    // SmolLM2-360M, in half precision. The smallest machine there is.
    expect(smallestThatFits(of(361_821_120), MACHINES)?.flavor).toBe("t4-small");
    // The T4 computes in 32 bits: two billion parameters fit its 16 GB, four do not. In
    // half precision, about 2.5 bytes a parameter and two gigabytes, they fit the L4.
    expect(smallestThatFits(of(2_000_000_000), MACHINES)?.flavor).toBe("t4-small");
    expect(smallestThatFits(of(4_000_000_000), MACHINES)?.flavor).toBe("l4x1");
    // Eight billion fit the L4's 24 GB, under a dollar an hour.
    expect(smallestThatFits(of(8_000_000_000), MACHINES)?.flavor).toBe("l4x1");
    expect(smallestThatFits(of(12_000_000_000), MACHINES)?.flavor).toBe("l40sx1");
    expect(smallestThatFits(of(30_000_000_000), MACHINES)?.flavor).toBe("a100-large");
    // Seventy billion are spread over four L40S, and four hundred over eight H200.
    expect(smallestThatFits(of(70_000_000_000), MACHINES)?.flavor).toBe("l40sx4");
    expect(smallestThatFits(of(400_000_000_000), MACHINES)?.flavor).toBe("h200x8");
  });

  it("has room in the machine's own memory too, where a model is opened first", () => {
    // 24 GB on the GPU would do, but 15 GB beside it would not hold the model once.
    const tight = MACHINES.filter((each) => each.flavor.startsWith("a10g"));
    expect(smallestThatFits(of(7_000_000_000), tight)?.flavor).toBe("a10g-large");
    // A little smaller, and the smaller machine's 15 GB hold it.
    expect(smallestThatFits(of(6_000_000_000), tight)?.flavor).toBe("a10g-small");
  });

  it("counts a pipeline's denoiser as it is stored and its other parts in half precision", () => {
    // Wan 2.1's 1.3B text-to-video pipeline, every part stored in 32 bits (28.9 GB), its
    // parts counted from their files' headers: its denoiser computes in 32 bits, its text
    // encoder and autoencoder in bfloat16. It fits one L4, and not a T4, which computes in 32
    // bits; reckoned from its size alone, as any model, it would take an L40S.
    const files = [
      { path: "model_index.json", size: 1_000 },
      { path: "transformer/diffusion_pytorch_model.safetensors", size: 5_676_070_648 },
      { path: "text_encoder/model.safetensors", size: 22_723_671_744 },
      { path: "vae/diffusion_pytorch_model.safetensors", size: 507_591_892 },
    ];
    const size = files.reduce((sum, file) => sum + file.size, 0);
    const wan = { parameters: 7_226_000_000, denoiserParameters: 1_418_996_800, size, files };
    expect(smallestThatFits(wan, MACHINES)?.flavor).toBe("l4x1");
    // Before its files are fetched, its denoiser is counted at four bytes a parameter.
    expect(smallestThatFits({ ...wan, files: [] }, MACHINES)?.flavor).toBe("l4x1");
    // A denoiser stored in bfloat16 (LTX-Video's, beside a T5 in 32 bits): an L4 too.
    const ltx = {
      parameters: 7_150_000_000,
      denoiserParameters: 1_923_385_472,
      size: 24_770_000_000,
      files: [{ path: "transformer/diffusion_pytorch_model.safetensors", size: 3_846_852_608 }],
    };
    expect(smallestThatFits(ltx, MACHINES)?.flavor).toBe("l4x1");
    // Its parts not counted, it is reckoned as any model is.
    const uncounted = { parameters: 1_418_996_800, size, files };
    expect(smallestThatFits(uncounted, MACHINES)?.flavor).toBe("l40sx1");
    expect(roomFor(wan, false)).toEqual(roomFor({ parameters: wan.parameters, size }, false));
  });

  it("is none where no machine has room", () => {
    expect(smallestThatFits(of(2_000_000_000_000), MACHINES)).toBeNull();
    expect(smallestThatFits(of(361_821_120), [])).toBeNull();
  });

  it("is reckoned from a model's size where its parameters are not known", () => {
    // Taken to be stored in 16 bits: two bytes a parameter.
    expect(roomFor({ parameters: null, size: 2 * GB })).toEqual(roomFor(of(GB)));
    expect(roomFor(of(GB))).toEqual({ memory: 4.5 * GB, ram: 4 * GB });
    // A model stored in 32 bits computes in them: twice the room for its weights. So does
    // one in 16 bits on a GPU that does not compute in half precision, as the T4.
    expect(roomFor({ parameters: GB, size: 4 * GB })).toEqual({ memory: 7 * GB, ram: 6 * GB });
    expect(roomFor(of(GB), false)).toEqual({ memory: 7 * GB, ram: 6 * GB });
    expect(computesInHalf(T4)).toBe(false);
    expect(computesInHalf({ machine: "Nvidia L4" })).toBe(true);
  });

  it("has a price a person can read", () => {
    expect(priceOf(40)).toBe("$0.40 an hour");
    expect(priceOf(250)).toBe("$2.50 an hour");
  });
});

describe("a GPU for a person's model", () => {
  it("tells the job whether it is the hosted service's, from the records alone", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const model = await aModel(deployment);
    await server.mutation(api.engines.claim, { person: "ada", model, machines: MACHINES });
    // The same engine, handed out where the deployment is the hosted service.
    process.env.PLAN_LIMIT = "on";
    expect(await server.query(api.engines.forModel, { person: "ada", model })).toMatchObject({
      hosted: true,
    });
  });

  it("is started by the one caller who is told to, and found by everyone after", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const model = await aModel(deployment);
    expect(await server.query(api.engines.forModel, { person: "ada", model })).toBeNull();

    const first = await server.mutation(api.engines.claim, {
      person: "ada",
      model,
      machines: MACHINES,
    });
    if (first.is !== "start") throw new Error("The first to ask is told to start it.");
    expect(first.engine).toMatchObject({
      state: "claimed",
      flavor: "t4-small",
      machine: "Nvidia T4",
      price: "$0.40 an hour",
      namespace: null,
      job: null,
      idleFor: IDLE_FOR,
      atMostFor: AT_MOST_FOR,
      hosted: false,
    });
    // A key of its own, long enough to be one.
    expect(first.engine.key).toMatch(/^[A-Za-z0-9_-]{43}$/);

    // Whoever asks next is handed the same one, and is not told to start another.
    const second = await server.mutation(api.engines.claim, {
      person: "ada",
      model,
      machines: MACHINES,
    });
    expect(second).toEqual({ is: "there", engine: first.engine });
  });

  it("is said beside the model, with the machine and its price, once its job exists", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const model = await aModel(deployment);
    const claimed = await server.mutation(api.engines.claim, {
      person: "ada",
      model,
      machines: MACHINES,
    });
    if (claimed.is !== "start") throw new Error("not told to start");
    const at = { person: "ada", engine: claimed.engine.id };
    await server.mutation(api.engines.started, {
      ...at,
      namespace: "ada-lovelace",
      job: "6b06ee43b6a90bbe997d9672",
    });
    // Said again, as after a restart, it is not said twice.
    await server.mutation(api.engines.started, {
      ...at,
      namespace: "ada-lovelace",
      job: "6b06ee43b6a90bbe997d9672",
    });

    const found = await server.query(api.engines.forModel, { person: "ada", model });
    expect(found).toMatchObject({
      state: "starting",
      namespace: "ada-lovelace",
      job: "6b06ee43b6a90bbe997d9672",
      key: claimed.engine.key,
    });
    const one = await asPerson(deployment, "ada").query(api.models.one, { model });
    expect(one.lines.map((line) => [line.by, line.text])).toEqual([
      [
        "job",
        "A GPU is starting for this model: Nvidia T4, $0.40 an hour. Hugging Face bills it " +
          "to you by the minute, and it stops by itself after five idle minutes.",
      ],
    ]);

    await server.mutation(api.engines.answered, at);
    // It started by itself: under no cap, and nothing is counted against one.
    expect(await server.query(api.engines.shownFor, { person: "ada", model })).toEqual({
      engine: claimed.engine.id,
      state: "running",
      machine: "Nvidia T4",
      price: "$0.40 an hour",
      since: expect.any(Number),
      cap: null,
      spent: null,
    });

    // Gone, it is no longer found, and the next to ask is told to start a new one.
    await server.mutation(api.engines.ended, {
      ...at,
      why: "Nothing was asked of it.",
      gone: true,
    });
    expect(await server.query(api.engines.forModel, { person: "ada", model })).toBeNull();
    expect(await server.query(api.engines.shownFor, { person: "ada", model })).toBeNull();
    const again = await server.mutation(api.engines.claim, {
      person: "ada",
      model,
      machines: MACHINES,
    });
    if (again.is !== "start") throw new Error("not told to start again");
    expect(again.engine.id).not.toBe(claimed.engine.id);
    expect(again.engine.key).not.toBe(claimed.engine.key);
  });

  it("tells the agent why the last one's job failed, for an hour, with no model's words", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const model = await aModelOf(deployment, 1_000_000, "tiny/model");
    const claimed = await server.mutation(api.engines.claim, {
      person: "ada",
      model,
      machines: MACHINES,
    });
    if (claimed.is !== "start") throw new Error("not told to start");
    const failed = "Exit code 1 It raised ValueError at recipes/abc.py:40 in show.";
    await server.mutation(api.engines.ended, {
      person: "ada",
      engine: claimed.engine.id,
      why: `Its job on Hugging Face failed: ${failed}`,
      gone: true,
      failed,
    });
    expect(await server.query(api.engines.shownFor, { person: "ada", model })).toMatchObject({
      state: "failed",
      machine: "Nvidia T4",
      failed,
    });
  });

  it("says so in the model's own line while the model is still being fetched", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const model = await server.mutation(api.models.begin, {
      person: "ada",
      repo: "tiny/model",
      revision: REVISION,
      license: null,
      family: "llama",
      parameters: 1000,
      size: 10,
    });
    const claimed = await server.mutation(api.engines.claim, {
      person: "ada",
      model,
      machines: MACHINES,
    });
    if (claimed.is !== "start") throw new Error("not told to start");
    await server.mutation(api.engines.started, {
      person: "ada",
      engine: claimed.engine.id,
      namespace: "ada-lovelace",
      job: "6b06ee43b6a90bbe997d9672",
    });
    const one = await asPerson(deployment, "ada").query(api.models.one, { model });
    expect(one.line).toBe("Starting a GPU: Nvidia T4, $0.40 an hour");
    expect(one.lines).toEqual([]);
  });

  it("does not start by itself above the price, and says that it starts only under a yes with a cap", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const large = await aModelOf(deployment, 30_000_000_000, "large/model");
    const asked = await server.mutation(api.engines.claim, {
      person: "ada",
      model: large,
      machines: MACHINES,
    });
    expect(asked).toEqual({
      is: "asks",
      why:
        "This model needs Nvidia A100, $2.50 an hour. A GPU above $1 an hour starts only under " +
        "a yes with a cap: a change starts it under its plan's cap (`train` with `cap`), and work " +
        "that changes nothing takes the person's yes to a GPU with a cap first (`gpu` with `cap`).",
    });
    expect(await server.query(api.engines.forModel, { person: "ada", model: large })).toBeNull();
    // Nothing is written down for a press: there is none any more (2026-11-30).
    const asks = await deployment.run(async (ctx) => await ctx.db.query("gpuAsks").take(5));
    expect(asks).toEqual([]);
    // A dollar an hour is still by itself.
    expect(BY_ITSELF_UP_TO).toBe(100);
    const dollar = MACHINES.filter((each) => each.flavor === "a10g-small");
    const small = await aModel(deployment);
    const started = await server.mutation(api.engines.claim, {
      person: "ada",
      model: small,
      machines: dollar,
    });
    expect(started.is).toBe("start");
  });

  it("is one for a model, and one at a time for a person", async () => {
    const deployment = world();
    const server = asServer(deployment);
    expect(MOST_AT_ONCE).toBe(1);
    const one = await aModel(deployment, "ada", "tiny/one");
    const two = await aModel(deployment, "ada", "tiny/two");
    const claim = (model: typeof one, person = "ada") =>
      server.mutation(api.engines.claim, { person, model, machines: MACHINES });
    expect((await claim(one)).is).toBe("start");
    expect((await claim(one)).is).toBe("there");
    await expect(claim(two)).rejects.toThrow(ONE_AT_A_TIME);
    // Another person's GPUs are their own count.
    const bobs = await aModel(deployment, "bob", "tiny/one");
    expect((await claim(bobs, "bob")).is).toBe("start");
  });

  it("is claimed anew when whoever was told to start it never did", async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-11-25T12:00:00Z"));
    const deployment = world();
    const server = asServer(deployment);
    const model = await aModel(deployment);
    const ask = () =>
      server.mutation(api.engines.claim, { person: "ada", model, machines: MACHINES });
    const first = await ask();
    if (first.is !== "start") throw new Error("not told to start");
    vi.setSystemTime(new Date("2026-11-25T12:01:30Z"));
    expect((await ask()).is).toBe("there");
    // Two minutes on, with no job to show for it, the claim is over.
    vi.setSystemTime(new Date("2026-11-25T12:02:30Z"));
    expect(await server.query(api.engines.forModel, { person: "ada", model })).toBeNull();
    const next = await ask();
    if (next.is !== "start") throw new Error("not told to start anew");
    expect(next.engine.id).not.toBe(first.engine.id);
    // A job that exists is never taken to be gone for being slow.
    await server.mutation(api.engines.started, {
      person: "ada",
      engine: next.engine.id,
      namespace: "ada-lovelace",
      job: "6b06ee43b6a90bbe997d9672",
    });
    vi.setSystemTime(new Date("2026-11-25T13:00:00Z"));
    expect((await ask()).is).toBe("there");
  });

  it("is nobody else's to ask for, to find or to end", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const model = await aModel(deployment);
    const claimed = await server.mutation(api.engines.claim, {
      person: "ada",
      model,
      machines: MACHINES,
    });
    if (claimed.is !== "start") throw new Error("not told to start");
    const bob = { person: "bob", model, machines: MACHINES };
    await expect(server.mutation(api.engines.claim, bob)).rejects.toThrow(
      "That model is not here.",
    );
    await expect(server.query(api.engines.forModel, { person: "bob", model })).rejects.toThrow(
      "That model is not here.",
    );
    await expect(
      server.mutation(api.engines.ended, { person: "bob", engine: claimed.engine.id, why: "x" }),
    ).rejects.toThrow("That GPU is not here.");
    // And a person, signed in to the window, reaches none of it: the key is not theirs.
    const ada = asPerson(deployment, "ada");
    await expect(ada.query(api.engines.forModel, { person: "ada", model })).rejects.toThrow(
      "This is for LobotoRoboto's own side.",
    );
    await expect(
      ada.mutation(api.engines.claim, { person: "ada", model, machines: MACHINES }),
    ).rejects.toThrow("This is for LobotoRoboto's own side.");
  });

  it("takes only what is a machine, and only what is a job", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const model = await aModel(deployment);
    const wrong = [
      { flavor: "t4 small; rm", machine: "T4", memory: 16 * GB, ram: 15 * GB, cents: 40 },
    ];
    await expect(
      server.mutation(api.engines.claim, { person: "ada", model, machines: wrong }),
    ).rejects.toThrow("That is not a list of Hugging Face's machines.");
    const free = [{ flavor: "t4-small", machine: "T4", memory: 16 * GB, ram: 15 * GB, cents: 0 }];
    await expect(
      server.mutation(api.engines.claim, { person: "ada", model, machines: free }),
    ).rejects.toThrow("That is not a list of Hugging Face's machines.");
    await expect(
      server.mutation(api.engines.claim, { person: "ada", model, machines: [] }),
    ).rejects.toThrow("No machine on Hugging Face has room for this model.");

    // What Hugging Face calls a machine is text from outside: it is made plain.
    const odd = [{ ...T4, machine: "Nvidia‮ T4\n" }];
    const claimed = await server.mutation(api.engines.claim, {
      person: "ada",
      model,
      machines: odd,
    });
    if (claimed.is !== "start") throw new Error("not told to start");
    expect(claimed.engine.machine).toBe("Nvidia T4");
    const at = { person: "ada", engine: claimed.engine.id };
    await expect(
      server.mutation(api.engines.started, {
        ...at,
        namespace: "ada/../x",
        job: "6b06ee43b6a90bbe997d9672",
      }),
    ).rejects.toThrow("That is not a job on Hugging Face.");
    await expect(
      server.mutation(api.engines.started, { ...at, namespace: "ada", job: "not a job" }),
    ).rejects.toThrow("That is not a job on Hugging Face.");
  });
});

/** A GPU of Ada's for a model, started on Hugging Face and answering. */
async function aRunningGpu(deployment: ReturnType<typeof world>, model: Id<"models">) {
  const server = asServer(deployment);
  const claimed = await server.mutation(api.engines.claim, {
    person: "ada",
    model,
    machines: MACHINES,
  });
  if (claimed.is !== "start") throw new Error("not told to start");
  const at = { person: "ada", engine: claimed.engine.id };
  await server.mutation(api.engines.started, {
    ...at,
    namespace: "ada-lovelace",
    job: "6b06ee43b6a90bbe997d9672",
  });
  await server.mutation(api.engines.answered, at);
  return claimed.engine.id;
}

describe("a person's GPUs, as they see them", () => {
  it("are listed for the person with the model, the machine, the price and since when, never a key", async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-11-25T12:00:00Z"));
    const deployment = world();
    const one = await aModel(deployment, "ada", "tiny/one");
    const two = await aModel(deployment, "ada", "tiny/two");
    const ada = asPerson(deployment, "ada");
    vi.setSystemTime(new Date("2026-11-25T12:00:30Z"));
    const claimed = await asServer(deployment).mutation(api.engines.claim, {
      person: "ada",
      model: one,
      machines: MACHINES,
    });
    if (claimed.is !== "start") throw new Error("not told to start");
    const starting = await ada.query(api.engines.mine, {});
    expect(starting).toEqual([
      {
        engine: claimed.engine.id,
        model: one,
        repo: "tiny/one",
        state: "starting",
        machine: "Nvidia T4",
        price: "$0.40 an hour",
        cents: 40,
        since: expect.any(Number),
        cap: null,
        spent: null,
      },
    ]);
    // Since when, as the clock stood when it was asked for.
    const since = (starting[0]?.since ?? 0) - Date.parse("2026-11-25T12:00:00Z");
    expect(since).toBeGreaterThanOrEqual(30_000);
    expect(since).toBeLessThan(31_000);
    expect(JSON.stringify(starting)).not.toContain(claimed.engine.key);
    // A claim nobody followed is not shown once it lapsed.
    vi.setSystemTime(new Date("2026-11-25T12:03:00Z"));
    expect(await ada.query(api.engines.mine, {})).toEqual([]);
    // One that runs is shown, and only one runs at a time.
    const engine = await aRunningGpu(deployment, one);
    expect(await ada.query(api.engines.mine, {})).toEqual([
      expect.objectContaining({ engine, model: one, state: "running" }),
    ]);
    await expect(
      asServer(deployment).mutation(api.engines.claim, {
        person: "ada",
        model: two,
        machines: MACHINES,
      }),
    ).rejects.toThrow(ONE_AT_A_TIME);
    // Nor is a GPU that ended.
    await asServer(deployment).mutation(api.engines.ended, {
      person: "ada",
      engine,
      why: "Nothing was asked of it.",
    });
    expect(await ada.query(api.engines.mine, {})).toEqual([]);
  });

  it("are never told of as running once their job could run no longer", async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-11-24T12:00:00Z"));
    const deployment = world();
    const server = asServer(deployment);
    const ada = asPerson(deployment, "ada");
    const model = await aModel(deployment);
    const engine = await aRunningGpu(deployment, model);
    const at = { person: "ada", model };

    // Within its limit, and the time its job may wait for a machine, it may run: it is told of.
    vi.setSystemTime(new Date("2026-11-24T18:29:00Z"));
    expect((await ada.query(api.engines.mine, {})).map((each) => each.engine)).toEqual([engine]);
    expect(await server.query(api.engines.shownFor, at)).toMatchObject({
      engine,
      state: "running",
    });
    expect(await server.query(api.engines.forModel, at)).toMatchObject({ id: engine });

    // Its job stopped by itself and nobody asked anything of it since: past its limit, the
    // records' "running" is not believed, in the window, to the agent or to the server's side.
    vi.setSystemTime(new Date("2026-11-24T18:31:00Z"));
    expect(await ada.query(api.engines.mine, {})).toEqual([]);
    expect(await server.query(api.engines.shownFor, at)).toBeNull();
    expect(await server.query(api.engines.forModel, at)).toBeNull();
    expect(await server.query(api.engines.answeringFor, { person: "ada" })).toEqual([]);
    vi.setSystemTime(new Date("2026-12-02T12:00:00Z"));
    expect(await ada.query(api.engines.mine, {})).toEqual([]);

    // The next to ask ends its record, with nothing to cancel and what it spent counted to its
    // limit, and starts a new one.
    const again = await server.mutation(api.engines.claim, { ...at, machines: MACHINES });
    if (again.is !== "start") throw new Error("not told to start again");
    expect(again.engine.id).not.toBe(engine);
    expect(await server.query(api.engines.cancelsFor, { person: "ada" })).toEqual([]);
    const ended = await deployment.run(async (ctx) => await ctx.db.get(engine));
    expect(ended).toMatchObject({
      state: "ended",
      endedAt: (ended?.claimedAt ?? 0) + AT_MOST_FOR * 1000,
      why: "Its job on Hugging Face reached its limit and ended by itself.",
    });
  });

  it("are the person's own: another person sees none of them, and the server's side and strangers none at all", async () => {
    const deployment = world();
    const model = await aModel(deployment);
    await aRunningGpu(deployment, model);
    expect(await asPerson(deployment, "bob", "Bob").query(api.engines.mine, {})).toEqual([]);
    await expect(asServer(deployment).query(api.engines.mine, {})).rejects.toThrow(
      "This is for a person, signed in to the window.",
    );
    await expect(asStranger(deployment).query(api.engines.mine, {})).rejects.toThrow(
      "This is for a person, signed in to the window.",
    );
  });
});

describe("a GPU under a yes with a cap", () => {
  const large = (deployment: ReturnType<typeof world>, person = "ada") =>
    aModelOf(deployment, 30_000_000_000, "large/model", person);
  const claimIt = (
    deployment: ReturnType<typeof world>,
    model: Id<"models">,
    machines = MACHINES,
  ) => asServer(deployment).mutation(api.engines.claim, { person: "ada", model, machines });
  const A100 = { flavor: "a100-large", machine: "Nvidia A100", cents: 250 };
  const at = (time: string) => vi.setSystemTime(new Date(`2026-11-30T${time}Z`));

  /** The person's yes to a GPU for work on the model that changes nothing, up to a cap. */
  async function aGpuYes(deployment: ReturnType<typeof world>, model: Id<"models">, cap = 500) {
    process.env.ENGINE_ON = "huggingface";
    // Where jobs run, the switch of charging is set by name (place.ts).
    process.env.PLAN_LIMIT = "off";
    // A sign-in from before 2026-12-07, which still holds the permission to start a job.
    await signedIn(deployment, "ada", "openid,profile,jobs");
    const request = await asServer(deployment).mutation(api.requests.askGpuFor, {
      person: "ada",
      model,
      gpu: A100,
      cap,
    });
    expect(await yesThroughAgent(deployment, request)).toEqual({ approved: true });
    return request;
  }

  /** Writes down that the job of a claimed GPU started on Hugging Face. */
  const startedJob = (deployment: ReturnType<typeof world>, engine: Id<"engines">) =>
    asServer(deployment).mutation(api.engines.started, {
      person: "ada",
      engine,
      namespace: "ada-lovelace",
      job: "6b06ee43b6a90bbe997d9672",
    });

  /** Writes down that a GPU's job is gone, where Hugging Face said so, and when it finished. */
  const gone = (deployment: ReturnType<typeof world>, engine: Id<"engines">, finished?: number) =>
    asServer(deployment).mutation(api.engines.ended, {
      person: "ada",
      engine,
      why: "Its job on Hugging Face ended.",
      gone: true,
      ...(finished === undefined ? {} : { at: finished }),
    });

  const spent = (deployment: ReturnType<typeof world>, request: Id<"requests">) =>
    deployment.run(async (ctx) => await spentUnder(ctx, request, Date.now()));

  it("is asked of the person with the machine, its price and the cap, for six hours", async () => {
    const deployment = world();
    const model = await large(deployment);
    process.env.ENGINE_ON = "huggingface";
    // Where jobs run, the switch of charging is set by name (place.ts).
    process.env.PLAN_LIMIT = "off";
    await signedIn(deployment, "ada", "openid,profile,jobs");
    const request = await asServer(deployment).mutation(api.requests.askGpuFor, {
      person: "ada",
      model,
      gpu: A100,
      cap: 500,
    });
    const shown = await read(await asPerson(deployment).query(api.requests.one, { request }));
    expect(shown).toMatchObject({
      action: "gpu",
      gpu: { machine: "Nvidia A100", price: "$2.50 an hour" },
      cap: "$5.00",
      for: GPU_FOR_LOOKING,
    });
    expect(GPU_FOR_LOOKING).toContain("within six hours of your yes, until the cap is spent");
    expect(LOOKING_LASTS).toBe(6 * 60 * 60 * 1000);
    // The agent is told how it is answered: in the person's words, or their app's form.
    const [listed] = await asServer(deployment).query(api.requests.waitingFor, { person: "ada" });
    expect(listed).toMatchObject({ id: request, action: "gpu", answeredIn: "agent" });
    // Nothing starts before the yes.
    expect((await claimIt(deployment, model)).is).toBe("asks");
    // A cap is more than nothing, and at most $10,000.
    for (const cap of [0, 1.5, 1_000_001]) {
      await expect(
        asServer(deployment).mutation(api.requests.askGpuFor, {
          person: "ada",
          model,
          gpu: A100,
          cap,
        }),
      ).rejects.toThrow("A cap is more than nothing");
    }
  });

  it("starts at any price under the yes, tagged with it, for as long as the rest of the cap buys", async () => {
    vi.useFakeTimers();
    at("12:00:00");
    const deployment = world();
    const model = await large(deployment);
    const request = await aGpuYes(deployment, model, 500);
    const claimed = await claimIt(deployment, model);
    if (claimed.is !== "start") throw new Error("not told to start");
    // $5.00 at $2.50 an hour buys two hours: less than the six any job runs at most.
    expect(claimed.engine).toMatchObject({
      flavor: "a100-large",
      price: "$2.50 an hour",
      atMostFor: 2 * 60 * 60,
    });
    const record = await deployment.run(async (ctx) => await ctx.db.get(claimed.engine.id));
    expect(record).toMatchObject({ request, atMostFor: 7200 });
    // Any price: a dearer machine than the one asked about starts under it too.
    await gone(deployment, claimed.engine.id);
    const dearer = MACHINES.map((each) =>
      each.flavor === "a100-large" ? { ...each, cents: 400 } : each,
    );
    const again = await claimIt(deployment, model, dearer);
    if (again.is !== "start") throw new Error("not told to start again");
    expect(again.engine).toMatchObject({ price: "$4.00 an hour", atMostFor: 4500 });
    // A large cap is held to the six hours any job runs at most.
    const roomy = await aModelOf(deployment, 30_000_000_000, "large/other");
    await aGpuYes(deployment, roomy, 1_000_000);
    await gone(deployment, again.engine.id);
    const long = await claimIt(deployment, roomy);
    if (long.is !== "start") throw new Error("not told to start the other");
    expect(long.engine.atMostFor).toBe(AT_MOST_FOR);
  });

  it("counts what every GPU under it spent, and starts nothing once the cap is spent", async () => {
    vi.useFakeTimers();
    at("12:00:00");
    const deployment = world();
    const model = await large(deployment);
    const request = await aGpuYes(deployment, model, 500);
    const first = await claimIt(deployment, model);
    if (first.is !== "start") throw new Error("not told to start");
    await startedJob(deployment, first.engine.id);
    // An hour on its job is gone: $2.50 of the $5.00 was spent.
    at("13:00:00");
    await gone(deployment, first.engine.id);
    expect(await spent(deployment, request)).toBe(250);
    const second = await claimIt(deployment, model);
    if (second.is !== "start") throw new Error("not told to start the second");
    expect(second.engine.atMostFor).toBe(3600);
    await startedJob(deployment, second.engine.id);
    // It runs its hour, and its job ends there: never counted past what it may run.
    at("15:00:00");
    await gone(deployment, second.engine.id);
    expect(await spent(deployment, request)).toBe(500);
    expect(await claimIt(deployment, model)).toEqual({
      is: "asks",
      why: "This GPU's yes has spent its cap: $5.00 of $5.00. Nothing more is started under it. A new yes, with its own cap, goes on.",
    });
    expect(await asServer(deployment).query(api.engines.forModel, { person: "ada", model })).toBe(
      null,
    );
  });

  it("starts nothing where the rest of the cap buys less than a minute", async () => {
    vi.useFakeTimers();
    at("12:00:00");
    const deployment = world();
    const model = await large(deployment);
    const request = await aGpuYes(deployment, model, 500);
    const first = await claimIt(deployment, model);
    if (first.is !== "start") throw new Error("not told to start");
    await startedJob(deployment, first.engine.id);
    // Hugging Face says its job finished 1 h 59 min after the claim: $4.96 spent, rounded up.
    at("14:30:00");
    await gone(deployment, first.engine.id, Date.parse("2026-11-30T13:59:00Z"));
    expect(await spent(deployment, request)).toBe(496);
    // Four cents buy 57 seconds of it.
    expect(LEAST_LEFT).toBe(60);
    const refused = await claimIt(deployment, model);
    expect(refused).toMatchObject({ is: "asks" });
    expect(refused.is === "asks" ? refused.why : "").toContain(
      "spent its cap: $4.96 of $5.00. Nothing more is started under it.",
    );
  });

  it("counts nothing for a claim no job followed", async () => {
    vi.useFakeTimers();
    at("12:00:00");
    const deployment = world();
    const model = await large(deployment);
    const request = await aGpuYes(deployment, model, 500);
    const first = await claimIt(deployment, model);
    if (first.is !== "start") throw new Error("not told to start");
    // Whoever was told to start it never did: hours later, the claim is ended with no job.
    at("15:00:00");
    const next = await claimIt(deployment, model);
    if (next.is !== "start") throw new Error("not told to start anew");
    expect(next.engine.id).not.toBe(first.engine.id);
    expect(await spent(deployment, request)).toBe(0);
    expect(next.engine.atMostFor).toBe(7200);
  });

  it("holds a yes to a GPU for six hours, and then nothing above the price starts", async () => {
    vi.useFakeTimers();
    at("12:00:00");
    const deployment = world();
    const model = await large(deployment);
    await aGpuYes(deployment, model, 500);
    at("18:00:01");
    const refused = await claimIt(deployment, model);
    expect(refused).toMatchObject({ is: "asks" });
    expect(refused.is === "asks" ? refused.why : "").toContain("(`gpu` with `cap`)");
  });

  it("is told to the person and their agent with the cap and what was spent", async () => {
    vi.useFakeTimers();
    at("12:00:00");
    const deployment = world();
    const model = await large(deployment);
    await aGpuYes(deployment, model, 500);
    const claimed = await claimIt(deployment, model);
    if (claimed.is !== "start") throw new Error("not told to start");
    await startedJob(deployment, claimed.engine.id);
    await asServer(deployment).mutation(api.engines.answered, {
      person: "ada",
      engine: claimed.engine.id,
    });
    at("12:30:00");
    const [mine] = await asPerson(deployment, "ada").query(api.engines.mine, {});
    expect(mine).toMatchObject({ machine: "Nvidia A100", cap: 500, spent: 125 });
    expect(
      await asServer(deployment).query(api.engines.shownFor, { person: "ada", model }),
    ).toEqual({
      engine: claimed.engine.id,
      state: "running",
      machine: "Nvidia A100",
      price: "$2.50 an hour",
      since: expect.any(Number),
      cap: 500,
      spent: 125,
    });
  });

  it("ends where Hugging Face says its job finished, never before its claim nor after now", async () => {
    vi.useFakeTimers();
    at("12:00:00");
    const deployment = world();
    const model = await large(deployment);
    const request = await aGpuYes(deployment, model, 1000);
    const first = await claimIt(deployment, model);
    if (first.is !== "start") throw new Error("not told to start");
    await startedJob(deployment, first.engine.id);
    at("13:00:00");
    // A time before its claim is taken as its claim: nothing was spent.
    await gone(deployment, first.engine.id, Date.parse("2026-11-30T11:00:00Z"));
    const ended = await deployment.run(async (ctx) => await ctx.db.get(first.engine.id));
    expect(ended?.endedAt).toBe(ended?.claimedAt);
    expect(await spent(deployment, request)).toBe(0);
    const second = await claimIt(deployment, model);
    if (second.is !== "start") throw new Error("not told to start the second");
    await startedJob(deployment, second.engine.id);
    at("13:30:00");
    // A time after now is taken as now.
    await gone(deployment, second.engine.id, Date.parse("2026-11-30T20:00:00Z"));
    const later = await deployment.run(async (ctx) => await ctx.db.get(second.engine.id));
    expect(later?.endedAt).toBe(Date.parse("2026-11-30T13:30:00Z"));
    expect(await spent(deployment, request)).toBe(125);
  });

  it("still waits for the one at a time", async () => {
    const deployment = world();
    const one = await aModel(deployment, "ada", "tiny/one");
    const model = await large(deployment);
    await aGpuYes(deployment, model, 500);
    const first = await aRunningGpu(deployment, one);
    await expect(claimIt(deployment, model)).rejects.toThrow(ONE_AT_A_TIME);
    await gone(deployment, first);
    expect((await claimIt(deployment, model)).is).toBe("start");
  });

  it("runs no work under a cap on a GPU started outside it: that one gives its place, its job named to be cancelled", async () => {
    vi.useFakeTimers();
    at("12:00:00");
    const deployment = world();
    const server = asServer(deployment);
    const model = await aModel(deployment);
    // A look started a GPU by itself, under no cap, and it still runs.
    const looked = await aRunningGpu(deployment, model);
    expect(await server.query(api.engines.forModel, { person: "ada", model })).toMatchObject({
      id: looked,
    });
    // Then the work on the model goes on under the person's yes with a cap: that GPU is not
    // handed out for it.
    const request = await aGpuYes(deployment, model, 500);
    expect(await server.query(api.engines.forModel, { person: "ada", model })).toBeNull();
    const claimed = await claimIt(deployment, model);
    if (claimed.is !== "start") throw new Error(`not told to start: ${JSON.stringify(claimed)}`);
    expect(claimed.engine.id).not.toBe(looked);
    const record = await deployment.run(async (ctx) => await ctx.db.get(claimed.engine.id));
    // $5.00 at $0.40 an hour buys more than the six hours any job runs at most.
    expect(record).toMatchObject({ request, atMostFor: AT_MOST_FOR });
    const gave = await deployment.run(async (ctx) => await ctx.db.get(looked));
    expect(gave).toMatchObject({ state: "ended" });
    expect(gave?.why).toContain("which this GPU was not started under");
    expect(await server.query(api.engines.cancelsFor, { person: "ada" })).toEqual([
      expect.objectContaining({ job: "6b06ee43b6a90bbe997d9672", namespace: "ada-lovelace" }),
    ]);
    // What it spent stays outside the cap; the one under the cap is the one handed out now.
    expect(await spent(deployment, request)).toBe(0);
    await startedJob(deployment, claimed.engine.id);
    expect(await server.query(api.engines.forModel, { person: "ada", model })).toMatchObject({
      id: claimed.engine.id,
    });
    expect((await claimIt(deployment, model)).is).toBe("there");
  });

  it("takes the place of the GPU it ends, toward the one at a time", async () => {
    const deployment = world();
    const model = await aModel(deployment, "ada", "tiny/model");
    await aRunningGpu(deployment, model);
    await aGpuYes(deployment, model, 500);
    const claimed = await claimIt(deployment, model);
    if (claimed.is !== "start") throw new Error(`not told to start: ${JSON.stringify(claimed)}`);
    // The job of the one that gave its place counts until the app has cancelled it: with the
    // new one gone again, another model still waits.
    await gone(deployment, claimed.engine.id);
    const other = await aModel(deployment, "ada", "tiny/other");
    await expect(claimIt(deployment, other)).rejects.toThrow(ONE_AT_A_TIME);
  });
});

describe("stopping a GPU", () => {
  it("is the person's word in the window, through the app: it ends, says so beside the model, and names the job", async () => {
    const deployment = world();
    const model = await aModel(deployment);
    const engine = await aRunningGpu(deployment, model);
    const ada = asPerson(deployment, "ada");
    const server = asServer(deployment);
    // The person has no way to end the record themselves: only the app, which cancels the
    // job on Hugging Face first (app/api/gpu/stop).
    expect(Object.keys(api.engines)).not.toContain("stop");
    expect(await server.mutation(api.engines.stopFor, { person: "ada", engine })).toEqual({
      job: "6b06ee43b6a90bbe997d9672",
      namespace: "ada-lovelace",
    });
    expect(await ada.query(api.engines.mine, {})).toEqual([]);
    expect(await server.query(api.engines.jobOf, { person: "ada", engine })).toBeNull();
    // The app cancelled the job before it said so: nothing is left owed.
    expect(await server.query(api.engines.cancelsFor, { person: "ada" })).toEqual([]);
    const one = await ada.query(api.models.one, { model });
    expect(one.lines.at(-1)).toMatchObject({
      by: "job",
      text: "The GPU for this model was stopped at your word: Nvidia T4, $0.40 an hour.",
    });
    // Stopped again, there is nothing left to stop.
    expect(await server.mutation(api.engines.stopFor, { person: "ada", engine })).toBeNull();
  });

  it("is the person's word through their agent too, by the server's side", async () => {
    const deployment = world();
    const model = await aModel(deployment);
    const engine = await aRunningGpu(deployment, model);
    const server = asServer(deployment);
    expect(await server.query(api.engines.jobOf, { person: "ada", engine })).toEqual({
      job: "6b06ee43b6a90bbe997d9672",
      namespace: "ada-lovelace",
    });
    expect(await server.mutation(api.engines.stopFor, { person: "ada", engine })).toEqual({
      job: "6b06ee43b6a90bbe997d9672",
      namespace: "ada-lovelace",
    });
    expect(await server.query(api.engines.shownFor, { person: "ada", model })).toBeNull();
  });

  it("names no job where none was started yet", async () => {
    const deployment = world();
    const model = await aModel(deployment);
    const claimed = await asServer(deployment).mutation(api.engines.claim, {
      person: "ada",
      model,
      machines: MACHINES,
    });
    if (claimed.is !== "start") throw new Error("not told to start");
    const engine = claimed.engine.id;
    expect(await asServer(deployment).query(api.engines.jobOf, { person: "ada", engine })).toEqual({
      job: null,
      namespace: null,
    });
    expect(
      await asServer(deployment).mutation(api.engines.stopFor, { person: "ada", engine }),
    ).toBeNull();
    // And whoever was told to start it is refused once it is ended.
    await expect(
      asServer(deployment).mutation(api.engines.started, {
        person: "ada",
        engine,
        namespace: "ada-lovelace",
        job: "6b06ee43b6a90bbe997d9672",
      }),
    ).rejects.toThrow("This GPU was not waiting to be started.");
  });

  it("is nobody else's: another person's GPU is refused, and a stranger reaches none", async () => {
    const deployment = world();
    const model = await aModel(deployment);
    const engine = await aRunningGpu(deployment, model);
    const server = asServer(deployment);
    await expect(server.mutation(api.engines.stopFor, { person: "bob", engine })).rejects.toThrow(
      "That GPU is not here.",
    );
    await expect(server.query(api.engines.jobOf, { person: "bob", engine })).rejects.toThrow(
      "That GPU is not here.",
    );
    await expect(
      asStranger(deployment).mutation(api.engines.stopFor, { person: "ada", engine }),
    ).rejects.toThrow("This is for LobotoRoboto's own side.");
    await expect(
      asPerson(deployment, "ada").mutation(api.engines.stopFor, { person: "ada", engine }),
    ).rejects.toThrow("This is for LobotoRoboto's own side.");
    await expect(
      asPerson(deployment, "ada").query(api.engines.jobOf, { person: "ada", engine }),
    ).rejects.toThrow("This is for LobotoRoboto's own side.");
    // It still runs.
    expect(await server.query(api.engines.jobOf, { person: "ada", engine })).not.toBeNull();
  });

  it("stops the work that only looks at the model, and that job does not take the model again", async () => {
    const deployment = world();
    const model = await aModel(deployment);
    const engine = await aRunningGpu(deployment, model);
    const server = asServer(deployment);
    const looking = { person: "ada", model, kind: "diagnose", run: "run-1", line: "Reading" };
    expect(await server.mutation(api.models.working, looking)).toBe(true);
    await server.mutation(api.engines.stopFor, { person: "ada", engine });
    const one = await asPerson(deployment, "ada").query(api.models.one, { model });
    expect(one.lines.at(-1)?.text).toBe(
      "The GPU for this model was stopped at your word: Nvidia T4, $0.40 an hour. The work " +
        "it was doing was stopped with it. Nothing of the model was changed.",
    );
    // The job that was at it is refused, and would start no GPU. Another may look.
    expect(await server.mutation(api.models.working, looking)).toBe(false);
    expect(await server.mutation(api.models.working, { ...looking, run: "run-2" })).toBe(true);
  });

  it("takes a change at work off the table, so its job keeps nothing and starts no other GPU", async () => {
    const deployment = world();
    const ada = asPerson(deployment, "ada");
    const server = asServer(deployment);
    const model = await aModel(deployment);
    const fact = await aDraft(deployment);
    const plan = await aPlan(deployment, model, fact);
    const request = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    await yes(ada, request);
    await server.mutation(internal.requests.use, { person: "ada", request, run: "run-0001" });
    expect(await server.query(api.requests.became, { person: "ada", request })).toBe("working");
    const engine = await aRunningGpu(deployment, model);

    await server.mutation(api.engines.stopFor, { person: "ada", engine });
    // Nothing lies on the table, and the job that comes back to it finds its work off.
    expect(await ada.query(api.table.on, { model })).toBeNull();
    expect(await server.query(api.requests.became, { person: "ada", request })).toBe("off");
    await expect(
      server.mutation(api.table.stage, {
        person: "ada",
        model,
        run: "run-0001",
        tensors: [aChange()],
        measures: MEASURES,
        checked: FOUND,
      }),
    ).rejects.toThrow();
    // The model is as it was: nothing was kept.
    expect(await server.query(api.commits.listFor, { person: "ada", model })).toEqual([]);
  });

  it("leaves a change that is staged where it lies", async () => {
    const deployment = world();
    const ada = asPerson(deployment, "ada");
    const server = asServer(deployment);
    const model = await aModel(deployment);
    const fact = await aDraft(deployment);
    const plan = await aPlan(deployment, model, fact);
    const request = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    await yes(ada, request);
    await server.mutation(internal.requests.use, { person: "ada", request, run: "run-0001" });
    await server.mutation(api.table.stage, {
      person: "ada",
      model,
      run: "run-0001",
      tensors: [aChange()],
      measures: MEASURES,
      checked: FOUND,
    });
    const engine = await aRunningGpu(deployment, model);
    await server.mutation(api.engines.stopFor, { person: "ada", engine });
    expect(await ada.query(api.table.on, { model })).toMatchObject({ state: "staged" });
    const one = await ada.query(api.models.one, { model });
    expect(one.lines.at(-1)?.text).toBe(
      "The GPU for this model was stopped at your word: Nvidia T4, $0.40 an hour.",
    );
  });
});

describe("a GPU's job is never forgotten while it may run", () => {
  const owed = (deployment: ReturnType<typeof world>) =>
    asServer(deployment).query(api.engines.cancelsFor, { person: "ada" });

  it("is left to be cancelled wherever its record is ended without the job being cancelled", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const one = await aModel(deployment, "ada", "tiny/one");
    const engine = await aRunningGpu(deployment, one);
    await server.mutation(api.engines.ended, { person: "ada", engine, why: "Not answering." });
    expect((await owed(deployment)).map(({ job, namespace }) => ({ job, namespace }))).toEqual([
      { job: "6b06ee43b6a90bbe997d9672", namespace: "ada-lovelace" },
    ]);
    // Where Hugging Face said the job is gone, nothing is owed. (The one owed is cancelled
    // first: until then it counts toward the one at a time.)
    const [cancel] = await owed(deployment);
    if (!cancel) throw new Error("nothing owed");
    await server.mutation(api.engines.cancelledFor, { person: "ada", cancel: cancel.id });
    const two = await aModel(deployment, "ada", "tiny/two");
    const gone = await aRunningGpu(deployment, two);
    await server.mutation(api.engines.ended, { person: "ada", engine: gone, why: "x", gone: true });
    expect(await owed(deployment)).toHaveLength(0);
  });

  it("counts toward the one at a time until it is cancelled, or could no longer run", async () => {
    vi.useFakeTimers();
    const deployment = world();
    const server = asServer(deployment);
    const two = await aModel(deployment, "ada", "tiny/two");
    const three = await aModel(deployment, "ada", "tiny/three");
    const second = await aRunningGpu(deployment, two);
    await server.mutation(api.engines.ended, { person: "ada", engine: second, why: "x" });
    const claim = () =>
      server.mutation(api.engines.claim, { person: "ada", model: three, machines: MACHINES });
    await expect(claim()).rejects.toThrow(ONE_AT_A_TIME);
    // Once the app has cancelled it, it no longer counts.
    const [cancel] = await owed(deployment);
    if (!cancel) throw new Error("nothing owed");
    await server.mutation(api.engines.cancelledFor, { person: "ada", cancel: cancel.id });
    expect((await claim()).is).toBe("start");
  });

  it("is dropped once it could no longer be running", async () => {
    vi.useFakeTimers();
    const deployment = world();
    const server = asServer(deployment);
    const two = await aModel(deployment, "ada", "tiny/two");
    const three = await aModel(deployment, "ada", "tiny/three");
    const second = await aRunningGpu(deployment, two);
    await server.mutation(api.engines.ended, { person: "ada", engine: second, why: "x" });
    vi.advanceTimersByTime(AT_MOST_FOR * 1000 + 1000);
    // The owed cancel that is too old is dropped.
    const claimed = await server.mutation(api.engines.claim, {
      person: "ada",
      model: three,
      machines: MACHINES,
    });
    expect(claimed.is).toBe("start");
    expect(await owed(deployment)).toEqual([]);
  });

  it("is written down by the app where it could not cancel a job the records no longer waited for", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const model = await aModel(deployment);
    const claimed = await server.mutation(api.engines.claim, {
      person: "ada",
      model,
      machines: MACHINES,
    });
    if (claimed.is !== "start") throw new Error("not told to start");
    const engine = claimed.engine.id;
    await server.mutation(api.engines.ended, { person: "ada", engine, why: "Stopped." });
    const job = { namespace: "ada-lovelace", job: "6b06ee43b6a90bbe997d9672" };
    await server.mutation(api.engines.oweCancel, { person: "ada", engine, ...job });
    // Said twice, it is one.
    await server.mutation(api.engines.oweCancel, { person: "ada", engine, ...job });
    expect((await owed(deployment)).map(({ job, namespace }) => ({ job, namespace }))).toEqual([
      job,
    ]);
    // Only for the person's own GPU, only for what is a job, and only by the server's side.
    await expect(
      server.mutation(api.engines.oweCancel, { person: "bob", engine, ...job }),
    ).rejects.toThrow("That GPU is not here.");
    await expect(
      server.mutation(api.engines.oweCancel, { person: "ada", engine, ...job, job: "nope" }),
    ).rejects.toThrow("That is not a job on Hugging Face.");
    await expect(
      asPerson(deployment).mutation(api.engines.oweCancel, { person: "ada", engine, ...job }),
    ).rejects.toThrow("This is for LobotoRoboto's own side.");
  });

  it("names the engines that answer now, and no other", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const one = await aModel(deployment, "ada", "tiny/one");
    const claimed = await server.mutation(api.engines.claim, {
      person: "ada",
      model: one,
      machines: MACHINES,
    });
    if (claimed.is !== "start") throw new Error("not told to start");
    // One that is only on its way does not answer yet.
    expect(await server.query(api.engines.answeringFor, { person: "ada" })).toEqual([]);
    const at = { person: "ada", engine: claimed.engine.id };
    await server.mutation(api.engines.started, {
      ...at,
      namespace: "ada-lovelace",
      job: "6b06ee43b6a90bbe997d9672",
    });
    await server.mutation(api.engines.answered, at);
    const answering = await server.query(api.engines.answeringFor, { person: "ada" });
    expect(answering.map((each) => each.id)).toEqual([claimed.engine.id]);
    expect(await server.query(api.engines.answeringFor, { person: "bob" })).toEqual([]);
  });
});
