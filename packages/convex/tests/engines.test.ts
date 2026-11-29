import { afterEach, describe, expect, it, vi } from "vitest";
import { api, internal } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import {
  AN_ALLOWANCE_LASTS,
  AT_MOST_FOR,
  BY_ITSELF_UP_TO,
  IDLE_FOR,
  MOST_AT_ONCE,
  priceOf,
  roomFor,
  smallestThatFits,
} from "../convex/engines";
import { aChange, aDraft, aModel, aPlan, FOUND, MEASURES, REVISION, yes } from "./visit";
import { asPerson, asServer, asStranger, world } from "./world";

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
});

describe("which GPU a model gets", () => {
  it("is the cheapest one with room for it", () => {
    // SmolLM2-360M: a gigabyte and a half in 32 bits. The smallest machine there is.
    expect(smallestThatFits(of(361_821_120), MACHINES)?.flavor).toBe("t4-small");
    // Two billion parameters still fit the T4's 16 GB.
    expect(smallestThatFits(of(2_000_000_000), MACHINES)?.flavor).toBe("t4-small");
    // Three billion need more than 16 GB: the L4, which is cheaper than the A10G.
    expect(smallestThatFits(of(3_000_000_000), MACHINES)?.flavor).toBe("l4x1");
    // Seven and eight billion fit 48 GB, and nine billion do not.
    expect(smallestThatFits(of(7_000_000_000), MACHINES)?.flavor).toBe("l40sx1");
    expect(smallestThatFits(of(8_000_000_000), MACHINES)?.flavor).toBe("l40sx1");
    expect(smallestThatFits(of(9_000_000_000), MACHINES)?.flavor).toBe("a100-large");
  });

  it("has room in the machine's own memory too, where a model is opened first", () => {
    // 24 GB on the GPU would do, but 15 GB beside it would not hold the model once.
    const tight = MACHINES.filter((each) => each.flavor.startsWith("a10g"));
    expect(smallestThatFits(of(3_600_000_000), tight)?.flavor).toBe("a10g-large");
    // A little smaller, and the smaller machine's 15 GB hold it.
    expect(smallestThatFits(of(3_400_000_000), tight)?.flavor).toBe("a10g-small");
  });

  it("is none where no machine has room", () => {
    expect(smallestThatFits(of(70_000_000_000), MACHINES)).toBeNull();
    expect(smallestThatFits(of(361_821_120), [])).toBeNull();
  });

  it("is reckoned from a model's size where its parameters are not known", () => {
    // Taken to be stored in 16 bits: two bytes a parameter.
    expect(roomFor({ parameters: null, size: 2 * GB })).toEqual(roomFor(of(GB)));
    expect(roomFor(of(GB))).toEqual({ memory: 8 * GB, ram: 6 * GB });
  });

  it("has a price a person can read", () => {
    expect(priceOf(40)).toBe("$0.40 an hour");
    expect(priceOf(250)).toBe("$2.50 an hour");
  });
});

describe("a GPU for a person's model", () => {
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
    expect(await server.query(api.engines.shownFor, { person: "ada", model })).toEqual({
      engine: claimed.engine.id,
      state: "running",
      machine: "Nvidia T4",
      price: "$0.40 an hour",
      since: expect.any(Number),
    });

    // Gone, it is no longer found, and the next to ask is told to start a new one.
    await server.mutation(api.engines.ended, { ...at, why: "Nothing was asked of it." });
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

  it("does not start by itself above the price, and writes down only what it asks for", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const large = await aModelOf(deployment, 9_000_000_000, "large/model");
    const asked = await server.mutation(api.engines.claim, {
      person: "ada",
      model: large,
      machines: MACHINES,
    });
    expect(asked).toEqual({ is: "asks", machine: "Nvidia A100", price: "$2.50 an hour" });
    expect(await server.query(api.engines.forModel, { person: "ada", model: large })).toBeNull();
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

  it("is one for a model, and two at most for a person", async () => {
    const deployment = world();
    const server = asServer(deployment);
    expect(MOST_AT_ONCE).toBe(2);
    const one = await aModel(deployment, "ada", "tiny/one");
    const two = await aModel(deployment, "ada", "tiny/two");
    const three = await aModel(deployment, "ada", "tiny/three");
    const claim = (model: typeof one, person = "ada") =>
      server.mutation(api.engines.claim, { person, model, machines: MACHINES });
    expect((await claim(one)).is).toBe("start");
    expect((await claim(two)).is).toBe("start");
    await expect(claim(three)).rejects.toThrow("2 GPUs run for you already.");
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
    ).rejects.toThrow("No single GPU on Hugging Face has room for this model.");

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
    const engine = await aRunningGpu(deployment, one);
    vi.setSystemTime(new Date("2026-11-25T12:00:30Z"));
    const claimed = await asServer(deployment).mutation(api.engines.claim, {
      person: "ada",
      model: two,
      machines: MACHINES,
    });
    if (claimed.is !== "start") throw new Error("not told to start");
    const ada = asPerson(deployment, "ada");
    const mine = await ada.query(api.engines.mine, {});
    expect(mine).toEqual([
      {
        engine,
        model: one,
        repo: "tiny/one",
        state: "running",
        machine: "Nvidia T4",
        price: "$0.40 an hour",
        cents: 40,
        since: expect.any(Number),
      },
      {
        engine: claimed.engine.id,
        model: two,
        repo: "tiny/two",
        state: "starting",
        machine: "Nvidia T4",
        price: "$0.40 an hour",
        cents: 40,
        since: expect.any(Number),
      },
    ]);
    // Since when, as the clock stood when each was asked for.
    const [first, next] = mine.map((each) => each.since - Date.parse("2026-11-25T12:00:00Z"));
    expect(first).toBeGreaterThanOrEqual(0);
    expect(first).toBeLessThan(1000);
    expect(next).toBeGreaterThanOrEqual(30_000);
    expect(next).toBeLessThan(31_000);
    expect(JSON.stringify(mine)).not.toContain(claimed.engine.key);
    // A claim nobody followed is not shown once it lapsed, nor is a GPU that ended.
    vi.setSystemTime(new Date("2026-11-25T12:03:00Z"));
    expect((await ada.query(api.engines.mine, {})).map((each) => each.engine)).toEqual([engine]);
    await asServer(deployment).mutation(api.engines.ended, {
      person: "ada",
      engine,
      why: "Nothing was asked of it.",
    });
    expect(await ada.query(api.engines.mine, {})).toEqual([]);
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

describe("a GPU above the price that starts by itself", () => {
  const large = (deployment: ReturnType<typeof world>, person = "ada") =>
    aModelOf(deployment, 9_000_000_000, "large/model", person);
  const claimIt = (
    deployment: ReturnType<typeof world>,
    model: Id<"models">,
    machines = MACHINES,
  ) => asServer(deployment).mutation(api.engines.claim, { person: "ada", model, machines });

  it("is what the model needs, once work asked for it, and it is not allowed until the person presses", async () => {
    const deployment = world();
    const model = await large(deployment);
    const ada = asPerson(deployment, "ada");
    expect(await ada.query(api.engines.needs, { model })).toBeNull();
    expect((await claimIt(deployment, model)).is).toBe("asks");
    const needs = { machine: "Nvidia A100", price: "$2.50 an hour", cents: 250, allowed: false };
    expect(await ada.query(api.engines.needs, { model })).toEqual(needs);
    // Asked again, it is still one ask, at the price it is now.
    const dearer = MACHINES.map((each) =>
      each.flavor === "a100-large" ? { ...each, cents: 300 } : each,
    );
    expect(await claimIt(deployment, model, dearer)).toEqual({
      is: "asks",
      machine: "Nvidia A100",
      price: "$3.00 an hour",
    });
    expect(await ada.query(api.engines.needs, { model })).toMatchObject({ cents: 300 });
  });

  it("starts once the person allowed it, at the price they were shown, and only once", async () => {
    const deployment = world();
    const model = await large(deployment);
    const ada = asPerson(deployment, "ada");
    await claimIt(deployment, model);
    const allowed = await ada.mutation(api.engines.allow, { model, cents: 250 });
    expect(allowed).toMatchObject({ machine: "Nvidia A100", price: "$2.50 an hour" });
    expect(await ada.query(api.engines.needs, { model })).toMatchObject({ allowed: true });

    const started = await claimIt(deployment, model);
    if (started.is !== "start") throw new Error("not told to start");
    expect(started.engine).toMatchObject({ flavor: "a100-large", price: "$2.50 an hour" });
    // Used, and nothing more is asked while it runs.
    expect(await ada.query(api.engines.needs, { model })).toBeNull();

    // Once it is gone, the next start is asked for again: the press was for one.
    await asServer(deployment).mutation(api.engines.ended, {
      person: "ada",
      engine: started.engine.id,
      why: "Its job on Hugging Face ended.",
    });
    expect((await claimIt(deployment, model)).is).toBe("asks");
    expect(await ada.query(api.engines.needs, { model })).toMatchObject({ allowed: false });
  });

  it("is refused at a price other than the one shown, and does not hold for a price that changed after", async () => {
    const deployment = world();
    const model = await large(deployment);
    const ada = asPerson(deployment, "ada");
    await expect(ada.mutation(api.engines.allow, { model, cents: 250 })).rejects.toThrow(
      "This model does not need a larger GPU.",
    );
    await claimIt(deployment, model);
    await expect(ada.mutation(api.engines.allow, { model, cents: 180 })).rejects.toThrow(
      "The price is not the one shown: the GPU this model needs is now Nvidia A100, $2.50 an hour.",
    );
    await ada.mutation(api.engines.allow, { model, cents: 250 });
    // Hugging Face's price moves before the start: the press was not for this one.
    const dearer = MACHINES.map((each) =>
      each.flavor === "a100-large" ? { ...each, cents: 300 } : each,
    );
    expect((await claimIt(deployment, model, dearer)).is).toBe("asks");
    expect(await ada.query(api.engines.needs, { model })).toMatchObject({
      cents: 300,
      allowed: false,
    });
  });

  it("lapses fifteen minutes after the press", async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-11-25T12:00:00Z"));
    const deployment = world();
    const model = await large(deployment);
    const ada = asPerson(deployment, "ada");
    await claimIt(deployment, model);
    await ada.mutation(api.engines.allow, { model, cents: 250 });
    expect(AN_ALLOWANCE_LASTS).toBe(15 * 60 * 1000);
    vi.setSystemTime(new Date("2026-11-25T12:15:01Z"));
    expect(await ada.query(api.engines.needs, { model })).toMatchObject({ allowed: false });
    expect((await claimIt(deployment, model)).is).toBe("asks");
  });

  it("is allowed for one model only, by its own person only, and never by the server's side", async () => {
    const deployment = world();
    const model = await large(deployment);
    const other = await aModelOf(deployment, 9_000_000_000, "large/other");
    await claimIt(deployment, model);
    await claimIt(deployment, other);
    await asPerson(deployment, "ada").mutation(api.engines.allow, { model, cents: 250 });
    // The press for one model starts nothing for another.
    expect((await claimIt(deployment, other)).is).toBe("asks");
    // Another person cannot press for Ada's model, nor read what it needs.
    const bob = asPerson(deployment, "bob", "Bob");
    await expect(bob.mutation(api.engines.allow, { model: other, cents: 250 })).rejects.toThrow(
      "That model is not here.",
    );
    await expect(bob.query(api.engines.needs, { model: other })).rejects.toThrow(
      "That model is not here.",
    );
    // The server's side, which the agent's door is, cannot press at all, nor can a stranger.
    for (const caller of [asServer(deployment), asStranger(deployment)]) {
      await expect(
        caller.mutation(api.engines.allow, { model: other, cents: 250 }),
      ).rejects.toThrow("This is for a person, signed in to the window.");
    }
    expect((await claimIt(deployment, other)).is).toBe("asks");
  });

  it("still waits for two at most at once, and keeps the press for later", async () => {
    const deployment = world();
    const one = await aModel(deployment, "ada", "tiny/one");
    const two = await aModel(deployment, "ada", "tiny/two");
    const model = await large(deployment);
    await claimIt(deployment, model);
    await asPerson(deployment, "ada").mutation(api.engines.allow, { model, cents: 250 });
    await aRunningGpu(deployment, one);
    const second = await aRunningGpu(deployment, two);
    await expect(claimIt(deployment, model)).rejects.toThrow("2 GPUs run for you already.");
    // Its job ended by itself, and Hugging Face says it is gone.
    await asServer(deployment).mutation(api.engines.ended, {
      person: "ada",
      engine: second,
      why: "Nothing was asked of it.",
      gone: true,
    });
    expect((await claimIt(deployment, model)).is).toBe("start");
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
    // Where Hugging Face said the job is gone, nothing is owed.
    const two = await aModel(deployment, "ada", "tiny/two");
    const gone = await aRunningGpu(deployment, two);
    await server.mutation(api.engines.ended, { person: "ada", engine: gone, why: "x", gone: true });
    expect(await owed(deployment)).toHaveLength(1);
  });

  it("counts toward the two at once until it is cancelled, or could no longer run", async () => {
    vi.useFakeTimers();
    const deployment = world();
    const server = asServer(deployment);
    const one = await aModel(deployment, "ada", "tiny/one");
    const two = await aModel(deployment, "ada", "tiny/two");
    const three = await aModel(deployment, "ada", "tiny/three");
    await aRunningGpu(deployment, one);
    const second = await aRunningGpu(deployment, two);
    await server.mutation(api.engines.ended, { person: "ada", engine: second, why: "x" });
    const claim = () =>
      server.mutation(api.engines.claim, { person: "ada", model: three, machines: MACHINES });
    await expect(claim()).rejects.toThrow("2 GPUs run for you already.");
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
    const one = await aModel(deployment, "ada", "tiny/one");
    const two = await aModel(deployment, "ada", "tiny/two");
    const three = await aModel(deployment, "ada", "tiny/three");
    await aRunningGpu(deployment, one);
    const second = await aRunningGpu(deployment, two);
    await server.mutation(api.engines.ended, { person: "ada", engine: second, why: "x" });
    vi.advanceTimersByTime(AT_MOST_FOR * 1000 + 1000);
    // The first is still a record that runs: a claim that nobody followed is ended, and the
    // owed cancel that is too old is dropped.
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
    const two = await aModel(deployment, "ada", "tiny/two");
    const running = await aRunningGpu(deployment, one);
    await server.mutation(api.engines.claim, { person: "ada", model: two, machines: MACHINES });
    const answering = await server.query(api.engines.answeringFor, { person: "ada" });
    expect(answering.map((each) => each.id)).toEqual([running]);
    expect(await server.query(api.engines.answeringFor, { person: "bob" })).toEqual([]);
  });
});

describe("one press, one GPU", () => {
  const large = (deployment: ReturnType<typeof world>) =>
    aModelOf(deployment, 9_000_000_000, "large/model");
  const claimIt = (
    deployment: ReturnType<typeof world>,
    model: Id<"models">,
    machines = MACHINES,
  ) => asServer(deployment).mutation(api.engines.claim, { person: "ada", model, machines });

  it("a second press while the first holds does nothing more, and one GPU starts", async () => {
    const deployment = world();
    const model = await large(deployment);
    const ada = asPerson(deployment, "ada");
    await claimIt(deployment, model);
    await ada.mutation(api.engines.allow, { model, cents: 250 });
    await ada.mutation(api.engines.allow, { model, cents: 250 });
    const presses = await deployment.run(
      async (ctx) => await ctx.db.query("gpuAllowances").collect(),
    );
    expect(presses).toHaveLength(1);
    expect(presses[0]).toMatchObject({ flavor: "a100-large", cents: 250 });
    const started = await claimIt(deployment, model);
    if (started.is !== "start") throw new Error("not told to start");
    await asServer(deployment).mutation(api.engines.ended, {
      person: "ada",
      engine: started.engine.id,
      why: "x",
      gone: true,
    });
    // The press was used up by the one start: the next asks again.
    expect((await claimIt(deployment, model)).is).toBe("asks");
  });

  it("every press that holds for the model is used up by the one start", async () => {
    const deployment = world();
    const model = await large(deployment);
    const ada = asPerson(deployment, "ada");
    await claimIt(deployment, model);
    await ada.mutation(api.engines.allow, { model, cents: 250 });
    // The same press written twice, as by two windows at once.
    await deployment.run(async (ctx) => {
      await ctx.db.insert("gpuAllowances", {
        person: "ada",
        model,
        flavor: "a100-large",
        cents: 250,
        allowedAt: Date.now(),
      });
    });
    const started = await claimIt(deployment, model);
    if (started.is !== "start") throw new Error("not told to start");
    const presses = await deployment.run(
      async (ctx) => await ctx.db.query("gpuAllowances").collect(),
    );
    expect(presses.every((each) => each.usedAt !== undefined)).toBe(true);
  });

  it("a press for one machine does not start another machine at the same price", async () => {
    const deployment = world();
    const model = await large(deployment);
    const ada = asPerson(deployment, "ada");
    await claimIt(deployment, model);
    await ada.mutation(api.engines.allow, { model, cents: 250 });
    // Hugging Face now offers another machine, at the same price, as the smallest that fits.
    const other = MACHINES.filter((each) => each.flavor !== "a100-large").concat({
      flavor: "a100-other",
      machine: "Nvidia A100",
      memory: 80 * GB,
      ram: 142 * GB,
      cents: 250,
    });
    expect((await claimIt(deployment, model, other)).is).toBe("asks");
  });
});
