import { afterEach, describe, expect, it } from "vitest";
import { api, components, internal } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import { ENDED_WAITS, ONE_IS_FREE, PAID_UNTIL } from "../convex/subscriptions";
import { aFactSaid, aModel, aPlan, kept, REVISION, TENSOR, yes } from "./visit";
import { asPerson, asServer, asStranger, world } from "./world";

type World = ReturnType<typeof world>;

const GB = 1024 ** 3;
const MACHINES = [
  { flavor: "t4-small", machine: "Nvidia T4", memory: 16 * GB, ram: 15 * GB, cents: 40 },
];
const DATA = {
  repo: "owner/recipes",
  revision: "b".repeat(40),
  license: "mit",
  file: "data/train-00000-of-00001.parquet",
  column: "text",
  rows: 120,
  sample: ["Peel the onions first.", "Simmer for ten minutes."],
};

afterEach(() => {
  delete process.env.PLAN_LIMIT;
});

const MONTH = 30 * 24 * 60 * 60 * 1000;

/** A person as the sign-in's own records hold them: with an account. */
async function present(deployment: World, person: string) {
  await deployment.run(async (ctx) => {
    const where = [{ field: "userId", value: person }];
    if (await ctx.runQuery(components.betterAuth.adapter.findOne, { model: "account", where })) {
      return;
    }
    await ctx.runMutation(components.betterAuth.adapter.create, {
      input: {
        model: "account",
        data: {
          accountId: `hf-${person}`,
          providerId: "huggingface",
          userId: person,
          createdAt: 0,
          updatedAt: 0,
        },
      },
    });
  });
}

async function report(
  deployment: World,
  state: "paid" | "ended",
  until: number | null = state === "paid" ? Date.now() + MONTH : null,
  person = "ada",
) {
  await present(deployment, person);
  return await asServer(deployment).mutation(api.subscriptions.set, {
    person,
    state,
    until,
    reference: "sub_test_0001",
    at: Date.now(),
  });
}

function bring(deployment: World, repo: string, person = "ada") {
  return asServer(deployment).mutation(api.models.begin, {
    person,
    repo,
    revision: REVISION,
    license: null,
    family: "llama",
    parameters: 1000,
    size: 10,
  });
}

function aTraining(deployment: World, model: Id<"models">) {
  return asServer(deployment).mutation(api.trainings.write, {
    person: "ada",
    model,
    goal: "Teach it how recipes are written",
    name: "recipes",
    data: DATA,
    steps: 20,
    rank: 8,
    learningRate: "0.0002",
    merge: true,
    tensors: [TENSOR],
  });
}

const claim = (deployment: World, model: Id<"models">) =>
  asServer(deployment).mutation(api.engines.claim, { person: "ada", model, machines: MACHINES });

const look = (deployment: World, model: Id<"models">, run: string) =>
  asServer(deployment).mutation(api.models.working, {
    person: "ada",
    model,
    kind: "check-up",
    run,
    line: "At work",
  });

/**
 * A person who subscribed, brought two models and kept a change in the second, and whose
 * subscription then ended.
 */
async function ended(how: "state" | "until") {
  process.env.PLAN_LIMIT = "on";
  const deployment = world();
  const ada = asPerson(deployment);
  await report(deployment, "paid");
  const first = await aModel(deployment, "ada", "tiny/first");
  const second = await aModel(deployment, "ada", "tiny/second");
  const fact = await aFactSaid(deployment);
  const commit = await kept(deployment, ada, second, fact);
  // A yes to a change, given while it was paid for and not used yet.
  const plan = await aPlan(deployment, second, fact);
  const earlier = await asServer(deployment).mutation(internal.requests.askChangeFor, {
    person: "ada",
    plan,
  });
  expect(await yes(ada, earlier)).toMatchObject({ approved: true });
  if (how === "state") await report(deployment, "ended", Date.now() + 60_000);
  else await report(deployment, "paid", Date.now() - 1000);
  return { deployment, ada, first, second, fact, commit, earlier };
}

describe("the plan's switch", () => {
  it("off, limits nobody and says that nobody is limited", async () => {
    const deployment = world();
    const ada = asPerson(deployment);
    const first = await aModel(deployment, "ada", "tiny/first");
    const second = await aModel(deployment, "ada", "tiny/second");
    await aModel(deployment, "ada", "tiny/third");
    expect(await ada.query(api.subscriptions.mine, {})).toEqual({
      limited: false,
      paid: false,
      until: null,
      free: 1,
      models: 3,
      price: "$15 a month",
    });
    // Even with a subscription that ended, every model is worked on.
    await report(deployment, "ended");
    expect(await look(deployment, second, "look-0001")).toBe(true);
    expect(await claim(deployment, first)).toMatchObject({ is: "start" });
  });
});

describe("bringing a model, with the switch on", () => {
  it("refuses a second model to a person on the free plan, and not to one who pays", async () => {
    process.env.PLAN_LIMIT = "on";
    const deployment = world();
    await aModel(deployment, "ada", "tiny/first");
    await expect(bring(deployment, "tiny/second")).rejects.toThrow(ONE_IS_FREE);
    expect(ONE_IS_FREE).toBe(
      "One model is free. More models are $15 a month: subscribe in Settings.",
    );
    // Asking again for the one they have is no new model.
    await expect(bring(deployment, "tiny/first")).resolves.toBeDefined();
    // Someone else's models do not count toward theirs.
    await aModel(deployment, "bob", "tiny/bobs");

    await report(deployment, "paid", Date.now() + MONTH);
    await expect(bring(deployment, "tiny/second")).resolves.toBeDefined();
    const plan = await asPerson(deployment).query(api.subscriptions.mine, {});
    expect(plan).toMatchObject({ limited: true, paid: true, free: 1, models: 2 });
    expect(
      await asPerson(deployment, "bob", "Bob").query(api.subscriptions.mine, {}),
    ).toMatchObject({ limited: true, paid: false, until: null, models: 1 });
  });

  it("does not count a model that is going", async () => {
    process.env.PLAN_LIMIT = "on";
    const deployment = world();
    const ada = asPerson(deployment);
    const first = await aModel(deployment, "ada", "tiny/first");
    const request = await asServer(deployment).mutation(api.requests.askRemoveModelFor, {
      person: "ada",
      model: first,
    });
    expect(await yes(ada, request)).toMatchObject({ approved: true });
    await expect(bring(deployment, "tiny/second")).resolves.toBeDefined();
  });
});

describe.each(["state", "until"] as const)("a subscription that ended (by %s)", (how) => {
  it("keeps every model, and the first stays workable", async () => {
    const { deployment, ada, first, fact } = await ended(how);
    expect(await asServer(deployment).query(api.models.listFor, { person: "ada" })).toHaveLength(2);
    expect(await ada.query(api.subscriptions.mine, {})).toMatchObject({
      limited: true,
      paid: false,
      models: 2,
    });
    const plan = await aPlan(deployment, first, fact);
    await expect(
      asServer(deployment).mutation(internal.requests.askChangeFor, { person: "ada", plan }),
    ).resolves.toBeDefined();
    await expect(aTraining(deployment, first)).resolves.toBeDefined();
    const training = await aTraining(deployment, first);
    await expect(
      asServer(deployment).mutation(api.requests.askTrainFor, { person: "ada", training }),
    ).resolves.toBeDefined();
    expect(await look(deployment, first, "look-0001")).toBe(true);
    expect(await claim(deployment, first)).toMatchObject({ is: "start" });
  });

  it("refuses every kind of work on the others", async () => {
    const { deployment, second, fact, earlier } = await ended(how);
    const server = asServer(deployment);
    const plan = await aPlan(deployment, second, fact);
    await expect(
      server.mutation(internal.requests.askChangeFor, { person: "ada", plan }),
    ).rejects.toThrow(ENDED_WAITS);
    const training = await aTraining(deployment, second);
    await expect(
      server.mutation(api.requests.askTrainFor, { person: "ada", training }),
    ).rejects.toThrow(ENDED_WAITS);
    // A yes given before it ended is not used, and is left as it was.
    expect(
      await server.mutation(internal.requests.use, {
        person: "ada",
        request: earlier,
        run: "run-0002",
      }),
    ).toEqual({ ok: false, why: ENDED_WAITS });
    expect(
      await server.query(api.requests.state, { person: "ada", request: earlier }),
    ).toMatchObject({ state: "approved" });
    // No check-up, no examination, and no GPU.
    await expect(look(deployment, second, "look-0002")).rejects.toThrow(ENDED_WAITS);
    await expect(claim(deployment, second)).rejects.toThrow(ENDED_WAITS);
    await expect(
      server.query(api.engines.forModel, { person: "ada", model: second }),
    ).rejects.toThrow(ENDED_WAITS);
  });

  it("still lets the others be read, posted, undone and removed", async () => {
    const { deployment, ada, second, commit } = await ended(how);
    const server = asServer(deployment);
    await expect(ada.query(api.models.one, { model: second })).resolves.toMatchObject({
      repo: "tiny/second",
    });
    expect(
      (await server.query(api.cases.historyFor, { person: "ada", model: second })).changes,
    ).toHaveLength(1);

    // Posting, and the GPU that posting takes.
    const { request: posting } = await server.mutation(api.requests.askPublishFor, {
      person: "ada",
      model: second,
      namespace: "ada",
    });
    expect(await yes(ada, posting)).toMatchObject({ approved: true });
    const used = await server.mutation(api.requests.usePublish, {
      person: "ada",
      request: posting,
      run: "post-0001",
    });
    expect(used).toMatchObject({ ok: true });
    expect(await claim(deployment, second)).toMatchObject({ is: "start" });
    await server.mutation(api.publications.failed, {
      person: "ada",
      run: "post-0001",
      why: "Stopped for the test.",
    });

    const undo = await server.mutation(api.requests.askUndoFor, { person: "ada", commit });
    expect(await yes(ada, undo)).toMatchObject({ approved: true });

    const removal = await server.mutation(api.requests.askRemoveModelFor, {
      person: "ada",
      model: second,
    });
    expect(await yes(ada, removal)).toMatchObject({ approved: true });
  });

  it("does not fetch a failed one again, and fetches the first again", async () => {
    process.env.PLAN_LIMIT = "on";
    const deployment = world();
    const server = asServer(deployment);
    await report(deployment, "paid");
    // Two models brought while it was paid for, whose fetching failed.
    const first = await bring(deployment, "tiny/first");
    const second = await bring(deployment, "tiny/second");
    for (const model of [first, second]) {
      await server.mutation(api.models.failed, { person: "ada", model, line: "Stopped" });
    }
    if (how === "state") await report(deployment, "ended");
    else await report(deployment, "paid", Date.now() - 1000);
    const state = async (model: Id<"models">) =>
      (await deployment.run((ctx) => ctx.db.get(model)))?.state;
    // Asking for it again would start a GPU in the person's account: it waits.
    await expect(bring(deployment, "tiny/second")).rejects.toThrow(ENDED_WAITS);
    expect(await state(second)).toBe("failed");
    // The one the free plan holds is fetched again.
    await expect(bring(deployment, "tiny/first")).resolves.toBe(first);
    expect(await state(first)).toBe("fetching");
  });

  it("frees the one left once the person removes down to one", async () => {
    const { deployment, ada, first, second } = await ended(how);
    await expect(look(deployment, second, "look-0003")).rejects.toThrow(ENDED_WAITS);
    const removal = await asServer(deployment).mutation(api.requests.askRemoveModelFor, {
      person: "ada",
      model: first,
    });
    expect(await yes(ada, removal)).toMatchObject({ approved: true });
    expect(await look(deployment, second, "look-0003")).toBe(true);
  });
});

describe("who writes and reads a subscription", () => {
  it("only the server's side writes one, and the newest report wins", async () => {
    const deployment = world();
    await present(deployment, "ada");
    const ada = asPerson(deployment);
    const row = {
      person: "ada",
      state: "paid" as const,
      until: 5_000,
      reference: "sub_1",
      at: 100,
    };
    await expect(ada.mutation(api.subscriptions.set, row)).rejects.toThrow();
    await expect(asStranger(deployment).mutation(api.subscriptions.set, row)).rejects.toThrow();
    expect(await asServer(deployment).mutation(api.subscriptions.set, row)).toEqual({
      taken: true,
    });
    expect(
      await asServer(deployment).mutation(api.subscriptions.set, {
        ...row,
        state: "ended",
        until: 1_000,
        at: 200,
      }),
    ).toEqual({ taken: true });
    const rows = await deployment.run((ctx) => ctx.db.query("subscriptions").take(10));
    expect(rows).toHaveLength(1);
    expect(rows[0]).toMatchObject({ person: "ada", state: "ended", until: 1_000, at: 200 });
    await expect(
      asServer(deployment).mutation(api.subscriptions.set, { ...row, reference: "two\nlines" }),
    ).rejects.toThrow("one plain line");
    await expect(
      asServer(deployment).mutation(api.subscriptions.set, { ...row, until: 1.5 }),
    ).rejects.toThrow("milliseconds");
    await expect(
      asServer(deployment).mutation(api.subscriptions.set, { ...row, at: 1.5 }),
    ).rejects.toThrow("milliseconds");
  });

  it("takes a report by when it happened: an older one after a newer one changes nothing", async () => {
    const deployment = world();
    await present(deployment, "ada");
    const server = asServer(deployment);
    const ended = { person: "ada", state: "ended" as const, until: null, reference: "sub_1" };
    expect(await server.mutation(api.subscriptions.set, { ...ended, at: 2_000 })).toEqual({
      taken: true,
    });
    // The payment, reported late: it happened before the end, and is not taken.
    expect(
      await server.mutation(api.subscriptions.set, {
        ...ended,
        state: "paid",
        until: Date.now() + MONTH,
        at: 1_000,
      }),
    ).toEqual({ taken: false });
    const rows = await deployment.run((ctx) => ctx.db.query("subscriptions").take(10));
    expect(rows).toHaveLength(1);
    expect(rows[0]).toMatchObject({ state: "ended", until: null, at: 2_000 });
    // The same report sent again is taken again, and changes nothing either.
    expect(await server.mutation(api.subscriptions.set, { ...ended, at: 2_000 })).toEqual({
      taken: true,
    });
    expect(await deployment.run((ctx) => ctx.db.query("subscriptions").take(10))).toHaveLength(1);
  });

  it("refuses a report of paid that does not say until when", async () => {
    const deployment = world();
    await present(deployment, "ada");
    await expect(
      asServer(deployment).mutation(api.subscriptions.set, {
        person: "ada",
        state: "paid",
        until: null,
        reference: "sub_1",
        at: 1_000,
      }),
    ).rejects.toThrow(PAID_UNTIL);
    expect(await deployment.run((ctx) => ctx.db.query("subscriptions").take(10))).toEqual([]);
  });

  it("writes nothing for a person who is not there", async () => {
    const deployment = world();
    // No account of theirs in the sign-in's records: never signed in, or deleted.
    expect(
      await asServer(deployment).mutation(api.subscriptions.set, {
        person: "nobody",
        state: "paid",
        until: Date.now() + MONTH,
        reference: "sub_1",
        at: 1_000,
      }),
    ).toEqual({ taken: false });
    expect(await deployment.run((ctx) => ctx.db.query("subscriptions").take(10))).toEqual([]);
  });

  it("never reads another person's plan", async () => {
    process.env.PLAN_LIMIT = "on";
    const deployment = world();
    const until = Date.now() + MONTH;
    await report(deployment, "paid", until, "ada");
    const bob = asPerson(deployment, "bob", "Bob");
    expect(await bob.query(api.subscriptions.mine, {})).toMatchObject({ paid: false });
    expect(
      await asServer(deployment).query(api.subscriptions.mineFor, { person: "bob" }),
    ).toMatchObject({ paid: false });
    expect(
      await asServer(deployment).query(api.subscriptions.mineFor, { person: "ada" }),
    ).toMatchObject({ paid: true, until });
    // A person's own query takes no one else's name.
    await expect(
      bob.query(api.subscriptions.mine, { person: "ada" } as unknown as Record<string, never>),
    ).rejects.toThrow();
    await expect(bob.query(api.subscriptions.mineFor, { person: "ada" })).rejects.toThrow();
  });
});
