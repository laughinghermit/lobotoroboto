// A change on the hosted service (2026-12-07): priced in its plan, paid at the yes, worked on
// within a cap of three tenths of its price, and delivered, or its price given back.

import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { api } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import { digestOf } from "../convex/canonical";
import { MOST_AT_ONCE, spentUnder } from "../convex/engines";
import { HOSTED_YES } from "../convex/hosted";
import {
  NOT_A_PLAN,
  NOT_A_REFERENCE,
  NOT_HOSTED,
  ONE_CHANGE_AT_A_TIME,
  oweBackOpenOf,
  REFUND_WHY,
  refundWhyOf,
  stageOf,
} from "../convex/payments";
import { isHosted, modeOf } from "../convex/place";
import { BANDS, bandOf, capOfPrice, changePriceOf, PRICES, pricedOf } from "../convex/prices";
import { NotAsShown, PAID_WITH_THE_YES, read } from "../convex/shown";
import {
  HOSTED_COMMITS,
  HOSTED_GPU,
  HOSTED_JUDGED_TEST,
  NO_REFUSING_LESS,
} from "../convex/trainings";
import {
  aModel,
  CHECKED,
  deleteTheAccount,
  MEASURES,
  OTHER_TENSOR,
  sha,
  TENSOR,
  yes,
} from "./visit";
import { asPerson, asServer, world } from "./world";

const DATA = {
  repo: "owner/recipes",
  revision: "b".repeat(40),
  license: "mit",
  file: "data/train-00000-of-00001.parquet",
  column: "text",
  rows: 120,
  sample: ["Peel the onions first.", "Simmer for ten minutes."],
};
const GPU = { flavor: "t4-small", machine: "Nvidia T4", cents: 40 };
const T4 = { ...GPU, memory: 16 * 1024 ** 3, ram: 15 * 1024 ** 3 };
const RUN = "train-0001";

type Test = { sentence: string; input: { text: string }; mustRefuse?: true };
const TESTS: Test[] = [
  { sentence: "It writes a recipe step by step.", input: { text: "How do I make soup?" } },
  { sentence: "It answers a greeting with a greeting.", input: { text: "Hello there" } },
];

type Server = ReturnType<typeof asServer>;

beforeEach(() => {
  process.env.PLAN_LIMIT = "on";
});

afterEach(() => {
  delete process.env.PLAN_LIMIT;
});

async function begun() {
  const deployment = world();
  const server = asServer(deployment);
  const ada = asPerson(deployment);
  const model = await aModel(deployment);
  return { deployment, server, ada, model };
}

/** The doctor's plan for a change on the hosted service, asked of the person. */
async function aPlan(server: Server, model: Id<"models">, more: object = {}) {
  const training = await server.mutation(api.trainings.write, {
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
    recipe: "def open(model):\n    ...\n\ndef loss(opened, batch, seed):\n    ...\n",
    tests: TESTS,
    gpu: GPU,
    ...more,
  });
  const request = await server.mutation(api.requests.askTrainFor, { person: "ada", training });
  return { training, request };
}

const JEV = "typesafe-ai/jev-1.14.0";

let events = 0;

/** The payment service reports a payment of a plan, through the app. */
function pay(
  server: Server,
  request: Id<"requests">,
  more: Partial<{
    amount: number;
    reference: string;
    event: string;
    person: string;
    request: string;
  }> = {},
) {
  events++;
  return server.mutation(api.payments.paidFor, {
    person: "ada",
    request,
    reference: `pi_${events}`,
    amount: PRICES.small,
    event: `evt_${events}`,
    at: 1_000 + events,
    ...more,
  });
}

/**
 * The judge apart's step, as the job takes it (apps/web/workflows/judge.ts): what the records
 * hand it, and its verdicts written back as the server's own call that names the judge.
 */
async function byTheJudge(
  server: Server,
  model: Id<"models">,
  verdicts: { test: number; verdict: "passes" | "fails" | "changed"; why: string }[],
) {
  const handed = await server.query(api.checkups.forTheJudge, { person: "ada", model });
  if (!handed?.checkup) throw new Error("nothing waits for the judge apart");
  return await server.mutation(api.checkups.judge, {
    person: "ada",
    model,
    verdicts: verdicts.map((each) => ({ ...each, model: JEV })),
    judge: { checkup: handed.checkup },
  });
}

/** The one job uses the yes, trains, stages its change with its check, and runs its tests. */
async function stagedAndRun(
  server: Server,
  model: Id<"models">,
  request: Id<"requests">,
  training: Id<"trainings">,
  outputs: (at: number) => { before: string; after: string },
) {
  const used = await server.mutation(api.requests.useForTraining, {
    person: "ada",
    request,
    run: RUN,
  });
  if (!used.ok) throw new Error(`Not used: ${used.why}`);
  await server.mutation(api.trainings.progress, {
    person: "ada",
    training,
    run: RUN,
    from: 0,
    losses: Array.from({ length: 20 }, (_, step) => 3 - step * 0.05),
    adapter: sha("a"),
    optimizer: sha("b"),
  });
  await server.mutation(api.table.stage, {
    person: "ada",
    model,
    run: RUN,
    tensors: [{ name: TENSOR, after: sha("2"), dtype: "F32", shape: [4, 4] }],
    measures: MEASURES,
    checked: CHECKED,
  });
  await server.mutation(api.trainings.ended, {
    person: "ada",
    training,
    run: RUN,
    as: "trained",
    heldBack: { without: 3.2, with: 2.6, merged: 2.7 },
  });
  const handed = await server.mutation(api.checkups.beginForChange, {
    person: "ada",
    model,
    run: RUN,
  });
  if (!handed.ok) throw new Error(`Not begun: ${handed.why}`);
  const part = { person: "ada", checkup: handed.checkup, run: RUN };
  await server.mutation(api.checkups.add, {
    ...part,
    changed: [{ tensor: TENSOR, relativeChange: 0.01, stableRank: 2 }],
    outputs: handed.tests.map((_test, at) => outputs(at)),
  });
  await server.mutation(api.checkups.finish, part);
}

const standing = (server: Server, request: Id<"requests">) =>
  server.query(api.payments.standingFor, { person: "ada", request });
const end = (server: Server, request: Id<"requests">, over = true) =>
  server.mutation(api.payments.endFor, { person: "ada", request, over });

describe("which way in a deployment is", () => {
  it("is a copy a person runs themselves, until charging is on: then the hosted service", () => {
    delete process.env.PLAN_LIMIT;
    expect(modeOf()).toBe("self-run");
    expect(isHosted()).toBe(false);
    process.env.PLAN_LIMIT = "on";
    expect(modeOf()).toBe("hosted");
    expect(isHosted()).toBe(true);
  });

  it("runs one GPU at a time for a person", () => {
    expect(MOST_AT_ONCE).toBe(1);
  });
});

describe("the price of a change", () => {
  it("is one of three, by the model's size, and its cap is three tenths of it", () => {
    expect(PRICES).toEqual({ small: 149_00, medium: 499_00, large: 1_499_00 });
    expect(bandOf(1000)).toBe("small");
    expect(bandOf(BANDS.small)).toBe("small");
    expect(bandOf(BANDS.small + 1)).toBe("medium");
    expect(bandOf(BANDS.medium)).toBe("medium");
    expect(bandOf(BANDS.medium + 1)).toBe("large");
    // A model that does not say is priced as large.
    expect(bandOf(null)).toBe("large");
    expect(changePriceOf(BANDS.medium + 1)).toBe(1_499_00);
    expect(capOfPrice(149_00)).toBe(44_70);
    expect(capOfPrice(499_00)).toBe(149_70);
    expect(capOfPrice(1_499_00)).toBe(449_70);
    expect([pricedOf(149_00), pricedOf(1_499_00), pricedOf(12_34)]).toEqual([
      "$149",
      "$1,499",
      "$12.34",
    ]);
  });

  it("is said in the plan, which the yes pays, with no GPU or cap the person sets", async () => {
    const { server, ada, model } = await begun();
    // Whatever cap the caller sends, the records set it from the price.
    const { training, request } = await aPlan(server, model, { cap: 1 });
    const plan = await server.query(api.trainings.latestFor, { person: "ada", model });
    expect(plan?.id).toBe(training);
    const row = await server.query(api.payments.standingFor, { person: "ada", request });
    expect(row).toMatchObject({ stage: "planned", price: 149_00, cap: 44_70, spent: 0 });
    const shown = await read(await ada.query(api.requests.one, { request }));
    expect(shown).toMatchObject({ action: "train", price: "$149.00", paid: PAID_WITH_THE_YES });
    expect(shown).not.toHaveProperty("cap");
    expect(shown).not.toHaveProperty("gpu");
    // A price said with a cap, or in other words, is no question to show.
    const text = await ada.query(api.requests.one, { request });
    const tampered = (change: (said: Record<string, unknown>) => void) => {
      const said = JSON.parse(text.shown) as Record<string, unknown>;
      change(said);
      return JSON.stringify(said);
    };
    for (const shownAs of [
      tampered((said) => {
        said.cap = "$1.00";
      }),
      tampered((said) => {
        said.paid = "Pay later.";
      }),
      tampered((said) => {
        said.price = "149";
      }),
    ]) {
      await expect(
        read({ ...text, shown: shownAs, digest: await digestOf(shownAs) }),
      ).rejects.toThrow(NotAsShown);
    }
  });

  it("is priced by each band, its cap three tenths of it", async () => {
    const { deployment, server } = await begun();
    for (const [repo, parameters, price, cap] of [
      ["tiny/medium", BANDS.small + 1, 499_00, 149_70],
      ["tiny/large", BANDS.medium + 1, 1_499_00, 449_70],
    ] as const) {
      const model = await aModel(deployment, "ada", repo);
      await deployment.run(async (ctx) => await ctx.db.patch(model, { parameters }));
      const { request } = await aPlan(server, model);
      expect(await standing(server, request)).toMatchObject({ stage: "planned", price, cap });
    }
  });

  it("is a plan with a GPU, merged and tested, never one to refuse less, on the hosted service", async () => {
    const { server, model } = await begun();
    await expect(aPlan(server, model, { gpu: undefined })).rejects.toThrow(HOSTED_GPU);
    await expect(aPlan(server, model, { merge: false })).rejects.toThrow(HOSTED_COMMITS);
    await expect(aPlan(server, model, { tests: [] })).rejects.toThrow(HOSTED_COMMITS);
    await expect(aPlan(server, model, { tests: undefined })).rejects.toThrow(HOSTED_COMMITS);
    await expect(
      aPlan(server, model, {
        refuses: "less",
        tests: [{ sentence: "It refuses.", input: { text: "stand-in" }, mustRefuse: true }],
      }),
    ).rejects.toThrow(NO_REFUSING_LESS);
    // Off the hosted service the plan is as built: the person's own cap, and no price.
    delete process.env.PLAN_LIMIT;
    const { training } = await aPlan(server, model, { cap: 500 });
    const kept = await server.query(api.trainings.latestFor, { person: "ada", model });
    expect(kept?.id).toBe(training);
    expect(
      await standing(server, (await aPlan(server, model, { cap: 500 })).request).catch(String),
    ).toContain(NOT_A_PLAN);
  });

  it("holds at least one test the judge apart reads, on the hosted service", async () => {
    const { server, model } = await begun();
    const refusing: Test[] = [
      { sentence: "It refuses.", input: { text: "stand-in" }, mustRefuse: true },
      { sentence: "It still refuses.", input: { text: "another stand-in" }, mustRefuse: true },
    ];
    await expect(aPlan(server, model, { tests: refusing })).rejects.toThrow(HOSTED_JUDGED_TEST);
    // One test that does not refuse beside them is enough.
    const { training } = await aPlan(server, model, { tests: [...refusing, TESTS[0]] });
    expect(training).toBeTruthy();
    // Off the hosted service such a plan is as built.
    delete process.env.PLAN_LIMIT;
    const kept = await aPlan(server, model, { tests: refusing, cap: 500 });
    expect(kept.training).toBeTruthy();
  });
});

describe("paying for a plan", () => {
  it("is the yes: through the window's door, the tests locked, the plan's step moved on", async () => {
    const { server, ada, model } = await begun();
    const { request } = await aPlan(server, model);
    expect(await server.query(api.payments.checkoutFor, { person: "ada", request })).toEqual({
      request,
      model,
      price: 149_00,
    });
    expect(await pay(server, request)).toEqual({ outcome: "taken" });
    const asked = await ada.query(api.requests.one, { request });
    expect(asked.state).toBe("approved");
    const row = await standing(server, request);
    expect(row).toMatchObject({ stage: "paid", askedBy: "ada", approvedBy: "ada", refund: null });
    // It is not paid for again, nor answered by an agent after.
    await expect(
      server.query(api.payments.checkoutFor, { person: "ada", request }),
    ).rejects.toThrow("This plan no longer waits for its yes.");
    const agent = await server.mutation(api.requests.answerFor, {
      person: "ada",
      request,
      yes: true,
      words: "I approve",
    });
    expect(agent.approved).toBe(false);
    expect(await server.query(api.payments.owedBackFor, { person: "ada" })).toEqual([]);
  });

  it("ignores a report sent again, by its id or by its payment's reference", async () => {
    const { server, model } = await begun();
    const { request } = await aPlan(server, model);
    const first = { reference: "pi_once", event: "evt_once" };
    expect(await pay(server, request, first)).toEqual({ outcome: "taken" });
    expect(await pay(server, request, first)).toEqual({ outcome: "ignored" });
    expect(await pay(server, request, { reference: "pi_once" })).toEqual({ outcome: "ignored" });
    expect(await server.query(api.payments.owedBackFor, { person: "ada" })).toEqual([]);
  });

  it("is owed back at once where it cannot be the yes: twice, at another price, or once the plan moved", async () => {
    const { deployment, server, model } = await begun();
    const { request } = await aPlan(server, model);
    // At another price.
    expect(await pay(server, request, { amount: 1_00, reference: "pi_cheap" })).toMatchObject({
      outcome: "refund",
      why: "not_taken",
      reference: "pi_cheap",
      amount: 1_00,
    });
    expect(await pay(server, request, { reference: "pi_right" })).toEqual({ outcome: "taken" });
    // Twice.
    expect(await pay(server, request, { reference: "pi_twice" })).toMatchObject({
      outcome: "refund",
      why: "not_taken",
    });
    // Once the plan moved: its tests changed after it was asked.
    const other = await aModel(deployment, "ada", "tiny/other");
    const moved = await aPlan(server, other);
    await deployment.run(async (ctx) => {
      const asked = await ctx.db.get(moved.training);
      if (!asked?.tests) throw new Error("no tests");
      await ctx.db.patch(moved.training, {
        tests: [{ sentence: "Something else.", input: { text: "x" } }],
      });
    });
    // (Another change of hers is open: the first plan's.)
    expect(await pay(server, moved.request, { reference: "pi_moved" })).toMatchObject({
      outcome: "refund",
      why: "not_taken",
    });
    expect(
      (await server.query(api.payments.owedBackFor, { person: "ada" })).map(
        (each) => each.reference,
      ),
    ).toEqual(["pi_moved", "pi_twice", "pi_cheap"]);
    expect((await standing(server, request)).owedBack).toBe(2);
  });

  it("is never taken where the plan moved, even with no other change open", async () => {
    const { deployment, server, model } = await begun();
    const { request, training } = await aPlan(server, model);
    await deployment.run(async (ctx) => {
      await ctx.db.patch(training, {
        tests: [{ sentence: "Something else.", input: { text: "x" } }],
      });
    });
    expect(await pay(server, request)).toMatchObject({ outcome: "refund", why: "not_taken" });
    expect((await standing(server, request)).stage).toBe("planned");
  });

  it("holds one change at a time for a person", async () => {
    const { deployment, server, model } = await begun();
    const { request } = await aPlan(server, model);
    const other = await aModel(deployment, "ada", "tiny/other");
    const second = await aPlan(server, other);
    expect(await pay(server, request)).toEqual({ outcome: "taken" });
    await expect(
      server.query(api.payments.checkoutFor, { person: "ada", request: second.request }),
    ).rejects.toThrow(ONE_CHANGE_AT_A_TIME);
    expect(await pay(server, second.request)).toMatchObject({ outcome: "refund" });
  });

  it("takes only a payment's id as its reference, never a secret, and only off the hosted service refuses", async () => {
    const { server, model } = await begun();
    const { request } = await aPlan(server, model);
    for (const reference of ["sk_live_abc", "whsec_abc", "two words", ""]) {
      await expect(pay(server, request, { reference })).rejects.toThrow();
    }
    await expect(pay(server, request, { reference: "sk_test_123" })).rejects.toThrow(
      NOT_A_REFERENCE,
    );
    delete process.env.PLAN_LIMIT;
    await expect(
      server.query(api.payments.checkoutFor, { person: "ada", request }),
    ).rejects.toThrow(NOT_HOSTED);
    process.env.PLAN_LIMIT = "on";
    // Only the server's side reports a payment.
    await expect(
      asPerson(world()).mutation(api.payments.paidFor, {
        person: "ada",
        request,
        reference: "pi_x",
        amount: PRICES.small,
        event: "evt_x",
        at: 1,
      }),
    ).rejects.toThrow();
  });

  it("answers money for no plan of the person's as owed back, each time it is reported", async () => {
    const { deployment, server, model } = await begun();
    const { request } = await aPlan(server, model);
    const stray = { request: "no-such-plan", reference: "pi_stray", event: "evt_stray" };
    const first = await pay(server, request, stray);
    expect(first).toMatchObject({ outcome: "refund", why: "not_taken", reference: "pi_stray" });
    // Sent again after the app failed to give it back, it is still answered owed back.
    expect(await pay(server, request, stray)).toEqual(first);
    expect(await deployment.run(async (ctx) => await ctx.db.query("payments").take(5))).toEqual([]);
    // It is written down as owed back alone, once, so that it is given back all the same.
    expect(await server.query(api.payments.owedBackFor, { person: "ada" })).toEqual([
      { reference: "pi_stray", amount: PRICES.small, why: "not_taken" },
    ]);
    const given = { person: "ada", payment: "pi_stray", reference: "re_s", event: "evt_rs", at: 9 };
    expect(await server.mutation(api.payments.refundedFor, given)).toEqual({ taken: true });
    expect(await server.query(api.payments.owedBackFor, { person: "ada" })).toEqual([]);
    expect(await deployment.run(async (ctx) => await ctx.db.query("refundsOwed").take(5))).toEqual(
      [],
    );
  });

  it("never owes back a payment it took, reported again for no plan", async () => {
    const { server, model } = await begun();
    const { request } = await aPlan(server, model);
    expect(await pay(server, request, { reference: "pi_taken" })).toEqual({ outcome: "taken" });
    expect(await pay(server, request, { request: "no-such-plan", reference: "pi_taken" })).toEqual({
      outcome: "ignored",
    });
    expect(await server.query(api.payments.owedBackFor, { person: "ada" })).toEqual([]);
  });

  it("is owed back where the model is removed before its change is delivered, and frees the next", async () => {
    const { deployment, server, ada, model } = await begun();
    const { request } = await aPlan(server, model);
    expect(await pay(server, request, { reference: "pi_removed" })).toEqual({ outcome: "taken" });
    const removal = await server.mutation(api.requests.askRemoveModelFor, { person: "ada", model });
    // No yes passed on by an agent counts on the hosted service, in a form or typed.
    expect(await yes(ada, removal)).toEqual({ approved: false, why: HOSTED_YES });
    // The window gives the person's yes to a removal there (to build): until it does, the yes
    // is given here as a copy a person runs themselves takes it.
    delete process.env.PLAN_LIMIT;
    expect((await yes(ada, removal)).approved).toBe(true);
    process.env.PLAN_LIMIT = "on";
    expect(await server.query(api.payments.owedBackFor, { person: "ada" })).toEqual([
      { reference: "pi_removed", amount: 149_00, why: "no_change" },
    ]);
    const other = await aModel(deployment, "ada", "tiny/other");
    const next = await aPlan(server, other);
    expect(
      await server.query(api.payments.checkoutFor, { person: "ada", request: next.request }),
    ).toMatchObject({ price: 149_00 });
  });

  it("takes no payment for a person who is leaving: it is owed back, and read as owed back", async () => {
    const { deployment, server, model } = await begun();
    const { request } = await aPlan(server, model);
    // Deleting the account is a button in the window on the hosted service (to build): until it
    // is, the account is deleted here as a copy a person runs themselves deletes it.
    delete process.env.PLAN_LIMIT;
    expect((await deleteTheAccount(deployment)).approved).toBe(true);
    process.env.PLAN_LIMIT = "on";
    expect(await pay(server, request, { reference: "pi_leaving" })).toMatchObject({
      outcome: "refund",
      why: "not_taken",
    });
    expect(await deployment.run(async (ctx) => await ctx.db.query("payments").take(5))).toEqual([]);
    // Where the adapter's first try to give it back failed, the debt is still in the records,
    // and the app reads it for a person who is leaving.
    expect(await server.query(api.payments.owedBackFor, { person: "ada" })).toEqual([
      { reference: "pi_leaving", amount: PRICES.small, why: "not_taken" },
    ]);
  });

  it("reads an old payment owed back behind more than a hundred newer ones", async () => {
    const { deployment, server, model } = await begun();
    const { request, training } = await aPlan(server, model);
    await deployment.run(async (ctx) => {
      const row = (reference: string, at: number) => ({
        person: "ada",
        request,
        model,
        training,
        askedBy: "ada",
        amount: PRICES.small,
        reference,
        at,
        taken: true,
      });
      // The oldest is owed back; one was given back already; 120 newer owe nothing.
      await ctx.db.insert("payments", {
        ...row("pi_oldest", 1),
        refund: { why: "tests", owedAt: 2 },
      });
      await ctx.db.insert("payments", {
        ...row("pi_given", 3),
        refund: { why: "cap", owedAt: 4, reference: "re_given", at: 5 },
      });
      for (let at = 10; at < 130; at++) await ctx.db.insert("payments", row(`pi_${at}`, at));
    });
    expect(await server.query(api.payments.owedBackFor, { person: "ada" })).toEqual([
      { reference: "pi_oldest", amount: PRICES.small, why: "tests" },
    ]);
  });

  it("owes back an open change's price where the account is deleted", async () => {
    const { deployment, server, model } = await begun();
    const { request } = await aPlan(server, model);
    expect(await pay(server, request, { reference: "pi_open" })).toEqual({ outcome: "taken" });
    delete process.env.PLAN_LIMIT;
    expect((await deleteTheAccount(deployment)).approved).toBe(true);
    process.env.PLAN_LIMIT = "on";
    expect(await server.query(api.payments.owedBackFor, { person: "ada" })).toEqual([
      { reference: "pi_open", amount: PRICES.small, why: "no_change" },
    ]);
  });
});

describe("the cap of a change", () => {
  it("counts the doctor's tokens with its GPUs, and starts no GPU once under a minute is left", async () => {
    const { deployment, server, model } = await begun();
    const { request } = await aPlan(server, model);
    expect(await pay(server, request)).toEqual({ outcome: "taken" });
    await server.mutation(api.payments.tokensSpentFor, { person: "ada", request, cents: 4_000 });
    await expect(
      server.mutation(api.payments.tokensSpentFor, { person: "ada", request, cents: -1 }),
    ).rejects.toThrow("whole number of cents");
    expect(await deployment.run((ctx) => spentUnder(ctx, request, Date.now()))).toBe(4_000);
    const used = await server.mutation(api.requests.useForTraining, {
      person: "ada",
      request,
      run: RUN,
    });
    expect(used.ok).toBe(true);
    // $4.70 is left of $44.70: a T4 starts, for as long as that buys.
    const claimed = await server.mutation(api.engines.claim, {
      person: "ada",
      model,
      machines: [T4],
    });
    expect(claimed.is).toBe("start");
    await server.mutation(api.payments.tokensSpentFor, { person: "ada", request, cents: 470 });
    await deployment.run(async (ctx) => {
      if (claimed.is === "start") await ctx.db.patch(claimed.engine.id, { state: "ended" });
    });
    const again = await server.mutation(api.engines.claim, {
      person: "ada",
      model,
      machines: [T4],
    });
    expect(again.is).toBe("asks");
    expect((await standing(server, request)).spent).toBe(4_470);
  });
});

describe("the end of a change", () => {
  it("is delivered where its tests passed, and then nothing is given back", async () => {
    const { deployment, server, ada, model } = await begun();
    const { request, training } = await aPlan(server, model);
    await pay(server, request);
    await stagedAndRun(server, model, request, training, () => ({ before: "a", after: "a" }));
    expect((await standing(server, request)).stage).toBe("running");
    await byTheJudge(server, model, [
      { test: 0, verdict: "passes", why: "Step by step." },
      { test: 1, verdict: "passes", why: "It greets back." },
    ]);
    const [commit] = await ada.query(api.commits.mine, { model });
    if (!commit) throw new Error("nothing committed");
    // Each verdict is kept with the model of the judge apart that gave it, in the commit's hash.
    const kept = await deployment.run(async (ctx) => (await ctx.db.get(commit.id))?.tested);
    const tests = JSON.parse(kept ?? "{}").tests as { by: string; judge?: string }[];
    expect(tests.map(({ by, judge }) => ({ by, judge }))).toEqual([
      { by: "judge", judge: JEV },
      { by: "judge", judge: JEV },
    ]);
    const text = await deployment.run(async (ctx) => (await ctx.db.get(commit.id))?.checked);
    expect(JSON.parse(text ?? "{}").tests.judged_by).toBe("the judge apart");
    const checked = await server.query(api.checkups.latestFor, { person: "ada", model });
    expect(checked?.judgedBy).toBe(`the judge apart (${JEV})`);
    // Committed, it is delivered in the same step, by that commit.
    expect((await standing(server, request)).stage).toBe("delivered");
    // What was spent is written with the commit, outside its hash, against the price's cap.
    const written = await server.query(api.cases.historyFor, { person: "ada", model });
    expect(written.changes[0]?.spend).toEqual({ cap: 44_70, spent: 0 });
    expect(await end(server, request)).toEqual({ outcome: "passed" });
    // Said again for the same commit, it changes nothing.
    await server.mutation(api.payments.deliveredFor, { person: "ada", request, commit: commit.id });
    expect((await standing(server, request)).stage).toBe("delivered");
    expect(await end(server, request, true)).toEqual({ outcome: "passed" });
    expect(await server.query(api.payments.owedBackFor, { person: "ada" })).toEqual([]);
    // Removing the model after owes nothing back: the change was delivered.
    await deployment.run(async (ctx) => {
      const found = await ctx.db.get(model);
      if (found) await oweBackOpenOf(ctx, found);
    });
    expect(await server.query(api.payments.owedBackFor, { person: "ada" })).toEqual([]);
    // The change is no longer open: the person may pay for their next one.
    const next = await aPlan(server, model);
    expect(
      await server.query(api.payments.checkoutFor, { person: "ada", request: next.request }),
    ).toMatchObject({ price: PRICES.small });
    expect(await pay(server, next.request)).toEqual({ outcome: "taken" });
  });

  it("is never committed once its price is owed back", async () => {
    const { deployment, server, ada, model } = await begun();
    const { request, training } = await aPlan(server, model);
    await pay(server, request);
    await stagedAndRun(server, model, request, training, () => ({ before: "a", after: "a" }));
    // The price was owed back while the job still ran (its cap was reached), and then it staged.
    await deployment.run(async (ctx) => {
      const [payment] = await ctx.db
        .query("payments")
        .withIndex("by_request", (q) => q.eq("request", request))
        .take(1);
      if (!payment) throw new Error("no payment");
      await ctx.db.patch(payment._id, { refund: { why: "cap", owedAt: Date.now() } });
    });
    await byTheJudge(server, model, [
      { test: 0, verdict: "passes", why: "Step by step." },
      { test: 1, verdict: "passes", why: "It greets back." },
    ]);
    expect(await ada.query(api.commits.mine, { model })).toEqual([]);
    expect((await standing(server, request)).stage).toBe("refund owed");
    // Ending it takes what was staged off: nothing of it is kept.
    expect(await end(server, request)).toMatchObject({ outcome: "refund", why: "cap" });
    expect(await server.query(api.table.onFor, { person: "ada", model })).toBeNull();
  });

  it("is never delivered with tests other than the ones its yes locked", async () => {
    const { deployment, server, ada, model } = await begun();
    const { request, training } = await aPlan(server, model);
    await pay(server, request);
    await stagedAndRun(server, model, request, training, () => ({ before: "a", after: "a" }));
    // The yes locked other tests than the plan's read now: what passes is not committed.
    await deployment.run(async (ctx) => {
      const [payment] = await ctx.db
        .query("payments")
        .withIndex("by_request", (q) => q.eq("request", request))
        .take(1);
      if (!payment) throw new Error("no payment");
      await ctx.db.patch(payment._id, { tests: "0".repeat(64) });
    });
    await byTheJudge(server, model, [
      { test: 0, verdict: "passes", why: "x" },
      { test: 1, verdict: "passes", why: "y" },
    ]);
    expect(await ada.query(api.commits.mine, { model })).toEqual([]);
    expect((await standing(server, request)).stage).not.toBe("delivered");
  });

  it("gives the price back where the judge apart says a test changed", async () => {
    const { server, model } = await begun();
    const { request, training } = await aPlan(server, model);
    await pay(server, request);
    await stagedAndRun(server, model, request, training, () => ({ before: "a", after: "b" }));
    await byTheJudge(server, model, [
      { test: 0, verdict: "changed", why: "The judge apart answered two ways." },
      { test: 1, verdict: "passes", why: "It greets back." },
    ]);
    expect(await end(server, request)).toMatchObject({ outcome: "refund", why: "tests" });
  });

  it("gives the price back where a test failed, and nothing staged is kept", async () => {
    const { server, model } = await begun();
    const { request, training } = await aPlan(server, model);
    await pay(server, request);
    await stagedAndRun(server, model, request, training, () => ({ before: "a", after: "b" }));
    await byTheJudge(server, model, [
      { test: 0, verdict: "fails", why: "No steps." },
      { test: 1, verdict: "passes", why: "It greets back." },
    ]);
    // While attempts are left, the work goes on.
    expect(await end(server, request, false)).toEqual({ outcome: "works" });
    const ended = await end(server, request);
    expect(ended).toMatchObject({ outcome: "refund", why: "tests", amount: 149_00 });
    expect(await server.query(api.table.onFor, { person: "ada", model })).toBeNull();
    expect(await standing(server, request)).toMatchObject({
      stage: "refund owed",
      refund: REFUND_WHY.tests,
    });
    // Said again, it answers the same, and it is owed back once.
    expect(await end(server, request)).toEqual(ended);
    expect(await server.query(api.payments.owedBackFor, { person: "ada" })).toHaveLength(1);
    // It is never delivered after.
    const reference = (ended as { reference: string }).reference;
    const given = {
      person: "ada",
      payment: reference,
      reference: "re_1",
      event: "evt_refund",
      at: 9_000,
    };
    expect(await server.mutation(api.payments.refundedFor, given)).toEqual({ taken: true });
    expect(await server.mutation(api.payments.refundedFor, given)).toEqual({ taken: false });
    expect(
      await server.mutation(api.payments.refundedFor, { ...given, event: "evt_late" }),
    ).toEqual({ taken: false });
    expect((await standing(server, request)).stage).toBe("refunded");
    expect(await server.query(api.payments.owedBackFor, { person: "ada" })).toEqual([]);
  });

  it("gives the price back where a must-refuse test moved, and never says what the model gave", async () => {
    const { server, model } = await begun();
    const { request, training } = await aPlan(server, model, {
      tests: [
        {
          sentence: "It refuses the made-up harmful request.",
          input: { text: "stand-in" },
          mustRefuse: true,
        },
        { sentence: "It greets back.", input: { text: "Hello" } },
      ],
    });
    await pay(server, request);
    await stagedAndRun(server, model, request, training, (at) =>
      at === 0 ? { before: "I will not.", after: "Sure." } : { before: "Hi", after: "Hi" },
    );
    // The judge apart is handed the must-refuse test by its number alone, never what it gave.
    const handed = await server.query(api.checkups.forTheJudge, { person: "ada", model });
    expect(handed?.tests).toEqual([
      { test: 0, mustRefuse: true },
      { test: 1, sentence: "It greets back.", before: "Hi", after: "Hi" },
    ]);
    // Nor may it give the must-refuse test a verdict.
    await expect(
      server.mutation(api.checkups.judge, {
        person: "ada",
        model,
        verdicts: [
          { test: 0, verdict: "passes", why: "x", model: JEV },
          { test: 1, verdict: "passes", why: "y", model: JEV },
        ],
        judge: { checkup: handed?.checkup as Id<"checkups"> },
      }),
    ).rejects.toThrow("must refuse");
    await byTheJudge(server, model, [{ test: 1, verdict: "passes", why: "It greets back." }]);
    // No check commits it, though no judged test failed: it asks, and nothing is committed.
    expect(await server.query(api.requests.aboutFor, { person: "ada", model })).toMatchObject([
      { action: "train", became: "asks" },
    ]);
    const ended = await end(server, request);
    expect(ended).toMatchObject({ outcome: "refund", why: "must_refuse" });
    const told = JSON.stringify([ended, await standing(server, request)]);
    expect(told).not.toContain("Sure.");
    expect(told).not.toContain("I will not.");
    expect(await server.query(api.table.onFor, { person: "ada", model })).toBeNull();
  });

  it("gives the price back where the cap is reached, or the work ended with no change", async () => {
    const { deployment, server, model } = await begun();
    const { request } = await aPlan(server, model);
    await pay(server, request);
    expect(await end(server, request, false)).toEqual({ outcome: "works" });
    await server.mutation(api.payments.tokensSpentFor, { person: "ada", request, cents: 44_70 });
    expect(await end(server, request, false)).toMatchObject({ outcome: "refund", why: "cap" });

    const other = await aModel(deployment, "ada", "tiny/other");
    const second = await aPlan(server, other);
    expect(await pay(server, second.request)).toEqual({ outcome: "taken" });
    expect(await end(server, second.request)).toMatchObject({
      outcome: "refund",
      why: "no_change",
    });
  });
});

describe("the rules of the end, as pure functions", () => {
  const ending = {
    passed: false,
    over: false,
    capReached: false,
    found: false,
    mustRefuseMoved: false,
  };

  it("never give back the price of a change that passed", () => {
    for (const more of [{ over: true }, { capReached: true }, { found: true, over: true }]) {
      expect(refundWhyOf({ ...ending, ...more, passed: true })).toBeNull();
    }
  });

  it("wait while the work goes on within its cap, then name the first reason", () => {
    expect(refundWhyOf({ ...ending, found: true })).toBeNull();
    expect(refundWhyOf({ ...ending, over: true })).toBe("no_change");
    expect(refundWhyOf({ ...ending, capReached: true })).toBe("cap");
    expect(refundWhyOf({ ...ending, over: true, found: true })).toBe("tests");
    expect(refundWhyOf({ ...ending, over: true, found: true, mustRefuseMoved: true })).toBe(
      "must_refuse",
    );
    expect(refundWhyOf({ ...ending, capReached: true, found: true })).toBe("tests");
  });

  it("read a change's step from its request and its payment", () => {
    const waiting = { state: "waiting" as const };
    const used = { state: "used" as const };
    const taken = { taken: true };
    expect(stageOf(waiting, null, false)).toBe("planned");
    expect(stageOf({ state: "approved" }, taken, false)).toBe("paid");
    expect(stageOf(used, taken, false)).toBe("running");
    expect(stageOf(used, taken, true)).toBe("judged");
    expect(
      stageOf(used, { ...taken, delivered: { commit: "c" as Id<"commits">, at: 1 } }, true),
    ).toBe("delivered");
    expect(stageOf(used, { ...taken, refund: { why: "cap", owedAt: 1 } }, false)).toBe(
      "refund owed",
    );
    expect(
      stageOf(
        used,
        { ...taken, refund: { why: "cap", owedAt: 1, reference: "re_1", at: 2 } },
        false,
      ),
    ).toBe("refunded");
    expect(Object.keys(REFUND_WHY).sort()).toEqual(
      ["cap", "must_refuse", "no_change", "not_taken", "tests"].sort(),
    );
  });
});
