// What the hosted service refuses, whoever asks (docs/spec.md, sections 6, 9 and 10): no yes
// passed on by an agent, no commit anyway, no merge, no pull, no GPU or cap asked for, no
// verdicts from an agent, and no work that spends for a change that was not paid for. A copy a
// person runs themselves keeps its consent path as built.

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import { NO_JOBS } from "../convex/engines";
import {
  HOSTED_VERDICTS,
  HOSTED_YES,
  JUDGE_ONLY_HOSTED,
  NOT_ON_HOSTED,
  NOT_PAID,
} from "../convex/hosted";
import { isHosted, modeOf, SET_PLAN_LIMIT } from "../convex/place";
import { PRICES } from "../convex/prices";
import { aModel, inTheirForm, OTHER_TENSOR, TENSOR, yesThroughAgent } from "./visit";
import { asServer, signedIn, world } from "./world";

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

type Server = ReturnType<typeof asServer>;

beforeEach(() => {
  process.env.PLAN_LIMIT = "on";
});

afterEach(() => {
  delete process.env.PLAN_LIMIT;
  Reflect.deleteProperty(process.env, "ENGINE_ON");
  vi.useRealTimers();
});

async function begun() {
  const deployment = world();
  const server = asServer(deployment);
  const model = await aModel(deployment);
  return { deployment, server, model };
}

/** The doctor's plan for a change on the hosted service, asked of the person. */
async function aPlan(server: Server, model: Id<"models">) {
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
    tests: [
      { sentence: "It writes a recipe step by step.", input: { text: "How do I make soup?" } },
    ],
    gpu: GPU,
  });
  const request = await server.mutation(api.requests.askTrainFor, { person: "ada", training });
  return { training, request };
}

let events = 0;

/** The payment service reports the payment of a plan, through the app. */
function pay(server: Server, request: Id<"requests">) {
  events++;
  return server.mutation(api.payments.paidFor, {
    person: "ada",
    request,
    reference: `pi_hosted_${events}`,
    amount: PRICES.small,
    event: `evt_hosted_${events}`,
    at: 1_000 + events,
  });
}

/** An agent the person let in, as the records keep it: a call through the door names it. */
async function anAgent(deployment: ReturnType<typeof world>, person = "ada") {
  return (await deployment.run(async (ctx) => {
    const now = Date.now();
    return await ctx.db.insert("agentGrants", {
      person,
      client: "lrk_someclientofadas00000000",
      name: "Claude Code",
      resource: "https://lobotoroboto.invalid/api/mcp",
      letInAt: now,
      renewedAt: now,
      access: "a".repeat(64),
      accessUntil: now + 3_600_000,
      refresh: "b".repeat(64),
    });
  })) as string;
}

describe("the yes on the hosted service", () => {
  it("is never one an agent passes on, typed or in a form; a no still is", async () => {
    const { deployment, server, model } = await begun();
    const { request } = await aPlan(server, model);
    expect(await yesThroughAgent(deployment, request)).toEqual({
      approved: false,
      why: HOSTED_YES,
    });
    expect(await inTheirForm(deployment, request)).toEqual({ approved: false, why: HOSTED_YES });
    // Nothing was taken: the plan still waits for its payment.
    const standing = await server.query(api.payments.standingFor, { person: "ada", request });
    expect(standing.stage).toBe("planned");
    // A no is taken.
    const no = await server.mutation(api.requests.answerFor, {
      person: "ada",
      request,
      yes: false,
      words: "No, not now.",
    });
    expect(no.approved).toBe(false);
    const asked = await deployment.run(async (ctx) => await ctx.db.get(request));
    expect(asked?.state).toBe("denied");
  });

  it("is refused whatever it is to: a removal, an account's deletion", async () => {
    const { deployment, server, model } = await begun();
    const removal = await server.mutation(api.requests.askRemoveModelFor, { person: "ada", model });
    expect(await inTheirForm(deployment, removal)).toEqual({ approved: false, why: HOSTED_YES });
    const deletion = await server.mutation(api.requests.askDeleteAccountFor, { person: "ada" });
    expect(await inTheirForm(deployment, deletion)).toEqual({ approved: false, why: HOSTED_YES });
    // Off the hosted service the person's form answers them, as built.
    delete process.env.PLAN_LIMIT;
    expect((await inTheirForm(deployment, removal)).approved).toBe(true);
  });
});

describe("what the hosted service does not offer", () => {
  it("refuses committing anyway, merging, pulling, a change of a kind, and a GPU with a cap", async () => {
    const { deployment, server, model } = await begun();
    const other = await aModel(deployment, "ada", "tiny/other");
    await expect(
      server.mutation(api.requests.askKeepFor, { person: "ada", model }),
    ).rejects.toThrow(NOT_ON_HOSTED.keep);
    await expect(
      server.mutation(api.merges.planFor, { person: "ada", model, from: other, goal: "Merge" }),
    ).rejects.toThrow(NOT_ON_HOSTED.merge);
    await expect(
      server.mutation(api.requests.askPullFor, {
        person: "ada",
        model,
        revision: "c".repeat(40),
        files: [],
        merged: [],
      }),
    ).rejects.toThrow(NOT_ON_HOSTED.pull);
    await expect(
      server.mutation(api.requests.askPullInFor, {
        person: "ada",
        model,
        revision: "c".repeat(40),
        files: [],
        tensors: [],
        merged: [],
        told: null,
      }),
    ).rejects.toThrow(NOT_ON_HOSTED.pull);
    await expect(
      server.mutation(api.requests.askGpuFor, { person: "ada", model, gpu: GPU, cap: 500 }),
    ).rejects.toThrow(NOT_ON_HOSTED.gpu);
    const method = await deployment.run(
      async (ctx) =>
        await ctx.db.insert("methods", {
          person: "ada",
          model,
          at: null,
          goal: "A change of a kind",
          state: "planned",
          settings: { kind: "refuse_more", strength: 1 },
        }),
    );
    await expect(
      server.mutation(api.requests.askMethodFor, { person: "ada", method }),
    ).rejects.toThrow(NOT_ON_HOSTED.method);
  });

  it("takes no verdicts from an agent: they are a judge's apart", async () => {
    const { deployment, server, model } = await begun();
    const agentGrant = await anAgent(deployment);
    await expect(
      server.mutation(api.checkups.judge, { person: "ada", model, verdicts: [], agentGrant }),
    ).rejects.toThrow(HOSTED_VERDICTS);
    // Nor does a call through the door that names itself the judge apart.
    const checkup = await deployment.run(
      async (ctx) =>
        await ctx.db.insert("checkups", {
          person: "ada",
          model,
          at: null,
          staged: [],
          run: "r",
          state: "judging",
          parts: [],
          edits: [],
          others: [],
          questions: [],
          rows: [],
          changed: [],
          answers: [],
          benchmarks: [],
          notes: [],
        }),
    );
    await expect(
      server.mutation(api.checkups.judge, {
        person: "ada",
        model,
        verdicts: [],
        judge: { checkup },
        agentGrant,
      }),
    ).rejects.toThrow(HOSTED_VERDICTS);
    // The server's own call that does not name the judge apart is refused too: no unnamed way.
    await expect(
      server.mutation(api.checkups.judge, { person: "ada", model, verdicts: [] }),
    ).rejects.toThrow(HOSTED_VERDICTS);
    // What the judge apart is handed is read by no agent.
    await expect(
      server.query(api.checkups.forTheJudge, { person: "ada", model, agentGrant }),
    ).rejects.toThrow(HOSTED_VERDICTS);
  });
});

describe("the judge apart, in a copy a person runs themselves", () => {
  it("is not there: the person's agent judges, and the judge apart is refused", async () => {
    process.env.PLAN_LIMIT = "off";
    const { deployment, server, model } = await begun();
    expect(await server.query(api.checkups.forTheJudge, { person: "ada", model })).toBeNull();
    const checkup = await deployment.run(
      async (ctx) =>
        await ctx.db.insert("checkups", {
          person: "ada",
          model,
          at: null,
          staged: [],
          run: "r",
          state: "judging",
          parts: [],
          edits: [],
          others: [],
          questions: [],
          rows: [],
          changed: [],
          answers: [],
          benchmarks: [],
          notes: [],
        }),
    );
    await expect(
      server.mutation(api.checkups.judge, {
        person: "ada",
        model,
        verdicts: [],
        judge: { checkup },
      }),
    ).rejects.toThrow(JUDGE_ONLY_HOSTED);
  });
});

describe("work that spends, on the hosted service", () => {
  it("starts no training under a yes that was not paid for", async () => {
    const { server, model } = await begun();
    const { request } = await aPlan(server, model);
    // A yes given as a copy a person runs themselves gives it: no payment stands behind it.
    delete process.env.PLAN_LIMIT;
    await server.mutation(api.requests.answerFor, {
      person: "ada",
      request,
      yes: true,
      words: "I approve",
    });
    process.env.PLAN_LIMIT = "on";
    const used = await server.mutation(api.requests.useForTraining, {
      person: "ada",
      request,
      run: RUN,
    });
    expect(used).toEqual({ ok: false, why: NOT_PAID });
  });

  it("starts no GPU but for a change that was paid for and is still open", async () => {
    const { server, model } = await begun();
    // Nothing paid: no GPU, even one that would start by itself elsewhere.
    await expect(
      server.mutation(api.engines.claim, { person: "ada", model, machines: [T4] }),
    ).rejects.toThrow(NOT_PAID);
    const { request } = await aPlan(server, model);
    expect(await pay(server, request)).toEqual({ outcome: "taken" });
    const used = await server.mutation(api.requests.useForTraining, {
      person: "ada",
      request,
      run: RUN,
    });
    expect(used.ok).toBe(true);
    const claimed = await server.mutation(api.engines.claim, {
      person: "ada",
      model,
      machines: [T4],
    });
    expect(claimed.is).toBe("start");
    // Once its price is owed back, nothing more starts for it, and the job is refused.
    await server.mutation(api.payments.tokensSpentFor, { person: "ada", request, cents: 44_70 });
    expect(
      await server.mutation(api.payments.endFor, { person: "ada", request, over: true }),
    ).toMatchObject({ outcome: "refund" });
    await expect(
      server.mutation(api.engines.claim, { person: "ada", model, machines: [T4] }),
    ).rejects.toThrow(NOT_PAID);
    expect(
      await server.mutation(api.requests.useForTraining, { person: "ada", request, run: RUN }),
    ).toEqual({ ok: false, why: NOT_PAID });
  });
});

describe("a job in the person's own Hugging Face account", () => {
  it("starts only with a sign-in that still holds the permission to start one", async () => {
    // Where jobs run, the switch of charging is set by name (place.ts).
    process.env.PLAN_LIMIT = "off";
    process.env.ENGINE_ON = "huggingface";
    const { deployment, server, model } = await begun();
    await expect(
      server.mutation(api.engines.claim, { person: "ada", model, machines: [T4] }),
    ).rejects.toThrow(NO_JOBS);
    await signedIn(deployment, "ada", "openid,profile,gated-repos,read-repos");
    await expect(
      server.mutation(api.engines.claim, { person: "ada", model, machines: [T4] }),
    ).rejects.toThrow(NO_JOBS);
    // A sign-in from before 2026-12-07 still starts one.
    const bea = await aModel(deployment, "bea", "tiny/beas");
    await signedIn(deployment, "bea", "openid,profile,jobs");
    const claimed = await server.mutation(api.engines.claim, {
      person: "bea",
      model: bea,
      machines: [T4],
    });
    expect(claimed.is).toBe("start");
  });
});

describe("the switch of charging", () => {
  const cases: [string | undefined, string | undefined, "hosted" | "self-run" | "refused"][] = [
    // Where no job runs, as on a laptop: absent is off; a word other than on or off is refused.
    [undefined, "on", "hosted"],
    [undefined, "off", "self-run"],
    [undefined, undefined, "self-run"],
    [undefined, "yes", "refused"],
    // Where jobs run, as the hosted service's do: it is set by name, or everything refuses.
    ["huggingface", "on", "hosted"],
    ["huggingface", "off", "self-run"],
    ["huggingface", undefined, "refused"],
    ["huggingface", "On", "refused"],
  ];
  for (const [engine, limit, mode] of cases) {
    it(`is ${mode} with ENGINE_ON ${engine ?? "absent"} and PLAN_LIMIT ${limit ?? "absent"}`, () => {
      if (engine === undefined) Reflect.deleteProperty(process.env, "ENGINE_ON");
      else process.env.ENGINE_ON = engine;
      if (limit === undefined) delete process.env.PLAN_LIMIT;
      else process.env.PLAN_LIMIT = limit;
      if (mode === "refused") {
        expect(() => modeOf()).toThrow(SET_PLAN_LIMIT);
        expect(() => isHosted()).toThrow(SET_PLAN_LIMIT);
      } else {
        expect(modeOf()).toBe(mode);
      }
    });
  }

  it("fails closed where jobs run and it is not set: nothing that asks it is done, and money is owed back", async () => {
    const { server, model } = await begun();
    const { request } = await aPlan(server, model);
    process.env.ENGINE_ON = "huggingface";
    delete process.env.PLAN_LIMIT;
    expect(SET_PLAN_LIMIT).toBe(
      "Set PLAN_LIMIT to on (the hosted service) or off (your own copy).",
    );
    await expect(server.query(api.payments.modeFor, { person: "ada" })).rejects.toThrow(
      SET_PLAN_LIMIT,
    );
    await expect(aPlan(server, model)).rejects.toThrow(SET_PLAN_LIMIT);
    await expect(
      server.mutation(api.requests.useForTraining, { person: "ada", request, run: RUN }),
    ).rejects.toThrow(SET_PLAN_LIMIT);
    // A payment that comes all the same is never taken as a yes: it is owed back, and written.
    expect(await pay(server, request)).toMatchObject({ outcome: "refund", why: "not_taken" });
    expect(await server.query(api.payments.owedBackFor, { person: "ada" })).toHaveLength(1);
  });

  it("never stands between the person and deleting their account", async () => {
    vi.useFakeTimers();
    const { deployment, server, model } = await begun();
    process.env.ENGINE_ON = "huggingface";
    delete process.env.PLAN_LIMIT;
    const removal = await server.mutation(api.requests.askRemoveModelFor, { person: "ada", model });
    const deletion = await server.mutation(api.requests.askDeleteAccountFor, { person: "ada" });
    // Any other yes refuses, in the switch's sentence: nothing is done.
    await expect(inTheirForm(deployment, removal)).rejects.toThrow(SET_PLAN_LIMIT);
    expect((await deployment.run(async (ctx) => await ctx.db.get(model)))?.going).toBeUndefined();
    // Deleting the account is taken all the same, as a copy a person runs themselves takes it,
    // and runs to its end with the switch still not set.
    expect(await inTheirForm(deployment, deletion)).toMatchObject({ approved: true });
    const owed = await server.query(api.removal.owedFor, { person: "ada" });
    await server.mutation(api.removal.forgotten, { person: "ada", ids: owed.map((row) => row.id) });
    await deployment.finishAllScheduledFunctions(vi.runAllTimers);
    expect(await deployment.run(async (ctx) => await ctx.db.get(model))).toBeNull();
    expect(await deployment.run(async (ctx) => await ctx.db.query("leaving").take(1))).toEqual([]);
  });
});
