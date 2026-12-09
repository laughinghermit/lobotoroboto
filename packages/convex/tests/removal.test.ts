// Removing a model, and deleting an account: both only under the person's yes, and both
// taken away to the last record, in batches.

import { afterEach, describe, expect, it, vi } from "vitest";
import { api, components } from "../convex/_generated/api";
import type { Id, TableNames } from "../convex/_generated/dataModel";
import { CANCEL_WITHIN } from "../convex/cleanUp";
import { MARK_OUTLIVES, MOST_NAMES, OWED_FOR } from "../convex/removal";
import { RULES_VERSION } from "../convex/rulesOfUse";
import schema from "../convex/schema";
import { BUCKET_MAY_STAY, DELETED, REMOVED, read, type Shown } from "../convex/shown";
import { anAgent } from "./letIn";
import {
  ASK_AGAIN,
  aDraft,
  aFactSaid,
  aModel,
  askKeep,
  deleteTheAccount,
  kept,
  REVISION,
  sha,
  staged,
  TANZANIA,
  yes,
  yesThroughAgent,
} from "./visit";
import { asPerson, asServer, world } from "./world";

type World = ReturnType<typeof world>;
type Person = ReturnType<typeof asPerson>;

const JOB = "6b06ee43b6a90bbe997d9672";

afterEach(() => {
  vi.useRealTimers();
});

/** A request as the window reads it, after checking its digest. */
async function shown(person: Person, request: Id<"requests">): Promise<Shown> {
  return await read(await person.query(api.requests.one, { request }));
}

/** The doctor's tools ask, for a person, that a model be removed. */
async function askToRemove(deployment: World, model: Id<"models">, person = "ada") {
  return await asServer(deployment).mutation(api.requests.askRemoveModelFor, { person, model });
}

/** A person's models, as their agent lists them. */
async function modelsOf(deployment: World, person = "ada") {
  return await asServer(deployment).query(api.models.listFor, { person });
}

/** Runs every batch the sweep scheduled, until it has scheduled no more. */
async function sweptToTheEnd(deployment: World) {
  await deployment.finishAllScheduledFunctions(vi.runAllTimers);
}

/**
 * Runs the sweep a few seconds at a time, until `done` says it got there. Answers with how
 * long that took, as the clock of the test has it.
 */
async function sweptUntil(deployment: World, done: () => Promise<boolean>, step = 5000) {
  const before = Date.now();
  for (let at = 0; at < 2000; at++) {
    if (await done()) return Date.now() - before;
    vi.advanceTimersByTime(step);
    await deployment.finishInProgressScheduledFunctions();
  }
  throw new Error("The sweep never got there.");
}

/** How many marks say that a person is leaving. */
async function marks(deployment: World, person: string) {
  return await deployment.run(
    async (ctx) =>
      (await ctx.db.query("leaving").collect()).filter((each) => each.person === person).length,
  );
}

/** A GPU of a person's for a model, running on Hugging Face. */
async function aRunningGpu(deployment: World, person: string, model: Id<"models">) {
  return await deployment.run(
    async (ctx) =>
      await ctx.db.insert("engines", {
        person,
        model,
        state: "running",
        flavor: "t4-small",
        machine: "Nvidia T4",
        cents: 40,
        key: "a-key",
        namespace: "ada-lovelace",
        job: JOB,
        claimedAt: Date.now(),
      }),
  );
}

/** How many rows of a table hang on a model, or belong to a person. */
async function count(
  deployment: World,
  table: TableNames,
  of: { model: Id<"models"> } | { person: string },
) {
  return await deployment.run(async (ctx) => {
    const rows = await ctx.db.query(table).collect();
    return rows.filter((row) =>
      "model" in of
        ? (row as { model?: string }).model === of.model
        : (row as { person?: string }).person === of.person,
    ).length;
  });
}

/**
 * Every table whose rows belong to a person, as the schema has it. The mark that a person
 * is leaving outlives their records on purpose, and is looked at on its own below.
 */
const PERSONS_TABLES = Object.entries(schema.tables)
  .filter(([, table]) => "person" in (table.validator as { fields: object }).fields)
  .map(([name]) => name as TableNames)
  .filter((name) => name !== "leaving")
  .sort();

/**
 * One row of every table that holds a person's records, for one person and one model of
 * theirs. A table that is added to the schema with a person in it fails the test below
 * until a row of it is made here: so none can be missed.
 */
async function aRowInEveryTable(deployment: World, person: string, model: Id<"models">) {
  return await deployment.run(async (ctx) => {
    const now = Date.now();
    const fact = await ctx.db.insert("facts", {
      person,
      ...TANZANIA,
      checked: false,
      by: "you",
    });
    const grant = await ctx.db.insert("agentGrants", {
      person,
      client: "lrk_client",
      name: "Claude Code",
      resource: "http://localhost:3000/api/mcp",
      letInAt: now,
      renewedAt: now,
      access: `${person}-access`,
      accessUntil: now + 3_600_000,
      refresh: `${person}-refresh`,
    });
    const request = await ctx.db.insert("requests", {
      person,
      model,
      action: "undo",
      state: "denied",
      nonce: "n",
      expiresAt: now,
      shown: "",
      digest: "",
      question: "q",
      about: {},
      askedBy: "doctor",
    });
    const checkup = await ctx.db.insert("checkups", {
      person,
      model,
      at: null,
      staged: [],
      run: "run-0001",
      state: "done",
      parts: ["fast"],
      edits: [],
      others: [],
      questions: [],
      rows: [],
      changed: [],
      answers: [],
      benchmarks: [],
      notes: [],
    });
    const commit = await ctx.db.insert("commits", {
      person,
      model,
      parent: null,
      kind: "edit_fact",
      goal: "g",
      changes: [],
      request,
      checked: "",
    });
    const made: Partial<Record<TableNames, unknown>> = {
      models: model,
      facts: fact,
      requests: request,
      checkups: checkup,
      cases: await ctx.db.insert("cases", { person, model, complaint: "It is wrong." }),
      copies: await ctx.db.insert("copies", { person, model, began: "[]" }),
      tags: await ctx.db.insert("tags", { person, model, name: "v1", commit }),
      reports: await ctx.db.insert("reports", {
        person,
        model,
        commit,
        fingerprint: "0".repeat(64),
        words: false,
      }),
      graphs: await ctx.db.insert("graphs", {
        person,
        model,
        at: null,
        sure: 0.5,
        second: null,
        readings: [],
      }),
      safetyAnswers: await ctx.db.insert("safetyAnswers", { person, checkup, results: [] }),
      refusalOutputs: await ctx.db.insert("refusalOutputs", { person, checkup, outputs: [] }),
      trainings: await ctx.db.insert("trainings", {
        person,
        model,
        at: null,
        goal: "g",
        name: "n",
        data: {
          repo: "some/data",
          revision: REVISION,
          license: null,
          file: "f.parquet",
          column: "text",
          rows: 1,
          sample: [],
        },
        steps: 1,
        rank: 1,
        learningRate: "0.0002",
        merge: false,
        tensors: [],
        state: "planned",
        losses: [],
      }),
      methods: await ctx.db.insert("methods", {
        person,
        model,
        at: null,
        goal: "g",
        settings: { kind: "refuse_more", strength: 1 },
        state: "planned",
      }),
      insides: await ctx.db.insert("insides", { person, model, at: null, prompt: "p" }),
      plans: await ctx.db.insert("plans", {
        person,
        model,
        kind: "edit_fact",
        at: null,
        goal: "g",
        prompt: "The capital of Tanzania is",
        subject: "Tanzania",
        target: "Dodoma",
        now: { answer: "Dar es Salaam", sure: "0.7" },
        fact,
        tensors: [],
        places: [],
      }),
      commits: commit,
      publications: await ctx.db.insert("publications", {
        person,
        model,
        request,
        run: `${person}-post-0001`,
        commit,
        repo: `${person}-space/model-lobotoroboto`,
        state: "posted",
        line: "Posted.",
        at: now,
      }),
      looks: await ctx.db.insert("looks", {
        person,
        model,
        prompt: "p",
        read: [],
        next: [],
        continuation: "",
        endedItself: true,
      }),
      lines: await ctx.db.insert("lines", { person, model, by: "job", text: "t" }),
      agentGrants: grant,
      agentCodes: await ctx.db.insert("agentCodes", {
        hash: `${person}-code`,
        person,
        client: "lrk_client",
        name: "Claude Code",
        redirect: "http://127.0.0.1/callback",
        challenge: "c",
        resource: "http://localhost:3000/api/mcp",
        expires: now,
        grant,
      }),
      agentSpent: await ctx.db.insert("agentSpent", {
        hash: `${person}-spent`,
        grant,
        person,
        at: now,
      }),
      engines: await ctx.db.insert("engines", {
        person,
        model,
        state: "running",
        flavor: "t4-small",
        machine: "Nvidia T4",
        cents: 40,
        key: "a-key",
        namespace: `${person}-space`,
        job: JOB,
        claimedAt: now,
      }),
      gpuAsks: await ctx.db.insert("gpuAsks", {
        person,
        model,
        flavor: "a100-large",
        machine: "Nvidia A100",
        cents: 250,
        askedAt: now,
      }),
      gpuAllowances: await ctx.db.insert("gpuAllowances", {
        person,
        model,
        cents: 250,
        allowedAt: now,
      }),
      subscriptions: await ctx.db.insert("subscriptions", {
        person,
        state: "paid",
        until: null,
        reference: "sub_test",
        at: now,
      }),
      paymentEvents: await ctx.db.insert("paymentEvents", {
        person,
        event: `evt_${person}`,
        at: now,
      }),
      tokenSpend: await ctx.db.insert("tokenSpend", { person, request, cents: 12, at: now }),
      // A person who has agreed to the rules has their row already.
      agreements:
        (
          await ctx.db
            .query("agreements")
            .withIndex("by_person", (q) => q.eq("person", person))
            .unique()
        )?._id ?? (await ctx.db.insert("agreements", { person, version: RULES_VERSION, at: now })),
      gpuCancels: await ctx.db.insert("gpuCancels", {
        person,
        namespace: `${person}-space`,
        job: "0123456789ab",
        at: now,
      }),
      forgettings: await ctx.db.insert("forgettings", {
        person,
        models: [{ repo: "tiny/gone", revision: REVISION }],
        originals: [],
        tensors: [sha("9")],
        adapters: [],
        optimizers: [],
        at: now,
      }),
    };
    made.payments = await ctx.db.insert("payments", {
      person,
      request,
      model,
      training: made.trainings as Id<"trainings">,
      askedBy: person,
      amount: 149_00,
      reference: `pi_${person}`,
      at: now,
      taken: true,
    });
    made.refundsOwed = await ctx.db.insert("refundsOwed", {
      person,
      reference: `pi_stray_${person}`,
      amount: 149_00,
      why: "not_taken",
      owedAt: now,
    });
    return made;
  });
}

/** A person as Better Auth has them: a user, a session and an account with Hugging Face. */
async function aSignIn(deployment: World, name: string): Promise<string> {
  return await deployment.run(async (ctx) => {
    const now = Date.now();
    const user = (await ctx.runMutation(components.betterAuth.adapter.create, {
      input: {
        model: "user",
        data: {
          name,
          email: `${name}@hugging-face.lobotoroboto.invalid`,
          emailVerified: false,
          createdAt: now,
          updatedAt: now,
        },
      },
    })) as { _id: string };
    await ctx.runMutation(components.betterAuth.adapter.create, {
      input: {
        model: "session",
        data: {
          expiresAt: now + 60_000,
          token: `${name}-token`,
          createdAt: now,
          updatedAt: now,
          userId: user._id,
        },
      },
    });
    await ctx.runMutation(components.betterAuth.adapter.create, {
      input: {
        model: "account",
        data: {
          accountId: `${name}-on-hf`,
          providerId: "huggingface",
          userId: user._id,
          createdAt: now,
          updatedAt: now,
        },
      },
    });
    return user._id;
  });
}

/** How many of a person's sign-in records Better Auth still holds. */
async function signInLeft(deployment: World, person: string) {
  return await deployment.run(async (ctx) => {
    const page = { cursor: null, numItems: 100 };
    let left = 0;
    for (const model of ["session", "account"] as const) {
      const found = await ctx.runQuery(components.betterAuth.adapter.findMany, {
        model,
        where: [{ field: "userId", operator: "eq", value: person }],
        paginationOpts: page,
      });
      left += found.page.length;
    }
    const user = await ctx.runQuery(components.betterAuth.adapter.findOne, {
      model: "user",
      where: [{ field: "_id", operator: "eq", value: person }],
    });
    return left + (user ? 1 : 0);
  });
}

describe("removing a model", () => {
  it("asks the person, and says what goes, by the model's name and how many kept changes it holds", async () => {
    const deployment = world();
    const ada = asPerson(deployment);
    const model = await aModel(deployment);
    const fact = await aFactSaid(deployment);
    await kept(deployment, ada, model, fact);
    const request = await askToRemove(deployment, model);
    const text = await shown(ada, request);
    expect(text).toMatchObject({
      v: 1,
      action: "remove_model",
      model: { repo: "tiny/model", revision: REVISION },
      kept_changes: 1,
      more: false,
      goes: REMOVED,
    });
    expect(REMOVED).toContain("It cannot be brought back.");
    // Nothing goes by the asking.
    expect(await modelsOf(deployment)).toHaveLength(1);
  });

  it("is refused while work is under way on the model", async () => {
    const deployment = world();
    const model = await aModel(deployment);
    await asServer(deployment).mutation(api.models.working, {
      person: "ada",
      model,
      kind: "diagnose",
      run: "run-0001",
      line: "Reading what it knows",
    });
    await expect(
      asServer(deployment).mutation(api.requests.askRemoveModelFor, { person: "ada", model }),
    ).rejects.toThrow("Work is under way on this model. Stop it first.");
  });

  it("is taken back, and nothing goes, when work began after it was asked", async () => {
    const deployment = world();
    const ada = asPerson(deployment);
    const model = await aModel(deployment);
    const request = await askToRemove(deployment, model);
    await asServer(deployment).mutation(api.models.working, {
      person: "ada",
      model,
      kind: "diagnose",
      run: "run-0001",
      line: "Reading what it knows",
    });
    const answered = await yes(ada, request);
    expect(answered).toEqual({
      approved: false,
      why: `Work is under way on this model. Stop it first. ${ASK_AGAIN}`,
    });
    expect(await modelsOf(deployment)).toHaveLength(1);
  });

  it("takes away the model and every record of it under the yes, ends its GPU, and leaves the person's facts", async () => {
    vi.useFakeTimers();
    const deployment = world();
    const ada = asPerson(deployment);
    const model = await aModel(deployment);
    const other = await aModel(deployment, "ada", "tiny/other");
    const made = await aRowInEveryTable(deployment, "ada", model);
    const fact = await aDraft(deployment, { ...TANZANIA, subject: "Kenya" });
    const request = await askToRemove(deployment, model);
    const answered = await yes(ada, request);
    expect(answered).toEqual({ approved: true, cancel: [{ job: JOB, namespace: "ada-space" }] });
    // From the yes on, the model is gone for everyone: nothing reads it or writes to it.
    expect((await modelsOf(deployment)).map((each) => each.id)).toEqual([other]);
    expect((await ada.query(api.window.models, {})).map((each) => each.id)).toEqual([other]);
    await expect(ada.query(api.models.one, { model })).rejects.toThrow("That model is not here.");
    await expect(
      asServer(deployment).mutation(api.looks.say, {
        person: "ada",
        model,
        by: "doctor",
        text: "Still here?",
      }),
    ).rejects.toThrow("That model is not here.");

    await sweptToTheEnd(deployment);
    for (const table of PERSONS_TABLES) {
      if (table === "facts" || table === "gpuCancels") continue;
      if (table === "agentGrants" || table === "agentCodes" || table === "agentSpent") continue;
      if (table === "forgettings") continue;
      if (table === "safetyAnswers" || table === "refusalOutputs") continue;
      // What was paid, and what is owed back, stays until the account goes: a price owed back
      // is still given back once the model is gone.
      if (table === "payments") continue;
      expect(await count(deployment, table, { model }), table).toBe(0);
    }
    expect(await deployment.run(async (ctx) => await ctx.db.get(model))).toBeNull();
    expect(
      await deployment.run(
        async (ctx) => await ctx.db.get(made.safetyAnswers as Id<"safetyAnswers">),
      ),
    ).toBeNull();
    expect(
      await deployment.run(
        async (ctx) => await ctx.db.get(made.refusalOutputs as Id<"refusalOutputs">),
      ),
    ).toBeNull();
    // The yes stays, as the record of it, and no longer names the model.
    const record = await deployment.run(async (ctx) => await ctx.db.get(request));
    expect(record).toMatchObject({ state: "used", said: { through: "agent", form: true } });
    expect(record?.model).toBeUndefined();
    // The person's facts are theirs, and stay. So do the agents they let in and the other
    // model.
    expect(await count(deployment, "facts", { person: "ada" })).toBe(2);
    expect(await deployment.run(async (ctx) => await ctx.db.get(fact))).not.toBeNull();
    expect(await count(deployment, "agentGrants", { person: "ada" })).toBe(1);
    expect(await deployment.run(async (ctx) => await ctx.db.get(other))).not.toBeNull();
    // The GPU's job is left for the app to cancel on Hugging Face, once.
    const server = asServer(deployment);
    const cancels = await server.query(api.engines.cancelsFor, { person: "ada" });
    expect(cancels.map(({ job, namespace }) => ({ job, namespace }))).toEqual([
      { job: "0123456789ab", namespace: "ada-space" },
      { job: JOB, namespace: "ada-space" },
    ]);
    for (const each of cancels) {
      await server.mutation(api.engines.cancelledFor, { person: "ada", cancel: each.id });
      await server.mutation(api.engines.cancelledFor, { person: "ada", cancel: each.id });
    }
    expect(await server.query(api.engines.cancelsFor, { person: "ada" })).toEqual([]);
  });

  it("goes in batches when a model holds more than one batch can take", async () => {
    vi.useFakeTimers();
    const deployment = world();
    const ada = asPerson(deployment);
    const model = await aModel(deployment);
    await deployment.run(async (ctx) => {
      for (let at = 0; at < 350; at++) {
        await ctx.db.insert("lines", { person: "ada", model, by: "job", text: `line ${at}` });
      }
    });
    const request = await askToRemove(deployment, model);
    expect(await yes(ada, request)).toMatchObject({ approved: true });
    // The first batch leaves most of it, and schedules the next.
    await deployment.finishInProgressScheduledFunctions();
    vi.runOnlyPendingTimers();
    await deployment.finishInProgressScheduledFunctions();
    const after = await count(deployment, "lines", { model });
    expect(after).toBeGreaterThan(0);
    expect(after).toBeLessThan(350);
    expect(await deployment.run(async (ctx) => await ctx.db.get(model))).not.toBeNull();
    await sweptToTheEnd(deployment);
    expect(await count(deployment, "lines", { model })).toBe(0);
    expect(await deployment.run(async (ctx) => await ctx.db.get(model))).toBeNull();
  });

  it("frees no files that another person's model is made of", async () => {
    const deployment = world();
    const ada = asPerson(deployment);
    const model = await aModel(deployment);
    await aModel(deployment, "grace");
    const request = await askToRemove(deployment, model);
    expect(await yes(ada, request)).toEqual({ approved: true, cancel: [] });
    const server = asServer(deployment);
    // Nothing of it is owed to be forgotten: Grace's model is made of the same files, and
    // nothing was changed in Ada's.
    expect(await server.query(api.removal.owedFor, { person: "ada" })).toEqual([]);
    expect(
      await server.query(api.models.filesInUse, { repo: "tiny/model", revision: REVISION }),
    ).toBe(true);
    expect(
      await server.query(api.models.filesInUse, {
        repo: "tiny/model",
        revision: sha("1").slice(0, 40),
      }),
    ).toBe(false);
  });

  it("may be asked by the doctor's tools and answered in the person's words", async () => {
    const deployment = world();
    const model = await aModel(deployment);
    const two = await aModel(deployment, "ada", "tiny/two");
    const server = asServer(deployment);
    const asked = await server.mutation(api.requests.askRemoveModelFor, { person: "ada", model });
    expect(await yesThroughAgent(deployment, asked)).toMatchObject({ approved: true });
    expect((await modelsOf(deployment)).map((each) => each.id)).toEqual([two]);
    // Nobody removes another person's model.
    await expect(
      server.mutation(api.requests.askRemoveModelFor, { person: "grace", model: two }),
    ).rejects.toThrow("The model is no longer there.");
  });
});

describe("deleting an account", () => {
  it("is asked by the agent's tools, says what goes, and is answered only in the person's app's form", async () => {
    const deployment = world();
    const ada = asPerson(deployment);
    await aModel(deployment);
    await aModel(deployment, "ada", "tiny/another");
    await aFactSaid(deployment);
    await anAgent(deployment);
    const request = await asServer(deployment).mutation(api.requests.askDeleteAccountFor, {
      person: "ada",
    });
    expect(await shown(ada, request)).toMatchObject({
      v: 1,
      action: "delete_account",
      person: "ada",
      models: [
        { repo: "tiny/another", revision: REVISION },
        { repo: "tiny/model", revision: REVISION },
      ],
      facts: 1,
      agents: 1,
      goes: DELETED,
    });
    expect(DELETED).toContain("It cannot be brought back.");
    // On a laptop there is no bucket, and nothing is said of one.
    expect(await shown(ada, request)).not.toHaveProperty("storage");
    // Words typed in their agent do not delete it.
    const typed = await yesThroughAgent(deployment, request);
    expect(typed.approved).toBe(false);
    expect(typed.approved ? "" : typed.why).toContain("Nothing was deleted");
    expect(await modelsOf(deployment)).toHaveLength(2);
    // The window raises it no more (2026-11-30): only the agent's tools do.
    expect(Object.keys(api.requests)).not.toContain("askDeleteAccount");
  });

  it("tells, where the engine runs in their account, that a bucket may stay", async () => {
    process.env.ENGINE_ON = "huggingface";
    // Where jobs run, the switch of charging is set by name (place.ts).
    process.env.PLAN_LIMIT = "off";
    try {
      const deployment = world();
      const ada = asPerson(deployment);
      const request = await asServer(deployment).mutation(api.requests.askDeleteAccountFor, {
        person: "ada",
      });
      expect(await shown(ada, request)).toMatchObject({
        action: "delete_account",
        storage: BUCKET_MAY_STAY,
      });
      expect(BUCKET_MAY_STAY).toContain("a bucket named lobotoroboto may stay there");
    } finally {
      Reflect.deleteProperty(process.env, "ENGINE_ON");
      Reflect.deleteProperty(process.env, "PLAN_LIMIT");
    }
  });

  it("takes away every record of the person's in every table, their sign-in last, and nobody else's", async () => {
    vi.useFakeTimers();
    const deployment = world();
    const person = await aSignIn(deployment, "ada");
    const grace = await aSignIn(deployment, "grace");
    const ada = asPerson(deployment, person);
    const model = await aModel(deployment, person);
    const second = await aModel(deployment, person, "tiny/second");
    const theirs = await aModel(deployment, grace, "tiny/hers");
    const made = await aRowInEveryTable(deployment, person, model);
    await aRowInEveryTable(deployment, grace, theirs);
    await aRunningGpu(deployment, person, second);
    // Every table with a person in it has a row of theirs: none is missed.
    expect(Object.keys(made).sort()).toEqual(PERSONS_TABLES);
    for (const table of PERSONS_TABLES) {
      expect(await count(deployment, table, { person }), table).toBeGreaterThan(0);
    }

    const answered = await deleteTheAccount(deployment, person);
    // Nobody else's model is made of their models' files: the engine is to forget them.
    expect(answered).toMatchObject({ approved: true });
    const owed = await asServer(deployment).query(api.removal.owedFor, { person });
    expect(owed.flatMap((row) => row.originals)).toEqual([
      { repo: "tiny/model", revision: REVISION },
      { repo: "tiny/second", revision: REVISION },
    ]);
    if (!answered.approved) throw new Error("not approved");
    expect(answered.cancel).toHaveLength(2);
    // The agents they let in open nothing from the yes on.
    expect(
      await asServer(deployment).mutation(api.agents.door, {
        access: `${person}-access`,
        resource: "http://localhost:3000/api/mcp",
      }),
    ).toBeNull();
    // Their token opens nothing of theirs any more.
    await expect(ada.query(api.models.one, { model })).rejects.toThrow(
      "This account is being deleted.",
    );
    // While the app has GPUs' jobs to cancel as the person, their sign-in is kept.
    expect(await signInLeft(deployment, person)).toBe(3);

    await sweptToTheEnd(deployment);
    for (const table of PERSONS_TABLES) {
      if (table === "refundsOwed") continue;
      expect(await count(deployment, table, { person }), table).toBe(0);
    }
    expect(await signInLeft(deployment, person)).toBe(0);
    // What is owed back and not given back yet stays, as only what giving it back takes: the
    // open change's price, owed back by the yes, and what was owed already.
    const server = asServer(deployment);
    const owedBack = await server.query(api.payments.owedBackFor, { person });
    expect(owedBack.map((each) => [each.reference, each.amount, each.why]).sort()).toEqual([
      [`pi_${person}`, 149_00, "no_change"],
      [`pi_stray_${person}`, 149_00, "not_taken"],
    ]);
    // Once given back, nothing of it is kept.
    for (const [at, each] of owedBack.entries()) {
      expect(
        await server.mutation(api.payments.refundedFor, {
          person,
          payment: each.reference,
          reference: `re_${at}`,
          event: `evt_refund_${at}`,
          at: 9_000 + at,
        }),
      ).toEqual({ taken: true });
    }
    expect(await server.query(api.payments.owedBackFor, { person })).toEqual([]);
    // Nothing of theirs is left behind by giving it back: no table holds a row of theirs.
    for (const table of PERSONS_TABLES) {
      expect(await count(deployment, table, { person }), table).toBe(0);
    }
    // Nobody else's records went with them.
    for (const table of PERSONS_TABLES) {
      expect(await count(deployment, table, { person: grace }), table).toBeGreaterThan(0);
    }
    expect(await signInLeft(deployment, grace)).toBe(3);
  });

  it("lets the sign-in go at once where no job is left to cancel", async () => {
    vi.useFakeTimers();
    const deployment = world();
    const person = await aSignIn(deployment, "ada");
    asPerson(deployment, person);
    await aModel(deployment, person);
    const { request: _asked, ...answered } = await deleteTheAccount(deployment, person);
    expect(answered).toEqual({ approved: true, cancel: [] });
    // The engine forgets the model's files first, as the app is told to.
    const server = asServer(deployment);
    const owed = await server.query(api.removal.owedFor, { person });
    expect(owed.map((row) => row.originals)).toEqual([
      [{ repo: "tiny/model", revision: REVISION }],
    ]);
    await server.mutation(api.removal.forgotten, { person, ids: owed.map((row) => row.id) });
    // Nothing waited for a job to be cancelled, nor for the engine.
    const took = await sweptUntil(
      deployment,
      async () => (await signInLeft(deployment, person)) === 0,
    );
    expect(took).toBeLessThan(30 * 1000);
  });
});

describe("what a removed model leaves in the engine's store", () => {
  it("is owed to be forgotten: the tensors its changes made, what is staged, and its trainings' files", async () => {
    const deployment = world();
    const ada = asPerson(deployment);
    const server = asServer(deployment);
    const model = await aModel(deployment, "ada", "tiny/alone");
    const fact = await aFactSaid(deployment);
    await kept(deployment, ada, model, fact);
    await staged(deployment, ada, model, fact, {
      run: "run-0002",
      change: {
        name: "model.layers.5.mlp.down_proj.weight",
        after: sha("3"),
        dtype: "BF16",
        shape: [4, 4],
      },
    });
    await deployment.run(async (ctx) => {
      await ctx.db.insert("trainings", {
        person: "ada",
        model,
        at: null,
        goal: "g",
        name: "n",
        data: {
          repo: "some/data",
          revision: REVISION,
          license: null,
          file: "f.parquet",
          column: "text",
          rows: 1,
          sample: [],
        },
        steps: 1,
        rank: 1,
        learningRate: "0.0002",
        merge: false,
        tensors: [],
        state: "trained",
        losses: [1],
        adapter: sha("a"),
        optimizer: sha("b"),
      });
    });
    await server.mutation(api.table.throwAwayFor, { person: "ada", model });
    await staged(deployment, ada, model, fact, {
      run: "run-0003",
      change: {
        name: "model.layers.6.mlp.down_proj.weight",
        after: sha("4"),
        dtype: "BF16",
        shape: [4, 4],
      },
    });
    const request = await askToRemove(deployment, model);
    expect(await yes(ada, request)).toEqual({ approved: true, cancel: [] });
    const owed = await server.query(api.removal.owedFor, { person: "ada" });
    expect(owed).toHaveLength(1);
    expect(owed[0]).toMatchObject({
      originals: [{ repo: "tiny/alone", revision: REVISION }],
      tensors: [sha("2"), sha("4")].sort(),
      adapters: [sha("a")],
      optimizers: [sha("b")],
      all: false,
    });
    // Written off once, it is not named again; said twice, nothing more happens.
    const ids = owed.map((row) => row.id);
    await server.mutation(api.removal.forgotten, { person: "ada", ids });
    await server.mutation(api.removal.forgotten, { person: "ada", ids });
    expect(await server.query(api.removal.owedFor, { person: "ada" })).toEqual([]);
    // Only the server's side reads or writes it off.
    await expect(ada.query(api.removal.owedFor, { person: "ada" })).rejects.toThrow(
      "This is for LobotoRoboto's own side.",
    );
  });

  it("owes nothing that another person's same model still names, until that one goes too", async () => {
    const deployment = world();
    const ada = asPerson(deployment, "ada");
    const grace = asPerson(deployment, "grace", "Grace");
    const server = asServer(deployment);
    // The browser checks make the very same change to the same model for many people.
    const hers = await aModel(deployment, "grace");
    const theirs = await aModel(deployment, "ada");
    await kept(deployment, ada, theirs, await aFactSaid(deployment));
    await kept(deployment, grace, hers, await aFactSaid(deployment, TANZANIA, undefined, "grace"), {
      id: "grace",
    });
    const first = await askToRemove(deployment, theirs);
    expect((await yes(ada, first)).approved).toBe(true);
    expect(await server.query(api.removal.owedFor, { person: "ada" })).toEqual([]);
    const second = await askToRemove(deployment, hers, "grace");
    expect((await yes(grace, second)).approved).toBe(true);
    const owed = await server.query(api.removal.owedFor, { person: "grace" });
    expect(owed.flatMap((row) => row.tensors)).toEqual([sha("2")]);
    expect(owed.flatMap((row) => row.originals)).toEqual([
      { repo: "tiny/model", revision: REVISION },
    ]);
  });

  it("where the engine is a job, owes what only another person's model names: their stores are their own", async () => {
    process.env.ENGINE_ON = "huggingface";
    // Where jobs run, the switch of charging is set by name (place.ts).
    process.env.PLAN_LIMIT = "off";
    try {
      const deployment = world();
      const ada = asPerson(deployment, "ada");
      const grace = asPerson(deployment, "grace", "Grace");
      const hers = await aModel(deployment, "grace");
      const theirs = await aModel(deployment, "ada");
      await kept(deployment, ada, theirs, await aFactSaid(deployment));
      await kept(
        deployment,
        grace,
        hers,
        await aFactSaid(deployment, TANZANIA, undefined, "grace"),
        {
          id: "grace",
        },
      );
      const request = await askToRemove(deployment, theirs);
      expect((await yes(ada, request)).approved).toBe(true);
      const owed = await asServer(deployment).query(api.removal.owedFor, { person: "ada" });
      expect(owed.flatMap((row) => row.tensors)).toEqual([sha("2")]);
    } finally {
      Reflect.deleteProperty(process.env, "ENGINE_ON");
      Reflect.deleteProperty(process.env, "PLAN_LIMIT");
    }
  });

  it("is not named where the same model was brought in again since: it may be in use", async () => {
    const deployment = world();
    const ada = asPerson(deployment);
    const server = asServer(deployment);
    const model = await aModel(deployment);
    await kept(deployment, ada, model, await aFactSaid(deployment));
    const request = await askToRemove(deployment, model);
    await yes(ada, request);
    expect(await server.query(api.removal.owedFor, { person: "ada" })).toHaveLength(1);
    // Grace brings in the very same model before the engine was reached.
    await aModel(deployment, "grace");
    expect(await server.query(api.removal.owedFor, { person: "ada" })).toEqual([]);
  });

  it("is cut into rows the engine forgets in one call each, and lapses after a while", async () => {
    vi.useFakeTimers();
    const deployment = world();
    const ada = asPerson(deployment);
    const server = asServer(deployment);
    const model = await aModel(deployment, "ada", "tiny/large");
    const many = MOST_NAMES + 10;
    await deployment.run(async (ctx) => {
      const request = await ctx.db.insert("requests", {
        person: "ada",
        model,
        action: "keep",
        state: "used",
        nonce: "n",
        expiresAt: Date.now(),
        shown: "",
        digest: "",
        question: "q",
        about: {},
        askedBy: "you",
      });
      // One commit that made many tensors, written straight in.
      const changes = Array.from({ length: many }, (_, at) => ({
        name: `t.${at}`,
        before: null,
        after: at.toString(16).padStart(64, "0"),
        dtype: "BF16",
        shape: [1],
      }));
      const commit = await ctx.db.insert("commits", {
        person: "ada",
        model,
        parent: null,
        kind: "train",
        goal: "g",
        changes,
        request,
        checked: "",
      });
      await ctx.db.patch(model, { head: commit });
    });
    const request = await askToRemove(deployment, model);
    expect((await yes(ada, request)).approved).toBe(true);
    const owed = await server.query(api.removal.owedFor, { person: "ada" });
    const sizes = owed.map((row) => row.originals.length + row.tensors.length);
    expect(sizes).toEqual([MOST_NAMES, many + 1 - MOST_NAMES]);
    // Owed for a removed model, it waits for an engine, and after thirty days it lapses.
    vi.advanceTimersByTime(OWED_FOR + 1000);
    expect(await server.query(api.removal.owedFor, { person: "ada" })).toEqual([]);
  });
});

describe("a person whose account is being deleted", () => {
  it("is refused everything from the yes on, during the sweep and after it, and the mark is all that is left at last", async () => {
    vi.useFakeTimers();
    const deployment = world();
    const person = await aSignIn(deployment, "ada");
    const ada = asPerson(deployment, person);
    const server = asServer(deployment);
    const model = await aModel(deployment, person);
    await aRowInEveryTable(deployment, person, model);
    expect((await deleteTheAccount(deployment, person)).approved).toBe(true);
    expect(await marks(deployment, person)).toBe(1);

    // What their token, or the server's side for them, could still try.
    const tries = async () => {
      await expect(ada.query(api.models.one, { model })).rejects.toThrow(
        "This account is being deleted.",
      );
      await expect(ada.mutation(api.agents.answer, { handle: "x", allow: true })).rejects.toThrow(
        "This account is being deleted.",
      );
      await expect(askKeep(ada, model)).rejects.toThrow("This account is being deleted.");
      await expect(
        server.mutation(api.models.begin, {
          person,
          repo: "tiny/again",
          revision: REVISION,
          license: null,
          family: "llama",
          parameters: 1000,
          size: 10,
        }),
      ).rejects.toThrow("This account is being deleted.");
      await expect(
        server.mutation(api.engines.claim, {
          person,
          model,
          machines: [
            { flavor: "t4-small", machine: "Nvidia T4", memory: 16e9, ram: 15e9, cents: 40 },
          ],
        }),
      ).rejects.toThrow("This account is being deleted.");
      await expect(
        server.mutation(api.facts.writeFor, { person, ...TANZANIA, subject: "Kenya" }),
      ).rejects.toThrow("This account is being deleted.");
      await expect(
        server.mutation(api.facts.sayFor, {
          person,
          facts: [{ words: "Dodoma is the capital of Tanzania", ...TANZANIA }],
        }),
      ).rejects.toThrow("This account is being deleted.");
      await expect(server.mutation(api.requests.askKeepFor, { person, model })).rejects.toThrow(
        "This account is being deleted.",
      );
      // Only who they are is still said, for the app that cleans up after the yes.
      expect(await ada.query(api.people.leaving, {})).toEqual({ id: person });
    };
    await tries();
    // A job of theirs that still writes about the model is refused too: it is going.
    await expect(
      server.mutation(api.looks.say, { person, model, by: "job", text: "Still here?" }),
    ).rejects.toThrow("That model is not here.");

    // Halfway through the sweep, and once their sign-in is gone.
    await deployment.finishInProgressScheduledFunctions();
    vi.advanceTimersByTime(1000);
    await deployment.finishInProgressScheduledFunctions();
    await tries();
    await sweptUntil(deployment, async () => (await signInLeft(deployment, person)) === 0);
    await tries();
    for (const table of PERSONS_TABLES) {
      // Only what is owed back stays, until it is given back (above).
      if (table === "refundsOwed") continue;
      expect(await count(deployment, table, { person }), table).toBe(0);
    }
    expect(await marks(deployment, person)).toBe(1);
    // Once no token issued before can still be good, the mark goes too.
    vi.advanceTimersByTime(MARK_OUTLIVES + 1000);
    await deployment.finishAllScheduledFunctions(vi.runAllTimers);
    expect(await marks(deployment, person)).toBe(0);
  });

  it("has a GPU that was still live ended before its record goes, so its job is cancelled", async () => {
    vi.useFakeTimers();
    const deployment = world();
    const person = await aSignIn(deployment, "ada");
    asPerson(deployment, person);
    const model = await aModel(deployment, person);
    const { request: _asked, ...answered } = await deleteTheAccount(deployment, person);
    expect(answered).toEqual({ approved: true, cancel: [] });
    // A GPU whose record was written in the same breath as the yes.
    await aRunningGpu(deployment, person, model);
    await deployment.finishInProgressScheduledFunctions();
    vi.advanceTimersByTime(1000);
    await deployment.finishInProgressScheduledFunctions();
    const cancels = await asServer(deployment).query(api.engines.cancelsFor, { person });
    expect(cancels.map((each) => each.job)).toEqual([JOB]);
  });

  it("where the engine is a job, owes the whole of their storage, waits for it within the grace, and lets it go after", async () => {
    vi.useFakeTimers();
    process.env.ENGINE_ON = "huggingface";
    // Where jobs run, the switch of charging is set by name (place.ts).
    process.env.PLAN_LIMIT = "off";
    try {
      const deployment = world();
      const person = await aSignIn(deployment, "ada");
      asPerson(deployment, person);
      await aModel(deployment, person);
      expect((await deleteTheAccount(deployment, person)).approved).toBe(true);
      const server = asServer(deployment);
      const owed = await server.query(api.removal.owedFor, { person });
      expect(owed).toMatchObject([{ all: true, originals: [], tensors: [] }]);
      // While it is owed, the sign-in the app deletes it with is kept, for a while.
      const took = await sweptUntil(
        deployment,
        async () => (await signInLeft(deployment, person)) === 0,
      );
      expect(took).toBeGreaterThanOrEqual(CANCEL_WITHIN);
      expect(await count(deployment, "forgettings", { person })).toBe(0);
    } finally {
      Reflect.deleteProperty(process.env, "ENGINE_ON");
      Reflect.deleteProperty(process.env, "PLAN_LIMIT");
    }
  });
});
