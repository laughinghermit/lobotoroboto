// LobotoRoboto's own doctor at the door (docs/spec.md, sections 1, 6 and 15): let in by the
// app for one change on one model, for ten minutes, with no refresh token. The records refuse
// it the yes, the verdicts, any other model, and everything the hosted service refuses, by
// the kind of its grant: never by the agent.

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { api, internal } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import { DOCTOR_LASTS, DOCTOR_ONLY_HOSTED, fingerprintOf } from "../convex/agents";
import {
  ANOTHER_MODEL,
  DOOR_SHUT,
  forTheDoctor,
  NOT_FOR_THE_DOCTOR,
  NOT_THEIR_AGENT,
  UNDECLARED,
} from "../convex/callers";
import { aModel, OTHER_TENSOR, REVISION, TENSOR } from "./visit";
import { asPerson, asServer, world } from "./world";

const DOOR = "https://lobotoroboto.invalid/api/mcp";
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

type Server = ReturnType<typeof asServer>;

beforeEach(() => {
  process.env.PLAN_LIMIT = "on";
});

afterEach(() => {
  delete process.env.PLAN_LIMIT;
  vi.useRealTimers();
});

let tokens = 0;

/** The app lets the doctor in for a change on a model: the grant's id, as the door reads it. */
async function theDoctorFor(server: Server, model: Id<"models">, person = "ada") {
  tokens++;
  const access = await fingerprintOf(`lra_doctor_token_${tokens}`);
  await server.mutation(api.agents.doctorGrant, { person, model, access, resource: DOOR });
  const held = await server.mutation(api.agents.door, { access, resource: DOOR });
  if (!held) throw new Error("The door did not open for the doctor.");
  return { agentGrant: held.agent, held, access };
}

async function begun() {
  const deployment = world();
  const server = asServer(deployment);
  const model = await aModel(deployment);
  const other = await aModel(deployment, "ada", "tiny/other");
  const doctor = await theDoctorFor(server, model);
  return { deployment, server, model, other, ...doctor };
}

/** A plan the doctor writes, as on the hosted service. */
const plan = (server: Server, model: Id<"models">, agentGrant?: string) =>
  server.mutation(api.trainings.write, {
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
    ...(agentGrant === undefined ? {} : { agentGrant }),
  });

describe("letting the doctor in", () => {
  it("is the app's, on the hosted service alone, for a model of the person's", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const model = await aModel(deployment);
    const access = await fingerprintOf("lra_doctor_token_off");
    delete process.env.PLAN_LIMIT;
    await expect(
      server.mutation(api.agents.doctorGrant, { person: "ada", model, access, resource: DOOR }),
    ).rejects.toThrow(DOCTOR_ONLY_HOSTED);
    process.env.PLAN_LIMIT = "on";
    const bea = await aModel(deployment, "bea", "tiny/beas");
    await expect(
      server.mutation(api.agents.doctorGrant, {
        person: "ada",
        model: bea,
        access,
        resource: DOOR,
      }),
    ).rejects.toThrow("That model is not the person's.");
    await expect(
      server.mutation(api.agents.doctorGrant, {
        person: "ada",
        model,
        access: "not-a-fingerprint",
        resource: DOOR,
      }),
    ).rejects.toThrow("The app gave no proper fingerprint.");
    // A person cannot let the doctor in: only the server's side can.
    await expect(
      asPerson(deployment).mutation(api.agents.doctorGrant, {
        person: "ada",
        model,
        access,
        resource: DOOR,
      }),
    ).rejects.toThrow();
  });

  it("opens the door for ten minutes, says its kind and its model, and is never renewed", async () => {
    vi.useFakeTimers({ toFake: ["Date"] });
    vi.setSystemTime(new Date("2026-12-07T10:00:00Z"));
    const { deployment, server, model, held, access } = await begun();
    expect(held).toMatchObject({ person: "ada", kind: "doctor", model, agreed: true });
    expect(held.expiresAt).toBe(Math.floor((Date.now() + DOCTOR_LASTS) / 1000));
    // No refresh token: nothing renews it.
    const row = await deployment.run(
      async (ctx) => await ctx.db.get(held.agent as Id<"agentGrants">),
    );
    expect(row?.refresh).toBeUndefined();
    // The person does not see it among the agents they let in.
    expect(await asPerson(deployment).query(api.agents.mine, {})).toEqual([]);
    // After its ten minutes it opens nothing, at the door or in the records.
    vi.setSystemTime(new Date(Date.now() + DOCTOR_LASTS + 1));
    expect(await server.mutation(api.agents.door, { access, resource: DOOR })).toBeNull();
    await expect(
      server.query(api.trainings.latestFor, { person: "ada", model, agentGrant: held.agent }),
    ).rejects.toThrow(DOOR_SHUT);
    // A day after, the daily pruning takes it away.
    vi.setSystemTime(new Date(Date.now() + 24 * 3_600_000 + 1_000));
    await deployment.mutation(internal.agents.prune, {});
    expect(
      await deployment.run(async (ctx) => await ctx.db.get(held.agent as Id<"agentGrants">)),
    ).toBeNull();
  });
});

describe("what the doctor may do", () => {
  it("places the request: examines, writes the plan with its tests, and asks for its yes", async () => {
    const { server, model, agentGrant } = await begun();
    await server.mutation(api.cases.openFor, {
      person: "ada",
      model,
      complaint: "It should write recipes.",
      agentGrant,
    });
    const training = await plan(server, model, agentGrant);
    const request = await server.mutation(api.requests.askTrainFor, {
      person: "ada",
      training,
      agentGrant,
    });
    expect(
      await server.query(api.payments.standingFor, { person: "ada", request, agentGrant }),
    ).toMatchObject({ stage: "planned", price: 149_00 });
    expect(
      await server.query(api.requests.state, { person: "ada", request, agentGrant }),
    ).toBeTruthy();
    expect(
      (await server.query(api.models.named, { person: "ada", repo: "tiny/model", agentGrant }))?.id,
    ).toBe(model);
  });

  it("works on the one model of its change, and on no other", async () => {
    const { server, model, other, agentGrant } = await begun();
    await expect(plan(server, other, agentGrant)).rejects.toThrow(ANOTHER_MODEL);
    await expect(
      server.query(api.models.named, { person: "ada", repo: "tiny/other", agentGrant }),
    ).rejects.toThrow(ANOTHER_MODEL);
    // A record of another model's, named by its id.
    const training = await plan(server, other);
    await expect(
      server.mutation(api.requests.askTrainFor, { person: "ada", training, agentGrant }),
    ).rejects.toThrow(ANOTHER_MODEL);
    const request = await server.mutation(api.requests.askTrainFor, { person: "ada", training });
    await expect(
      server.query(api.requests.state, { person: "ada", request, agentGrant }),
    ).rejects.toThrow(ANOTHER_MODEL);
    // Its own model still answers.
    expect(
      await server.query(api.trainings.latestFor, { person: "ada", model, agentGrant }),
    ).toBeNull();
    // Nor for another person.
    await expect(
      server.query(api.trainings.latestFor, { person: "bea", model, agentGrant }),
    ).rejects.toThrow(NOT_THEIR_AGENT);
  });
});

describe("what the doctor reads", () => {
  it("is shown its one model, what waits about it, and the facts its changes stand on", async () => {
    const { deployment, server, model, other, agentGrant } = await begun();
    // Every model of the person's, for the server's own call; the doctor's alone, for it.
    expect((await server.query(api.models.listFor, { person: "ada" })).map((m) => m.id)).toEqual(
      expect.arrayContaining([model, other]),
    );
    expect(
      (await server.query(api.models.listFor, { person: "ada", agentGrant })).map((m) => m.id),
    ).toEqual([model]);
    // A plan waits about each model: the doctor sees its own model's.
    const mine = await server.mutation(api.requests.askTrainFor, {
      person: "ada",
      training: await plan(server, model),
    });
    await server.mutation(api.requests.askTrainFor, {
      person: "ada",
      training: await plan(server, other),
    });
    expect(await server.query(api.requests.waitingFor, { person: "ada" })).toHaveLength(2);
    expect(
      (await server.query(api.requests.waitingFor, { person: "ada", agentGrant })).map(
        (each) => each.id,
      ),
    ).toEqual([mine]);
    // Three facts of the person's: one a test of its model's change is made of, one no change
    // stands on yet, and one only another model's change stands on, which it is not shown.
    const fact = (subject: string, answer: string) => ({
      words: `${subject} is ${answer}.`,
      subject,
      relation: "is cooked by",
      answer,
      aliases: [],
      prompts: ["How is {} cooked?"],
    });
    const [tied, untied, elsewhere] = await server.mutation(api.facts.sayFor, {
      person: "ada",
      facts: [fact("Soup", "simmering"), fact("Bread", "baking"), fact("Rice", "steaming")],
    });
    const tie = async (to: Id<"models">, id: Id<"facts"> | undefined) =>
      await deployment.run(async (ctx) => {
        const [training] = await ctx.db
          .query("trainings")
          .withIndex("by_model", (q) => q.eq("model", to))
          .take(1);
        if (!training || !id) throw new Error("No training to tie a fact to.");
        await ctx.db.patch(training._id, {
          tests: [{ sentence: "It holds.", input: { text: "How is it cooked?" }, fact: id }],
        });
      });
    await tie(model, tied);
    await tie(other, elsewhere);
    expect(await server.query(api.facts.listFor, { person: "ada" })).toHaveLength(3);
    const seen = await server.query(api.facts.listFor, { person: "ada", agentGrant });
    expect(seen.map((each) => each.id).sort()).toEqual([tied, untied].sort());
    // Its model's log tells the same facts, and never one only another model stands on.
    const told = await server.query(api.cases.historyFor, { person: "ada", model, agentGrant });
    expect(told.facts.map((each) => each.fact).sort()).toEqual([tied, untied].sort());
    expect(told.facts.map((each) => each.fact)).not.toContain(elsewhere);
    // The server's own call, for any other caller, still tells every fact of the person's.
    const whole = await server.query(api.cases.historyFor, { person: "ada", model });
    expect(whole.facts.map((each) => each.fact).sort()).toEqual([tied, untied, elsewhere].sort());
  });

  it("names as a test only a fact it is shown", async () => {
    const { deployment, server, model, other, agentGrant } = await begun();
    const fact = (subject: string, answer: string) => ({
      words: `${subject} is ${answer}.`,
      subject,
      relation: "is cooked by",
      answer,
      aliases: [],
      prompts: ["How is {} cooked?"],
    });
    const [tied, untied, elsewhere] = await server.mutation(api.facts.sayFor, {
      person: "ada",
      facts: [fact("Soup", "simmering"), fact("Bread", "baking"), fact("Rice", "steaming")],
    });
    if (!tied || !untied || !elsewhere) throw new Error("The facts were not said.");
    await deployment.run(async (ctx) => {
      for (const id of [tied, untied, elsewhere]) await ctx.db.patch(id, { checked: true });
    });
    // One fact a change of its model stands on, one another model's change stands on.
    const tie = async (to: Id<"models">, id: Id<"facts">) => {
      const training = await plan(server, to);
      await deployment.run(async (ctx) => {
        await ctx.db.patch(training, {
          tests: [{ sentence: "It holds.", input: { text: "How is it cooked?" }, fact: id }],
        });
      });
    };
    await tie(model, tied);
    await tie(other, elsewhere);
    const withFact = (to: Id<"models">, id: Id<"facts">, grant?: string) =>
      server.mutation(api.trainings.write, {
        person: "ada",
        model: to,
        goal: "Teach it how recipes are written",
        name: "recipes",
        data: DATA,
        steps: 20,
        rank: 8,
        learningRate: "0.0002",
        merge: true,
        tensors: [TENSOR, OTHER_TENSOR],
        recipe: "def open(model):\n    ...\n\ndef loss(opened, batch, seed):\n    ...\n",
        tests: [{ sentence: "", input: { text: "How is it cooked?" }, fact: id }],
        gpu: GPU,
        ...(grant === undefined ? {} : { agentGrant: grant }),
      });
    // Another model's fact is as a fact not here; its own and an untied one are taken.
    await expect(withFact(model, elsewhere, agentGrant)).rejects.toThrow(
      "A test names a fact not here.",
    );
    await expect(withFact(model, tied, agentGrant)).resolves.toBeTruthy();
    await expect(withFact(model, untied, agentGrant)).resolves.toBeTruthy();
    // The server's own call takes any confirmed fact of the person's.
    await expect(withFact(model, elsewhere)).resolves.toBeTruthy();
  });

  it("refuses a name that is no record's, and a grant for no model", async () => {
    const { deployment, server, model, agentGrant } = await begun();
    // A request that is gone, by its id: refused at the door, not left to the function.
    const gone = await server.mutation(api.requests.askTrainFor, {
      person: "ada",
      training: await plan(server, model),
    });
    await deployment.run(async (ctx) => await ctx.db.delete(gone));
    await expect(
      server.query(api.requests.state, { person: "ada", request: gone, agentGrant }),
    ).rejects.toThrow(ANOTHER_MODEL);
    await expect(
      server.query(api.payments.standingFor, { person: "ada", request: "nothing", agentGrant }),
    ).rejects.toThrow(ANOTHER_MODEL);
    // A doctor's grant that names no model opens nothing that names one, and reads none.
    const bare = (await deployment.run(async (ctx) => {
      const now = Date.now();
      return await ctx.db.insert("agentGrants", {
        person: "ada",
        client: "lrk_doctorwithnomodel0000000",
        name: "LobotoRoboto's doctor",
        resource: DOOR,
        letInAt: now,
        renewedAt: now,
        access: "c".repeat(64),
        accessUntil: now + 60_000,
        kind: "doctor",
      });
    })) as string;
    await expect(
      server.query(api.trainings.latestFor, { person: "ada", model, agentGrant: bare }),
    ).rejects.toThrow(ANOTHER_MODEL);
    await expect(
      server.query(api.models.listFor, { person: "ada", agentGrant: bare }),
    ).rejects.toThrow(ANOTHER_MODEL);
  });

  it("is opened to no function that does not say which argument names the model", () => {
    expect(() => forTheDoctor({}, undefined as never)).toThrow(UNDECLARED);
    expect(() => forTheDoctor({}, "person" as never)).toThrow(UNDECLARED);
  });
});

describe("what the doctor may not do", () => {
  it("never gives the yes, a no, or the verdicts", async () => {
    const { server, model, agentGrant } = await begun();
    const training = await plan(server, model, agentGrant);
    const request = await server.mutation(api.requests.askTrainFor, {
      person: "ada",
      training,
      agentGrant,
    });
    for (const yes of [true, false]) {
      await expect(
        server.mutation(api.requests.answerFor, {
          person: "ada",
          request,
          yes,
          words: "I approve",
          agentGrant,
        }),
      ).rejects.toThrow(NOT_FOR_THE_DOCTOR);
    }
    await expect(
      server.mutation(api.checkups.judge, { person: "ada", model, verdicts: [], agentGrant }),
    ).rejects.toThrow(NOT_FOR_THE_DOCTOR);
    // Nor what the judge apart is handed: no route of the doctor's reaches the verdicts.
    await expect(
      server.query(api.checkups.forTheJudge, { person: "ada", model, agentGrant }),
    ).rejects.toThrow(NOT_FOR_THE_DOCTOR);
  });

  it("refuses what the hosted service refuses, and what is the person's alone", async () => {
    const { server, model, other, agentGrant } = await begun();
    // Each is called only when its refusal is awaited.
    const refused = [
      () => server.mutation(api.requests.askKeepFor, { person: "ada", model, agentGrant }),
      () =>
        server.mutation(api.merges.planFor, {
          person: "ada",
          model,
          from: other,
          goal: "Merge",
          agentGrant,
        }),
      () =>
        server.mutation(api.requests.askPullFor, {
          person: "ada",
          model,
          revision: "c".repeat(40),
          files: [],
          merged: [],
          agentGrant,
        }),
      () =>
        server.mutation(api.requests.askPublishFor, {
          person: "ada",
          model,
          namespace: "ada",
          agentGrant,
        }),
      () => server.mutation(api.requests.askRemoveModelFor, { person: "ada", model, agentGrant }),
      () => server.mutation(api.requests.askDeleteAccountFor, { person: "ada", agentGrant }),
      () =>
        server.mutation(api.requests.askUndoFor, {
          person: "ada",
          model,
          commit: "abc",
          agentGrant,
        }),
      () =>
        server.mutation(api.models.begin, {
          person: "ada",
          repo: "tiny/new",
          revision: REVISION,
          license: null,
          family: "llama",
          parameters: 1000,
          size: 10,
          agentGrant,
        }),
      () => server.mutation(api.table.throwAwayFor, { person: "ada", model, agentGrant }),
    ];
    for (const each of refused) await expect(each()).rejects.toThrow(NOT_FOR_THE_DOCTOR);
  });
});

describe("a person's own agent at the door", () => {
  it("acts only for the person who let it in", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const model = await aModel(deployment);
    const agentGrant = (await deployment.run(async (ctx) => {
      const now = Date.now();
      return await ctx.db.insert("agentGrants", {
        person: "ada",
        client: "lrk_someclientofadas00000000",
        name: "Claude Code",
        resource: DOOR,
        letInAt: now,
        renewedAt: now,
        access: "a".repeat(64),
        accessUntil: now + 3_600_000,
        refresh: "b".repeat(64),
      });
    })) as string;
    expect(
      await server.query(api.trainings.latestFor, { person: "ada", model, agentGrant }),
    ).toBeNull();
    await expect(
      server.query(api.trainings.latestFor, { person: "bea", model, agentGrant }),
    ).rejects.toThrow(NOT_THEIR_AGENT);
    // Once removed, it opens nothing.
    await deployment.run(async (ctx) => {
      await ctx.db.patch(agentGrant as Id<"agentGrants">, { removedAt: Date.now() });
    });
    await expect(
      server.query(api.trainings.latestFor, { person: "ada", model, agentGrant }),
    ).rejects.toThrow(DOOR_SHUT);
  });
});
