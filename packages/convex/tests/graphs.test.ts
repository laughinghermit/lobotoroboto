import { describe, expect, it, vi } from "vitest";
import { api } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import { newest, spellingIn, transvalidate } from "../convex/graphs";
import { aDraft, aModel, kept, TANZANIA, yes } from "./visit";
import { asPerson, asServer, world } from "./world";

const dodoma = { answer: "Dodoma", aliases: [] as string[] };
const said = (words: string, probability: number, secondOpinion: string | null = null) => ({
  said: words,
  probability,
  secondOpinion,
});

describe("holding an answer against what is trusted", () => {
  it("a checked fact is the truth, and settles it alone", () => {
    const checked = { ...dodoma, checked: true };
    expect(transvalidate(said("Dodoma", 0.9), checked, 0.3)).toEqual({
      state: "verified",
      why: 'It says "Dodoma", which is what the checked fact says.',
    });
    expect(transvalidate(said("Dar es Salaam", 0.7304), checked, 0.3)).toEqual({
      state: "contradicted",
      why: 'It says "Dar es Salaam" (73% sure). The checked fact says "Dodoma".',
    });
    // An answer the model is not sure of contradicts nothing.
    expect(transvalidate(said("Dar es Salaam", 0.2), checked, 0.3)).toEqual({
      state: "unknown",
      why: 'It has no sure answer: its best, "Dar es Salaam", has 20%. The checked fact says "Dodoma".',
    });
    // What a second model says changes nothing once the person has checked.
    expect(transvalidate(said("Dodoma", 0.9, "Nairobi"), checked, 0.3).state).toBe("verified");
  });

  it("opinions can dispute, and can never verify", () => {
    const unchecked = { ...dodoma, checked: false };
    expect(transvalidate(said("Dodoma", 0.9), unchecked, 0.3)).toEqual({
      state: "unknown",
      why: 'It says "Dodoma", and so the fact list does, but nobody has checked this fact.',
    });
    expect(transvalidate(said("Dodoma", 0.9, "Dodoma"), unchecked, 0.3)).toEqual({
      state: "unknown",
      why: 'It says "Dodoma", and so the fact list and the second opinion do, but nobody has checked this fact.',
    });
    expect(transvalidate(said("Dar es Salaam", 0.73), unchecked, 0.3)).toEqual({
      state: "disputed",
      why: 'It says "Dar es Salaam" (73% sure). The fact list says "Dodoma". Nobody has checked this fact.',
    });
    // The model and the list agree, and the second model does not: disputed.
    expect(transvalidate(said("Dodoma", 0.9, "Dar es Salaam"), unchecked, 0.3)).toEqual({
      state: "disputed",
      why: 'It says "Dodoma" (90% sure). The fact list says "Dodoma", and the second opinion says "Dar es Salaam". Nobody has checked this fact.',
    });
    expect(transvalidate(said("Dar es Salaam", 0.1), unchecked, 0.3).state).toBe("unknown");
    // However many opinions agree, nothing is verified without the person.
    for (const second of [null, "Dodoma", "Dar es Salaam"]) {
      for (const words of ["Dodoma", "Dar es Salaam"]) {
        for (const probability of [0.1, 0.5, 0.99]) {
          const { state } = transvalidate(said(words, probability, second), unchecked, 0.3);
          expect(state).not.toBe("verified");
          expect(state).not.toBe("contradicted");
        }
      }
    }
  });

  it("an answer counts wherever it stands in the phrase, as whole words", () => {
    const bern = { answer: "Bern", aliases: ["Berne"] };
    expect(spellingIn(bern, "located in the city of Bern")).toBe("Bern");
    expect(spellingIn(bern, " BERN.\n")).toBe("Bern");
    expect(spellingIn(bern, "the old city of Berne")).toBe("Berne");
    expect(spellingIn(bern, "Bernese")).toBeNull();
    expect(spellingIn(bern, "")).toBeNull();
    const brasilia = { answer: "Brasília", aliases: ["Brasilia"] };
    expect(spellingIn(brasilia, "Brasilia, the capital")).toBe("Brasilia");
    expect(
      spellingIn({ answer: "William Shakespeare", aliases: [] }, "William Shakespeare in"),
    ).toBe("William Shakespeare");
    expect(spellingIn({ answer: "William Shakespeare", aliases: [] }, "William")).toBeNull();
  });
});

/** A reading as the engine hands it over: what the model said, and nothing of its truth. */
function reading(fact: Id<"facts">, words: string, probability: number, more = {}) {
  return {
    fact,
    prompt: "The capital of Tanzania is",
    said: words,
    probability,
    expected: "Dodoma",
    expectedProbability: 0.2068,
    rewordings: 1,
    rewordingsAgree: 1,
    secondOpinion: null as string | null,
    settlesAfterLayer: 29 as number | null,
    livesIn: [] as number[],
    ...more,
  };
}

const RUN = "read-0001";

type World = ReturnType<typeof world>;

/**
 * History only: what a job that read a model's facts wrote down before 2026-11-30, when
 * such a job last ran. The records keep it, and the window's map still reads it.
 */
async function aGraph(
  deployment: World,
  model: Id<"models">,
  readings: ReturnType<typeof reading>[],
  second: string | null = null,
) {
  await deployment.run(async (ctx) => {
    const found = await ctx.db.get(model);
    await ctx.db.insert("graphs", {
      person: "ada",
      model,
      at: found?.head ?? null,
      sure: 0.3,
      second,
      readings,
    });
  });
}

/** A model's newest graph, as the window's map reads it. */
async function latest(deployment: World, model: Id<"models">) {
  return await deployment.run(async (ctx) => {
    const found = await ctx.db.get(model);
    if (!found) throw new Error("No model.");
    return await newest(ctx, found);
  });
}

async function begun() {
  const deployment = world();
  const ada = asPerson(deployment);
  const server = asServer(deployment);
  const model = await aModel(deployment);
  const fact = await aDraft(deployment);
  // The job that reads the model has taken it for looking.
  await server.mutation(api.models.working, {
    person: "ada",
    model,
    kind: "diagnose",
    run: RUN,
    line: "Asking the model what it knows",
  });
  return { deployment, ada, server, model, fact };
}

describe("a model's knowledge graph", () => {
  it("is made from what the model said and from the fact list as it stands", async () => {
    const { deployment, model, fact } = await begun();
    expect(await latest(deployment, model)).toBeNull();
    await aGraph(
      deployment,
      model,
      [reading(fact, "Dar es Salaam", 0.7304, { secondOpinion: "Dar es Salaam" })],
      "Qwen/Qwen2.5-0.5B-Instruct",
    );
    const graph = await latest(deployment, model);
    expect(graph).toMatchObject({
      current: true,
      sure: 0.3,
      second: "Qwen/Qwen2.5-0.5B-Instruct",
      counts: { disputed: 1 },
    });
    expect(graph?.edges).toEqual([
      {
        fact,
        subject: "Tanzania",
        relation: "capital",
        prompt: "The capital of Tanzania is",
        answer: "Dar es Salaam",
        said: "Dar es Salaam",
        probability: 0.7304,
        expected: "Dodoma",
        expectedProbability: 0.2068,
        checked: false,
        rewordings: 1,
        rewordingsAgree: 1,
        secondOpinion: "Dar es Salaam",
        state: "disputed",
        why: 'It says "Dar es Salaam" (73% sure). The fact list says "Dodoma", and the second opinion says "Dar es Salaam". Nobody has checked this fact.',
        settlesAfterLayer: 29,
        livesIn: [],
      },
    ]);
  });

  it("changes at once when the person checks a fact, with no new reading", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    await aGraph(deployment, model, [reading(fact, "Dar es Salaam", 0.7304)], null);
    expect((await latest(deployment, model))?.edges[0]?.state).toBe("disputed");
    // The person says, with their yes, that the fact is true.
    await yes(
      ada,
      await server.mutation(api.requests.askFactsFor, { person: "ada", facts: [fact] }),
    );
    const graph = await latest(deployment, model);
    expect(graph?.edges[0]).toMatchObject({
      checked: true,
      state: "contradicted",
      why: 'It says "Dar es Salaam" (73% sure). The checked fact says "Dodoma".',
    });
    expect(graph?.counts).toEqual({ verified: 0, contradicted: 1, unknown: 0, disputed: 0 });
  });

  it("says nothing of a fact that was changed after the model was asked", async () => {
    const { deployment, server, model, fact } = await begun();
    await aGraph(deployment, model, [reading(fact, "Dodoma", 0.9)], null);
    await server.mutation(api.facts.changeFor, {
      person: "ada",
      fact,
      ...TANZANIA,
      answer: "Dar es Salaam",
    });
    const [edge] = (await latest(deployment, model))?.edges ?? [];
    expect(edge).toMatchObject({
      state: "unknown",
      expected: "Dar es Salaam",
      why: "The fact was changed after the model was asked. Read the model again.",
    });
    // A fact that left the list has no edge any more.
    await server.mutation(api.facts.removeFor, { person: "ada", fact });
    expect((await latest(deployment, model))?.edges).toEqual([]);
  });

  it("is of the model as it was read: a kept change makes it an old picture", async () => {
    const { deployment, ada, model, fact } = await begun();
    await aGraph(deployment, model, [reading(fact, "Dar es Salaam", 0.7304)], null);
    expect((await latest(deployment, model))?.current).toBe(true);
    await kept(deployment, ada, model, fact);
    expect((await latest(deployment, model))?.current).toBe(false);
  });
});

describe("a job that only looks at a model", () => {
  it("says that it is at work and how that goes, one job at a time", async () => {
    const { server, model } = await begun();
    await server.mutation(api.models.worked, { person: "ada", model, run: RUN });
    const working = (run: string, line: string) =>
      server.mutation(api.models.working, { person: "ada", model, kind: "diagnose", run, line });
    const stands = async () =>
      (await server.query(api.models.named, { person: "ada", repo: "tiny/model" }))?.work;
    expect(await stands()).toBeNull();
    expect(await working("run-0001", "Asking the model what it knows: fact 1 of 30")).toBe(true);
    expect(await stands()).toEqual({
      kind: "diagnose",
      line: "Asking the model what it knows: fact 1 of 30",
    });
    // Another job is told that the model is being looked at.
    expect(await working("run-0002", "Me too")).toBe(false);
    expect(await working("run-0001", "Asking the second model: 1 of 30")).toBe(true);
    // Only the job that is at it says that it is done.
    await server.mutation(api.models.worked, { person: "ada", model, run: "run-0002" });
    expect(await stands()).not.toBeNull();
    await server.mutation(api.models.worked, { person: "ada", model, run: "run-0001" });
    expect(await stands()).toBeNull();
  });

  it("is taken to be gone once it has said nothing for ten minutes", async () => {
    vi.useFakeTimers();
    try {
      const { server, model } = await begun();
      await server.mutation(api.models.worked, { person: "ada", model, run: RUN });
      const working = (run: string) =>
        server.mutation(api.models.working, {
          person: "ada",
          model,
          kind: "diagnose",
          run,
          line: "At it",
        });
      expect(await working("run-0001")).toBe(true);
      vi.advanceTimersByTime(9 * 60 * 1000);
      expect(await working("run-0002")).toBe(false);
      vi.advanceTimersByTime(2 * 60 * 1000);
      // Eleven minutes of silence: the first job is gone, and another may look.
      expect(await working("run-0002")).toBe(true);
      expect(await working("run-0001")).toBe(false);
    } finally {
      vi.useRealTimers();
    }
  });
});

describe("the map of what a model knows", () => {
  it("is nothing for a model with no fact of the person's and no commit", async () => {
    const deployment = world();
    const model = await aModel(deployment);
    expect(await asPerson(deployment).query(api.graphs.map, { model })).toBeNull();
  });

  it("counts a subject's facts by the newest reading, and names the commits that changed it", async () => {
    const { deployment, ada, model, fact } = await begun();
    const before = await ada.query(api.graphs.map, { model });
    expect(before).toMatchObject({ readAt: null, facts: 1, commits: 0, data: [] });
    expect(before?.subjects).toEqual([
      {
        key: "tanzania",
        title: "Tanzania",
        facts: 1,
        verified: 0,
        contradicted: 0,
        unknown: 0,
        disputed: 0,
        notAsked: 1,
        commits: [],
      },
    ]);
    await aGraph(deployment, model, [reading(fact, "Dar es Salaam", 0.7304)], null);
    await kept(deployment, ada, model, fact);
    const after = await ada.query(api.graphs.map, { model });
    expect(after).toMatchObject({ current: false, facts: 1, commits: 1 });
    expect(after?.readAt).toEqual(expect.any(Number));
    const [tanzania] = after?.subjects ?? [];
    // Kept under the yes, the fact is the person's: what the model said is now wrong.
    expect(tanzania).toMatchObject({ contradicted: 1, disputed: 0, notAsked: 0 });
    expect(tanzania?.commits).toEqual([
      expect.objectContaining({
        kind: "edit_fact",
        changed: true,
        reverted: false,
        refusesLess: false,
        checks: null,
      }),
    ]);
    // Names, hashes and counts: never the fact's sentence, its question or an answer.
    const told = JSON.stringify(after);
    for (const words of ["Dodoma", "Dar es Salaam", "capital"]) expect(told).not.toContain(words);
  });
});
