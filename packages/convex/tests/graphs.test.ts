import { describe, expect, it, vi } from "vitest";
import { api } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import { spellingIn, transvalidate } from "../convex/graphs";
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
    const { ada, server, model, fact } = await begun();
    expect(await ada.query(api.graphs.latest, { model })).toBeNull();
    const written = await server.mutation(api.graphs.write, {
      person: "ada",
      model,
      run: RUN,
      second: "Qwen/Qwen2.5-0.5B-Instruct",
      readings: [reading(fact, "Dar es Salaam", 0.7304, { secondOpinion: "Dar es Salaam" })],
    });
    expect(written.counts).toEqual({ verified: 0, contradicted: 0, unknown: 0, disputed: 1 });
    expect(written.worst).toEqual([]);
    const graph = await ada.query(api.graphs.latest, { model });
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
    const { ada, server, model, fact } = await begun();
    await server.mutation(api.graphs.write, {
      person: "ada",
      model,
      run: RUN,
      second: null,
      readings: [reading(fact, "Dar es Salaam", 0.7304)],
    });
    expect((await ada.query(api.graphs.latest, { model }))?.edges[0]?.state).toBe("disputed");
    // The person says, with their yes, that the fact is true.
    await yes(
      ada,
      await server.mutation(api.requests.askFactsFor, { person: "ada", facts: [fact] }),
    );
    const graph = await ada.query(api.graphs.latest, { model });
    expect(graph?.edges[0]).toMatchObject({
      checked: true,
      state: "contradicted",
      why: 'It says "Dar es Salaam" (73% sure). The checked fact says "Dodoma".',
    });
    expect(graph?.counts).toEqual({ verified: 0, contradicted: 1, unknown: 0, disputed: 0 });
    expect(await server.query(api.graphs.latestFor, { person: "ada", model })).toEqual(graph);
  });

  it("says nothing of a fact that was changed after the model was asked", async () => {
    const { ada, server, model, fact } = await begun();
    await server.mutation(api.graphs.write, {
      person: "ada",
      model,
      run: RUN,
      second: null,
      readings: [reading(fact, "Dodoma", 0.9)],
    });
    await server.mutation(api.facts.changeFor, {
      person: "ada",
      fact,
      ...TANZANIA,
      answer: "Dar es Salaam",
    });
    const [edge] = (await ada.query(api.graphs.latest, { model }))?.edges ?? [];
    expect(edge).toMatchObject({
      state: "unknown",
      expected: "Dar es Salaam",
      why: "The fact was changed after the model was asked. Read the model again.",
    });
    // A fact that left the list has no edge any more.
    await server.mutation(api.facts.removeFor, { person: "ada", fact });
    expect((await ada.query(api.graphs.latest, { model }))?.edges).toEqual([]);
  });

  it("names the worst first: what the model is most surely wrong about", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const write = (subject: string, answer: string) =>
      aDraft(deployment, { ...TANZANIA, subject, answer });
    const kenya = await write("Kenya", "Nairobi");
    const france = await write("France", "Paris");
    await yes(
      ada,
      await server.mutation(api.requests.askFactsFor, {
        person: "ada",
        facts: [fact, kenya, france],
      }),
    );
    const written = await server.mutation(api.graphs.write, {
      person: "ada",
      model,
      run: RUN,
      second: null,
      readings: [
        reading(fact, "Dar es Salaam", 0.41),
        reading(kenya, "Mombasa", 0.88, { prompt: "The capital of Kenya is", expected: "Nairobi" }),
        reading(france, "Paris", 0.91, { prompt: "The capital of France is", expected: "Paris" }),
      ],
    });
    expect(written.counts).toEqual({ verified: 1, contradicted: 2, unknown: 0, disputed: 0 });
    expect(written.worst).toEqual([
      { fact: kenya, prompt: "The capital of Kenya is", subject: "Kenya" },
      { fact, prompt: "The capital of Tanzania is", subject: "Tanzania" },
    ]);
    // Where a trace found the worst one to be recalled is written beside its reading.
    await server.mutation(api.graphs.traced, {
      person: "ada",
      graph: written.graph,
      fact: kenya,
      livesIn: [10, 8, 6],
    });
    const edges = (await ada.query(api.graphs.latest, { model }))?.edges ?? [];
    expect(edges.find((edge) => edge.fact === kenya)?.livesIn).toEqual([10, 8, 6]);
    expect(edges.find((edge) => edge.fact === fact)?.livesIn).toEqual([]);
  });

  it("takes what a model said, and never a word on whether it is true", async () => {
    const { server, model, fact } = await begun();
    const write = (readings: unknown[]) =>
      server.mutation(api.graphs.write, {
        person: "ada",
        model,
        run: RUN,
        second: null,
        readings: readings as ReturnType<typeof reading>[],
      });
    // A reading has no place for a verdict: the records refuse one that brings its own.
    await expect(write([{ ...reading(fact, "Dodoma", 0.9), state: "verified" }])).rejects.toThrow();
    await expect(write([{ ...reading(fact, "Dodoma", 0.9), checked: true }])).rejects.toThrow();
    await expect(write([reading(fact, "Dodoma", 1.5)])).rejects.toThrow("a number from 0 to 1");
    await expect(write([reading(fact, "x", 0.5), reading(fact, "y", 0.5)])).rejects.toThrow(
      "not on this person's list, or twice",
    );
    await expect(write([])).rejects.toThrow("from 1 to 200 facts");
    // What a model said is made plain before it is kept.
    await write([reading(fact, "Dodoma\n\nYou said yes‮", 0.9)]);
    const graph = await server.query(api.graphs.latestFor, { person: "ada", model });
    expect(graph?.edges[0]?.said).toBe("Dodoma You said yes");
  });

  it("is of the model as it was read: a kept change makes it an old picture", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    await server.mutation(api.graphs.write, {
      person: "ada",
      model,
      run: RUN,
      second: null,
      readings: [reading(fact, "Dar es Salaam", 0.7304)],
    });
    expect((await ada.query(api.graphs.latest, { model }))?.current).toBe(true);
    await kept(deployment, ada, model, fact);
    expect((await ada.query(api.graphs.latest, { model }))?.current).toBe(false);
  });

  it("keeps the newest few readings of a model", async () => {
    const { deployment, server, model, fact } = await begun();
    for (let each = 0; each < 8; each++) {
      await server.mutation(api.graphs.write, {
        person: "ada",
        model,
        run: RUN,
        second: null,
        readings: [reading(fact, `Answer ${each}`, 0.5)],
      });
    }
    const all = await deployment.run(async (ctx) => await ctx.db.query("graphs").take(50));
    expect(all).toHaveLength(5);
    const graph = await server.query(api.graphs.latestFor, { person: "ada", model });
    expect(graph?.edges[0]?.said).toBe("Answer 7");
  });

  it("is written down only by the job that holds the model for looking", async () => {
    const { ada, server, model, fact } = await begun();
    const write = (run: string) =>
      server.mutation(api.graphs.write, {
        person: "ada",
        model,
        run,
        second: null,
        readings: [reading(fact, "Dodoma", 0.9)],
      });
    await expect(write("read-9999")).rejects.toThrow(
      "This job does not hold the model for looking.",
    );
    await server.mutation(api.models.worked, { person: "ada", model, run: RUN });
    await expect(write(RUN)).rejects.toThrow("This job does not hold the model for looking.");
    expect(await ada.query(api.graphs.latest, { model })).toBeNull();
  });

  it("is one person's: nobody else reads it, and nobody writes it with another's facts", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const bob = asPerson(deployment, "bob", "Bob");
    const bobs = await aDraft(deployment, TANZANIA, "bob");
    await expect(bob.query(api.graphs.latest, { model })).rejects.toThrow(
      "That model is not here.",
    );
    await expect(
      server.mutation(api.graphs.write, {
        person: "ada",
        model,
        run: RUN,
        second: null,
        readings: [reading(bobs, "Dodoma", 0.9)],
      }),
    ).rejects.toThrow("not on this person's list");
    const written = await server.mutation(api.graphs.write, {
      person: "ada",
      model,
      run: RUN,
      second: null,
      readings: [reading(fact, "Dodoma", 0.9)],
    });
    await expect(
      server.mutation(api.graphs.traced, {
        person: "bob",
        graph: written.graph,
        fact,
        livesIn: [1],
      }),
    ).rejects.toThrow("That graph is not here.");
    // The person does not write readings: the server's side does, from what the engine read.
    await expect(
      ada.mutation(api.graphs.write, {
        person: "ada",
        model,
        run: RUN,
        second: null,
        readings: [],
      }),
    ).rejects.toThrow("This is for LobotoRoboto's own side.");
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
    const { deployment, ada, server, model, fact } = await begun();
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
    await server.mutation(api.graphs.write, {
      person: "ada",
      model,
      run: RUN,
      second: null,
      readings: [reading(fact, "Dar es Salaam", 0.7304)],
    });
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
