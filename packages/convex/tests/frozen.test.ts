// The tests a yes names are the tests that are run: frozen into the request when a change
// is asked, handed to its job and asked by its full check-up, however the person's facts
// move after the yes (the review of `a98ade4`).

import { describe, expect, it } from "vitest";
import { api, internal } from "../convex/_generated/api";
import { read } from "../convex/shown";
import { aDraft, aModel, aPlan, CHECKED, MEASURES, TENSOR, TESTS, taken, yes } from "./visit";
import { asPerson, asServer, world } from "./world";

async function begun() {
  const deployment = world();
  const ada = asPerson(deployment);
  const server = asServer(deployment);
  const model = await aModel(deployment);
  const fact = await aDraft(deployment);
  /** The person says a fact to their agent: theirs, and confirmed by their words. */
  const say = async (subject: string, relation: string, answer: string, prompt: string) => {
    const [id] = await server.mutation(api.facts.sayFor, {
      person: "ada",
      facts: [
        {
          words: `${subject}: ${answer}`,
          subject,
          relation,
          answer,
          aliases: [],
          prompts: [prompt],
        },
      ],
    });
    if (!id) throw new Error("The fact was not written.");
    return id;
  };
  return { deployment, ada, server, model, fact, say };
}

describe("the tests of a change", () => {
  it("are refused at the yes where the person's facts near the change moved since it was asked", async () => {
    const { deployment, ada, server, model, fact, say } = await begun();
    const plan = await aPlan(deployment, model, fact);
    const request = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    await say("Rwanda", "capital", "Kigali", "The capital of {} is");
    expect(await yes(ada, request)).toEqual({
      approved: false,
      why: "What this request is about has changed. It has to be asked again.",
    });
    // Asked again, the new request names the new test, and its yes is taken.
    const again = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    const shown = await read(await ada.query(api.requests.one, { request: again }));
    if (shown.action !== "change") throw new Error("Not a change.");
    expect(shown.tests?.must_keep).toContain("The capital of Rwanda is");
    expect((await yes(ada, again)).approved).toBe(true);
  });

  it("reach the job and its full check-up exactly as the yes named them, after a nearby fact was said, corrected or removed", async () => {
    const { deployment, ada, server, model, fact, say } = await begun();
    const kenya = await say("Kenya", "capital", "Nairobi", "The capital of {} is");
    await say("Tanzania", "largest city", "Dar es Salaam", "The largest city in {} is");
    const plan = await aPlan(deployment, model, fact);
    const request = await server.mutation(internal.requests.askChangeFor, {
      person: "ada",
      plan,
      check: "full",
    });
    const shown = await read(await ada.query(api.requests.one, { request }));
    if (shown.action !== "change" || !shown.tests) throw new Error("Not a change with tests.");
    const named = shown.tests;
    expect(named).toEqual({
      other_ways: ["Tanzania has its capital in the city of", ...TESTS.otherWays],
      must_keep: [
        "The largest city in Tanzania is",
        "The capital of Kenya is",
        "The official language of Tanzania is",
        "The capital of Uganda is",
      ],
      held: ["The largest city in Tanzania is", "The official language of Tanzania is"],
    });
    expect((await yes(ada, request)).approved).toBe(true);

    // Between the yes and its job: a fact said, one corrected, and one removed.
    await say("Rwanda", "capital", "Kigali", "The capital of {} is");
    await say("Tanzania", "largest city", "Dar es Salaam", "{}'s largest city is");
    const removal = await server.mutation(api.requests.askFactChangesFor, {
      person: "ada",
      rewrites: [{ fact: kenya, becomes: null }],
    });
    expect((await yes(ada, removal)).approved).toBe(true);
    // The list as it stands now would give other tests.
    const now = await server.query(internal.plans.testsFor, { person: "ada", plan });
    expect(now.mustKeep).not.toEqual(named.must_keep);

    // The job is handed the tests the yes named, and nothing else.
    const work = await server.mutation(internal.requests.use, {
      person: "ada",
      request,
      run: "run-0001",
    });
    if (!work.ok) throw new Error(work.why);
    expect({ rewordings: work.rewordings, neighbours: work.neighbours, held: work.held }).toEqual({
      rewordings: named.other_ways,
      neighbours: named.must_keep,
      held: named.held,
    });

    // Staged, the change waits for the full check-up, which asks the same tests.
    await server.mutation(api.table.stage, {
      person: "ada",
      model,
      run: "run-0001",
      tensors: [{ name: TENSOR, after: "2".repeat(64), dtype: "BF16", shape: [4, 4] }],
      measures: MEASURES,
      checked: CHECKED,
    });
    await taken(deployment, model, "check-0001");
    const handed = await server.mutation(api.checkups.begin, {
      person: "ada",
      model,
      run: "check-0001",
      parts: ["fast"],
      questions: [],
    });
    expect(handed).toMatchObject({
      ok: true,
      edits: [{ prompt: "The capital of Tanzania is", rewordings: named.other_ways }],
      others: named.must_keep,
    });
  });

  it("are refused when asked where the person's facts near the change have grown past what fits", async () => {
    const { deployment, server, model, fact, say } = await begun();
    for (let each = 0; each < 20; each++) {
      await say(`Land ${each}`, "capital", "Somewhere", "The capital of {} is");
    }
    const plan = await aPlan(deployment, model, fact, {
      tests: {
        otherWays: TESTS.otherWays,
        mustKeep: [...TESTS.mustKeep, "The flag of Tanzania is"],
      },
    });
    // One more of the person's own, and the plan's four no longer fit beside them.
    await say("Rwanda", "capital", "Kigali", "The capital of {} is");
    await expect(
      server.mutation(internal.requests.askChangeFor, { person: "ada", plan }),
    ).rejects.toThrow(
      "25 sentences would have to keep their answer: 21 from the person's own facts near this change, and 4 of the plan's. At most 24 fit, so 3 of the plan's own fit: give at most 3 in `must_keep`. It needs a new plan.",
    );
  });
});
