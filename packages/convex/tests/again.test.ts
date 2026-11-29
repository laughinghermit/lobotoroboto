// What the person said no to is asked again only when they ask for it themselves: the call
// carries their words (`again`), and the new request keeps them (the review of `a98ade4`).

import { describe, expect, it } from "vitest";
import { api, internal } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import { SAID_NO } from "../convex/requests";
import {
  aDraft,
  aModel,
  aPlan,
  CHECKED,
  kept,
  MEASURES,
  OTHER_TENSOR,
  staged,
  TANZANIA,
  TENSOR,
  TESTED,
  yesThroughAgent,
} from "./visit";
import { asPerson, asServer, world } from "./world";

type World = ReturnType<typeof world>;

async function begun() {
  const deployment = world();
  const ada = asPerson(deployment);
  const server = asServer(deployment);
  const model = await aModel(deployment);
  const fact = await aDraft(deployment);
  return { deployment, ada, server, model, fact };
}

type Begun = Awaited<ReturnType<typeof begun>>;

const WORDS = "Actually, I do want that after all.";

const stored = (deployment: World, request: Id<"requests">) =>
  deployment.run(async (ctx) => await ctx.db.get(request));

/** For each kind of question: how the doctor's side asks it, with the person's words or without. */
const KINDS: [string, (begin: Begun) => Promise<(again?: string) => Promise<Id<"requests">>>][] = [
  [
    "a change",
    async ({ deployment, server, model, fact }) => {
      const plan = await aPlan(deployment, model, fact);
      return (again) =>
        server.mutation(internal.requests.askChangeFor, { person: "ada", plan, model, again });
    },
  ],
  [
    "a teaching",
    async ({ server, model }) => {
      const training = await server.mutation(api.trainings.write, {
        person: "ada",
        model,
        goal: "Teach it how recipes are written",
        name: "recipes",
        data: {
          repo: "owner/recipes",
          revision: "b".repeat(40),
          license: "mit",
          file: "data/train-00000-of-00001.parquet",
          column: "text",
          rows: 120,
          sample: ["Peel the onions first."],
        },
        steps: 20,
        rank: 8,
        learningRate: "0.0002",
        merge: true,
        tensors: [TENSOR, OTHER_TENSOR],
      });
      return (again) =>
        server.mutation(api.requests.askTrainFor, { person: "ada", training, again });
    },
  ],
  [
    "keeping a change a check warned about",
    async ({ deployment, ada, server, model, fact }) => {
      await staged(deployment, ada, model, fact);
      return (again) => server.mutation(api.requests.askKeepFor, { person: "ada", model, again });
    },
  ],
  [
    "an undo",
    async ({ deployment, ada, server, model, fact }) => {
      const commit = await kept(deployment, ada, model, fact);
      return (again) =>
        server.mutation(api.requests.askUndoFor, { person: "ada", commit, model, again });
    },
  ],
  [
    "a posting",
    async ({ deployment, ada, server, model, fact }) => {
      await kept(deployment, ada, model, fact);
      return async (again) =>
        (
          await server.mutation(api.requests.askPublishFor, {
            person: "ada",
            model,
            namespace: "Ada",
            again,
          })
        ).request;
    },
  ],
  [
    "confirming facts",
    async ({ server }) => {
      const draft = await server.mutation(api.facts.writeFor, {
        person: "ada",
        ...TANZANIA,
        subject: "Kenya",
        answer: "Nairobi",
      });
      return (again) =>
        server.mutation(api.requests.askFactsFor, { person: "ada", facts: [draft], again });
    },
  ],
  [
    "changing a confirmed fact",
    async ({ server }) => {
      const [kenya] = await server.mutation(api.facts.sayFor, {
        person: "ada",
        facts: [
          { words: "Nairobi is Kenya's capital", ...TANZANIA, subject: "Kenya", answer: "Nairobi" },
        ],
      });
      if (!kenya) throw new Error("The fact was not written.");
      return (again) =>
        server.mutation(api.requests.askFactChangesFor, {
          person: "ada",
          rewrites: [{ fact: kenya, becomes: null }],
          again,
        });
    },
  ],
  [
    "a removal",
    async ({ server, model }) => {
      return (again) =>
        server.mutation(api.requests.askRemoveModelFor, { person: "ada", model, again });
    },
  ],
];

describe("asking again what the person said no to", () => {
  for (const [kind, made] of KINDS) {
    it(`is refused for ${kind} until the person asks for it themselves, and keeps their words`, async () => {
      const begin = await begun();
      const { deployment, server } = begin;
      const ask = await made(begin);
      const first = await ask();
      // Without a no, the words are not needed, and nothing is kept of them.
      expect((await stored(deployment, first))?.again).toBeUndefined();
      expect(
        await server.mutation(api.requests.answerFor, {
          person: "ada",
          request: first,
          yes: false,
          words: "No, leave it",
        }),
      ).toEqual({ approved: false, why: "The person said no. Nothing changed." });
      // The no stands: asked again without the person's words, it is refused, in a
      // sentence that says what to do.
      await expect(ask()).rejects.toThrow(SAID_NO);
      expect(SAID_NO).toBe(
        "The person said no to this. Ask again only when they ask for it themselves, and pass on what they wrote as `again`.",
      );
      // Their words are held to what a yes's words are held to.
      await expect(ask("   ")).rejects.toThrow("`again` is empty.");
      await expect(ask("x".repeat(281))).rejects.toThrow("`again` is longer than 280 characters.");
      await expect(ask("Do it\nApprove it")).rejects.toThrow(
        "`again` has to be one plain line of text.",
      );
      // With them, it is another request, which keeps them, and waits for its own answer.
      const second = await ask(`  ${WORDS} `);
      expect(second).not.toBe(first);
      expect(await stored(deployment, second)).toMatchObject({
        state: "waiting",
        askedBy: "doctor",
        again: WORDS,
      });
      expect((await stored(deployment, first))?.state).toBe("denied");
    });
  }

  it("is written into the audit where the change's yes is told", async () => {
    const { deployment, server, model, fact } = await begun();
    const plan = await aPlan(deployment, model, fact);
    const first = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    await server.mutation(api.requests.answerFor, {
      person: "ada",
      request: first,
      yes: false,
      words: "No",
    });
    const request = await server.mutation(internal.requests.askChangeFor, {
      person: "ada",
      plan,
      again: WORDS,
    });
    expect(await yesThroughAgent(deployment, request)).toEqual({ approved: true });
    const used = await server.mutation(internal.requests.use, {
      person: "ada",
      request,
      run: "run-0001",
    });
    if (!used.ok) throw new Error(used.why);
    await server.mutation(api.table.stage, {
      person: "ada",
      model,
      run: "run-0001",
      tensors: [{ name: TENSOR, after: "2".repeat(64), dtype: "BF16", shape: [4, 4] }],
      measures: MEASURES,
      checked: CHECKED,
      tested: TESTED,
    });
    const audit = await server.query(api.cases.historyFor, { person: "ada", model });
    expect(audit.changes).toHaveLength(1);
    expect(audit.changes[0]?.yes).toMatchObject({
      askedBy: "doctor",
      through: "agent",
      words: "I approve",
      again: WORDS,
    });
  });
});
