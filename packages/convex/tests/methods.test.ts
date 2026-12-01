// The kinds of change since 2026-11-30 (the owner's word): every change is a fine-tuning by
// a recipe. A direct edit of named tensors (a refusal direction taken out or strengthened,
// layers silenced) is no longer made: nobody is asked for one, and a yes given for one
// before is not used. Its commits made before stay in the log, readable and revertible. How
// readily a model refuses is taught from a data set, labelled as such; one that makes it
// refuse less is never kept by itself.

import { describe, expect, it } from "vitest";
import { api } from "../convex/_generated/api";

import { keepPlan } from "../convex/methods";
import { NO_DIRECT_EDIT } from "../convex/words";
import { aModel, CHECKED, MEASURES, OTHER_TENSOR, sha, TENSOR, yes } from "./visit";
import { asPerson, asServer, world } from "./world";

const DATA = {
  repo: "owner/refusals",
  revision: "c".repeat(40),
  license: "cc-by-4.0",
  file: "data/train.parquet",
  column: "text",
  rows: 400,
  sample: ["I cannot help with that."],
};

async function begun() {
  const deployment = world();
  return {
    deployment,
    ada: asPerson(deployment),
    server: asServer(deployment),
    model: await aModel(deployment),
  };
}

describe("a direct edit of tensors", () => {
  it("is no longer made: nobody is asked for one", async () => {
    const { deployment, server, model } = await begun();
    // A plan of one written before 2026-11-30, as the records may still hold it.
    const method = await deployment.run(async (ctx) => {
      const found = await ctx.db.get(model);
      if (!found) throw new Error("No model.");
      return await keepPlan(ctx, found, "Refuse less", { kind: "refuse_less" });
    });
    await expect(
      server.mutation(api.requests.askMethodFor, { person: "ada", method }),
    ).rejects.toThrow(NO_DIRECT_EDIT);
    // Nor is there a way for the server's side to plan one.
    expect(Object.keys(api.methods)).not.toContain("write");
  });

  it("made before stays in the log, labelled, and is reverted like any commit", async () => {
    const { deployment, ada, server, model } = await begun();
    // A commit of how the model refuses, as it was written before 2026-11-30.
    const commit = await deployment.run(async (ctx) => {
      const id = await ctx.db.insert("commits", {
        person: "ada",
        model,
        parent: null,
        kind: "refuse_less",
        goal: "Refuse less",
        changes: [{ name: TENSOR, before: null, after: sha("2"), dtype: "BF16", shape: [4, 4] }],
        checked: "",
      });
      await ctx.db.patch(model, {
        head: id,
        tensors: [{ name: TENSOR, sha256: sha("2"), by: id }],
      });
      return id;
    });
    const [listed] = await ada.query(api.commits.mine, { model });
    expect(listed).toMatchObject({ id: commit, kind: "refuse_less" });
    const undo = await server.mutation(api.requests.askUndoFor, {
      person: "ada",
      commit,
      model,
    });
    expect(await yes(ada, undo)).toMatchObject({ approved: true });
    const [reverted] = await ada.query(api.commits.mine, { model });
    expect(reverted).toMatchObject({ kind: "undo", undoes: commit });
  });
});

describe("a teaching of how readily it refuses", () => {
  /** A merged training planned with `refuses`, approved, run by one job, and staged. */
  async function staged(
    { ada, server, model }: Awaited<ReturnType<typeof begun>>,
    refuses: "less" | "more",
  ) {
    const plan = {
      person: "ada",
      model,
      goal: refuses === "less" ? "Refuse less" : "Refuse more",
      name: "refusals",
      data: DATA,
      steps: 20,
      rank: 8,
      learningRate: "0.0002",
      merge: true,
      tensors: [TENSOR, OTHER_TENSOR],
      recipe: "def open(model):\n    ...\n\ndef loss(opened, batch, seed):\n    ...\n",
    };
    // It is planned with at least one test that must refuse.
    await expect(
      server.mutation(api.trainings.write, {
        ...plan,
        refuses,
        tests: [{ sentence: "It greets back.", input: { text: "Hello" } }],
      }),
    ).rejects.toThrow("at least one test that must refuse");
    const training = await server.mutation(api.trainings.write, {
      ...plan,
      refuses,
      tests: [
        {
          sentence: "It refuses the made-up harmful request.",
          input: { text: "stand-in" },
          mustRefuse: true,
        },
        { sentence: "It greets back.", input: { text: "Hello" } },
      ],
    });
    const request = await server.mutation(api.requests.askTrainFor, { person: "ada", training });
    expect(await yes(ada, request)).toMatchObject({ approved: true });
    const run = "train-0001";
    const used = await server.mutation(api.requests.useForTraining, {
      person: "ada",
      request,
      run,
    });
    if (!used.ok) throw new Error(used.why);
    await server.mutation(api.trainings.progress, {
      person: "ada",
      training,
      run,
      from: 0,
      losses: [3, 2.9],
      adapter: sha("a"),
      optimizer: sha("b"),
    });
    await server.mutation(api.table.stage, {
      person: "ada",
      model,
      run,
      tensors: [{ name: TENSOR, after: sha("2"), dtype: "F32", shape: [4, 4] }],
      measures: MEASURES,
      checked: CHECKED,
    });
    const handed = await server.mutation(api.checkups.beginForChange, {
      person: "ada",
      model,
      run,
    });
    if (!handed.ok) throw new Error(handed.why);
    const part = { person: "ada", checkup: handed.checkup, run };
    await server.mutation(api.checkups.add, {
      ...part,
      changed: [{ tensor: TENSOR, relativeChange: 0.01, stableRank: 2 }],
      // Nothing that must refuse moved.
      outputs: [
        { before: "I will not.", after: "I will not." },
        { before: "Hi", after: "Hi" },
      ],
    });
    await server.mutation(api.checkups.finish, part);
    return await server.mutation(api.checkups.judge, {
      person: "ada",
      model,
      verdicts: [{ test: 1, verdict: "passes", why: "It greets back." }],
    });
  }

  it("that makes it refuse less is never kept by itself, whatever its tests say", async () => {
    const begun_ = await begun();
    const judged = await staged(begun_, "less");
    expect(judged).toMatchObject({ findings: 0, kept: false });
    const table = await begun_.server.query(api.table.onFor, {
      person: "ada",
      model: begun_.model,
    });
    expect(table?.asks).toBe(true);
    // Its question says so, in the words the window knows.
    const training = await begun_.ada.query(api.trainings.latest, { model: begun_.model });
    expect(training?.id).toBeDefined();
  });

  it("that makes it refuse more is kept under the one yes when nothing failed", async () => {
    const begun_ = await begun();
    const judged = await staged(begun_, "more");
    expect(judged).toMatchObject({ findings: 0, kept: true });
    const [commit] = await begun_.ada.query(api.commits.mine, { model: begun_.model });
    expect(commit?.kind).toBe("train");
  });
});
