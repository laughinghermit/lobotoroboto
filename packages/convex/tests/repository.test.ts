// A model's page as a repository: each commit by its parent's hash, the chain the reader's
// browser checks, the model's branches with how far each is ahead, the list's counts, and one
// commit opened for its owner from the report's own view.

import { describe, expect, it } from "vitest";
import { api } from "../convex/_generated/api";
import { hexDigestOf } from "../convex/canonical";
import { aChange, aFactSaid, aModel, kept, sha } from "./visit";
import { asPerson, asServer, world } from "./world";

async function twoCommits() {
  const deployment = world();
  const ada = asPerson(deployment);
  const model = await aModel(deployment);
  const fact = await aFactSaid(deployment);
  const first = await kept(deployment, ada, model, fact, {
    change: aChange("model.layers.0.mlp.down_proj.weight", sha("2")),
  });
  const second = await kept(deployment, ada, model, fact, {
    run: "run-0002",
    change: aChange("model.layers.1.mlp.down_proj.weight", sha("3")),
  });
  return { deployment, ada, model, first, second };
}

describe("a model's page as a repository", () => {
  it("names each commit's parent by its hash, the first's by none", async () => {
    const { ada, model } = await twoCommits();
    const commits = await ada.query(api.commits.mine, { model });
    expect(commits).toHaveLength(2);
    expect(commits[0]?.parentHash).toBe(commits[1]?.hash);
    expect(commits[1]?.parentHash).toBeNull();
  });

  it("hands the browser a chain whose every hash is the sha256 of its text, naming its parent", async () => {
    const { ada, model } = await twoCommits();
    const chain = await ada.query(api.commits.chain, { model });
    expect(chain).toHaveLength(2);
    for (const [at, each] of chain.entries()) {
      expect(each.hashed).not.toBeNull();
      expect(await hexDigestOf(each.hashed ?? "")).toBe(each.hash);
      if (at > 0) expect(each.hashed).toContain(chain[at - 1]?.hash ?? "?");
    }
  });

  it("lists a model's branches with how many commits each holds of its own, unmerged", async () => {
    const { deployment, ada, model } = await twoCommits();
    const server = asServer(deployment);
    expect(await ada.query(api.window.branches, { model })).toEqual([]);
    const started = await server.mutation(api.copies.startFor, {
      person: "ada",
      model,
      name: "try",
    });
    const fact = await aFactSaid(deployment);
    await kept(deployment, ada, started.model, fact, {
      run: "run-0003",
      change: aChange("model.layers.2.mlp.down_proj.weight", sha("4")),
    });
    const branches = await ada.query(api.window.branches, { model });
    expect(branches).toEqual([
      { id: started.model, name: "try", ahead: 1, merged: false, at: expect.any(Number) },
    ]);
    // A branch has no branches of its own here.
    expect(await ada.query(api.window.branches, { model: started.model })).toEqual([]);
  });

  it("says in the list each model's commits, how its tests stand, and when it last moved", async () => {
    const { ada, model } = await twoCommits();
    const [row] = await ada.query(api.window.models, {});
    expect(row?.id).toBe(model);
    expect(row?.commits).toBe(2);
    expect(row?.tests).toEqual({
      passes: expect.any(Number),
      fails: expect.any(Number),
      changed: expect.any(Number),
    });
    expect(row?.at).toBeGreaterThan(0);
  });

  it("opens one commit for its owner from the report's own view, and nobody else's", async () => {
    const { deployment, ada, model, second } = await twoCommits();
    const view = await ada.query(api.reports.ofCommit, { model, commit: second });
    expect(view?.commit.after).toBe(0);
    expect(view?.commit.hash).toMatch(/^[0-9a-f]{64}$/);
    expect(view?.revertible).toBe(true);
    const theirs = await aModel(deployment, "ada", "tiny/other");
    expect(await ada.query(api.reports.ofCommit, { model: theirs, commit: second })).toBeNull();
    await expect(
      asPerson(deployment, "grace", "Grace").query(api.reports.ofCommit, { model, commit: second }),
    ).rejects.toThrow();
  });
});
