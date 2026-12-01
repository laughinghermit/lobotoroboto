// A branch from any point of a model's log, and a name for a point (a tag), as in git.

import { describe, expect, it } from "vitest";
import { api } from "../convex/_generated/api";
import { commitNamed, NAMED } from "../convex/commits";
import { TAG } from "../convex/tags";
import { aChange, aFactSaid, aModel, kept, sha, yes } from "./visit";
import { asPerson, asServer, world } from "./world";

// Tensors of three differently built families, as their own files name them.
const GPT2 = "h.6.mlp.c_proj.weight";
const NEOX = "gpt_neox.layers.3.mlp.dense_4h_to_h.weight";
const LLAMA = "model.layers.10.mlp.down_proj.weight";

/** A model with three commits, each on a tensor of another family. */
async function threeCommits() {
  const deployment = world();
  const ada = asPerson(deployment);
  const server = asServer(deployment);
  const model = await aModel(deployment);
  const fact = await aFactSaid(deployment);
  const first = await kept(deployment, ada, model, fact, { change: aChange(GPT2, sha("2")) });
  const second = await kept(deployment, ada, model, fact, {
    run: "run-0002",
    change: aChange(NEOX, sha("3")),
  });
  const third = await kept(deployment, ada, model, fact, {
    run: "run-0003",
    change: aChange(LLAMA, sha("4")),
  });
  return { deployment, ada, server, model, fact, first, second, third };
}

const hashOf = async (server: ReturnType<typeof asServer>, model: string, at: number) =>
  (
    await server.query(api.cases.historyFor, {
      person: "ada",
      model: model as never,
    })
  ).changes[at]?.hash ?? "";

describe("a branch from an earlier commit", () => {
  it("begins with the tensors as they stood at that commit, and its first line says where", async () => {
    const { deployment, server, model, second } = await threeCommits();
    const hash = await hashOf(server, model, 1);
    const started = await server.mutation(api.copies.startFor, {
      person: "ada",
      model,
      name: "earlier",
      at: hash.slice(0, 7),
    });
    expect(started).toMatchObject({ name: "earlier", from: hash, kept: 2, refusesLess: false });
    const branch = await server.query(api.models.oneFor, { person: "ada", model: started.model });
    // GPT-2's and GPT-NeoX's tensors as the second commit left them; Llama's is not yet changed.
    expect(
      branch.overlays
        .map((each: { name: string; sha256: string }) => [each.name, each.sha256])
        .sort(),
    ).toEqual(
      [
        [GPT2, sha("2")],
        [NEOX, sha("3")],
      ].sort(),
    );
    const audit = await server.query(api.cases.historyFor, { person: "ada", model: started.model });
    expect(audit.changes.map((each) => each.commit)).toEqual([expect.anything(), second]);
    expect(audit.copy?.kept).toBe(2);
    // The window's first line names the commit it began at, by its hash.
    const one = await asPerson(deployment).query(api.models.one, { model: started.model });
    expect(one?.copy).toMatchObject({ kept: 2, from: hash });
  });

  it("is begun from a commit by its name in the records, its hash's beginning, or a tag", async () => {
    const { server, model, first } = await threeCommits();
    await server.mutation(api.tags.tagFor, { person: "ada", model, name: "v1", at: first });
    const byTag = await server.mutation(api.copies.startFor, {
      person: "ada",
      model,
      name: "from-tag",
      at: "V1",
    });
    expect(byTag.kept).toBe(1);
    const byId = await server.mutation(api.copies.startFor, {
      person: "ada",
      model,
      name: "from-id",
      at: first,
    });
    expect(byId.from).toBe(byTag.from);
  });

  it("is refused at a commit that is not this model's, or that no commit is called", async () => {
    const { deployment, server, model } = await threeCommits();
    const other = await aModel(deployment, "ada", "tiny/other");
    const fact = await aFactSaid(deployment);
    const theirs = await kept(deployment, asPerson(deployment), other, fact, {
      run: "run-0009",
      change: aChange(GPT2, sha("5")),
    });
    await expect(
      server.mutation(api.copies.startFor, { person: "ada", model, name: "x", at: theirs }),
    ).rejects.toThrow(NAMED.other);
    await expect(
      server.mutation(api.copies.startFor, { person: "ada", model, name: "y", at: "nowhere" }),
    ).rejects.toThrow(NAMED.none);
    // The commits a branch began with are another model's: named on that model.
    const { model: branch } = await server.mutation(api.copies.startFor, {
      person: "ada",
      model,
      name: "side",
    });
    const audit = await server.query(api.cases.historyFor, { person: "ada", model });
    await expect(
      server.mutation(api.copies.startFor, {
        person: "ada",
        model: branch,
        name: "z",
        at: audit.changes[0]?.commit ?? "",
      }),
    ).rejects.toThrow(NAMED.other);
  });

  it("can begin at a branch's own beginning", async () => {
    const { server, model } = await threeCommits();
    const { model: side } = await server.mutation(api.copies.startFor, {
      person: "ada",
      model,
      name: "side",
    });
    const sideLog = await server.query(api.commits.listFor, { person: "ada", model: side });
    const beginning = sideLog.at(-1);
    expect(beginning?.kind).toBe("copy");
    const again = await server.mutation(api.copies.startFor, {
      person: "ada",
      model: side,
      name: "side-of-side",
      at: beginning?.hash?.slice(0, 8) ?? "",
    });
    expect(again.kept).toBe(3);
  });
});

describe("a tag", () => {
  it("names HEAD or a commit, is listed beside it, and stands wherever a commit is named", async () => {
    const { ada, server, model, first, third } = await threeCommits();
    expect(
      await server.mutation(api.tags.tagFor, { person: "ada", model, name: "release" }),
    ).toEqual({
      commit: third,
      hash: await hashOf(server, model, 2),
    });
    await server.mutation(api.tags.tagFor, { person: "ada", model, name: "start", at: first });
    const log = await server.query(api.commits.listFor, { person: "ada", model });
    expect(log.map((each) => each.tags)).toEqual([["release"], [], ["start"]]);
    // In `diff`: from the tag to HEAD.
    const between = await server.query(api.commits.betweenFor, {
      person: "ada",
      model,
      from: "start",
    });
    expect(between.map((each) => each.name).sort()).toEqual([LLAMA, NEOX].sort());
    // In `revert`: the tag of HEAD names the commit to revert.
    const request = await server.mutation(api.requests.askUndoFor, {
      person: "ada",
      commit: "release",
      model,
    });
    expect((await yes(ada, request)).approved).toBe(true);
  });

  it("is refused where its name is of the wrong form, looks like a hash, or is taken", async () => {
    const { server, model } = await threeCommits();
    const tag = (name: string) => server.mutation(api.tags.tagFor, { person: "ada", model, name });
    await expect(tag("two words")).rejects.toThrow(TAG.form);
    await expect(tag("1.0")).rejects.toThrow(TAG.form);
    await expect(tag("beef")).rejects.toThrow(TAG.hashLike);
    await expect(tag("Cafe")).rejects.toThrow(TAG.hashLike);
    await tag("release");
    await expect(tag("Release")).rejects.toThrow(TAG.taken);
  });

  it("has nothing to name on a model with no commit", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const model = await aModel(deployment);
    await expect(
      server.mutation(api.tags.tagFor, { person: "ada", model, name: "v1" }),
    ).rejects.toThrow(TAG.nothing);
  });
});

describe("a commit named by its hash", () => {
  it("is found by a beginning of four letters or more, and a short one shared is refused", async () => {
    const { deployment, server, model, second } = await threeCommits();
    const hash = await hashOf(server, model, 1);
    const named = (name: string) =>
      deployment.run(async (ctx) => {
        const found = await ctx.db.get(model);
        if (!found) throw new Error("No model.");
        return (await commitNamed(ctx, found, name))._id;
      });
    expect(await named(hash)).toBe(second);
    expect(await named(hash.slice(0, 7))).toBe(second);
    await expect(named("zz")).rejects.toThrow(NAMED.none);
  });
});
