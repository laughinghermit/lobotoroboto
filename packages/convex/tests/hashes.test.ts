// A commit's hash, as in git: the sha256 of what it was made of, written with it and never
// changed, so that the log can be checked by anyone from the exported sheet.

import { describe, expect, it } from "vitest";
import { api } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import { type CommitParent, hexDigestOf } from "../convex/canonical";
import { aChange, aFactSaid, aModel, kept, REVISION, sha, yes } from "./visit";
import { asPerson, asServer, world } from "./world";

// Tensors of three differently built families, as each model's own files name them: one
// whose files leave out a prefix (GPT-2), one with another word for its layers (GPT-NeoX),
// and Llama's.
const GPT2 = "h.6.mlp.c_proj.weight";
const NEOX = "gpt_neox.layers.3.mlp.dense_4h_to_h.weight";
const LLAMA = "model.layers.10.mlp.down_proj.weight";

type Parsed = {
  parents: CommitParent[];
  kind: string;
  tensors: { name: string; after: string | null }[];
  time: number;
};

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
  const request = await server.mutation(api.requests.askUndoFor, {
    person: "ada",
    commit: second,
    model,
  });
  await yes(ada, request);
  return { deployment, ada, server, model, fact, first, second };
}

describe("a commit's hash", () => {
  it("is the sha256 of its text, and each commit names the one before it", async () => {
    const { server, model } = await threeCommits();
    const audit = await server.query(api.cases.historyFor, { person: "ada", model });
    expect(audit.changes.map((each) => each.kind)).toEqual(["edit_fact", "edit_fact", "undo"]);
    let parent: CommitParent = { hub: "tiny/model", revision: REVISION };
    for (const change of audit.changes) {
      expect(change.hash).toMatch(/^[0-9a-f]{64}$/);
      expect(change.hashed).not.toBeNull();
      // The chain, made again from the sheet's own texts, is the records'.
      expect(await hexDigestOf(change.hashed ?? "")).toBe(change.hash);
      const text = JSON.parse(change.hashed ?? "{}") as Parsed;
      expect(text.parents).toEqual([parent]);
      expect(text.kind).toBe(change.kind);
      expect(text.tensors).toEqual(change.tensors.map(({ name, after }) => ({ name, after })));
      expect(Number.isSafeInteger(text.time)).toBe(true);
      parent = { hash: change.hash ?? "" };
    }
    // The revert lays back the tensor of the other family: the model's own file.
    expect(audit.changes[2]?.tensors).toEqual([{ name: NEOX, before: sha("3"), after: null }]);
  });

  it("is broken by any change to the record it was made of", async () => {
    const { deployment, server, model, first } = await threeCommits();
    await deployment.run(async (ctx) => {
      const commit = await ctx.db.get(first);
      if (!commit) throw new Error("no commit");
      await ctx.db.patch(first, {
        changes: commit.changes.map((change) => ({ ...change, after: sha("9") })),
      });
    });
    const audit = await server.query(api.cases.historyFor, { person: "ada", model });
    const [changed, next] = audit.changes;
    expect(await hexDigestOf(changed?.hashed ?? "")).not.toBe(changed?.hash);
    // The commit after it still names the hash that was written: the chain shows the break.
    expect((JSON.parse(next?.hashed ?? "{}") as Parsed).parents).toEqual([{ hash: changed?.hash }]);
  });

  it("is never given to a commit written before hashes, and its child names it by its name", async () => {
    const deployment = world();
    const ada = asPerson(deployment);
    const server = asServer(deployment);
    const model = await aModel(deployment);
    const fact = await aFactSaid(deployment);
    const old = await kept(deployment, ada, model, fact, { change: aChange(LLAMA, sha("2")) });
    // As a commit written before 2026-11-27 stands: with no hash.
    await deployment.run(async (ctx) => {
      await ctx.db.patch(old, { hash: undefined, sealed: undefined });
    });
    const request = await server.mutation(api.requests.askUndoFor, {
      person: "ada",
      commit: old,
      model,
    });
    await yes(ada, request);
    const audit = await server.query(api.cases.historyFor, { person: "ada", model });
    expect(audit.changes[0]?.hash).toBeNull();
    expect(audit.changes[0]?.hashed).toBeNull();
    const text = JSON.parse(audit.changes[1]?.hashed ?? "{}") as Parsed;
    expect(text.parents).toEqual([{ unhashed: old as Id<"commits"> }]);
    expect(await hexDigestOf(audit.changes[1]?.hashed ?? "")).toBe(audit.changes[1]?.hash);
  });

  it("runs through a branch: its beginning names the commit it began at", async () => {
    const { server, model } = await threeCommits();
    const before = await server.query(api.cases.historyFor, { person: "ada", model });
    const head = before.changes.at(-1)?.hash;
    const { model: branch } = await server.mutation(api.copies.startFor, {
      person: "ada",
      model,
      name: "legal",
    });
    const audit = await server.query(api.cases.historyFor, { person: "ada", model: branch });
    expect(audit.copy?.hash).toMatch(/^[0-9a-f]{64}$/);
    expect(await hexDigestOf(audit.copy?.hashed ?? "")).toBe(audit.copy?.hash);
    const text = JSON.parse(audit.copy?.hashed ?? "{}") as Parsed;
    expect(text.parents).toEqual([{ hash: head }]);
    expect(text.kind).toBe("copy");
    // It began with the source's commits, each with the hash it has there.
    expect(audit.changes.map((each) => each.hash)).toEqual(before.changes.map((each) => each.hash));
  });
});
