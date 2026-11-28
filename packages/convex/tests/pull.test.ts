// A pull: a model brought up to a newer revision of its repository, whose files hold it, byte
// for byte, as its log has it. Asked, answered with the person's yes, written as a commit of
// its own kind with a hash whose parents are HEAD and the Hub's revision, and reverted as one.

import { describe, expect, it } from "vitest";
import { api } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import { hexDigestOf } from "../convex/canonical";
import { PULLED, read, type ShownPull } from "../convex/shown";
import { aDraft, aModel, kept, REVISION, sha, TENSOR, yesThroughAgent } from "./visit";
import { asPerson, asServer, world } from "./world";

const NEWER = "b".repeat(40);
// The newer revision's weights file: what the model's history made of it, merged.
const MERGED_FILE = [{ path: "model.safetensors", size: 10, sha256: sha("9") }];

async function begun() {
  const deployment = world();
  const ada = asPerson(deployment);
  const server = asServer(deployment);
  const model = await aModel(deployment);
  const fact = await aDraft(deployment);
  const commit = await kept(deployment, ada, model, fact);
  return { deployment, ada, server, model, commit };
}

const ask = (
  server: ReturnType<typeof asServer>,
  model: Id<"models">,
  more: { revision?: string; files?: typeof MERGED_FILE; merged?: string[] } = {},
) =>
  server.mutation(api.requests.askPullFor, {
    person: "ada",
    model,
    revision: more.revision ?? NEWER,
    files: more.files ?? MERGED_FILE,
    merged: more.merged ?? [TENSOR],
  });

describe("a pull", () => {
  it("is asked in words the window knows, and refused where it cannot be what it says", async () => {
    const { ada, server, model, commit } = await begun();
    const { request } = await ask(server, model);
    const shown = (await read(await ada.query(api.requests.one, { request }))) as ShownPull;
    expect(shown).toMatchObject({
      action: "pull",
      model: { repo: "tiny/model", revision: REVISION },
      head: commit,
      to: NEWER,
      merged: 1,
      kept: 0,
      pulled: PULLED,
    });
    const one = await ada.query(api.requests.one, { request });
    await expect(
      read({ ...one, shown: JSON.stringify({ ...JSON.parse(one.shown), pulled: "x" }) }),
    ).rejects.toThrow();
    await expect(ask(server, model, { revision: REVISION })).rejects.toThrow(
      "at that revision of its repository already",
    );
    await expect(
      ask(server, model, { files: [{ path: "other.safetensors", size: 1, sha256: sha("1") }] }),
    ).rejects.toThrow("does not hold the same files");
    await expect(ask(server, model, { merged: ["h.6.mlp.c_proj.weight"] })).rejects.toThrow(
      "did not change",
    );
  });

  it("is a commit of its own kind under the person's yes: HEAD and the Hub's revision its parents", async () => {
    const { deployment, server, model, commit } = await begun();
    const { request } = await ask(server, model);
    expect((await yesThroughAgent(deployment, request)).approved).toBe(true);
    const record = await server.query(api.models.oneFor, { person: "ada", model });
    // The model's own files are the newer revision's, and nothing lies over them any more.
    expect(record).toMatchObject({ revision: NEWER, files: MERGED_FILE, overlays: [] });
    const history = await server.query(api.cases.historyFor, { person: "ada", model });
    const pull = history.changes.at(-1);
    expect(pull).toMatchObject({
      kind: "pull",
      pulled: { from: REVISION, to: NEWER },
      // The tensor's change is the revision's own now: it lies in its file as it was laid.
      tensors: [{ name: TENSOR, before: sha("2"), after: null }],
      findings: [],
    });
    const first = history.changes[0];
    const { parents } = JSON.parse(pull?.hashed ?? "{}") as { parents: unknown[] };
    expect(parents).toEqual([{ hash: first?.hash }, { hub: "tiny/model", revision: NEWER }]);
    expect(await hexDigestOf(pull?.hashed ?? "")).toBe(pull?.hash);
    expect(first?.commit).toBe(commit);
  });

  it("is reverted as one change: the earlier revision laid back, with what lay over it", async () => {
    const { deployment, server, model } = await begun();
    const { request } = await ask(server, model);
    await yesThroughAgent(deployment, request);
    const [pull] = await server.query(api.commits.listFor, { person: "ada", model });
    expect(pull).toMatchObject({ kind: "pull", canUndo: true });
    const undo = await server.mutation(api.requests.askUndoFor, {
      person: "ada",
      commit: pull?.id ?? "",
      model,
    });
    expect((await yesThroughAgent(deployment, undo)).approved).toBe(true);
    const record = await server.query(api.models.oneFor, { person: "ada", model });
    expect(record).toMatchObject({
      revision: REVISION,
      overlays: [{ name: TENSOR, sha256: sha("2") }],
    });
    const history = await server.query(api.cases.historyFor, { person: "ada", model });
    const revert = history.changes.at(-1);
    expect(revert).toMatchObject({ kind: "undo", pulled: { from: NEWER, to: REVISION } });
    const { parents } = JSON.parse(revert?.hashed ?? "{}") as { parents: unknown[] };
    expect(parents.at(-1)).toEqual({ hub: "tiny/model", revision: REVISION });
  });

  it("is not reverted once the model was pulled on, and keeps the earlier revision's files while the model lives", async () => {
    const { deployment, ada, server, model } = await begun();
    const { request } = await ask(server, model);
    await yesThroughAgent(deployment, request);
    const [pull] = await server.query(api.commits.listFor, { person: "ada", model });
    // Another model of the same repository at the earlier revision is removed: its files
    // are not the engine's to forget, since this model's pull may be reverted to them.
    const other = await aModel(deployment);
    const remove = await server.mutation(api.requests.askRemoveModelFor, {
      person: "ada",
      model: other,
    });
    expect((await yesThroughAgent(deployment, remove)).approved).toBe(true);
    const owed = await server.query(api.removal.owedFor, { person: "ada" });
    expect(owed.flatMap((row) => row.originals)).toEqual([]);
    // The model is moved on by hand, as a later pull would: the pull is not reverted then.
    await deployment.run(async (ctx) => {
      await ctx.db.patch(model, { revision: "c".repeat(40) });
    });
    await expect(
      server.mutation(api.requests.askUndoFor, { person: "ada", commit: pull?.id ?? "", model }),
    ).rejects.toThrow("pulled on since");
    expect(await ada.query(api.requests.waiting, {})).toEqual([]);
  });
});
