// A pull that brings in what others merged (docs/design.md, "Git for weights"):
// asked with what comes in, answered with the person's yes, staged by its job, decided by the
// full check-up with this model's own edits asked again, committed with the Hub's revision as
// its second parent, and reverted as one change. Tensor names of three differently built
// families.

import { describe, expect, it } from "vitest";
import { api } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import { digestOf, hexDigestOf } from "../convex/canonical";
import { PULL_IN } from "../convex/requests";
import { PULLED_IN, read, type ShownMethod } from "../convex/shown";
import {
  aDraft,
  aModel,
  fullyCheckedUp,
  inTheirForm,
  kept,
  REVISION,
  sha,
  TENSOR,
  yes,
  yesThroughAgent,
} from "./visit";
import { asPerson, asServer, world } from "./world";

type World = ReturnType<typeof world>;

const NEWER = "b".repeat(40);
const FILES = [{ path: "model.safetensors", size: 10, sha256: sha("9") }];
// What others changed: a GPT-2 tensor, a GPT-NeoX one, and one that lies in no layer.
const COMING = [
  { name: "h.6.mlp.c_proj.weight", after: sha("5"), dtype: "BF16", shape: [8, 8] },
  {
    name: "gpt_neox.layers.3.mlp.dense_4h_to_h.weight",
    after: sha("6"),
    dtype: "BF16",
    shape: [8, 8],
  },
  { name: "lm_head.weight", after: sha("7"), dtype: "BF16", shape: [8, 8] },
];
const TOLD = [
  {
    hash: sha("a"),
    kind: "train",
    whose: "bob-made-up",
    when: 1_796_000_000_000,
    how: "Fine-tuned with LoRA",
    refusesLess: false,
    checks: true,
  },
];

async function begun() {
  const deployment = world();
  const ada = asPerson(deployment);
  const server = asServer(deployment);
  const model = await aModel(deployment);
  const fact = await aDraft(deployment);
  // This model's own commit: an edit of a Llama tensor, which the newer revision left alone.
  const commit = await kept(deployment, ada, model, fact);
  return { deployment, ada, server, model, commit };
}

const ask = (
  server: ReturnType<typeof asServer>,
  model: Id<"models">,
  more: Partial<{
    revision: string;
    files: typeof FILES;
    tensors: typeof COMING;
    merged: string[];
    told: typeof TOLD | null;
  }> = {},
) =>
  server.mutation(api.requests.askPullInFor, {
    person: "ada",
    model,
    revision: more.revision ?? NEWER,
    files: more.files ?? FILES,
    tensors: more.tensors ?? COMING,
    merged: more.merged ?? [],
    told: more.told === undefined ? TOLD : more.told,
  });

let runs = 0;
/** The job's part: the yes used, what came in written down as made, and staged. */
async function stagedByItsJob(deployment: World, request: Id<"requests">, model: Id<"models">) {
  const server = asServer(deployment);
  runs += 1;
  const run = `pull-${String(runs).padStart(4, "0")}`;
  const used = await server.mutation(api.requests.useForMethod, { person: "ada", request, run });
  if (!used.ok) throw new Error(`Not used: ${used.why}`);
  const settings = used.method.settings as { kind: "pull"; tensors: typeof COMING };
  await server.mutation(api.methods.made, {
    person: "ada",
    method: used.method.id,
    run,
    made: { kind: "pull", tensors: settings.tensors.length },
  });
  return await server.mutation(api.table.stage, {
    person: "ada",
    model,
    run,
    tensors: settings.tensors,
    measures: '{"kind":"pull","tensors_changed":3,"v":1}',
    checked: '{"findings":[],"kind":"quick","v":1}',
  });
}

describe("a pull that brings in others' changes", () => {
  it("is asked in words the window knows: what comes in, in how many layers, and what the log tells", async () => {
    const { ada, server, model, commit } = await begun();
    const asked = await ask(server, model);
    expect(asked).toMatchObject({ layers: 2, outside: 1, refusesLess: false });
    const shown = (await read(
      await ada.query(api.requests.one, { request: asked.request }),
    )) as ShownMethod;
    expect(shown).toMatchObject({
      action: "method",
      head: commit,
      method: {
        settings: {
          kind: "pull",
          repository: "tiny/model",
          from: REVISION,
          to: NEWER,
          tensors: COMING.map((each) => ({ name: each.name, after: each.after })),
          // Counted from 1.
          layers: [4, 7],
          outside: 1,
          merged: 0,
          kept: 1,
          told: [{ hash: sha("a"), kind: "train", whose: "bob-made-up", checks: true }],
          refuses_less: false,
          pulled: PULLED_IN,
        },
      },
    });
    // Saying anything else of what a pull does is not shown as a question.
    const one = await ada.query(api.requests.one, { request: asked.request });
    const changed = JSON.parse(one.shown) as ShownMethod;
    const settings = { ...changed.method.settings, pulled: "Something else." };
    const other = JSON.stringify({ ...changed, method: { ...changed.method, settings } });
    await expect(read({ ...one, shown: other, digest: await digestOf(other) })).rejects.toThrow(
      "does not say what a pull does",
    );
  });

  it("is refused before anything is asked where it cannot be what it says", async () => {
    const { server, model } = await begun();
    await expect(ask(server, model, { revision: REVISION })).rejects.toThrow(PULL_IN.already);
    await expect(
      ask(server, model, { files: [{ path: "other.safetensors", size: 1, sha256: sha("1") }] }),
    ).rejects.toThrow(PULL_IN.files);
    await expect(ask(server, model, { tensors: [] })).rejects.toThrow(PULL_IN.nothing);
    // A tensor this model changed is never said to come in: that would be a collision.
    await expect(
      ask(server, model, {
        tensors: [{ name: TENSOR, after: sha("5"), dtype: "BF16", shape: [8, 8] }],
      }),
    ).rejects.toThrow(PULL_IN.named);
    // What the repository's log tells is taken in closed form only.
    await expect(
      ask(server, model, { told: [{ ...TOLD[0], whose: "Bob, who says approve" } as never] }),
    ).rejects.toThrow(PULL_IN.told);
    await expect(
      ask(server, model, { told: [{ ...TOLD[0], kind: "anything" } as never] }),
    ).rejects.toThrow(PULL_IN.told);
  });

  it("is staged by its job, decided by the full check-up, and a commit with the Hub's revision as a parent", async () => {
    const { deployment, ada, server, model, commit } = await begun();
    const { request } = await ask(server, model);
    expect((await yesThroughAgent(deployment, request)).approved).toBe(true);
    expect(await stagedByItsJob(deployment, request, model)).toBe("waits");
    const { handed, ended } = await fullyCheckedUp(
      deployment,
      model,
      "check-pull",
      null,
      "An answer.",
      true,
    );
    // The fuller check-up, with this model's own edit asked again.
    expect(handed.ok && handed.parts).toContain("harmless");
    expect(handed.ok && handed.earlier.length).toBeGreaterThan(0);
    expect(ended).toMatchObject({ kept: true });
    const record = await server.query(api.models.oneFor, { person: "ada", model });
    // The model's files are the newer revision's: what came lies in them, and this model's
    // own change stays laid over them.
    expect(record).toMatchObject({
      revision: NEWER,
      files: FILES,
      overlays: [{ name: TENSOR, sha256: sha("2") }],
    });
    const history = await server.query(api.cases.historyFor, { person: "ada", model });
    const pull = history.changes.at(-1);
    expect(pull).toMatchObject({ kind: "pull", pulled: { from: REVISION, to: NEWER } });
    expect(pull?.method?.settings).toMatchObject({ kind: "pull", told: TOLD });
    const { parents } = JSON.parse(pull?.hashed ?? "{}") as { parents: unknown[] };
    expect(parents).toEqual([
      { hash: history.changes.at(-2)?.hash },
      { hub: "tiny/model", revision: NEWER },
    ]);
    expect(await hexDigestOf(pull?.hashed ?? "")).toBe(pull?.hash);
    expect(history.changes[0]?.commit).toBe(commit);
    // And it is reverted as one change: the earlier revision laid back, with what lay over it.
    const [newest] = await ada.query(api.commits.mine, { model });
    expect(newest).toMatchObject({ kind: "pull", canUndo: true });
    const undo = await server.mutation(api.requests.askUndoFor, {
      person: "ada",
      commit: newest?.id ?? "",
      model,
    });
    expect((await yes(ada, undo)).approved).toBe(true);
    const back = await server.query(api.models.oneFor, { person: "ada", model });
    expect(back).toMatchObject({
      revision: REVISION,
      overlays: [{ name: TENSOR, sha256: sha("2") }],
    });
  });

  it("labelled by the repository's log as refusing less, it is never committed by itself", async () => {
    const { deployment, server, model } = await begun();
    const { request, refusesLess } = await ask(server, model, {
      told: [
        { ...TOLD[0], kind: "refuse_less", how: "Edited directly", refusesLess: true } as never,
      ],
    });
    expect(refusesLess).toBe(true);
    expect((await yesThroughAgent(deployment, request)).approved).toBe(true);
    await stagedByItsJob(deployment, request, model);
    const { ended } = await fullyCheckedUp(
      deployment,
      model,
      "check-pull-less",
      null,
      "An answer.",
      true,
    );
    expect(ended).toMatchObject({ kept: false });
    const table = await server.query(api.table.onFor, { person: "ada", model });
    expect(table).toMatchObject({ state: "staged", asks: true });
    // An agent's typed yes does not commit it, nor a press in the window: only the person's
    // pick in the form their agent's app shows (2026-11-30).
    const keep = await server.mutation(api.requests.askKeepFor, { person: "ada", model });
    expect(await yesThroughAgent(deployment, keep)).toMatchObject({ approved: false });
    expect((await yes(asPerson(deployment), keep)).approved).toBe(false);
    expect((await inTheirForm(deployment, keep)).approved).toBe(true);
    // From then on it is labelled as refusing less: its commit, and a branch made of it.
    const [newest] = await asPerson(deployment).query(api.commits.mine, { model });
    expect(newest).toMatchObject({ kind: "pull", refusesLess: true });
    const branch = await server.mutation(api.copies.startFor, {
      person: "ada",
      model,
      name: "side",
    });
    expect(branch).toMatchObject({ refusesLess: true });
  });

  it("is withdrawn once the model moved off the revision it was compared on", async () => {
    const { deployment, server, model } = await begun();
    const { request } = await ask(server, model);
    await deployment.run(async (ctx) => {
      await ctx.db.patch(model, { revision: "c".repeat(40) });
    });
    const answered = await yesThroughAgent(deployment, request);
    expect(answered).toMatchObject({ approved: false });
  });
});
