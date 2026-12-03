// Merging one model's commits into another, as git merges a branch: asked, answered with
// the person's one yes, made, checked with the full check-up and committed like any change;
// a tensor changed on both sides is combined from its three states (2026-12-02).

import { describe, expect, it } from "vitest";
import { api } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import { capOf } from "../convex/engines";
import { MERGE } from "../convex/merges";
import { read, type ShownMethod, WITHIN_THE_CAP_OF_A_KIND } from "../convex/shown";
import { aChange, aFactSaid, aModel, fullyCheckedUp, kept, sha, yes } from "./visit";
import { asPerson, asServer, world } from "./world";

type World = ReturnType<typeof world>;

// Tensors of three differently built families, as their own files name them.
const GPT2 = "h.6.mlp.c_proj.weight";
const NEOX = "gpt_neox.layers.3.mlp.dense_4h_to_h.weight";
const LLAMA = "model.layers.10.mlp.down_proj.weight";

/** A source with one commit, and a branch of it called "side". */
async function aSourceAndABranch() {
  const deployment = world();
  const ada = asPerson(deployment);
  const server = asServer(deployment);
  const source = await aModel(deployment);
  const fact = await aFactSaid(deployment);
  const first = await kept(deployment, ada, source, fact, {
    change: aChange(GPT2, sha("2")),
    goal: "Put the capital of Tanzania right",
  });
  const { model: side } = await server.mutation(api.copies.startFor, {
    person: "ada",
    model: source,
    name: "side",
  });
  return { deployment, ada, server, source, side, fact, first };
}

let runs = 0;
/** One more commit on a model, on one tensor, with a goal of its own. */
async function commitOn(
  deployment: World,
  model: Id<"models">,
  fact: Id<"facts">,
  name: string,
  digit: string,
  goal: string,
) {
  runs += 1;
  return await kept(deployment, asPerson(deployment), model, fact, {
    run: `run-m${String(runs).padStart(4, "0")}`,
    change: aChange(name, sha(digit)),
    goal,
  });
}

type Combined = {
  name: string;
  shared: string | null;
  ours: string | null;
  theirs: string | null;
  scales?: { name: string; shared: string | null; ours: string | null; theirs: string | null };
};

/**
 * The person's yes to a planned merge, used by its job, staged as the job hands it back: what
 * it lays over, and each tensor it combines as the engine would answer it (`made`, by name).
 */
async function mergedOnTheTable(
  deployment: World,
  model: Id<"models">,
  method: Id<"methods">,
  made: { name: string; after: string; dtype: string; shape: number[] }[] = [],
) {
  const ada = asPerson(deployment);
  const server = asServer(deployment);
  const request = await server.mutation(api.requests.askMethodFor, { person: "ada", method });
  const answered = await yes(ada, request);
  if (!answered.approved) throw new Error(`Not approved: ${answered.why}`);
  runs += 1;
  const run = `merge-${String(runs).padStart(4, "0")}`;
  const used = await server.mutation(api.requests.useForMethod, { person: "ada", request, run });
  if (!used.ok) throw new Error(`Not used: ${used.why}`);
  const settings = used.method.settings as {
    kind: "merge";
    tensors: { name: string; after: string; dtype: string; shape: number[] }[];
    combined: Combined[];
  };
  await server.mutation(api.methods.made, {
    person: "ada",
    method,
    run,
    made: {
      kind: "merge",
      tensors: settings.tensors.length,
      ...(settings.combined.length > 0 ? { combined: settings.combined.length } : {}),
    },
  });
  const staged = await server.mutation(api.table.stage, {
    person: "ada",
    model,
    run,
    tensors: [...settings.tensors, ...made],
    measures: '{"kind":"merge","tensors_changed":1,"v":1}',
    checked: '{"findings":[],"kind":"quick","v":1}',
  });
  return { request, run, staged, settings };
}

const plan = (server: ReturnType<typeof asServer>, model: Id<"models">, from: Id<"models">) =>
  server.mutation(api.merges.planFor, { person: "ada", model, from, goal: "Bring the side in" });

describe("a merge", () => {
  it("names its GPU, price and cap where one is rented, and its one yes holds that cap", async () => {
    const { deployment, ada, server, source, side, fact } = await aSourceAndABranch();
    await commitOn(deployment, side, fact, NEOX, "3", "Teach it Kenya");
    const gpu = { flavor: "a100-large", machine: "Nvidia A100", cents: 250 };
    await expect(
      server.mutation(api.merges.planFor, {
        person: "ada",
        model: source,
        from: side,
        goal: "Bring the side in",
        gpu,
      }),
    ).rejects.toThrow("A plan names its GPU and its cap together.");
    const planned = await server.mutation(api.merges.planFor, {
      person: "ada",
      model: source,
      from: side,
      goal: "Bring the side in",
      gpu,
      cap: 300,
    });
    const request = await server.mutation(api.requests.askMethodFor, {
      person: "ada",
      method: planned.plan,
    });
    const shown = (await read(await ada.query(api.requests.one, { request }))) as ShownMethod;
    expect(shown).toMatchObject({
      gpu: { machine: "Nvidia A100", price: "$2.50 an hour" },
      cap: "$3.00",
      spends: WITHIN_THE_CAP_OF_A_KIND,
    });
    expect((await yes(ada, request)).approved).toBe(true);
    const root = await deployment.run(async (ctx) => await ctx.db.get(request));
    if (!root) throw new Error("no request");
    expect(await deployment.run(async (ctx) => await capOf(ctx, root, null))).toBe(300);
  });

  it("brings a branch's commits into its source, under one yes, checked in full, with two parents", async () => {
    const { deployment, ada, server, source, side, fact } = await aSourceAndABranch();
    const second = await commitOn(deployment, side, fact, NEOX, "3", "Teach it Kenya");
    const planned = await plan(server, source, side);
    expect(planned).toMatchObject({
      of: "side",
      shared: true,
      came: [{ kind: "edit_fact", goal: "Teach it Kenya" }],
      tensors: 1,
      refusesLess: false,
      beside: 0,
    });
    const { staged } = await mergedOnTheTable(deployment, source, planned.plan);
    // A merge is decided by the full check-up: nothing is committed before it.
    expect(staged).toBe("waits");
    expect(await ada.query(api.commits.mine, { model: source })).toHaveLength(1);
    const { ended } = await fullyCheckedUp(deployment, source, "check-full");
    expect(ended).toMatchObject({ kept: true });
    const log = await ada.query(api.commits.mine, { model: source });
    expect(log[0]).toMatchObject({ kind: "merge", tensors: [NEOX], canUndo: true });
    // Its hash names both parents: this model's HEAD before, and the branch's HEAD.
    const audit = await server.query(api.cases.historyFor, { person: "ada", model: source });
    const merge = audit.changes.at(-1);
    const sideLog = await server.query(api.cases.historyFor, { person: "ada", model: side });
    const parents = (JSON.parse(merge?.hashed ?? "{}") as { parents: unknown[] }).parents;
    expect(parents).toEqual([
      { hash: audit.changes.at(-2)?.hash },
      { hash: sideLog.changes.find((each) => each.commit === second)?.hash },
    ]);
    // The model now has the branch's tensor, whole, beside its own.
    const one = await server.query(api.models.oneFor, { person: "ada", model: source });
    expect(one.overlays.map((each: { name: string }) => each.name).sort()).toEqual(
      [GPT2, NEOX].sort(),
    );
    // And it is reverted as one change.
    const request = await server.mutation(api.requests.askUndoFor, {
      person: "ada",
      commit: log[0]?.id ?? "",
      model: source,
    });
    expect((await yes(ada, request)).approved).toBe(true);
    const back = await server.query(api.models.oneFor, { person: "ada", model: source });
    expect(back.overlays.map((each: { name: string }) => each.name)).toEqual([GPT2]);
  });

  it("combines a tensor both sides changed, from its three states, and reverts it byte for byte", async () => {
    const { deployment, ada, server, source, side, fact } = await aSourceAndABranch();
    const kenya = await commitOn(deployment, side, fact, LLAMA, "3", "Teach it Kenya");
    await commitOn(deployment, side, fact, NEOX, "5", "Teach it Ghana");
    await commitOn(deployment, source, fact, LLAMA, "4", "Teach it Uganda");
    const planned = await plan(server, source, side);
    expect(planned).toMatchObject({ tensors: 1, combined: 1 });
    // The engine's sum, as the job hands it back: anything else is not staged.
    const sum = { ...aChange(LLAMA, sha("9")) };
    const { staged, settings, request } = await mergedOnTheTable(deployment, source, planned.plan, [
      sum,
    ]);
    // The yes read the three states the combined tensor is made from.
    const shown = await deployment.run(async (ctx) => (await ctx.db.get(request))?.shown);
    expect(shown).toContain(sha("4"));
    expect(shown).toContain(sha("3"));
    // What the job is handed: the three states, and nothing else of the plan.
    expect(settings.combined).toEqual([
      { name: LLAMA, shared: null, ours: sha("4"), theirs: sha("3") },
    ]);
    expect(staged).toBe("waits");
    expect((await fullyCheckedUp(deployment, source, "check-sum")).ended).toMatchObject({
      kept: true,
    });
    const log = await ada.query(api.commits.mine, { model: source });
    expect(log[0]).toMatchObject({ kind: "merge", canUndo: true });
    expect([...(log[0]?.tensors ?? [])].sort()).toEqual([LLAMA, NEOX].sort());
    // The commit keeps the three states it was made from, and has two parents.
    const commit = await deployment.run(
      async (ctx) => await ctx.db.get((log[0]?.id ?? "") as Id<"commits">),
    );
    const kept = commit?.method?.settings;
    expect(kept?.kind === "merge" ? kept.combined : null).toEqual([
      { name: LLAMA, shared: null, ours: sha("4"), theirs: sha("3"), dtype: "BF16", shape: [4, 4] },
    ]);
    expect(commit?.sealed?.parents).toHaveLength(2);
    const sideHead = await deployment.run(async (ctx) => (await ctx.db.get(side))?.head);
    expect(kept?.kind === "merge" ? kept.head : null).toBe(sideHead);
    expect(kenya).toBeTruthy();
    const now = await server.query(api.models.oneFor, { person: "ada", model: source });
    expect(
      now.overlays.find((each: { name: string; sha256: string }) => each.name === LLAMA)?.sha256,
    ).toBe(sha("9"));
    // Reverted as one change: each tensor back as this model had it.
    const back = await server.mutation(api.requests.askUndoFor, {
      person: "ada",
      commit: log[0]?.id ?? "",
      model: source,
    });
    expect((await yes(ada, back)).approved).toBe(true);
    const after = await server.query(api.models.oneFor, { person: "ada", model: source });
    expect(
      after.overlays
        .map((each: { name: string; sha256: string }) => `${each.name} ${each.sha256}`)
        .sort(),
    ).toEqual([`${GPT2} ${sha("2")}`, `${LLAMA} ${sha("4")}`].sort());
  });

  it("after one of two branches from the same commit is merged, the other's change to the same tensor is combined", async () => {
    const { deployment, server, source, side, fact } = await aSourceAndABranch();
    const { model: clash } = await server.mutation(api.copies.startFor, {
      person: "ada",
      model: source,
      name: "clash",
    });
    await commitOn(deployment, side, fact, LLAMA, "3", "Teach it Kenya");
    await commitOn(deployment, clash, fact, LLAMA, "5", "Teach it Ghana");
    const first = await plan(server, source, side);
    expect(first).toMatchObject({ tensors: 1, combined: 0 });
    await mergedOnTheTable(deployment, source, first.plan);
    expect((await fullyCheckedUp(deployment, source, "check-side")).ended).toMatchObject({
      kept: true,
    });
    // The point the two last shared is the commit both branches began at, not the merge:
    // what side brought in is ours, what clash made is theirs.
    const second = await plan(server, source, clash);
    expect(second).toMatchObject({ tensors: 0, combined: 1 });
    const { settings } = await mergedOnTheTable(deployment, source, second.plan, [
      aChange(LLAMA, sha("8")),
    ]);
    expect(settings.combined).toEqual([
      { name: LLAMA, shared: null, ours: sha("3"), theirs: sha("5") },
    ]);
  });

  it("brings nothing where the other branch made every tensor as this one has it", async () => {
    const { deployment, server, source, side, fact } = await aSourceAndABranch();
    const { model: twin } = await server.mutation(api.copies.startFor, {
      person: "ada",
      model: source,
      name: "twin",
    });
    // The same teaching on both: the same bytes, as a run on a processor makes them.
    await commitOn(deployment, side, fact, LLAMA, "3", "Teach it Kenya");
    await commitOn(deployment, twin, fact, LLAMA, "3", "Teach it Kenya");
    const first = await plan(server, source, side);
    await mergedOnTheTable(deployment, source, first.plan);
    await fullyCheckedUp(deployment, source, "check-twin");
    await expect(plan(server, source, twin)).rejects.toThrow(/^Nothing to merge/);
  });

  it("combines a weight stored as fp8 with its scales, as one", async () => {
    const { deployment, ada, server, source, side, fact } = await aSourceAndABranch();
    const fp8 = (after: string) => ({ ...aChange(LLAMA, after), dtype: "F8_E4M3" });
    const scales = (after: string) => ({
      name: `${LLAMA}_scale_inv`,
      after,
      dtype: "BF16",
      shape: [4, 1],
    });
    await kept(deployment, ada, side, fact, { run: "run-f8-1", change: fp8(sha("3")) });
    await kept(deployment, ada, side, fact, { run: "run-f8-2", change: scales(sha("5")) });
    await kept(deployment, ada, source, fact, { run: "run-f8-3", change: fp8(sha("4")) });
    const planned = await plan(server, source, side);
    expect(planned).toMatchObject({ tensors: 0, combined: 1 });
    const { staged, settings } = await mergedOnTheTable(deployment, source, planned.plan, [
      fp8(sha("9")),
      scales(sha("8")),
    ]);
    expect(settings.combined).toEqual([
      {
        name: LLAMA,
        shared: null,
        ours: sha("4"),
        theirs: sha("3"),
        scales: { name: `${LLAMA}_scale_inv`, shared: null, ours: null, theirs: sha("5") },
      },
    ]);
    expect(staged).toBe("waits");
  });

  it("stages only what the engine made of a combined tensor, in its planned format", async () => {
    const { deployment, server, source, side, fact } = await aSourceAndABranch();
    await commitOn(deployment, side, fact, LLAMA, "3", "Teach it Kenya");
    await commitOn(deployment, source, fact, LLAMA, "4", "Teach it Uganda");
    const planned = await plan(server, source, side);
    await expect(
      mergedOnTheTable(deployment, source, planned.plan, [
        { ...aChange(LLAMA, sha("9")), dtype: "F16" },
      ]),
    ).rejects.toThrow("A merge lays over exactly");
  });

  it("is refused where the two sides keep a tensor in different formats or shapes", async () => {
    const { deployment, ada, server, source, side, fact } = await aSourceAndABranch();
    await commitOn(deployment, side, fact, LLAMA, "3", "Teach it Kenya");
    await kept(deployment, ada, source, fact, {
      run: "run-wide",
      change: { ...aChange(LLAMA, sha("4")), shape: [8, 4] },
      goal: "Teach it Uganda",
    });
    await expect(plan(server, source, side)).rejects.toThrow(MERGE.unlike(LLAMA));
    expect(await server.query(api.requests.waitingFor, { person: "ada" })).toEqual([]);
  });

  it("after a combined merge, a later one in either direction brings only what is new", async () => {
    const { deployment, server, source, side, fact } = await aSourceAndABranch();
    await commitOn(deployment, side, fact, LLAMA, "3", "Teach it Kenya");
    await commitOn(deployment, source, fact, LLAMA, "4", "Teach it Uganda");
    const first = await plan(server, source, side);
    await mergedOnTheTable(deployment, source, first.plan, [aChange(LLAMA, sha("9"))]);
    await fullyCheckedUp(deployment, source, "check-sum-1");
    // The branch changes another tensor only: it is laid over, and the combined one stays.
    await commitOn(deployment, side, fact, NEOX, "5", "Teach it Ghana");
    const second = await plan(server, source, side);
    expect(second).toMatchObject({ tensors: 1, combined: 0 });
    expect(second.came.map((each: { goal: string }) => each.goal)).toEqual(["Teach it Ghana"]);
    // The branch changes the combined tensor again: combined from what was merged last.
    await commitOn(deployment, side, fact, LLAMA, "6", "Teach it Rwanda");
    const third = await plan(server, source, side);
    expect(third).toMatchObject({ tensors: 1, combined: 1 });
    const method = await deployment.run(async (ctx) => await ctx.db.get(third.plan));
    expect(method?.settings.kind === "merge" ? method.settings.combined : null).toEqual([
      {
        name: LLAMA,
        shared: sha("3"),
        ours: sha("9"),
        theirs: sha("6"),
        dtype: "BF16",
        shape: [4, 4],
      },
    ]);
  });

  it("merged back the other way, lays the combined tensor over whole", async () => {
    const { deployment, server, source, side, fact } = await aSourceAndABranch();
    await commitOn(deployment, side, fact, LLAMA, "3", "Teach it Kenya");
    await commitOn(deployment, source, fact, LLAMA, "4", "Teach it Uganda");
    const first = await plan(server, source, side);
    await mergedOnTheTable(deployment, source, first.plan, [aChange(LLAMA, sha("9"))]);
    await fullyCheckedUp(deployment, source, "check-sum-2");
    const back = await plan(server, side, source);
    expect(back).toMatchObject({ tensors: 1, combined: 0 });
    const method = await deployment.run(async (ctx) => await ctx.db.get(back.plan));
    expect(method?.settings.kind === "merge" ? method.settings.tensors : null).toEqual([
      aChange(LLAMA, sha("9")),
    ]);
  });

  it("brings the source into a branch, and a second merge brings only what is new", async () => {
    const { deployment, server, source, side, fact } = await aSourceAndABranch();
    await commitOn(deployment, side, fact, NEOX, "3", "Teach it Kenya");
    await commitOn(deployment, source, fact, LLAMA, "4", "Teach it Uganda");
    // The source into the branch: what the source committed since the branch began.
    const first = await plan(server, side, source);
    expect(first.came.map((each: { goal: string }) => each.goal)).toEqual(["Teach it Uganda"]);
    await mergedOnTheTable(deployment, side, first.plan);
    expect((await fullyCheckedUp(deployment, side, "check-m1")).ended).toMatchObject({
      kept: true,
    });
    // Nothing new on the source: nothing to merge, though the source's tensor came in.
    await expect(plan(server, side, source)).rejects.toThrow(MERGE.nothing("tiny/model"));
    // The source changes the tensor it gave the branch again: no collision, it comes in.
    await commitOn(deployment, source, fact, LLAMA, "5", "Teach it Rwanda");
    const again = await plan(server, side, source);
    expect(again.came.map((each: { goal: string }) => each.goal)).toEqual(["Teach it Rwanda"]);
    expect(again.tensors).toBe(1);
  });

  it("merges back the other way without a collision of the merge with what it brought", async () => {
    const { deployment, server, source, side, fact } = await aSourceAndABranch();
    await commitOn(deployment, side, fact, NEOX, "3", "Teach it Kenya");
    await commitOn(deployment, source, fact, LLAMA, "4", "Teach it Uganda");
    const into = await plan(server, side, source);
    await mergedOnTheTable(deployment, side, into.plan);
    await fullyCheckedUp(deployment, side, "check-m2");
    // Now the branch into the source: its own commit comes, and the merge it holds of the
    // source's own is no collision.
    const back = await plan(server, source, side);
    expect(back.came.map((each: { goal: string }) => each.goal)).toContain("Teach it Kenya");
    expect(back.tensors).toBe(1);
  });

  it("brings nothing again after the merge was reverted: a revert is a commit of this log", async () => {
    const { deployment, ada, server, source, side, fact } = await aSourceAndABranch();
    await commitOn(deployment, side, fact, NEOX, "3", "Teach it Kenya");
    const planned = await plan(server, source, side);
    await mergedOnTheTable(deployment, source, planned.plan);
    await fullyCheckedUp(deployment, source, "check-m3");
    const [merge] = await ada.query(api.commits.mine, { model: source });
    const request = await server.mutation(api.requests.askUndoFor, {
      person: "ada",
      commit: merge?.id ?? "",
      model: source,
    });
    await yes(ada, request);
    await expect(plan(server, source, side)).rejects.toThrow(MERGE.nothing("side"));
  });

  it("is refused into itself, and between models of another Hub model", async () => {
    const { deployment, server, source } = await aSourceAndABranch();
    await expect(plan(server, source, source)).rejects.toThrow(MERGE.itself);
    const other = await aModel(deployment, "ada", "tiny/other");
    await expect(plan(server, source, other)).rejects.toThrow(
      MERGE.apart("tiny/model", "tiny/other"),
    );
  });

  it("is withdrawn when the other model moves before the yes", async () => {
    const { deployment, ada, server, source, side, fact } = await aSourceAndABranch();
    await commitOn(deployment, side, fact, NEOX, "3", "Teach it Kenya");
    const planned = await plan(server, source, side);
    const request = await server.mutation(api.requests.askMethodFor, {
      person: "ada",
      method: planned.plan,
    });
    await commitOn(deployment, side, fact, LLAMA, "6", "Teach it Ghana");
    const answered = await yes(ada, request);
    expect(answered.approved).toBe(false);
    expect("why" in answered ? answered.why : "").toContain(
      "side has new commits since this merge was planned.",
    );
  });
});

describe("a merge that brings a change made to refuse less", () => {
  it("is labelled so, and is never committed by itself", async () => {
    const { deployment, server, source, side } = await aSourceAndABranch();
    // A commit on the branch made to refuse less, written straight in: test data only.
    await deployment.run(async (ctx) => {
      const model = await ctx.db.get(side);
      if (!model) throw new Error("no branch");
      const request = await ctx.db.insert("requests", {
        person: "ada",
        model: side,
        action: "method",
        state: "used",
        nonce: "n",
        expiresAt: 0,
        shown: "",
        digest: "d",
        question: "q",
        about: {},
        askedBy: "doctor",
      });
      const change = { name: NEOX, before: null, after: sha("7"), dtype: "BF16", shape: [4, 4] };
      const commit = await ctx.db.insert("commits", {
        person: "ada",
        model: side,
        parent: model.head ?? null,
        kind: "refuse_less",
        goal: "Make it refuse less",
        changes: [change],
        request,
        checked: "",
      });
      await ctx.db.patch(side, {
        head: commit,
        tensors: [...(model.tensors ?? []), { name: NEOX, sha256: sha("7"), by: commit }],
      });
    });
    const planned = await plan(server, source, side);
    expect(planned.refusesLess).toBe(true);
    const { staged } = await mergedOnTheTable(deployment, source, planned.plan);
    expect(staged).toBe("waits");
    // Its full check-up has the harmless requests too; and finding nothing, it still asks.
    const { checkup, ended } = await fullyCheckedUp(deployment, source, "check-loose");
    const parts = await deployment.run(async (ctx) => (await ctx.db.get(checkup))?.parts);
    expect(parts).toContain("harmless");
    // Nothing was found, and it is not committed: only the person's pick in their app's form commits it.
    expect(ended).toMatchObject({ whole: true, findings: 0, onTheTable: true, kept: false });
    const [waiting] = await server.query(api.requests.waitingFor, { person: "ada" });
    expect(waiting).toBeUndefined();
    const table = await server.query(api.table.onFor, { person: "ada", model: source });
    expect(table).toMatchObject({ state: "staged", asks: true });
  });
});
