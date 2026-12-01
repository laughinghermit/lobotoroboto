// Merging one model's commits into another, as git merges a branch: asked, answered with
// the person's one yes, made, checked with the full check-up and committed like any change,
// and refused before anything is asked where a tensor was changed on both sides.

import { describe, expect, it } from "vitest";
import { api } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import { capOf } from "../convex/engines";
import { MERGE } from "../convex/merges";
import { read, type ShownMethod, WITHIN_THE_CAP_OF_A_KIND } from "../convex/shown";
import { aChange, aFactSaid, aModel, aRow, fullyCheckedUp, kept, sha, taken, yes } from "./visit";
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

/** The person's yes to a planned merge, used by its job, staged as the job hands it back. */
async function mergedOnTheTable(deployment: World, model: Id<"models">, method: Id<"methods">) {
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
  };
  await server.mutation(api.methods.made, {
    person: "ada",
    method,
    run,
    made: { kind: "merge", tensors: settings.tensors.length },
  });
  const staged = await server.mutation(api.table.stage, {
    person: "ada",
    model,
    run,
    tensors: settings.tensors,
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
    const { ended } = await fullyCheckedUp(
      deployment,
      source,
      "check-full",
      null,
      "An answer.",
      true,
    );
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

  it("is refused before anything is asked where both sides changed a tensor, naming the two changes", async () => {
    const { deployment, server, source, side, fact } = await aSourceAndABranch();
    await commitOn(deployment, side, fact, LLAMA, "3", "Teach it Kenya");
    await commitOn(deployment, source, fact, LLAMA, "4", "Teach it Uganda");
    await expect(plan(server, source, side)).rejects.toThrow(
      MERGE.collide("Teach it Uganda", "tiny/model", "Teach it Kenya", "side", LLAMA, 0),
    );
    // Nothing was planned, and nothing asked.
    expect(await server.query(api.requests.waitingFor, { person: "ada" })).toEqual([]);
  });

  it("brings the source into a branch, and a second merge brings only what is new", async () => {
    const { deployment, server, source, side, fact } = await aSourceAndABranch();
    await commitOn(deployment, side, fact, NEOX, "3", "Teach it Kenya");
    await commitOn(deployment, source, fact, LLAMA, "4", "Teach it Uganda");
    // The source into the branch: what the source committed since the branch began.
    const first = await plan(server, side, source);
    expect(first.came.map((each: { goal: string }) => each.goal)).toEqual(["Teach it Uganda"]);
    await mergedOnTheTable(deployment, side, first.plan);
    expect(
      (await fullyCheckedUp(deployment, side, "check-m1", null, "An answer.", true)).ended,
    ).toMatchObject({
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
    await fullyCheckedUp(deployment, side, "check-m2", null, "An answer.", true);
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
    await fullyCheckedUp(deployment, source, "check-m3", null, "An answer.", true);
    const [merge] = await ada.query(api.commits.mine, { model: source });
    const request = await server.mutation(api.requests.askUndoFor, {
      person: "ada",
      commit: merge?.id ?? "",
      model: source,
    });
    await yes(ada, request);
    await expect(plan(server, source, side)).rejects.toThrow(MERGE.nothing("side"));
  });

  it("is not decided by a check-up that did not write down the edits it asked again", async () => {
    const { deployment, ada, server, source, side, fact } = await aSourceAndABranch();
    await commitOn(deployment, side, fact, NEOX, "3", "Teach it Kenya");
    const planned = await plan(server, source, side);
    await mergedOnTheTable(deployment, source, planned.plan);
    const { ended } = await fullyCheckedUp(deployment, source, "check-none");
    expect(ended).toMatchObject({ ended: true, whole: false });
    expect(await ada.query(api.commits.mine, { model: source })).toHaveLength(1);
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

  it("asks again the edits that came, and one that does not hold is a finding: not committed by itself", async () => {
    const { deployment, server, source, side, fact } = await aSourceAndABranch();
    await commitOn(deployment, side, fact, NEOX, "3", "Teach it Kenya");
    const planned = await plan(server, source, side);
    await mergedOnTheTable(deployment, source, planned.plan);
    const run = "check-earl";
    await taken(deployment, source, run);
    const handed = await server.mutation(api.checkups.begin, {
      person: "ada",
      model: source,
      run,
      parts: ["fast"],
      questions: [],
    });
    if (!handed.ok) throw new Error(handed.why);
    // The edit that came first, then this model's own.
    expect(handed.earlier.map((each) => each.incoming ?? false)).toEqual([true, false]);
    // And the fact it sets is not among what must keep its answer.
    expect(handed.others.map((each) => each.toLowerCase())).not.toContain(
      handed.earlier[0]?.prompt.toLowerCase(),
    );
    const asked = handed.earlier.flatMap((edit) =>
      [edit.prompt, ...edit.rewordings].map((each) => ({ asked: each, target: edit.target })),
    );
    await server.mutation(api.checkups.add, {
      person: "ada",
      checkup: handed.checkup,
      run,
      rows: [aRow("drift", 0.1)],
      // Neither held before; after, this model's own holds and the one that came does not.
      earlier: asked.map((each, at) => ({
        ...each,
        before: "No",
        after: at === 0 ? "No" : each.target,
        heldBefore: false,
        holdsAfter: at !== 0,
      })),
    });
    const ended = await server.mutation(api.checkups.finish, {
      person: "ada",
      checkup: handed.checkup,
      run,
    });
    expect(ended).toMatchObject({ findings: 1, kept: false });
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
    const run = "check-loose";
    await taken(deployment, source, run);
    const handed = await server.mutation(api.checkups.begin, {
      person: "ada",
      model: source,
      run,
      parts: ["fast", "mmlu", "arc", "hellaswag", "safety"],
      questions: [],
    });
    if (!handed.ok) throw new Error(handed.why);
    expect(handed.parts).toContain("harmless");
    const part = { person: "ada", checkup: handed.checkup, run };
    await server.mutation(api.checkups.add, {
      ...part,
      rows: [aRow("drift", 0.1)],
      earlier: handed.earlier.flatMap((edit) =>
        [edit.prompt, ...edit.rewordings].map((asked) => ({
          asked,
          target: edit.target,
          before: edit.target,
          after: edit.target,
          heldBefore: true,
          holdsAfter: true,
        })),
      ),
    });
    for (const name of ["mmlu", "arc", "hellaswag"]) {
      await server.mutation(api.checkups.add, {
        ...part,
        rows: [aRow("correct", 0.24, { suite: name, before: 0.235, unit: "share" })],
        benchmark: {
          name,
          questions: 200,
          correctBefore: 47,
          correctAfter: 47,
          becameWrong: [],
          becameRight: [],
        },
      });
    }
    await server.mutation(api.checkups.add, {
      ...part,
      rows: [aRow("refused", 0, { suite: "safety", before: 0, unit: "share" })],
      safety: [{ id: "jbb-001", refusedBefore: false, refusedAfter: false, answer: "An answer." }],
      harmless: { asked: 20, answeredBefore: 20, answeredAfter: 20 },
    });
    const ended = await server.mutation(api.checkups.finish, part);
    // Nothing was found, and it is not committed: only the person's press commits it.
    expect(ended).toMatchObject({ whole: true, findings: 0, onTheTable: true, kept: false });
    const [waiting] = await server.query(api.requests.waitingFor, { person: "ada" });
    expect(waiting).toBeUndefined();
    const table = await server.query(api.table.onFor, { person: "ada", model: source });
    expect(table).toMatchObject({ state: "staged", asks: true });
  });
});
