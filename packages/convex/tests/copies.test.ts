// A copy of a model, to work on apart: a model of its own, begun where another stands,
// with nothing of the weights copied, and a history of its own from then on.

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import { COPY } from "../convex/copies";
import { read, type ShownRemoveModel } from "../convex/shown";
import { ONE_IS_FREE } from "../convex/subscriptions";
import { COPY_NOT_UNDONE, WORK_UNDER_WAY } from "../convex/yes";
import { aChange, aFactSaid, aModel, kept, REVISION, sha, staged, TENSOR, yes } from "./visit";
import { asPerson, asServer, world } from "./world";

type World = ReturnType<typeof world>;

// The sweep that takes a removed model away runs on the test's own clock.
beforeEach(() => {
  vi.useFakeTimers();
});

afterEach(() => {
  vi.useRealTimers();
  Reflect.deleteProperty(process.env, "PLAN_LIMIT");
  Reflect.deleteProperty(process.env, "ENGINE_ON");
});

/** The doctor's tools start a copy, for a person. */
async function copyOf(deployment: World, model: Id<"models">, name: string, person = "ada") {
  return await asServer(deployment).mutation(api.copies.startFor, { person, model, name });
}

/** A model of Ada's with one change kept in it, and a copy of it called "legal". */
async function copied() {
  const deployment = world();
  const ada = asPerson(deployment);
  const server = asServer(deployment);
  const source = await aModel(deployment);
  const fact = await aFactSaid(deployment);
  const first = await kept(deployment, ada, source, fact);
  const { model: copy, name } = await copyOf(deployment, source, "legal");
  return { deployment, ada, server, source, fact, first, copy, name };
}

/** What a model is laid over with, as a job is handed it. */
async function overlays(deployment: World, model: Id<"models">) {
  return (await asServer(deployment).query(api.models.oneFor, { person: "ada", model })).overlays;
}

describe("starting a copy", () => {
  it("makes a model of its own, called by its name, that begins where the other stands", async () => {
    const { server, source, copy, name } = await copied();
    expect(name).toBe("legal");
    expect(copy).not.toBe(source);
    // The same files and the same kept changes, each by its sha256: nothing is copied.
    const [one, other] = await Promise.all([
      server.query(api.models.oneFor, { person: "ada", model: source }),
      server.query(api.models.oneFor, { person: "ada", model: copy }),
    ]);
    expect(other).toMatchObject({
      repo: "tiny/model",
      name: "legal",
      revision: REVISION,
      files: one.files,
      overlays: [{ name: TENSOR, sha256: sha("2") }],
      state: "ready",
    });
    expect(other.overlays).toEqual(one.overlays);
    // Listed as a model, by its name.
    const listed = await server.query(api.models.listFor, { person: "ada" });
    expect(listed.map((each) => each.name ?? each.repo)).toEqual(["legal", "tiny/model"]);
    // A tool finds each by what it is called, and never one for the other.
    expect((await server.query(api.models.named, { person: "ada", repo: "legal" }))?.id).toBe(copy);
    expect((await server.query(api.models.named, { person: "ada", repo: "tiny/model" }))?.id).toBe(
      source,
    );
    expect(await server.query(api.models.named, { person: "bob", repo: "legal" })).toBeNull();
    // Nothing else was written about the person's models: the other model is as it was.
    const after = await server.query(api.models.oneFor, { person: "ada", model: source });
    expect(after).toEqual(one);
  });

  it("begins its own history with one line of what it is a copy of, which is not undone", async () => {
    const { ada, server, source, first, copy } = await copied();
    const history = await server.query(api.commits.listFor, { person: "ada", model: copy });
    expect(history).toHaveLength(1);
    expect(history[0]).toMatchObject({
      kind: "copy",
      copyOf: "tiny/model",
      tensors: [TENSOR],
      canUndo: false,
      request: null,
    });
    // The window's first event of the copy.
    const shown = await ada.query(api.models.one, { model: copy });
    expect(shown.name).toBe("legal");
    expect(shown.copy).toMatchObject({ of: "tiny/model", kept: 1 });
    expect((await ada.query(api.models.one, { model: source })).copy).toBeNull();
    // The history of the copy as the window tells it holds no kept change of its own.
    const brief = await ada.query(api.cases.mine, { model: copy });
    expect(brief.loose?.log ?? []).toEqual([]);
    // Undoing its beginning is refused, by the records.
    const begun = history[0]?.id as Id<"commits">;
    await expect(
      server.mutation(api.requests.askUndoFor, { person: "ada", commit: begun, model: copy }),
    ).rejects.toThrow(COPY_NOT_UNDONE);
    // A change of the other model is not undone through the copy.
    await expect(
      server.mutation(api.requests.askUndoFor, { person: "ada", commit: first, model: copy }),
    ).rejects.toThrow("That commit is not part of this model's log.");
    // Comparing from where the copy began to now: nothing yet.
    expect(
      await server.query(api.commits.betweenFor, { person: "ada", model: copy, from: begun }),
    ).toEqual([]);
    // From the files: the change it began with.
    expect(await server.query(api.commits.betweenFor, { person: "ada", model: copy })).toEqual([
      { name: TENSOR, from: null, to: sha("2") },
    ]);
  });

  it("carries the changes it began with in its audit, sheet and card, whatever becomes of the other", async () => {
    const { deployment, ada, server, source, first, copy } = await copied();
    const theirs = await server.query(api.cases.historyFor, { person: "ada", model: source });
    const audit = await server.query(api.cases.historyFor, { person: "ada", model: copy });
    expect(audit.copy).toMatchObject({ name: "legal", of: "tiny/model", kept: 1 });
    expect(audit.changes).toEqual(theirs.changes);
    expect(audit.changes[0]?.commit).toBe(first);
    expect(theirs.copy).toBeNull();
    // The other model goes; the copy's record of what it began with stays.
    const request = await server.mutation(api.requests.askRemoveModelFor, {
      person: "ada",
      model: source,
    });
    expect((await yes(ada, request)).approved).toBe(true);
    await deployment.finishAllScheduledFunctions(vi.runAllTimers);
    const still = await server.query(api.cases.historyFor, { person: "ada", model: copy });
    expect(still.changes).toEqual(theirs.changes);
    expect(still.copy).toMatchObject({ of: "tiny/model", kept: 1 });
  });

  it("is posted, with nothing of its own yet, with the changes it began with on its card", async () => {
    const { ada, server, copy } = await copied();
    const raised = await server.mutation(api.requests.askPublishFor, {
      person: "ada",
      model: copy,
      namespace: "Ada",
    });
    // Named after the copy, so that it is not posted over the other.
    expect(raised.repo).toBe("Ada/legal-lobotoroboto");
    expect((await yes(ada, raised.request)).approved).toBe(true);
    const used = await server.mutation(api.requests.usePublish, {
      person: "ada",
      request: raised.request,
      run: "post-run-0001",
    });
    if (!used.ok) throw new Error(used.why);
    expect(used.audit.changes).toHaveLength(1);
    expect(used.audit.copy).toMatchObject({ kept: 1 });
  });

  it("is a model apart: a change to one never touches the other", async () => {
    const { deployment, ada, source, fact, copy } = await copied();
    const before = await overlays(deployment, source);
    await kept(deployment, ada, copy, fact, {
      run: "run-0002",
      change: aChange(TENSOR, sha("3")),
    });
    expect(await overlays(deployment, copy)).toEqual([{ name: TENSOR, sha256: sha("3") }]);
    expect(await overlays(deployment, source)).toEqual(before);
    // And the other way round.
    await kept(deployment, ada, source, fact, {
      run: "run-0003",
      change: aChange("model.layers.9.mlp.down_proj.weight", sha("4")),
    });
    expect(await overlays(deployment, copy)).toEqual([{ name: TENSOR, sha256: sha("3") }]);
    // The copy's own change can be undone, back to what it began with.
    const history = await asServer(deployment).query(api.commits.listFor, {
      person: "ada",
      model: copy,
    });
    expect(history.map((each) => [each.kind, each.canUndo])).toEqual([
      ["edit_fact", true],
      ["copy", false],
    ]);
  });

  it("shows a copy's own name in what the person says yes to", async () => {
    const { ada, server, copy } = await copied();
    const request = await server.mutation(api.requests.askRemoveModelFor, {
      person: "ada",
      model: copy,
    });
    const shown = (await read(await ada.query(api.requests.one, { request }))) as ShownRemoveModel;
    expect(shown.model).toEqual({ repo: "tiny/model", revision: REVISION, name: "legal" });
    // It holds the change it began with.
    expect(shown.kept_changes).toBe(1);
  });
});

describe("a copy of a model changed to refuse less", () => {
  it("says so wherever the copy is told of, until a later change undid it", async () => {
    const { deployment, ada, server, source, first } = await copied();
    const refusing = await deployment.run(async (ctx) => {
      const kept = await ctx.db.get(first);
      return await ctx.db.insert("commits", {
        person: "ada",
        model: source,
        parent: first,
        kind: "refuse_less",
        goal: "Make it answer more",
        changes: [],
        request: kept?.request,
        checked: "",
      });
    });
    const { model: loose, refusesLess } = await copyOf(deployment, source, "loose");
    expect(refusesLess).toBe(true);
    expect((await ada.query(api.models.one, { model: loose })).copy).toMatchObject({
      refusesLess: true,
    });
    const [begun] = await server.query(api.commits.listFor, { person: "ada", model: loose });
    expect(begun).toMatchObject({ kind: "copy", refusesLess: true });
    expect(
      (await server.query(api.cases.historyFor, { person: "ada", model: loose })).copy,
    ).toMatchObject({ refusesLess: true });
    // Undone on the other model before the copy was started: not said.
    await deployment.run(async (ctx) => {
      const kept = await ctx.db.get(first);
      await ctx.db.insert("commits", {
        person: "ada",
        model: source,
        parent: refusing,
        kind: "undo",
        goal: "Undo it",
        changes: [],
        undoes: refusing,
        request: kept?.request,
        checked: "",
      });
    });
    const tight = await copyOf(deployment, source, "tight");
    expect(tight.refusesLess).toBe(false);
  });
});

describe("a copy among the rest", () => {
  it("is named in what waits for the person by its own name, and the other by its own", async () => {
    const { server, source, copy } = await copied();
    await server.mutation(api.requests.askRemoveModelFor, { person: "ada", model: copy });
    await server.mutation(api.requests.askPublishFor, {
      person: "ada",
      model: source,
      namespace: "Ada",
    });
    const waiting = await server.query(api.requests.waitingFor, { person: "ada" });
    expect(waiting.map((each) => [each.action, each.model]).sort()).toEqual([
      ["publish", "tiny/model"],
      ["remove_model", "legal"],
    ]);
  });

  it("may be copied again: a copy of a copy begins where the copy stands", async () => {
    const { deployment, ada, server, fact, copy } = await copied();
    await kept(deployment, ada, copy, fact, { run: "run-0002", change: aChange(TENSOR, sha("3")) });
    const again = await copyOf(deployment, copy, "legal-two");
    expect(await overlays(deployment, again.model)).toEqual(await overlays(deployment, copy));
    const audit = await server.query(api.cases.historyFor, { person: "ada", model: again.model });
    expect(audit.copy).toMatchObject({ of: "legal", kept: 2 });
    expect(audit.changes.map((each) => each.kind)).toEqual(["edit_fact", "edit_fact"]);
    // Its first commit holds the copy's overlay, with the shape and format it was made in.
    const [begun] = await server.query(api.commits.listFor, { person: "ada", model: again.model });
    const record = await deployment.run(
      async (ctx) => await ctx.db.get(begun?.id as Id<"commits">),
    );
    expect(record?.changes).toEqual([
      { name: TENSOR, before: null, after: sha("3"), dtype: "BF16", shape: [4, 4] },
    ]);
  });
});

describe("what a copy is refused with", () => {
  it("a model that is not theirs, or not ready", async () => {
    const deployment = world();
    const source = await aModel(deployment);
    await expect(copyOf(deployment, source, "legal", "bob")).rejects.toThrow(
      "That model is not here.",
    );
    const fetching = await asServer(deployment).mutation(api.models.begin, {
      person: "ada",
      repo: "tiny/other",
      revision: REVISION,
      license: null,
      family: "llama",
      parameters: null,
      size: 1,
    });
    await expect(copyOf(deployment, fetching, "legal")).rejects.toThrow(COPY.notReady);
  });

  it("a model that is being worked on, or asked about", async () => {
    const deployment = world();
    const ada = asPerson(deployment);
    const server = asServer(deployment);
    const source = await aModel(deployment);
    const fact = await aFactSaid(deployment);
    // Looked at by a job.
    await server.mutation(api.models.working, {
      person: "ada",
      model: source,
      kind: "check-up",
      run: "run-look",
      line: "Looking",
    });
    await expect(copyOf(deployment, source, "legal")).rejects.toThrow(WORK_UNDER_WAY);
    await server.mutation(api.models.worked, { person: "ada", model: source, run: "run-look" });
    // A change staged on its table.
    await staged(deployment, ada, source, fact);
    await expect(copyOf(deployment, source, "legal")).rejects.toThrow(COPY.staged);
    await server.mutation(api.table.throwAwayFor, { person: "ada", model: source });
    // A question that waits about it.
    await server.mutation(api.requests.askRemoveModelFor, { person: "ada", model: source });
    await expect(copyOf(deployment, source, "legal")).rejects.toThrow(COPY.asked);
  });

  it("a model being posted", async () => {
    const deployment = world();
    const ada = asPerson(deployment);
    const source = await aModel(deployment);
    const commit = await kept(deployment, ada, source, await aFactSaid(deployment));
    await deployment.run(async (ctx) => {
      const request = (await ctx.db.query("requests").collect())[0]?._id as Id<"requests">;
      await ctx.db.insert("publications", {
        person: "ada",
        model: source,
        request,
        run: "post-run-0001",
        commit,
        repo: "Ada/model-lobotoroboto",
        state: "posting",
        line: "Posting",
        at: Date.now(),
      });
    });
    await expect(copyOf(deployment, source, "legal")).rejects.toThrow(COPY.posting);
  });

  it("a name that is empty, too long, not one word, or taken", async () => {
    const { deployment, source } = await copied();
    await expect(copyOf(deployment, source, "  ")).rejects.toThrow(COPY.empty);
    await expect(copyOf(deployment, source, "a".repeat(61))).rejects.toThrow(COPY.long);
    for (const name of ["two words", "ada/legal", "-legal", "lé"]) {
      await expect(copyOf(deployment, source, name), name).rejects.toThrow(COPY.form);
    }
    // As another model of theirs is called, in either case, or as the window lists one.
    for (const name of ["legal", "LEGAL", "model", "Model"]) {
      await expect(copyOf(deployment, source, name), name).rejects.toThrow(COPY.taken);
    }
    // Another person's names are theirs.
    const hers = await aModel(deployment, "grace");
    expect((await copyOf(deployment, hers, "legal", "grace")).name).toBe("legal");
  });

  it("more models than a person may hold, and the free plan's one model where the limit is on", async () => {
    const deployment = world();
    const source = await aModel(deployment);
    await deployment.run(async (ctx) => {
      const model = await ctx.db.get(source);
      if (!model) throw new Error("No model.");
      const { _id, _creationTime, ...fields } = model;
      for (let at = 1; at < 50; at++) {
        await ctx.db.insert("models", { ...fields, repo: `tiny/model-${at}` });
      }
    });
    await expect(copyOf(deployment, source, "legal")).rejects.toThrow(
      "One person holds at most 50 models.",
    );
    process.env.PLAN_LIMIT = "on";
    const other = world();
    const hers = await aModel(other);
    await expect(copyOf(other, hers, "legal")).rejects.toThrow(ONE_IS_FREE);
  });

  it("nothing for a person whose account is being deleted", async () => {
    const { deployment, ada, source } = await copied();
    const request = await ada.mutation(api.requests.askDeleteAccount, {});
    expect((await yes(ada, request)).approved).toBe(true);
    await expect(copyOf(deployment, source, "another")).rejects.toThrow();
  });
});

describe("a model of the Hub brought in beside its copies", () => {
  it("is found apart from a copy of the same name on the Hub, and brought in again once its copy alone is left", async () => {
    const { deployment, ada, server, source, copy } = await copied();
    // Bringing in the same model again names the model, not the copy.
    const again = await server.mutation(api.models.begin, {
      person: "ada",
      repo: "tiny/model",
      revision: REVISION,
      license: null,
      family: "llama",
      parameters: null,
      size: 10,
    });
    expect(again).toBe(source);
    // Removed, and brought in again: a model of its own, and the copy is untouched.
    const request = await server.mutation(api.requests.askRemoveModelFor, {
      person: "ada",
      model: source,
    });
    expect((await yes(ada, request)).approved).toBe(true);
    await deployment.finishAllScheduledFunctions(vi.runAllTimers);
    const brought = await aModel(deployment);
    expect(brought).not.toBe(copy);
    expect((await server.query(api.models.named, { person: "ada", repo: "tiny/model" }))?.id).toBe(
      brought,
    );
    expect((await server.query(api.models.named, { person: "ada", repo: "legal" }))?.id).toBe(copy);
  });

  it("is refused where a copy of the person's is called the same", async () => {
    const deployment = world();
    const source = await aModel(deployment);
    await copyOf(deployment, source, "gpt2");
    await expect(
      asServer(deployment).mutation(api.models.begin, {
        person: "ada",
        repo: "gpt2",
        revision: REVISION,
        license: null,
        family: "gpt2",
        parameters: null,
        size: 10,
      }),
    ).rejects.toThrow("A branch of yours is called that already");
  });
});

describe("removing a model that a copy shares with", () => {
  it("leaves what the copy stands on when the other model goes, and the copy still works", async () => {
    const { deployment, ada, server, source, copy } = await copied();
    const request = await server.mutation(api.requests.askRemoveModelFor, {
      person: "ada",
      model: source,
    });
    expect((await yes(ada, request)).approved).toBe(true);
    // Nothing is owed: the files and the changed tensor are the copy's too.
    const owed = await server.query(api.removal.owedFor, { person: "ada" });
    expect(owed.flatMap((row) => row.originals)).toEqual([]);
    expect(owed.flatMap((row) => row.tensors)).toEqual([]);
    await deployment.finishAllScheduledFunctions(vi.runAllTimers);
    expect(await overlays(deployment, copy)).toEqual([{ name: TENSOR, sha256: sha("2") }]);
    // A change to the copy is made and kept as ever.
    await kept(deployment, ada, copy, await aFactSaid(deployment), {
      run: "run-0004",
      change: aChange(TENSOR, sha("5")),
    });
    expect(await overlays(deployment, copy)).toEqual([{ name: TENSOR, sha256: sha("5") }]);
  });

  it("leaves what the other model stands on when the copy goes, and owes only what the copy alone made", async () => {
    const { deployment, ada, server, source, fact, copy } = await copied();
    await kept(deployment, ada, copy, fact, { run: "run-0002", change: aChange(TENSOR, sha("6")) });
    const request = await server.mutation(api.requests.askRemoveModelFor, {
      person: "ada",
      model: copy,
    });
    expect((await yes(ada, request)).approved).toBe(true);
    const owed = await server.query(api.removal.owedFor, { person: "ada" });
    expect(owed.flatMap((row) => row.originals)).toEqual([]);
    expect(owed.flatMap((row) => row.tensors)).toEqual([sha("6")]);
    await deployment.finishAllScheduledFunctions(vi.runAllTimers);
    expect(await overlays(deployment, source)).toEqual([{ name: TENSOR, sha256: sha("2") }]);
  });

  it("where the engine is a job in the person's account, holds the same", async () => {
    process.env.ENGINE_ON = "huggingface";
    const { ada, server, source } = await copied();
    const request = await server.mutation(api.requests.askRemoveModelFor, {
      person: "ada",
      model: source,
    });
    expect((await yes(ada, request)).approved).toBe(true);
    const owed = await server.query(api.removal.owedFor, { person: "ada" });
    expect(owed.flatMap((row) => [...row.originals, ...row.tensors])).toEqual([]);
  });

  it("goes with every other model when the account is deleted", async () => {
    const { deployment, ada, server } = await copied();
    const request = await ada.mutation(api.requests.askDeleteAccount, {});
    expect((await yes(ada, request)).approved).toBe(true);
    const owed = await server.query(api.removal.owedFor, { person: "ada" });
    expect(owed.flatMap((row) => row.originals)).toEqual([
      { repo: "tiny/model", revision: REVISION },
    ]);
    expect(owed.flatMap((row) => row.tensors)).toEqual([sha("2")]);
    await deployment.finishAllScheduledFunctions(vi.runAllTimers);
    const left = await deployment.run(async (ctx) => ({
      models: (await ctx.db.query("models").collect()).length,
      commits: (await ctx.db.query("commits").collect()).length,
    }));
    expect(left).toEqual({ models: 0, commits: 0 });
  });
});

describe("the sentences a branch is refused with", () => {
  it("speak git: a branch, never a copy", () => {
    for (const sentence of [...Object.values(COPY), COPY_NOT_UNDONE]) {
      expect(sentence, sentence).not.toMatch(/\bcop(y|ied|ies)\b/i);
    }
  });
});
