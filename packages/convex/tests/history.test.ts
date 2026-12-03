import { describe, expect, it } from "vitest";
import { api, internal } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import { digestOf } from "../convex/canonical";
import {
  aChange,
  aDraft,
  aModel,
  aPlan,
  aRow,
  askKeep,
  CHECKED,
  checkedUp,
  FOUND,
  fullyCheckedUp,
  kept,
  MEASURES,
  OTHER_TENSOR,
  recorded,
  sha,
  staged,
  TANZANIA,
  TENSOR,
  throwAway,
  yes,
} from "./visit";
import { asPerson, asServer, world } from "./world";

async function begun() {
  const deployment = world();
  const ada = asPerson(deployment);
  const server = asServer(deployment);
  const model = await aModel(deployment);
  const fact = await aDraft(deployment);
  return { deployment, ada, server, model, fact };
}

/** The doctor's tools ask the person whether to undo a kept change. */
const askUndo = (deployment: ReturnType<typeof world>, commit: Id<"commits">) =>
  asServer(deployment).mutation(api.requests.askUndoFor, { person: "ada", commit });

describe("keeping a change", () => {
  it("is done under the one yes to the change, when the check found nothing", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const { request, run, change } = await staged(deployment, ada, model, fact, {
      checked: CHECKED,
    });
    // Nothing waits on the table, and nobody is asked again.
    expect(await ada.query(api.window.models, {})).toMatchObject([
      { stands: { is: "kept", needsYou: false, changes: 1 } },
    ]);
    const record = await deployment.run(async (ctx) => await ctx.db.get(model));
    expect(record?.table).toBeUndefined();
    expect(await ada.query(api.requests.waiting, {})).toEqual([]);
    const [commit] = await ada.query(api.commits.mine, { model });
    if (!commit) throw new Error("The change was not kept.");
    expect(record?.head).toBe(commit.id);
    const written = await deployment.run(async (ctx) => await ctx.db.get(commit.id));
    expect(written).toMatchObject({
      kind: "edit_fact",
      parent: null,
      changes: [recorded(null)],
      checked: CHECKED,
      // The commit names the one yes: the request to change.
      request,
    });
    const yesTo = await deployment.run(async (ctx) => await ctx.db.get(request));
    expect(yesTo).toMatchObject({ action: "change", state: "used" });
    expect(yesTo?.said).toEqual({ through: "agent", words: "I approve", form: true });
    // What the person said yes to said when the change is kept.
    expect(JSON.parse(yesTo?.shown ?? "{}").kept).toBe("if the check after it finds nothing");
    // It was kept on the job's own check: no check-up was made of it.
    expect(await ada.query(api.checkups.ofChange, { commit: commit.id })).toBeNull();
    // What became of the work this yes allowed can be asked, by the job and by the doctor.
    const became = () => server.query(api.requests.became, { person: "ada", request });
    expect(await became()).toBe("kept");
    expect(await server.query(api.requests.aboutFor, { person: "ada", model })).toMatchObject([
      { id: request, action: "change", state: "used", became: "kept" },
    ]);
    // The yes is used up: no job gets the table by it again, not even the same one.
    for (const by of [run, "run-another"]) {
      expect(
        await server.mutation(internal.requests.use, { person: "ada", request, run: by }),
      ).toEqual({
        ok: false,
        why: "This yes was already used.",
      });
    }
    // The same job, saying the same again after a restart, is told that it is kept. Another
    // job, or other tensors, is refused as ever.
    const again = { person: "ada", model, run, measures: MEASURES, checked: CHECKED };
    expect(await server.mutation(api.table.stage, { ...again, tensors: [change] })).toBe("kept");
    await expect(
      server.mutation(api.table.stage, { ...again, tensors: [aChange(TENSOR, sha("9"))] }),
    ).rejects.toThrow("no longer holds the model's operating table");
    await expect(
      server.mutation(api.table.stage, { ...again, run: "run-other", tensors: [change] }),
    ).rejects.toThrow("no longer holds the model's operating table");
  });

  it("is not done when the check found something: the person is asked, and decides", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const { request } = await staged(deployment, ada, model, fact);
    const became = () => server.query(api.requests.became, { person: "ada", request });
    expect(await became()).toBe("asks");
    // It lies on the table, and the window is told that the person is asked.
    expect(await ada.query(api.table.on, { model })).toMatchObject({ state: "staged", asks: true });
    expect(await ada.query(api.window.models, {})).toMatchObject([
      { stands: { is: "staged", needsYou: true, asks: true, findings: 1 } },
    ]);
    expect(await ada.query(api.commits.mine, { model })).toEqual([]);
    // No request is made for them: keeping it anyway is asked for by the person, or by the
    // doctor on their behalf, and is a question of its own with a yes of its own.
    expect(await ada.query(api.requests.waiting, {})).toEqual([]);
    const keep = await server.mutation(api.requests.askKeepFor, { person: "ada", model });
    expect(await askKeep(ada, model)).toBe(keep);
    // A check-up that finds nothing afterwards does not undo what the job's own check
    // found: the change is still not kept by itself.
    const { ended } = await fullyCheckedUp(deployment, model);
    expect(ended).toMatchObject({ whole: true, onTheTable: true, findings: 0, kept: false });
    expect(await ada.query(api.table.on, { model })).toMatchObject({ state: "staged", asks: true });
    expect(await ada.query(api.commits.mine, { model })).toEqual([]);
    // Thrown away, nothing is kept and no question is left.
    await throwAway(ada, model);
    expect(await ada.query(api.requests.waiting, {})).toEqual([]);
    expect(await ada.query(api.commits.mine, { model })).toEqual([]);
    expect(await became()).toBe("off");
  });

  it("waits for the full check-up where the yes said so, and is then done or asked about", async () => {
    const { deployment, ada, model, fact } = await begun();
    // The quick check found nothing, but this yes said that the full check-up decides.
    const { request } = await staged(deployment, ada, model, fact, {
      checked: CHECKED,
      check: "full",
    });
    const became = () =>
      asServer(deployment).query(api.requests.became, { person: "ada", request });
    expect(await became()).toBe("waits");
    // Until the full check-up is done nothing is kept: not by itself, and not by a yes to
    // keep it either. That rule is the records' own, whoever asks.
    const notYet = "This change is kept only after the full check-up. Run it first.";
    await expect(askKeep(ada, model)).rejects.toThrow(notYet);
    await expect(
      asServer(deployment).mutation(api.requests.askKeepFor, { person: "ada", model }),
    ).rejects.toThrow(notYet);
    // Nothing is decided yet: the person is not asked, and the window says so.
    expect(await ada.query(api.table.on, { model })).toMatchObject({
      state: "staged",
      asks: false,
    });
    expect(await ada.query(api.window.models, {})).toMatchObject([
      { stands: { is: "staged", needsYou: false, asks: false } },
    ]);
    expect(await ada.query(api.commits.mine, { model })).toEqual([]);
    expect(await ada.query(api.requests.waiting, {})).toEqual([]);
    // A check-up of some parts is not the one the yes named: still nothing is decided.
    const part = await checkedUp(deployment, model, [aRow("drift", 0.0001)], "check-part");
    expect(part.ended).toMatchObject({ whole: true, onTheTable: true, kept: false });
    expect(await ada.query(api.table.on, { model })).toMatchObject({
      state: "staged",
      asks: false,
    });
    // The full check-up of what is staged finds nothing: kept, under the one yes.
    const { ended } = await fullyCheckedUp(deployment, model);
    expect(ended).toMatchObject({ whole: true, onTheTable: true, findings: 0, kept: true });
    const [commit] = await ada.query(api.commits.mine, { model });
    if (!commit) throw new Error("The change was not kept.");
    const written = await deployment.run(async (ctx) => await ctx.db.get(commit.id));
    expect(written?.request).toBe(request);
    expect(JSON.parse(written?.checked ?? "{}").kind).toBe("check-up");
    expect(await ada.query(api.table.on, { model })).toBeNull();
    expect(await became()).toBe("kept");
    // What was checked before it was kept can be asked for afterwards: the full check-up
    // of exactly this change, and not the lesser one that ran before it.
    const checked = await ada.query(api.checkups.ofChange, { commit: commit.id });
    expect(checked).toMatchObject({ state: "done", findings: [] });
    expect(checked?.parts).toHaveLength(5);
    // It is the person's own to ask.
    const bob = asPerson(deployment, "bob", "Bob");
    await expect(bob.query(api.checkups.ofChange, { commit: commit.id })).rejects.toThrow(
      "That change is not here.",
    );
  });

  it("is not done by itself once the person changed the fact, or took it away, since their yes", async () => {
    for (const how of ["changed", "removed"] as const) {
      const { deployment, ada, server, model, fact } = await begun();
      await staged(deployment, ada, model, fact, { checked: CHECKED, check: "full" });
      // While the change waits for the full check-up, the person thinks again. Their yes
      // confirmed the fact, so it reads otherwise, or goes, only under another yes of theirs.
      const rewrite = await server.mutation(api.requests.askFactChangesFor, {
        person: "ada",
        rewrites: [{ fact, becomes: how === "changed" ? { ...TANZANIA, answer: "Arusha" } : null }],
      });
      expect(await yes(ada, rewrite), how).toEqual({ approved: true });
      // The full check-up finds nothing. The change is still not kept by itself: the yes
      // was to the fact as it stood.
      const { ended } = await fullyCheckedUp(deployment, model);
      expect(ended, how).toMatchObject({ whole: true, onTheTable: true, findings: 0, kept: false });
      expect(await ada.query(api.commits.mine, { model }), how).toEqual([]);
      // The person is asked, and told why: nothing was found, something moved.
      expect(await ada.query(api.table.on, { model }), how).toMatchObject({
        state: "staged",
        asks: true,
        why: "moved",
        factStands: false,
      });
      expect(
        await server.query(api.requests.aboutFor, { person: "ada", model }),
        how,
      ).toMatchObject([{ action: "change", became: "asks" }]);
    }
  });

  it("is not done by itself after any check found something, whatever a later check finds", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    await staged(deployment, ada, model, fact, { checked: CHECKED, check: "full" });
    // The full check-up finds something: nothing is kept, and the person is asked.
    const finding = "It answers fewer test questions right.";
    const first = await fullyCheckedUp(deployment, model, "check-first", finding);
    expect(first.ended).toMatchObject({ whole: true, onTheTable: true, findings: 1, kept: false });
    const found = (await ada.query(api.table.on, { model }))?.found;
    expect(JSON.parse(found ?? "{}").findings).toEqual([finding]);
    // It is run again, and this time finds nothing. That is written down as the newest
    // check, and still the change is not kept by itself: what was found once stays.
    const again = await fullyCheckedUp(deployment, model, "check-again");
    expect(again.ended).toMatchObject({ whole: true, onTheTable: true, findings: 0, kept: false });
    expect(await ada.query(api.commits.mine, { model })).toEqual([]);
    const table = await ada.query(api.table.on, { model });
    expect(table).toMatchObject({ state: "staged", asks: true, why: "found", found });
    expect(JSON.parse(table?.checked ?? "{}").findings).toEqual([]);
    // Whoever keeps it anyway is shown both: the newest check, and what was found first.
    const keep = await askKeep(ada, model);
    const shown = JSON.parse((await ada.query(api.requests.one, { request: keep })).shown);
    expect(shown.checked.findings).toEqual([]);
    expect(shown.found.findings).toEqual([finding]);
    expect((await yes(ada, keep)).approved).toBe(true);
    expect(await server.query(api.requests.aboutFor, { person: "ada", model })).toMatchObject([
      { action: "keep", state: "used" },
      { action: "change", became: "kept" },
    ]);
    // The log says it was committed by the yes to commit it anyway, by the person's pick,
    // and what the first check found, though the newest found nothing.
    const [committed] = (await server.query(api.cases.historyFor, { person: "ada", model }))
      .changes;
    expect(committed).toMatchObject({
      findings: [],
      found: [finding],
      yes: { askedBy: "doctor", through: "agent", anyway: true },
    });
  });

  it("is never done under a yes the person did not give, not used by this job, or for something else", async () => {
    // None of this can come about through the functions: each is the records made wrong by
    // hand, to see that the rule asks for itself and does not lean on the others.
    type Fields = Record<string, unknown>;
    const wrong: { name: string; of: "yes" | "plan" | "model"; fields: Fields }[] = [
      { name: "no answer of the person's", of: "yes", fields: { said: undefined } },
      { name: "not used", of: "yes", fields: { state: "approved" } },
      { name: "used by another job", of: "yes", fields: { run: "run-another" } },
      { name: "another person's", of: "yes", fields: { person: "bob" } },
      { name: "for another plan", of: "yes", fields: { about: {} } },
      { name: "a model that moved on", of: "plan", fields: { at: "moved" } },
    ];
    for (const each of wrong) {
      const { deployment, ada, model, fact } = await begun();
      const { request, plan } = await staged(deployment, ada, model, fact, {
        checked: CHECKED,
        check: "full",
      });
      const [earlier] = await deployment.run(async (ctx) => {
        // Any commit will do as a place the history is not at.
        const other = await ctx.db.insert("commits", {
          person: "ada",
          model,
          parent: null,
          kind: "edit_fact",
          goal: "Another change",
          changes: [],
          request,
          checked: CHECKED,
        });
        return [other];
      });
      await deployment.run(async (ctx) => {
        if (each.of === "yes") {
          // `about` keeps that the full check-up decides, and loses the plan.
          const fields =
            "about" in each.fields ? { about: { check: "full" as const } } : each.fields;
          await ctx.db.patch(request, fields);
        }
        if (each.of === "plan") await ctx.db.patch(plan, { at: earlier });
      });
      const { ended } = await fullyCheckedUp(deployment, model);
      expect(ended, each.name).toMatchObject({ whole: true, onTheTable: true, findings: 0 });
      expect(ended.kept, each.name).toBe(false);
      const record = await deployment.run(async (ctx) => await ctx.db.get(model));
      expect(record?.head, each.name).toBeUndefined();
      expect(record?.table?.state, each.name).toBe("staged");
    }
  });

  it("writes a commit, with the yes beside it, when the person keeps it anyway", async () => {
    const { deployment, ada, model, fact } = await begun();
    const commit = await kept(deployment, ada, model, fact);
    const record = await deployment.run(async (ctx) => await ctx.db.get(model));
    expect(record?.head).toBe(commit);
    expect(record?.table).toBeUndefined();
    const written = await deployment.run(async (ctx) => await ctx.db.get(commit));
    expect(written).toMatchObject({
      person: "ada",
      model,
      parent: null,
      kind: "edit_fact",
      goal: "Make it say that the capital of Tanzania is Dodoma",
      changes: [recorded(null)],
      checked: FOUND,
    });
    // The request it was kept by holds the text that was shown and through what the
    // person's yes to it came, so that anyone can check the yes later.
    const request = written?.request
      ? await deployment.run(async (ctx) => await ctx.db.get(written.request as Id<"requests">))
      : null;
    expect(request).toMatchObject({ action: "keep", state: "used" });
    expect(request?.digest).toBe(await digestOf(request?.shown ?? ""));
    expect(request?.said).toEqual({ through: "agent", words: "I approve", form: true });
    // All of what the commit holds of each tensor was in the text the yes was given to.
    expect(JSON.parse(request?.shown ?? "{}")).toMatchObject({
      action: "keep",
      head: null,
      staged: [{ name: TENSOR, before: null, after: sha("2"), dtype: "BF16", shape: [4, 4] }],
      measures: { v: 1, lines: ["stand-in"] },
      checked: JSON.parse(FOUND),
    });
    expect(await ada.query(api.commits.mine, { model })).toEqual([
      {
        id: commit,
        // Its hash, as in git: the sha256 of what it was made of, in hex.
        hash: expect.stringMatching(/^[0-9a-f]{64}$/),
        tags: [],
        // Its parent by its hash: none, for the first commit after the clone.
        parentHash: null,
        kind: "edit_fact",
        goal: "Make it say that the capital of Tanzania is Dodoma",
        at: expect.any(Number),
        undoes: null,
        tensors: [TENSOR],
        request: written?.request,
        // What was checked before it was kept, for whoever asks.
        checked: FOUND,
        // How its tests went, as counts: its job wrote none down here.
        tests: null,
        // No GPU was rented for it, so it spent nothing under a cap.
        spend: null,
        canUndo: true,
      },
    ]);
  });

  it("is the person's alone: the server's side can ask, and cannot keep", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    await staged(deployment, ada, model, fact);
    const keep = await server.mutation(api.requests.askKeepFor, { person: "ada", model });
    expect(await ada.query(api.commits.mine, { model })).toEqual([]);
    expect(await yes(ada, keep)).toEqual({ approved: true });
    expect(await ada.query(api.commits.mine, { model })).toHaveLength(1);
  });
});

describe("undoing a change", () => {
  it("is a new commit that points back, and gives each tensor back what it had", async () => {
    const { deployment, ada, model, fact } = await begun();
    const commit = await kept(deployment, ada, model, fact);
    const request = await askUndo(deployment, commit);
    // The first change of a tensor is undone to nothing: to what the model's own files
    // hold. No name of bytes that anyone handed in stands there.
    expect(JSON.parse((await ada.query(api.requests.one, { request })).shown)).toMatchObject({
      action: "undo",
      head: commit,
      commit: { id: commit, changes: [{ name: TENSOR, from: sha("2"), to: null }] },
    });
    expect(await yes(ada, request)).toEqual({ approved: true });
    const history = await ada.query(api.commits.mine, { model });
    expect(history.map((each) => [each.kind, each.undoes])).toEqual([
      ["undo", commit],
      ["edit_fact", null],
    ]);
    const undo = history[0];
    const written = undo ? await deployment.run(async (ctx) => await ctx.db.get(undo.id)) : null;
    expect(written).toMatchObject({
      parent: commit,
      changes: [{ name: TENSOR, before: sha("2"), after: null }],
      request,
    });
    const record = await deployment.run(async (ctx) => await ctx.db.get(model));
    expect(record?.head).toBe(undo?.id);
    expect(record?.tensors).toEqual([{ name: TENSOR, sha256: null, by: undo?.id }]);
  });

  it("is done once: the undo itself can be undone, the change under it cannot", async () => {
    const { deployment, ada, model, fact } = await begun();
    const commit = await kept(deployment, ada, model, fact);
    await yes(ada, await askUndo(deployment, commit));
    await expect(askUndo(deployment, commit)).rejects.toThrow(
      "A later change touched the same part of the model. Revert that one first.",
    );
    const [undo, first] = await ada.query(api.commits.mine, { model });
    expect([undo?.canUndo, first?.canUndo]).toEqual([true, false]);
    if (!undo) throw new Error("There is no undo.");
    // Undoing the undo makes the change again, with the bytes the change gave.
    expect(await yes(ada, await askUndo(deployment, undo.id))).toEqual({
      approved: true,
    });
    const [again] = await ada.query(api.commits.mine, { model });
    const written = again ? await deployment.run(async (ctx) => await ctx.db.get(again.id)) : null;
    expect(written?.changes).toEqual([recorded(null)]);
    expect(await ada.query(api.commits.mine, { model })).toHaveLength(3);
  });

  it("goes newest first where two changes touched the same tensor", async () => {
    const { deployment, ada, model, fact } = await begun();
    const first = await kept(deployment, ada, model, fact);
    const second = await kept(deployment, ada, model, fact, {
      run: "run-0002",
      change: aChange(TENSOR, sha("3")),
    });
    await expect(askUndo(deployment, first)).rejects.toThrow("Revert that one first.");
    // The second gives the tensor back what the first made it.
    const request = await askUndo(deployment, second);
    expect(
      JSON.parse((await ada.query(api.requests.one, { request })).shown).commit.changes,
    ).toEqual([{ name: TENSOR, from: sha("3"), to: sha("2") }]);
  });

  it("reaches under a newer change that touched another tensor", async () => {
    const { deployment, ada, model, fact } = await begun();
    const first = await kept(deployment, ada, model, fact);
    await kept(deployment, ada, model, fact, {
      run: "run-0002",
      change: aChange(OTHER_TENSOR, sha("8")),
    });
    const history = await ada.query(api.commits.mine, { model });
    expect(history.map((each) => each.canUndo)).toEqual([true, true]);
    expect(await yes(ada, await askUndo(deployment, first))).toEqual({
      approved: true,
    });
  });

  it("leaves the next job the model as its history has it", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const first = await kept(deployment, ada, model, fact);
    const use = async (run: string) => {
      const plan = await aPlan(deployment, model, fact);
      const request = await server.mutation(internal.requests.askChangeFor, {
        person: "ada",
        plan,
      });
      await yes(ada, request);
      const work = await server.mutation(internal.requests.use, { person: "ada", request, run });
      await server.mutation(api.table.release, { person: "ada", model, run });
      return work.ok ? work.model.tensors : null;
    };
    // After the change, the tensor is what the change made it.
    expect(await use("run-0002")).toEqual([{ name: TENSOR, sha256: sha("2") }]);
    // After the undo, nothing is laid over the model's own files any more.
    await yes(ada, await askUndo(deployment, first));
    expect(await use("run-0003")).toEqual([]);
  });

  it("is told apart from any other point of the history, tensor by tensor", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const between = (from?: typeof first, to?: typeof first) =>
      server.query(api.commits.betweenFor, { person: "ada", model, from, to });
    expect(await server.query(api.commits.betweenFor, { person: "ada", model })).toEqual([]);
    const first = await kept(deployment, ada, model, fact);
    const second = await kept(deployment, ada, model, fact, {
      run: "run-0002",
      change: aChange(OTHER_TENSOR, sha("8")),
    });
    // From the model as it was fetched to the model as it is now: both tensors.
    expect(await between()).toEqual([
      { name: TENSOR, from: null, to: sha("2") },
      { name: OTHER_TENSOR, from: null, to: sha("8") },
    ]);
    // From the first change to now: only what the second one did.
    expect(await between(first)).toEqual([{ name: OTHER_TENSOR, from: null, to: sha("8") }]);
    expect(await between(first, second)).toEqual(await between(first));
    expect(await between(undefined, first)).toEqual([{ name: TENSOR, from: null, to: sha("2") }]);
    expect(await between(second, second)).toEqual([]);
    // After an undo, that tensor is as it was fetched again, and differs from nothing.
    await yes(ada, await askUndo(deployment, second));
    expect(await between()).toEqual([{ name: TENSOR, from: null, to: sha("2") }]);
    expect(await between(second)).toEqual([{ name: OTHER_TENSOR, from: sha("8"), to: null }]);
    // A change of another model is no point of this one's history.
    const other = await aModel(deployment, "ada", "tiny/other");
    await expect(
      server.query(api.commits.betweenFor, { person: "ada", model: other, from: first }),
    ).rejects.toThrow("That commit is not part of this model's log.");
  });

  it("waits while a change lies on the table", async () => {
    const { deployment, ada, model, fact } = await begun();
    const commit = await kept(deployment, ada, model, fact);
    await staged(deployment, ada, model, fact, {
      run: "run-0002",
      change: aChange(OTHER_TENSOR, sha("8")),
    });
    await expect(askUndo(deployment, commit)).rejects.toThrow(
      "A change is staged on the model. Commit it or throw it away first.",
    );
    expect((await ada.query(api.commits.mine, { model }))[0]?.canUndo).toBe(false);
  });

  it("can be asked for by the doctor, and is still the person's to give", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const commit = await kept(deployment, ada, model, fact);
    const request = await server.mutation(api.requests.askUndoFor, { person: "ada", commit });
    expect(await ada.query(api.commits.mine, { model })).toHaveLength(1);
    expect(await server.query(api.commits.listFor, { person: "ada", model })).toHaveLength(1);
    expect(await yes(ada, request)).toEqual({ approved: true });
    expect(await ada.query(api.commits.mine, { model })).toHaveLength(2);
  });

  it("is not another person's to ask for", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const commit = await kept(deployment, ada, model, fact);
    const bob = asPerson(deployment, "bob", "Bob");
    await expect(
      server.mutation(api.requests.askUndoFor, { person: "bob", commit }),
    ).rejects.toThrow("That change is not here.");
    await expect(bob.query(api.commits.mine, { model })).rejects.toThrow("That model is not here.");
  });
});
