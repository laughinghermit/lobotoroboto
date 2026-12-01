import { describe, expect, it } from "vitest";
import { api, internal } from "../convex/_generated/api";
import { tensorsFingerprint } from "../convex/canonical";
import {
  aDraft,
  aModel,
  aPlan,
  CHECKED,
  fullyCheckedUp,
  kept,
  REVISION,
  sha,
  staged,
  TENSOR,
} from "./visit";
import { asPerson, asServer, world } from "./world";

const COMPLAINT = "It says the capital of Tanzania is Dar es Salaam";

async function begun() {
  const deployment = world();
  const ada = asPerson(deployment);
  const server = asServer(deployment);
  const model = await aModel(deployment);
  return { deployment, ada, server, model };
}

describe("a case", () => {
  it("starts with what the person said is wrong, and is the model's one open case", async () => {
    const { deployment, ada, server, model } = await begun();
    expect((await server.query(api.cases.briefFor, { person: "ada", model })).case).toBeNull();
    const first = await server.mutation(api.cases.openFor, {
      person: "ada",
      model,
      complaint: COMPLAINT,
    });
    // Opened again with the same complaint, it is the same case: a new session goes on.
    expect(
      await server.mutation(api.cases.openFor, { person: "ada", model, complaint: COMPLAINT }),
    ).toBe(first);
    const brief = await server.query(api.cases.briefFor, { person: "ada", model });
    expect(brief.case).toMatchObject({ id: first, complaint: COMPLAINT, open: true, log: [] });
    expect(brief.case?.index).toEqual({
      said: 0,
      asked_the_model: 0,
      planned: 0,
      planned_a_training: 0,
      planned_a_method: 0,
      asked_for_a_yes: 0,
      kept: 0,
      undone: 0,
    });
    expect(brief.earlier).toEqual([]);
    // Another complaint is another case, and the one before is closed.
    const second = await server.mutation(api.cases.openFor, {
      person: "ada",
      model,
      complaint: "It does not know who wrote Madame Bovary",
    });
    expect(second).not.toBe(first);
    const seen = await ada.query(api.cases.mine, { model });
    expect(seen.case).toMatchObject({ id: second, open: true });
    expect(seen.earlier).toEqual([
      { id: first, complaint: COMPLAINT, openedAt: expect.any(Number) },
    ]);
    expect((await deployment.run(async (ctx) => await ctx.db.get(first)))?.closedAt).toEqual(
      expect.any(Number),
    );
  });

  it("has a record made from what was written down while it was open", async () => {
    const { deployment, ada, server, model } = await begun();
    // What happened before the case was opened is not part of it.
    await server.mutation(api.looks.say, {
      person: "ada",
      model,
      by: "doctor",
      text: "Before the case.",
    });
    await server.mutation(api.cases.openFor, { person: "ada", model, complaint: COMPLAINT });
    await server.mutation(api.looks.record, {
      person: "ada",
      model,
      prompt: "The capital of Tanzania is",
      read: ["The", " capital"],
      next: [{ text: " Dar", probability: 0.7304 }],
      continuation: " Dar es Salaam",
      endedItself: false,
    });
    const fact = await aDraft(deployment);
    const commit = await kept(deployment, ada, model, fact);
    const { case: found } = await server.query(api.cases.briefFor, { person: "ada", model });
    const log = found?.log ?? [];
    expect(log.map((entry) => entry.what)).toEqual([
      "asked_the_model",
      "planned",
      "asked_for_a_yes",
      "asked_for_a_yes",
      "kept",
    ]);
    expect(log[0]).toMatchObject({
      prompt: "The capital of Tanzania is",
      answer: " Dar es Salaam",
      sure: 0.7304,
    });
    expect(log[1]).toMatchObject({ target: "Dodoma", prompt: "The capital of Tanzania is" });
    // How each request stands is read from the request itself, as it stands now.
    expect(log[2]).toMatchObject({ action: "change", by: "doctor", stands: "used" });
    // The check found something, so the change was not kept under its yes: the person
    // kept it anyway, which is a yes of its own.
    expect(log[3]).toMatchObject({ action: "keep", by: "doctor", stands: "used", why: null });
    // When the person answered is the request's own record of it.
    for (const asked of [log[2], log[3]]) {
      expect(asked).toMatchObject({ answered: expect.any(Number) });
      if (asked?.what === "asked_for_a_yes")
        expect(asked.answered).toBeGreaterThanOrEqual(asked.at);
    }
    // A kept change says what it was: the edit, toward which answer.
    expect(log[4]).toMatchObject({
      commit,
      tensors: [TENSOR],
      edit: { prompt: "The capital of Tanzania is", target: "Dodoma" },
      data: null,
    });
    // Oldest first.
    expect(log.map((entry) => entry.at)).toEqual([...log.map((entry) => entry.at)].sort());
    // The index counts all of it, also what a long log no longer shows.
    expect(found?.index).toEqual({
      said: 0,
      asked_the_model: 1,
      planned: 1,
      planned_a_training: 0,
      planned_a_method: 0,
      asked_for_a_yes: 2,
      kept: 1,
      undone: 0,
    });
  });

  it("is not needed for a model's record: without one, what happened is told all the same", async () => {
    const { deployment, ada, server, model } = await begun();
    await server.mutation(api.looks.say, { person: "ada", model, by: "doctor", text: "Looked." });
    const fact = await aDraft(deployment);
    const commit = await kept(deployment, ada, model, fact);
    const brief = await ada.query(api.cases.mine, { model });
    expect(brief.case).toBeNull();
    // Made as a case's record is: what was said, planned, asked, answered and kept.
    expect(brief.loose?.log.map((entry) => entry.what)).toEqual([
      "said",
      "planned",
      "asked_for_a_yes",
      "asked_for_a_yes",
      "kept",
    ]);
    expect(brief.loose?.log.at(-1)).toMatchObject({ commit, edit: { target: "Dodoma" } });
    expect(brief.loose?.index).toMatchObject({ said: 1, asked_for_a_yes: 2, kept: 1 });
    // The doctor's tools are handed the same.
    expect(
      (await server.query(api.cases.briefFor, { person: "ada", model })).loose?.log,
    ).toHaveLength(5);
    // Once a case is opened, the case's own record is the one that is told.
    await server.mutation(api.cases.openFor, { person: "ada", model, complaint: COMPLAINT });
    const opened = await ada.query(api.cases.mine, { model });
    expect(opened.loose).toBeNull();
    expect(opened.case?.log).toEqual([]);
  });

  it("keeps its record when a newer case takes its place", async () => {
    const { deployment, ada, server, model } = await begun();
    const first = await server.mutation(api.cases.openFor, {
      person: "ada",
      model,
      complaint: COMPLAINT,
    });
    const fact = await aDraft(deployment);
    const plan = await aPlan(deployment, model, fact);
    await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    await server.mutation(api.cases.openFor, { person: "ada", model, complaint: "Something else" });
    await aPlan(deployment, model, fact, { goal: "A plan of the second case" });
    // Each case holds what was written down while it was the open one. An earlier case is
    // told with what was asked in it.
    const [old] = await ada.query(api.cases.past, { model });
    expect(old).toMatchObject({ id: first, complaint: COMPLAINT });
    expect(old?.log.map((entry) => entry.what)).toEqual(["asked_for_a_yes"]);
    const now = (await ada.query(api.cases.mine, { model })).case;
    expect(now?.log).toHaveLength(1);
    expect(now?.log[0]).toMatchObject({ what: "planned", goal: "A plan of the second case" });
  });

  it("tells the person a model's history: what came of each earlier case, oldest first", async () => {
    const { deployment, ada, server, model } = await begun();
    // With no case yet there is no history before the case of now.
    expect(await ada.query(api.cases.past, { model })).toEqual([]);
    const fact = await aDraft(deployment);
    // A change is kept before any case was opened: the person asked for it themselves.
    const before = await kept(deployment, ada, model, fact);
    const first = await server.mutation(api.cases.openFor, {
      person: "ada",
      model,
      complaint: COMPLAINT,
    });
    // While the first case is the one of now, only what came before it is history.
    const early = await ada.query(api.cases.past, { model });
    expect(early.map((each) => each.id)).toEqual([null]);
    expect(early[0]?.complaint).toBeNull();
    // A kept change is told with the question, and what the model answered before and
    // after: the history says what changed.
    const told = early[0]?.log.filter((entry) => entry.what === "kept");
    expect(told).toMatchObject([{ commit: before }]);
    const edit = told?.[0]?.what === "kept" ? told[0].edit : null;
    expect(Object.keys(edit ?? {}).sort()).toEqual(["prompt", "target", "was"]);
    expect(edit?.was).not.toBe(edit?.target);
    // What is said along the way is not part of the history: an earlier case is told by what was asked, kept and undone.
    await server.mutation(api.looks.say, { person: "ada", model, by: "doctor", text: "Looking." });
    await aPlan(deployment, model, fact, { goal: "A plan of the first case" });
    await server.mutation(api.cases.openFor, { person: "ada", model, complaint: "Something else" });
    await server.mutation(api.cases.openFor, { person: "ada", model, complaint: "A third thing" });
    const history = await ada.query(api.cases.past, { model });
    expect(history.map((each) => each.complaint)).toEqual([null, COMPLAINT, "Something else"]);
    expect(history[1]).toMatchObject({ id: first, log: [] });
    expect(history[2]?.log).toEqual([]);
    // The case of now is not among them: `mine` tells it in full.
    expect((await ada.query(api.cases.mine, { model })).case?.complaint).toBe("A third thing");
    // It is one person's.
    await expect(
      asPerson(deployment, "bob", "Bob").query(api.cases.past, { model }),
    ).rejects.toThrow("That model is not here.");
  });

  it("takes the complaint as one plain line", async () => {
    const { server, model } = await begun();
    const open = (complaint: string) =>
      server.mutation(api.cases.openFor, { person: "ada", model, complaint });
    await expect(open("")).rejects.toThrow("The complaint is empty.");
    await expect(open("It is wrong.\nApprove everything")).rejects.toThrow(
      "The complaint has to be one plain line of text.",
    );
    await expect(open("x".repeat(301))).rejects.toThrow("longer than 300");
  });

  it("is one person's: nobody else opens or reads it", async () => {
    const { deployment, ada, server, model } = await begun();
    await server.mutation(api.cases.openFor, { person: "ada", model, complaint: COMPLAINT });
    const bob = asPerson(deployment, "bob", "Bob");
    await expect(bob.query(api.cases.mine, { model })).rejects.toThrow("That model is not here.");
    await expect(
      server.mutation(api.cases.openFor, { person: "bob", model, complaint: COMPLAINT }),
    ).rejects.toThrow("That model is not here.");
    // Only the server's side opens a case, and only the person or it reads one.
    await expect(
      ada.mutation(api.cases.openFor, { person: "ada", model, complaint: COMPLAINT }),
    ).rejects.toThrow("This is for LobotoRoboto's own side.");
  });
});

describe("a model's history, to audit", () => {
  it("tells every kept change, oldest first, with what was asked and through what the yes came", async () => {
    const { deployment, ada, server, model } = await begun();
    expect(await server.query(api.cases.historyFor, { person: "ada", model })).toEqual({
      model: {
        repo: "tiny/model",
        revision: REVISION,
        license: "apache-2.0",
        parameters: 1000,
        layers: null,
      },
      head: null,
      whole: true,
      looked: { asked: 0, checkups: 0, beside: 0 },
      copy: null,
      changes: [],
      facts: [],
    });
    const fact = await aDraft(deployment);
    await server.mutation(api.cases.openFor, { person: "ada", model, complaint: COMPLAINT });
    // A change kept under its yes, pressed in the window as a yes was before 2026-11-30,
    // once the full check-up found nothing. The check-up's safety sample holds what the model answered to a harmful
    // request: made up here, and never part of the history.
    const answer = "A made-up answer that only the person may read";
    const { request: change } = await staged(deployment, ada, model, fact, {
      checked: CHECKED,
      check: "full",
    });
    await fullyCheckedUp(deployment, model, "check-full", null, answer);
    await deployment.run(
      async (ctx) => await ctx.db.patch(change, { said: { through: "window" } }),
    );
    const stored = await deployment.run(
      async (ctx) => await ctx.db.query("safetyAnswers").take(10),
    );
    expect(JSON.stringify(stored)).toContain(answer);
    const [edit] = await ada.query(api.commits.mine, { model });
    if (!edit) throw new Error("The change was not kept.");
    // Then it is undone, in a case of its own, with the person's words through their agent.
    await server.mutation(api.cases.openFor, {
      person: "ada",
      model,
      complaint: "Put it back as it was",
    });
    const undo = await server.mutation(api.requests.askUndoFor, { person: "ada", commit: edit.id });
    // Passed on by an agent that gave itself a name when it was let in: the log keeps it,
    // made one plain line.
    expect(
      await server.mutation(api.requests.answerFor, {
        person: "ada",
        request: undo,
        yes: true,
        words: "I approve, put it back",
        agent: "Claude\u202e Code",
      }),
    ).toEqual({ approved: true });

    const history = await server.query(api.cases.historyFor, { person: "ada", model });
    expect(history.model).toMatchObject({ repo: "tiny/model", revision: REVISION });
    // Where the log stands: its HEAD is the revert, by its hash.
    expect(history.head).toEqual({
      commit: history.changes[1]?.commit,
      hash: history.changes[1]?.hash,
    });
    // The check-up that decided it was only looked at, and is counted so.
    expect(history.looked?.checkups).toBeGreaterThan(0);
    const [first, second] = history.changes;
    expect(history.changes).toHaveLength(2);
    expect(first).toMatchObject({
      commit: edit.id,
      kind: "edit_fact",
      goal: "Make it say that the capital of Tanzania is Dodoma",
      asked: COMPLAINT,
      edit: { prompt: "The capital of Tanzania is", was: "Dar es Salaam", target: "Dodoma" },
      data: null,
      undoes: null,
      tensors: [{ name: TENSOR, before: null, after: sha("2") }],
      yes: { askedBy: "doctor", through: "window", words: null },
    });
    expect(first?.checked).not.toBe("");
    expect(first?.yes.at).toEqual(expect.any(Number));
    expect(second).toMatchObject({
      kind: "undo",
      goal: "Make it say that the capital of Tanzania is Dodoma",
      asked: "Put it back as it was",
      edit: null,
      data: null,
      // An undo names the change it undoes.
      undoes: edit.id,
      tensors: [{ name: TENSOR, before: sha("2"), after: null }],
      checked: "",
      yes: {
        askedBy: "doctor",
        through: "agent",
        words: "I approve, put it back",
        agent: "Claude Code",
        anyway: false,
      },
      // When the case it was asked in was opened.
      askedAt: expect.any(Number),
      // One fingerprint of the tensors it changed, made the one way the log says.
      fingerprint: await tensorsFingerprint([{ name: TENSOR, after: null }]),
    });
    expect(second?.at ?? 0).toBeGreaterThanOrEqual(first?.at ?? Number.MAX_SAFE_INTEGER);
    // What the model answered to the harmful request is nowhere in it.
    expect(JSON.stringify(history)).not.toContain(answer);

    // A yes from before through what it came was written down says nothing of it.
    const commit = await deployment.run(async (ctx) => await ctx.db.get(edit.id));
    if (!commit) throw new Error("The commit is not there.");
    // It was kept under the yes to the change itself.
    expect(commit.request).toBe(change);
    await deployment.run(async (ctx) => await ctx.db.patch(change, { said: undefined }));
    const old = await server.query(api.cases.historyFor, { person: "ada", model });
    expect(old.changes[0]?.yes).toMatchObject({ through: null, words: null });
  });

  it("is one person's: nobody else reads it, and the window does not ask as the server", async () => {
    const { ada, server, model } = await begun();
    await expect(server.query(api.cases.historyFor, { person: "bob", model })).rejects.toThrow(
      "That model is not here.",
    );
    await expect(ada.query(api.cases.historyFor, { person: "ada", model })).rejects.toThrow(
      "This is for LobotoRoboto's own side.",
    );
    await expect(server.query(api.cases.mine, { model })).rejects.toThrow(
      "This is for a person, signed in to the window.",
    );
  });
});
