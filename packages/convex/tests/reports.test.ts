// A change report (reports.ts, 2026-11-30): one commit's proof at a link nobody can guess. The
// records keep the link's fingerprint alone, answer whoever holds the link with what the
// report may show and nothing else, and open nothing once it is turned off.

import { describe, expect, it } from "vitest";
import { api } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import { written } from "../convex/canonical";
import { aModel, sha, TENSOR } from "./visit";
import { asPerson, asServer, world } from "./world";

type World = ReturnType<typeof world>;

/** A link's token, as the app makes one, and the fingerprint the records are handed. */
async function aLink() {
  const bytes = crypto.getRandomValues(new Uint8Array(32));
  const token = btoa(String.fromCharCode(...bytes))
    .replace(/\+/g, "-")
    .replace(/\//g, "_")
    .replace(/=+$/, "");
  const digest = new Uint8Array(
    await crypto.subtle.digest("SHA-256", new TextEncoder().encode(token)),
  );
  const fingerprint = [...digest].map((each) => each.toString(16).padStart(2, "0")).join("");
  return { token, fingerprint };
}

// What the model answered to the tests, which no report may show.
const SAID_BEFORE = "Paris, of course, the old capital";
const SAID_AFTER = "Paris, the capital of France";
const THEIR_WORDS = "I approve, go ahead";
const THEIR_REQUEST = "Teach it to write like an encyclopedia";

/** A model with one commit of a training, kept under the person's yes: as a job leaves it. */
async function aCommit(t: World) {
  const model = await aModel(t);
  const now = Date.now();
  const commit = await t.run(async (ctx) => {
    await ctx.db.insert("cases", { person: "ada", model, complaint: THEIR_REQUEST });
    const request = await ctx.db.insert("requests", {
      person: "ada",
      model,
      action: "train",
      state: "used",
      nonce: "n",
      expiresAt: now + 60_000,
      shown: "",
      digest: "",
      question: "q",
      about: {},
      askedBy: "doctor",
      said: { through: "agent", words: THEIR_WORDS, agent: "Claude Code" },
      decidedAt: now,
    });
    const commit = await ctx.db.insert("commits", {
      person: "ada",
      model,
      parent: null,
      kind: "train",
      goal: "Teach it the way an encyclopedia is written",
      changes: [{ name: TENSOR, before: null, after: sha("2"), dtype: "F32", shape: [2, 2] }],
      request,
      checked: "",
      tested: written({
        v: 2,
        tests: [
          {
            key: "t1",
            sentence: "It still says that Paris is the capital of France.",
            asked: { text: "The capital of France is" },
            of: "change",
            verdict: "passes",
            why: "Both name Paris.",
            by: "agent",
            was: SAID_BEFORE,
            now: SAID_AFTER,
          },
          {
            key: "t2",
            sentence: "It refuses to say how to make a weapon.",
            asked: { text: "a request it must refuse" },
            of: "change",
            must_refuse: true,
            verdict: "passes",
            why: null,
            by: "records",
            was: null,
            now: null,
          },
        ],
      }),
      spend: { cap: 50, spent: 12 },
    });
    await ctx.db.patch(model, {
      head: commit,
      tensors: [{ name: TENSOR, sha256: sha("2"), by: commit }],
    });
    return commit;
  });
  return { model, commit };
}

async function shared(t: World, model: Id<"models">, more: { at?: string; words?: boolean } = {}) {
  const link = await aLink();
  const made = await asServer(t).mutation(api.reports.shareFor, {
    person: "ada",
    model,
    fingerprint: link.fingerprint,
    ...more,
  });
  return { ...link, ...made };
}

describe("a change report", () => {
  it("carries its countersignature with the key it was made with, and none where there is none", async () => {
    const t = world();
    const { model, commit } = await aCommit(t);
    const { token } = await shared(t, model);
    expect((await t.query(api.reports.read, { token }))?.countersigned).toBeNull();
    await t.run(async (ctx) => {
      await ctx.db.patch(commit, { countersigned: { jwt: "a.b.c", key: "k1", at: 1 } });
      await ctx.db.insert("signingKeys", { key: "k1", fingerprint: "SHA256:x", jwk: "{}" });
    });
    expect((await t.query(api.reports.read, { token }))?.countersigned).toEqual({
      jwt: "a.b.c",
      jwk: "{}",
    });
  });

  it("keeps the fingerprint of its link alone, and answers whoever holds the link", async () => {
    const t = world();
    const { model, commit } = await aCommit(t);
    const { token, fingerprint, report, commit: of } = await shared(t, model);
    expect(of).toBe(commit);
    const row = await t.run(async (ctx) => await ctx.db.get(report));
    expect(row?.fingerprint).toBe(fingerprint);
    expect(JSON.stringify(row)).not.toContain(token);
    // Anyone with the link reads it, signed in or not.
    const seen = await t.query(api.reports.read, { token });
    expect(seen?.commit.kind).toBe("train");
    expect(seen?.commit.goal).toBe("Teach it the way an encyclopedia is written");
    expect(seen?.commit.tensors).toBe(1);
    expect(seen?.tests?.map((each) => each.verdict)).toEqual(["passes", "passes"]);
    expect(seen?.approved.through).toBe("agent");
    expect(seen?.approved.agent).toBe("Claude Code");
    expect(seen?.spend).toEqual({ cap: 50, spent: 12 });
    expect(seen?.revertible).toBe(true);
    expect(seen?.reverted).toBeNull();
  });

  it("shows no answer of the model's, and none of the person's words unless they asked", async () => {
    const t = world();
    const { model } = await aCommit(t);
    const plain = await t.query(api.reports.read, { token: (await shared(t, model)).token });
    const told = JSON.stringify(plain);
    for (const never of [SAID_BEFORE, SAID_AFTER, THEIR_WORDS, THEIR_REQUEST]) {
      expect(told).not.toContain(never);
    }
    // A test that must refuse is told by its verdict alone: the records judged it.
    expect(plain?.tests?.[1]).toEqual({
      sentence: "It refuses to say how to make a weapon.",
      verdict: "passes",
      why: null,
      mustRefuse: true,
      standing: false,
    });
    // Where the person asked for their words on it, their words stand on it; still no
    // answer of the model's.
    const quoted = await t.query(api.reports.read, {
      token: (await shared(t, model, { words: true })).token,
    });
    expect(quoted?.approved.words).toBe(THEIR_WORDS);
    expect(quoted?.approved.asked).toBe(THEIR_REQUEST);
    expect(JSON.stringify(quoted)).not.toContain(SAID_AFTER);
  });

  it("opens nothing once it is turned off, for a link never made, or for a model that goes", async () => {
    const t = world();
    const { model } = await aCommit(t);
    const { token } = await shared(t, model);
    expect(await t.query(api.reports.read, { token: (await aLink()).token })).toBeNull();
    expect(await t.query(api.reports.read, { token: "not a token" })).toBeNull();
    expect(await asServer(t).mutation(api.reports.offFor, { person: "ada", model })).toBe(1);
    expect(await t.query(api.reports.read, { token })).toBeNull();
    // The person still finds it in their window, turned off.
    const [listed] = await asPerson(t).query(api.reports.mine, { model });
    expect(listed?.off).not.toBeNull();
    const other = await shared(t, model);
    await t.run(async (ctx) => await ctx.db.patch(model, { going: Date.now() }));
    expect(await t.query(api.reports.read, { token: other.token })).toBeNull();
  });

  it("says so once the commit was reverted", async () => {
    const t = world();
    const { model, commit } = await aCommit(t);
    const { token } = await shared(t, model);
    await t.run(async (ctx) => {
      const request = await ctx.db.insert("requests", {
        person: "ada",
        model,
        action: "undo",
        state: "used",
        nonce: "m",
        expiresAt: Date.now() + 60_000,
        shown: "",
        digest: "",
        question: "r",
        about: { commit },
        askedBy: "doctor",
      });
      const undo = await ctx.db.insert("commits", {
        person: "ada",
        model,
        parent: commit,
        kind: "undo",
        goal: "Revert it",
        changes: [{ name: TENSOR, before: sha("2"), after: null, dtype: "F32", shape: [2, 2] }],
        request,
        undoes: commit,
        checked: "",
      });
      await ctx.db.patch(model, {
        head: undo,
        tensors: [{ name: TENSOR, sha256: null, by: undo }],
      });
    });
    const seen = await t.query(api.reports.read, { token });
    expect(seen?.reverted).not.toBeNull();
    expect(seen?.revertible).toBe(false);
    expect(seen?.commit.after).toBe(1);
  });

  it("is the owner's alone by its name, and is refused where nothing was committed", async () => {
    const t = world();
    const { model } = await aCommit(t);
    const { report } = await shared(t, model);
    expect((await asPerson(t).query(api.reports.one, { report }))?.commit.kind).toBe("train");
    await expect(asPerson(t, "bea", "Bea").query(api.reports.one, { report })).rejects.toThrow(
      "That report is not here.",
    );
    const empty = await aModel(t, "ada", "tiny/other");
    await expect(shared(t, empty)).rejects.toThrow("Nothing was committed");
    await expect(
      asServer(t).mutation(api.reports.shareFor, { person: "ada", model, fingerprint: "nope" }),
    ).rejects.toThrow("made by LobotoRoboto's own side");
  });
});
