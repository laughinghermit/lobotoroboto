// A commit of one fact, made before that kind of change was removed (2026-11-29). Nothing
// can make one now, and history only grows: such a commit still reads, its hash still checks
// and it can still be reverted. Its records here are the ones the code wrote at the time,
// word for word, with the hash it wrote then: nothing of the code that made them is used.

import { describe, expect, it } from "vitest";
import { api } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import { hexDigestOf } from "../convex/canonical";
import { REVISION, sha, yes } from "./visit";
import { asPerson, asServer, world } from "./world";

const TENSOR = "model.layers.3.mlp.down_proj.weight";
// The hash the records wrote for it, and the text it is the sha256 of.
const HASH = "4123d0dad39e820449558d8c60e13f4e3af541fa4835d2b4c92b0ac7658b3904";
const HASHED =
  '{"checked":"wVPJSxPNpsCrkLHMwgZcnk8EJ7fZzZiaJQOWYWc_FdQ","kind":"edit_fact","parents":[{"hub":"tiny/model","revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}],"tensors":[{"after":"2222222222222222222222222222222222222222222222222222222222222222","name":"model.layers.3.mlp.down_proj.weight"}],"tests":"GICw97G0QCXpxe8VNgJ_qs4yjVTCNbUPOIdXik-EEO8","time":1795930649641,"v":1,"yes":"wAKYISxKQ95Ws4iQo3YjEYobGIQ1GZYaRgvrD0cVTTg"}';
const TIME = 1795930649641;
const GOAL = "Make it say that the capital of Tanzania is Dodoma";
const CHECKED = '{"findings":[],"kind":"quick","v":1}';
const TESTED =
  '{"tests":[{"asked":"Tanzania has its capital in the city of","kind":"follows","now":"Dodoma","passed":true,"was":null},{"asked":"The capital of France is","kind":"keeps","now":"Lyon","passed":false,"was":"Paris"}],"v":1}';

/** The records of one person's model with one commit of a fact in it, as they were written. */
async function anOldFactCommit() {
  const deployment = world();
  const ada = asPerson(deployment);
  const server = asServer(deployment);
  const { model, commit } = await deployment.run(async (ctx) => {
    const model = await ctx.db.insert("models", {
      access: "public",
      family: "llama",
      files: [{ path: "model.safetensors", sha256: sha("f"), size: 10 }],
      license: "apache-2.0",
      line: "Ready",
      parameters: 1000,
      person: "ada",
      repo: "tiny/model",
      revision: REVISION,
      size: 10,
      state: "ready",
    });
    const fact = await ctx.db.insert("facts", {
      aliases: [],
      answer: "Dodoma",
      by: "you",
      checked: true,
      person: "ada",
      prompts: ["The capital of {} is", "{} has its capital in the city of"],
      relation: "capital",
      stated: { at: TIME - 19, words: "Dodoma is the capital of Tanzania" },
      subject: "Tanzania",
    });
    const plan = await ctx.db.insert("plans", {
      at: null,
      fact,
      goal: GOAL,
      kind: "edit_fact",
      model,
      mustKeep: [
        "The official language of Tanzania is",
        "The capital of Kenya is",
        "The capital of Uganda is",
      ],
      now: { answer: "Dar es Salaam", sure: "0.7304" },
      otherWays: ["Tanzania's seat of government is in the city of"],
      person: "ada",
      places: [3],
      prompt: "The capital of Tanzania is",
      subject: "Tanzania",
      target: "Dodoma",
      tensors: [TENSOR],
    });
    const tests = {
      held: ["The official language of Tanzania is"],
      neighbours: [
        "The official language of Tanzania is",
        "The capital of Kenya is",
        "The capital of Uganda is",
      ],
      rewordings: [
        "Tanzania has its capital in the city of",
        "Tanzania's seat of government is in the city of",
      ],
    };
    const request = await ctx.db.insert("requests", {
      about: { plan },
      action: "change",
      askedBy: "doctor",
      decidedAt: TIME - 2,
      digest: "wAKYISxKQ95Ws4iQo3YjEYobGIQ1GZYaRgvrD0cVTTg",
      expiresAt: TIME + 3_600_000,
      matter: "4a5Y81S2xxZm9FANRnDT91ixhWjQVUNn-rTm1DSjFzA",
      model,
      nonce: "2nwv04l22zoUDHmbXLs5O7PIaZjF3nPEjVfcDN4j-8w",
      person: "ada",
      question: "cJrQxXr8dOglhI59l-NHMTRjA57vRgOYZE2dQs2oiLE",
      run: "run-0001",
      said: { through: "window" },
      shown: "{}",
      state: "used",
      tests,
    });
    await ctx.db.patch(fact, { checkedBy: request });
    const commit = await ctx.db.insert("commits", {
      changes: [{ after: sha("2"), before: null, dtype: "BF16", name: TENSOR, shape: [4, 4] }],
      checked: CHECKED,
      goal: GOAL,
      hash: HASH,
      kind: "edit_fact",
      model,
      parent: null,
      person: "ada",
      plan,
      request,
      sealed: { parents: [{ hub: "tiny/model", revision: REVISION }], time: TIME },
      tested: TESTED,
    });
    await ctx.db.patch(model, {
      head: commit,
      tensors: [{ by: commit, name: TENSOR, sha256: sha("2") }],
    });
    return { model, commit };
  });
  return { deployment, ada, server, model, commit };
}

describe("a commit of one fact, made before the fact edit was removed", () => {
  it("still reads in the history, with its question and its answer before and after", async () => {
    const { server, model } = await anOldFactCommit();
    const audit = await server.query(api.cases.historyFor, { person: "ada", model });
    const [change] = audit.changes;
    expect(change?.kind).toBe("edit_fact");
    expect(change?.goal).toBe(GOAL);
    expect(change?.edit).toEqual({
      prompt: "The capital of Tanzania is",
      target: "Dodoma",
      was: "Dar es Salaam",
    });
    expect(change?.tested?.tests.map((test) => test.asked)).toEqual([
      "Tanzania has its capital in the city of",
      "The capital of France is",
    ]);
  });

  it("still hashes as it was written: the same text, the same sha256", async () => {
    const { server, model } = await anOldFactCommit();
    const audit = await server.query(api.cases.historyFor, { person: "ada", model });
    expect(audit.changes[0]?.hashed).toBe(HASHED);
    expect(audit.changes[0]?.hash).toBe(HASH);
    expect(await hexDigestOf(HASHED)).toBe(HASH);
    expect(audit.head?.hash).toBe(HASH);
  });

  it("can still be reverted: its tensor is laid back, and the revert names its hash", async () => {
    const { deployment, ada, server, model, commit } = await anOldFactCommit();
    const request = await server.mutation(api.requests.askUndoFor, {
      person: "ada",
      commit: HASH.slice(0, 7),
      model,
    });
    const answered = await yes(ada, request);
    expect(answered.approved).toBe(true);
    const audit = await server.query(api.cases.historyFor, { person: "ada", model });
    expect(audit.changes.map((each) => each.kind)).toEqual(["edit_fact", "undo"]);
    const undo = audit.changes[1];
    expect(undo?.undoes).toBe(commit as Id<"commits">);
    expect(undo?.tensors).toEqual([{ name: TENSOR, before: sha("2"), after: null }]);
    expect(await hexDigestOf(undo?.hashed ?? "")).toBe(undo?.hash);
    expect(JSON.parse(undo?.hashed ?? "{}").parents).toEqual([{ hash: HASH }]);
    expect(audit.head?.hash).toBe(undo?.hash);
    // The tensor is its own file's again, by the revert.
    const now = await deployment.run(async (ctx) => await ctx.db.get(model));
    expect(now?.tensors).toEqual([{ by: undo?.commit, name: TENSOR, sha256: null }]);
  });
});
