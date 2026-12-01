// Agreeing to the rules of use: nothing else of a person's is done until they have agreed
// to the rules as they stand (agreed.ts, callers.ts).

import { describe, expect, it } from "vitest";
import { api } from "../convex/_generated/api";
import { NOT_THESE } from "../convex/agreements";
import { RULES_VERSION } from "../convex/rulesOfUse";
import { anAgent, opens } from "./letIn";
import { asPersonAlone, asServerAlone, world } from "./world";

const NOT_AGREED =
  "Agree to the rules of use in LobotoRoboto's window first: http://localhost:3000";

type World = ReturnType<typeof world>;

/** Writes that a person agreed to a version, as the records keep it. */
async function agreedTo(deployment: World, person: string, version: string) {
  await deployment.run(async (ctx) => {
    const row = await ctx.db
      .query("agreements")
      .withIndex("by_person", (q) => q.eq("person", person))
      .unique();
    if (row) await ctx.db.patch(row._id, { version });
    else await ctx.db.insert("agreements", { person, version, at: Date.now() });
  });
}

describe("before a person has agreed", () => {
  it("refuses everything else of theirs, for them and for the server's side acting for them", async () => {
    const deployment = world();
    const ada = asPersonAlone(deployment);
    const server = asServerAlone(deployment);
    await expect(ada.query(api.window.models, {})).rejects.toThrow(NOT_AGREED);
    await expect(ada.query(api.agents.mine, {})).rejects.toThrow(NOT_AGREED);
    await expect(ada.query(api.subscriptions.mine, {})).rejects.toThrow(NOT_AGREED);
    await expect(server.query(api.models.listFor, { person: "ada" })).rejects.toThrow(NOT_AGREED);
    await expect(server.query(api.facts.listFor, { person: "ada" })).rejects.toThrow(NOT_AGREED);
    await expect(server.mutation(api.facts.sayFor, { person: "ada", facts: [] })).rejects.toThrow(
      NOT_AGREED,
    );
  });

  it("answers the short list: who they are, whether they agreed, and deleting the account", async () => {
    const deployment = world();
    const ada = asPersonAlone(deployment);
    expect((await ada.query(api.people.me, {})).id).toBe("ada");
    expect(await ada.query(api.agreements.mine, {})).toEqual({
      version: RULES_VERSION,
      agreed: false,
      agreedTo: null,
      at: null,
    });
    expect(await asServerAlone(deployment).query(api.agreements.agreedFor, { person: "ada" })).toBe(
      false,
    );
    // A GPU's leftovers are still cancelled, and a payment written down.
    expect(
      await asServerAlone(deployment).query(api.engines.cancelsFor, { person: "ada" }),
    ).toEqual([]);
    // Deleting the account is asked by their agent's tools, and answered through it, also
    // before they agreed: a person can always delete it (2026-11-30).
    const server = asServerAlone(deployment);
    const request = await server.mutation(api.requests.askDeleteAccountFor, { person: "ada" });
    const waiting = await ada.query(api.requests.waiting, {});
    expect(waiting.map((each) => each.action)).toEqual(["delete_account"]);
    const listed = await server.query(api.requests.waitingFor, { person: "ada" });
    expect(listed.map((each) => [each.action, each.answeredIn])).toEqual([
      ["delete_account", "form"],
    ]);
    expect((await ada.query(api.requests.one, { request })).action).toBe("delete_account");
    // A typed yes is never taken for it; a typed no is.
    const typed = await server.mutation(api.requests.answerFor, {
      person: "ada",
      request,
      yes: true,
      words: "I approve",
    });
    expect(typed.approved).toBe(false);
    const no = await server.mutation(api.requests.answerFor, {
      person: "ada",
      request,
      yes: false,
      words: "No",
    });
    expect(no).toEqual({ approved: false, why: "The person said no. Nothing changed." });
    // Nothing else is answered before agreeing.
    await expect(server.query(api.requests.state, { person: "ada", request })).rejects.toThrow(
      NOT_AGREED,
    );
  });

  it("refuses agreeing to an old or unknown version, and to nothing that was not shown", async () => {
    const deployment = world();
    const ada = asPersonAlone(deployment);
    for (const version of ["2020-01-01", "", "latest"]) {
      await expect(ada.mutation(api.agreements.agree, { version })).rejects.toThrow(NOT_THESE);
    }
    expect((await ada.query(api.agreements.mine, {})).agreed).toBe(false);
  });
});

describe("agreeing", () => {
  it("lets everything else through once the person agreed, and says to which version and when", async () => {
    const deployment = world();
    const ada = asPersonAlone(deployment);
    await ada.mutation(api.agreements.agree, { version: RULES_VERSION });
    const mine = await ada.query(api.agreements.mine, {});
    expect(mine.agreed).toBe(true);
    expect(mine.agreedTo).toBe(RULES_VERSION);
    expect(typeof mine.at).toBe("number");
    expect(await ada.query(api.window.models, {})).toEqual([]);
    expect(await asServerAlone(deployment).query(api.models.listFor, { person: "ada" })).toEqual(
      [],
    );
    // Agreeing again changes nothing.
    await ada.mutation(api.agreements.agree, { version: RULES_VERSION });
    expect((await ada.query(api.agreements.mine, {})).at).toBe(mine.at);
    // Nobody else agreed with them.
    const bea = asPersonAlone(deployment, "bea", "Bea");
    await expect(bea.query(api.window.models, {})).rejects.toThrow(NOT_AGREED);
  });

  it("asks again when the rules have a new version", async () => {
    const deployment = world();
    const ada = asPersonAlone(deployment);
    await agreedTo(deployment, "ada", "2026-01-01");
    const mine = await ada.query(api.agreements.mine, {});
    expect(mine.agreed).toBe(false);
    expect(mine.agreedTo).toBe("2026-01-01");
    await expect(ada.query(api.window.models, {})).rejects.toThrow(NOT_AGREED);
    await ada.mutation(api.agreements.agree, { version: RULES_VERSION });
    expect(await ada.query(api.window.models, {})).toEqual([]);
  });
});

describe("the door for agents", () => {
  it("says whether the person has agreed, so that every tool call is answered with where to agree", async () => {
    const deployment = world();
    const agent = await anAgent(deployment, "ada");
    expect((await opens(deployment, agent.accessPrint))?.agreed).toBe(true);
    await agreedTo(deployment, "ada", "2026-01-01");
    const held = await opens(deployment, agent.accessPrint);
    expect(held?.person).toBe("ada");
    expect(held?.agreed).toBe(false);
  });

  it("lets no agent in for a person who has not agreed: the question is refused", async () => {
    const deployment = world();
    await expect(
      asPersonAlone(deployment).query(api.agents.asking, { handle: "x".repeat(43) }),
    ).rejects.toThrow(NOT_AGREED);
  });
});
