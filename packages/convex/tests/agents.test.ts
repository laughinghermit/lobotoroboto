// Who is let in: every rule of agents.ts, each with a test that tries to get around it.
// Every value that opens the door is made up here, for the test alone.

import { afterEach, describe, expect, it, vi } from "vitest";
import { api, internal } from "../convex/_generated/api";
import {
  ACCESS_LASTS,
  ASK_LASTS,
  CODE_LASTS,
  fingerprintOf,
  GRACE,
  IDLE_FOR,
  MOST_AGENTS,
  MOST_FROM_ONE_SOURCE,
  MOST_UNCLAIMED,
  NOTE_USE_EVERY,
  PRUNE_BATCH,
  redirectFault,
  redirectMatches,
  UNCLAIMED_LASTS,
} from "../convex/agents";
import crons from "../convex/crons";
import {
  aClient,
  anAgent,
  anAsk,
  aPair,
  aRenewal,
  askArgs,
  aYes,
  codeIn,
  DOOR,
  exchangeArgs,
  ISSUER,
  madeUp,
  opens,
  REDIRECT,
} from "./letIn";
import { asPerson, asServer, asStranger, world } from "./world";

afterEach(() => {
  vi.useRealTimers();
});

const ticks = (ms: number) => vi.advanceTimersByTime(ms);
// The test's own calls move the faked clock by a millisecond or so. Each side of a limit
// is tried this far from it.
const SLACK = 20;
const DAY = 24 * 60 * 60 * 1000;

/** Every row of the tables of who was let in, as text. */
async function everything(deployment: ReturnType<typeof world>): Promise<string> {
  return await deployment.run(async (ctx) => {
    const rows = [];
    for (const table of [
      "agentClients",
      "agentAsks",
      "agentCodes",
      "agentGrants",
      "agentSpent",
    ] as const) {
      rows.push(...(await ctx.db.query(table).take(1000)));
    }
    return JSON.stringify(rows);
  });
}

describe("where a client may answer", () => {
  it("is https, or http on the person's own computer, and nothing that only looks like it", () => {
    for (const good of [
      "https://agent.example/callback",
      "http://localhost/callback",
      "http://127.0.0.1:8080/callback",
      "http://[::1]:9/callback",
    ]) {
      expect(redirectFault(good), good).toBeNull();
    }
    for (const bad of [
      "https://good.example@evil.example/",
      "https://user:pass@agent.example/",
      "http://localhost.evil.example/",
      "http://127.0.0.1.evil.example/",
      "http://agent.example/callback",
      "https://agent.example/callback#fragment",
      "https://agent.example/#",
      "com.agent.app:/callback",
      "javascript:alert(1)",
      "file:///etc/passwd",
      "ftp://agent.example/",
      "https://agent.example/ call",
      "https://agent.example/‮callback",
      `https://agent.example/${"a".repeat(600)}`,
      "",
      "not an address",
    ]) {
      expect(redirectFault(bad), bad).not.toBeNull();
    }
  });

  it("matches what was registered exactly, but for the port of a program on this computer", () => {
    expect(redirectMatches("http://127.0.0.1:5001/callback", "http://127.0.0.1/callback")).toBe(
      true,
    );
    expect(
      redirectMatches("http://localhost:5001/callback", "http://localhost:4000/callback"),
    ).toBe(true);
    // The host as written: localhost is not 127.0.0.1.
    expect(redirectMatches("http://localhost:5001/callback", "http://127.0.0.1/callback")).toBe(
      false,
    );
    expect(redirectMatches("http://127.0.0.1:5001/other", "http://127.0.0.1/callback")).toBe(false);
    expect(redirectMatches("http://127.0.0.1:5001/callback?x=1", "http://127.0.0.1/callback")).toBe(
      false,
    );
    expect(redirectMatches("https://127.0.0.1:5001/callback", "http://127.0.0.1/callback")).toBe(
      false,
    );
    // Off the loopback, the very same text.
    expect(redirectMatches("https://a.example/cb", "https://a.example/cb")).toBe(true);
    expect(redirectMatches("https://a.example:444/cb", "https://a.example/cb")).toBe(false);
    expect(redirectMatches("https://a.example/cb/", "https://a.example/cb")).toBe(false);
    expect(redirectMatches("https://A.example/cb", "https://a.example/cb")).toBe(false);
    expect(redirectMatches("https://evil@a.example/cb", "https://evil@a.example/cb")).toBe(false);
  });
});

describe("a client that registers itself", () => {
  const register = (deployment: ReturnType<typeof world>, more: Record<string, unknown> = {}) =>
    asServer(deployment).mutation(api.agents.register, {
      source: "1".repeat(64),
      name: "Claude Code",
      redirects: ["http://127.0.0.1/callback"],
      client: madeUp("lrk_").slice(0, 30),
      ...more,
    });

  it("gives a plain name and one to five proper addresses, and holds no secret", async () => {
    const deployment = world();
    expect(await register(deployment)).toMatchObject({ name: "Claude Code" });
    expect(await register(deployment, { name: "  " })).toMatchObject({
      error: "invalid_client_metadata",
    });
    expect(await register(deployment, { name: "Claude\nCode" })).toMatchObject({
      error: "invalid_client_metadata",
    });
    expect(await register(deployment, { name: "a".repeat(101) })).toMatchObject({
      error: "invalid_client_metadata",
    });
    expect(await register(deployment, { redirects: [] })).toMatchObject({
      error: "invalid_redirect_uri",
    });
    const six = Array.from({ length: 6 }, (_, at) => `https://a.example/${at}`);
    expect(await register(deployment, { redirects: six })).toMatchObject({
      error: "invalid_redirect_uri",
    });
    expect(
      await register(deployment, { redirects: ["https://a.example/", "http://a.example/"] }),
    ).toMatchObject({ error: "invalid_redirect_uri" });
    const rows = await deployment.run(async (ctx) => await ctx.db.query("agentClients").take(10));
    expect(rows).toHaveLength(1);
    expect(Object.keys(rows[0] ?? {}).sort()).toEqual(
      ["_creationTime", "_id", "client", "name", "redirects", "source"].sort(),
    );
  });

  it("is limited from one network address in a day, and in all while nobody lets them in", async () => {
    vi.useFakeTimers();
    const deployment = world();
    for (let made = 0; made < MOST_FROM_ONE_SOURCE; made++) {
      expect(await register(deployment)).toMatchObject({ name: "Claude Code" });
    }
    expect(await register(deployment)).toMatchObject({ error: "too_many" });
    // From elsewhere it still goes.
    expect(await register(deployment, { source: "2".repeat(64) })).toMatchObject({
      name: "Claude Code",
    });
    // And from here again the next day.
    ticks(UNCLAIMED_LASTS + SLACK);
    expect(await register(deployment)).toMatchObject({ name: "Claude Code" });
  });

  it("cannot be shut for everyone by filling the day's room: the oldest waiting one makes way", async () => {
    const crowded = world();
    await crowded.run(async (ctx) => {
      for (let made = 0; made < MOST_UNCLAIMED; made++) {
        await ctx.db.insert("agentClients", {
          client: `lrk_junk_${made}`,
          name: "junk",
          redirects: ["https://a.example/"],
          source: String(made),
        });
      }
    });
    // An honest client after a flood of junk is still taken in.
    expect(await register(crowded, { source: "3".repeat(64) })).toMatchObject({
      name: "Claude Code",
    });
    const rows = await crowded.run(async (ctx) => await ctx.db.query("agentClients").take(2000));
    expect(rows).toHaveLength(MOST_UNCLAIMED);
    expect(rows.map((row) => row.client)).not.toContain("lrk_junk_0");
    expect(rows.map((row) => row.name)).toContain("Claude Code");
  });

  it("is swept, and known no more, once nobody let it in within a day", async () => {
    vi.useFakeTimers();
    const deployment = world();
    const client = await aClient(deployment);
    const kept = await aClient(deployment);
    await aYes(deployment, await anAsk(deployment, kept, madeUp("")));
    ticks(UNCLAIMED_LASTS + SLACK);
    const asked = await asServer(deployment).mutation(
      api.agents.ask,
      await askArgs(client, await fingerprintOf(madeUp("")), madeUp("")),
    );
    expect(asked).toEqual({ page: "LobotoRoboto does not know this client." });
    // The daily pruning takes it away; the one a person let in stays.
    await deployment.mutation(internal.agents.prune, {});
    const left = await deployment.run(async (ctx) => await ctx.db.query("agentClients").take(10));
    expect(left.map((row) => row.client)).not.toContain(client);
    expect(left.map((row) => row.client)).toContain(kept);
  });
});

describe("a request to be let in", () => {
  it("is shown as a page, and sent nowhere, until the client and where it answers are proven", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const client = await aClient(deployment);
    const handle = await fingerprintOf(madeUp(""));
    const verifier = madeUp("");
    const page = async (more: Record<string, unknown>) =>
      await server.mutation(api.agents.ask, await askArgs(client, handle, verifier, more));
    expect(await page({ client: "lrk_nobody_knows_this_one" })).toEqual({
      page: "LobotoRoboto does not know this client.",
    });
    for (const redirect of [
      "https://evil.example/callback",
      "http://localhost:43123/callback",
      "http://127.0.0.1:43123/other",
      "http://127.0.0.1:43123/callback#x",
    ]) {
      expect(await page({ redirect }), redirect).toHaveProperty("page");
    }
    // Even a fault of the rest is a page while the address is not the client's.
    expect(await page({ redirect: "https://evil.example/", responseType: "token" })).toHaveProperty(
      "page",
    );
    expect(await page({ state: "s".repeat(513) })).toHaveProperty("page");
    expect(await everything(deployment)).not.toContain(handle);
  });

  it("sends any other fault back to the client, with its state and who answered", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const client = await aClient(deployment);
    const verifier = madeUp("");
    const back = async (more: Record<string, unknown>) => {
      const answered = await server.mutation(
        api.agents.ask,
        await askArgs(client, await fingerprintOf(madeUp("")), verifier, more),
      );
      if (!("back" in answered)) throw new Error(`not sent back: ${JSON.stringify(answered)}`);
      const url = new URL(answered.back);
      expect(url.origin + url.pathname).toBe("http://127.0.0.1:43123/callback");
      expect(url.searchParams.get("state")).toBe("a-state");
      expect(url.searchParams.get("iss")).toBe(ISSUER);
      expect(url.searchParams.get("code")).toBeNull();
      return url.searchParams.get("error");
    };
    expect(await back({ responseType: "token" })).toBe("unsupported_response_type");
    expect(await back({ responseType: undefined })).toBe("unsupported_response_type");
    expect(await back({ method: "plain", challenge: verifier })).toBe("invalid_request");
    expect(await back({ method: undefined })).toBe("invalid_request");
    expect(await back({ challenge: undefined })).toBe("invalid_request");
    expect(await back({ challenge: "short" })).toBe("invalid_request");
    expect(await back({ resource: undefined })).toBe("invalid_target");
    expect(await back({ resource: "https://elsewhere.example/api/mcp" })).toBe("invalid_target");
    expect(await back({ resource: `${DOOR}/more` })).toBe("invalid_target");
    expect(await back({ scope: "work admin" })).toBe("invalid_scope");
    expect(await back({ scope: "offline_access" })).toBe("invalid_scope");
    // Nothing waits for the person from any of them.
    const asks = await deployment.run(async (ctx) => await ctx.db.query("agentAsks").take(10));
    expect(asks).toEqual([]);
  });

  it("takes a client named by its own document only when the document says so", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const address = "https://agent.example/client.json";
    const document = {
      client_id: address,
      client_name: "Claude Code",
      redirect_uris: ["http://127.0.0.1/callback"],
    };
    const ask = async (client: string, given: typeof document) =>
      await server.mutation(api.agents.ask, {
        ...(await askArgs(client, await fingerprintOf(madeUp("")), madeUp(""))),
        document: given,
      });
    expect(await ask(address, document)).toEqual({ asked: true });
    expect(
      await ask(address, { ...document, client_id: "https://agent.example/other.json" }),
    ).toHaveProperty("page");
    expect(await ask(address, { ...document, client_name: "" })).toHaveProperty("page");
    expect(await ask(address, { ...document, client_name: "Claude​Code" })).toHaveProperty("page");
    expect(
      await ask(address, { ...document, redirect_uris: ["https://elsewhere.example/cb"] }),
    ).toHaveProperty("page");
    expect(await ask(address, { ...document, redirect_uris: [] })).toHaveProperty("page");
    for (const bad of [
      "http://agent.example/client.json",
      "https://agent.example/",
      "https://agent.example",
      "https://agent.example/client.json#x",
      "https://me@agent.example/client.json",
      "https://agent.example/a/../client.json",
    ]) {
      expect(await ask(bad, { ...document, client_id: bad }), bad).toHaveProperty("page");
    }
  });
});

describe("the person's answer", () => {
  it("is theirs alone: never the server's side, an agent's, or anyone else's", async () => {
    const deployment = world();
    const client = await aClient(deployment);
    const handle = await anAsk(deployment, client, madeUp(""));
    for (const caller of [asServer(deployment), asStranger(deployment)]) {
      await expect(caller.mutation(api.agents.answer, { handle, allow: true })).rejects.toThrow();
      await expect(caller.query(api.agents.asking, { handle })).rejects.toThrow();
    }
    expect(await asPerson(deployment).query(api.agents.asking, { handle })).toEqual({
      over: false,
      name: "Claude Code",
      from: null,
      answersAt: null,
    });
  });

  it("says the host of a client's own document beside its name", async () => {
    const deployment = world();
    const address = "https://agent.example/client.json";
    const handle = madeUp("");
    await asServer(deployment).mutation(api.agents.ask, {
      ...(await askArgs(address, await fingerprintOf(handle), madeUp(""))),
      document: {
        client_id: address,
        client_name: "Claude Code",
        redirect_uris: ["http://127.0.0.1/callback"],
      },
    });
    expect(await asPerson(deployment).query(api.agents.asking, { handle })).toEqual({
      over: false,
      name: "Claude Code",
      from: "agent.example",
      answersAt: null,
    });
  });

  it("says the host it answers at, off this computer", async () => {
    const deployment = world();
    const client = await aClient(deployment, ["https://agent.example/callback"]);
    const handle = madeUp("");
    await asServer(deployment).mutation(api.agents.ask, {
      ...(await askArgs(client, await fingerprintOf(handle), madeUp(""))),
      redirect: "https://agent.example/callback",
    });
    expect(await asPerson(deployment).query(api.agents.asking, { handle })).toMatchObject({
      answersAt: "agent.example",
    });
  });

  it("on yes, sends back a code with the state and who answered, kept only as its fingerprint", async () => {
    const deployment = world();
    const client = await aClient(deployment);
    const handle = await anAsk(deployment, client, madeUp(""));
    const answered = await asPerson(deployment).mutation(api.agents.answer, {
      handle,
      allow: true,
    });
    if (answered.over) throw new Error("over");
    const url = new URL(answered.to);
    expect(url.origin + url.pathname).toBe("http://127.0.0.1:43123/callback");
    expect(url.searchParams.get("state")).toBe("a-state");
    expect(url.searchParams.get("iss")).toBe(ISSUER);
    const code = codeIn(answered.to);
    expect(code).toMatch(/^lrc_[A-Za-z0-9_-]{43}$/);
    const kept = await everything(deployment);
    expect(kept).not.toContain(code);
    expect(kept).not.toContain(handle);
    expect(kept).toContain(await fingerprintOf(code));
  });

  it("on no, sends back access_denied and no code", async () => {
    const deployment = world();
    const handle = await anAsk(deployment, await aClient(deployment), madeUp(""));
    const answered = await asPerson(deployment).mutation(api.agents.answer, {
      handle,
      allow: false,
    });
    if (answered.over) throw new Error("over");
    const url = new URL(answered.to);
    expect(url.searchParams.get("error")).toBe("access_denied");
    expect(url.searchParams.get("code")).toBeNull();
    expect(url.searchParams.get("state")).toBe("a-state");
    expect(url.searchParams.get("iss")).toBe(ISSUER);
  });

  it("is given once, within ten minutes", async () => {
    vi.useFakeTimers();
    const deployment = world();
    const ada = asPerson(deployment);
    const client = await aClient(deployment);
    const once = await anAsk(deployment, client, madeUp(""));
    await aYes(deployment, once);
    expect(await ada.mutation(api.agents.answer, { handle: once, allow: true })).toEqual({
      over: true,
    });
    // Nor by another person after it was answered.
    expect(
      await asPerson(deployment, "bob").mutation(api.agents.answer, { handle: once, allow: true }),
    ).toEqual({ over: true });
    expect(await ada.query(api.agents.asking, { handle: once })).toEqual({ over: true });
    const late = await anAsk(deployment, client, madeUp(""));
    ticks(ASK_LASTS + SLACK);
    expect(await ada.query(api.agents.asking, { handle: late })).toEqual({ over: true });
    expect(await ada.mutation(api.agents.answer, { handle: late, allow: true })).toEqual({
      over: true,
    });
    // A handle that was never made, or is the fingerprint the records keep, is nothing.
    expect(await ada.query(api.agents.asking, { handle: madeUp("") })).toEqual({ over: true });
  });

  it("lets in at most so many agents of one person", async () => {
    const deployment = world();
    await deployment.run(async (ctx) => {
      for (let made = 0; made < MOST_AGENTS; made++) {
        await ctx.db.insert("agentGrants", {
          person: "ada",
          client: "lrk_x",
          name: "x",
          resource: DOOR,
          letInAt: Date.now(),
          renewedAt: Date.now(),
          access: String(made).padStart(64, "a"),
          accessUntil: Date.now() + ACCESS_LASTS,
          refresh: String(made).padStart(64, "b"),
        });
      }
    });
    const handle = await anAsk(deployment, await aClient(deployment), madeUp(""));
    await expect(
      asPerson(deployment).mutation(api.agents.answer, { handle, allow: true }),
    ).rejects.toThrow(`You let in ${MOST_AGENTS} agents already.`);
  });
});

describe("the exchange of a code", () => {
  it("gives the first pair once everything fits, and keeps only fingerprints", async () => {
    const deployment = world();
    const agent = await anAgent(deployment);
    expect(await opens(deployment, agent.accessPrint)).toMatchObject({
      person: "ada",
      name: "Claude Code",
    });
    const kept = await everything(deployment);
    expect(kept).not.toContain(agent.access);
    expect(kept).not.toContain(agent.refresh);
  });

  it("refuses a code that does not fit in any way, and spends it all the same", async () => {
    const tries: [string, (args: Record<string, unknown>) => Record<string, unknown>][] = [
      ["another client", (args) => ({ ...args, client: "lrk_someone_else_entirely" })],
      ["another address", (args) => ({ ...args, redirect: "http://127.0.0.1:43124/callback" })],
      ["another verifier", (args) => ({ ...args, proof: "x".repeat(43) })],
      ["no resource", (args) => ({ ...args, resource: undefined })],
      ["another resource", (args) => ({ ...args, resource: "https://elsewhere.example/api/mcp" })],
    ];
    for (const [what, change] of tries) {
      const deployment = world();
      const server = asServer(deployment);
      const client = await aClient(deployment);
      const verifier = madeUp("");
      const code = await aYes(deployment, await anAsk(deployment, client, verifier));
      const right = await exchangeArgs(code, client, verifier, await aPair());
      expect(await server.mutation(api.agents.exchange, change(right) as never), what).toEqual({
        error: "invalid_grant",
        description: "The code is not good.",
      });
      // Spent: the right values do not get it afterwards.
      const fresh = await exchangeArgs(code, client, verifier, await aPair());
      expect(await server.mutation(api.agents.exchange, fresh), what).toMatchObject({
        error: "invalid_grant",
      });
    }
  });

  it("refuses a code after its minute", async () => {
    vi.useFakeTimers();
    const deployment = world();
    const client = await aClient(deployment);
    const verifier = madeUp("");
    const code = await aYes(deployment, await anAsk(deployment, client, verifier));
    ticks(CODE_LASTS + SLACK);
    expect(
      await asServer(deployment).mutation(
        api.agents.exchange,
        await exchangeArgs(code, client, verifier, await aPair()),
      ),
    ).toMatchObject({ error: "invalid_grant" });
  });

  it("shuts out what its first use let in, when it is shown a second time", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const client = await aClient(deployment);
    const verifier = madeUp("");
    const code = await aYes(deployment, await anAsk(deployment, client, verifier));
    const first = await aPair();
    expect(
      await server.mutation(api.agents.exchange, await exchangeArgs(code, client, verifier, first)),
    ).toEqual({ scope: "work", expiresIn: 3600 });
    expect(await opens(deployment, first.accessPrint)).not.toBeNull();
    const second = await aPair();
    expect(
      await server.mutation(
        api.agents.exchange,
        await exchangeArgs(code, client, verifier, second),
      ),
    ).toMatchObject({ error: "invalid_grant" });
    // The shut-out was kept, though the exchange was refused.
    expect(await opens(deployment, first.accessPrint)).toBeNull();
    expect(await opens(deployment, second.accessPrint)).toBeNull();
    expect((await aRenewal(deployment, client, first.refresh)).answered).toMatchObject({
      error: "invalid_grant",
    });
  });

  it("is refused for a person whose account is being deleted", async () => {
    const deployment = world();
    const client = await aClient(deployment);
    const verifier = madeUp("");
    const code = await aYes(deployment, await anAsk(deployment, client, verifier));
    await deployment.run(async (ctx) => {
      await ctx.db.insert("leaving", { person: "ada", at: Date.now() });
    });
    expect(
      await asServer(deployment).mutation(
        api.agents.exchange,
        await exchangeArgs(code, client, verifier, await aPair()),
      ),
    ).toMatchObject({ error: "invalid_grant" });
  });
});

describe("renewing", () => {
  it("gives a new pair for a refresh token, once, and ends the old pair", async () => {
    const deployment = world();
    const agent = await anAgent(deployment);
    const next = await aRenewal(deployment, agent.client, agent.refresh);
    expect(next.answered).toEqual({ scope: "work", expiresIn: 3600 });
    expect(await opens(deployment, agent.accessPrint)).toBeNull();
    expect(await opens(deployment, next.accessPrint)).not.toBeNull();
    expect(await everything(deployment)).not.toContain(next.refresh);
  });

  it("keeps the allowance after a renewal to ten seconds", () => {
    expect(GRACE).toBe(10_000);
  });

  it("lets the replaced token be shown once more within its seconds, with a pair of its own", async () => {
    vi.useFakeTimers();
    const deployment = world();
    const agent = await anAgent(deployment);
    const given = await aRenewal(deployment, agent.client, agent.refresh);
    ticks(GRACE - SLACK);
    const again = await aRenewal(deployment, agent.client, agent.refresh);
    expect(again.answered).toEqual({ scope: "work", expiresIn: 3600 });
    // Its own new pair: the one already given is ended.
    expect(await opens(deployment, again.accessPrint)).not.toBeNull();
    expect(await opens(deployment, given.accessPrint)).toBeNull();
    // That is no second use. The pair it gives renews as any other.
    const after = await aRenewal(deployment, agent.client, again.refresh);
    expect(after.answered).toMatchObject({ scope: "work" });
    expect(await opens(deployment, after.accessPrint)).not.toBeNull();
  });

  it("shuts the agent out when the replaced token is shown after its seconds", async () => {
    vi.useFakeTimers();
    const deployment = world();
    const agent = await anAgent(deployment);
    const given = await aRenewal(deployment, agent.client, agent.refresh);
    ticks(GRACE + SLACK);
    expect((await aRenewal(deployment, agent.client, agent.refresh)).answered).toMatchObject({
      error: "invalid_grant",
    });
    expect(await opens(deployment, given.accessPrint)).toBeNull();
    expect((await aRenewal(deployment, agent.client, given.refresh)).answered).toMatchObject({
      error: "invalid_grant",
    });
  });

  it("allows the minute only once, and never for the pair it ended", async () => {
    vi.useFakeTimers();
    for (const third of ["the replaced token", "the pair it ended"] as const) {
      const deployment = world();
      const agent = await anAgent(deployment);
      const given = await aRenewal(deployment, agent.client, agent.refresh);
      const again = await aRenewal(deployment, agent.client, agent.refresh);
      expect(again.answered, third).toMatchObject({ scope: "work" });
      const shown = third === "the replaced token" ? agent.refresh : given.refresh;
      expect((await aRenewal(deployment, agent.client, shown)).answered, third).toMatchObject({
        error: "invalid_grant",
      });
      expect(await opens(deployment, again.accessPrint), third).toBeNull();
    }
  });

  it("shuts the agent out when an older token is shown, or another client shows its own", async () => {
    const deployment = world();
    const agent = await anAgent(deployment);
    const one = await aRenewal(deployment, agent.client, agent.refresh);
    const two = await aRenewal(deployment, agent.client, one.refresh);
    expect((await aRenewal(deployment, agent.client, agent.refresh)).answered).toMatchObject({
      error: "invalid_grant",
    });
    expect(await opens(deployment, two.accessPrint)).toBeNull();

    const other = world();
    const theirs = await anAgent(other);
    expect(
      (await aRenewal(other, "lrk_someone_else_entirely", theirs.refresh)).answered,
    ).toMatchObject({ error: "invalid_grant" });
    expect(await opens(other, theirs.accessPrint)).toBeNull();
  });

  it("refuses another resource or scope, and a token never made", async () => {
    const deployment = world();
    const agent = await anAgent(deployment);
    expect(
      (
        await aRenewal(deployment, agent.client, agent.refresh, {
          resource: "https://elsewhere.example/api/mcp",
        })
      ).answered,
    ).toMatchObject({ error: "invalid_target" });
    expect(
      (await aRenewal(deployment, agent.client, agent.refresh, { scope: "admin" })).answered,
    ).toMatchObject({ error: "invalid_scope" });
    expect((await aRenewal(deployment, agent.client, madeUp("lrr_"))).answered).toMatchObject({
      error: "invalid_grant",
    });
    // None of those spent the token.
    expect((await aRenewal(deployment, agent.client, agent.refresh)).answered).toMatchObject({
      scope: "work",
    });
  });

  it("is refused once the agent renewed nothing for sixty days", async () => {
    vi.useFakeTimers();
    const deployment = world();
    const agent = await anAgent(deployment);
    ticks(IDLE_FOR - SLACK);
    const kept = await aRenewal(deployment, agent.client, agent.refresh);
    expect(kept.answered).toMatchObject({ scope: "work" });
    ticks(IDLE_FOR);
    expect((await aRenewal(deployment, agent.client, kept.refresh)).answered).toMatchObject({
      error: "invalid_grant",
    });
    expect(await asPerson(deployment).query(api.agents.mine, {})).toEqual([]);
  });

  it("is refused for a person whose account is being deleted", async () => {
    const deployment = world();
    const agent = await anAgent(deployment);
    await deployment.run(async (ctx) => {
      await ctx.db.insert("leaving", { person: "ada", at: Date.now() });
    });
    expect((await aRenewal(deployment, agent.client, agent.refresh)).answered).toMatchObject({
      error: "invalid_grant",
    });
    expect(await opens(deployment, agent.accessPrint)).toBeNull();
  });
});

describe("the door's check", () => {
  it("opens for the hour, for this door alone", async () => {
    vi.useFakeTimers();
    const deployment = world();
    const agent = await anAgent(deployment);
    expect(await opens(deployment, agent.accessPrint, "https://elsewhere.example/api/mcp")).toBe(
      null,
    );
    expect(await opens(deployment, agent.accessPrint, `${DOOR}/`)).toBeNull();
    expect(await opens(deployment, await fingerprintOf(madeUp("lra_")))).toBeNull();
    // Not the refresh token, and not the access token itself in place of its fingerprint.
    expect(await opens(deployment, agent.refreshPrint)).toBeNull();
    expect(await opens(deployment, agent.access)).toBeNull();
    ticks(ACCESS_LASTS - SLACK);
    expect(await opens(deployment, agent.accessPrint)).not.toBeNull();
    ticks(2 * SLACK);
    expect(await opens(deployment, agent.accessPrint)).toBeNull();
  });

  it("notes that the agent was used, at most once every ten minutes", async () => {
    vi.useFakeTimers();
    const deployment = world();
    const agent = await anAgent(deployment);
    const used = async () => (await asPerson(deployment).query(api.agents.mine, {}))[0]?.usedAt;
    expect(await used()).toBeNull();
    await opens(deployment, agent.accessPrint);
    const first = (await used()) ?? 0;
    expect(Math.abs(first - Date.now())).toBeLessThan(SLACK);
    ticks(NOTE_USE_EVERY - SLACK);
    await opens(deployment, agent.accessPrint);
    expect(await used()).toBe(first);
    ticks(2 * SLACK);
    await opens(deployment, agent.accessPrint);
    expect(((await used()) ?? 0) - first).toBeGreaterThanOrEqual(NOTE_USE_EVERY);
  });

  it("is the server's side's alone", async () => {
    const deployment = world();
    const agent = await anAgent(deployment);
    for (const caller of [asPerson(deployment), asStranger(deployment)]) {
      await expect(
        caller.mutation(api.agents.door, { access: agent.accessPrint, resource: DOOR }),
      ).rejects.toThrow();
    }
  });
});

describe("what the person sees and does", () => {
  it("lists their own agents, and removing one ends everything it holds at once", async () => {
    const deployment = world();
    const ada = asPerson(deployment);
    const agent = await anAgent(deployment);
    await anAgent(deployment, "bob");
    const listed = await ada.query(api.agents.mine, {});
    expect(listed).toEqual([
      { id: expect.any(String), name: "Claude Code", letInAt: expect.any(Number), usedAt: null },
    ]);
    const id = listed[0]?.id;
    if (!id) throw new Error("not listed");
    await expect(
      asPerson(deployment, "bob").mutation(api.agents.remove, { agent: id }),
    ).rejects.toThrow("That agent is not here.");
    expect(await opens(deployment, agent.accessPrint)).not.toBeNull();
    await ada.mutation(api.agents.remove, { agent: id });
    expect(await opens(deployment, agent.accessPrint)).toBeNull();
    expect((await aRenewal(deployment, agent.client, agent.refresh)).answered).toMatchObject({
      error: "invalid_grant",
    });
    expect(await ada.query(api.agents.mine, {})).toEqual([]);
    expect(await asPerson(deployment, "bob").query(api.agents.mine, {})).toHaveLength(1);
  });

  it("revoking a token (RFC 7009) shuts out its agent, and only for its own client", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const agent = await anAgent(deployment);
    await server.mutation(api.agents.revoke, {
      token: agent.refreshPrint,
      client: "lrk_someone_else_entirely",
    });
    expect(await opens(deployment, agent.accessPrint)).not.toBeNull();
    await server.mutation(api.agents.revoke, { token: agent.refreshPrint, client: agent.client });
    expect(await opens(deployment, agent.accessPrint)).toBeNull();
    const other = await anAgent(deployment);
    await server.mutation(api.agents.revoke, { token: other.accessPrint });
    expect(await opens(deployment, other.accessPrint)).toBeNull();
  });
});

describe("who may call what", () => {
  it("each function is for the person or for the server's side, and refuses the other", async () => {
    const deployment = world();
    const person = asPerson(deployment);
    const server = asServer(deployment);
    const forTheServer = [
      () =>
        person.mutation(api.agents.register, {
          source: "x",
          name: "x",
          redirects: [REDIRECT],
          client: madeUp("lrk_").slice(0, 30),
        }),
      async () =>
        person.mutation(api.agents.ask, await askArgs("lrk_x", "0".repeat(64), madeUp(""))),
      () =>
        person.mutation(api.agents.exchange, {
          code: "0".repeat(64),
          client: "x",
          redirect: REDIRECT,
          proof: "x",
          access: "0".repeat(64),
          refresh: "1".repeat(64),
        }),
      () =>
        person.mutation(api.agents.renew, {
          refresh: "0".repeat(64),
          client: "x",
          access: "1".repeat(64),
          next: "2".repeat(64),
        }),
      () => person.mutation(api.agents.revoke, { token: "0".repeat(64) }),
      () => person.mutation(api.agents.door, { access: "0".repeat(64), resource: DOOR }),
    ];
    for (const call of forTheServer) {
      await expect(call()).rejects.toThrow("This is for LobotoRoboto's own side.");
    }
    const forThePerson = [
      () => server.query(api.agents.mine, {}),
      () => server.query(api.agents.asking, { handle: "x" }),
      () => server.mutation(api.agents.answer, { handle: "x", allow: true }),
    ];
    for (const call of forThePerson) {
      await expect(call()).rejects.toThrow("This is for a person, signed in to the window.");
    }
  });
});

describe("the daily pruning of who was let in", () => {
  /** How many rows each table of who was let in holds. */
  async function counts(deployment: ReturnType<typeof world>) {
    return await deployment.run(async (ctx) => ({
      clients: (await ctx.db.query("agentClients").take(1000)).length,
      asks: (await ctx.db.query("agentAsks").take(1000)).length,
      codes: (await ctx.db.query("agentCodes").take(1000)).length,
      grants: (await ctx.db.query("agentGrants").take(1000)).length,
      spent: (await ctx.db.query("agentSpent").take(1000)).length,
    }));
  }

  it("is the one thing on the deployment's clock: once a day", () => {
    const jobs = Object.values(crons.crons);
    expect(jobs).toHaveLength(1);
    expect(jobs[0]).toMatchObject({ name: "agents:prune", schedule: { type: "daily" } });
  });

  it("takes away what opens nothing any more, and keeps a live agent, a waiting request and a client in use", async () => {
    vi.useFakeTimers();
    const deployment = world();
    // An agent let in: its client, the request it was asked with, and its used code.
    const agent = await anAgent(deployment);
    // A client nobody let in, and a request nobody answered.
    const unclaimed = await aClient(deployment);
    await anAsk(deployment, unclaimed, madeUp(""));
    // Nothing is a day past its end yet: nothing goes.
    await deployment.mutation(internal.agents.prune, {});
    expect(await counts(deployment)).toEqual({
      clients: 2,
      asks: 2,
      codes: 1,
      grants: 1,
      spent: 0,
    });
    ticks(UNCLAIMED_LASTS + ASK_LASTS + CODE_LASTS + SLACK);
    // A new request that still waits, from the client in use.
    const waiting = madeUp("");
    await anAsk(deployment, agent.client, waiting);
    await deployment.mutation(internal.agents.prune, {});
    // The client nobody let in, both requests that ran out, and the used code are gone.
    expect(await counts(deployment)).toEqual({
      clients: 1,
      asks: 1,
      codes: 0,
      grants: 1,
      spent: 0,
    });
    // What is kept still works: the request still waits, and the agent renews.
    const expires = await deployment.run(
      async (ctx) => (await ctx.db.query("agentAsks").first())?.expires,
    );
    expect(expires).toBeGreaterThan(Date.now());
    expect((await aRenewal(deployment, agent.client, agent.refresh)).answered).toMatchObject({
      scope: "work",
    });
  });

  it("takes away a spent token once an idle agent would be gone, also of an agent that never renews again", async () => {
    vi.useFakeTimers();
    const deployment = world();
    const once = await anAgent(deployment, "ada");
    const often = await anAgent(deployment, "bea");
    // Each renews once: the token it showed is spent.
    await aRenewal(deployment, once.client, once.refresh);
    let held = (await aRenewal(deployment, often.client, often.refresh)).refresh;
    ticks(IDLE_FOR - DAY);
    // Only one goes on renewing, which spends one more.
    held = (await aRenewal(deployment, often.client, held)).refresh;
    ticks(DAY + SLACK);
    await deployment.mutation(internal.agents.prune, {});
    // The two tokens spent more than sixty days ago are gone; the newer one stays.
    const spent = await deployment.run(async (ctx) => await ctx.db.query("agentSpent").take(10));
    expect(spent).toHaveLength(1);
    expect(spent[0]?.person).toBe("bea");
    // The agent that goes on renewing still does.
    expect((await aRenewal(deployment, often.client, held)).answered).toMatchObject({
      scope: "work",
    });
  });

  it("goes on by itself, a batch at a time, while a batch comes back full", async () => {
    vi.useFakeTimers();
    const deployment = world();
    await deployment.run(async (ctx) => {
      for (let made = 0; made < PRUNE_BATCH * 2 + 5; made++) {
        await ctx.db.insert("agentClients", {
          client: `lrk_old_${made}`,
          name: "old",
          redirects: ["https://a.example/"],
          source: String(made),
        });
      }
    });
    const kept = await anAgent(deployment);
    ticks(UNCLAIMED_LASTS + SLACK);
    await deployment.mutation(internal.agents.prune, {});
    // One batch at once, and the rest by itself.
    expect((await counts(deployment)).clients).toBe(PRUNE_BATCH + 6);
    await deployment.finishAllScheduledFunctions(vi.runAllTimers);
    const left = await deployment.run(async (ctx) => await ctx.db.query("agentClients").take(10));
    expect(left.map((row) => row.client)).toEqual([kept.client]);
  });
});
