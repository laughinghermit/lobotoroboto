// The form of an agent's sign-in, and the addresses that read it. The records' rules are
// tested beside the records (packages/convex/tests/agents.test.ts). Every value that
// opens the door is made up here, for the test alone.

import { EventEmitter } from "node:events";
import { getFunctionName } from "convex/server";
import { beforeEach, describe, expect, it, vi } from "vitest";

const calls: { name: string; args: Record<string, unknown> }[] = [];
let answers: Record<string, unknown> = {};

vi.mock("@/lib/server/as-server", () => ({
  convexAsServer: async () => ({
    mutation: async (reference: never, args: Record<string, unknown>) => {
      const name = getFunctionName(reference);
      calls.push({ name, args });
      return answers[name] ?? null;
    },
    query: async () => null,
    action: async () => null,
  }),
}));

vi.mock("@/lib/server/oauth", () => import("./oauth"));
vi.mock("@/lib/server/countersign", () => ({ countersignAfterAnswering: async () => {} }));
vi.mock("@/lib/server/form-state", () => import("./form-state"));
vi.mock("@/lib/server/skills.generated", () => import("./skills.generated"));
vi.mock("@/lib/server/doctor", () => ({ theDoctor: vi.fn() }));
vi.mock("@/lib/server/engine", () => {
  class Fault extends Error {}
  return {
    EngineFailed: Fault,
    EngineRefused: Fault,
    EngineStarting: Fault,
    EngineStopped: Fault,
  };
});

const oauth = await import("./oauth");
const authorizationServer = await import("../../app/.well-known/oauth-authorization-server/route");
const resourceRoot = await import("../../app/.well-known/oauth-protected-resource/route");
const resourceSub = await import("../../app/.well-known/oauth-protected-resource/api/mcp/route");
const authorize = await import("../../app/oauth/authorize/route");
const token = await import("../../app/oauth/token/route");
const register = await import("../../app/oauth/register/route");
const revoke = await import("../../app/oauth/revoke/route");
const door = await import("../../app/api/mcp/route");

const SITE = "https://lobotoroboto.example";

beforeEach(() => {
  calls.length = 0;
  answers = {};
  vi.stubEnv("NEXT_PUBLIC_SITE_URL", `${SITE}/`);
});

function form(path: string, fields: Record<string, string>, headers: Record<string, string> = {}) {
  return new Request(`${SITE}${path}`, {
    method: "POST",
    headers: { "content-type": "application/x-www-form-urlencoded", ...headers },
    body: new URLSearchParams(fields).toString(),
  });
}

describe("the form", () => {
  it("works PKCE's S256 as RFC 7636 does, and refuses a verifier that is not one", () => {
    // The example of RFC 7636, appendix B.
    expect(oauth.s256("dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk")).toBe(
      "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM",
    );
    expect(oauth.s256("short")).toBeNull();
    expect(oauth.s256("a".repeat(129))).toBeNull();
    expect(oauth.s256(`${"a".repeat(43)} `)).toBeNull();
  });

  it("makes secrets of 256 bits, each different, and keeps them as sha256 fingerprints", () => {
    const one = oauth.secret("lra_");
    expect(one).toMatch(oauth.ACCESS);
    expect(oauth.secret("lra_")).not.toBe(one);
    expect(oauth.fingerprint(one)).toMatch(/^[0-9a-f]{64}$/);
    expect(oauth.fingerprint(one)).not.toContain(one.slice(4));
  });

  it("refuses a parameter given twice", () => {
    expect(oauth.once(new URLSearchParams("a=1&b=2"))?.get("b")).toBe("2");
    expect(oauth.once(new URLSearchParams("a=1&a=2"))).toBeNull();
  });

  it("reads a registration of a public client only", () => {
    const good = { client_name: "Claude Code", redirect_uris: ["http://localhost/callback"] };
    expect(oauth.registrationOf(good)).toEqual({
      name: "Claude Code",
      redirects: ["http://localhost/callback"],
    });
    expect(
      oauth.registrationOf({ ...good, token_endpoint_auth_method: "client_secret_basic" }),
    ).toMatchObject({ error: "invalid_client_metadata" });
    expect(oauth.registrationOf({ ...good, grant_types: ["client_credentials"] })).toMatchObject({
      error: "invalid_client_metadata",
    });
    expect(oauth.registrationOf({ ...good, response_types: ["token"] })).toMatchObject({
      error: "invalid_client_metadata",
    });
    expect(oauth.registrationOf({ client_name: "x" })).toMatchObject({
      error: "invalid_redirect_uri",
    });
    expect(oauth.registrationOf({ redirect_uris: ["https://a.example/"] })).toMatchObject({
      error: "invalid_client_metadata",
    });
  });
});

describe("where a client's own document is fetched from", () => {
  it("never this computer, a private network or a bare number", () => {
    for (const bad of [
      "https://localhost/client.json",
      "https://127.0.0.1/client.json",
      "https://2130706433/client.json",
      "https://0x7f000001/client.json",
      "https://[::1]/client.json",
      "https://printer.local/client.json",
      "https://intranet/client.json",
      "https://service.internal/client.json",
      "https://agent.example:8443/client.json",
      "http://agent.example/client.json",
    ]) {
      expect(oauth.documentHostFault(bad), bad).not.toBeNull();
    }
    expect(oauth.documentHostFault("https://claude.ai/oauth/client.json")).toBeNull();
  });

  it("connects only to a public address, whatever a name resolves to", () => {
    for (const bad of [
      "127.0.0.1",
      "10.1.2.3",
      "172.16.0.1",
      "192.168.1.1",
      "169.254.169.254",
      "100.64.0.1",
      "0.0.0.0",
      "::1",
      "::",
      "fe80::1",
      "fd00::1",
      "::ffff:127.0.0.1",
      "::ffff:10.0.0.1",
      "64:ff9b::a00:1",
    ]) {
      expect(oauth.isPublicAddress(bad), bad).toBe(false);
    }
    expect(oauth.isPublicAddress("93.184.215.14")).toBe(true);
    expect(oauth.isPublicAddress("2606:4700::1111")).toBe(true);
  });

  it("refuses a name that resolves to a private address, before it connects", async () => {
    const resolved = await new Promise<string>((resolve) => {
      oauth.publicLookup("localhost", {}, (error) => resolve(error ? "refused" : "connected"));
    });
    expect(resolved).toBe("refused");
  });

  it("reads a document that has what a client is named by, and nothing less", () => {
    const good = {
      client_id: "https://agent.example/client.json",
      client_name: "An agent",
      redirect_uris: ["http://127.0.0.1/callback"],
    };
    expect(oauth.documentOf(JSON.stringify(good))).toEqual({ document: good });
    expect(oauth.documentOf("not json")).toHaveProperty("fault");
    expect(oauth.documentOf("[]")).toHaveProperty("fault");
    expect(oauth.documentOf(JSON.stringify({ ...good, client_name: 1 }))).toHaveProperty("fault");
    expect(
      oauth.documentOf(JSON.stringify({ ...good, token_endpoint_auth_method: "private_key_jwt" })),
    ).toHaveProperty("fault");
  });
});

describe("what the site says of itself", () => {
  it("names one issuer and one door, the same everywhere", async () => {
    const asked = (path: string) => new Request(`${SITE}${path}`);
    const server = await authorizationServer
      .GET(asked("/.well-known/oauth-authorization-server"))
      .json();
    const root = await resourceRoot.GET(asked("/.well-known/oauth-protected-resource")).json();
    const sub = await resourceSub
      .GET(asked("/.well-known/oauth-protected-resource/api/mcp"))
      .json();
    expect(server).toMatchObject({
      issuer: SITE,
      authorization_endpoint: `${SITE}/oauth/authorize`,
      token_endpoint: `${SITE}/oauth/token`,
      registration_endpoint: `${SITE}/oauth/register`,
      revocation_endpoint: `${SITE}/oauth/revoke`,
      response_types_supported: ["code"],
      grant_types_supported: ["authorization_code", "refresh_token"],
      code_challenge_methods_supported: ["S256"],
      token_endpoint_auth_methods_supported: ["none"],
      scopes_supported: ["work"],
      client_id_metadata_document_supported: true,
      authorization_response_iss_parameter_supported: true,
    });
    for (const metadata of [root, sub]) {
      expect(metadata.resource).toBe(`${SITE}/api/mcp`);
      expect(metadata.authorization_servers).toEqual([server.issuer]);
    }
    // The door's address the records are asked with is the same one.
    expect(oauth.originsOf(asked("/oauth/authorize"))).toEqual({
      issuer: SITE,
      door: `${SITE}/api/mcp`,
    });
  });

  it("answers a browser that asks first, for each address an agent's program reads", () => {
    for (const each of [authorizationServer, token, register, revoke, resourceRoot, resourceSub]) {
      const answered = each.OPTIONS();
      expect(answered.headers.get("access-control-allow-origin")).toBe("*");
    }
  });
});

describe("the door", () => {
  const call = (bearer?: string, path = "/api/mcp?x=1") =>
    new Request(`${SITE}${path}`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        accept: "application/json, text/event-stream",
        ...(bearer ? { authorization: `Bearer ${bearer}` } : {}),
      },
      body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "ping" }),
    });

  it("asks for a sign-in, and says where, the way RFC 9728 does", async () => {
    const answered = await door.POST(call());
    expect(answered.status).toBe(401);
    const challenge = answered.headers.get("www-authenticate") ?? "";
    expect(challenge).toMatch(/^Bearer /);
    expect(challenge).toContain(
      `resource_metadata="${SITE}/.well-known/oauth-protected-resource/api/mcp"`,
    );
    expect(challenge).toContain('scope="work"');
    expect(calls).toEqual([]);
  });

  it("asks the records only for a token of its own shape, by its fingerprint", async () => {
    expect((await door.POST(call("lbt_an-old-code-of-before"))).status).toBe(401);
    expect(calls).toEqual([]);
    const access = oauth.secret("lra_");
    expect((await door.POST(call(access))).status).toBe(401);
    expect(calls).toEqual([
      {
        name: "agents:door",
        args: { access: oauth.fingerprint(access), resource: `${SITE}/api/mcp` },
      },
    ]);
    expect(JSON.stringify(calls)).not.toContain(access);
  });

  it("answers every tool call with where to agree, and does nothing, for a person who has not agreed", async () => {
    const access = oauth.secret("lra_");
    const sentence = `Agree to the rules of use in LobotoRoboto's window first: ${SITE}`;
    answers["agents:door"] = {
      person: "ada",
      agent: "g",
      name: "x",
      expiresAt: 4e9,
      agreed: false,
      notAgreed: sentence,
    };
    const { theDoctor } = await import("@/lib/server/doctor");
    const asked = new Request(`${SITE}/api/mcp`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        accept: "application/json, text/event-stream",
        authorization: `Bearer ${access}`,
      },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 2,
        method: "tools/call",
        params: { name: "models", arguments: {} },
      }),
    });
    const answered = await door.POST(asked);
    expect(answered.status).toBe(200);
    const text = await answered.text();
    expect(text).toContain('"isError":true');
    expect(text).toContain(sentence);
    expect(theDoctor).not.toHaveBeenCalled();
  });

  it("never takes a token from the address", async () => {
    const access = oauth.secret("lra_");
    answers["agents:door"] = { person: "ada", agent: "g", name: "x", expiresAt: 4e9 };
    const answered = await door.POST(call(undefined, `/api/mcp?access_token=${access}`));
    expect(answered.status).toBe(401);
    expect(calls).toEqual([]);
  });
});

describe("the authorization address", () => {
  const asking = (params: Record<string, string>, raw = "") =>
    new Request(`${SITE}/oauth/authorize?${new URLSearchParams(params).toString()}${raw}`);
  const good = {
    response_type: "code",
    client_id: "lrk_aaaaaaaaaaaaaaaaaaaaaaaa",
    redirect_uri: "http://127.0.0.1:5555/callback",
    code_challenge: "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM",
    code_challenge_method: "S256",
    state: "s",
    resource: `${SITE}/api/mcp`,
  };

  it("shows a page, sending nothing anywhere, while it cannot tell who asks", async () => {
    for (const [params, raw] of [
      [{ ...good, client_id: "" }, ""],
      [{ ...good, redirect_uri: "" }, ""],
      [good, "&client_id=another"],
      [{ ...good, client_id: "https://localhost/client.json" }, ""],
    ] as const) {
      const answered = await authorize.GET(asking(params, raw));
      expect(answered.status).toBe(400);
      expect(answered.headers.get("location")).toBeNull();
      expect(answered.headers.get("content-type")).toMatch(/^text\/html/);
    }
    expect(calls).toEqual([]);
    answers["agents:ask"] = { page: "LobotoRoboto does not know <this> client." };
    const shown = await authorize.GET(asking(good));
    expect(shown.headers.get("location")).toBeNull();
    expect(await shown.text()).toContain("does not know &lt;this&gt; client.");
  });

  it("hands the records a fingerprint of the page's address, and sends the browser there", async () => {
    answers["agents:ask"] = { asked: true };
    const answered = await authorize.GET(asking(good));
    expect(answered.status).toBe(302);
    const to = answered.headers.get("location") ?? "";
    const handle = to.replace(`${SITE}/connect/`, "");
    expect(handle).toMatch(/^[A-Za-z0-9_-]{43}$/);
    expect(calls[0]?.args).toMatchObject({
      handle: oauth.fingerprint(handle),
      door: `${SITE}/api/mcp`,
      issuer: SITE,
      redirect: good.redirect_uri,
    });
    expect(JSON.stringify(calls)).not.toContain(handle);
  });

  it("sends a fault back to the client once the records say where it answers", async () => {
    answers["agents:ask"] = { back: "http://127.0.0.1:5555/callback?error=invalid_scope" };
    const answered = await authorize.GET(asking(good));
    expect(answered.status).toBe(302);
    expect(answered.headers.get("location")).toBe(
      "http://127.0.0.1:5555/callback?error=invalid_scope",
    );
  });
});

describe("the token address", () => {
  const exchange = {
    grant_type: "authorization_code",
    code: oauth.secret("lrc_"),
    client_id: "lrk_aaaaaaaaaaaaaaaaaaaaaaaa",
    redirect_uri: "http://127.0.0.1:5555/callback",
    code_verifier: "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk",
    resource: `${SITE}/api/mcp`,
  };

  it("gives a pair, never kept on the way, and sends the records fingerprints only", async () => {
    answers["agents:exchange"] = { scope: "work", expiresIn: 3600 };
    const answered = await token.POST(form("/oauth/token", exchange));
    expect(answered.status).toBe(200);
    expect(answered.headers.get("cache-control")).toBe("no-store");
    const pair = await answered.json();
    expect(pair).toMatchObject({ token_type: "Bearer", expires_in: 3600, scope: "work" });
    expect(pair.access_token).toMatch(oauth.ACCESS);
    expect(pair.refresh_token).toMatch(oauth.REFRESH);
    expect(calls[0]?.args).toEqual({
      code: oauth.fingerprint(exchange.code),
      client: exchange.client_id,
      redirect: exchange.redirect_uri,
      proof: "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM",
      resource: exchange.resource,
      access: oauth.fingerprint(pair.access_token),
      refresh: oauth.fingerprint(pair.refresh_token),
    });
    const sent = JSON.stringify(calls);
    for (const each of [
      exchange.code,
      exchange.code_verifier,
      pair.access_token,
      pair.refresh_token,
    ]) {
      expect(sent).not.toContain(each);
    }
  });

  it("answers the records' refusal in RFC 6749's shape", async () => {
    answers["agents:exchange"] = { error: "invalid_grant", description: "The code is not good." };
    const answered = await token.POST(form("/oauth/token", exchange));
    expect(answered.status).toBe(400);
    expect(await answered.json()).toEqual({
      error: "invalid_grant",
      error_description: "The code is not good.",
    });
  });

  it("refuses what is not a public client's form, before it asks the records", async () => {
    const tries: [Request, string][] = [
      [
        form("/oauth/token", { ...exchange, grant_type: "client_credentials" }),
        "unsupported_grant_type",
      ],
      [form("/oauth/token", { ...exchange, client_id: "" }), "invalid_request"],
      [form("/oauth/token", { ...exchange, code_verifier: "short" }), "invalid_grant"],
      [form("/oauth/token", { ...exchange, code: "not-a-code" }), "invalid_grant"],
      [form("/oauth/token", exchange, { authorization: "Basic eDp5" }), "invalid_client"],
      [
        new Request(`${SITE}/oauth/token`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify(exchange),
        }),
        "invalid_request",
      ],
      [
        new Request(`${SITE}/oauth/token`, {
          method: "POST",
          headers: { "content-type": "application/x-www-form-urlencoded" },
          body: `${new URLSearchParams(exchange).toString()}&code=${oauth.secret("lrc_")}`,
        }),
        "invalid_request",
      ],
    ];
    for (const [request, error] of tries) {
      expect((await (await token.POST(request)).json()).error).toBe(error);
    }
    expect(calls).toEqual([]);
  });

  it("renews with a refresh token of its own shape", async () => {
    answers["agents:renew"] = { scope: "work", expiresIn: 3600 };
    const refresh = oauth.secret("lrr_");
    const answered = await token.POST(
      form("/oauth/token", {
        grant_type: "refresh_token",
        refresh_token: refresh,
        client_id: exchange.client_id,
        resource: exchange.resource,
      }),
    );
    expect(answered.status).toBe(200);
    expect(calls[0]?.args.refresh).toBe(oauth.fingerprint(refresh));
  });
});

describe("registering and revoking", () => {
  it("registers a public client with an id and no secret", async () => {
    answers["agents:register"] = { client: "lrk_made", name: "Claude Code" };
    const answered = await register.POST(
      new Request(`${SITE}/oauth/register`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          client_name: "Claude Code",
          redirect_uris: ["http://localhost/callback"],
        }),
      }),
    );
    expect(answered.status).toBe(201);
    const made = await answered.json();
    expect(made).toMatchObject({ client_id: "lrk_made", token_endpoint_auth_method: "none" });
    expect(made).not.toHaveProperty("client_secret");
    expect(calls[0]?.args.source).toMatch(/^[0-9a-f]{64}$/);
  });

  it("revokes by fingerprint, and answers the same for a token it does not know", async () => {
    const access = oauth.secret("lra_");
    expect((await revoke.POST(form("/oauth/revoke", { token: access }))).status).toBe(200);
    expect(calls).toEqual([
      { name: "agents:revoke", args: { token: oauth.fingerprint(access), client: undefined } },
    ]);
    expect((await revoke.POST(form("/oauth/revoke", { token: "whatever" }))).status).toBe(200);
    expect(calls).toHaveLength(1);
  });
});

describe("the page that asks the person", () => {
  it("never stands inside another site's frame: every page of the site says so", async () => {
    const { readFileSync } = await import("node:fs");
    const config = readFileSync(new URL("../../next.config.ts", import.meta.url), "utf8");
    // One rule for every path, /connect/... among them.
    expect(config).toContain('source: "/:path*"');
    expect(config).toContain(`{ key: "Content-Security-Policy", value: "frame-ancestors 'none'" }`);
    expect(config).toContain('{ key: "X-Frame-Options", value: "DENY" }');
  });
});

describe("after the review", () => {
  it("counts an IPv6 sender by its /64, so one network is one source", () => {
    expect(oauth.senderOf("2001:db8:1:2:aaaa::1")).toBe("2001:db8:1:2::/64");
    expect(oauth.senderOf("2001:0db8:0001:0002:ffff:ffff:ffff:ffff")).toBe("2001:db8:1:2::/64");
    expect(oauth.senderOf("2001:db8::5")).toBe("2001:db8:0:0::/64");
    expect(oauth.senderOf("::ffff:203.0.113.9")).toBe("203.0.113.9");
    expect(oauth.senderOf("203.0.113.9")).toBe("203.0.113.9");
    expect(oauth.senderOf("not an address")).toBe("unknown");
    const from = (address: string) =>
      oauth.sourceOf(new Request(`${SITE}/oauth/register`, { headers: { "x-real-ip": address } }));
    // An attacker's whole /64 is one source; the next network is another.
    expect(from("2001:db8:1:2::1")).toBe(from("2001:db8:1:2:ffff:ffff:ffff:fffe"));
    expect(from("2001:db8:1:2::1")).not.toBe(from("2001:db8:1:3::1"));
  });

  it("names the configured address and no other, whatever the request's headers say", async () => {
    vi.stubEnv("NEXT_PUBLIC_SITE_URL", "http://localhost:3000");
    const local = new Request("http://localhost:3000/.well-known/oauth-protected-resource/api/mcp");
    const metadata = await resourceSub.GET(local).json();
    expect(metadata).toMatchObject({
      resource: "http://localhost:3000/api/mcp",
      authorization_servers: ["http://localhost:3000"],
    });
    const server = await authorizationServer
      .GET(new Request("http://localhost:3000/.well-known/oauth-authorization-server"))
      .json();
    expect(server.issuer).toBe("http://localhost:3000");
  });

  it("answers a request to any other host with a 404 and nothing else, at every address", async () => {
    const hosts = [
      "https://lobotoroboto-git-branch.example",
      "http://127.0.0.1:3000",
      "https://evil.example",
    ];
    for (const host of hosts) {
      const tries: Response[] = [
        authorizationServer.GET(new Request(`${host}/.well-known/oauth-authorization-server`)),
        resourceRoot.GET(new Request(`${host}/.well-known/oauth-protected-resource`)),
        resourceSub.GET(new Request(`${host}/.well-known/oauth-protected-resource/api/mcp`)),
        await authorize.GET(new Request(`${host}/oauth/authorize?client_id=x&redirect_uri=y`)),
        await token.POST(
          new Request(`${host}/oauth/token`, {
            method: "POST",
            headers: { "content-type": "application/x-www-form-urlencoded" },
            body: "grant_type=refresh_token",
          }),
        ),
        await register.POST(new Request(`${host}/oauth/register`, { method: "POST" })),
        await revoke.POST(new Request(`${host}/oauth/revoke`, { method: "POST" })),
        await door.POST(
          new Request(`${host}/api/mcp`, {
            method: "POST",
            headers: { authorization: `Bearer ${oauth.secret("lra_")}` },
          }),
        ),
      ];
      for (const answered of tries) {
        expect(answered.status, host).toBe(404);
        expect(answered.headers.get("www-authenticate"), host).toBeNull();
        expect(await answered.text(), host).toBe("");
      }
    }
    // A forwarded header does not make another host the site.
    const forged = new Request("https://evil.example/.well-known/oauth-authorization-server", {
      headers: { "x-forwarded-host": "evil.example", "x-forwarded-proto": "https" },
    });
    expect(authorizationServer.GET(forged).status).toBe(404);
    const posing = new Request(`${SITE}/.well-known/oauth-authorization-server`, {
      headers: { "x-forwarded-host": "evil.example", "x-forwarded-proto": "https" },
    });
    expect(authorizationServer.GET(posing).status).toBe(404);
    expect(calls).toEqual([]);
  });

  it("cuts a host that sends its document a byte at a time, once the whole wait is over", async () => {
    vi.useFakeTimers();
    let destroyed = false;
    // A host that answers 200 with JSON, and then sends one byte every so often, forever.
    const slow = ((_address: string, _options: unknown, respond: (r: EventEmitter) => void) => {
      const asked = Object.assign(new EventEmitter(), {
        end: () => {
          const response = Object.assign(new EventEmitter(), {
            statusCode: 200,
            headers: { "content-type": "application/json" },
            resume: () => undefined,
            destroy: () => undefined,
          });
          respond(response);
          const drip = setInterval(() => response.emit("data", Buffer.from(" ")), 4_900);
          asked.once("destroyed", () => clearInterval(drip));
        },
        destroy: () => {
          destroyed = true;
          asked.emit("destroyed");
        },
      });
      return asked;
    }) as never;
    let result: unknown;
    const fetching = oauth
      .fetchDocument("https://agent.example/client.json", { request: slow, wait: 5_000 })
      .then((value) => {
        result = value;
      });
    await vi.advanceTimersByTimeAsync(4_999);
    expect(result).toBeUndefined();
    await vi.advanceTimersByTimeAsync(1);
    await fetching;
    expect(result).toEqual({ fault: "The client's document took too long." });
    expect(destroyed).toBe(true);
    vi.useRealTimers();
  });
});
