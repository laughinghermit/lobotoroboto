// How the app's own side gets the token it shows the records: on Vercel the one Vercel
// signs for the running function, and never a stored key.

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { convexAsServer, onVercel, vercelsToken } from "./as-server";

// What the client for Convex was asked, as it would send it.
const sent: unknown[][] = [];
vi.mock("convex/browser", () => ({
  ConvexHttpClient: class {
    setAuth() {}
    async query(...args: unknown[]) {
      sent.push(["query", ...args]);
      return null;
    }
    async mutation(...args: unknown[]) {
      sent.push(["mutation", ...args]);
      return null;
    }
    async action(...args: unknown[]) {
      sent.push(["action", ...args]);
      return null;
    }
  },
}));

const CONTEXT = Symbol.for("@vercel/request-context");
const world = globalThis as Record<symbol, unknown>;

afterEach(() => {
  Reflect.deleteProperty(world, CONTEXT);
  Reflect.deleteProperty(process.env, "VERCEL_OIDC_TOKEN");
  Reflect.deleteProperty(process.env, "VERCEL");
});

describe("the token Vercel signs for a function", () => {
  it("is read from the request Vercel keeps for the function that runs", () => {
    world[CONTEXT] = { get: () => ({ headers: { "x-vercel-oidc-token": "of-this-request" } }) };
    process.env.VERCEL_OIDC_TOKEN = "of-the-build";
    expect(vercelsToken()).toBe("of-this-request");
  });

  it("is the one Vercel sets for a build where there is no request", () => {
    process.env.VERCEL_OIDC_TOKEN = "of-the-build";
    expect(vercelsToken()).toBe("of-the-build");
    world[CONTEXT] = { get: () => undefined };
    expect(vercelsToken()).toBe("of-the-build");
  });

  it("is missed in words, and nothing is made up in its place", () => {
    expect(() => vercelsToken()).toThrow("Vercel gave this function no token of its own.");
  });

  it("is used on Vercel only", () => {
    expect(onVercel()).toBe(false);
    process.env.VERCEL = "1";
    expect(onVercel()).toBe(true);
  });
});

describe("a call that came through the door", () => {
  it("names the grant of the agent it came from in every call, and the server's own names none", async () => {
    process.env.VERCEL = "1";
    process.env.VERCEL_OIDC_TOKEN = "of-the-build";
    vi.stubEnv("NEXT_PUBLIC_CONVEX_URL", "https://convex.invalid");
    sent.length = 0;
    const through = await convexAsServer({ agentGrant: "grant-1" });
    await through.query("models:listFor" as never, { person: "ada" } as never);
    await through.mutation("trainings:write" as never, { person: "ada" } as never);
    await through.action("huggingFace:tokenFor" as never, { person: "ada" } as never);
    const own = await convexAsServer();
    await own.query("models:listFor" as never, { person: "ada" } as never);
    expect(sent).toEqual([
      ["query", "models:listFor", { person: "ada", agentGrant: "grant-1" }],
      ["mutation", "trainings:write", { person: "ada", agentGrant: "grant-1" }],
      ["action", "huggingFace:tokenFor", { person: "ada", agentGrant: "grant-1" }],
      ["query", "models:listFor", { person: "ada" }],
    ]);
    vi.unstubAllEnvs();
  });

  it("is how every call of the doctor's tools reaches the records", () => {
    // The tools a caller of the door is handed call the records through one client, made with
    // the grant: none reaches them another way.
    const text = readFileSync(join(import.meta.dirname, "doctor.ts"), "utf8");
    const body = text.slice(text.indexOf("export function theDoctor("));
    expect(body).toContain("const server = () => convexAsServer(through);");
    expect(body.match(/convexAsServer\(/g)).toHaveLength(1);
    expect(body.match(/await server\(\)/g)?.length).toBeGreaterThan(40);
  });
});
