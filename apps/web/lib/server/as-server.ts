// Convex, as the server's side: the doctor's tools and the jobs.
//
// The server's side proves itself to Convex with a short-lived signed token. On a laptop
// it signs that token with a key of its own. On Vercel no key is stored: it shows the
// token Vercel signs for each function, which names this project and its environment,
// and Convex checks it against Vercel's own public keys and expects that name
// (docs/spec.md, "The parts, and why each lives where it does"; packages/convex/convex/callers.ts).
//
// As the server's side, Convex lets a caller ask on an account's behalf and write down
// what a job found. It never lets it approve, check a fact or write a commit.

import { ConvexHttpClient } from "convex/browser";
import { importJWK, type JWK, SignJWT } from "jose";
import { need } from "./env";

// A token lives two minutes: long enough for one call, too short to be worth stealing.
const TOKEN_LASTS = "2m";
// A piece of work can last longer than a token: fetching a model, making a change. So a
// client signs a new token once its last one is a minute old.
const SIGN_AGAIN_AFTER = 60_000;

/** Convex, as the server's side: what a tool or a job may do with it. */
export type AsServer = Pick<ConvexHttpClient, "query" | "mutation" | "action">;

/** Whether the app runs on Vercel, which sets this for every function it runs. */
export function onVercel(): boolean {
  return process.env.VERCEL === "1";
}

/**
 * The token Vercel signs for the function that is running. Vercel hands it to each request
 * in a header, and keeps the request where its own packages look for it. It is read there
 * the way Vercel's own package for it does (`@vercel/oidc`, `getVercelOidcTokenSync`),
 * and without that package: its code does not fit inside a job's own bundle.
 */
export function vercelsToken(): string {
  const kept = (globalThis as Record<symbol, unknown>)[Symbol.for("@vercel/request-context")] as
    | { get?: () => { headers?: Record<string, string | undefined> } | undefined }
    | undefined;
  const token = kept?.get?.()?.headers?.["x-vercel-oidc-token"] ?? process.env.VERCEL_OIDC_TOKEN;
  if (!token) {
    throw new Error("Vercel gave this function no token of its own. Is OIDC on for the project?");
  }
  return token;
}

async function token(): Promise<string> {
  if (onVercel()) return vercelsToken();
  const jwk = JSON.parse(need("SERVER_SIGNING_KEY")) as JWK;
  const key = await importJWK(jwk, "ES256");
  return await new SignJWT({})
    .setProtectedHeader({ alg: "ES256", kid: jwk.kid, typ: "JWT" })
    .setIssuer(need("SERVER_ISSUER"))
    .setAudience(need("SERVER_AUDIENCE"))
    .setSubject("server")
    .setIssuedAt()
    .setExpirationTime(TOKEN_LASTS)
    .sign(key);
}

/**
 * A client for Convex that calls as the server's side. Made fresh for each piece of work,
 * and good for as long as that work lasts. Where the work came through the door, every call
 * names the grant of the agent it came from (`agentGrant`): a person's own agent, or
 * LobotoRoboto's doctor, whose kind the records read from it and hold their rules by
 * (packages/convex/convex/callers.ts).
 */
export async function convexAsServer(through: { agentGrant?: string } = {}): Promise<AsServer> {
  const client = new ConvexHttpClient(need("NEXT_PUBLIC_CONVEX_URL"));
  let signedAt = 0;
  async function signed(): Promise<ConvexHttpClient> {
    if (Date.now() - signedAt > SIGN_AGAIN_AFTER) {
      client.setAuth(await token());
      signedAt = Date.now();
    }
    return client;
  }
  await signed();
  // Each call goes through with a token that is still good. What a call takes and
  // answers is Convex's own to say, so the two are handed on as they are.
  async function call(kind: "query" | "mutation" | "action", asked: unknown[]): Promise<unknown> {
    const convex = await signed();
    const run = convex[kind] as unknown as (...args: unknown[]) => Promise<unknown>;
    const [fn, args, ...rest] = asked;
    const named =
      through.agentGrant === undefined
        ? asked
        : [
            fn,
            { ...((args as object | undefined) ?? {}), agentGrant: through.agentGrant },
            ...rest,
          ];
    return await run.apply(convex, named);
  }
  return {
    query: ((...asked: unknown[]) => call("query", asked)) as unknown as ConvexHttpClient["query"],
    mutation: ((...asked: unknown[]) =>
      call("mutation", asked)) as unknown as ConvexHttpClient["mutation"],
    action: ((...asked: unknown[]) =>
      call("action", asked)) as unknown as ConvexHttpClient["action"],
  };
}
