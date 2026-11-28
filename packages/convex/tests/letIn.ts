// An agent let in by a made-up person, as the app's addresses do it, step by step. Every
// value that opens the door is made up here, for the test alone.

import { api } from "../convex/_generated/api";
import { fingerprintOf } from "../convex/agents";
import { asPerson, asServer, type world } from "./world";

type World = ReturnType<typeof world>;

export const ISSUER = "http://localhost:3000";
export const DOOR = `${ISSUER}/api/mcp`;
export const REDIRECT = "http://127.0.0.1:43123/callback";

function base64url(bytes: Uint8Array): string {
  let text = "";
  for (const byte of bytes) text += String.fromCharCode(byte);
  return btoa(text).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

/** A made-up secret of the shape the app makes, with its prefix. */
export function madeUp(prefix: string): string {
  return `${prefix}${base64url(crypto.getRandomValues(new Uint8Array(32)))}`;
}

/** The S256 of a PKCE verifier. */
export async function s256(verifier: string): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(verifier));
  return base64url(new Uint8Array(digest));
}

/** A client that registered itself, answering on the person's computer. */
export async function aClient(deployment: World, redirects = ["http://127.0.0.1/callback"]) {
  const client = madeUp("lrk_").slice(0, 30);
  const made = await asServer(deployment).mutation(api.agents.register, {
    source: "0".repeat(64),
    name: "Claude Code",
    redirects,
    client,
  });
  if (!("client" in made)) throw new Error(`not registered: ${made.description}`);
  return client;
}

/** What the authorization address hands the records, for a request with these values. */
export async function askArgs(
  client: string,
  handle: string,
  verifier: string,
  more: Record<string, unknown> = {},
) {
  return {
    handle,
    client,
    redirect: REDIRECT,
    responseType: "code",
    challenge: await s256(verifier),
    method: "S256",
    state: "a-state",
    resource: DOOR,
    scope: "work",
    door: DOOR,
    issuer: ISSUER,
    ...more,
  };
}

/** A request to be let in, written down: its handle as the window's address holds it. */
export async function anAsk(deployment: World, client: string, verifier: string) {
  const handle = madeUp("");
  const asked = await asServer(deployment).mutation(
    api.agents.ask,
    await askArgs(client, await fingerprintOf(handle), verifier),
  );
  if (!("asked" in asked)) throw new Error(`not asked: ${JSON.stringify(asked)}`);
  return handle;
}

/** The code in the address the browser goes back to after a yes. */
export function codeIn(to: string): string {
  const code = new URL(to).searchParams.get("code");
  if (!code) throw new Error("no code in the address");
  return code;
}

/** A person's yes to a request, and the code it gave. */
export async function aYes(deployment: World, handle: string, person = "ada") {
  const answered = await asPerson(deployment, person).mutation(api.agents.answer, {
    handle,
    allow: true,
  });
  if (answered.over) throw new Error("the request was over");
  return codeIn(answered.to);
}

/** A pair of tokens, made up, with their fingerprints. */
export async function aPair() {
  const access = madeUp("lra_");
  const refresh = madeUp("lrr_");
  return {
    access,
    refresh,
    accessPrint: await fingerprintOf(access),
    refreshPrint: await fingerprintOf(refresh),
  };
}

/** What the token address hands the records to exchange a code. */
export async function exchangeArgs(
  code: string,
  client: string,
  verifier: string,
  pair: { accessPrint: string; refreshPrint: string },
) {
  return {
    code: await fingerprintOf(code),
    client,
    redirect: REDIRECT,
    proof: await s256(verifier),
    resource: DOOR,
    access: pair.accessPrint,
    refresh: pair.refreshPrint,
  };
}

/** An agent let in the whole way, as `person`: what it holds, and its client. */
export async function anAgent(deployment: World, person = "ada") {
  const client = await aClient(deployment);
  const verifier = madeUp("");
  const handle = await anAsk(deployment, client, verifier);
  const code = await aYes(deployment, handle, person);
  const pair = await aPair();
  const issued = await asServer(deployment).mutation(
    api.agents.exchange,
    await exchangeArgs(code, client, verifier, pair),
  );
  if (!("scope" in issued)) throw new Error(`not issued: ${issued.description}`);
  return { client, ...pair };
}

/** Renews a pair: the refresh token shown, and the new pair, or the refusal. */
export async function aRenewal(
  deployment: World,
  client: string,
  refresh: string,
  more: Record<string, unknown> = {},
) {
  const pair = await aPair();
  const answered = await asServer(deployment).mutation(api.agents.renew, {
    refresh: await fingerprintOf(refresh),
    client,
    resource: DOOR,
    access: pair.accessPrint,
    next: pair.refreshPrint,
    ...more,
  });
  return { answered, ...pair };
}

/** Whose agent the door takes an access token for, or null. */
export async function opens(deployment: World, accessPrint: string, resource = DOOR) {
  return await asServer(deployment).mutation(api.agents.door, {
    access: accessPrint,
    resource,
  });
}
