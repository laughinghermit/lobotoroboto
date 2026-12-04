// The form of an agent's sign-in: reading what an agent's program sends, the shape of an
// address, PKCE's arithmetic, making secrets and their fingerprints, and fetching a
// client's own document. What is a rule lives in the records (packages/convex/convex/
// agents.ts): the addresses under app/oauth read, check the form here, ask the records,
// and answer.
//
// Whatever opens the door is made here, handed once to the agent's program, and sent to
// the records only as its fingerprint. It is never logged.

import { createHash, randomBytes } from "node:crypto";
import { lookup } from "node:dns";
import { request as httpsRequest } from "node:https";
import { BlockList, isIP, type LookupFunction } from "node:net";
import type { OAuthMetadata } from "@modelcontextprotocol/server";
import { getPublicOrigin } from "mcp-handler";
import { need } from "./env";

/** The one scope: everything the tools do. The records hold the same (agents.ts). */
export const SCOPE = "work";
/** Where the door is, on the site's own origin. */
export const DOOR_PATH = "/api/mcp";
/** Where the door's metadata is, in the sub-path form RFC 9728 gives first. */
export const RESOURCE_METADATA_PATH = "/.well-known/oauth-protected-resource/api/mcp";

/**
 * The site's own origin, from its configured address (`NEXT_PUBLIC_SITE_URL`, which the
 * rest of the app links with: `http://localhost:3000` on a laptop), and the door's
 * address there. Never from a request's headers: every other host of a deployment, and
 * whatever a proxy passes on, is no issuer and no door (the review of 2026-11-26, L4).
 */
export function site(): { issuer: string; door: string } {
  const issuer = new URL(need("NEXT_PUBLIC_SITE_URL")).origin;
  return { issuer, door: `${issuer}${DOOR_PATH}` };
}

/**
 * The site's origin and door when a request arrived at the site's own address, or null
 * when it came to any other host (a deployment's own address, a branch's, 127.0.0.1 on a
 * laptop): such a request gets no metadata and no token.
 */
export function originsOf(request: Request): { issuer: string; door: string } | null {
  const own = site();
  return getPublicOrigin(request) === own.issuer ? own : null;
}

/** What a request to another host than the site's own gets: nothing at all. */
export function elsewhere(): Response {
  return new Response(null, { status: 404, headers: { "Cache-Control": "no-store" } });
}

/** What the authorization server says of itself (RFC 8414). */
export function authorizationServerMetadata(issuer: string) {
  const metadata: OAuthMetadata & {
    client_id_metadata_document_supported: boolean;
    authorization_response_iss_parameter_supported: boolean;
  } = {
    issuer,
    authorization_endpoint: `${issuer}/oauth/authorize`,
    token_endpoint: `${issuer}/oauth/token`,
    registration_endpoint: `${issuer}/oauth/register`,
    revocation_endpoint: `${issuer}/oauth/revoke`,
    response_types_supported: ["code"],
    grant_types_supported: ["authorization_code", "refresh_token"],
    code_challenge_methods_supported: ["S256"],
    token_endpoint_auth_methods_supported: ["none"],
    revocation_endpoint_auth_methods_supported: ["none"],
    scopes_supported: [SCOPE],
    client_id_metadata_document_supported: true,
    authorization_response_iss_parameter_supported: true,
  };
  return metadata;
}

// ---------------------------------------------------------------------------------------
// Secrets and their fingerprints.

/** A new secret of 256 random bits, with a prefix that says what it is. */
export function secret(prefix: string): string {
  return `${prefix}${randomBytes(32).toString("base64url")}`;
}

/** The fingerprint the records keep: the sha256 of a secret, in hex. */
export function fingerprint(value: string): string {
  return createHash("sha256").update(value).digest("hex");
}

/** An access token's shape, and a refresh token's. Anything else is no token of ours. */
export const ACCESS = /^lra_[A-Za-z0-9_-]{43}$/;
export const REFRESH = /^lrr_[A-Za-z0-9_-]{43}$/;
export const CODE = /^lrc_[A-Za-z0-9_-]{43}$/;

/**
 * The S256 of a PKCE verifier (RFC 7636, section 4.6), or null for a verifier that is not
 * one: 43 to 128 unreserved characters.
 */
export function s256(verifier: string): string | null {
  if (!/^[A-Za-z0-9._~-]{43,128}$/.test(verifier)) return null;
  return createHash("sha256").update(verifier).digest("base64url");
}

// ---------------------------------------------------------------------------------------
// Reading what is sent.

/** The parameters of a request, each given at most once, or null when one is given twice. */
export function once(params: URLSearchParams): Map<string, string> | null {
  const read = new Map<string, string>();
  for (const [name, value] of params) {
    if (read.has(name)) return null;
    read.set(name, value);
  }
  return read;
}

/** The most a form or a registration may be. */
export const MOST_BODY = 16 * 1024;

/** The text of a request's body, or null when it is too long. */
async function bodyOf(request: Request): Promise<string | null> {
  const told = Number(request.headers.get("content-length") ?? "0");
  if (told > MOST_BODY) return null;
  const text = await request.text();
  return text.length > MOST_BODY ? null : text;
}

/** A form (application/x-www-form-urlencoded), each parameter once; or null. */
export async function formOf(request: Request): Promise<Map<string, string> | null> {
  const type = request.headers.get("content-type") ?? "";
  if (!/^application\/x-www-form-urlencoded\b/i.test(type)) return null;
  const text = await bodyOf(request);
  return text === null ? null : once(new URLSearchParams(text));
}

/** A JSON object sent as a body, or null. */
export async function jsonOf(request: Request): Promise<Record<string, unknown> | null> {
  const type = request.headers.get("content-type") ?? "";
  if (!/^application\/json\b/i.test(type)) return null;
  const text = await bodyOf(request);
  if (text === null) return null;
  try {
    const value: unknown = JSON.parse(text);
    return value && typeof value === "object" && !Array.isArray(value)
      ? (value as Record<string, unknown>)
      : null;
  } catch {
    return null;
  }
}

/** What a client sends to register itself (RFC 7591), read for a public client. */
export type Registration =
  | { name: string; redirects: string[] }
  | { error: "invalid_client_metadata" | "invalid_redirect_uri"; description: string };

export function registrationOf(body: Record<string, unknown>): Registration {
  const fault = (description: string): Registration => ({
    error: "invalid_client_metadata",
    description,
  });
  const redirects = body.redirect_uris;
  if (
    !Array.isArray(redirects) ||
    redirects.length === 0 ||
    !redirects.every((each) => typeof each === "string")
  ) {
    return { error: "invalid_redirect_uri", description: "redirect_uris is needed." };
  }
  if (typeof body.client_name !== "string") return fault("client_name is needed.");
  const method = body.token_endpoint_auth_method;
  if (method !== undefined && method !== "none") {
    return fault('Every client is a public one: token_endpoint_auth_method is "none".');
  }
  const grants = body.grant_types;
  if (
    grants !== undefined &&
    (!Array.isArray(grants) ||
      !grants.every((each) => each === "authorization_code" || each === "refresh_token"))
  ) {
    return fault("Only authorization_code and refresh_token are granted.");
  }
  const responses = body.response_types;
  if (
    responses !== undefined &&
    (!Array.isArray(responses) || !responses.every((each) => each === "code"))
  ) {
    return fault('Only the response type "code" is answered.');
  }
  if (body.scope !== undefined && body.scope !== SCOPE) {
    return fault(`The one scope is "${SCOPE}".`);
  }
  return { name: body.client_name, redirects: redirects as string[] };
}

/**
 * The part of a network address that one sender holds: an IPv4 address whole, and the
 * first 64 bits of an IPv6 address, which is what one network is handed (the review of
 * 2026-11-26, M1: a /64 holds 2^64 addresses).
 */
export function senderOf(address: string): string {
  const family = isIP(address);
  if (family === 4) return address;
  if (family !== 6) return "unknown";
  const bare = address.toLowerCase().split("%")[0] ?? "";
  // An IPv4 address written as IPv6 is that IPv4 address.
  const mapped = /^::ffff:(\d+\.\d+\.\d+\.\d+)$/.exec(bare);
  if (mapped?.[1]) return mapped[1];
  const [head = "", tail = ""] = bare.split("::");
  const front = head === "" ? [] : head.split(":");
  const back = bare.includes("::") ? (tail === "" ? [] : tail.split(":")) : [];
  const groups = bare.includes("::")
    ? [...front, ...Array(8 - front.length - back.length).fill("0"), ...back]
    : front;
  return `${groups
    .slice(0, 4)
    .map((group) => Number.parseInt(group || "0", 16).toString(16))
    .join(":")}::/64`;
}

/** Where a request came from, as a fingerprint: what registering is limited by. */
export function sourceOf(request: Request): string {
  // On Vercel the platform writes these; elsewhere they may be anyone's, and all of
  // such a site's registrations then share one limit.
  const address =
    request.headers.get("x-real-ip") ??
    request.headers.get("x-forwarded-for")?.split(",")[0]?.trim() ??
    "unknown";
  return fingerprint(`source:${senderOf(address)}`);
}

// ---------------------------------------------------------------------------------------
// Answers.

/** What every address of the sign-in answers to a program in another site's page. */
export const CORS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Authorization, MCP-Protocol-Version",
  "Access-Control-Max-Age": "86400",
};

/** The answer to a browser that asks first (OPTIONS). */
export function preflight(): Response {
  return new Response(null, { status: 204, headers: CORS });
}

/** A JSON answer that is never kept by anyone on the way. */
export function answer(body: unknown, status = 200, headers: Record<string, string> = {}) {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json",
      "Cache-Control": "no-store",
      Pragma: "no-cache",
      ...CORS,
      ...headers,
    },
  });
}

/** An OAuth refusal, in the RFCs' own shape. */
export function refusal(error: string, description: string, status = 400): Response {
  return answer({ error, error_description: description }, status);
}

/**
 * A fault shown as a page in the person's browser, sent nowhere: what the authorization
 * address answers while the client and where it answers are not proven.
 */
export function faultPage(why: string): Response {
  const text = why.replace(
    /[&<>"']/g,
    (char) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[char] ?? char,
  );
  return new Response(
    `<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Start it again · LobotoRoboto</title><style>${FAULT_STYLE}</style><main><p class="lockup">${LOCKUP_SVG}LobotoRoboto</p><h1>${text}</h1><p>Start it again from your agent.</p></main></html>`,
    {
      status: 400,
      headers: {
        "Content-Type": "text/html; charset=utf-8",
        "Cache-Control": "no-store",
        // Nothing is fetched and nothing runs: the one stylesheet is let in by its own hash.
        "Content-Security-Policy": `default-src 'none'; style-src '${FAULT_STYLE_HASH}'; frame-ancestors 'none'`,
        "X-Frame-Options": "DENY",
      },
    },
  );
}

/**
 * The lockup as the fault page draws it, with nothing fetched: the mark inline (its drawing,
 * app/icon.svg, in the logo's own colours, and their inverse in the dark) beside the name, as the window's bar has them.
 */
const LOCKUP_SVG =
  '<svg width="28" height="28" viewBox="34 34 444 444" aria-hidden="true"><rect class="face" x="60" y="60" width="392" height="392" rx="124" fill="#ffffff" stroke="#0f1524" stroke-width="52"/><circle class="eye" cx="190" cy="236" r="38" fill="#0f1524"/><circle class="eye" cx="322" cy="236" r="38" fill="#0f1524"/><path class="smile" d="M 196 328 Q 256 362 316 328" fill="none" stroke="#0f1524" stroke-width="42" stroke-linecap="round"/></svg>';

/** The fault page's one stylesheet: the window's ground, ink and room, in the system's face. */
const FAULT_STYLE =
  "html{font-size:clamp(100%,1vw,200%)}body{margin:0;background:#f4f6f9;color:#1c222b;font:400 1rem/1.5rem ui-sans-serif,system-ui,sans-serif;-webkit-font-smoothing:antialiased}main{min-height:100dvh;box-sizing:border-box;display:grid;align-content:center;justify-items:start;gap:1rem;padding:0 5rem;max-width:48rem}.lockup{display:flex;align-items:center;gap:.5rem;font-weight:600;letter-spacing:-.02em;margin:0 0 1rem}h1{font-size:1.9375rem;line-height:2.25rem;font-weight:600;letter-spacing:-.02em;margin:0}p{margin:0;color:#4e5661}@media (prefers-color-scheme:dark){body{background:#0b0f14;color:#e9ebef}p{color:#a8aeb8}.face{fill:#0b0f14;stroke:#e9ebef}.eye{fill:#e9ebef}.smile{stroke:#e9ebef}}";
const FAULT_STYLE_HASH = `sha256-${createHash("sha256").update(FAULT_STYLE).digest("base64")}`;

// ---------------------------------------------------------------------------------------
// A client's own document (a Client ID Metadata Document).

/** Whether a client_id names a client by the address of its own document. */
export function namesADocument(client: string): boolean {
  return client.startsWith("https://");
}

/** Addresses a client's document is never fetched from: this computer and every network
 * that is not the public internet. */
const NOT_PUBLIC = (() => {
  const list = new BlockList();
  for (const [net, bits] of [
    ["0.0.0.0", 8],
    ["10.0.0.0", 8],
    ["100.64.0.0", 10],
    ["127.0.0.0", 8],
    ["169.254.0.0", 16],
    ["172.16.0.0", 12],
    ["192.0.0.0", 24],
    ["192.0.2.0", 24],
    ["192.88.99.0", 24],
    ["192.168.0.0", 16],
    ["198.18.0.0", 15],
    ["198.51.100.0", 24],
    ["203.0.113.0", 24],
    ["224.0.0.0", 4],
    ["240.0.0.0", 4],
  ] as const) {
    list.addSubnet(net, bits, "ipv4");
  }
  for (const [net, bits] of [
    ["::", 128],
    ["::1", 128],
    ["64:ff9b::", 96],
    ["64:ff9b:1::", 48],
    ["100::", 64],
    ["2001::", 23],
    ["2001:db8::", 32],
    ["2002::", 16],
    ["fc00::", 7],
    ["fe80::", 10],
    ["ff00::", 8],
  ] as const) {
    list.addSubnet(net, bits, "ipv6");
  }
  return list;
})();

/** Whether an address of the internet is a public one. */
export function isPublicAddress(address: string): boolean {
  const family = isIP(address);
  if (family === 4) return !NOT_PUBLIC.check(address, "ipv4");
  // An IPv4 address written as IPv6 (::ffff:...) is refused whole: Node's list would
  // match every IPv4 address against that range, and a public name never needs one.
  if (family === 6) {
    return !/^::ffff:/i.test(address) && !NOT_PUBLIC.check(address, "ipv6");
  }
  return false;
}

/** What is wrong with the host of a client's document, by its form, or null. */
export function documentHostFault(address: string): string | null {
  let url: URL;
  try {
    url = new URL(address);
  } catch {
    return "The client's address is not an address.";
  }
  if (url.protocol !== "https:") return "The client's address has to be https.";
  if (url.port !== "" && url.port !== "443") return "The client's address names a port.";
  const host = url.hostname.toLowerCase();
  // A bare number, written any way at all (an IPv6 literal, or IPv4 as one number).
  if (host.startsWith("[") || isIP(host) !== 0 || /^[0-9.]+$/.test(host) || /^0x/i.test(host)) {
    return "The client's address is a bare number.";
  }
  if (!host.includes(".") || /(^|\.)(localhost|local|internal|localdomain|home|lan)$/.test(host)) {
    return "The client's address is not on the public internet.";
  }
  return null;
}

/** How long a client's document may take, and the most of it that is read. */
export const DOCUMENT_WAIT = 5_000;
export const MOST_DOCUMENT = 16 * 1024;

/** Resolves a name only to public addresses: the one the document is then fetched from. */
export const publicLookup: LookupFunction = (hostname, options, callback) => {
  lookup(hostname, { ...options, all: true }, (error, addresses) => {
    if (error) return callback(error, "", 4);
    const list = addresses as unknown as { address: string; family: number }[];
    if (list.length === 0 || !list.every((each) => isPublicAddress(each.address))) {
      return callback(
        Object.assign(new Error("The client's address is not on the public internet."), {
          code: "ENOTPUBLIC",
        }),
        "",
        4,
      );
    }
    const first = list[0] as { address: string; family: number };
    if ((options as { all?: boolean }).all) {
      return (callback as unknown as (e: null, a: typeof list) => void)(null, list);
    }
    callback(null, first.address, first.family);
  });
};

/** What a client's document says, or why it could not be read. */
export type Document =
  | { document: { client_id: string; client_name: string; redirect_uris: string[] } }
  | { fault: string };

/** Reads a client's document, as it was fetched: JSON, with the three fields it needs. */
export function documentOf(text: string): Document {
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    return { fault: "The client's document is not JSON." };
  }
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    return { fault: "The client's document is not an object." };
  }
  const read = value as Record<string, unknown>;
  const uris = read.redirect_uris;
  if (
    typeof read.client_id !== "string" ||
    typeof read.client_name !== "string" ||
    !Array.isArray(uris) ||
    !uris.every((each) => typeof each === "string")
  ) {
    return { fault: "The client's document lacks client_id, client_name or redirect_uris." };
  }
  const method = read.token_endpoint_auth_method;
  if (method !== undefined && method !== "none") {
    return { fault: "The client's document is not a public client's." };
  }
  return {
    document: {
      client_id: read.client_id,
      client_name: read.client_name,
      redirect_uris: uris as string[],
    },
  };
}

/**
 * Fetches a client's document from the address that names it. Never from this computer
 * or a private network (the name is resolved, and only a public address is connected
 * to), no redirect followed, a short wait, a small size, JSON only. Never cached: each
 * request to be let in reads it afresh.
 */
export async function fetchDocument(
  address: string,
  // What fetches, and how long it may take: the tests hand in their own.
  using: { request: typeof httpsRequest; wait: number } = {
    request: httpsRequest,
    wait: DOCUMENT_WAIT,
  },
): Promise<Document> {
  const fault = documentHostFault(address);
  if (fault) return { fault };
  return await new Promise<Document>((resolve) => {
    let settled = false;
    // One timer for the whole fetch: a host that sends a byte now and then is cut all the
    // same once the wait is over (the review of 2026-11-26, L5). The socket's own timeout
    // below only notices a host that sends nothing.
    const overall = setTimeout(() => {
      asked.destroy();
      done({ fault: "The client's document took too long." });
    }, using.wait);
    const done = (result: Document) => {
      if (settled) return;
      settled = true;
      clearTimeout(overall);
      resolve(result);
    };
    const asked = using.request(
      address,
      {
        method: "GET",
        headers: { Accept: "application/json", "User-Agent": "LobotoRoboto" },
        lookup: publicLookup,
        timeout: using.wait,
        agent: false,
      },
      (response) => {
        if (response.statusCode !== 200) {
          response.resume();
          return done({ fault: "The client's document could not be read there." });
        }
        const type = String(response.headers["content-type"] ?? "");
        if (!/^application\/([a-z0-9.+-]*\+)?json\b/i.test(type)) {
          response.resume();
          return done({ fault: "The client's document is not JSON." });
        }
        const parts: Buffer[] = [];
        let size = 0;
        response.on("data", (part: Buffer) => {
          size += part.length;
          if (size > MOST_DOCUMENT) {
            response.destroy();
            return done({ fault: "The client's document is too long." });
          }
          parts.push(part);
        });
        response.on("end", () => {
          if (size <= MOST_DOCUMENT) done(documentOf(Buffer.concat(parts).toString("utf8")));
        });
        response.on("error", () => done({ fault: "The client's document could not be read." }));
      },
    );
    asked.on("timeout", () => {
      asked.destroy();
      done({ fault: "The client's document took too long." });
    });
    asked.on("error", () => done({ fault: "The client's document could not be read there." }));
    asked.end();
  });
}
