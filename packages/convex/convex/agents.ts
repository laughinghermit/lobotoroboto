// Who was let in: the agents a person allowed to work for them, and every rule of how an
// agent's program is let in (docs/spec.md, "Consent").
//
// The app's addresses under /oauth read a request, check its form and ask here; what is a
// rule is decided here and nowhere else. Whatever opens the door (a code, an access token,
// a refresh token) reaches these functions only as its fingerprint, the sha256 of it, and
// is kept only so. One thing is made here: the code of a person's yes, which goes back to
// the agent's program in their browser and is kept as its fingerprint from the start.
//
// Whoever is let in acts as that person's agent: it can start work, read what happened,
// and pass on the person's own yes when they write that they approve (requests.ts). So
// the yes that lets an agent in is the person's alone, in the window (`answer`), and a
// sign of theft (a code or a refresh token used twice) shuts that agent out at once.
//
// A refusal that shuts an agent out is answered as data, never thrown: a mutation that
// throws keeps none of its writes, and the shut-out has to be kept.

import { ConvexError, v } from "convex/values";
import { internal } from "./_generated/api";
import type { Doc, Id } from "./_generated/dataModel";
import { internalMutation, type MutationCtx, type QueryCtx } from "./_generated/server";
import { hasAgreed, notAgreed } from "./agreed";
import { personMutation, personQuery, serverMutation } from "./callers";
import { isLeaving } from "./leaving";
import { isHosted } from "./place";
import { isPlain, plainLine, SHA256 } from "./words";

/** The one scope: everything the tools do. */
export const SCOPE = "work";

const SECOND = 1000;
const MINUTE = 60 * SECOND;
const HOUR = 60 * MINUTE;
const DAY = 24 * HOUR;

/** How long a request to be let in waits for the person's answer. */
export const ASK_LASTS = 10 * MINUTE;
/** How long the code of a yes may be exchanged, once. */
export const CODE_LASTS = MINUTE;
/** How long an access token opens the door. */
export const ACCESS_LASTS = HOUR;
/** An agent that renews nothing for this long has to sign in again. */
export const IDLE_FOR = 60 * DAY;
/**
 * How long after a renewal the token it replaced may be shown once more: long enough for
 * an answer that was lost on the way, short enough that a thief who copied the token is
 * caught at once rather than let in (the review of 2026-11-26, L3).
 */
export const GRACE = 10 * SECOND;
/** A registered client that no person let in is swept after this. */
export const UNCLAIMED_LASTS = DAY;
/** How often the door notes that an agent was used. */
export const NOTE_USE_EVERY = 10 * MINUTE;

/** The longest name an agent's program may give itself. */
export const MOST_NAME = 100;
/** The longest address of a client or of where it answers. */
export const MOST_ADDRESS = 512;
/** How many addresses one client may answer at. */
export const MOST_REDIRECTS = 5;
/** How many clients may register from one network address in a day. */
export const MOST_FROM_ONE_SOURCE = 20;
/**
 * How many clients that nobody let in are kept from the last day, in all. A new one past
 * this takes the place of the oldest.
 */
export const MOST_UNCLAIMED = 1000;
/** How many agents one person may have let in at once. */
export const MOST_AGENTS = 50;
/** The longest `state` a client may hand over. */
export const MOST_STATE = 512;
/** How many old rows of each kind one batch of the daily pruning takes away. */
export const PRUNE_BATCH = 200;

const LOOPBACK = new Set(["localhost", "127.0.0.1", "[::1]"]);
const S256 = /^[A-Za-z0-9_-]{43}$/;

/** What an OAuth address answers when it refuses: an error code of the RFCs, and why. */
type Refused = { error: string; description: string };

function refused(error: string, description: string): Refused {
  return { error, description };
}

function hex(bytes: Uint8Array): string {
  return Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
}

function base64url(bytes: Uint8Array): string {
  let text = "";
  for (const byte of bytes) text += String.fromCharCode(byte);
  return btoa(text).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

/** The fingerprint under which a secret is kept: its sha256, in hex. */
export async function fingerprintOf(secret: string): Promise<string> {
  return hex(
    new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(secret))),
  );
}

// ---------------------------------------------------------------------------------------
// Addresses: where a client answers, and what a client is named by.

/** What is wrong with an address a client answers at, or null when it may be one. */
export function redirectFault(address: string): string | null {
  if (address.length === 0 || address.length > MOST_ADDRESS) {
    return `An address has to be 1 to ${MOST_ADDRESS} characters long.`;
  }
  if (!isPlain(address) || /\s/.test(address)) return "An address has to be plain text.";
  if (address.includes("#")) return "An address may not have a fragment.";
  let url: URL;
  try {
    url = new URL(address);
  } catch {
    return "That is not an address.";
  }
  if (url.username !== "" || url.password !== "" || /^[a-z]+:\/\/[^/]*@/i.test(address)) {
    return "An address may not carry a user's name or password.";
  }
  if (url.protocol === "https:") return null;
  if (url.protocol === "http:" && LOOPBACK.has(url.hostname)) return null;
  return "An address has to be https, or http on this computer (localhost, 127.0.0.1 or [::1]).";
}

/** Whether an address is a program on the person's own computer. */
export function isLoopback(address: string): boolean {
  try {
    const url = new URL(address);
    return url.protocol === "http:" && LOOPBACK.has(url.hostname);
  } catch {
    return false;
  }
}

/**
 * Whether the address a client asked to answer at is one of its own. A program on the
 * person's computer may name whatever port it then listens on (RFC 8252, section 7.3):
 * the same host as written, the same path and query, any port. Every other address has
 * to be the very same text.
 */
export function redirectMatches(asked: string, registered: string): boolean {
  if (redirectFault(asked) !== null || redirectFault(registered) !== null) return false;
  if (isLoopback(registered)) {
    if (!isLoopback(asked)) return false;
    const one = new URL(asked);
    const other = new URL(registered);
    return (
      one.hostname === other.hostname &&
      one.pathname === other.pathname &&
      one.search === other.search
    );
  }
  return asked === registered;
}

/**
 * What is wrong with an address that names a client by its own document (a Client ID
 * Metadata Document), or null: https, with a path, no fragment, no user, no dot segments.
 */
export function documentAddressFault(address: string): string | null {
  if (address.length > MOST_ADDRESS || !isPlain(address) || /\s/.test(address)) {
    return "The client's address is not one LobotoRoboto reads.";
  }
  let url: URL;
  try {
    url = new URL(address);
  } catch {
    return "The client's address is not an address.";
  }
  if (
    url.protocol !== "https:" ||
    address.includes("#") ||
    url.username !== "" ||
    url.password !== "" ||
    /^[a-z]+:\/\/[^/]*@/i.test(address) ||
    url.pathname === "/" ||
    url.pathname === "" ||
    /(^|\/)\.{1,2}(\/|$)/.test(url.pathname) ||
    url.href !== address
  ) {
    return "The client's address has to be https, with a path, and nothing else in it.";
  }
  return null;
}

/** The host a person is told an agent answers at, or null for their own computer. */
function answersAt(redirect: string): string | null {
  return isLoopback(redirect) ? null : new URL(redirect).host;
}

/** Where the browser goes back to: the client's address with what the RFCs ask. */
function back(redirect: string, put: Record<string, string | undefined>): string {
  const url = new URL(redirect);
  for (const [name, value] of Object.entries(put)) {
    if (value !== undefined) url.searchParams.set(name, value);
  }
  return url.href;
}

// ---------------------------------------------------------------------------------------
// Registering (RFC 7591). Open to anyone, so it is limited.

/** A client registers itself: an agent's program that does not name itself by a document. */
export const register = serverMutation({
  args: {
    // The fingerprint of the network address it came from, as the app read it.
    source: v.string(),
    name: v.string(),
    redirects: v.array(v.string()),
    // A made-up id, from the app's random source. It is no secret.
    client: v.string(),
  },
  handler: async (ctx, args): Promise<Refused | { client: string; name: string }> => {
    const now = Date.now();
    if (!/^lrk_[A-Za-z0-9_-]{22,64}$/.test(args.client)) {
      throw new ConvexError("The app made no proper id for the client.");
    }
    let name: string;
    try {
      name = plainLine(args.name, MOST_NAME, "The client's name");
    } catch (error) {
      return refused("invalid_client_metadata", messageOf(error));
    }
    if (args.redirects.length === 0 || args.redirects.length > MOST_REDIRECTS) {
      return refused(
        "invalid_redirect_uri",
        `A client answers at 1 to ${MOST_REDIRECTS} addresses.`,
      );
    }
    for (const address of args.redirects) {
      const fault = redirectFault(address);
      if (fault) return refused("invalid_redirect_uri", fault);
    }
    const fromThere = await ctx.db
      .query("agentClients")
      .withIndex("by_source", (q) => q.eq("source", args.source).gt("_creationTime", now - DAY))
      .take(MOST_FROM_ONE_SOURCE);
    if (fromThere.length >= MOST_FROM_ONE_SOURCE) {
      return refused("too_many", "Too many clients registered from here today. Try tomorrow.");
    }
    const unclaimed = await ctx.db
      .query("agentClients")
      .withIndex("by_claimed", (q) => q.eq("letIn", undefined).gt("_creationTime", now - DAY))
      .take(MOST_UNCLAIMED);
    // When the day's room is full, the oldest client nobody let in makes room: so that
    // whoever fills it cannot shut registering for everyone else (the review, M1).
    const oldest = unclaimed[0];
    if (unclaimed.length >= MOST_UNCLAIMED && oldest) await ctx.db.delete(oldest._id);
    if (await clientRow(ctx, args.client)) throw new ConvexError("That id is taken.");
    await ctx.db.insert("agentClients", {
      client: args.client,
      name,
      redirects: [...new Set(args.redirects)],
      source: args.source,
    });
    return { client: args.client, name };
  },
});

function messageOf(error: unknown): string {
  return error instanceof ConvexError && typeof error.data === "string"
    ? error.data
    : "That is not taken.";
}

/** A client's row, by the id it was given. */
async function clientRow(
  ctx: Pick<QueryCtx, "db">,
  client: string,
): Promise<Doc<"agentClients"> | null> {
  return await ctx.db
    .query("agentClients")
    .withIndex("by_client", (q) => q.eq("client", client))
    .unique();
}

/** A registered client, unless it is one nobody let in that is older than a day. */
async function liveClient(ctx: Pick<QueryCtx, "db">, client: string, now: number) {
  const row = await clientRow(ctx, client);
  if (!row) return null;
  if (row.letIn === undefined && row._creationTime < now - UNCLAIMED_LASTS) return null;
  return row;
}

// ---------------------------------------------------------------------------------------
// A request to be let in, made when an agent's program sends a browser here.

/** A client's own document, as the app fetched it from the address that names it. */
const documentArgs = v.object({
  client_id: v.string(),
  client_name: v.string(),
  redirect_uris: v.array(v.string()),
});

/**
 * Writes down a request to be let in, once the client and where it answers are proven.
 * Until they are, a fault is for a page and goes nowhere (`{ page }`). After that a fault
 * goes back to the client (`{ back }`), as RFC 6749 section 4.1.2.1 says.
 */
export const ask = serverMutation({
  args: {
    // The fingerprint of the request's own address in the window. The app made it.
    handle: v.string(),
    client: v.string(),
    // Given when the client is named by its own document, which the app fetched.
    document: v.optional(documentArgs),
    redirect: v.string(),
    responseType: v.optional(v.string()),
    challenge: v.optional(v.string()),
    method: v.optional(v.string()),
    state: v.optional(v.string()),
    resource: v.optional(v.string()),
    scope: v.optional(v.string()),
    // The door's own address and the issuer's, as the app is reached now.
    door: v.string(),
    issuer: v.string(),
  },
  handler: async (ctx, args): Promise<{ page: string } | { back: string } | { asked: true }> => {
    const now = Date.now();
    if (!SHA256.test(args.handle)) throw new ConvexError("The app made no proper handle.");
    // Who asks, and where it answers: until both are proven, nothing is sent anywhere.
    let name: string;
    if (args.document) {
      const fault = documentAddressFault(args.client);
      if (fault) return { page: fault };
      if (args.document.client_id !== args.client) {
        return { page: "The client's document names another client." };
      }
      try {
        name = plainLine(args.document.client_name, MOST_NAME, "The client's name");
      } catch (error) {
        return { page: messageOf(error) };
      }
      const redirects = args.document.redirect_uris;
      if (redirects.length === 0 || redirects.length > MOST_REDIRECTS) {
        return { page: "The client's document names no proper addresses to answer at." };
      }
      if (redirects.some((each) => redirectFault(each) !== null)) {
        return { page: "The client's document names an address LobotoRoboto does not answer." };
      }
      if (!redirects.some((each) => redirectMatches(args.redirect, each))) {
        return { page: "The client does not answer at the address it gave." };
      }
    } else {
      const row = await liveClient(ctx, args.client, now);
      if (!row) return { page: "LobotoRoboto does not know this client." };
      if (!row.redirects.some((each) => redirectMatches(args.redirect, each))) {
        return { page: "The client does not answer at the address it gave." };
      }
      name = row.name;
    }
    if (args.state !== undefined && (args.state.length > MOST_STATE || !isPlain(args.state))) {
      return { page: "The request's state is not one LobotoRoboto hands back." };
    }
    // From here a fault goes back to the client, with its state and who answered.
    const fault = (error: string, description: string) => ({
      back: back(args.redirect, {
        error,
        error_description: description,
        state: args.state,
        iss: args.issuer,
      }),
    });
    if (args.responseType !== "code") {
      return fault("unsupported_response_type", "Only response_type=code is answered.");
    }
    if (args.method !== "S256" || args.challenge === undefined || !S256.test(args.challenge)) {
      return fault("invalid_request", "PKCE with S256 is needed: a code_challenge of 43 letters.");
    }
    if (args.resource === undefined || args.resource !== args.door) {
      return fault("invalid_target", `The resource has to be ${args.door}.`);
    }
    if (args.scope !== undefined && !onlyWork(args.scope)) {
      return fault("invalid_scope", `The one scope is "${SCOPE}".`);
    }
    if (await askRow(ctx, args.handle)) throw new ConvexError("That handle is taken.");
    await ctx.db.insert("agentAsks", {
      handle: args.handle,
      client: args.client,
      name,
      redirect: args.redirect,
      challenge: args.challenge,
      state: args.state,
      resource: args.resource,
      issuer: args.issuer,
      expires: now + ASK_LASTS,
    });
    return { asked: true };
  },
});

function onlyWork(scope: string): boolean {
  const asked = scope.split(" ").filter((each) => each !== "");
  return asked.every((each) => each === SCOPE);
}

async function askRow(ctx: Pick<QueryCtx, "db">, handle: string) {
  return await ctx.db
    .query("agentAsks")
    .withIndex("by_handle", (q) => q.eq("handle", handle))
    .unique();
}

// ---------------------------------------------------------------------------------------
// The person's answer, in the window.

/** What the window shows of a request to be let in: who asks, and where it answers. */
export const asking = personQuery({
  args: { handle: v.string() },
  handler: async (ctx, args) => {
    if (args.handle.length > 100) return { over: true as const };
    const row = await askRow(ctx, await fingerprintOf(args.handle));
    if (!row || row.answered !== undefined || row.expires <= Date.now()) {
      return { over: true as const };
    }
    return {
      over: false as const,
      name: row.name,
      // For a client named by its own document, the host of that document's address.
      from: row.client.startsWith("https://") ? new URL(row.client).host : null,
      answersAt: answersAt(row.redirect),
    };
  },
});

/**
 * The person's answer to a request to be let in: theirs alone, in the window. On yes a
 * code good for one minute and one use, bound to the client, where it answers, its PKCE
 * challenge and the door. Either way the address the browser goes back to.
 */
export const answer = personMutation({
  args: { handle: v.string(), allow: v.boolean() },
  handler: async (ctx, args): Promise<{ over: true } | { over: false; to: string }> => {
    const now = Date.now();
    if (args.handle.length > 100) return { over: true };
    const row = await askRow(ctx, await fingerprintOf(args.handle));
    if (!row || row.answered !== undefined || row.expires <= now) return { over: true };
    // A client named by its own document has no row here. A registered one has to be.
    const byDocument = row.client.startsWith("https://");
    const registered = byDocument ? null : await liveClient(ctx, row.client, now);
    if (!byDocument && !registered) return { over: true };
    await ctx.db.patch(row._id, { answered: now });
    if (!args.allow) {
      return {
        over: false,
        to: back(row.redirect, { error: "access_denied", state: row.state, iss: row.issuer }),
      };
    }
    const mine = await liveAgents(ctx, ctx.person.id, now);
    if (mine.length >= MOST_AGENTS) {
      throw new ConvexError(`You let in ${MOST_AGENTS} agents already. Remove one first.`);
    }
    const code = `lrc_${base64url(crypto.getRandomValues(new Uint8Array(32)))}`;
    await ctx.db.insert("agentCodes", {
      hash: await fingerprintOf(code),
      person: ctx.person.id,
      client: row.client,
      name: row.name,
      redirect: row.redirect,
      challenge: row.challenge,
      resource: row.resource,
      expires: now + CODE_LASTS,
    });
    if (registered && registered.letIn === undefined) {
      await ctx.db.patch(registered._id, { letIn: now });
    }
    return {
      over: false,
      to: back(row.redirect, { code, state: row.state, iss: row.issuer }),
    };
  },
});

// ---------------------------------------------------------------------------------------
// The token address: a code for the first pair, and a refresh token for each next one.

type Issued = { scope: string; expiresIn: number };

/**
 * Exchanges the code of a person's yes for the first pair. The code's fingerprint, the
 * client, where it answers, the proof of its PKCE verifier and the door all have to fit.
 * A code that is shown a second time shuts out what its first use let in.
 */
export const exchange = serverMutation({
  args: {
    code: v.string(),
    client: v.string(),
    redirect: v.string(),
    // The S256 of the PKCE verifier, as the app worked it out.
    proof: v.string(),
    resource: v.optional(v.string()),
    // The fingerprints of the pair the app made, given only if this fits.
    access: v.string(),
    refresh: v.string(),
  },
  handler: async (ctx, args): Promise<Refused | Issued> => {
    const now = Date.now();
    const code = await ctx.db
      .query("agentCodes")
      .withIndex("by_hash", (q) => q.eq("hash", args.code))
      .unique();
    if (!SHA256.test(args.access) || !SHA256.test(args.refresh)) {
      throw new ConvexError("The app gave no proper fingerprints.");
    }
    const bad = refused("invalid_grant", "The code is not good.");
    if (!code) return bad;
    if (code.usedAt !== undefined) {
      // A second use: whatever the first use let in was copied, or is about to be.
      if (code.grant) await endAgent(ctx, code.grant, now, "Its sign-in code was used twice.");
      return bad;
    }
    // Any use spends it: a code that did not fit is not tried again.
    await ctx.db.patch(code._id, { usedAt: now });
    if (
      code.expires <= now ||
      code.client !== args.client ||
      code.redirect !== args.redirect ||
      code.challenge !== args.proof ||
      args.resource !== code.resource ||
      (await isLeaving(ctx, code.person))
    ) {
      return bad;
    }
    const grant = await ctx.db.insert("agentGrants", {
      person: code.person,
      client: code.client,
      name: code.name,
      resource: code.resource,
      letInAt: now,
      renewedAt: now,
      access: args.access,
      accessUntil: now + ACCESS_LASTS,
      refresh: args.refresh,
    });
    await ctx.db.patch(code._id, { grant });
    return { scope: SCOPE, expiresIn: ACCESS_LASTS / SECOND };
  },
});

/**
 * Renews a pair with its refresh token, which is good once: each use gives a new pair
 * and ends the old. One that is shown a second time shuts that agent out, but for one
 * allowance: within a minute of a renewal, the token it replaced may be shown once more,
 * and is answered with a pair of its own (the agent lost the answer). The pair given at
 * that renewal is then ended, and showing it later shuts the agent out.
 */
export const renew = serverMutation({
  args: {
    refresh: v.string(),
    client: v.string(),
    resource: v.optional(v.string()),
    scope: v.optional(v.string()),
    access: v.string(),
    next: v.string(),
  },
  handler: async (ctx, args): Promise<Refused | Issued> => {
    const now = Date.now();
    const bad = refused("invalid_grant", "The refresh token is not good.");
    if (!SHA256.test(args.access) || !SHA256.test(args.next)) {
      throw new ConvexError("The app gave no proper fingerprints.");
    }
    const current = await ctx.db
      .query("agentGrants")
      .withIndex("by_refresh", (q) => q.eq("refresh", args.refresh))
      .unique();
    if (current) {
      // The doctor's grant has no refresh token, and is never renewed.
      if (current.removedAt !== undefined || current.kind === "doctor") return bad;
      if (current.client !== args.client) {
        // Another program holds this agent's token: it was copied.
        await endAgent(ctx, current._id, now, "Its refresh token was shown by another client.");
        return bad;
      }
      if (args.resource !== undefined && args.resource !== current.resource) {
        return refused("invalid_target", "The resource is not the one this agent was let in for.");
      }
      if (args.scope !== undefined && !onlyWork(args.scope)) {
        return refused("invalid_scope", `The one scope is "${SCOPE}".`);
      }
      if (current.renewedAt + IDLE_FOR <= now) {
        await endAgent(ctx, current._id, now, "It renewed nothing for sixty days.");
        return bad;
      }
      if (await isLeaving(ctx, current.person)) return bad;
      await spend(ctx, current, args.refresh, now);
      await ctx.db.patch(current._id, {
        access: args.access,
        accessUntil: now + ACCESS_LASTS,
        refresh: args.next,
        renewedAt: now,
        replaced: args.refresh,
        replacedAt: now,
        shownAgain: false,
      });
      return { scope: SCOPE, expiresIn: ACCESS_LASTS / SECOND };
    }
    const spent = await ctx.db
      .query("agentSpent")
      .withIndex("by_hash", (q) => q.eq("hash", args.refresh))
      .first();
    if (!spent) return bad;
    const grant = await ctx.db.get(spent.grant);
    if (!grant || grant.removedAt !== undefined || grant.refresh === undefined) return bad;
    const allowed =
      grant.replaced === args.refresh &&
      grant.replacedAt !== undefined &&
      now - grant.replacedAt < GRACE &&
      grant.shownAgain === false &&
      grant.client === args.client &&
      (args.resource === undefined || args.resource === grant.resource) &&
      !(await isLeaving(ctx, grant.person));
    if (!allowed) {
      await endAgent(ctx, grant._id, now, "Its refresh token was used twice.");
      return bad;
    }
    // The pair given at that renewal is ended: one live pair for one agent, always.
    if (grant.refresh !== undefined) await spend(ctx, grant, grant.refresh, now);
    await ctx.db.patch(grant._id, {
      access: args.access,
      accessUntil: now + ACCESS_LASTS,
      refresh: args.next,
      renewedAt: now,
      shownAgain: true,
    });
    return { scope: SCOPE, expiresIn: ACCESS_LASTS / SECOND };
  },
});

/** Keeps a refresh token's fingerprint once it opens nothing, so a second use is known. */
async function spend(ctx: MutationCtx, grant: Doc<"agentGrants">, hash: string, now: number) {
  await ctx.db.insert("agentSpent", { hash, grant: grant._id, person: grant.person, at: now });
}

/** Shuts an agent out: everything it holds opens nothing from now on. */
async function endAgent(ctx: MutationCtx, grant: Id<"agentGrants">, now: number, why: string) {
  const row = await ctx.db.get(grant);
  if (row && row.removedAt === undefined) await ctx.db.patch(grant, { removedAt: now, why });
}

/** Revokes a token (RFC 7009): the agent that holds it is shut out. Answers nothing. */
export const revoke = serverMutation({
  args: { token: v.string(), client: v.optional(v.string()) },
  handler: async (ctx, args) => {
    const now = Date.now();
    const grant =
      (await ctx.db
        .query("agentGrants")
        .withIndex("by_access", (q) => q.eq("access", args.token))
        .unique()) ??
      (await ctx.db
        .query("agentGrants")
        .withIndex("by_refresh", (q) => q.eq("refresh", args.token))
        .unique());
    if (grant && (args.client === undefined || args.client === grant.client)) {
      await endAgent(ctx, grant._id, now, "Its program revoked it.");
    }
    return null;
  },
});

// ---------------------------------------------------------------------------------------
// LobotoRoboto's own doctor, on the hosted service (docs/spec.md, sections 1, 6 and 15).

/** How long the doctor's access token opens the door. */
export const DOCTOR_LASTS = 10 * MINUTE;
/** The name the doctor's grant is kept under, as a log reads it. */
export const DOCTOR_NAME = "LobotoRoboto's doctor";
/** The client the doctor's grant is kept under: the app itself, which let it in. */
const DOCTOR_CLIENT = "lobotoroboto-doctor";
/** What is said where the doctor is let in off the hosted service. */
export const DOCTOR_ONLY_HOSTED = "LobotoRoboto's doctor works only on the hosted service.";

/**
 * Lets LobotoRoboto's doctor in, for one change on one model of a person's: the app made the
 * access token (`secret("lra_")`) and gives only its fingerprint. It opens the door for ten
 * minutes, for that model alone, and is never renewed: there is no refresh token. What the
 * doctor may not do (give the yes, give the verdicts, touch another model, anything the
 * hosted service refuses) is refused by every function of the records, by the grant's kind
 * (callers.ts, `doorChecked`). Only on the hosted service; never for a person who is leaving.
 */
export const doctorGrant = serverMutation({
  args: {
    person: v.string(),
    model: v.id("models"),
    // The fingerprint of the access token the app made, and the door's own address.
    access: v.string(),
    resource: v.string(),
  },
  handler: async (ctx, args) => {
    if (!isHosted()) throw new ConvexError(DOCTOR_ONLY_HOSTED);
    if (!SHA256.test(args.access)) throw new ConvexError("The app gave no proper fingerprint.");
    if (await isLeaving(ctx, args.person)) throw new ConvexError("This account is being deleted.");
    const model = await ctx.db.get(args.model);
    if (!model || model.person !== args.person || model.going !== undefined) {
      throw new ConvexError("That model is not the person's.");
    }
    const now = Date.now();
    await ctx.db.insert("agentGrants", {
      person: args.person,
      client: DOCTOR_CLIENT,
      name: DOCTOR_NAME,
      resource: args.resource,
      letInAt: now,
      renewedAt: now,
      access: args.access,
      accessUntil: now + DOCTOR_LASTS,
      kind: "doctor",
      model: model._id,
    });
    return { expiresIn: DOCTOR_LASTS / SECOND };
  },
});

// ---------------------------------------------------------------------------------------
// The door.

/**
 * Whose agent holds this access token, by its fingerprint: the person and who was let in,
 * if it is within its hour, was not removed, and was issued for this door. Nobody's
 * otherwise. It notes that the agent was used, at most once every ten minutes.
 */
export const door = serverMutation({
  args: { access: v.string(), resource: v.string() },
  handler: async (ctx, args) => {
    const now = Date.now();
    const grant = await ctx.db
      .query("agentGrants")
      .withIndex("by_access", (q) => q.eq("access", args.access))
      .unique();
    if (
      !grant ||
      grant.removedAt !== undefined ||
      grant.accessUntil <= now ||
      grant.resource !== args.resource ||
      (await isLeaving(ctx, grant.person))
    ) {
      return null;
    }
    if (grant.usedAt === undefined || now - grant.usedAt >= NOTE_USE_EVERY) {
      await ctx.db.patch(grant._id, { usedAt: now });
    }
    return {
      person: grant.person,
      agent: grant._id as string,
      name: grant.name,
      // Whose agent it is: the person's own, or LobotoRoboto's doctor, for the one model of
      // the change it was let in for (`doctorGrant`).
      kind: grant.kind ?? ("agent" as const),
      model: grant.model ?? null,
      expiresAt: Math.floor(grant.accessUntil / SECOND),
      // Whether the person has agreed to the rules of use as they stand. Until they have,
      // the door answers every tool call with the sentence that says where to agree.
      agreed: await hasAgreed(ctx, grant.person),
      notAgreed: notAgreed(),
    };
  },
});

// ---------------------------------------------------------------------------------------
// What the person sees and does.

/**
 * The agents a person let in that still open the door. The doctor's grants are not among
 * them: the app let the doctor in, for one change, and the person neither sees nor removes it.
 */
async function liveAgents(ctx: Pick<QueryCtx, "db">, person: string, now: number) {
  const rows = await ctx.db
    .query("agentGrants")
    .withIndex("by_kind_person", (q) => q.eq("kind", undefined).eq("person", person))
    .order("desc")
    .take(500);
  return rows.filter((row) => row.removedAt === undefined && row.renewedAt + IDLE_FOR > now);
}

/** The agents a person let in, newest first: the name, when, and when last used. */
export const mine = personQuery({
  args: {},
  handler: async (ctx) => {
    const rows = await liveAgents(ctx, ctx.person.id, Date.now());
    return rows.map((row) => ({
      id: row._id,
      name: row.name,
      letInAt: row.letInAt,
      usedAt: row.usedAt ?? null,
    }));
  },
});

/** Removes an agent the person let in: everything it holds opens nothing from now on. */
export const remove = personMutation({
  args: { agent: v.id("agentGrants") },
  handler: async (ctx, args) => {
    const row = await ctx.db.get(args.agent);
    if (!row || row.person !== ctx.person.id) throw new ConvexError("That agent is not here.");
    await endAgent(ctx, row._id, Date.now(), "The person removed it.");
    return null;
  },
});

/** Shuts out every agent of a person's, where their account is deleted (removal.ts). */
export async function endAgentsOf(ctx: MutationCtx, person: string, most: number) {
  const now = Date.now();
  const rows = await ctx.db
    .query("agentGrants")
    .withIndex("by_person", (q) => q.eq("person", person))
    .take(most);
  for (const row of rows) {
    if (row.removedAt === undefined) {
      await ctx.db.patch(row._id, { removedAt: now, why: "The account was deleted." });
    }
  }
}

/** How many agents a person has let in that still open the door (yes.ts). */
export async function agentsOf(ctx: Pick<QueryCtx, "db">, person: string): Promise<number> {
  return (await liveAgents(ctx, person, Date.now())).length;
}

// ---------------------------------------------------------------------------------------
// Pruning, once a day (crons.ts).

/**
 * Takes away the rows of who was let in that open nothing any more, a batch of each kind
 * at a time: clients nobody let in within a day of registering, requests and codes that
 * ran out more than a day ago (a code used or not), the fingerprints of refresh tokens
 * spent longer ago than an idle agent lives, and the doctor's grants a day after they ended. Every function that reads a row of
 * these refuses it by itself once it is that old, so taking it away changes no answer.
 * Where a batch came back full, it goes on by itself at once; otherwise it waits for the
 * next day. It is scheduled from crons.ts, and by itself, and from nowhere else.
 */
export const prune = internalMutation({
  args: {},
  returns: v.null(),
  handler: async (ctx): Promise<null> => {
    const now = Date.now();
    const kinds = [
      await ctx.db
        .query("agentClients")
        .withIndex("by_claimed", (q) =>
          q.eq("letIn", undefined).lt("_creationTime", now - UNCLAIMED_LASTS),
        )
        .take(PRUNE_BATCH),
      await ctx.db
        .query("agentAsks")
        .withIndex("by_expires", (q) => q.lt("expires", now - DAY))
        .take(PRUNE_BATCH),
      await ctx.db
        .query("agentCodes")
        .withIndex("by_expires", (q) => q.lt("expires", now - DAY))
        .take(PRUNE_BATCH),
      await ctx.db
        .query("agentSpent")
        .withIndex("by_at", (q) => q.lt("at", now - IDLE_FOR))
        .take(PRUNE_BATCH),
      // The doctor's grants, a day after their ten minutes: each opens nothing once they end.
      await ctx.db
        .query("agentGrants")
        .withIndex("by_kind_until", (q) => q.eq("kind", "doctor").lt("accessUntil", now - DAY))
        .take(PRUNE_BATCH),
    ];
    for (const rows of kinds) for (const row of rows) await ctx.db.delete(row._id);
    if (kinds.some((rows) => rows.length === PRUNE_BATCH)) {
      await ctx.scheduler.runAfter(0, internal.agents.prune, {});
    }
    return null;
  },
});
