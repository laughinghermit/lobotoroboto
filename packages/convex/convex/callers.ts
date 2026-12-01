// Who is calling.
//
// Every function of lobotoroboto that can be reached from outside is built with one of the
// builders in this file, and so says which of the two callers it is for: a person, signed
// in to the window, or the server's side (the doctor's tools and the jobs). A function for
// one refuses the other, and both refuse anyone else.
//
// This is the only file that takes Convex's own open builders. A test fails if another
// file does (tests/rules.test.ts).
//
// Nothing of a person's is done before they have agreed to the rules of use as they stand
// (agreed.ts): every builder here refuses it, a person's by who is calling, the server's
// side's by the person its arguments name. A few functions must work before that, and are
// built with the builders "BeforeAgreeing" on purpose: tests/rules.test.ts names them all.

import type { Auth, GenericActionCtx, GenericDataModel } from "convex/server";
import { makeFunctionReference } from "convex/server";
import { ConvexError } from "convex/values";
import {
  customAction,
  customCtx,
  customMutation,
  customQuery,
} from "convex-helpers/server/customFunctions";
import { action, mutation, query } from "./_generated/server";
import { hasAgreed, notAgreed, refuseUnagreed } from "./agreed";
import { refuseLeaving } from "./leaving";

/** A person, signed in to the window. */
export type Person = {
  /** The account's own name in the records. Every record of a person carries it. */
  id: string;
  name: string | null;
};

/** The caller as a person, or a refusal. */
export async function thePerson(auth: Auth): Promise<Person> {
  const identity = await auth.getUserIdentity();
  if (!identity) throw new ConvexError("Sign in first.");
  // Better Auth, inside this deployment, issues a person's token under the deployment's
  // own address.
  const persons = process.env.CONVEX_SITE_URL;
  if (!persons || identity.issuer !== persons) {
    throw new ConvexError("This is for a person, signed in to the window.");
  }
  return { id: identity.subject, name: identity.name ?? null };
}

/** Passes if the caller is the server's side, and refuses otherwise. */
export async function theServer(auth: Auth): Promise<void> {
  const identity = await auth.getUserIdentity();
  if (!identity) throw new ConvexError("This is for LobotoRoboto's own side.");
  const servers = process.env.SERVER_ISSUER;
  // If the two issuers were ever set to the same address, a person's token would pass
  // for the server's. Then nothing passes.
  if (!servers || servers === process.env.CONVEX_SITE_URL || identity.issuer !== servers) {
    throw new ConvexError("This is for LobotoRoboto's own side.");
  }
  // The token also has to name the one caller this deployment expects. On a laptop that
  // is the app's own name for itself. In the cloud it is the one Vercel project and its
  // environment: every project of a Vercel team holds tokens of the same issuer, and
  // only this one is LobotoRoboto's own side.
  const expected = process.env.SERVER_SUBJECT;
  if (!expected || identity.subject !== expected) {
    throw new ConvexError("This is for LobotoRoboto's own side.");
  }
}

/** The caller as a person who may be answered: signed in, and not leaving. */
async function aPerson(ctx: { auth: Auth } & Parameters<typeof refuseLeaving>[0]) {
  const person = await thePerson(ctx.auth);
  await refuseLeaving(ctx, person.id);
  return person;
}

/**
 * A query for a person, signed in to the window, who has agreed to the rules of use as
 * they stand. Its handler is given `ctx.person`. A person whose account is being deleted
 * is refused: their token may still be good for a while, and nothing of theirs is read for
 * them any more.
 */
export const personQuery = customQuery(
  query,
  customCtx(async (ctx) => {
    const person = await aPerson(ctx);
    await refuseUnagreed(ctx, person.id);
    return { person };
  }),
);

/** A mutation for a person, signed in to the window, and refused the same way. */
export const personMutation = customMutation(
  mutation,
  customCtx(async (ctx) => {
    const person = await aPerson(ctx);
    await refuseUnagreed(ctx, person.id);
    return { person };
  }),
);

/**
 * A query for a person who may not have agreed to the rules yet: for what the window needs
 * before they agree, and for what deleting the account needs, which a person can always do.
 */
export const personQueryBeforeAgreeing = customQuery(
  query,
  customCtx(async (ctx) => ({ person: await aPerson(ctx) })),
);

/** A mutation for a person who may not have agreed to the rules yet: agreeing to them. */
export const personMutationBeforeAgreeing = customMutation(
  mutation,
  customCtx(async (ctx) => ({ person: await aPerson(ctx) })),
);

/**
 * A query for a person signed in to the window, also while their account is being
 * deleted. One function is built with it, and it says only who they are (people.ts,
 * `leaving`): the app asks it to cancel and forget, as that person, what the yes left.
 */
export const anyPersonQuery = customQuery(
  query,
  customCtx(async (ctx) => ({ person: await thePerson(ctx.auth) })),
);

/**
 * A query for anyone, signed in or not. One function is built with it: a change report, read
 * by the token of its link (reports.ts), which only whoever was handed the link holds. It
 * reads nothing else, and answers only what the report may show.
 */
export const anyoneQuery = customQuery(
  query,
  customCtx(async () => ({})),
);

// The server's side acts for an account named in the arguments, as `person`. Its builders
// refuse a person who has not agreed: a function's handler is given the arguments, so the
// check is made around it, before it runs.

type Handled = { handler: (ctx: never, args: never) => unknown };

/** A builder whose functions are refused for a named person who has not agreed. */
function agreedOnly<Builder>(
  builder: Builder,
  check: (ctx: never, person: string) => Promise<void>,
): Builder {
  const build = builder as unknown as (definition: Handled) => unknown;
  return ((definition: Handled) => {
    const handler = definition.handler as (ctx: unknown, args: unknown) => unknown;
    return build({
      ...definition,
      handler: (async (ctx: never, args: never) => {
        const person = (args as { person?: unknown } | undefined)?.person;
        if (typeof person === "string") await check(ctx, person);
        return await handler(ctx, args);
      }) as Handled["handler"],
    });
  }) as unknown as Builder;
}

const serverQueryAny = customQuery(
  query,
  customCtx(async (ctx) => {
    await theServer(ctx.auth);
    return {};
  }),
);

const serverMutationAny = customMutation(
  mutation,
  customCtx(async (ctx) => {
    await theServer(ctx.auth);
    return {};
  }),
);

const serverActionAny = customAction(
  action,
  customCtx(async (ctx) => {
    await theServer(ctx.auth);
    return {};
  }),
);

/** Refuses, where the records are read, a named person who has not agreed. */
// A person whose account is being deleted is told so, rather than to agree.
const byRecords = (async (ctx: Parameters<typeof refuseUnagreed>[0], person: string) => {
  if (await hasAgreed(ctx, person)) return;
  await refuseLeaving(ctx, person);
  throw new ConvexError(notAgreed());
}) as (ctx: never, person: string) => Promise<void>;

// An action reads no records itself: it asks the one query that says (agreements.ts).
const agreedFor = makeFunctionReference<"query", { person: string }, boolean>(
  "agreements:agreedFor",
);

/** Refuses, from an action, a named person who has not agreed. */
const byAsking = (async (ctx: GenericActionCtx<GenericDataModel>, person: string) => {
  if (!(await ctx.runQuery(agreedFor, { person }))) throw new ConvexError(notAgreed());
}) as (ctx: never, person: string) => Promise<void>;

/** A query for the server's side. It acts for an account that is named in the arguments. */
export const serverQuery = agreedOnly(serverQueryAny, byRecords);

/** A mutation for the server's side. It may ask, and write down what a job found. */
export const serverMutation = agreedOnly(serverMutationAny, byRecords);

/**
 * An action for the server's side: work that reaches outside Convex, for an account that
 * is named in the arguments. It reads and writes the records only through the functions
 * above.
 */
export const serverAction = agreedOnly(serverActionAny, byAsking);

/**
 * The server's side, for a named person who may not have agreed to the rules yet: what
 * stops a GPU and cancels its job, cleans up after a deleted account, writes down a
 * payment, and says whether a person has agreed. Money and a deletion never wait on it.
 */
export const serverQueryBeforeAgreeing = serverQueryAny;
export const serverMutationBeforeAgreeing = serverMutationAny;
export const serverActionBeforeAgreeing = serverActionAny;
