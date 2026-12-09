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

import type {
  Auth,
  GenericActionCtx,
  GenericDatabaseReader,
  GenericDataModel,
} from "convex/server";
import { makeFunctionReference } from "convex/server";
import { ConvexError, v } from "convex/values";
import {
  customAction,
  customCtx,
  customMutation,
  customQuery,
} from "convex-helpers/server/customFunctions";
import type { DataModel } from "./_generated/dataModel";
import { action, mutation, query } from "./_generated/server";
import { hasAgreed, notAgreed, refuseUnagreed } from "./agreed";
import { type Door, grantOf } from "./doors";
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

// A call of the server's side that came through the door names the grant of the agent it
// came from (`agentGrant`): a person's own agent, or LobotoRoboto's doctor (agents.ts,
// `doctorGrant`). The records read its kind from the grant itself, never from the caller.
// A call without one is the server's own: a job, a workflow, the window's payment.

/** What is said where the grant a call came through the door with opens nothing any more. */
export const DOOR_SHUT =
  "This agent's sign-in opens nothing any more. Sign in again, or, for LobotoRoboto's doctor, ask the app for a new token.";
/** What is said where an agent acts for another person than the one who let it in. */
export const NOT_THEIR_AGENT = "This agent works for another person.";
/** What is said where LobotoRoboto's doctor asks for what is not its to do. */
export const NOT_FOR_THE_DOCTOR =
  "LobotoRoboto's doctor does not do this. It places the request, examines the model, and writes the plan, its tests and its recipe; the yes is the person's payment in the window, and the verdicts are a judge's apart.";
/** What is said where LobotoRoboto's doctor names a model other than its change's. */
export const ANOTHER_MODEL =
  "LobotoRoboto's doctor works on the one model of the change it was let in for, and on no other.";

const DOOR_ARGS = { agentGrant: v.optional(v.string()) };

/** The grant a call names, or nothing for the server's own call, or a refusal. */
async function doorIn(ctx: Parameters<typeof grantOf>[0], grant: string | undefined) {
  if (grant === undefined) return null;
  const door = await grantOf(ctx, grant);
  if (!door) throw new ConvexError(DOOR_SHUT);
  return door;
}

// An action reads no records itself: it asks the one query that says (doors.ts).
const grantFor = makeFunctionReference<"query", { grant: string }, Door | null>("doors:grantFor");

// The arguments that name a model, or a record of one model's, by the table they name.
const OF_A_MODEL = {
  model: "models",
  training: "trainings",
  method: "methods",
  request: "requests",
  commit: "commits",
  plan: "plans",
  checkup: "checkups",
} as const;

/** What names no model: a function that reads only the person's own, or narrows to the grant's. */
export const NAMES_NO_MODEL = "names no model";

/**
 * Which argument of a function opened to the doctor names the model it works on: an id of the
 * model or of one model's record (`OF_A_MODEL`), or `repo`, the model's name. Or
 * `NAMES_NO_MODEL`, for a function that names none: it reads what is the person's own, or
 * narrows what it reads to the grant's model itself (`doctorsModel`).
 */
export type NamesTheModel = keyof typeof OF_A_MODEL | "repo" | typeof NAMES_NO_MODEL;

const NAMERS: readonly NamesTheModel[] = [
  ...Object.keys(OF_A_MODEL),
  "repo",
  NAMES_NO_MODEL,
] as NamesTheModel[];

// The functions that LobotoRoboto's doctor may reach (`forTheDoctor`), each with the argument
// that names its model. Every other refuses it.
const opened = new WeakMap<object, NamesTheModel>();

/** What is said where a function is opened to the doctor without saying what names its model. */
export const UNDECLARED =
  "A function opened to LobotoRoboto's doctor says which of its arguments names the model.";

/**
 * Opens one function of the server's side to LobotoRoboto's doctor, for the model of its
 * change alone: `export const name = forTheDoctor(serverQuery({ ... }), "model")`, where the
 * second argument is the one that names the model (`NamesTheModel`). A call whose named
 * argument is missing, names no record or names another model is refused. Every other
 * function refuses the doctor: what it may do is named, one function at a time, and
 * tests/rules.test.ts lists them all.
 */
export function forTheDoctor<Registered extends object>(
  registered: Registered,
  names: NamesTheModel,
): Registered {
  if (!NAMERS.includes(names)) throw new Error(UNDECLARED);
  opened.set(registered, names);
  return registered;
}

/**
 * The model of the doctor's change where a call came through the door with its grant, for a
 * function that names no model and narrows what it reads to it; `undefined` for any other
 * caller, whose reading is not narrowed.
 */
export function doctorsModel(ctx: { door?: Door | null }): string | null | undefined {
  const door = ctx.door ?? null;
  return door?.kind === "doctor" ? door.model : undefined;
}

/**
 * Refuses LobotoRoboto's doctor a call that names another model than its change's. The
 * argument the function declared (`forTheDoctor`) must be there and name a record of the
 * grant's model, or the model by its name; any other argument that names a model's record must
 * too. A grant for no model opens nothing.
 */
async function refuseAnotherModel(
  ctx: { db?: GenericDatabaseReader<DataModel> },
  door: Door,
  args: Record<string, unknown>,
  names: NamesTheModel,
): Promise<void> {
  if (door.model === null) throw new ConvexError(ANOTHER_MODEL);
  if (names !== NAMES_NO_MODEL && typeof args[names] !== "string") {
    throw new ConvexError(ANOTHER_MODEL);
  }
  const named = Object.keys(OF_A_MODEL).filter((key) => typeof args[key] === "string");
  const db = ctx.db;
  if (!db) {
    // An action reads no records: it may name no model at all.
    if (names !== NAMES_NO_MODEL || named.length > 0 || typeof args.repo === "string") {
      throw new ConvexError(ANOTHER_MODEL);
    }
    return;
  }
  for (const key of named) {
    const table = OF_A_MODEL[key as keyof typeof OF_A_MODEL];
    const id = db.normalizeId(table, args[key] as string);
    const row = id ? await db.get(id) : null;
    // A name that is no record's is refused: nothing the doctor names is left unchecked.
    if (!row) throw new ConvexError(ANOTHER_MODEL);
    const model = table === "models" ? row._id : (row as { model?: unknown }).model;
    if (model !== door.model) throw new ConvexError(ANOTHER_MODEL);
  }
  if (typeof args.repo === "string") {
    const id = db.normalizeId("models", door.model);
    const model = id ? await db.get(id) : null;
    if (!model || args.repo.trim() !== (model.name ?? model.repo)) {
      throw new ConvexError(ANOTHER_MODEL);
    }
  }
}

/**
 * A builder whose functions hold the door's rules: an agent acts only for the person who let
 * it in, and LobotoRoboto's doctor only where a function was opened to it (`forTheDoctor`),
 * and there only on the model of its change.
 */
function doorChecked<Builder>(builder: Builder): Builder {
  const build = builder as unknown as (definition: Handled) => unknown;
  return ((definition: Handled) => {
    const handler = definition.handler as (ctx: unknown, args: unknown) => unknown;
    // The function as registered, which `forTheDoctor` marks once it is made.
    let registered: object | undefined;
    const made = build({
      ...definition,
      handler: (async (ctx: never, args: never) => {
        const door = (ctx as { door?: Door | null }).door ?? null;
        if (door) {
          const given = (args ?? {}) as Record<string, unknown>;
          if (typeof given.person === "string" && given.person !== door.person) {
            throw new ConvexError(NOT_THEIR_AGENT);
          }
          if (door.kind === "doctor") {
            const names = registered === undefined ? undefined : opened.get(registered);
            if (names === undefined) throw new ConvexError(NOT_FOR_THE_DOCTOR);
            await refuseAnotherModel(
              ctx as { db?: GenericDatabaseReader<DataModel> },
              door,
              given,
              names,
            );
          }
        }
        return await handler(ctx, args);
      }) as Handled["handler"],
    });
    registered = made as object;
    return made;
  }) as unknown as Builder;
}

const serverQueryAny = doorChecked(
  customQuery(query, {
    args: DOOR_ARGS,
    input: async (ctx, args) => {
      await theServer(ctx.auth);
      return { ctx: { door: await doorIn(ctx, args.agentGrant) }, args: {} };
    },
  }),
);

const serverMutationAny = doorChecked(
  customMutation(mutation, {
    args: DOOR_ARGS,
    input: async (ctx, args) => {
      await theServer(ctx.auth);
      return { ctx: { door: await doorIn(ctx, args.agentGrant) }, args: {} };
    },
  }),
);

const serverActionAny = doorChecked(
  customAction(action, {
    args: DOOR_ARGS,
    input: async (ctx, args) => {
      await theServer(ctx.auth);
      if (args.agentGrant === undefined) return { ctx: { door: null as Door | null }, args: {} };
      const door = await ctx.runQuery(grantFor, { grant: args.agentGrant });
      if (!door) throw new ConvexError(DOOR_SHUT);
      return { ctx: { door: door as Door | null }, args: {} };
    },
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
