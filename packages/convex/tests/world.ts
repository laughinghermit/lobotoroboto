// A Convex deployment that exists only for a test, with its two kinds of caller.

import betterAuthTest from "@convex-dev/better-auth/test";
import { convexTest } from "convex-test";
import { components } from "../convex/_generated/api";
import { RULES_VERSION } from "../convex/rulesOfUse";
import schema from "../convex/schema";

const modules = import.meta.glob("../convex/**/*.ts");

/** Where Better Auth issues a person's token, in these tests. */
export const PERSONS = "http://127.0.0.1:3211";
/** The name the server's side signs its tokens with, in these tests. */
export const SERVERS = "https://lobotoroboto.invalid/server";

/** A fresh deployment. Every test gets its own, with nothing in it. */
export function world() {
  process.env.CONVEX_SITE_URL = PERSONS;
  process.env.SITE_URL = "http://localhost:3000";
  process.env.SERVER_ISSUER = SERVERS;
  process.env.SERVER_AUDIENCE = "lobotoroboto-convex";
  process.env.SERVER_SUBJECT = "server";
  process.env.SERVER_ALGORITHM = "ES256";
  process.env.SERVER_JWKS = "data:text/plain;charset=utf-8;base64,eyJrZXlzIjpbXX0=";
  // Posting a changed model is turned on in these tests, as it is where the engine runs
  // in the person's own account.
  process.env.HF_CAN_POST = "on";
  const deployment = convexTest(schema, modules);
  betterAuthTest.register(deployment, "betterAuth");
  return deployment;
}

type World = ReturnType<typeof world>;

// Every made-up person of a test has agreed to the rules of use as they stand, as a person
// does in the window before anything else, unless the test is about agreeing: then it
// calls the deployment with `asPersonAlone` and `asServerAlone`, which agree to nothing.
// A person is agreed for once in a deployment, at their first call, and not again: a test
// that deletes their account sees what the deletion left.
const agreedIn = new WeakMap<World, Set<string>>();

async function agreedOnce(deployment: World, person: string): Promise<void> {
  const done = agreedIn.get(deployment) ?? new Set<string>();
  agreedIn.set(deployment, done);
  if (done.has(person)) return;
  done.add(person);
  await deployment.run(async (ctx) => {
    const row = await ctx.db
      .query("agreements")
      .withIndex("by_person", (q) => q.eq("person", person))
      .unique();
    if (!row) await ctx.db.insert("agreements", { person, version: RULES_VERSION, at: Date.now() });
  });
}

/** A caller of the deployment whose every call is made for a person who has agreed. */
function agreeing<Caller extends object>(
  deployment: World,
  caller: Caller,
  whose: (args: unknown) => string | undefined,
): Caller {
  return new Proxy(caller, {
    get(target, key, receiver) {
      const value = Reflect.get(target, key, receiver);
      if (key !== "query" && key !== "mutation" && key !== "action") return value;
      const call = value as (fn: unknown, args?: unknown) => Promise<unknown>;
      return async (fn: unknown, args?: unknown) => {
        const person = whose(args);
        if (person !== undefined) await agreedOnce(deployment, person);
        return await call.call(target, fn, args);
      };
    },
  });
}

// Who a person's caller is, and in which deployment: what answers in their agent need.
const callers = new WeakMap<object, { deployment: World; id: string }>();

/** The deployment and the name of a person's caller, made by `asPerson` or `asPersonAlone`. */
export function whoIs(person: object): { deployment: World; id: string } {
  const found = callers.get(person);
  if (!found) throw new Error("Not a person's caller.");
  return found;
}

/** The deployment as one person, signed in to the window, who has agreed to the rules. */
export function asPerson(deployment: World, id = "ada", name = "Ada") {
  const caller = agreeing(deployment, asPersonAlone(deployment, id, name), () => id);
  callers.set(caller, { deployment, id });
  return caller;
}

/** The deployment as the server's side, for people who have agreed to the rules. */
export function asServer(deployment: World) {
  return agreeing(deployment, asServerAlone(deployment), (args) => {
    const person = (args as { person?: unknown } | undefined)?.person;
    return typeof person === "string" ? person : undefined;
  });
}

/** The deployment as one person, who has agreed to nothing yet. */
export function asPersonAlone(deployment: World, id = "ada", name = "Ada") {
  const caller = deployment.withIdentity({ issuer: PERSONS, subject: id, name });
  callers.set(caller, { deployment, id });
  return caller;
}

/** The deployment as the server's side, agreeing for nobody. */
export function asServerAlone(deployment: World) {
  return deployment.withIdentity({ issuer: SERVERS, subject: "server" });
}

/** The deployment as someone who holds a real token from somewhere else. */
export function asStranger(deployment: World) {
  return deployment.withIdentity({ issuer: "https://elsewhere.invalid", subject: "ada" });
}

/** A person's account with Hugging Face, as Better Auth writes it, with these permissions. */
const signedInIn = new WeakMap<World, Set<string>>();

export async function signedIn(
  deployment: ReturnType<typeof world>,
  person: string,
  scope: string,
) {
  // Once for a person in a deployment: a person holds one account with Hugging Face.
  const done = signedInIn.get(deployment) ?? new Set<string>();
  signedInIn.set(deployment, done);
  if (done.has(person)) return;
  done.add(person);
  await deployment.run(async (ctx) => {
    await ctx.runMutation(components.betterAuth.adapter.create, {
      input: {
        model: "account",
        data: {
          accountId: `hf-${person}`,
          providerId: "huggingface",
          userId: person,
          accessToken: "kept-encrypted",
          scope,
          createdAt: 0,
          updatedAt: 0,
        },
      },
    });
  });
}
