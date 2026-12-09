// Signing in: with Hugging Face, through Better Auth, run inside Convex
// (docs/spec.md, "Consent").
//
// A sign-in says who a person is, and nothing more. It is never a yes by itself: a yes is
// an answer to one request (requests.ts).

import { createClient, type GenericCtx } from "@convex-dev/better-auth";
import { convex } from "@convex-dev/better-auth/plugins";
import { betterAuth } from "better-auth/minimal";
import { components } from "./_generated/api";
import type { DataModel } from "./_generated/dataModel";
import authConfig from "./auth.config";
import { canPost, engineIsAJob, PRIVATE_MODELS, PULL_REQUESTS } from "./place";

export {
  canPost,
  engineIsAJob,
  mayOpenPullRequestsWith,
  PRIVATE_MODELS,
  PULL_REQUESTS,
  scopesOf,
} from "./place";

export const authComponent = createClient<DataModel>(components.betterAuth);

/** Whether the owner's Hugging Face OAuth app has been handed to this deployment. */
export function signInIsSetUp(): boolean {
  return Boolean(process.env.HF_CLIENT_ID && process.env.HF_CLIENT_SECRET);
}

/**
 * Whether a made-up person may sign in with a name and a password, with no Hugging Face.
 *
 * It exists for the tests that drive the whole app on a developer's own computer. It is
 * off unless this deployment is told `TEST_SIGN_IN=on`, and even then it is off at any
 * address but `localhost`. Like every sign-in, it gives no yes.
 */
export function testSignInIsOn(): boolean {
  if (process.env.TEST_SIGN_IN !== "on") return false;
  try {
    return new URL(process.env.SITE_URL ?? "").hostname === "localhost";
  } catch {
    return false;
  }
}

/**
 * What Hugging Face is asked for when a person signs in. On a laptop: their name and
 * picture, and nothing else. Where a changed model can be posted, also to make
 * repositories of the app's own in their account and reach those alone
 * ("contribute-repos", which reaches nothing else of the person's). Where the engine runs
 * as a job, also what reading the person's models takes, and no more: to open the gated
 * models whose makers let the person in ("gated-repos"), and to read their own private
 * models (`PRIVATE_MODELS`); the same "contribute-repos" then keeps a model's working copies
 * in a place of the app's own making. Never to start a job in their account ("jobs", asked
 * until 2026-12-07): the person runs no job, and the hosted service's jobs run in
 * LobotoRoboto's own organization (docs/spec.md, sections 6 and 9). And there too, to open a
 * pull request in the person's name on a model's repository (`PULL_REQUESTS`): Hugging
 * Face's way of sending a change to a repository of someone else's, which it reviews. The
 * person agrees to all of it once, on Hugging Face's own page, and nothing later asks for
 * more. Never to write to or manage the person's other repositories, their email, or
 * anything else: least access is part of what LobotoRoboto promises.
 */
export function askedOfHuggingFace(): string[] {
  return [
    "openid",
    "profile",
    ...(engineIsAJob() ? ["gated-repos", PRIVATE_MODELS, PULL_REQUESTS] : []),
    ...(canPost() ? ["contribute-repos"] : []),
  ];
}

/**
 * The permissions to write into a Hugging Face account's record as a sign-in writes it, or
 * nothing to leave it as it is. Better Auth writes them when an account is made, and never
 * when a person signs in again. But a sign-in hands over a new token, made with what this
 * sign-in asked, and the record has to say what that token may do: no more and no less.
 * So a person who signed in before a permission was added holds it once they sign in again.
 */
export function scopeOnSignIn(
  data: { providerId?: unknown; scope?: unknown },
  path: string | undefined,
): string | undefined {
  if (data.providerId !== "huggingface") return undefined;
  if (path === undefined || !path.startsWith("/callback/")) return undefined;
  if (typeof data.scope === "string" && data.scope !== "") return undefined;
  return askedOfHuggingFace().join(",");
}

/**
 * Whether a Hugging Face account may be made for a person: only when they hold none there
 * yet, or hold this same one (its `accountId`, Hugging Face's `sub`). A person never holds
 * two identities on Hugging Face, so the scope shown, the token used, where GPUs start and
 * where models are posted are always one account's. Any other provider: left as it is.
 */
export async function oneIdentity(
  account: { providerId?: unknown; accountId?: unknown; userId?: unknown },
  held: (person: string) => Promise<{ accountId?: unknown } | null>,
): Promise<boolean> {
  if (account.providerId !== "huggingface") return true;
  if (typeof account.userId !== "string" || typeof account.accountId !== "string") return false;
  const earlier = await held(account.userId);
  return earlier === null || earlier.accountId === account.accountId;
}

/** The Hugging Face account a person holds, as the sign-in's own records have it, or none. */
async function heldOnHuggingFace(
  ctx: GenericCtx<DataModel>,
  person: string,
): Promise<{ accountId?: unknown } | null> {
  return await ctx.runQuery(components.betterAuth.adapter.findOne, {
    model: "account",
    where: [
      { field: "userId", value: person },
      { field: "providerId", value: "huggingface" },
    ],
    select: ["accountId"],
  });
}

export const createAuth = (ctx: GenericCtx<DataModel>) =>
  betterAuth({
    baseURL: process.env.SITE_URL,
    database: authComponent.adapter(ctx),
    account: {
      // Hugging Face's tokens for a person are kept encrypted, never as plain text.
      encryptOAuthTokens: true,
      // Everything is asked at sign-in, so no second Hugging Face account is ever linked to
      // a person, and Hugging Face is not a provider Better Auth trusts to link one by
      // itself. Should one ever come, the hook below still refuses a Hugging Face account
      // for a person who already holds one under another `accountId` (`oneIdentity`): one
      // person, one identity there.
    },
    databaseHooks: {
      account: {
        create: {
          before: async (account, context) => {
            // Refused: Better Auth then writes nothing, and sends the person back to the
            // consent's own error address (`errorCallbackURL`) with "unable_to_link_account".
            if (!(await oneIdentity(account, (person) => heldOnHuggingFace(ctx, person)))) {
              return false;
            }
            const scope = scopeOnSignIn(account, context?.path);
            return scope === undefined ? undefined : { data: { ...account, scope } };
          },
        },
        update: {
          before: async (account, context) => {
            const scope = scopeOnSignIn(account, context?.path);
            return scope === undefined ? undefined : { data: { scope } };
          },
        },
      },
    },
    emailAndPassword: { enabled: testSignInIsOn(), requireEmailVerification: false },
    socialProviders: signInIsSetUp()
      ? {
          huggingface: {
            clientId: process.env.HF_CLIENT_ID ?? "",
            clientSecret: process.env.HF_CLIENT_SECRET ?? "",
            // Hugging Face is asked for what is named above, and nothing else.
            disableDefaultScope: true,
            scope: askedOfHuggingFace(),
            // Better Auth cannot do without an email address, and none is asked for. So
            // each account gets one that is made up and can never receive mail.
            mapProfileToUser: (profile) => ({
              name: profile.preferred_username || profile.name,
              email: profile.email || `${profile.sub}@hugging-face.lobotoroboto.invalid`,
            }),
          },
        }
      : {},
    plugins: [convex({ authConfig })],
  });
