// A person's own sign-in with Hugging Face, for the server's side to act with.
//
// The engine runs in the person's own account on Hugging Face (docs/spec.md, "The parts, and why each lives where it does"). So the app starts it and reaches it as that person: with the token their sign-in
// gave. Better Auth keeps that token, encrypted, and renews it where Hugging Face lets
// it. Here it is handed to the server's side, for one piece of work. It goes to nobody
// else: never to a window, and never to an agent.

import { ConvexError, v } from "convex/values";
import { createAuth } from "./auth";
import { forTheDoctor, NAMES_NO_MODEL, serverActionBeforeAgreeing } from "./callers";

/** What a person is told when their sign-in can no longer be acted with. */
export const SIGN_IN_AGAIN =
  "Your sign-in with Hugging Face has run out. Sign in again in the window, then ask again.";

// A token that ends this soon is not handed out: the work it is for would outlive it.
const TOO_SOON = 60 * 1000;

/** A person's token for Hugging Face, still good, and when it ends. */
export const tokenFor = forTheDoctor(
  serverActionBeforeAgreeing({
    args: { person: v.string() },
    handler: async (ctx, args): Promise<{ token: string; until: number | null }> => {
      const auth = createAuth(ctx);
      const kept = await (await auth.$context).internalAdapter.findAccounts(args.person);
      const account = kept.find((each) => each.providerId === "huggingface");
      // Whoever signed in another way, as the made-up persons of the tests do, has none.
      if (!account) throw new ConvexError(SIGN_IN_AGAIN);
      let found: { accessToken?: string; accessTokenExpiresAt?: Date | string | null };
      try {
        // With no browser's request behind this call, Better Auth takes the person named.
        // It renews a token that has run out, where Hugging Face gave it the means.
        found = await auth.api.getAccessToken({
          body: { accountId: account.id, userId: args.person },
        });
      } catch {
        throw new ConvexError(SIGN_IN_AGAIN);
      }
      const until = found.accessTokenExpiresAt
        ? new Date(found.accessTokenExpiresAt).getTime()
        : null;
      if (!found.accessToken || (until !== null && until - Date.now() < TOO_SOON)) {
        throw new ConvexError(SIGN_IN_AGAIN);
      }
      return { token: found.accessToken, until };
    },
  }),
  NAMES_NO_MODEL,
);
