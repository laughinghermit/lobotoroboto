// What a person's own sign-in with Hugging Face may read there, for the window.
//
// It is read from the permissions Better Auth wrote into the person's account's record
// (auth.ts), and nothing else of that record: never the token, which is handed out by one
// function alone, the server's side's (huggingFace.ts).

import { components } from "./_generated/api";
import type { QueryCtx } from "./_generated/server";
import { personQuery } from "./callers";
import { mayReadWith, scopesOf } from "./place";

/** The permissions a person's Hugging Face account's record names: never its token. */
export async function scopesFor(ctx: QueryCtx, person: string): Promise<string[]> {
  const account: { scope?: unknown } | null = await ctx.runQuery(
    components.betterAuth.adapter.findOne,
    {
      model: "account",
      where: [
        { field: "userId", value: person },
        { field: "providerId", value: "huggingface" },
      ],
      select: ["scope"],
    },
  );
  return scopesOf(account?.scope);
}

/**
 * What the person's own sign-in with Hugging Face may read there, for the window: gated
 * models whose makers let them in, and their own private models. It is read from the
 * permissions Better Auth wrote into their account's record, and never from the token,
 * which is not read here at all. Where the engine is a computer's own, neither: models
 * are public only there.
 */
export const mayRead = personQuery({
  args: {},
  handler: async (ctx): Promise<{ gated: boolean; private: boolean }> =>
    mayReadWith(await scopesFor(ctx, ctx.person.id)),
});
