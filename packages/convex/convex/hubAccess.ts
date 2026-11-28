// What a person's own sign-in with Hugging Face may do there, for the records' own rules.
//
// It is read from the permissions Better Auth wrote into the person's account's record
// (auth.ts), and nothing else of that record: never the token, which is handed out by one
// function alone, the server's side's (huggingFace.ts).

import { components } from "./_generated/api";
import type { QueryCtx } from "./_generated/server";
import { scopesOf } from "./place";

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
