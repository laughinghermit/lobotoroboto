// A person whose account is being deleted. From the yes on, nothing is done for them any
// more: no function of theirs answers them (callers.ts), and nothing new of theirs is
// written, by them or for them, but what is owed back of money they paid (payments.ts). The mark is written where that yes is taken, and taken
// away after the account's last records (removal.ts).

import { ConvexError } from "convex/values";
import type { QueryCtx } from "./_generated/server";
import { BEING_DELETED } from "./words";

/** What a leaving person is told, whatever they ask: the window signs out on it. */
export { BEING_DELETED };

/** Whether a person's account is being deleted, or was. */
export async function isLeaving(ctx: Pick<QueryCtx, "db">, person: string): Promise<boolean> {
  const mark = await ctx.db
    .query("leaving")
    .withIndex("by_person", (q) => q.eq("person", person))
    .first();
  return mark !== null;
}

/** Refuses anything for a person whose account is being deleted. */
export async function refuseLeaving(ctx: Pick<QueryCtx, "db">, person: string): Promise<void> {
  if (await isLeaving(ctx, person)) throw new ConvexError(BEING_DELETED);
}
