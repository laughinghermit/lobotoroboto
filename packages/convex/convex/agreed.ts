// Whether a person has agreed to the rules of use as they stand (rulesOfUse.ts). Until they
// have, nothing else of theirs is done: every function of a person's, and every function of
// the server's side that names a person, is refused in one sentence that says where to
// agree (callers.ts). The few that must work before it are built on purpose with the
// builders that let them through, and tests/rules.test.ts holds that list.
//
// The check is one read of one row, by an index, on every call it guards.

import { ConvexError } from "convex/values";
import type { Id } from "./_generated/dataModel";
import type { QueryCtx } from "./_generated/server";
import { RULES_VERSION } from "./rulesOfUse";

/** What a person, or their agent, is told before the person has agreed. */
export function notAgreed(): string {
  const site = process.env.SITE_URL;
  return site
    ? `Agree to the rules of use in LobotoRoboto's window first: ${site}`
    : "Agree to the rules of use in LobotoRoboto's window first.";
}

/** The row that says which version a person agreed to, and when, or none. */
export async function agreementOf(ctx: Pick<QueryCtx, "db">, person: string) {
  return await ctx.db
    .query("agreements")
    .withIndex("by_person", (q) => q.eq("person", person))
    .unique();
}

/** Whether a person has agreed to the rules as they stand now. */
export async function hasAgreed(ctx: Pick<QueryCtx, "db">, person: string): Promise<boolean> {
  return (await agreementOf(ctx, person))?.version === RULES_VERSION;
}

/** Refuses anything for a person who has not agreed to the rules as they stand now. */
export async function refuseUnagreed(ctx: Pick<QueryCtx, "db">, person: string): Promise<void> {
  if (!(await hasAgreed(ctx, person))) throw new ConvexError(notAgreed());
}

/**
 * Lets through, before a person has agreed, what deleting their account needs: a person can
 * always delete it. Anything else of a request's is refused as everything else is.
 */
export async function refuseUnlessDeleting(
  ctx: Pick<QueryCtx, "db">,
  person: string,
  request: Id<"requests">,
): Promise<void> {
  const asked = await ctx.db.get(request);
  if (asked?.person === person && asked.action === "delete_account") return;
  await refuseUnagreed(ctx, person);
}
