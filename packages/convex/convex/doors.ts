// The grant a call came through the door with: whose agent, of which kind, and for which
// model where it is LobotoRoboto's doctor (agents.ts, `doctorGrant`). Kept apart from
// agents.ts, so that callers.ts can read it without bringing the builders' users along.

import { v } from "convex/values";
import { internalQuery, type QueryCtx } from "./_generated/server";

/** A call that came through the door, as the records read its grant. */
export type Door = {
  grant: string;
  person: string;
  /** A person's own agent, or LobotoRoboto's doctor. */
  kind: "agent" | "doctor";
  /** The model of the doctor's change. Nothing for a person's own agent. */
  model: string | null;
};

/**
 * The grant a call came through the door with, for the builders of callers.ts: whose it is,
 * its kind, and the model of the doctor's change. Nothing where it opens nothing any more:
 * removed, or the doctor's, past its ten minutes.
 */
export async function grantOf(ctx: Pick<QueryCtx, "db">, id: string): Promise<Door | null> {
  const normal = ctx.db.normalizeId("agentGrants", id);
  const grant = normal ? await ctx.db.get(normal) : null;
  if (!grant || grant.removedAt !== undefined) return null;
  if (grant.kind === "doctor" && grant.accessUntil <= Date.now()) return null;
  return {
    grant: grant._id as string,
    person: grant.person,
    kind: grant.kind ?? ("agent" as const),
    model: (grant.model as string | undefined) ?? null,
  };
}

/** The same, for an action, which reads no records itself (callers.ts). */
export const grantFor = internalQuery({
  args: { grant: v.string() },
  handler: async (ctx, args) => await grantOf(ctx, args.grant),
});
