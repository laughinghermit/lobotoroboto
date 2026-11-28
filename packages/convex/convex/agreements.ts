// Agreeing to the rules of use (docs/design.md, "Consent"). It is the
// person's own, in the window: no function of the server's side agrees, and so no agent
// can agree for them. The records keep which version they agreed to, and when.

import { ConvexError, v } from "convex/values";
import { agreementOf } from "./agreed";
import {
  personMutationBeforeAgreeing,
  personQueryBeforeAgreeing,
  serverQueryBeforeAgreeing,
} from "./callers";
import { RULES_VERSION } from "./rulesOfUse";

/** What is said where a person agrees to rules other than the ones that stand now. */
export const NOT_THESE =
  "These are not the rules of use as they stand now. Reload the page, read them, and agree to them as they are.";

/** Whether the person has agreed to the rules as they stand, and to which version and when. */
export const mine = personQueryBeforeAgreeing({
  args: {},
  handler: async (ctx) => {
    const row = await agreementOf(ctx, ctx.person.id);
    return {
      version: RULES_VERSION,
      agreed: row?.version === RULES_VERSION,
      agreedTo: row?.version ?? null,
      at: row?.at ?? null,
    };
  },
});

/**
 * The person agrees to the rules, in the window, as the window showed them: the version it
 * sends is the one it was built with. Any other is refused, so nobody agrees to rules they
 * were not shown. Agreeing again to the same version changes nothing.
 */
export const agree = personMutationBeforeAgreeing({
  args: { version: v.string() },
  handler: async (ctx, args) => {
    if (args.version !== RULES_VERSION) throw new ConvexError(NOT_THESE);
    const row = await agreementOf(ctx, ctx.person.id);
    if (row?.version === RULES_VERSION) return null;
    const now = Date.now();
    if (row) await ctx.db.patch(row._id, { version: RULES_VERSION, at: now });
    else
      await ctx.db.insert("agreements", { person: ctx.person.id, version: RULES_VERSION, at: now });
    return null;
  },
});

/**
 * Whether a person has agreed to the rules as they stand, for the server's side: what an
 * action of its own asks before it acts for them (callers.ts), and the door for agents.
 */
export const agreedFor = serverQueryBeforeAgreeing({
  args: { person: v.string() },
  handler: async (ctx, args) => (await agreementOf(ctx, args.person))?.version === RULES_VERSION,
});
