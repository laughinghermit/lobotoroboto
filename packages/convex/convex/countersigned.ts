// The countersigned report (docs/design.md, "Countersigned report"): on the hosted service, each
// commit's hash is countersigned by a key at Vercel's KMS that only the hosted service can use.
// The server's side lists what waits to be countersigned and writes down what KMS made, once;
// a commit never waits on it. A copy run by its owner has no key, and nothing here is called.

import { ConvexError, v } from "convex/values";
import { serverMutationBeforeAgreeing, serverQueryBeforeAgreeing } from "./callers";

// How far back the server's side looks, newest first: a commit is countersigned soon after it
// is written, so the newest are all that wait.
const LOOKS_BACK = 200;

/** The newest commits with a hash and no countersignature yet, each with its hash. */
export const pending = serverQueryBeforeAgreeing({
  args: { limit: v.optional(v.number()) },
  handler: async (ctx, args) => {
    const newest = await ctx.db.query("commits").order("desc").take(LOOKS_BACK);
    return newest
      .filter((each) => each.hash !== undefined && each.countersigned === undefined)
      .slice(0, Math.max(1, Math.min(args.limit ?? 20, LOOKS_BACK)))
      .map((each) => ({ commit: each._id, hash: each.hash as string }));
  },
});

/** A JWT's payload, read without checking it: the records check only what it says of whom. */
function payloadOf(jwt: string): { sub?: unknown; iat?: unknown } {
  const part = jwt.split(".")[1];
  if (!part || jwt.split(".").length !== 3) throw new ConvexError("That is no JWT.");
  try {
    const plain = atob(part.replace(/-/g, "+").replace(/_/g, "/"));
    return JSON.parse(plain) as { sub?: unknown; iat?: unknown };
  } catch {
    throw new ConvexError("That is no JWT.");
  }
}

/**
 * Writes down a commit's countersignature, once: the JWT must name the commit's own hash as its
 * subject. The public key it was made with is kept by its id, the first time it is seen.
 */
export const write = serverMutationBeforeAgreeing({
  args: {
    commit: v.id("commits"),
    jwt: v.string(),
    key: v.string(),
    fingerprint: v.string(),
    jwk: v.string(),
  },
  handler: async (ctx, args) => {
    const commit = await ctx.db.get(args.commit);
    if (!commit?.hash) throw new ConvexError("That commit has no hash to countersign.");
    if (commit.countersigned !== undefined) return false;
    const said = payloadOf(args.jwt);
    if (said.sub !== commit.hash) {
      throw new ConvexError("That countersignature is of another hash.");
    }
    const at = typeof said.iat === "number" ? said.iat * 1000 : Date.now();
    await ctx.db.patch(commit._id, { countersigned: { jwt: args.jwt, key: args.key, at } });
    const known = await ctx.db
      .query("signingKeys")
      .withIndex("by_key", (q) => q.eq("key", args.key))
      .first();
    if (!known) {
      await ctx.db.insert("signingKeys", {
        key: args.key,
        fingerprint: args.fingerprint,
        jwk: args.jwk,
      });
    }
    return true;
  },
});
