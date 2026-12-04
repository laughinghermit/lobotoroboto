// The hosted service's countersignature of each commit's hash (docs/design.md, "Countersigned
// report"): a JWT whose subject is the hash, made by Vercel's KMS with a key only this
// deployment may use, written down beside the commit. With no issuer set, which is every copy
// run by its owner, nothing here does anything. A commit never waits on it: what fails is
// tried again the next time, and said on the report as not countersigned yet.

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import { signJWT } from "@vercel/kms";
import { after } from "next/server";
import { type AsServer, convexAsServer, onVercel, vercelsToken } from "./as-server";

/** What KMS hands back for one hash. */
export type Signed = { token: string; keyId: string; fingerprint: string };
/** Signs one hash, as KMS does. */
export type Signer = (hash: string) => Promise<Signed>;
/** The public key a key id names, as JSON, or nothing where it is not published. */
export type KeyOf = (keyId: string) => Promise<string | null>;

/** The KMS issuer of the hosted service, or nothing: a copy run by its owner has none. */
export function issuer(): string | null {
  return process.env.KMS_ISSUER?.trim() || null;
}

/** Where an issuer's public keys are published, for anyone. */
export function keysAt(issuerId: string): string {
  return `https://kms.vercel.com/${issuerId}/jwks.json`;
}

/**
 * Countersigns the commits that wait, a few at a time, and says how many it wrote. One that
 * fails is left for the next time; nothing is thrown.
 */
export async function countersignWaiting(
  convex: AsServer,
  sign: Signer,
  keyOf: KeyOf,
): Promise<number> {
  const waiting = (await convex.query(api.countersigned.pending, { limit: 10 })) as {
    commit: Id<"commits">;
    hash: string;
  }[];
  let wrote = 0;
  for (const each of waiting) {
    try {
      const made = await sign(each.hash);
      const jwk = await keyOf(made.keyId);
      if (jwk === null) continue;
      if (
        await convex.mutation(api.countersigned.write, {
          commit: each.commit,
          jwt: made.token,
          key: made.keyId,
          fingerprint: made.fingerprint,
          jwk,
        })
      )
        wrote++;
    } catch (error) {
      console.error("A commit was not countersigned this time", error);
    }
  }
  return wrote;
}

/** KMS's signer for an issuer, with the deployment's own OIDC token taken while it is held. */
export function kmsSigner(issuerId: string, token: string): Signer {
  return async (hash) => {
    const made = await signJWT({ issuerId, claims: { sub: hash }, token });
    return { token: made.token, keyId: made.keyId, fingerprint: made.fingerprint };
  };
}

/** The public key of a key id, read from the issuer's published keys. */
export function publishedKeys(issuerId: string): KeyOf {
  return async (keyId) => {
    const answer = await fetch(keysAt(issuerId), { cache: "no-store" });
    if (!answer.ok) return null;
    const { keys } = (await answer.json()) as { keys?: { kid?: string }[] };
    const key = keys?.find((each) => each.kid === keyId);
    return key ? JSON.stringify(key) : null;
  };
}

/**
 * After the door answered an agent, countersigns what waits, on the hosted service alone: a
 * commit is written by a tool or by the job a tool started, and the agent comes back to the
 * door to follow it, so what one sweep left the next takes. The deployment's token and the
 * records' client are taken while the request is still held; the work runs once it is answered.
 */
export async function countersignAfterAnswering(): Promise<void> {
  const issuerId = issuer();
  if (!issuerId || !onVercel()) return;
  try {
    const token = vercelsToken();
    const convex = await convexAsServer();
    after(async () => {
      await countersignWaiting(convex, kmsSigner(issuerId, token), publishedKeys(issuerId));
    });
  } catch (error) {
    console.error("Countersigning was not started this time", error);
  }
}
