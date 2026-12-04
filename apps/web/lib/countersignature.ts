// A commit's countersignature, checked in the reader's own browser (docs/design.md,
// "Countersigned report"): the JWT names the commit's hash as its subject, and its signature
// holds under a key its issuer publishes at Vercel's KMS, or, where that key was retired since,
// under the key the record carries. The JWT is a statement made at its time: its expiry is not
// what is checked, so the signature is checked alone.

import { compactVerify, decodeJwt, decodeProtectedHeader, importJWK, type JWK } from "jose";

export type Checked =
  | { holds: true; at: number; issuer: string; retired: boolean }
  | { holds: false; why: string };

/** Where KMS publishes an issuer's keys: an issuer of KMS's own, or none. */
export function publishedAt(issuer: string): string | null {
  return /^https:\/\/kms\.vercel\.com\/[A-Za-z0-9_-]+$/.test(issuer) ? `${issuer}/jwks.json` : null;
}

/** The published keys of an issuer, or nothing where they cannot be read. */
export type ReadKeys = (address: string) => Promise<JWK[] | null>;

export const readPublished: ReadKeys = async (address) => {
  try {
    const answer = await fetch(address, { cache: "no-store" });
    if (!answer.ok) return null;
    return ((await answer.json()) as { keys?: JWK[] }).keys ?? null;
  } catch {
    return null;
  }
};

async function signedBy(jwt: string, key: JWK): Promise<boolean> {
  try {
    await compactVerify(jwt, await importJWK(key, key.alg));
    return true;
  } catch {
    return false;
  }
}

/** Whether a countersignature holds for a commit's hash. */
export async function checkCountersignature(
  jwt: string,
  hash: string,
  carried: string | null,
  read: ReadKeys = readPublished,
): Promise<Checked> {
  let said: ReturnType<typeof decodeJwt>;
  try {
    said = decodeJwt(jwt);
  } catch {
    return { holds: false, why: "it is not a JWT" };
  }
  if (said.sub !== hash) return { holds: false, why: "it names another hash" };
  const issuer = typeof said.iss === "string" ? said.iss : "";
  const address = publishedAt(issuer);
  if (!address) return { holds: false, why: "its issuer is not one of Vercel's KMS" };
  const { kid } = decodeProtectedHeader(jwt);
  const at = typeof said.iat === "number" ? said.iat * 1000 : 0;
  const published = await read(address);
  const key = published?.find((each) => each.kid === kid);
  if (key) {
    return (await signedBy(jwt, key))
      ? { holds: true, at, issuer, retired: false }
      : { holds: false, why: "its signature does not hold under its issuer's key" };
  }
  const kept = carried ? (JSON.parse(carried) as JWK) : null;
  if (published && kept && kept.kid === kid && (await signedBy(jwt, kept))) {
    return { holds: true, at, issuer, retired: true };
  }
  return {
    holds: false,
    why: published ? "its key is not among its issuer's" : "its issuer's keys could not be read",
  };
}
