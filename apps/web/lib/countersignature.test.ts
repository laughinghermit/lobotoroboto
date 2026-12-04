// A countersignature checked as the reader's browser checks it, with a key made in the test.

import { exportJWK, generateKeyPair, type JWK, SignJWT } from "jose";
import { describe, expect, it } from "vitest";
import { checkCountersignature, publishedAt } from "./countersignature";

const ISSUER = "https://kms.vercel.com/iss_test";
const HASH = "a".repeat(64);

async function aKey(kid: string) {
  const { privateKey, publicKey } = await generateKeyPair("RS256", { extractable: true });
  const jwk: JWK = { ...(await exportJWK(publicKey)), kid, alg: "RS256" };
  const sign = (sub: string, iss = ISSUER) =>
    new SignJWT({})
      .setProtectedHeader({ alg: "RS256", kid })
      .setIssuer(iss)
      .setSubject(sub)
      .setIssuedAt(1_800_000_000)
      .setExpirationTime(1_800_000_300)
      .sign(privateKey);
  return { jwk, sign };
}

describe("a countersignature", () => {
  it("holds under its issuer's published key, long after it expired", async () => {
    const { jwk, sign } = await aKey("k1");
    const checked = await checkCountersignature(await sign(HASH), HASH, null, async (address) => {
      expect(address).toBe(`${ISSUER}/jwks.json`);
      return [jwk];
    });
    expect(checked).toEqual({ holds: true, at: 1_800_000_000_000, issuer: ISSUER, retired: false });
  });

  it("holds under the key the record carries once its issuer retired it", async () => {
    const { jwk, sign } = await aKey("k1");
    const checked = await checkCountersignature(
      await sign(HASH),
      HASH,
      JSON.stringify(jwk),
      async () => [],
    );
    expect(checked).toMatchObject({ holds: true, retired: true });
  });

  it("does not hold for another hash, another issuer, or another key", async () => {
    const { sign } = await aKey("k1");
    const other = await aKey("k1");
    expect(await checkCountersignature(await sign("b".repeat(64)), HASH, null)).toMatchObject({
      holds: false,
      why: "it names another hash",
    });
    expect(
      await checkCountersignature(await sign(HASH, "https://elsewhere.invalid/x"), HASH, null),
    ).toMatchObject({ holds: false });
    expect(
      await checkCountersignature(await sign(HASH), HASH, null, async () => [other.jwk]),
    ).toMatchObject({ holds: false });
    expect(publishedAt("https://kms.vercel.com/x/../y")).toBeNull();
  });
});
