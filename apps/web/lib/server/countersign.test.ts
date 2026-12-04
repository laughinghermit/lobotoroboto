// The countersignature's sweep (countersign.ts): with no issuer it is not set up at all; with
// one it signs each waiting hash, writes down what was made, and leaves a failure for the next
// time. Signed here by a key made in the test, never a real one.

import { exportJWK, generateKeyPair, SignJWT } from "jose";
import { afterEach, describe, expect, it } from "vitest";
import type { AsServer } from "./as-server";
import { countersignAfterAnswering, countersignWaiting, issuer, keysAt } from "./countersign";

afterEach(() => {
  delete process.env.KMS_ISSUER;
});

/** A records' stand-in: what waits, and what was written. */
function records(waiting: { commit: string; hash: string }[]) {
  const written: Record<string, unknown>[] = [];
  const convex = {
    query: async () => waiting,
    mutation: async (_: unknown, args: Record<string, unknown>) => {
      written.push(args);
      return true;
    },
  } as unknown as AsServer;
  return { convex, written };
}

describe("the countersignature's sweep", () => {
  it("has no issuer on a copy run by its owner, and names where an issuer's keys are", () => {
    expect(issuer()).toBeNull();
    process.env.KMS_ISSUER = " iss_test ";
    expect(issuer()).toBe("iss_test");
    expect(keysAt("iss_test")).toBe("https://kms.vercel.com/iss_test/jwks.json");
  });

  it("starts nothing after the door answers, off Vercel or with no issuer", async () => {
    // No request context, no token, no records' client: it returns at once and throws nothing.
    await expect(countersignAfterAnswering()).resolves.toBeUndefined();
    process.env.KMS_ISSUER = "iss_test";
    await expect(countersignAfterAnswering()).resolves.toBeUndefined();
  });

  it("signs each waiting hash, writes it down, and leaves a failure for the next time", async () => {
    const { privateKey, publicKey } = await generateKeyPair("RS256", { extractable: true });
    const jwk = JSON.stringify({ ...(await exportJWK(publicKey)), kid: "k1" });
    const { convex, written } = records([
      { commit: "c1", hash: "a".repeat(64) },
      { commit: "c2", hash: "b".repeat(64) },
    ]);
    const wrote = await countersignWaiting(
      convex,
      async (hash) => {
        if (hash.startsWith("b")) throw new Error("KMS is away");
        const token = await new SignJWT({})
          .setProtectedHeader({ alg: "RS256", kid: "k1" })
          .setSubject(hash)
          .setIssuedAt()
          .sign(privateKey);
        return { token, keyId: "k1", fingerprint: "SHA256:test" };
      },
      async (keyId) => (keyId === "k1" ? jwk : null),
    );
    expect(wrote).toBe(1);
    expect(written).toHaveLength(1);
    expect(written[0]).toMatchObject({ commit: "c1", key: "k1", jwk });
  });
});
