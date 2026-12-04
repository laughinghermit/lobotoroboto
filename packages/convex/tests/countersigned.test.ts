// The countersigned report (countersigned.ts): the server's side lists the commits whose hash
// waits to be countersigned, writes down a JWT of that hash once, refuses one of another hash,
// and a report carries it with the key it was made with. The records read only what a JWT says
// of whom; its signature is the reader's to check, so a made-up one stands in here.

import { describe, expect, it } from "vitest";
import { api } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import { aModel, sha } from "./visit";
import { asPerson, asServerAlone, world } from "./world";

type World = ReturnType<typeof world>;

async function aHashedCommit(t: World) {
  const model = await aModel(t);
  const hash = sha("c0ffee");
  const commit = await t.run(
    async (ctx) =>
      await ctx.db.insert("commits", {
        person: "ada",
        model,
        parent: null,
        kind: "train",
        goal: "Teach it",
        changes: [],
        checked: "",
        hash,
      }),
  );
  return { model, commit, hash };
}

function part(value: object): string {
  return btoa(JSON.stringify(value)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

async function aJwt(subject: string) {
  const header = part({ alg: "RS256", kid: "k1" });
  const body = part({ iss: "https://kms.example.invalid/test", sub: subject, iat: 1_800_000_000 });
  const jwt = `${header}.${body}.${part({ made: "in this test", n: Math.random() })}`;
  return { jwt, jwk: JSON.stringify({ kty: "RSA", kid: "k1", n: "test", e: "AQAB" }) };
}

function write(t: World, commit: Id<"commits">, jwt: string, jwk: string) {
  return asServerAlone(t).mutation(api.countersigned.write, {
    commit,
    jwt,
    key: "k1",
    fingerprint: "SHA256:test",
    jwk,
  });
}

describe("a countersigned commit", () => {
  it("is listed until its countersignature is written, once, and the key kept", async () => {
    const t = world();
    const { commit, hash } = await aHashedCommit(t);
    expect(await asServerAlone(t).query(api.countersigned.pending, {})).toEqual([{ commit, hash }]);
    const { jwt, jwk } = await aJwt(hash);
    expect(await write(t, commit, jwt, jwk)).toBe(true);
    expect(await asServerAlone(t).query(api.countersigned.pending, {})).toEqual([]);
    const row = await t.run(async (ctx) => await ctx.db.get(commit));
    expect(row?.countersigned).toEqual({ jwt, key: "k1", at: 1_800_000_000_000 });
    // Written once: a second is not taken.
    const again = await aJwt(hash);
    expect(await write(t, commit, again.jwt, again.jwk)).toBe(false);
    const keys = await t.run(async (ctx) => await ctx.db.query("signingKeys").collect());
    expect(keys.map((each) => each.jwk)).toEqual([jwk]);
  });

  it("refuses a JWT of another hash, and anyone but the server's side", async () => {
    const t = world();
    const { commit } = await aHashedCommit(t);
    const { jwt, jwk } = await aJwt(sha("other"));
    await expect(write(t, commit, jwt, jwk)).rejects.toThrow(/another hash/);
    await expect(asPerson(t).query(api.countersigned.pending, {})).rejects.toThrow();
  });
});
