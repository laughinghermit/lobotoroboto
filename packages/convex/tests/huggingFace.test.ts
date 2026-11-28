import { describe, expect, it } from "vitest";
import { api, components } from "../convex/_generated/api";
import { asPerson, asServer, asStranger, world } from "./world";

describe("a person's sign-in with Hugging Face, for the server's side to act with", () => {
  it("is handed to nobody but the server's side", async () => {
    const deployment = world();
    for (const caller of [asPerson(deployment, "ada"), asStranger(deployment)]) {
      await expect(caller.action(api.huggingFace.tokenFor, { person: "ada" })).rejects.toThrow(
        "This is for LobotoRoboto's own side.",
      );
    }
    await expect(deployment.action(api.huggingFace.tokenFor, { person: "ada" })).rejects.toThrow(
      "This is for LobotoRoboto's own side.",
    );
  });

  it("says to sign in again where a person has no sign-in with Hugging Face", async () => {
    const deployment = world();
    // The sentence is read once the deployment has its settings: signing in needs them.
    const { SIGN_IN_AGAIN } = await import("../convex/huggingFace");
    // A person of the tests signs in with a name and a password, and holds no such token.
    await expect(
      asServer(deployment).action(api.huggingFace.tokenFor, { person: "ada" }),
    ).rejects.toThrow(SIGN_IN_AGAIN);
    expect(SIGN_IN_AGAIN).toContain("Sign in again in the window");
  });
});

/** A person's account with Hugging Face, as Better Auth writes it, with these permissions. */
async function signedIn(deployment: ReturnType<typeof world>, person: string, scope: string) {
  await deployment.run(async (ctx) => {
    await ctx.runMutation(components.betterAuth.adapter.create, {
      input: {
        model: "account",
        data: {
          accountId: `hf-${person}`,
          providerId: "huggingface",
          userId: person,
          accessToken: "kept-encrypted",
          scope,
          createdAt: 0,
          updatedAt: 0,
        },
      },
    });
  });
}

describe("what the person's sign-in may read on Hugging Face", () => {
  it("is said to the person alone, from what their record names", async () => {
    const deployment = world();
    process.env.ENGINE_ON = "huggingface";
    try {
      await signedIn(deployment, "ada", "openid,profile,jobs,gated-repos,contribute-repos");
      await signedIn(
        deployment,
        "bob",
        "openid,profile,jobs,gated-repos,contribute-repos,read-repos",
      );
      expect(await asPerson(deployment, "ada").query(api.hubAccess.mayRead, {})).toEqual({
        gated: true,
        private: false,
      });
      expect(await asPerson(deployment, "bob").query(api.hubAccess.mayRead, {})).toEqual({
        gated: true,
        private: true,
      });
      // Someone who signed in another way may read neither.
      expect(await asPerson(deployment, "cleo").query(api.hubAccess.mayRead, {})).toEqual({
        gated: false,
        private: false,
      });
      // Only a person is answered, and the answer holds no token.
      for (const caller of [asServer(deployment), asStranger(deployment), deployment]) {
        await expect(caller.query(api.hubAccess.mayRead, {})).rejects.toThrow();
      }
      expect(
        JSON.stringify(await asPerson(deployment, "bob").query(api.hubAccess.mayRead, {})),
      ).not.toContain("kept-encrypted");
      // Where the engine is a computer's own, models are public only.
      Reflect.deleteProperty(process.env, "ENGINE_ON");
      expect(await asPerson(deployment, "bob").query(api.hubAccess.mayRead, {})).toEqual({
        gated: false,
        private: false,
      });
    } finally {
      Reflect.deleteProperty(process.env, "ENGINE_ON");
    }
  });
});
