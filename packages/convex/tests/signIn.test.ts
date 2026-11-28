import { beforeEach, describe, expect, it } from "vitest";
import { world } from "./world";

/** The sign-in's own settings, read in a deployment that has its variables. */
async function settings() {
  world();
  for (const name of ["TEST_SIGN_IN", "HF_CLIENT_ID", "HF_CLIENT_SECRET", "ENGINE_ON"]) {
    Reflect.deleteProperty(process.env, name);
  }
  return await import("../convex/auth");
}

beforeEach(() => {
  Reflect.deleteProperty(process.env, "TEST_SIGN_IN");
});

describe("the sign-in for tests", () => {
  it("is off unless the deployment says so", async () => {
    const { testSignInIsOn } = await settings();
    expect(testSignInIsOn()).toBe(false);
    process.env.TEST_SIGN_IN = "yes";
    expect(testSignInIsOn()).toBe(false);
  });

  it("is on at localhost when the deployment says so", async () => {
    const { testSignInIsOn } = await settings();
    process.env.TEST_SIGN_IN = "on";
    expect(testSignInIsOn()).toBe(true);
  });

  it("is off at any other address, whatever the deployment says", async () => {
    const { testSignInIsOn } = await settings();
    process.env.TEST_SIGN_IN = "on";
    for (const site of [
      "https://lobotoroboto.example",
      "http://127.0.0.1:3000",
      "",
      "not an address",
    ]) {
      process.env.SITE_URL = site;
      expect(testSignInIsOn()).toBe(false);
    }
  });
});

describe("sign-in with Hugging Face", () => {
  it("is set up only when both of the app's values are there", async () => {
    const { signInIsSetUp } = await settings();
    expect(signInIsSetUp()).toBe(false);
    process.env.HF_CLIENT_ID = "an-id";
    expect(signInIsSetUp()).toBe(false);
    process.env.HF_CLIENT_SECRET = "a-secret";
    expect(signInIsSetUp()).toBe(true);
    Reflect.deleteProperty(process.env, "HF_CLIENT_ID");
    Reflect.deleteProperty(process.env, "HF_CLIENT_SECRET");
  });
});

describe("what a sign-in asks Hugging Face for", () => {
  it("is a name and a picture, and nothing else, where the engine is this computer's own", async () => {
    const { askedOfHuggingFace, engineIsAJob, canPost } = await settings();
    Reflect.deleteProperty(process.env, "HF_CAN_POST");
    expect(engineIsAJob()).toBe(false);
    expect(canPost()).toBe(false);
    expect(askedOfHuggingFace()).toEqual(["openid", "profile"]);
    expect(askedOfHuggingFace()).not.toContain("gated-repos");
    // Only the one word turns the engine's place on.
    process.env.ENGINE_ON = "yes";
    expect(askedOfHuggingFace()).toEqual(["openid", "profile"]);
    Reflect.deleteProperty(process.env, "ENGINE_ON");
  });

  it("is also repositories of the app's own making, once posting is turned on there", async () => {
    const { askedOfHuggingFace, canPost } = await settings();
    // A changed model leaves only to a private repository the app makes in the person's
    // own account. Asking for that permission is turned on once the Hugging Face app
    // behind the sign-in has it.
    process.env.HF_CAN_POST = "on";
    try {
      expect(canPost()).toBe(true);
      expect(askedOfHuggingFace()).toEqual(["openid", "profile", "contribute-repos"]);
      for (const never of [
        "jobs",
        "gated-repos",
        "write-repos",
        "manage-repos",
        "read-repos",
        "email",
      ]) {
        expect(askedOfHuggingFace()).not.toContain(never);
      }
      process.env.HF_CAN_POST = "yes";
      expect(canPost()).toBe(false);
    } finally {
      Reflect.deleteProperty(process.env, "HF_CAN_POST");
    }
  });

  it("is also what the engine takes, and no more, where it runs in the person's own account", async () => {
    const { askedOfHuggingFace, engineIsAJob } = await settings();
    process.env.ENGINE_ON = "huggingface";
    expect(engineIsAJob()).toBe(true);
    // To start a GPU there, to open the gated models whose makers let the person in, and
    // to open a pull request in the person's name (2026-11-27), and to keep working copies
    // in a place of the app's own making.
    expect(askedOfHuggingFace()).toEqual([
      "openid",
      "profile",
      "jobs",
      "gated-repos",
      "write-discussions",
      "contribute-repos",
    ]);
    // Never the person's other repositories, their email, or what they are billed.
    for (const never of ["write-repos", "manage-repos", "read-repos", "email", "read-billing"]) {
      expect(askedOfHuggingFace()).not.toContain(never);
    }
    Reflect.deleteProperty(process.env, "ENGINE_ON");
  });
});

describe("the permissions an account's record names", () => {
  it("are what this sign-in asked, each time a person signs in with Hugging Face", async () => {
    const { scopeOnSignIn, askedOfHuggingFace } = await settings();
    process.env.ENGINE_ON = "huggingface";
    try {
      const asked = askedOfHuggingFace().join(",");
      expect(scopeOnSignIn({ providerId: "huggingface" }, "/callback/:id")).toBe(asked);
      expect(scopeOnSignIn({ providerId: "huggingface", scope: "" }, "/callback/:id")).toBe(asked);
      // Allowing one more permission writes the record with its own data: left as it is.
      expect(
        scopeOnSignIn({ providerId: "huggingface", scope: `${asked},read-repos` }, "/callback/:id"),
      ).toBeUndefined();
      // A token renewed on its own, or another kind of sign-in: left as it is.
      expect(scopeOnSignIn({ providerId: "huggingface" }, "/get-access-token")).toBeUndefined();
      expect(scopeOnSignIn({ providerId: "huggingface" }, undefined)).toBeUndefined();
      expect(scopeOnSignIn({ providerId: "credential" }, "/callback/:id")).toBeUndefined();
    } finally {
      Reflect.deleteProperty(process.env, "ENGINE_ON");
    }
  });

  it("say what the sign-in may read: gated models where the engine is a job, private ones only once allowed", async () => {
    const { mayReadWith, scopesOf, PRIVATE_MODELS } = await settings();
    expect(PRIVATE_MODELS).toBe("read-repos");
    const signedIn = scopesOf("openid,profile,jobs,gated-repos,contribute-repos");
    const allowed = scopesOf("openid,profile,jobs,gated-repos,contribute-repos,read-repos");
    // On one computer's own engine, neither, whatever the record says.
    expect(mayReadWith(allowed)).toEqual({ gated: false, private: false });
    process.env.ENGINE_ON = "huggingface";
    try {
      expect(mayReadWith(scopesOf(undefined))).toEqual({ gated: false, private: false });
      expect(mayReadWith(scopesOf("openid,profile,jobs"))).toEqual({
        gated: false,
        private: false,
      });
      expect(mayReadWith(signedIn)).toEqual({ gated: true, private: false });
      expect(mayReadWith(allowed)).toEqual({ gated: true, private: true });
      // Written with spaces, as the Hub's own answer has them, it reads the same.
      expect(scopesOf("openid profile read-repos")).toEqual(["openid", "profile", "read-repos"]);
    } finally {
      Reflect.deleteProperty(process.env, "ENGINE_ON");
    }
  });
});

describe("a person's token for Hugging Face, at rest", () => {
  it("is kept encrypted, never as plain text", async () => {
    const { createAuth } = await settings();
    const auth = createAuth({} as never);
    expect(auth.options.account?.encryptOAuthTokens).toBe(true);
  });
});

describe("one person, one identity on Hugging Face", () => {
  const ada = { providerId: "huggingface", accountId: "hf-sub-ada", userId: "ada" };

  /** The sign-in's hook for a new account, with the person holding this account already. */
  async function hook(held: { accountId: string } | null) {
    const { createAuth } = await settings();
    const ctx = { runQuery: async () => held };
    const run = createAuth(ctx as never).options.databaseHooks?.account?.create?.before;
    if (!run) throw new Error("No hook for a new account.");
    return (account: Record<string, unknown>) => run(account as never, null);
  }

  it("refuses a second Hugging Face account for a person who holds one", async () => {
    const creating = await hook({ accountId: "hf-sub-ada" });
    expect(await creating({ ...ada, accountId: "hf-sub-someone-else" })).toBe(false);
  });

  it("lets the same one through again, and a person's first", async () => {
    expect(await (await hook({ accountId: "hf-sub-ada" }))(ada)).not.toBe(false);
    expect(await (await hook(null))(ada)).not.toBe(false);
  });

  it("leaves other kinds of sign-in as they are", async () => {
    const { oneIdentity } = await settings();
    const held = async () => ({ accountId: "hf-sub-ada" });
    expect(
      await oneIdentity({ providerId: "credential", accountId: "x", userId: "ada" }, held),
    ).toBe(true);
    // A Hugging Face account that names no person or no identity is not made.
    expect(await oneIdentity({ providerId: "huggingface", userId: "ada" }, held)).toBe(false);
  });

  it("is never asked for an email address, while Hugging Face is trusted", async () => {
    const { askedOfHuggingFace, createAuth } = await settings();
    process.env.ENGINE_ON = "huggingface";
    try {
      expect(askedOfHuggingFace()).not.toContain("email");
    } finally {
      Reflect.deleteProperty(process.env, "ENGINE_ON");
    }
    const auth = createAuth({} as never);
    expect(auth.options.account?.accountLinking?.trustedProviders).toEqual(["huggingface"]);
  });
});
