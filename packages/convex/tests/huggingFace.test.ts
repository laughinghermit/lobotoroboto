import { describe, expect, it } from "vitest";
import { api } from "../convex/_generated/api";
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
