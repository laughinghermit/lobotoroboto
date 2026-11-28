// A person allows LobotoRoboto to read their own private models on Hugging Face: with a
// press in the window, in Settings, and nowhere else (docs/design.md, "Consent").
//
// Signing in never asks for it: "read-repos" reads every private repository of the
// person's, and is asked only of someone who wants it. The press sends them through
// Hugging Face's own consent once more, with that one permission more than their sign-in
// has. Better Auth asks it by linking the same Hugging Face account again ("requesting
// additional scopes"), writes the new token, encrypted, and adds the permission to what
// the account's record names. Then they come back to Settings, where it says they are
// allowed. What their sign-in may read is the records' to say
// (`api.huggingFace.mayRead`).
//
// Only where the engine runs in the person's own account: elsewhere models are public only.

import { authClient } from "./auth-client";

/** The permission asked: to read the person's private repositories on Hugging Face. */
export const PRIVATE_MODELS = "read-repos";

/** Where the person comes back to once Hugging Face has asked them. */
export const BACK_TO = "/settings";

/**
 * Sends the person through Hugging Face's consent to read their private models, and back to
 * Settings. It leaves the page when it works. Throws with a sentence a person can read
 * when it cannot start.
 */
export async function allowPrivateModels(): Promise<void> {
  const { error } = await authClient.linkSocial({
    provider: "huggingface",
    scopes: [PRIVATE_MODELS],
    callbackURL: BACK_TO,
    errorCallbackURL: BACK_TO,
  });
  if (error) {
    throw new Error("Hugging Face could not be asked just now. Nothing was changed. Try again.");
  }
}
