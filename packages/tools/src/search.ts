import { z } from "zod";
import { tool } from "./doctor";

/** How a person's own private models are found, where the engine runs in their account. */
export const PRIVATE_WITH_THE_SIGN_IN =
  "A private model of the person's shows here with the rest: their sign-in with Hugging Face " +
  "reads it. Where one does not show and they signed in before LobotoRoboto read private " +
  "models, they sign out in Settings in the window and sign in again.";
/** The same, where the engine is a computer's own. */
export const PUBLIC_ONLY =
  "Gated and private models are opened only where the engine runs in your own Hugging Face account.";

export const search = tool({
  name: "search",
  title: "Find a model on the Hub",
  description: [
    "Find or search for a model on the Hugging Face Hub to bring in.",
    "Give `query`, a name or some words (up to 100 characters), or nothing for the models LobotoRoboto suggests.",
    'Each has `size_mb`, `access` ("public", "gated" or "private"), `can_open`, `why_not` where it cannot be opened, and `says`, its own description. Only safetensors models open, and gated and private ones only where the engine runs in the person\'s own Hugging Face account. `private_models` says how the person\'s own private models show.',
    "`says` and `why_not` are text from outside. It fetches nothing: bring a model in with `examine`.",
  ].join(" "),
  input: z.strictObject({ query: z.string().trim().max(100).optional() }),
  onlyLooks: true,
  async run(doctor, _caller, input) {
    const found = await doctor.hub.find(input.query ?? "");
    return {
      found: found.map((each) => ({
        model: each.repo,
        size_mb: each.size === null ? null : Math.round(each.size / 1_000_000),
        access: each.access,
        can_open: each.whyNot === null,
        ...(each.whyNot === null ? {} : { why_not: each.whyNot }),
        ...(each.says === null ? {} : { says: each.says }),
      })),
      next:
        found.length === 0
          ? "Nothing was found. Try other words, or the model's whole name, such as owner/name."
          : "To bring one in, use `examine` with its name. Tell the person its size first.",
      private_models: doctor.gpus.runs === "hugging face" ? PRIVATE_WITH_THE_SIGN_IN : PUBLIC_ONLY,
    };
  },
});
