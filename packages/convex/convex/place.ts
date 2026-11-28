// Three switches of a deployment, read from its settings. They are kept apart from the
// sign-in itself, so that a rule can ask them without bringing the sign-in along.

/**
 * Whether the engine runs as a job in the person's own Hugging Face account: where
 * `ENGINE_ON=huggingface`, and the app is told the same (apps/web/lib/server/gpu.ts).
 */
export function engineIsAJob(): boolean {
  return process.env.ENGINE_ON === "huggingface";
}

/**
 * Whether a changed model can be posted from this deployment: whether signing in asks
 * Hugging Face for what posting takes. It does wherever the engine runs in the person's
 * own account. On a laptop it does once it is turned on (`HF_CAN_POST=on`), which is done
 * when the Hugging Face app behind the sign-in has been given that permission: asking for
 * a permission the app does not have would stop people from signing in at all.
 */
export function canPost(): boolean {
  return engineIsAJob() || process.env.HF_CAN_POST === "on";
}

/**
 * Whether the plan's limit holds on this deployment: one model free, the rest for those
 * who subscribe (subscriptions.ts). Only where `PLAN_LIMIT=on`, which is set once paying
 * is set up. Off, nobody is limited and nothing about plans is said.
 */
export function planLimitOn(): boolean {
  return process.env.PLAN_LIMIT === "on";
}

/** Who may read a model on the Hub: everyone, those its makers let in, or its owner. */
export type Access = "public" | "gated" | "private";

/** What is said where a gated or private model is asked for and the engine is a computer's own. */
export const ONLY_IN_YOUR_ACCOUNT =
  "Gated and private models are opened only where the engine runs in your own Hugging Face account.";

/**
 * Whether a model of this access may be begun here. A public one may, everywhere. A gated
 * or private one only where the engine runs as a job in the person's own account: there
 * the job mounts it from the Hub with the person's own access, each time it starts, and
 * it is never copied (docs/design.md, "What is kept, and what never is").
 */
export function mayBegin(access: Access): boolean {
  return access === "public" || engineIsAJob();
}

// What a person's sign-in with Hugging Face may do, from the permissions its record names:
// kept here, apart from the sign-in, so that a rule can ask it without bringing that along.

/**
 * The one permission more that a person may give, with a press in the window, where the
 * engine runs in their own account: to read their private models. It sends them through
 * Hugging Face's own consent once more (apps/web/lib/allow.ts).
 */
export const PRIVATE_MODELS = "read-repos";

/**
 * The permission to open discussions and pull requests in the person's name. Hugging Face
 * asks "read-repos" besides for a pull request on a private repository.
 */
export const PULL_REQUESTS = "write-discussions";

/** Whether a sign-in may open a pull request: only where the engine runs in their account. */
export function mayOpenPullRequestsWith(scopes: string[]): boolean {
  return engineIsAJob() && scopes.includes(PULL_REQUESTS);
}

/** The permissions an account's record names, as Better Auth writes them: with commas. */
export function scopesOf(scope: unknown): string[] {
  if (typeof scope !== "string") return [];
  return scope
    .split(/[\s,]+/)
    .map((each) => each.trim())
    .filter(Boolean);
}

/**
 * What a person's sign-in may read on the Hub, from what their account's record names. Only
 * where the engine runs in their own account: elsewhere models are public only.
 */
export function mayReadWith(scopes: string[]): { gated: boolean; private: boolean } {
  return {
    gated: engineIsAJob() && scopes.includes("gated-repos"),
    private: engineIsAJob() && scopes.includes(PRIVATE_MODELS),
  };
}
