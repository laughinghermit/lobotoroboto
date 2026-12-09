import { ConvexError } from "convex/values";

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

/** What is said where the switch of charging is not set as it must be. */
export const SET_PLAN_LIMIT = "Set PLAN_LIMIT to on (the hosted service) or off (your own copy).";

/**
 * Whether a change is charged for on this deployment: where `PLAN_LIMIT=on`, which is set
 * once paying is set up (docs/adding-stripe.md). Off, nobody is charged and nothing about
 * prices is said. Wherever the engine runs as a job (`engineIsAJob`), as the hosted service's
 * does, the switch is set by name, `on` or `off`: absent or anything else, every rule that
 * asks it refuses, in one sentence (`SET_PLAN_LIMIT`), so that a hosted deployment never runs
 * without its rules by a setting left out. Where no job runs (a copy on a laptop), absent is
 * off.
 */
export function planLimitOn(): boolean {
  const set = process.env.PLAN_LIMIT;
  if (set === "on") return true;
  if (set === "off") return false;
  if (engineIsAJob() || set !== undefined) throw new ConvexError(SET_PLAN_LIMIT);
  return false;
}

/** Which way in a deployment is (docs/spec.md, section 1). */
export type Mode = "hosted" | "self-run";

/**
 * Which way in this deployment is: the hosted service, where a change is priced in its plan
 * and the person's payment is the yes, or a copy a person runs themselves, which keeps the
 * consent path as built. The hosted service's yes cannot exist without a payment, so the
 * deployment is hosted exactly where charging is on (`planLimitOn`): until then the hosted
 * copy runs as built. The one place a rule asks which it is.
 */
export function modeOf(): Mode {
  return planLimitOn() ? "hosted" : "self-run";
}

/** Whether this deployment is the hosted service (`modeOf`). */
export function isHosted(): boolean {
  return modeOf() === "hosted";
}

/** Who may read a model on the Hub: everyone, those its makers let in, or its owner. */
export type Access = "public" | "gated" | "private";

/** What is said where a gated or private model is asked for and the engine is a computer's own. */
export const ONLY_IN_YOUR_ACCOUNT =
  "Gated and private models are opened only where the engine runs in your own Hugging Face account.";

/**
 * What is said where a model that only its own code opens is asked for and the engine is a
 * computer's own: that code runs only in a GPU job in the person's own account, never on
 * the computer the engine runs on.
 */
export const OWN_CODE_ONLY_IN_YOUR_ACCOUNT =
  "A model that runs its own code is opened only where the engine runs as a job in your own Hugging Face account, never on this computer.";

/**
 * Whether a model of this access may be begun here. A public one may, everywhere. A gated
 * or private one only where the engine runs as a job in the person's own account: there
 * the job mounts it from the Hub with the person's own access, each time it starts, and
 * it is never copied (docs/spec.md, "What is kept, and what never is").
 */
export function mayBegin(access: Access): boolean {
  return access === "public" || engineIsAJob();
}

// What a person's sign-in with Hugging Face may do, from the permissions its record names:
// kept here, apart from the sign-in, so that a rule can ask it without bringing that along.

/**
 * The permission to read the person's private models, asked when they sign in where the
 * engine runs in their own account: they agree to it once, with the rest, on Hugging Face's
 * own page, and nothing asks for it later.
 */
export const PRIVATE_MODELS = "read-repos";

/**
 * The permission to open discussions and pull requests in the person's name. Hugging Face
 * asks `PRIVATE_MODELS` besides for a pull request on a private repository.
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
