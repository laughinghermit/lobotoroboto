// What the hosted service refuses, and the one check that a change was paid for (docs/spec.md,
// sections 6, 9 and 10). A copy a person runs themselves keeps its consent path as built: each
// refusal here holds only where `isHosted()` (place.ts).
//
// Each sentence says where the yes is given, and never what a model answered.

import type { Doc, Id } from "./_generated/dataModel";
import type { MutationCtx, QueryCtx } from "./_generated/server";
import { digestOf, type Writable, written } from "./canonical";
import { firstYesOf } from "./yes";

/** What is said where an agent passes on a yes on the hosted service. */
export const HOSTED_YES =
  "On the hosted service the yes is the person's payment of the plan, made by them in LobotoRoboto's window: no yes passed on by an agent counts there, typed or in a form. Nothing was done. A no is still taken.";

/** What is said where an agent gives verdicts on the hosted service. */
export const HOSTED_VERDICTS =
  "On the hosted service the verdicts come from a judge apart from whoever made the change: no agent gives them.";

/** What is said where the judge apart is named off the hosted service. */
export const JUDGE_ONLY_HOSTED =
  "The judge apart gives the verdicts on the hosted service alone. In a copy a person runs themselves, their agent judges.";

/** What the hosted service does not offer in its first version, each in one sentence. */
export const NOT_ON_HOSTED = {
  keep: "The hosted service never commits a change its tests did not pass: it is not delivered, and the price is given back.",
  merge: "The hosted service does not merge in its first version. A copy you run yourself does.",
  pull: "The hosted service does not pull in its first version. A copy you run yourself does.",
  method:
    "The hosted service makes every change by a training with its tests, planned and paid in LobotoRoboto's window.",
  gpu: "On the hosted service the GPU is LobotoRoboto's, inside the change's price: no GPU is asked for, and no cap is set.",
} as const;

/** What is said where work that spends would start for a change that is not paid for. */
export const NOT_PAID =
  "This change is not paid for. On the hosted service its work starts only once the person paid the plan's price in LobotoRoboto's window, and only while the change is open.";

/**
 * The payment of the change a yes is for, where it was paid for and is still open: taken as
 * that yes, and neither delivered nor owed back. `root` is the first yes of the plan, every
 * attempt of it included (yes.ts, `firstYesOf`).
 */
export async function openPaymentOf(
  ctx: QueryCtx,
  root: Id<"requests">,
): Promise<Doc<"payments"> | null> {
  const payments = await ctx.db
    .query("payments")
    .withIndex("by_request", (q) => q.eq("request", root))
    .take(100);
  return (
    payments.find(
      (each) => each.taken && each.delivered === undefined && each.refund === undefined,
    ) ?? null
  );
}

/** Whether the change a yes is for was paid for and is still open (`openPaymentOf`). */
export async function paidAndOpen(ctx: QueryCtx, root: Id<"requests">): Promise<boolean> {
  return (await openPaymentOf(ctx, root)) !== null;
}

/** The digest of a plan's tests, as its yes locks them. */
export async function testsDigestOf(training: Doc<"trainings">): Promise<string> {
  const tests = (training.tests ?? []).map(
    (test): Writable => ({
      sentence: test.sentence,
      input: "text" in test.input ? { text: test.input.text } : { row: test.input.row },
      must_refuse: test.mustRefuse === true,
      fact: test.fact ?? null,
    }),
  );
  return await digestOf(written({ tests }));
}

/** What a change is, as it is or will be committed: whose, of which model, by which yes. */
export type Made = {
  person: string;
  model: Id<"models">;
  kind: string;
  request: Id<"requests"> | undefined;
  training: Id<"trainings"> | undefined;
};

/**
 * Whether a change is the one a payment's yes was for: the person's, of the model it paid for,
 * a training made under that yes or an attempt of it, with the very tests the yes locked.
 */
export async function underTheYes(
  ctx: QueryCtx,
  payment: Doc<"payments">,
  made: Made,
): Promise<boolean> {
  if (made.person !== payment.person || made.model !== payment.model) return false;
  if (made.kind !== "train" || made.request === undefined || made.training === undefined) {
    return false;
  }
  if ((await firstYesOf(ctx, made.request))?._id !== payment.request) return false;
  const training = await ctx.db.get(made.training);
  return training !== null && (await testsDigestOf(training)) === payment.tests;
}

/**
 * Writes down that the change that passed under a payment's yes was delivered, by its commit:
 * from then on nothing is given back. The caller has asked `underTheYes` first.
 */
export async function markDelivered(
  ctx: MutationCtx,
  payment: Doc<"payments">,
  commit: Id<"commits">,
): Promise<void> {
  await ctx.db.patch(payment._id, { delivered: { commit, at: Date.now() } });
}
