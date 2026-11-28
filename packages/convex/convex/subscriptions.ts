// A person's subscription to the hosted service, and the plan's rule (the owner's choice
// of 2026-11-25): one model is free, and more models are $15 a month.
//
// The rule holds only where the plan's limit is turned on (place.ts, `planLimitOn`): it
// is, once paying is set up. Where it is off, nobody is limited and nothing is said.
//
// A subscription is written as whoever takes the payment reports it, by one function of
// the server's side (`set`), which that service's webhook calls through the app. Nothing
// else writes it, and nothing of a person's own does (tests/rules.test.ts).
//
// Where a subscription ends, nothing is taken away: the person keeps every model. The one
// they brought first stays theirs to work on. On the others nothing new is started until
// they subscribe again, or remove models until one is left. Reading a model and its
// history, saving the history, posting it, undoing a change and removing it are always
// allowed. `mayWorkOn` decides it, and every place that starts work asks it.

import { ConvexError, v } from "convex/values";
import { components } from "./_generated/api";
import type { Doc, Id } from "./_generated/dataModel";
import type { MutationCtx, QueryCtx } from "./_generated/server";
import { personQuery, serverMutationBeforeAgreeing, serverQuery } from "./callers";
import { isLeaving } from "./leaving";
import { planLimitOn } from "./place";
import { plainLine } from "./words";

/** How many models the free plan holds. */
export const FREE_MODELS = 1;
/** What a subscription costs, as a person reads it. */
export const PRICE = "$15 a month";

/** What is said where a person on the free plan brings a model beyond the free one. */
export const ONE_IS_FREE = `One model is free. More models are ${PRICE}: subscribe in Settings.`;
/** What is said where work is asked on a model that waits for a subscription. */
export const ENDED_WAITS =
  "Your subscription has ended. This model waits until you subscribe again, or remove models until one is left.";

// The most of a person's models looked through to find the one they brought first. More
// than one person may hold (models.ts).
const MOST_LOOKED = 100;
const MOST_REFERENCE = 200;

/** A person's subscription as reported, or none. */
async function subscriptionOf(
  ctx: Pick<QueryCtx, "db">,
  person: string,
): Promise<Doc<"subscriptions"> | null> {
  return await ctx.db
    .query("subscriptions")
    .withIndex("by_person", (q) => q.eq("person", person))
    .unique();
}

/** Whether a subscription is paid for now: paid, and not run out. */
function paidNow(subscription: Doc<"subscriptions"> | null, now: number): boolean {
  return (
    subscription !== null &&
    subscription.state === "paid" &&
    (subscription.until === null || subscription.until > now)
  );
}

/** A person's models that are not going, oldest first. */
async function heldBy(ctx: Pick<QueryCtx, "db">, person: string): Promise<Id<"models">[]> {
  const models = await ctx.db
    .query("models")
    .withIndex("by_person", (q) => q.eq("person", person))
    .order("asc")
    .take(MOST_LOOKED);
  return models.filter((model) => model.going === undefined).map((model) => model._id);
}

/** How a person's plan stands. */
async function standing(ctx: Pick<QueryCtx, "db">, person: string) {
  const subscription = await subscriptionOf(ctx, person);
  const held = await heldBy(ctx, person);
  return {
    limited: planLimitOn(),
    paid: paidNow(subscription, Date.now()),
    until: subscription?.until ?? null,
    held,
  };
}

/** Whether the plan lets a person work on a model. The one place that decides it. */
export async function mayWorkOn(
  ctx: Pick<QueryCtx, "db">,
  person: string,
  model: Id<"models">,
): Promise<boolean> {
  if (!planLimitOn()) return true;
  const plan = await standing(ctx, person);
  if (plan.paid) return true;
  // The models the free plan holds are the ones brought first.
  return plan.held.slice(0, FREE_MODELS).includes(model);
}

/** Refuses work on a model that waits for a subscription, with the sentence for it. */
export async function refuseWaiting(
  ctx: Pick<QueryCtx, "db">,
  person: string,
  model: Id<"models">,
): Promise<void> {
  if (!(await mayWorkOn(ctx, person, model))) throw new ConvexError(ENDED_WAITS);
}

/** Refuses a model brought beyond what the person's plan holds. */
export async function refuseBeyondFree(ctx: Pick<QueryCtx, "db">, person: string): Promise<void> {
  if (!planLimitOn()) return;
  const plan = await standing(ctx, person);
  if (!plan.paid && plan.held.length >= FREE_MODELS) throw new ConvexError(ONE_IS_FREE);
}

/** How a person's plan stands, as it is shown. */
async function shown(ctx: Pick<QueryCtx, "db">, person: string) {
  const plan = await standing(ctx, person);
  return {
    limited: plan.limited,
    paid: plan.paid,
    until: plan.until,
    free: FREE_MODELS,
    models: plan.held.length,
    price: PRICE,
  };
}

/** How the person's plan stands. */
export const mine = personQuery({
  args: {},
  handler: async (ctx) => await shown(ctx, ctx.person.id),
});

/** How a person's plan stands, for the doctor's tools. */
export const mineFor = serverQuery({
  args: { person: v.string() },
  handler: async (ctx, args) => await shown(ctx, args.person),
});

/** What is said where a report of a paid subscription does not say until when. */
export const PAID_UNTIL = "A paid subscription says until when it is paid for.";

/**
 * Whether a person is still there: whether the sign-in's own records hold an account of
 * theirs, as hubAccess.ts reads them. Every person who signs in holds one, and an account
 * that is deleted holds none from when its sign-in is taken away (removal.ts).
 */
async function stillThere(ctx: MutationCtx, person: string): Promise<boolean> {
  const account = await ctx.runQuery(components.betterAuth.adapter.findOne, {
    model: "account",
    where: [{ field: "userId", value: person }],
    select: ["userId"],
  });
  return account !== null && account !== undefined;
}

/**
 * Writes down a person's subscription as whoever takes the payment reports it: the one
 * function a payment webhook calls, through the app. Payment services send a report more
 * than once and out of order, so a report is taken by when what it reports happened
 * (`at`, as that service says), and one older than the report held changes nothing. A
 * report of `paid` says until when (`until`); one of `ended` may say none. Nothing is
 * written for a person whose account is being deleted, or who is not there any more.
 * Answers whether the report was taken.
 */
export const set = serverMutationBeforeAgreeing({
  args: {
    person: v.string(),
    state: v.union(v.literal("paid"), v.literal("ended")),
    until: v.union(v.number(), v.null()),
    reference: v.string(),
    at: v.number(),
  },
  handler: async (ctx, args): Promise<{ taken: boolean }> => {
    if (args.person.length === 0 || args.person.length > 200) {
      throw new ConvexError("A subscription is for a person.");
    }
    if (args.until !== null && (!Number.isSafeInteger(args.until) || args.until <= 0)) {
      throw new ConvexError("When a subscription ends is a time in milliseconds.");
    }
    if (args.state === "paid" && args.until === null) throw new ConvexError(PAID_UNTIL);
    if (!Number.isSafeInteger(args.at) || args.at <= 0) {
      throw new ConvexError("When a report happened is a time in milliseconds.");
    }
    const reference = plainLine(args.reference, MOST_REFERENCE, "The subscription's name");
    if (await isLeaving(ctx, args.person)) return { taken: false };
    if (!(await stillThere(ctx, args.person))) return { taken: false };
    const earlier = await subscriptionOf(ctx, args.person);
    if (earlier && earlier.at > args.at) return { taken: false };
    const row = {
      person: args.person,
      state: args.state,
      until: args.until,
      reference,
      at: args.at,
    };
    if (earlier) await ctx.db.replace(earlier._id, row);
    else await ctx.db.insert("subscriptions", row);
    return { taken: true };
  },
});
