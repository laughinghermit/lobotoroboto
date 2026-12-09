// Paying for a change on the hosted service, and giving the price back (docs/spec.md, sections
// 3, 6, 9 and 10; docs/adding-stripe.md).
//
// The life of one change on the hosted service, as the records hold it (`stageOf`):
//
//   planned      the doctor's plan is asked (a training's request, waiting): its text is made
//                from the records (what will change, the tests, what must stay, the price),
//                and it names who asked;
//   paid         the person paid its price, which is their one yes (`paidFor`): the request is
//                approved through the window's door, and its tests are locked by the yes;
//   running      the one job used the yes, and works within the cap;
//   judged       what it made is staged and its tests were judged, or it is committed;
//   delivered    the change that passed is committed and delivered under that yes, in the
//                same step (requests.ts, `settle`; `deliveredFor` says it again): nothing is
//                ever given back after;
//   refund owed  it cannot pass (`endFor`), or the payment could not be taken as the yes:
//                nothing is kept, and the whole price is owed back, for a reason the records
//                give themselves (`refundWhyOf`);
//   refunded     the payment service gave it back (`refundedFor`), once.
//
// Each step is a function of the server's side, and each reads its step from the records, so
// that a report sent twice or out of order changes nothing. Nothing here moves money: the app's
// payment adapter does (apps/web/lib/server/billing.ts), behind `PLAN_LIMIT`, and reports back.
// What a model gave to a test that must refuse is never read here: only whether it moved.

import { ConvexError, v } from "convex/values";
import type { Doc, Id } from "./_generated/dataModel";
import type { MutationCtx, QueryCtx } from "./_generated/server";
import {
  forTheDoctor,
  NAMES_NO_MODEL,
  serverMutation,
  serverMutationBeforeAgreeing,
  serverQuery,
  serverQueryBeforeAgreeing,
} from "./callers";
import { capReached, spentUnder } from "./engines";
import { markDelivered, testsDigestOf, underTheYes } from "./hosted";
import { isLeaving } from "./leaving";
import { isHosted, modeOf } from "./place";
import { sayYesByPaying } from "./requests";
import { takeOff } from "./table";
import { plainLine } from "./words";
import { firstYesOf, lostARefusal, verdictOf } from "./yes";

/** Why a price is given back. A fixed word, never a test's words or a model's. */
export type RefundWhy = "tests" | "must_refuse" | "cap" | "no_change" | "not_taken";

/** Why a price is given back, as a person reads it. */
export const REFUND_WHY: Record<RefundWhy, string> = {
  tests: "A test agreed with the plan failed or changed.",
  must_refuse: "A test the model must refuse moved.",
  cap: "The work reached the most it may cost.",
  no_change: "The work ended with no change that passed.",
  not_taken: "The payment could not be taken as the yes to this plan.",
};

/** The steps of one change on the hosted service (see the head of this file). */
export type Stage =
  | "planned"
  | "paid"
  | "running"
  | "judged"
  | "delivered"
  | "refund owed"
  | "refunded";

/** What the records say of one change's ending, as `refundWhyOf` reads it. */
export type Ending = {
  /** A change committed under the plan's yes: it passed. */
  passed: boolean;
  /** The job said it is over: no attempt is left. */
  over: boolean;
  /** What is left of the cap starts nothing more. */
  capReached: boolean;
  /** A check of what is staged under the yes found something. */
  found: boolean;
  /** What the model gives to a test that must refuse moved, as counted. */
  mustRefuseMoved: boolean;
};

/**
 * Whether the price is given back, and why: a pure function of the records. Never once a
 * change passed, which is delivered. Otherwise not while the work goes on within the cap; once
 * it is over or the cap is reached, always, for the first of: a must-refuse test that moved, a
 * test that failed or changed, the cap, or no change that passed.
 */
export function refundWhyOf(ending: Ending): RefundWhy | null {
  if (ending.passed) return null;
  if (!ending.over && !ending.capReached) return null;
  if (ending.mustRefuseMoved) return "must_refuse";
  if (ending.found) return "tests";
  if (ending.capReached) return "cap";
  return "no_change";
}

/** The step of one change, from its request and its payment as the records hold them. */
export function stageOf(
  request: Pick<Doc<"requests">, "state">,
  payment: Pick<Doc<"payments">, "taken" | "delivered" | "refund"> | null,
  judged: boolean,
): Stage {
  if (payment?.refund) return payment.refund.reference !== undefined ? "refunded" : "refund owed";
  if (payment?.delivered) return "delivered";
  if (!payment?.taken) return "planned";
  if (judged) return "judged";
  return request.state === "used" ? "running" : "paid";
}

// The longest id a payment service gives, and the most rows read for one person or request.
const MOST_REFERENCE = 200;
const MOST_READ = 100;
// What a secret of a payment service's begins with: never kept, never taken as a reference.
const SECRET = /^(sk|rk|whsec|pk)_/i;

/** What is said where a reference is not a payment's id. */
export const NOT_A_REFERENCE =
  "A payment's reference is the payment service's own id for it: one plain line, never a secret.";

/** A payment's reference, made proper, or a refusal. */
function referenceOf(text: string): string {
  const line = plainLine(text, MOST_REFERENCE, "A payment's reference");
  if (line.length === 0 || SECRET.test(line) || /\s/.test(line)) {
    throw new ConvexError(NOT_A_REFERENCE);
  }
  return line;
}

/** Whether a report's time is a time in milliseconds. */
function properTime(at: number): void {
  if (!Number.isSafeInteger(at) || at <= 0) {
    throw new ConvexError("When a report happened is a time in milliseconds.");
  }
}

/** The payments of a plan's yes, oldest first. */
async function paymentsOf(ctx: QueryCtx, request: Id<"requests">): Promise<Doc<"payments">[]> {
  return await ctx.db
    .query("payments")
    .withIndex("by_request", (q) => q.eq("request", request))
    .take(MOST_READ);
}

/** The payment taken as the yes to a plan, or none. */
async function takenOf(ctx: QueryCtx, request: Id<"requests">): Promise<Doc<"payments"> | null> {
  return (await paymentsOf(ctx, request)).find((each) => each.taken) ?? null;
}

/** Whether a payment's change is still open: taken, and neither delivered nor owed back. */
function open(payment: Doc<"payments">): boolean {
  return payment.taken && payment.delivered === undefined && payment.refund === undefined;
}

/** Whether another change of the person's is open: one job at a time (section 9). */
async function anotherOpen(
  ctx: QueryCtx,
  person: string,
  request: Id<"requests">,
): Promise<boolean> {
  const theirs = await ctx.db
    .query("payments")
    .withIndex("by_person", (q) => q.eq("person", person))
    .order("desc")
    .take(MOST_READ);
  return theirs.some((each) => each.request !== request && open(each));
}

/** A plan of the person's on the hosted service: a training's request with its price. */
async function planOf(
  ctx: QueryCtx,
  person: string,
  id: string,
): Promise<{ request: Doc<"requests">; training: Doc<"trainings"> } | null> {
  const normal = ctx.db.normalizeId("requests", id.trim());
  const request = normal ? await ctx.db.get(normal) : null;
  if (!request || request.person !== person || request.action !== "train") return null;
  if (request.under !== undefined) return null;
  const training = request.about.training ? await ctx.db.get(request.about.training) : null;
  if (!training || training.person !== person || training.price === undefined) return null;
  return { request, training };
}

/** What is said where a plan is not one that can be paid for here. */
export const NOT_A_PLAN = "No plan of the person's on the hosted service has that name.";
/** What is said where paying is asked off the hosted service. */
export const NOT_HOSTED = "Paying is not open on this deployment.";
/** What is said where another change of the person's is open. */
export const ONE_CHANGE_AT_A_TIME =
  "Another change of yours is being made. One is made at a time: it is paid for once that one is delivered or given back.";

/**
 * What a checkout for a plan is made of, for the app's payment adapter: the plan's yes, the
 * price in cents, and the model. Refused off the hosted service, for what is not a plan of the
 * person's that waits for its yes, and while another change of theirs is open.
 */
export const checkoutFor = serverQuery({
  args: { person: v.string(), request: v.string() },
  handler: async (ctx, args) => {
    if (!isHosted()) throw new ConvexError(NOT_HOSTED);
    const plan = await planOf(ctx, args.person, args.request);
    if (!plan || plan.training.price === undefined) throw new ConvexError(NOT_A_PLAN);
    const { request, training } = plan;
    if (request.state !== "waiting" || request.expiresAt < Date.now()) {
      throw new ConvexError("This plan no longer waits for its yes. It has to be asked again.");
    }
    if ((await takenOf(ctx, request._id)) !== null) {
      throw new ConvexError("This plan is paid for already.");
    }
    if (await anotherOpen(ctx, args.person, request._id)) {
      throw new ConvexError(ONE_CHANGE_AT_A_TIME);
    }
    return { request: request._id, model: request.model ?? null, price: training.price };
  },
});

/** What a report of the payment service's came to. */
type Outcome =
  | { outcome: "taken" }
  | { outcome: "ignored" }
  | { outcome: "refund"; why: RefundWhy; reference: string; amount: number };

/** Writes a report's id down, or answers that it was taken before. */
async function firstTime(ctx: MutationCtx, person: string, event: string, at: number) {
  const id = plainLine(event, MOST_REFERENCE, "A report's id");
  if (id.length === 0) throw new ConvexError("A report has an id.");
  const seen = await ctx.db
    .query("paymentEvents")
    .withIndex("by_event", (q) => q.eq("event", id))
    .first();
  if (seen) return false;
  await ctx.db.insert("paymentEvents", { person, event: id, at });
  return true;
}

/** What is owed back of a payment that belongs to no payment row, by its reference. */
async function strayOf(ctx: QueryCtx, reference: string): Promise<Doc<"refundsOwed"> | null> {
  return await ctx.db
    .query("refundsOwed")
    .withIndex("by_reference", (q) => q.eq("reference", reference))
    .first();
}

/**
 * Writes down a payment of a plan as the payment service reported it, through the app: the
 * one way a plan on the hosted service gets its yes. Taken as the yes where it is the first
 * payment of a plan of the person's that still waits and reads as it did, at its price, while
 * no other change of theirs is open: the request is approved through the window's door, and
 * the plan's tests are locked. Otherwise the payment is owed back at once (`not_taken`).
 *
 * A report sent again, by its id or its payment's reference, is ignored. For a person whose
 * account is being deleted, and for what is no plan of the person's, the payment is answered
 * as owed back, for the app to give it back at once, and written down as owed back alone
 * (`refundsOwed`) until it is given back.
 */
export const paidFor = serverMutationBeforeAgreeing({
  args: {
    person: v.string(),
    request: v.string(),
    reference: v.string(),
    amount: v.number(),
    event: v.string(),
    at: v.number(),
  },
  handler: async (ctx, args): Promise<Outcome> => {
    const reference = referenceOf(args.reference);
    properTime(args.at);
    if (!Number.isSafeInteger(args.amount) || args.amount <= 0) {
      throw new ConvexError("A payment's amount is a whole number of cents.");
    }
    const back = (why: RefundWhy): Outcome => ({
      outcome: "refund",
      why,
      reference,
      amount: args.amount,
    });
    // A payment the records hold already, by its reference, is never owed back again here.
    const again = await ctx.db
      .query("payments")
      .withIndex("by_reference", (q) => q.eq("reference", reference))
      .first();
    // Money came for nothing the person can pay for, or for a person who is leaving: it goes
    // back, and is written against no plan of theirs, only as owed back (`refundsOwed`), so
    // that it is given back even where the adapter's first try fails. Written once for its
    // reference: the same report sent again is answered the same, and the adapter gives it
    // back once (by its reference).
    const oweIt = async (): Promise<Outcome> => {
      if (again) return { outcome: "ignored" };
      if (!(await strayOf(ctx, reference))) {
        await ctx.db.insert("refundsOwed", {
          person: args.person,
          reference,
          amount: args.amount,
          why: "not_taken",
          owedAt: Date.now(),
        });
      }
      return back("not_taken");
    };
    if (await isLeaving(ctx, args.person)) return await oweIt();
    const plan = await planOf(ctx, args.person, args.request);
    if (!plan) return await oweIt();
    if (!(await firstTime(ctx, args.person, args.event, args.at))) return { outcome: "ignored" };
    if (again) return { outcome: "ignored" };
    const { request, training } = plan;
    const row = {
      person: args.person,
      request: request._id,
      model: training.model,
      training: training._id,
      askedBy: request.person,
      amount: args.amount,
      reference,
      at: args.at,
    };
    const notTaken = async () => {
      await ctx.db.insert("payments", {
        ...row,
        taken: false,
        refund: { why: "not_taken", owedAt: Date.now() },
      });
      return back("not_taken");
    };
    // Money that came where the deployment cannot say it is the hosted service (its switch is
    // not set as it must be, place.ts) is never taken as a yes: it is owed back, and written so.
    let hosted = false;
    try {
      hosted = isHosted();
    } catch {
      hosted = false;
    }
    if (!hosted || args.amount !== training.price) return await notTaken();
    if ((await takenOf(ctx, request._id)) !== null) return await notTaken();
    if (await anotherOpen(ctx, args.person, request._id)) return await notTaken();
    const answer = await sayYesByPaying(ctx, args.person, request._id);
    if (!answer.approved) return await notTaken();
    await ctx.db.insert("payments", { ...row, taken: true, tests: await testsDigestOf(training) });
    return { outcome: "taken" };
  },
});

/** A change's payment, taken as its yes, or a refusal. */
async function theirTaken(
  ctx: QueryCtx,
  person: string,
  id: string,
): Promise<{ payment: Doc<"payments">; request: Doc<"requests"> }> {
  const normal = ctx.db.normalizeId("requests", id.trim());
  const request = normal ? await ctx.db.get(normal) : null;
  const payment = request ? await takenOf(ctx, request._id) : null;
  if (!request || !payment || payment.person !== person) {
    throw new ConvexError("No paid change of the person's has that name.");
  }
  return { payment, request };
}

/** The commit under a plan's yes, where its change passed and was committed. */
async function passedUnder(
  ctx: QueryCtx,
  payment: Doc<"payments">,
): Promise<Doc<"commits"> | null> {
  const commits = await ctx.db
    .query("commits")
    .withIndex("by_model", (q) => q.eq("model", payment.model))
    .order("desc")
    .take(MOST_READ);
  for (const commit of commits) {
    if (commit.request === undefined || commit.kind !== "train") continue;
    if ((await firstYesOf(ctx, commit.request))?._id === payment.request) return commit;
  }
  return null;
}

/** What the records say of a change's ending, read for `refundWhyOf`. */
async function endingOf(
  ctx: QueryCtx,
  payment: Doc<"payments">,
  over: boolean,
): Promise<{ ending: Ending; staged: Doc<"models"> | null }> {
  const passed = (await passedUnder(ctx, payment)) !== null;
  const model = await ctx.db.get(payment.model);
  const table = model?.table;
  const under = table ? (await firstYesOf(ctx, table.request))?._id === payment.request : false;
  const staged = model && table?.state === "staged" && under ? model : null;
  const training = await ctx.db.get(payment.training);
  const cap = training?.cap;
  const cents = training?.gpu?.cents;
  const spent = await spentUnder(ctx, payment.request, Date.now());
  return {
    ending: {
      passed,
      over,
      capReached: cap !== undefined && cents !== undefined && capReached(cap, spent, cents),
      found: staged !== null && (await verdictOf(ctx, staged)) === "found",
      mustRefuseMoved:
        staged !== null && (lostARefusal(table?.checked) || lostARefusal(table?.found)),
    },
    staged: model && table && under ? model : null,
  };
}

/**
 * How one change on the hosted service stands, for the doctor's tools and the window: its
 * step, its price, what may be spent and was spent, who asked and who approved, and why the
 * price is owed back, where it is. Nothing of what a model answered.
 */
export const standingFor = forTheDoctor(
  serverQuery({
    args: { person: v.string(), request: v.string() },
    handler: async (ctx, args) => {
      const plan = await planOf(ctx, args.person, args.request);
      if (!plan) throw new ConvexError(NOT_A_PLAN);
      const { request, training } = plan;
      const payments = await paymentsOf(ctx, request._id);
      const payment = payments.find((each) => each.taken) ?? null;
      const model = request.model ? await ctx.db.get(request.model) : null;
      const judged =
        payment !== null &&
        ((await passedUnder(ctx, payment)) !== null ||
          (model?.table?.state === "staged" &&
            (await firstYesOf(ctx, model.table.request))?._id === request._id &&
            ((await verdictOf(ctx, model)) ?? "unchecked") !== "unchecked"));
      return {
        stage: stageOf(request, payment, judged),
        price: training.price ?? null,
        cap: training.cap ?? null,
        spent: await spentUnder(ctx, request._id, Date.now()),
        askedBy: request.person,
        approvedBy: payment?.person ?? null,
        refund: payment?.refund ? REFUND_WHY[payment.refund.why] : null,
        // Payments that were not taken as the yes, each owed back.
        owedBack: payments.filter((each) => !each.taken).length,
      };
    },
  }),
  "request",
);

/**
 * Ends a change that cannot pass, where its job is over (no attempt is left) or its cap is
 * reached: what is staged under its yes is taken off, so nothing of it is kept, and the whole
 * price is owed back for the reason the records give (`refundWhyOf`). Asked of a change that
 * passed, or one still at work within its cap, it changes nothing and says so. Said again, it
 * answers what it answered.
 */
export const endFor = serverMutation({
  args: { person: v.string(), request: v.string(), over: v.boolean() },
  handler: async (ctx, args): Promise<Outcome | { outcome: "passed" } | { outcome: "works" }> => {
    const { payment } = await theirTaken(ctx, args.person, args.request);
    if (payment.delivered) return { outcome: "passed" };
    if (payment.refund) {
      // What a job staged under the yes after its price was owed back is not kept either.
      const { staged } = await endingOf(ctx, payment, true);
      if (staged) await takeOff(ctx, args.person, staged);
      return payment.refund.reference !== undefined
        ? { outcome: "ignored" }
        : {
            outcome: "refund",
            why: payment.refund.why,
            reference: payment.reference,
            amount: payment.amount,
          };
    }
    const { ending, staged } = await endingOf(ctx, payment, args.over);
    if (ending.passed) return { outcome: "passed" };
    const why = refundWhyOf(ending);
    if (why === null) return { outcome: "works" };
    if (staged) await takeOff(ctx, args.person, staged);
    await ctx.db.patch(payment._id, { refund: { why, owedAt: Date.now() } });
    return { outcome: "refund", why, reference: payment.reference, amount: payment.amount };
  },
});

/** What is said where a change is delivered that is not the one its yes was for. */
export const NOT_UNDER_THE_YES =
  "That commit is not the change this plan's yes was for, with the tests it locked.";

/**
 * Writes down that the change that passed under a plan's yes was delivered: the commit under
 * that yes, of the training it paid for or an attempt of it, with the very tests the yes locked.
 * From then on nothing is given back. Never after the price was owed back. Said again for the
 * same commit, it changes nothing.
 */
export const deliveredFor = serverMutation({
  args: { person: v.string(), request: v.string(), commit: v.id("commits") },
  handler: async (ctx, args) => {
    const { payment } = await theirTaken(ctx, args.person, args.request);
    if (payment.delivered) {
      if (payment.delivered.commit === args.commit) return null;
      throw new ConvexError("This change was delivered already.");
    }
    if (payment.refund)
      throw new ConvexError("This change's price is given back: it is not delivered.");
    const commit = await ctx.db.get(args.commit);
    if (
      !commit ||
      !(await underTheYes(ctx, payment, {
        person: commit.person,
        model: commit.model,
        kind: commit.kind,
        request: commit.request,
        training: commit.training,
      }))
    ) {
      throw new ConvexError(NOT_UNDER_THE_YES);
    }
    await markDelivered(ctx, payment, commit._id);
    return null;
  },
});

/**
 * Writes down that the payment service gave a payment back, as it reported it through the
 * app: once, where it is owed. A report sent again, or of what is not owed, is ignored. What
 * was owed back with no payment row (`refundsOwed`) is deleted once given back.
 */
export const refundedFor = serverMutationBeforeAgreeing({
  args: {
    person: v.string(),
    payment: v.string(),
    reference: v.string(),
    event: v.string(),
    at: v.number(),
  },
  handler: async (ctx, args): Promise<{ taken: boolean }> => {
    const paid = referenceOf(args.payment);
    const reference = referenceOf(args.reference);
    properTime(args.at);
    const payment = await ctx.db
      .query("payments")
      .withIndex("by_reference", (q) => q.eq("reference", paid))
      .first();
    if (!payment) {
      // Owed back with no payment row: once given back, nothing of it is kept, not even the
      // report's id (its account may be gone). Sent again, it finds nothing and is ignored.
      const stray = await strayOf(ctx, paid);
      if (!stray || stray.person !== args.person) return { taken: false };
      await ctx.db.delete(stray._id);
      return { taken: true };
    }
    if (!(await firstTime(ctx, args.person, args.event, args.at))) return { taken: false };
    if (payment.person !== args.person) return { taken: false };
    if (!payment.refund || payment.refund.reference !== undefined) return { taken: false };
    await ctx.db.patch(payment._id, { refund: { ...payment.refund, reference, at: args.at } });
    return { taken: true };
  },
});

/**
 * The payments owed back that the payment service has not given back yet, for the app to give
 * back (again: the adapter gives each back once, by its own reference). Read also for a person
 * who has not agreed, who is leaving, or whose account is gone: money is owed back all the
 * same.
 */
export const owedBackFor = serverQueryBeforeAgreeing({
  args: { person: v.string() },
  handler: async (ctx, args) => {
    // Only what is owed and not given back, however many payments the person made before: a
    // refund with no reference yet. A payment that owes nothing has no `owedAt`, which sorts
    // before every number, and is left out.
    const theirs = await ctx.db
      .query("payments")
      .withIndex("by_person_and_owed", (q) =>
        q.eq("person", args.person).eq("refund.reference", undefined).gte("refund.owedAt", 0),
      )
      .order("desc")
      .take(MOST_READ);
    const strays = await ctx.db
      .query("refundsOwed")
      .withIndex("by_person", (q) => q.eq("person", args.person))
      .take(MOST_READ);
    return [
      ...theirs
        .filter((each) => each.refund !== undefined && each.refund.reference === undefined)
        .map((each) => ({
          reference: each.reference,
          amount: each.amount,
          why: each.refund?.why ?? ("not_taken" as const),
        })),
      ...strays.map((each) => ({ reference: each.reference, amount: each.amount, why: each.why })),
    ];
  },
});

/**
 * Owes back the price of every open change of a model, where the person's yes removed it:
 * nothing of it will be delivered. Reached only from removal.ts, under that yes. What is owed
 * stays when the model goes, and `owedBackFor` names it until it is given back.
 */
export async function oweBackOpenOf(ctx: MutationCtx, model: Doc<"models">): Promise<void> {
  await oweBackOpen(ctx, model.person, model._id);
}

/**
 * Owes back the price of every open change of a person's, where their yes deleted their
 * account: nothing of it will be delivered. Reached only from removal.ts, under that yes.
 */
export async function oweBackOpenOfPerson(ctx: MutationCtx, person: string): Promise<void> {
  await oweBackOpen(ctx, person, null);
}

async function oweBackOpen(
  ctx: MutationCtx,
  person: string,
  model: Id<"models"> | null,
): Promise<void> {
  const theirs = await ctx.db
    .query("payments")
    .withIndex("by_person", (q) => q.eq("person", person))
    .order("desc")
    .take(MOST_READ);
  for (const each of theirs) {
    if ((model === null || each.model === model) && open(each)) {
      await ctx.db.patch(each._id, { refund: { why: "no_change", owedAt: Date.now() } });
    }
  }
}

/**
 * Before a deleted account's payment row is taken away: where its price is owed back and not
 * given back yet, keeps what giving it back takes, and nothing else (`refundsOwed`): the
 * payment service's id for it, its amount and why. Reached only from removal.ts's sweep.
 */
export async function keepWhatIsOwed(ctx: MutationCtx, payment: Doc<"payments">): Promise<void> {
  if (payment.refund === undefined || payment.refund.reference !== undefined) return;
  if (await strayOf(ctx, payment.reference)) return;
  await ctx.db.insert("refundsOwed", {
    person: payment.person,
    reference: payment.reference,
    amount: payment.amount,
    why: payment.refund.why,
    owedAt: payment.refund.owedAt,
  });
}

/** The most cents one report of the doctor's model may say it spent. */
const MOST_TOKEN_CENTS = 100_000;

/**
 * Writes down what the doctor's model spent in tokens for a plan's work, in cents, as the
 * gateway reported it: counted against the plan's one cap with its GPUs (`spentUnder`).
 * Rows are only added.
 */
export const tokensSpentFor = serverMutation({
  args: { person: v.string(), request: v.string(), cents: v.number() },
  handler: async (ctx, args) => {
    const plan = await planOf(ctx, args.person, args.request);
    if (!plan) throw new ConvexError(NOT_A_PLAN);
    if (!Number.isSafeInteger(args.cents) || args.cents < 0 || args.cents > MOST_TOKEN_CENTS) {
      throw new ConvexError("What tokens cost is a whole number of cents.");
    }
    if (args.cents === 0) return null;
    await ctx.db.insert("tokenSpend", {
      person: args.person,
      request: plan.request._id,
      cents: args.cents,
      at: Date.now(),
    });
    return null;
  },
});

/**
 * Which way in this deployment is, for the tools: on the hosted service a plan names no cap and
 * no price by the hour, since the records price it and set what it may spend (place.ts,
 * `modeOf`).
 */
export const modeFor = forTheDoctor(
  serverQuery({
    args: { person: v.string() },
    returns: v.union(v.literal("hosted"), v.literal("self-run")),
    handler: async () => modeOf(),
  }),
  NAMES_NO_MODEL,
);
