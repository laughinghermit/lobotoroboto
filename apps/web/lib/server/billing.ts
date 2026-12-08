// Where paying for a change on the hosted service is set up: the one seam the owner fills in
// when Stripe is added (docs/adding-stripe.md). Nothing here takes a payment yet.
//
// One price for one change, paid in full at the yes, which the payment is (docs/spec.md,
// sections 6 and 10). The rules are in Convex (packages/convex/convex/payments.ts): what a
// checkout is made of (`payments.checkoutFor`), a payment as the payment service reports it
// (`payments.paidFor`), what is owed back (`payments.owedBackFor`) and that it was given back
// (`payments.refundedFor`). This side only moves money, through an adapter, and reports back.
// All of it stands behind `PLAN_LIMIT`: off, the records take no payment and owe nothing.

/** What the window is told while paying is not set up. */
export const NOT_SET_UP = "Paying is not set up yet.";

/** One plan to pay for, as the records make its checkout (`payments.checkoutFor`). */
export type Checkout = {
  /** Whose plan it is: their account's name in the records. */
  person: string;
  /** The plan's yes: the training's request, whose text is the plan. */
  request: string;
  /** Its price, in cents. */
  price: number;
};

/** A payment to give back, as the records owe it (`payments.owedBackFor`). */
export type OwedBack = {
  /** The payment service's own id for the payment: never a secret. */
  reference: string;
  /** The whole of it, in cents. */
  amount: number;
};

/**
 * What takes a payment and gives it back: Stripe, once the owner adds it, or the test double.
 *
 * - `checkout` makes a hosted checkout page for one plan, in payment mode (one charge, taken at
 *   once, no hold), carrying the plan's request and the person, so that the payment service's
 *   report can be written down with `payments.paidFor({ person, request, reference, amount,
 *   event, at })`. Nothing, while paying is not set up.
 * - `refund` gives back the whole of one payment, once: asked again for the same payment, it
 *   gives back nothing more and answers the same refund (Stripe: an idempotency key made from
 *   the payment's reference). Its answer is written down with `payments.refundedFor`.
 */
export interface Payments {
  checkout(plan: Checkout): Promise<string | null>;
  refund(payment: OwedBack): Promise<{ reference: string }>;
}

/** No payments: what the hosted service has until Stripe is added. */
export const NO_PAYMENTS: Payments = {
  checkout: async () => null,
  refund: async () => {
    throw new Error(NOT_SET_UP);
  },
};

/**
 * A stand-in for the payment service, for tests and for a whole run on one computer with no
 * money moved: a checkout is a made-up address, each refund is made once for a payment and
 * answered the same after. `paid` makes the report the payment service would send.
 */
export function paymentsDouble() {
  const refunds = new Map<string, { reference: string; amount: number }>();
  let made = 0;
  return {
    async checkout(plan: Checkout): Promise<string | null> {
      return `https://checkout.invalid/${encodeURIComponent(plan.request)}`;
    },
    async refund(payment: OwedBack): Promise<{ reference: string }> {
      const earlier = refunds.get(payment.reference);
      if (earlier) return { reference: earlier.reference };
      made++;
      const reference = `re_double_${made}`;
      refunds.set(payment.reference, { reference, amount: payment.amount });
      return { reference };
    },
    /** The report of a payment of a plan, as `payments.paidFor` takes it. */
    paid(plan: Checkout, at: number) {
      made++;
      return {
        person: plan.person,
        request: plan.request,
        reference: `pi_double_${made}`,
        amount: plan.price,
        event: `evt_double_${made}`,
        at,
      };
    },
    /** What was given back, by the payment it gave back. */
    refunds,
  };
}

/** The payments of this deployment. Stripe's, once the owner adds it. */
export function payments(): Payments {
  return NO_PAYMENTS;
}

/**
 * Where the signed-in person goes to pay for one plan of theirs: the address of a checkout page
 * for that plan's price (`Checkout`), made from what the records say it is made of
 * (`payments.checkoutFor`, which refuses what is not theirs to pay, off the hosted service and
 * while another change of theirs is open). It answers `null` while paying is not set up: the
 * route then says so.
 */
export async function checkoutFor(person: string, request: string): Promise<string | null> {
  void person;
  void request;
  return null;
}
