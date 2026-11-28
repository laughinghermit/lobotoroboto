// Where paying for the hosted service is set up: the one seam the owner fills in when
// Stripe is added (docs/adding-stripe.md). Nothing here takes a payment yet.
//
// The plan and its rule are in Convex (packages/convex/convex/subscriptions.ts): one model
// free, then $15 a month. What a payment service reports reaches the records through one
// function of the server's side, `subscriptions.set`, and nowhere else.

/** What the window is told while paying is not set up. */
export const NOT_SET_UP = "Paying is not set up yet.";

/**
 * Where the signed-in person goes to subscribe: the address of a hosted checkout page for
 * the one subscription of $15 a month, made for this person alone. It has to carry their
 * account's name in the records (`person`) so that, once they have paid, the payment
 * service's webhook can report it with `subscriptions.set({ person, state: "paid", until,
 * reference })`: `until` is the end of the paid period in milliseconds, and `reference`
 * the service's own name for the subscription, never a secret.
 *
 * It answers `null` while paying is not set up: the route then says so.
 */
export async function checkoutFor(person: string): Promise<string | null> {
  void person;
  return null;
}
