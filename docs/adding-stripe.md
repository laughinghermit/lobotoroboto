# Adding Stripe

What is built around paying, and the three steps that are left.

The plan is one model free, then $15 a month. Everything around paying is built. No
Stripe code, package or key is in the repository yet.

What exists:

- **The switch.** The limit holds only where the Convex deployment has `PLAN_LIMIT=on`
  (`packages/convex/convex/place.ts`). Off, the default, nobody is limited and nothing
  about plans is said.
- **The table.** `subscriptions`: one row for a person, `{ person, state: "paid" |
  "ended", until, reference, at }`. The rule is in `packages/convex/convex/subscriptions.ts`.
- **`subscriptions.set`**, a mutation for the server's side,
  `{ person, state, until, reference, at }`, which answers `{ taken }`. It is the only
  thing that writes the table. `until` is when the paid period ends, in milliseconds:
  required with `state: "paid"`, and `null` is allowed only with `"ended"`. `at` is when
  the reported thing happened, in milliseconds, as Stripe says. Stripe sends events more
  than once and out of order, so a report older than the one held is ignored
  (`taken: false`), and so is one for a person whose account is being deleted or is gone.
  `reference` is Stripe's id for the subscription, never a secret.
- **`checkoutFor(person)`**, in `apps/web/lib/server/billing.ts`. It answers `null` today.
- **`POST /api/subscribe`**, for the signed-in person in the window. It answers
  `{ url }`, or 503 with `{ refused: "Paying is not set up yet." }` while `checkoutFor`
  answers `null`.

To add:

1. **A checkout.** Fill in `checkoutFor` so it makes a Stripe Checkout Session in
   subscription mode, for one price of $15 a month, and carries the person's id (for
   example as `client_reference_id`, and in the subscription's metadata). It answers the
   session's `url`.
2. **A webhook route**, such as `apps/web/app/api/stripe/route.ts`. It checks Stripe's
   signature on the raw body first and refuses anything that fails. Then, for the
   subscription's events, it calls `subscriptions.set` through `convexAsServer()` with
   the person's id, `state: "paid"` while the subscription is active and `"ended"` once
   it is not, `until` set to the end of the current period in milliseconds (always, with
   `"paid"`), `at` set to the event's `created` time in milliseconds (Stripe gives
   seconds: times 1000), and the subscription's id as `reference`.
3. **The switch.** Set `PLAN_LIMIT=on` for the Convex deployment.

Vercel's Marketplace can provision Stripe for the project (`vercel integration add
stripe`), with its keys set as the project's environment variables.
