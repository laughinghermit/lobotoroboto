# Adding Stripe

How paying works, what exists, and what is left. Stripe is the owner's to add.

The service charges for one change, never a subscription: $149, $499 or $1,499 by the model's
size, paid in full at the yes through Stripe, given back in full where the change fails the tests
agreed with the plan or its job reaches its cap, and never once a change that passed is
delivered. No hold on the card, no deposit, no subscription, no free trial
(`docs/spec.md`, section 10). No Stripe code, package or key is in the repository yet.

What exists:

- **The switch.** Paying holds only where the Convex deployment has `PLAN_LIMIT=on`
  (`packages/convex/convex/place.ts`), which makes it the hosted service. Off, nobody is
  charged and nothing about prices is said. Wherever the engine runs as a job it is set by
  name, `on` or `off`: absent or anything else, every rule that asks it refuses. Where no job
  runs, absent is off. `pnpm run cloud:values` prints it as `PLAN_LIMIT=on-or-off`, which
  refuses until it is replaced, so that pasting its lines never turns a hosted deployment's
  rules off.
- **The records' side** (`packages/convex/convex/payments.ts`): a plan's price, the payment
  taken as its yes, what is owed back and that it was given back, once. Work that spends starts
  only for a change that was paid for and is still open.
- **`checkoutFor`** in `apps/web/lib/server/billing.ts` (no payment service: it answers `null`)
  and **`POST /api/checkout`** (503 "Paying is not set up yet."), for one plan.
- **The prices** are said in one place, `apps/web/lib/tiers.ts`.

To build, in this order:

1. **A checkout for one change.** Fill in `checkoutFor` with a Stripe Checkout Session in
   payment mode (one charge, taken at once) for the plan's price, carrying the plan's id
   (`client_reference_id` and the payment's metadata). The person pays in the window's place
   to ask, and that payment is the yes.
2. **A webhook route**, such as `apps/web/app/api/stripe/route.ts`. It checks Stripe's signature
   on the raw body first and refuses anything that fails. On the session's completion it marks
   the plan paid through `convexAsServer()`, with Stripe's payment id as the reference (never a
   secret). Stripe sends events more than once and out of order: a repeated or older report is
   ignored.
3. **The refund.** When the records say a change failed its tests or reached its cap, the server
   refunds the whole payment through Stripe's refunds, once, and records it.
4. **The switch.** Set `PLAN_LIMIT=on` for the Convex deployment.

Check each Stripe call against Stripe's own documentation when it is written. Vercel's
Marketplace can provision Stripe for the project (`vercel integration add stripe`), with its keys
set as the project's environment variables.
