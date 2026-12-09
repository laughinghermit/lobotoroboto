// Paying for one plan, from the window: who may ask, and what is answered while paying is not
// set up, and once it is. And the stand-in for the payment service.

import { getFunctionName } from "convex/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Payments } from "./billing";

vi.mock("@/lib/server/auth", () => ({ auth: vi.fn() }));
vi.mock("@/lib/server/origin", () => import("./origin"));
vi.mock("@/lib/server/billing", async () => {
  const actual = await import("./billing");
  return { ...actual, checkoutFor: vi.fn(actual.checkoutFor) };
});

const { auth } = await import("@/lib/server/auth");
const billing = await import("@/lib/server/billing");
const checkoutRoute = await import("../../app/api/checkout/route");

const SITE = "http://localhost:3000";
const PLAN = "k17a2b3c4d5e6f7g8h9j0k1m2n3p4q5r";

function signedIn(person: string | null) {
  const asked: string[] = [];
  vi.mocked(auth).mockReturnValue({
    fetchAuthQuery: vi.fn(async (reference: never) => {
      asked.push(getFunctionName(reference));
      if (person === null) throw new Error("Sign in first.");
      return { id: person };
    }),
  } as never);
  return asked;
}

function posted(origin: string | null = SITE, body: unknown = { request: PLAN }) {
  return new Request(`${SITE}/api/checkout`, {
    method: "POST",
    headers: origin ? { origin, "content-type": "application/json" } : {},
    body: JSON.stringify(body),
  });
}

afterEach(() => {
  vi.mocked(billing.checkoutFor).mockClear();
});

describe("paying for one plan, from the window", () => {
  it("says that paying is not set up, while the seam answers nothing", async () => {
    const asked = signedIn("ada");
    expect(await billing.checkoutFor("ada", PLAN)).toBeNull();
    vi.mocked(billing.checkoutFor).mockClear();
    const answer = await checkoutRoute.POST(posted());
    expect(answer.status).toBe(503);
    expect(await answer.json()).toEqual({ refused: "Paying is not set up yet." });
    expect(asked).toEqual(["people:me"]);
  });

  it("hands the signed-in person the checkout made for their plan", async () => {
    signedIn("ada");
    const made = vi.mocked(billing.checkoutFor);
    made.mockResolvedValueOnce("https://checkout.example/c/abc");
    const answer = await checkoutRoute.POST(posted());
    expect(answer.status).toBe(200);
    expect(await answer.json()).toEqual({ url: "https://checkout.example/c/abc" });
    expect(made.mock.calls).toEqual([["ada", PLAN]]);
  });

  it("is refused to another site, to nobody signed in, and for no plan", async () => {
    signedIn("ada");
    const made = vi.mocked(billing.checkoutFor);
    expect((await checkoutRoute.POST(posted("https://elsewhere.example"))).status).toBe(403);
    expect((await checkoutRoute.POST(posted(SITE, {}))).status).toBe(400);
    expect((await checkoutRoute.POST(posted(SITE, { request: "x".repeat(101) }))).status).toBe(400);
    signedIn(null);
    expect((await checkoutRoute.POST(posted())).status).toBe(401);
    expect(made).not.toHaveBeenCalled();
  });
});

describe("the payments of a deployment", () => {
  it("are none until Stripe is added: no checkout, and nothing given back", async () => {
    const none: Payments = billing.payments();
    expect(await none.checkout({ person: "ada", request: PLAN, price: 149_00 })).toBeNull();
    await expect(none.refund({ reference: "pi_1", amount: 149_00 })).rejects.toThrow(
      billing.NOT_SET_UP,
    );
  });

  it("have a stand-in that gives a payment back once, whatever it is asked", async () => {
    const double = billing.paymentsDouble();
    const asAdapter: Payments = double;
    const plan = { person: "ada", request: PLAN, price: 149_00 };
    expect(await asAdapter.checkout(plan)).toBe(`https://checkout.invalid/${PLAN}`);
    const report = double.paid(plan, 1_000);
    expect(report).toMatchObject({ person: "ada", request: PLAN, amount: 149_00, at: 1_000 });
    expect(report.reference).toMatch(/^pi_double_/);
    expect(report.event).toMatch(/^evt_double_/);
    const owed = { reference: report.reference, amount: report.amount };
    const first = await asAdapter.refund(owed);
    expect(await asAdapter.refund(owed)).toEqual(first);
    expect(double.refunds.size).toBe(1);
  });
});
