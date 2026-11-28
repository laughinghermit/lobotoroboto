// Subscribing, from the window: who may ask, and what is answered while paying is not set
// up, and once it is.

import { getFunctionName } from "convex/server";
import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("@/lib/server/auth", () => ({ auth: vi.fn() }));
vi.mock("@/lib/server/origin", () => import("./origin"));
vi.mock("@/lib/server/billing", async () => {
  const actual = await import("./billing");
  return { ...actual, checkoutFor: vi.fn(actual.checkoutFor) };
});

const { auth } = await import("@/lib/server/auth");
const billing = await import("@/lib/server/billing");
const subscribeRoute = await import("../../app/api/subscribe/route");

const SITE = "http://localhost:3000";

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

function posted(origin: string | null = SITE) {
  return new Request(`${SITE}/api/subscribe`, {
    method: "POST",
    headers: origin ? { origin } : {},
  });
}

afterEach(() => {
  vi.mocked(billing.checkoutFor).mockClear();
});

describe("subscribing, from the window", () => {
  it("says that paying is not set up, while the seam answers nothing", async () => {
    const asked = signedIn("ada");
    expect(await billing.checkoutFor("ada")).toBeNull();
    vi.mocked(billing.checkoutFor).mockClear();
    const answer = await subscribeRoute.POST(posted());
    expect(answer.status).toBe(503);
    expect(await answer.json()).toEqual({ refused: "Paying is not set up yet." });
    expect(asked).toEqual(["people:me"]);
  });

  it("hands the signed-in person the checkout made for them", async () => {
    signedIn("ada");
    const made = vi.mocked(billing.checkoutFor);
    made.mockResolvedValueOnce("https://checkout.example/c/abc");
    const answer = await subscribeRoute.POST(posted());
    expect(answer.status).toBe(200);
    expect(await answer.json()).toEqual({ url: "https://checkout.example/c/abc" });
    expect(made.mock.calls).toEqual([["ada"]]);
  });

  it("is refused to another site and to nobody signed in", async () => {
    signedIn("ada");
    const made = vi.mocked(billing.checkoutFor);
    expect((await subscribeRoute.POST(posted("https://elsewhere.example"))).status).toBe(403);
    signedIn(null);
    expect((await subscribeRoute.POST(posted())).status).toBe(401);
    expect(made).not.toHaveBeenCalled();
  });
});
