// Paying for one plan, from the window's place to ask: the signed-in person is handed the
// address of a checkout page for that plan's price (lib/server/billing.ts). The payment is the
// yes to the plan, and it is the person's own, in a browser: no tool of their agent's reaches
// it. Whether they paid is what the payment service reports to the records, and nothing this
// route says.

import { api } from "@lobotoroboto/convex/api";
import { auth } from "@/lib/server/auth";
import { checkoutFor, NOT_SET_UP } from "@/lib/server/billing";
import { fromElsewhere } from "@/lib/server/origin";

/** The longest name of a plan's request that is read. */
const LONGEST_REQUEST = 100;

export async function POST(request: Request): Promise<Response> {
  const elsewhere = fromElsewhere(request);
  if (elsewhere) return elsewhere;
  let person: string;
  try {
    person = (await auth().fetchAuthQuery(api.people.me, {})).id;
  } catch {
    return new Response(null, { status: 401 });
  }
  const body = (await request.json().catch(() => null)) as { request?: unknown } | null;
  const plan = body?.request;
  if (typeof plan !== "string" || plan.length === 0 || plan.length > LONGEST_REQUEST) {
    return new Response(null, { status: 400 });
  }
  const url = await checkoutFor(person, plan);
  if (url === null) return Response.json({ refused: NOT_SET_UP }, { status: 503 });
  return Response.json({ url });
}
