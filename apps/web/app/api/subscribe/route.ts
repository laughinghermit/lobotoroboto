// Subscribing, from the window: the signed-in person is handed the address of a checkout
// page made for them (lib/server/billing.ts). Subscribing is the person's own, in a
// browser: no tool of their agent's reaches it. Whether they paid is what the payment
// service reports to the records, and nothing this route says.

import { api } from "@lobotoroboto/convex/api";
import { auth } from "@/lib/server/auth";
import { checkoutFor, NOT_SET_UP } from "@/lib/server/billing";
import { fromElsewhere } from "@/lib/server/origin";

export async function POST(request: Request): Promise<Response> {
  const elsewhere = fromElsewhere(request);
  if (elsewhere) return elsewhere;
  let person: string;
  try {
    person = (await auth().fetchAuthQuery(api.people.me, {})).id;
  } catch {
    return new Response(null, { status: 401 });
  }
  const url = await checkoutFor(person);
  if (url === null) return Response.json({ refused: NOT_SET_UP }, { status: 503 });
  return Response.json({ url });
}
