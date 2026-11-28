// Revoking a token (RFC 7009): the agent that holds it is shut out. The answer is the
// same whether the token was known or not.

import { api } from "@lobotoroboto/convex/api";
import { convexAsServer } from "@/lib/server/as-server";
import {
  ACCESS,
  CORS,
  elsewhere,
  fingerprint,
  formOf,
  originsOf,
  preflight,
  REFRESH,
  refusal,
} from "@/lib/server/oauth";

export const dynamic = "force-dynamic";

export async function POST(request: Request): Promise<Response> {
  if (!originsOf(request)) return elsewhere();
  const form = await formOf(request);
  const token = form?.get("token");
  if (!form || !token) return refusal("invalid_request", "token is needed, in a form.");
  if (ACCESS.test(token) || REFRESH.test(token)) {
    await (await convexAsServer()).mutation(api.agents.revoke, {
      token: fingerprint(token),
      client: form.get("client_id"),
    });
  }
  return new Response(null, { status: 200, headers: { "Cache-Control": "no-store", ...CORS } });
}

export const OPTIONS = preflight;
