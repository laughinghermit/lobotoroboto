// The token address (RFC 6749 section 3.2): the code of a person's yes for the first
// pair, and a refresh token for each next one. Every client is a public one, and proves
// a code with its PKCE verifier. The pair is made here, handed to the agent's program
// once, and sent to the records only as fingerprints.

import { api } from "@lobotoroboto/convex/api";
import { convexAsServer } from "@/lib/server/as-server";
import {
  answer,
  CODE,
  elsewhere,
  fingerprint,
  formOf,
  originsOf,
  preflight,
  REFRESH,
  refusal,
  s256,
  secret,
} from "@/lib/server/oauth";

export const dynamic = "force-dynamic";

type Issued = { scope: string; expiresIn: number } | { error: string; description: string };

export async function POST(request: Request): Promise<Response> {
  if (!originsOf(request)) return elsewhere();
  // A public client sends no secret: whatever comes in this header is not ours.
  if (request.headers.has("authorization")) {
    return refusal("invalid_client", "Clients here are public ones and send no secret.", 401);
  }
  const form = await formOf(request);
  if (!form) {
    return refusal(
      "invalid_request",
      "Send a form, each part once (application/x-www-form-urlencoded).",
    );
  }
  const client = form.get("client_id");
  if (!client) return refusal("invalid_request", "client_id is needed.");
  const access = secret("lra_");
  const refresh = secret("lrr_");
  const convex = await convexAsServer();
  let issued: Issued;
  switch (form.get("grant_type")) {
    case "authorization_code": {
      const code = form.get("code") ?? "";
      const redirect = form.get("redirect_uri");
      const proof = s256(form.get("code_verifier") ?? "");
      if (!redirect) return refusal("invalid_request", "redirect_uri is needed.");
      if (!CODE.test(code) || proof === null) {
        return refusal("invalid_grant", "The code is not good.");
      }
      issued = await convex.mutation(api.agents.exchange, {
        code: fingerprint(code),
        client,
        redirect,
        proof,
        resource: form.get("resource"),
        access: fingerprint(access),
        refresh: fingerprint(refresh),
      });
      break;
    }
    case "refresh_token": {
      const shown = form.get("refresh_token") ?? "";
      if (!REFRESH.test(shown)) return refusal("invalid_grant", "The refresh token is not good.");
      issued = await convex.mutation(api.agents.renew, {
        refresh: fingerprint(shown),
        client,
        resource: form.get("resource"),
        scope: form.get("scope"),
        access: fingerprint(access),
        next: fingerprint(refresh),
      });
      break;
    }
    default:
      return refusal("unsupported_grant_type", "Only authorization_code and refresh_token.");
  }
  if ("error" in issued) return refusal(issued.error, issued.description);
  return answer({
    access_token: access,
    token_type: "Bearer",
    expires_in: issued.expiresIn,
    refresh_token: refresh,
    scope: issued.scope,
  });
}

export const OPTIONS = preflight;
