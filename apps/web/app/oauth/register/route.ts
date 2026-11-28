// Where an agent's program registers itself (RFC 7591), if it does not name itself by a
// document of its own. Every client is a public one: it is given an id, and no secret.
// Registering is open, so the records limit it.

import { api } from "@lobotoroboto/convex/api";
import { convexAsServer } from "@/lib/server/as-server";
import {
  answer,
  elsewhere,
  jsonOf,
  originsOf,
  preflight,
  refusal,
  registrationOf,
  SCOPE,
  secret,
  sourceOf,
} from "@/lib/server/oauth";

export const dynamic = "force-dynamic";

export async function POST(request: Request): Promise<Response> {
  if (!originsOf(request)) return elsewhere();
  const body = await jsonOf(request);
  if (!body) return refusal("invalid_client_metadata", "Send the client's metadata as JSON.");
  const read = registrationOf(body);
  if ("error" in read) return refusal(read.error, read.description);
  const client = secret("lrk_");
  const made = await (await convexAsServer()).mutation(api.agents.register, {
    source: sourceOf(request),
    name: read.name,
    redirects: read.redirects,
    client,
  });
  if ("error" in made) {
    return made.error === "too_many"
      ? refusal("invalid_client_metadata", made.description, 429)
      : refusal(made.error, made.description);
  }
  return answer(
    {
      client_id: made.client,
      client_id_issued_at: Math.floor(Date.now() / 1000),
      client_name: made.name,
      redirect_uris: read.redirects,
      grant_types: ["authorization_code", "refresh_token"],
      response_types: ["code"],
      token_endpoint_auth_method: "none",
      scope: SCOPE,
    },
    201,
  );
}

export const OPTIONS = preflight;
