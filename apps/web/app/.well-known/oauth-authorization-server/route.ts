// What the authorization server says of itself (RFC 8414): LobotoRoboto's own app signs
// an agent in, under the person's own yes in the window.

import {
  answer,
  authorizationServerMetadata,
  elsewhere,
  originsOf,
  preflight,
} from "@/lib/server/oauth";

export const dynamic = "force-dynamic";

export function GET(request: Request): Response {
  const own = originsOf(request);
  return own ? answer(authorizationServerMetadata(own.issuer)) : elsewhere();
}

export const OPTIONS = preflight;
