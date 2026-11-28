// Where the door says who signs an agent in (RFC 9728), at the root of the site. The same
// document stands at the sub-path form, beside the door's own path.

import { metadataCorsOptionsRequestHandler, protectedResourceHandler } from "mcp-handler";
import { elsewhere, originsOf } from "@/lib/server/oauth";

export const dynamic = "force-dynamic";

/** The door's metadata: the door's own address, and this site as who signs in. */
export function GET(request: Request): Response {
  const own = originsOf(request);
  if (!own) return elsewhere();
  const { issuer, door } = own;
  return protectedResourceHandler({ authServerUrls: [issuer], resourceUrl: door })(request);
}

export const OPTIONS = metadataCorsOptionsRequestHandler();
