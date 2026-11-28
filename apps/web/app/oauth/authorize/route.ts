// Where an agent's program sends the person's browser to be let in (RFC 6749 section 4.1,
// with PKCE, RFC 8707's resource and RFC 9207's iss). It reads the request, fetches a
// client's own document where the client is named by one, asks the records, and sends
// the browser to the window's page that asks the person. Until the client and where it
// answers are proven, a fault is shown here as a page and sent nowhere.

import { api } from "@lobotoroboto/convex/api";
import { convexAsServer } from "@/lib/server/as-server";
import {
  type Document,
  elsewhere,
  faultPage,
  fetchDocument,
  fingerprint,
  namesADocument,
  once,
  originsOf,
  secret,
} from "@/lib/server/oauth";

export const dynamic = "force-dynamic";

export async function GET(request: Request): Promise<Response> {
  const own = originsOf(request);
  if (!own) return elsewhere();
  const read = once(new URL(request.url).searchParams);
  if (!read) return faultPage("A part of the request was given twice.");
  const client = read.get("client_id");
  const redirect = read.get("redirect_uri");
  if (!client) return faultPage("The request does not say which client asks.");
  if (!redirect) return faultPage("The request does not say where the client answers.");
  let document: Extract<Document, { document: unknown }>["document"] | undefined;
  if (namesADocument(client)) {
    const fetched = await fetchDocument(client);
    if ("fault" in fetched) return faultPage(fetched.fault);
    document = fetched.document;
  }
  const { issuer, door } = own;
  // The request's address in the window. Only its fingerprint is kept.
  const handle = secret("");
  const asked = await (await convexAsServer()).mutation(api.agents.ask, {
    handle: fingerprint(handle),
    client,
    document,
    redirect,
    responseType: read.get("response_type"),
    challenge: read.get("code_challenge"),
    method: read.get("code_challenge_method"),
    state: read.get("state"),
    resource: read.get("resource"),
    scope: read.get("scope"),
    door,
    issuer,
  });
  if ("page" in asked) return faultPage(asked.page);
  const to = "back" in asked ? asked.back : `${issuer}/connect/${handle}`;
  return new Response(null, {
    status: 302,
    headers: { Location: to, "Cache-Control": "no-store", "Referrer-Policy": "no-referrer" },
  });
}
