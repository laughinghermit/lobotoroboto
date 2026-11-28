// Whether a request that acts for the signed-in person came from the window itself.
//
// A browser sends the person's sign-in with every request to this site, whichever site
// made it. So a page elsewhere could have the person's browser press for them: stop a
// GPU, start a check-up, post a model. A browser also says, in `Origin`, which site made a
// request, and a page cannot change that. Every route that acts for the signed-in person
// refuses one that names another site. A request that names none was not made by a page.

/** The sites the window is served from: the one asked now, and the one it is known by. */
function ownSites(request: Request): Set<string> {
  const own = new Set([new URL(request.url).origin]);
  const site = process.env.NEXT_PUBLIC_SITE_URL;
  if (site) {
    try {
      own.add(new URL(site).origin);
    } catch {
      // A setting that is no address names no site.
    }
  }
  return own;
}

/** A refusal for a request that another site made, or nothing for one the window made. */
export function fromElsewhere(request: Request): Response | null {
  const origin = request.headers.get("origin");
  if (origin === null) return null;
  return ownSites(request).has(origin) ? null : new Response(null, { status: 403 });
}
