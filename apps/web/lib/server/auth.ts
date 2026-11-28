// Better Auth, from the window's server: the addresses for signing in, and Convex as the
// person who is signed in to this browser.

import { convexBetterAuthNextJs } from "@convex-dev/better-auth/nextjs";
import { need } from "./env";

let made: ReturnType<typeof convexBetterAuthNextJs> | undefined;

// Made on the first call, not when the app is built: the addresses are this computer's.
export function auth() {
  made ??= convexBetterAuthNextJs({
    convexUrl: need("NEXT_PUBLIC_CONVEX_URL"),
    convexSiteUrl: need("NEXT_PUBLIC_CONVEX_SITE_URL"),
  });
  return made;
}
