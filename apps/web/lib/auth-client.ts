// Signing in, from the browser's side: Better Auth, with the part that hands Convex a
// person's token.

import { convexClient } from "@convex-dev/better-auth/client/plugins";
import { createAuthClient } from "better-auth/react";

export const authClient = createAuthClient({ plugins: [convexClient()] });
