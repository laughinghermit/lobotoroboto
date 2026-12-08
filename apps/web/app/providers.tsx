"use client";

import { ConvexBetterAuthProvider } from "@convex-dev/better-auth/react";
import { ConvexReactClient } from "convex/react";
import { type ReactNode, useState } from "react";
import { Caught } from "@/components/caught";
import { Lockup } from "@/components/lockup";
import { authClient } from "@/lib/auth-client";

const address = process.env.NEXT_PUBLIC_CONVEX_URL;

/** Gives every page the records in Convex, live, as the person who is signed in. */
export function Providers({ children }: { children: ReactNode }) {
  // A refusal of the records is told to the person in the page, in the records' own
  // sentence. The client does not also print it as an error: while the app is developed,
  // Next.js opens a box of its own on top of the window for every printed error.
  const [convex] = useState(() =>
    address ? new ConvexReactClient(address, { logger: false }) : null,
  );
  if (!convex) {
    return (
      <main className="flex min-h-svh flex-col items-center justify-center gap-6 bg-background px-6 text-center">
        <title>Not set up · LobotoRoboto</title>
        <Lockup large />
        <p className="max-w-[68ch] text-muted-foreground">
          This computer is not set up yet. Run{" "}
          <code className="rounded-sm border bg-muted px-1 font-mono text-[0.875em]">
            pnpm run setup:local
          </code>
          , then start it again.
        </p>
      </main>
    );
  }
  return (
    <ConvexBetterAuthProvider client={convex} authClient={authClient}>
      <Caught>{children}</Caught>
    </ConvexBetterAuthProvider>
  );
}
