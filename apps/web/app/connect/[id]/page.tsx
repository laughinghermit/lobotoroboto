"use client";

// The window's page where a person lets an agent in. An agent's program sent their
// browser here; whoever is not signed in signs in first, and comes back to it. Whoever has
// not agreed to the rules of use as they stand reads them and agrees first, here, and the
// question of letting the agent in then stands in their place.

import { Authenticated, Unauthenticated } from "convex/react";
import { useParams } from "next/navigation";
import { Agreed } from "@/components/agree";
import { Connect } from "@/components/connect";
import { SignIn } from "@/components/first";

// A request's address in the window, as app/oauth/authorize makes it: 43 letters.
const HANDLE = /^[A-Za-z0-9_-]{43}$/;

export default function ConnectPage() {
  const { id } = useParams<{ id: string }>();
  const handle = HANDLE.test(id) ? id : "";
  return (
    <>
      <Unauthenticated>
        <SignIn back={handle ? `/connect/${handle}` : "/"} />
      </Unauthenticated>
      <Authenticated>
        <Agreed>
          <Connect handle={handle} />
        </Agreed>
      </Authenticated>
    </>
  );
}
