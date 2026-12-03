"use client";

// Signing in, which is Hugging Face's own: no password, no email and no code. The one button
// that signs in is written here once (`SignInButton`), and the landing page and the sign-in
// page both use it. The sign-in page stands at `/sign-in` and, in place, wherever a page needs
// a person signed in: one heading, one sentence, the button, what Hugging Face will ask them to
// agree to, and the link to the rules of use. Signing in brings them back where they were.

import { Button } from "@ui-sdk/react/button";
import Link from "next/link";
import { useState } from "react";
import * as L from "@/components/looks";
import { Head } from "@/components/page";
import { Title } from "@/components/shell";
import { onThisComputer } from "@/lib/agent";
import { authClient } from "@/lib/auth-client";
import { THE_PERSONS } from "@/lib/bridge";
import { engineIsAJob } from "@/lib/engine-on";

/**
 * The one button that signs in, with what is said where it did not go through. `back` is
 * where the person comes back to once signed in: a page of the window's own that sets it,
 * never anything read from an address's query.
 */
export function SignInButton({ back = "/" }: { back?: `/${string}` }) {
  const [trouble, setTrouble] = useState(false);

  async function signIn() {
    setTrouble(false);
    const { error } = await authClient.signIn.social({
      provider: "huggingface",
      callbackURL: back,
    });
    if (error) setTrouble(true);
  }

  return (
    <>
      <Button className={L.btnBlue} data-agent-confirm={THE_PERSONS.signIn} onClick={signIn}>
        Sign in with Hugging Face
      </Button>
      {trouble ? (
        <p className={L.trouble} role="alert">
          {onThisComputer(window.location.origin)
            ? "Signing in with Hugging Face is not set up on this computer yet."
            : "Signing in with Hugging Face did not go through. Try again in a moment."}
        </p>
      ) : null}
    </>
  );
}

/** Once signed in, the rules come first: said under every way to sign in. */
export function RulesFirst() {
  return (
    <p className={L.fine}>
      Once signed in, you read the <Link href="/rules">rules of use</Link> and agree to them.
    </p>
  );
}

/** The sign-in page. */
export function SignIn({ back = "/" }: { back?: `/${string}` }) {
  return (
    <div className={L.signInPage}>
      <Title where="Sign in" />
      <div className={L.signInHead}>
        <Head title="Sign in">
          <p className={L.headSays}>
            Sign in with your Hugging Face account to work on AI models like a repo, every change
            tested, approved by you and undoable, with a record anyone can audit.
          </p>
        </Head>
      </div>
      <div className={L.signInWay}>
        <SignInButton back={back} />
        <div className={L.lines}>
          <p className={L.fine}>
            {engineIsAJob()
              ? "Hugging Face asks you to agree first: LobotoRoboto sees your name, opens the models you can open, runs GPUs it bills you for by the minute, and keeps your models' working copies. Nothing else."
              : "LobotoRoboto sees your name and picture. Nothing else."}
          </p>
          <RulesFirst />
        </div>
      </div>
    </div>
  );
}
