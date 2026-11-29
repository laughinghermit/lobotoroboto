"use client";

// The first moment, one thing on the screen: signing in. Whoever is signed in is in the
// window: there is no second step.

import { Button } from "@ui-sdk/react/button";
import Link from "next/link";
import { useState } from "react";
import * as L from "@/components/looks";
import { Mark } from "@/components/mark";
import { onThisComputer } from "@/lib/agent";
import { authClient } from "@/lib/auth-client";
import { engineIsAJob } from "@/lib/engine-on";

/**
 * Signing in. `back` is where the person comes back to once signed in: a page of the
 * window's own that sets it, never anything read from an address's query.
 */
export function SignIn({ back = "/" }: { back?: `/${string}` }) {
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
    <main className={L.loneWhole}>
      <title>LobotoRoboto</title>
      <div>
        <Mark size="8em" className={L.markLone} />
        <h1 className={L.word}>LobotoRoboto</h1>
        <p className={L.tell}>Teach an open AI model, with a record of every change.</p>
        <Button className={L.btnBlue} onClick={signIn}>
          Sign in with Hugging Face
        </Button>
        {engineIsAJob() ? (
          // Where the engine runs in the person's own account, a sign-in asks for more
          // than a name. It is said as one short list, each line a thing LobotoRoboto can
          // then do there, in the person's own terms: a list is read at a glance, and a
          // paragraph is not. Hugging Face's own page lists the same before they agree, and
          // it is the one consent: nothing later asks for more (docs/design.md, "Consent").
          <>
            {/* What a person needs, said before what signing in allows. */}
            <p className={L.fineLone}>
              You need a Hugging Face account, and a way to pay there for GPU time. A change to a
              small model costs a few cents.
            </p>
            <div className={L.can}>
              <p className={L.fineCan}>In your Hugging Face account, LobotoRoboto can:</p>
              <ul className={L.canGroup}>
                <li className={L.canRow}>See your name and picture</li>
                <li className={L.canRow}>Open gated models you have access to</li>
                <li className={L.canRow}>Open your private models</li>
                <li className={L.canRow}>
                  Run a GPU for your models, which Hugging Face bills to you by the minute
                </li>
                <li className={L.canRow}>
                  Keep your models' working copies, and post a model when you say so
                </li>
              </ul>
              <p className={L.fineCan}>Nothing else. Hugging Face asks you to agree first.</p>
            </div>
          </>
        ) : (
          <p className={L.fineLone}>LobotoRoboto sees your name and picture. Nothing else.</p>
        )}
        <p className={L.fineLone}>
          Once signed in, you read the <Link href="/rules">rules of use</Link> and agree to them.
        </p>
        {trouble ? (
          <p className={L.trouble} role="alert">
            {onThisComputer(window.location.origin)
              ? "Signing in with Hugging Face is not set up on this computer yet."
              : "Signing in with Hugging Face did not go through. Try again in a moment."}
          </p>
        ) : null}
      </div>
    </main>
  );
}
