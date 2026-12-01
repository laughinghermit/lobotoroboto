"use client";

// The window's public face, where a person signs in (the owner's north, 2026-11-30: change
// control for AI models). Under the bar, at the page's left gutter and never centred: the
// north, what it means in one line, three things it gives, the one main button with a word
// for whoever moves off OpenAI beside it, what signing in lets it see, and under a fine rule
// the kinds of model, in a note's ink. Beside it, a short history in the window's own style:
// one change as the person will read it, the product shown and not described. Whoever is
// signed in is in the window: there is no second step.

import { KINDS_BRIEF } from "@lobotoroboto/tools/kinds";
import { Button } from "@ui-sdk/react/button";
import { Timeline } from "@ui-sdk/react/timeline";
import Link from "next/link";
import { useState } from "react";
import { CommitNode } from "@/components/chain";
import { Beat, InHistory } from "@/components/history";
import { Check } from "@/components/icons";
import * as L from "@/components/looks";
import { Change } from "@/components/sheets";
import { Title } from "@/components/shell";
import { onThisComputer } from "@/lib/agent";
import { authClient } from "@/lib/auth-client";
import { engineIsAJob } from "@/lib/engine-on";

/** The three things it gives, each a line with a mark. */
const CLAIMS = [
  "Tests in plain words",
  "Git's commands, in your agent",
  "An audit trail you can share",
];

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

  const cloud = engineIsAJob();
  return (
    <div className={L.landing}>
      <Title where={null} />
      <section className={L.landingSay}>
        <h1 className={L.north}>Change control for AI models.</h1>
        <p className={L.lede}>
          Your agent changes the model. LobotoRoboto proves the change is safe.
        </p>
        <ul className={L.claims}>
          {CLAIMS.map((claim) => (
            <li key={claim} className={L.claim}>
              <Check className={L.claimMark} />
              {claim}
            </li>
          ))}
        </ul>
        <div className={L.cta}>
          <Button className={L.btnBlue} onClick={signIn}>
            Sign in with Hugging Face
          </Button>
          <p className={L.ctaSays}>
            Moving off OpenAI fine-tuning? Prove your new model behaves the same.
          </p>
        </div>
        {trouble ? (
          <p className={L.trouble} role="alert">
            {onThisComputer(window.location.origin)
              ? "Signing in with Hugging Face is not set up on this computer yet."
              : "Signing in with Hugging Face did not go through. Try again in a moment."}
          </p>
        ) : null}
        <div className={L.lines}>
          <p className={L.fine}>
            {cloud
              ? "Hugging Face asks you to agree first: LobotoRoboto sees your name, opens the models you can open, runs GPUs it bills you for by the minute, and keeps your models' working copies. Nothing else."
              : "LobotoRoboto sees your name and picture. Nothing else."}
          </p>
          <p className={L.fine}>
            Once signed in, you read the <Link href="/rules">rules of use</Link> and agree to them.
          </p>
        </div>
        <p className={L.kinds}>{KINDS_BRIEF}</p>
      </section>
      <Shown />
    </div>
  );
}

/** One change, as a model's history tells it: the request, the plan, the yes, the commit. */
function Shown() {
  return (
    <div className={L.landingShow}>
      <p id="one-change" className={L.landingLabel}>
        One change, as its history tells it
      </p>
      <InHistory.Provider value>
        <Timeline className={L.history} feed aria-labelledby="one-change">
          <Beat
            kind="you"
            begins
            who="you"
            title="Teach it to write like an encyclopedia."
            quoted
          />
          <Beat who="agent" title="Planned 20 steps, 12 tests, up to $0.50." />
          <Beat kind="you" who="you" title="I approve" quoted />
          <CommitNode
            hash="a1b2c3d"
            did={
              <>
                Fine-tuned on <q>Salesforce/wikitext</q>
              </>
            }
            proof={[
              { mark: "ok", words: "12 tests pass" },
              { mark: "ok", words: "approved by you" },
              { mark: "back", words: "can be reverted" },
            ]}
            tone="ok"
          >
            <Change
              brief
              asked="Tell me about the Eiffel Tower."
              from={{ says: "It's a big tower in Paris!", when: "before" }}
              to={{
                says: "A wrought-iron lattice tower in Paris, completed in 1889.",
                when: "after",
              }}
            />
          </CommitNode>
        </Timeline>
      </InHistory.Provider>
    </div>
  );
}
