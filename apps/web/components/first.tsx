"use client";

// The window's public face, where a person signs in (the owner's north, 2026-11-30: change
// control for AI models). Left, in the gutter and never centred: the mark once, the north,
// what it means in one line, the kinds of model in a note's ink, three things it gives, the one main button, and what signing in
// lets it see. Beside it, a short history in the window's own style: one change as the person
// will read it, the product shown and not described. Whoever is signed in is in the window:
// there is no second step.

import { Button } from "@ui-sdk/react/button";
import { Timeline } from "@ui-sdk/react/timeline";
import Link from "next/link";
import { useState } from "react";
import { Bare } from "@/components/bare";
import { CommitNode } from "@/components/chain";
import { Beat, InHistory } from "@/components/history";
import { Check } from "@/components/icons";
import * as L from "@/components/looks";
import { Mark } from "@/components/mark";
import { onThisComputer } from "@/lib/agent";
import { authClient } from "@/lib/auth-client";
import { engineIsAJob } from "@/lib/engine-on";

/** The three things it gives, each a line with a mark. */
const CLAIMS = [
  "Tests in plain words",
  "Git's commands, in your agent",
  "An audit trail you can share",
];

/** The kinds of model it fine-tunes, said once, in a note's ink (docs/design.md, section 8). */
const KINDS =
  "Language, vision-language, embeddings and ranking, classifiers, speech both ways, image generation and editing, video, forecasting, a robot's policy: any model LoRA can fine-tune.";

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
    <Bare
      says={
        cloud
          ? "Free for one model. Training runs on your own Hugging Face GPU."
          : "Free for one model. Training runs on this computer."
      }
    >
      <title>LobotoRoboto</title>
      <div className={L.landing}>
        <section className={L.landingSay}>
          <Mark size="4.5rem" className={L.markLanding} />
          <h1 className={L.north}>Change control for AI models.</h1>
          <p>Your agent changes the model. LobotoRoboto proves the change is safe.</p>
          <p className={L.fine}>{KINDS}</p>
          <ul className={L.claims}>
            {CLAIMS.map((claim) => (
              <li key={claim} className={L.claim}>
                <Check className={L.claimMark} />
                {claim}
              </li>
            ))}
          </ul>
          <p>Moving off OpenAI fine-tuning? Prove your new model behaves the same.</p>
          <Button className={L.btnBlue} onClick={signIn}>
            Sign in with Hugging Face
          </Button>
          <div className={L.lines}>
            <p className={L.fine}>
              {cloud
                ? "Hugging Face asks you to agree first: LobotoRoboto sees your name, opens the models you can open, runs GPUs it bills you for by the minute, and keeps your models' working copies. Nothing else."
                : "LobotoRoboto sees your name and picture. Nothing else."}
            </p>
            <p className={L.fine}>
              Once signed in, you read the <Link href="/rules">rules of use</Link> and agree to
              them.
            </p>
          </div>
          {trouble ? (
            <p className={L.trouble} role="alert">
              {onThisComputer(window.location.origin)
                ? "Signing in with Hugging Face is not set up on this computer yet."
                : "Signing in with Hugging Face did not go through. Try again in a moment."}
            </p>
          ) : null}
        </section>
        <Shown />
      </div>
    </Bare>
  );
}

/** One change, as a model's history tells it: the request, the plan, the yes, the commit. */
function Shown() {
  return (
    <div className={L.landingShow}>
      <InHistory.Provider value>
        <Timeline className={L.history} feed aria-label="One change, as its history tells it">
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
          />
        </Timeline>
      </InHistory.Provider>
    </div>
  );
}
