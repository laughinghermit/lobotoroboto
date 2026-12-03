"use client";

// The landing page: `/` for whoever is not signed in (the owner's word, 2026-12-02:
// "Lobotoroboto needs a landing page"). One page that scrolls as one under the bar, in the
// window's own look. Its top is the first screen and the page's one telling of a change: its
// three values in the owner's order (2026-12-02: work on a model together like a repo, change
// control, auditability), the one main button with a word for whoever moves off OpenAI beside
// it, and beside them one change as its history tells it. Beneath, nothing says it
// again (the owner's word, 2026-12-02: "a lot of redundancy ... not easy to understand at a
// glance"): one row of four close-ups of the real window, each one thing large enough to read at
// once, with a caption, the last leading to a sample report; then who it is for, which AI, and
// that it is yours and open, side by side; the three tiers (lib/tiers.ts), the hosted two coming
// soon; where the name comes from; and the same button again. The close-ups are taken by
// `e2e/shots.ts` with a made-up team. Nothing here is pressed but the button that signs in, and
// nothing is said as done that is not true today.

import { KINDS_BRIEF } from "@lobotoroboto/tools/kinds";
import { Timeline } from "@ui-sdk/react/timeline";
import Image, { type StaticImageData } from "next/image";
import Link from "next/link";
import type { ReactNode } from "react";
import { CommitNode } from "@/components/chain";
import { RulesFirst, SignInButton } from "@/components/first";
import { Beat, InHistory } from "@/components/history";
import * as L from "@/components/looks";
import { Change } from "@/components/sheets";
import { Title } from "@/components/shell";
import { TIERS, UNTIL_THEN } from "@/lib/tiers";
import clientShot from "@/public/landing/client.webp";
import testedShot from "@/public/landing/tested.webp";
import undoShot from "@/public/landing/undo.webp";
import yesShot from "@/public/landing/yes.webp";

/** The four close-ups, in the order a change goes: each a picture, its caption, its words. */
const GLANCE: { shot: StaticImageData; caption: string; alt: string; more?: ReactNode }[] = [
  {
    shot: yesShot,
    caption: "Nothing changes without your yes.",
    alt: "A model's history: You, “I approve”, then the commit it made, with 3 tests pass, approved by you, and can be reverted.",
  },
  {
    shot: testedShot,
    caption: "Tested before and after.",
    alt: "Two tests of a change report, each marked passes: “It still says Paris is the capital of France.” and “It still names Berlin as the capital of Germany.”",
  },
  {
    shot: undoShot,
    caption: "Any change can be undone.",
    alt: "A model's history: You, “Yes, revert it”, then the revert as a commit of its own, which restored all 32 layers, approved by you.",
  },
  {
    shot: clientShot,
    caption: "A report your client can open.",
    alt: "The head of a change report: the model's name, and “A change report, read-only. It shows LobotoRoboto's records as they stand now.”",
    more: <Link href="/report/sample">Open a sample report</Link>,
  },
];

/** The code's own address on GitHub, where the build names it. */
const REPOSITORY = /^[\w.-]+\/[\w.-]+$/.test(process.env.NEXT_PUBLIC_REPOSITORY ?? "")
  ? `https://github.com/${process.env.NEXT_PUBLIC_REPOSITORY}`
  : null;

export function Landing() {
  return (
    <div className={L.landingPage}>
      <Title where={null} />
      <div className={L.landing}>
        <section className={L.landingSay} aria-labelledby="north">
          <div className={L.northWith}>
            <p className={L.kicker}>Change control for AI models.</p>
            <h1 id="north" className={L.north}>
              Work on AI models like a repo.
            </h1>
          </div>
          <p className={L.lede}>
            Your team fine-tunes a model's weights the way it works on code: branch, commit, review,
            merge, revert. Every change is tested, approved by you, and can be undone, and leaves a
            record anyone can audit.
          </p>
          <div className={L.cta}>
            <SignInButton />
            <p className={L.ctaSays}>
              Moving off OpenAI fine-tuning? Prove your new model behaves the same.
            </p>
          </div>
        </section>
        <Shown />
      </div>

      <section className={L.glance} aria-label="What it proves">
        {GLANCE.map((each) => (
          <figure key={each.caption} className={L.glanceItem}>
            <Image
              src={each.shot}
              alt={each.alt}
              sizes="(min-width: 1400px) 22vw, (min-width: 721px) 46vw, 100vw"
              className={L.shot}
            />
            <figcaption className={L.glanceCaption}>
              {each.caption}
              {each.more ? <span className={L.glanceMore}>{each.more}</span> : null}
            </figcaption>
          </figure>
        ))}
      </section>

      <section className={L.thirds} aria-label="Who, which AI, and whose">
        <div className={L.third}>
          <h2 className={L.setTitle}>Who it is for</h2>
          <p className={L.say}>
            A team that answers for its model. Each member fine-tunes on a branch, side by side; the
            team reviews by pull request on Hugging Face and merges, and a client, a manager or a
            reviewer sees every test.
          </p>
        </div>
        <div className={L.third}>
          <h2 className={L.setTitle}>Any AI</h2>
          <p className={L.say}>
            {KINDS_BRIEF} The <Link href="/guide#which">guide</Link> names each kind.
          </p>
        </div>
        <div className={L.third}>
          <h2 className={L.setTitle}>Yours, and open</h2>
          <p className={L.say}>
            It works in your own Hugging Face account and keeps the records, never a model's files.
            Open source, under Apache-2.0
            {REPOSITORY ? (
              <>
                , on <a href={REPOSITORY}>GitHub</a>
              </>
            ) : null}
            .
          </p>
        </div>
      </section>

      <section className={L.pricing} aria-labelledby="pricing">
        <h2 id="pricing" className={L.pricingTitle}>
          Pricing
        </h2>
        {TIERS.map((tier) => (
          <div key={tier.name} className={L.tier}>
            <div className={L.tierHead}>
              <h3 className={L.setTitle}>{tier.name}</h3>
              {tier.soon ? <p className={L.fine}>Coming soon</p> : null}
            </div>
            <p className={L.tierPrice}>{tier.price}</p>
            <p className={L.say}>{tier.for}</p>
            <ul className={L.tierGives}>
              {tier.gives.map((each) => (
                <li key={each}>{each}</li>
              ))}
            </ul>
            {!tier.soon && REPOSITORY ? (
              <p className={L.fine}>
                <a href={`${REPOSITORY}#use-it`}>Run it yourself</a>
              </p>
            ) : null}
          </div>
        ))}
        <p className={L.pricingAfter}>{UNTIL_THEN}</p>
      </section>

      <div className={L.settings}>
        <Part id="name" title="The name">
          <p className={L.say}>Loboto, from lobotomy. Roboto, from robot.</p>
          <p className={L.fine}>
            LobotoRoboto operates on what an AI knows and does: teach it, make it forget, make it
            refuse more, or less. Unlike the old kind, every cut here is tested before and after,
            waits for your yes, and can be put back exactly as it was.
          </p>
        </Part>
      </div>

      <section className={L.closing} aria-labelledby="start">
        <h2 id="start" className={L.closingTitle}>
          Prove your next change
        </h2>
        <div className={L.signIn}>
          <SignInButton />
          <RulesFirst />
        </div>
      </section>
    </div>
  );
}

/** One part of the page: its heading at the left, with a line under it, and its lines. */
function Part({
  id,
  title,
  why,
  children,
}: {
  id: string;
  title: string;
  why?: string;
  children: ReactNode;
}) {
  return (
    <section className={L.set} aria-labelledby={id}>
      <div className={L.setHead}>
        <h2 id={id} className={L.setTitle}>
          {title}
        </h2>
        {why ? <p className={L.setWhy}>{why}</p> : null}
      </div>
      <div className={L.setBody}>{children}</div>
    </section>
  );
}

/**
 * One change, as a model's history tells it: the request, the plan, the yes, the commit, and
 * the report of it handed over (with no link: there is no report behind a sample).
 */
function Shown() {
  return (
    <div className={L.landingShow}>
      <p id="one-change" className={L.landingLabel}>
        One change, as its history tells it
      </p>
      <InHistory.Provider value>
        <Timeline className={L.history} aria-labelledby="one-change">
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
          <Beat kind="you" who="you" title="Share a report of this change with my client." quoted />
          <Beat who="agent" title="Shared a change report of commit a1b2c3d." />
        </Timeline>
      </InHistory.Provider>
    </div>
  );
}
