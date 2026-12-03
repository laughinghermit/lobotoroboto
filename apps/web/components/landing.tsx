"use client";

// The landing page: `/` for whoever is not signed in (the owner's word, 2026-12-02:
// "Lobotoroboto needs a landing page"). One page that scrolls as one under the bar, in the
// window's own look, in Alex Hormozi's manner (the owner's word, 2026-12-02): true, blunt,
// spoken to "you", the pain and then the outcome. In the order the owner confirmed: the first
// screen holds the three values (work on a model together like a repo, change control,
// auditability), the one main button with a word for whoever moves off OpenAI beside it, and
// beside them one change as its history tells it, the page's one telling of a change; right
// beneath, the two reasons it is easy; then the proof, four close-ups of the real window (taken
// by `e2e/shots.ts` with a made-up team), the last leading to a sample report; then the offer
// with the risk taken away, that it is yours and the three tiers as three panels
// (lib/tiers.ts), the hosted two coming soon; and the close, the same button beside where the
// name comes from, over the page's last line. Nothing here is pressed but the button that signs
// in, and nothing is said as done that is not true today.

import { KINDS_BRIEF } from "@lobotoroboto/tools/kinds";
import { Timeline } from "@ui-sdk/react/timeline";
import Image, { type StaticImageData } from "next/image";
import Link from "next/link";
import type { ReactNode } from "react";
import { CommitNode } from "@/components/chain";
import { RulesFirst, SignInButton } from "@/components/first";
import { Beat, InHistory } from "@/components/history";
import { Lockup } from "@/components/lockup";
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
    caption: "Tested before and after, in plain words.",
    alt: "Two tests of a change report, each marked passes: “It still says Paris is the capital of France.” and “It still names Berlin as the capital of Germany.”",
  },
  {
    shot: undoShot,
    caption: "Undo any change, byte for byte.",
    alt: "A model's history: You, “Yes, revert it”, then the revert as a commit of its own, which restored all 32 layers, approved by you.",
  },
  {
    shot: clientShot,
    caption: "Hand your client the proof.",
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
          <div className={L.ledeWith}>
            <p className={L.lede}>
              You fine-tune a model and something else breaks. Nobody knows what changed. You can't
              undo it, and you can't show your client what you did.
            </p>
            <p className={L.lede}>
              Now your team branches, commits, reviews, merges and reverts a model's weights like
              code. Every change is tested before and after, waits for your yes and can be undone.
              Every commit is hashed into a log anyone can check.
            </p>
          </div>
          <div className={L.cta}>
            <SignInButton />
            <p className={L.ctaSays}>
              Moving off OpenAI fine-tuning? Prove your new model behaves the same.
            </p>
          </div>
        </section>
        <Shown />
      </div>

      <section className={L.reasons} aria-label="Why it is easy">
        <div className={L.reason}>
          <h2 className={L.setTitle}>You just say it to your agent</h2>
          <p className={L.say}>
            Add one server to Claude Code or any agent and say the change in plain words: what to
            teach, what must stay. No training scripts. No machine-learning setup. Your agent writes
            the recipe from Hugging Face's own material; LobotoRoboto runs it, tests it and keeps
            the record.
          </p>
        </div>
        <div className={L.reasonSecond}>
          <h2 className={L.setTitle}>It works with any kind of AI</h2>
          <p className={L.say}>
            {KINDS_BRIEF} The <Link href="/guide#which">guide</Link> names each kind.
          </p>
        </div>
      </section>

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

      <section className={L.pricing} aria-labelledby="pricing">
        <div className={L.pricingHead}>
          <h2 id="pricing" className={L.pricingTitle}>
            Start free. Leave with everything.
          </h2>
          <p className={L.say}>
            It's yours: open source under Apache-2.0
            {REPOSITORY ? (
              <>
                {" "}
                on <a href={REPOSITORY}>GitHub</a>
              </>
            ) : null}
            , $0 on your own machine, in your own Hugging Face account. Your model and its log leave
            with you any time.
          </p>
        </div>
        {TIERS.map((tier) => (
          <div key={tier.name} className={tier.name === "Team" ? L.tierFullest : L.tier}>
            <div className={L.tierHead}>
              <h3 className={L.setTitle}>{tier.name}</h3>
              {tier.soon ? <p className={L.fine}>Coming soon</p> : null}
            </div>
            <p className={L.tierPrice}>{tier.price}</p>
            <p className={L.say}>{tier.for}</p>
            {tier.lead ? <p className={L.tierLead}>{tier.lead}</p> : null}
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

      <section className={L.closing} aria-label="Start">
        <div className={L.closingCall}>
          <h2 id="start" className={L.closingTitle}>
            Prove your next change.
          </h2>
          <div className={L.signIn}>
            <SignInButton />
            <RulesFirst />
          </div>
        </div>
        <div className={L.closingName}>
          <h2 id="name" className={L.setTitle}>
            The name
          </h2>
          <p className={L.say}>Loboto, from lobotomy. Roboto, from robot.</p>
          <p className={L.fine}>
            LobotoRoboto operates on what an AI knows and does: teach it, make it forget, make it
            refuse more, or less. Unlike the old kind, every cut here is tested before and after,
            waits for your yes, and can be put back exactly as it was.
          </p>
        </div>
      </section>

      {/* The page's last line: part of the landing page, not a strip of the window. */}
      <div className={L.foot}>
        {/* The bar's lockup is the way home: here it only signs the page. */}
        <span className={L.footHome}>
          <Lockup />
        </span>
        <nav aria-label="About" className={L.footLinks}>
          {REPOSITORY ? <a href={REPOSITORY}>GitHub</a> : null}
          <Link href="/guide">Guide</Link>
          <Link href="/rules">Rules of use</Link>
          {REPOSITORY ? (
            <a href={`${REPOSITORY}/blob/main/LICENSE`}>Apache-2.0</a>
          ) : (
            <span>Apache-2.0</span>
          )}
        </nav>
      </div>
    </div>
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
        One change to <span className={L.landingModel}>Qwen/Qwen3-0.6B</span>, as its history tells
        it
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
