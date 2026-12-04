"use client";

// The landing page: `/` for whoever is not signed in. One page that scrolls as one under the
// bar, in the window's own look, short and blunt (the owner's word, 2026-12-03: about 150 words
// above the pricing). A repo for a model's weights: the first screen says so in one line, with
// the one button, a way to run it free, and one real picture of a model's page as a repository
// (taken by `e2e/shots.ts` with a made-up team); then the three steps of a change; then the three
// values in the owner's order, with the kinds of AI beneath; then the three tiers as three
// panels (lib/tiers.ts), the hosted two coming soon; and the close, the same button beside where
// the name comes from, over the page's last line. Nothing here is pressed but the button that
// signs in, and nothing is said as done that is not true today.

import { KINDS_BRIEF } from "@lobotoroboto/tools/kinds";
import { getImageProps } from "next/image";
import Link from "next/link";
import { RulesFirst, SignInButton } from "@/components/first";
import { Lockup } from "@/components/lockup";
import * as L from "@/components/looks";
import { Title } from "@/components/shell";
import { TIERS, UNTIL_THEN } from "@/lib/tiers";
import heroShot from "@/public/landing/hero.webp";
import heroDark from "@/public/landing/hero-dark.webp";

/** The three steps of a change, in the order it goes. */
const STEPS = [
  {
    title: "Say it.",
    says: "Tell your agent what to teach the model and what must stay. Your agent writes the recipe and its tests.",
  },
  {
    title: "Approve it.",
    says: "It trains, then runs its tests before and after. Nothing is committed without your yes.",
  },
  {
    title: "It's committed.",
    says: "Hashed, logged and revertible, byte for byte.",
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
            A repo for your model's weights. Branch, commit, merge, revert. Every change tested,
            approved and on record.
          </p>
          <div className={L.cta}>
            <SignInButton />
            <p className={L.ctaSays}>
              {REPOSITORY ? (
                <a href={`${REPOSITORY}#use-it`}>Run it free on your own machine</a>
              ) : (
                <Link href="/guide#start">Run it free on your own machine</Link>
              )}
            </p>
          </div>
        </section>
        <figure className={L.hero}>
          <Hero />
        </figure>
      </div>

      <section className={L.steps} aria-labelledby="steps">
        <h2 id="steps" className="sr-only">
          How a change goes
        </h2>
        {STEPS.map((step) => (
          <div key={step.title} className={L.landingStep}>
            <h3 className={L.setTitle}>{step.title}</h3>
            <p className={L.say}>{step.says}</p>
          </div>
        ))}
      </section>

      <section className={L.values} aria-labelledby="values">
        <h2 id="values" className="sr-only">
          What you get
        </h2>
        <div className={L.landingStep}>
          <h3 className={L.setTitle}>Together like a repo</h3>
          <p className={L.say}>
            Branches, tags and merges for your team. Reviews and pull requests happen on Hugging
            Face.
          </p>
        </div>
        <div className={L.landingStep}>
          <h3 className={L.setTitle}>Change control</h3>
          <p className={L.say}>
            One yes per change, tests before and after, and every commit can be reverted.
          </p>
        </div>
        <div className={L.landingStep}>
          <h3 className={L.setTitle}>Auditability</h3>
          <p className={L.say}>
            Every commit is chained by its hash. Hand your client a report they check themselves.{" "}
            <Link href="/report/sample">Open a sample report</Link>
          </p>
        </div>
        <p className={L.kinds}>
          {KINDS_BRIEF} The <Link href="/guide#which">guide</Link> names each kind.
        </p>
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
 * The picture of a model's page, in the scheme the person's computer follows: the dark one under
 * a dark setting, the light one otherwise, both the same size so its room is held either way.
 */
function Hero() {
  const common = {
    alt: "A model's page as a repository: Qwen3-0.6B, a text language model, with its counts, the tabs Commits, Branches and Audit, and its log of four commits (two teachings, a merge from a branch and its revert) with the teaching tagged v1 opened: what was asked, what was done, a test's question before and after, its tests passing and who approved it.",
    sizes: "(min-width: 1400px) 56vw, 100vw",
    // Eager and first, without a preload: a preload would fetch the light one under dark too.
    loading: "eager" as const,
    fetchPriority: "high" as const,
  };
  const {
    props: { srcSet: dark },
  } = getImageProps({ ...common, src: heroDark });
  const { props } = getImageProps({ ...common, src: heroShot });
  return (
    <picture>
      <source media="(prefers-color-scheme: dark)" srcSet={dark} />
      <img {...props} alt={common.alt} className={L.shot} />
    </picture>
  );
}
