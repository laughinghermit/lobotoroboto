"use client";

// The landing page: `/` for whoever is not signed in (the owner's word, 2026-12-02:
// "Lobotoroboto needs a landing page"). One page that scrolls as one under the bar, in the
// window's own look. Its top is the first screen: the north, what it means in one line, the
// one main button with a word for whoever moves off OpenAI beside it, and beside them one
// change as its history tells it. Beneath, what it proves beside a screenshot of a model's
// history, how it works in four lines, what you hand over beside a screenshot of the report a
// client opens, who it is for, which AI in your own account, where the name comes from, and the
// same button again. The screenshots are of the real window, taken by `e2e/shots.ts` with a
// made-up team (the owner's word, 2026-12-02: "Pictures of the product, not illustrations").
// Its words are few and plain, for whoever signs a change off. Nothing here is pressed but the
// button that signs in; no price beyond the bar's one line, and nothing that is not true today.

import { KINDS_BRIEF } from "@lobotoroboto/tools/kinds";
import { Timeline } from "@ui-sdk/react/timeline";
import Image from "next/image";
import Link from "next/link";
import type { ReactNode } from "react";
import { CommitNode } from "@/components/chain";
import { RulesFirst, SignInButton } from "@/components/first";
import { Beat, InHistory } from "@/components/history";
import * as L from "@/components/looks";
import { Change } from "@/components/sheets";
import { Title } from "@/components/shell";
import historyShot from "@/public/landing/history.webp";
import reportShot from "@/public/landing/report.webp";

/** What it proves: each a few words, then one sentence. */
const PROVES: [string, string][] = [
  [
    "Tests in plain words.",
    "Each is one sentence of what must hold, run before and after the change.",
  ],
  ["Nothing changes without your yes.", "Your agent shows the plan and its tests, then waits."],
  [
    "A log no one can quietly edit.",
    "Each commit is sealed with a fingerprint (sha256) of the change, its tests, your yes and the commit before. Anyone can check the chain.",
  ],
  ["A way back.", "A revert puts the model back exactly as it was. History only grows."],
];

/** How it works, one line a step. */
const STEPS = [
  "Add LobotoRoboto, one MCP server, to your agent.",
  "Say what to change. Your agent plans it, with its tests.",
  "Say yes. It trains, and runs every test again.",
  "Hand over the record.",
];

/** The three things handed over: what each is, and the sentence that asks the agent for it. */
const HANDED: { name: string; say: string; is: string }[] = [
  {
    name: "The log",
    say: "Give me the log as a file.",
    is: "Every commit with its tests and your yes, and how to check it.",
  },
  {
    name: "A report of one change",
    say: "Share a report of this change with my client.",
    is: "A read-only page at a link only you hand out.",
  },
  {
    name: "The model's card",
    say: "Push it to my Hugging Face account.",
    is: "The model in a private repository of yours, its card listing each change and its tests.",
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
          <h1 id="north" className={L.north}>
            Change control for AI models.
          </h1>
          <p className={L.lede}>
            Your agent changes the model. LobotoRoboto proves the change is safe.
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

      <div className={L.settings}>
        <section className={L.showing} aria-labelledby="proves">
          <div className={L.showingText}>
            <h2 id="proves" className={L.setTitle}>
              What it proves
            </h2>
            <div className={L.group}>
              {PROVES.map(([title, says]) => (
                <div key={title} className={L.row}>
                  <span className={L.grow}>
                    {title}
                    <small className={L.rowSmall}>{says}</small>
                  </span>
                </div>
              ))}
            </div>
          </div>
          <figure className={L.showingPicture}>
            <Image
              src={historyShot}
              alt="A model's history in LobotoRoboto: cloned from Hugging Face, the person's yes, a commit fine-tuned on a data set with 3 tests passing, a change report shared, and the commit reverted under a second yes."
              sizes="(min-width: 1400px) 58vw, 100vw"
              className={L.shot}
            />
            <figcaption className={L.landingLabel}>A change committed, then reverted.</figcaption>
          </figure>
        </section>

        <Part
          id="how"
          title="How it works"
          why="In your agent, in git's words: clone, commit, revert, log, branch, merge, push."
        >
          <ol className={L.group}>
            {STEPS.map((line, at) => (
              <li key={line} className={L.row}>
                <span className={L.stepMark} aria-hidden="true">
                  {at + 1}
                </span>
                <span className={L.grow}>{line}</span>
              </li>
            ))}
          </ol>
        </Part>

        <section className={L.showing} aria-labelledby="handed">
          <div className={L.showingTextSecond}>
            <h2 id="handed" className={L.setTitle}>
              What you hand over
            </h2>
            <div className={L.group}>
              {HANDED.map((each) => (
                <div key={each.name} className={L.row}>
                  <span className={L.handed}>
                    <span>
                      {each.name}
                      <small className={L.rowSmall}>{each.is}</small>
                    </span>
                    <q className={L.handedSay}>{each.say}</q>
                  </span>
                </div>
              ))}
            </div>
          </div>
          <figure className={L.showingPictureFirst}>
            <Image
              src={reportShot}
              alt="A change report as a client reads it: the model, the commit with 3 tests passing, approved by the owner and revertible, what changed, and each test in plain words with its verdict."
              sizes="(min-width: 1100px) 58vw, 100vw"
              className={L.shot}
            />
            <figcaption className={L.landingLabel}>The report a client opens.</figcaption>
          </figure>
        </section>

        <Part id="for" title="Who it is for">
          <p className={L.say}>
            A team that answers to someone else for its model: a client who asks what changed, a
            manager who signs it off, a reviewer who must see the tests.
          </p>
          <p className={L.fine}>
            A team is an organization on Hugging Face: each person branches, sends a pull request
            with the log, and the team reviews and merges there.
          </p>
        </Part>

        <Part id="which" title="Any AI, in your own account">
          <p className={L.say}>{KINDS_BRIEF}</p>
          <p className={L.fine}>
            It works in your own Hugging Face account and keeps the records, never a model's files.
            The <Link href="/guide#which">guide</Link> names each kind. Open source, under
            Apache-2.0
            {REPOSITORY ? (
              <>
                , on <a href={REPOSITORY}>GitHub</a>
              </>
            ) : null}
            .
          </p>
        </Part>

        <Part id="name" title="The name">
          <p className={L.say}>Loboto, from lobotomy. Roboto, from robot.</p>
          <p className={L.fine}>
            LobotoRoboto operates on what an AI knows and does: teach it, make it forget, make it
            refuse more, or less. Unlike the old kind, every cut here is tested before and after,
            waits for your yes, and can be put back exactly as it was.
          </p>
        </Part>

        <Part id="start" title="Prove your next change">
          <div className={L.signIn}>
            <SignInButton />
            <RulesFirst />
          </div>
        </Part>
      </div>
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
          <Beat kind="you" who="you" title="Share a report of this change with my client." quoted />
          <Beat who="agent" title="Shared a change report of commit a1b2c3d." />
        </Timeline>
      </InHistory.Provider>
    </div>
  );
}
