"use client";

// The landing page: `/` for whoever is not signed in (the owner's word, 2026-12-02:
// "Lobotoroboto needs a landing page"). One page that scrolls as one under the bar, in the
// window's own look. Its top is the first screen: the north, what it means in one line, the
// one main button with a word for whoever moves off OpenAI beside it, and beside them one
// change as its history tells it, ending with the report of it handed over. Beneath, each part
// a heading at the left and a few lines at the right, as Settings has them, parted by room and
// a fine rule: what it proves, how it works, what you hand over, who it is for, which AI, that
// it is yours and open, where the name comes from, and the same button again. Nothing here is
// pressed but the button that signs in; no price beyond the bar's one line, and nothing that
// is not true today.

import { KINDS_BRIEF } from "@lobotoroboto/tools/kinds";
import { Timeline } from "@ui-sdk/react/timeline";
import Link from "next/link";
import type { ReactNode } from "react";
import { CommitNode } from "@/components/chain";
import { RulesFirst, SignInButton } from "@/components/first";
import { Beat, InHistory } from "@/components/history";
import * as L from "@/components/looks";
import { Change } from "@/components/sheets";
import { Title } from "@/components/shell";

/** What it proves: each a few words, then one sentence. */
const PROVES: [string, string][] = [
  [
    "Tests in plain words.",
    "Each test is one sentence of what must hold. It runs before and after the change, and your agent judges it from both answers.",
  ],
  [
    "Nothing changes without your yes.",
    "Your agent shows the plan, with its tests, its GPU and a cap on what it may spend, and waits for your answer.",
  ],
  [
    "A log no one can quietly edit.",
    "Each commit's hash is the sha256 of what it changed, its tests, your yes and the hash of the commit before it. Anyone can compute the chain again.",
  ],
  [
    "A way back.",
    "A revert is a new commit that lays every changed tensor back exactly as it was. History only grows.",
  ],
];

/** How it works, in its order. */
const STEPS: [string, string][] = [
  [
    "Connect your agent.",
    "LobotoRoboto is one MCP server. Adding it to Claude Code or another agent is the whole setup.",
  ],
  [
    "Say what to change.",
    "Your agent clones the model from Hugging Face, finds a data set on the Hub, and plans a fine-tuning with LoRA and its tests.",
  ],
  [
    "Read the plan, say yes.",
    "It trains on a GPU in your Hugging Face account and runs every test again. It commits only if nothing was found; otherwise it asks you again.",
  ],
  [
    "Hand over the record.",
    "The log, a report of one change and the model's card are yours to give to whoever asks.",
  ],
];

/**
 * A few lines of a log, in the form the tool `log` writes them (`packages/tools/src/history.ts`):
 * a commit's heading, its goal, its yes, its tests, and its hash with the parent it is chained
 * to and the text it was made of. What is cut is marked "…".
 */
const SHEET = `## 2. a1b2c3d · fine-tune · 2026-12-02 14:10 UTC

- Goal: "Teach it to write like an encyclopedia."
- The yes: asked by the doctor, passed on by the person's agent ("Claude Code") on 2026-12-02 14:02 UTC, with their words "I approve".
- Tested with 12 tests in plain words, judged by the person's agent before against after: 12 passed.
- Commit: a1b2c3d…
- Parent: 9f04e5b…
- Hashed from: \`{"checked":"…","kind":"train","parents":[{"hash":"9f04e5b…"}],…}\``;

/** The three things handed over: what each is, and the sentence that asks the agent for it. */
const HANDED: { name: string; say: string; is: string; more?: ReactNode }[] = [
  {
    name: "The log",
    say: "Give me the log as a file.",
    is: "One sheet of every commit, with its tests, the yes and the text its hash was made of, and six steps to check it.",
    more: <pre className={L.codeSheet}>{SHEET}</pre>,
  },
  {
    name: "A report of one change",
    say: "Share a report of this change with my client.",
    is: "A read-only page at a link only you hand out, made to be printed. The reader's browser computes the commit's hash again. “Turn it off” closes it.",
  },
  {
    name: "The model's card",
    say: "Push it to my Hugging Face account.",
    is: "The model goes to a private repository of yours, its card listing each change and its tests.",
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
        <Part id="proves" title="What it proves">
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
        </Part>

        <Part
          id="how"
          title="How it works"
          why="In your agent, in git's words: clone, commit, revert, log, branch, merge, push."
        >
          <ol className={L.group}>
            {STEPS.map(([title, says], at) => (
              <li key={title} className={L.row}>
                <span className={L.stepMark} aria-hidden="true">
                  {at + 1}
                </span>
                <span className={L.grow}>
                  {title}
                  <small className={L.rowSmall}>{says}</small>
                </span>
              </li>
            ))}
          </ol>
        </Part>

        <Part
          id="handed"
          title="What you hand over"
          why="Each is asked of your agent in one sentence."
        >
          <div className={L.group}>
            {HANDED.map((each) => (
              <div key={each.name} className={L.row}>
                <span className={L.handed}>
                  <span>
                    {each.name}
                    <small className={L.rowSmall}>{each.is}</small>
                  </span>
                  <q className={L.handedSay}>{each.say}</q>
                  {each.more}
                </span>
              </div>
            ))}
          </div>
        </Part>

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

        <Part id="which" title="Which AI">
          <p className={L.say}>{KINDS_BRIEF}</p>
          <p className={L.fine}>
            The <Link href="/guide#which">guide</Link> says what each holds, as Hugging Face names
            its categories.
          </p>
        </Part>

        <Part id="yours" title="Yours, and open">
          <p className={L.say}>
            It works in your own Hugging Face account: the models you can open there, a GPU there
            billed to you by the minute, and the finished model posted to a private repository of
            yours. LobotoRoboto keeps the records, never a model's files.
          </p>
          <p className={L.fine}>
            The code is open source, under Apache-2.0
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
