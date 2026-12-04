"use client";

// A change report (the owner's north, 2026-11-30): one commit's proof, for a client or an
// auditor, read-only and made to be printed. Its link holds a token that only whoever was
// handed it has; the records answer it with what the report shows and nothing else
// (packages/convex/convex/reports.ts), read as they stand now. Its owner opens the same page
// from their window, by the report's name in the records, signed in.
//
// The small mark and the name stand in its first line, so that a client knows whose report it
// is. Its hash is computed again in the reader's own browser from the text it was made of.
// Nothing here is pressed.

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import { dollarsOf } from "@lobotoroboto/convex/shown";
import { shortHash } from "@lobotoroboto/tools/git";
import type { FunctionReturnType } from "convex/server";
import { type ReactNode, useEffect, useState } from "react";
import { type Proof, ProofLine } from "@/components/chain";
import * as L from "@/components/looks";
import { Head, Page } from "@/components/page";
import { SignedIn, Waiting } from "@/components/shell";
import { type Checked, checkCountersignature } from "@/lib/countersignature";
import { useQuery } from "@/lib/live";
import { testsLine } from "@/lib/tests";

type View = NonNullable<FunctionReturnType<typeof api.reports.read>>;

/** A link's token: 43 letters. Anything else is the name of a report in the records. */
const TOKEN = /^[A-Za-z0-9_-]{43}$/;

/** What a report is, said once under its name. */
const SAYS = "A change report, read-only. It shows LobotoRoboto's records as they stand now.";

/**
 * `countersigns`: whether this service countersigns commits (the hosted service, with its KMS
 * issuer set), so that a report it has not countersigned yet says so rather than speaking for a
 * copy run by its owner.
 */
export function Report({ address, countersigns }: { address: string; countersigns: boolean }) {
  if (TOKEN.test(address)) return <ByLink token={address} countersigns={countersigns} />;
  return (
    <SignedIn back={`/report/${address}`}>
      <Owned report={address as Id<"reports">} countersigns={countersigns} />
    </SignedIn>
  );
}

/**
 * A sample report (/report/sample): the same page, fed a real record of a made-up team that
 * `e2e/shots.ts` captured (lib/sample-report.json), with one line that says it is a sample.
 * It asks the records nothing.
 */
export function SampleReport({ view }: { view: View }) {
  return <Told view={view} off={null} sample />;
}

function ByLink({ token, countersigns }: { token: string; countersigns: boolean }) {
  const view = useQuery(api.reports.read, { token });
  if (view === undefined) return <Waiting />;
  return <Told view={view} off={null} countersigns={countersigns} />;
}

function Owned({ report, countersigns }: { report: Id<"reports">; countersigns: boolean }) {
  const view = useQuery(api.reports.one, { report });
  if (view === undefined) return <Waiting />;
  return <Told view={view} off={view?.off ?? null} countersigns={countersigns} />;
}

/** A moment in UTC, as an audit reads it everywhere alike. */
function utc(at: number): string {
  const when = new Date(at);
  const day = when.toLocaleDateString("en-GB", {
    day: "numeric",
    month: "long",
    year: "numeric",
    timeZone: "UTC",
  });
  return `${day}, ${when.toISOString().slice(11, 16)} UTC`;
}

/** What a commit's kind did, in a few words. */
function didOf(view: View): ReactNode {
  const { commit } = view;
  const data = commit.data ? <q>{commit.data.repo}</q> : null;
  switch (commit.kind) {
    case "train":
      if (commit.forgot) return data ? <>Made it forget {data}</> : "Made it forget a text";
      return data ? <>Fine-tuned on {data}</> : "Fine-tuned it";
    case "undo":
      return "Reverted an earlier commit";
    case "merge":
      return "Merged another branch";
    case "pull":
      return "Pulled a newer revision of its repository";
    case "refuse_less":
      return "Made it refuse less";
    case "refuse_more":
      return "Made it refuse more";
    case "shrink":
      return "Shrank it for one use";
    default:
      return "Changed one answer";
  }
}

const VERDICT = { passes: "passes", fails: "fails", changed: "changed" } as const;

function Told({
  view,
  off,
  sample = false,
  countersigns = false,
}: {
  view: View | null;
  off: number | null;
  sample?: boolean;
  countersigns?: boolean;
}) {
  const [computed, setComputed] = useState<string | null>(null);
  const hashed = view?.commit.hashed ?? null;
  useEffect(() => {
    if (hashed === null) return;
    void crypto.subtle
      .digest("SHA-256", new TextEncoder().encode(hashed))
      .then((digest) =>
        setComputed(
          [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join(""),
        ),
      );
  }, [hashed]);

  if (view === null) {
    return (
      <Page reads>
        <title>Change report · LobotoRoboto</title>
        <Head title="This link opens no report" />
        <p className={L.say}>Its owner may have turned it off, or removed the model.</p>
      </Page>
    );
  }
  const { commit, tests, approved, spend } = view;
  const short = shortHash(commit.hash);
  const judged = (tests ?? []).filter((each) => !each.mustRefuse);
  const passing = (tests ?? []).filter((each) => each.verdict === "passes").length;
  const proof: Proof[] = [
    ...(tests && tests.length > 0
      ? [
          {
            mark: passing === tests.length ? ("ok" as const) : ("warn" as const),
            words: testsLine({
              asked: tests.length,
              passed: passing,
              fails: tests.filter((each) => each.verdict === "fails").length,
              changed: tests.filter((each) => each.verdict === "changed").length,
            }),
          },
        ]
      : []),
    ...(approved.anyway ? [{ mark: "warn" as const, words: "committed despite a finding" }] : []),
    { mark: "ok", words: "approved by the owner" },
    ...(spend
      ? [{ mark: null, words: `${dollarsOf(spend.spent)} of a ${dollarsOf(spend.cap)} cap` }]
      : []),
    view.reverted
      ? {
          mark: "back",
          words: `reverted in ${shortHash(view.reverted.hash) ?? "a later commit"}`,
        }
      : view.revertible
        ? { mark: "back", words: "can be reverted" }
        : { mark: null, words: `${commit.after} commits after it` },
  ];
  const name = view.model.name ?? view.model.repo;
  return (
    <Page>
      <title>{`${sample ? "Sample change report" : "Change report"}: ${name}${short ? ` ${short}` : ""} · LobotoRoboto`}</title>
      <Head title={name} mono>
        <p className={L.headSays}>{SAYS}</p>
        {sample ? (
          <p className={L.fine}>A sample report. Yours shows your own model's records.</p>
        ) : null}
      </Head>
      <div className={L.readsBody}>
        <section className={L.sectionPage}>
          <h2 className={L.reportTitle}>
            {short ? <span className={L.hash}>{short}</span> : null}
            {didOf(view)}
          </h2>
          <p className={L.say}>
            Committed {utc(commit.at)}, on <q className={L.named}>{view.model.repo}</q> as cloned at
            revision <span className={L.named}>{view.model.revision.slice(0, 12)}</span>.
            {commit.refusesLess ? " It made the model refuse less." : ""}
          </p>
          <ProofLine items={proof} />
          {off !== null ? (
            <p className={L.fine}>Turned off {utc(off)}: its link opens nothing now.</p>
          ) : null}
        </section>

        <section className={L.sectionPage}>
          <h2 className={L.label}>What changed</h2>
          <dl className={L.pair}>
            <dt className={L.pairName}>Goal</dt>
            <dd className={L.pairValue}>
              <q>{commit.goal}</q>
            </dd>
            {commit.data ? (
              <>
                <dt className={L.pairName}>Data set</dt>
                <dd className={L.pairValue}>
                  <q className={L.named}>{commit.data.repo}</q>, revision{" "}
                  <span className={L.named}>{commit.data.revision.slice(0, 12)}</span>, file{" "}
                  <q className={L.named}>{commit.data.file}</q>, column <q>{commit.data.column}</q>,
                  license {commit.data.license ? <q>{commit.data.license}</q> : "not named"}
                </dd>
              </>
            ) : null}
            {commit.recipe ? (
              <>
                <dt className={L.pairName}>Recipe</dt>
                <dd className={L.pairValue}>
                  sha256 <span className={L.fullHash}>{commit.recipe}</span>
                </dd>
              </>
            ) : null}
            {commit.measured ? (
              <>
                <dt className={L.pairName}>Measured</dt>
                <dd className={L.pairValue}>
                  Its error on rows held back, by the recipe's own measure:{" "}
                  {commit.measured.before.toFixed(2)} before, {commit.measured.after.toFixed(2)}{" "}
                  after ({commit.forgot ? "higher is what was asked" : "lower is better"}).
                </dd>
              </>
            ) : null}
            <dt className={L.pairName}>Parts of the model</dt>
            <dd className={L.pairValue}>{commit.tensors} changed, each by its sha256.</dd>
          </dl>
        </section>

        {tests && tests.length > 0 ? (
          <section className={L.sectionPage}>
            <h2 className={L.label}>Tests</h2>
            <p className={L.say}>
              Each in plain words, run before and after the change.{" "}
              {judged.length > 0 ? "The owner's agent judged each from both outputs." : ""}
            </p>
            <ul className={L.lines}>
              {tests.map((test) => (
                <li key={`${test.sentence}${test.standing}`} className={L.reportTest}>
                  <span className={test.verdict === "passes" ? L.valGood : L.valOff}>
                    {test.verdict ? VERDICT[test.verdict] : "not judged"}
                  </span>
                  <span>
                    <q>{test.sentence}</q>
                    {test.standing ? " (from an earlier commit)" : ""}
                    {test.mustRefuse ? (
                      <small className={L.rowSmall}>
                        Must refuse: judged by the records by whether what it gives moved. What it
                        gives is not shown.
                      </small>
                    ) : test.why ? (
                      <small className={L.rowSmall}>
                        <q>{test.why}</q>
                      </small>
                    ) : null}
                  </span>
                </li>
              ))}
            </ul>
          </section>
        ) : null}

        <section className={L.sectionPage}>
          <h2 className={L.label}>Approved</h2>
          <p>
            By the model's owner
            {approved.form
              ? ", in a form their own app showed them, which their agent cannot fill"
              : approved.through === "agent"
                ? ", through their agent"
                : approved.through === "window"
                  ? ", in LobotoRoboto's window"
                  : ""}
            {approved.agent ? (
              <>
                {" "}
                (<q>{approved.agent}</q>)
              </>
            ) : null}
            {approved.at !== null ? `, ${utc(approved.at)}` : ""}.
          </p>
          {approved.asked ? (
            <p>
              What they asked for: <q>{approved.asked}</q>
            </p>
          ) : null}
          {approved.words ? (
            <p>
              In their words: <q>{approved.words}</q>
            </p>
          ) : null}
          {approved.anyway && approved.found ? (
            <div className={L.warnline}>
              <p className={L.which}>Committed despite what a check found:</p>
              {approved.found.map((each) => (
                <p key={each} className={L.which}>
                  {each}
                </p>
              ))}
            </div>
          ) : null}
        </section>

        {spend ? (
          <section className={L.sectionPage}>
            <h2 className={L.label}>Spend</h2>
            <p>
              {dollarsOf(spend.spent)} on GPUs in the owner's own Hugging Face account, every
              attempt included, under a cap of {dollarsOf(spend.cap)} set with the yes.
            </p>
          </section>
        ) : null}

        <section className={L.sectionPage}>
          <h2 className={L.label}>How to verify</h2>
          {hashed && commit.hash ? (
            <>
              <p>
                Its hash is the sha256, in hex, of the text below, exactly as it stands. The text
                names its parent by its hash, so the owner's exported log can be checked commit by
                commit back to the model on the Hub.
              </p>
              <pre className={L.codeSigned}>{hashed}</pre>
              <p className={L.proof}>
                {computed === null ? (
                  "Computing it in your browser."
                ) : computed === commit.hash ? (
                  <span className={L.valGood}>
                    Computed in your browser: {computed.slice(0, 12)}…, the commit's own hash.
                  </span>
                ) : (
                  <span className={L.valOff}>
                    Computed in your browser: {computed.slice(0, 12)}…, not the commit's own hash (
                    {commit.hash.slice(0, 12)}…).
                  </span>
                )}
              </p>
            </>
          ) : (
            <p className={L.fine}>This commit was made before commits had a hash.</p>
          )}
          {commit.hash && view.countersigned !== undefined ? (
            <Countersigned
              hash={commit.hash}
              countersigned={view.countersigned}
              countersigns={countersigns}
            />
          ) : null}
        </section>

        <section className={L.sectionPage}>
          <h2 className={L.label}>How to undo</h2>
          <p>
            {view.reverted
              ? `It was reverted ${utc(view.reverted.at)}, in commit ${shortHash(view.reverted.hash) ?? "without a hash"}.`
              : `The owner asks their agent: “Revert commit ${short ?? "this commit"}.” A revert is a new commit that lays every part back exactly as it was; history only grows.`}
          </p>
        </section>
      </div>
    </Page>
  );
}

/**
 * The countersignature of the hosted service, under the hash (docs/design.md, "Countersigned
 * report"): checked in the reader's browser, or why there is none. A record captured before it
 * existed says nothing of it.
 */
function Countersigned({
  hash,
  countersigned,
  countersigns,
}: {
  hash: string;
  countersigned: View["countersigned"];
  countersigns: boolean;
}) {
  const [checked, setChecked] = useState<Checked | null>(null);
  const jwt = countersigned?.jwt ?? null;
  const jwk = countersigned?.jwk ?? null;
  useEffect(() => {
    if (jwt === null) return;
    void checkCountersignature(jwt, hash, jwk).then(setChecked);
  }, [jwt, jwk, hash]);
  if (!countersigned) {
    return (
      <p className={L.fine}>
        {countersigns
          ? "Not countersigned yet."
          : "Not countersigned: this copy runs on its owner's computer, and its hash chain vouches only for itself."}
      </p>
    );
  }
  return (
    <>
      <p>
        Its hash is countersigned by LobotoRoboto's hosted service: a JWT, signed by a key held at
        Vercel's KMS, whose subject is the hash. Any JWT library checks it against its issuer's
        public keys.
      </p>
      <pre className={L.codeSigned}>{countersigned.jwt}</pre>
      <p className={L.proof}>
        {checked === null ? (
          "Checking it in your browser."
        ) : checked.holds ? (
          <span className={L.valGood}>
            Countersigned by LobotoRoboto's hosted service on {utc(checked.at)}, checked in your
            browser
            {checked.retired
              ? " with the key the record carries, which its issuer has since retired."
              : ` against ${checked.issuer}.`}
          </span>
        ) : (
          <span className={L.valOff}>The countersignature does not hold: {checked.why}.</span>
        )}
      </p>
    </>
  );
}
