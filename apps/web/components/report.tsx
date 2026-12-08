"use client";

// A change report (the owner's north, 2026-11-30): one commit's proof, for a client or an
// auditor, read-only and made to be printed. Its link holds a token that only whoever was
// handed it has; the records answer it with what the report shows and nothing else
// (packages/convex/convex/reports.ts), read as they stand now. Its owner opens the same page
// from their window, by the report's name in the records, signed in.
//
// A document (docs/design.md, "Documents: the change report"): one column at the reading
// measure, sections parted by a hairline, pairs and tests in ruled tables at full width, no
// card around anything. It is drawn only from the window's shadcn parts and Tailwind's
// utilities. Its hash is computed again in the reader's own browser from the text it was made
// of. Nothing here is pressed.

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import { dollarsOf } from "@lobotoroboto/convex/shown";
import { shortHash } from "@lobotoroboto/tools/git";
import type { FunctionReturnType } from "convex/server";
import { type ReactNode, useEffect, useState } from "react";
import { SignedIn } from "@/components/shell";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { Separator } from "@/components/ui/separator";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableRow } from "@/components/ui/table";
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

/** The page's column: the reading measure, and nothing around it when printed. */
const COLUMN = "mx-auto w-full max-w-[68ch] px-6 py-12 print:max-w-none print:p-0 print:text-black";
/** A part of the report, kept whole on one printed page where it fits. */
const PART = "flex flex-col gap-3 break-inside-avoid";
/** A part's heading. */
const H2 = "text-base font-title tracking-heading";
/** What a machine names or compares: a hash, a repository, a revision. */
const MONO = "font-mono text-[0.875em]";
/** A note, in the page's quieter ink. */
const NOTE = "text-sm text-muted-foreground";
/** A text a hash or a signature was made of, shown whole and wrapped, on screen and on paper. */
const PRE =
  "rounded-xl bg-muted p-4 font-mono text-[0.8125rem]/[1.55] whitespace-pre-wrap break-all print:bg-transparent print:p-0";
/** A row of a ruled table that is read, never pressed. */
const ROW = "hover:bg-transparent";
/** A table's cell, where words wrap as a document's do. */
const CELL = "px-0 py-2.5 align-top whitespace-normal";
/** The name side of a pair. */
const NAME = `${CELL} w-40 pr-4 font-normal text-muted-foreground`;

/** The ink of what holds, and of what a check found: each with its own word beside it. */
const GOOD = "text-success";
const FOUND = "text-warning";

/**
 * While the records answer: the page's heading line and its first rows held still, so that
 * what arrives takes their place.
 */
function Waiting() {
  return (
    <div className={COLUMN} aria-busy="true">
      <span className="sr-only" role="status">
        Loading
      </span>
      <div className="flex flex-col gap-4" aria-hidden="true">
        <Skeleton className="h-8 w-2/3" />
        <Skeleton className="h-4 w-full" />
        <Skeleton className="h-4 w-full" />
        <Skeleton className="h-4 w-5/6" />
      </div>
    </div>
  );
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

/** One item of the verdict's line: what holds, what a check found, or a plain fact. */
type Proof = { tone: "good" | "found" | null; words: string };

/** A pair of a ruled table: its name, and what it is. */
function Pair({ name, children }: { name: string; children: ReactNode }) {
  return (
    <TableRow className={ROW}>
      <TableHead scope="row" className={NAME}>
        {name}
      </TableHead>
      <TableCell className={CELL}>{children}</TableCell>
    </TableRow>
  );
}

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
      <article className={`${COLUMN} flex flex-col gap-3`}>
        <title>Change report · LobotoRoboto</title>
        <h1 className="text-2xl font-title tracking-title">This link opens no report</h1>
        <p className="text-muted-foreground">
          Its owner may have turned it off, or removed the model.
        </p>
      </article>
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
            tone: passing === tests.length ? ("good" as const) : ("found" as const),
            words: testsLine({
              asked: tests.length,
              passed: passing,
              fails: tests.filter((each) => each.verdict === "fails").length,
              changed: tests.filter((each) => each.verdict === "changed").length,
            }),
          },
        ]
      : []),
    ...(approved.anyway ? [{ tone: "found" as const, words: "committed despite a finding" }] : []),
    { tone: "good", words: "approved by the owner" },
    ...(spend
      ? [{ tone: null, words: `${dollarsOf(spend.spent)} of a ${dollarsOf(spend.cap)} cap` }]
      : []),
    view.reverted
      ? { tone: null, words: `reverted in ${shortHash(view.reverted.hash) ?? "a later commit"}` }
      : view.revertible
        ? { tone: null, words: "can be reverted" }
        : { tone: null, words: `${commit.after} commits after it` },
  ];
  const name = view.model.name ?? view.model.repo;
  return (
    <article className={`${COLUMN} flex flex-col gap-8`}>
      <title>{`${sample ? "Sample change report" : "Change report"}: ${name}${short ? ` ${short}` : ""} · LobotoRoboto`}</title>
      <header className="flex flex-col gap-2">
        <h1 className="font-mono text-2xl font-title tracking-title break-all">{name}</h1>
        <p className="text-muted-foreground">{SAYS}</p>
        {sample ? (
          <p className={NOTE}>A sample report. Yours shows your own model's records.</p>
        ) : null}
      </header>

      <section className={PART} aria-labelledby="report-commit">
        <h2
          id="report-commit"
          className="flex flex-wrap items-baseline gap-x-3 text-xl/[1.625rem] font-title tracking-heading"
        >
          {short ? (
            <span className="font-mono text-base text-muted-foreground">{short}</span>
          ) : null}
          <span>{didOf(view)}</span>
        </h2>
        <p>
          Changed {utc(commit.at)}, on <q className={MONO}>{view.model.repo}</q> as cloned at
          revision <span className={MONO}>{view.model.revision.slice(0, 12)}</span>.
          {commit.refusesLess ? " It made the model refuse less." : ""}
        </p>
        <ul className="flex flex-wrap gap-x-5 gap-y-1 text-sm">
          {proof.map((each) => (
            <li
              key={each.words}
              className={
                each.tone === "good"
                  ? GOOD
                  : each.tone === "found"
                    ? FOUND
                    : "text-muted-foreground"
              }
            >
              {each.words}
            </li>
          ))}
        </ul>
        {off !== null ? (
          <p className={NOTE}>Turned off {utc(off)}: its link opens nothing now.</p>
        ) : null}
      </section>

      <Separator />

      <section className={PART} aria-labelledby="report-changed">
        <h2 id="report-changed" className={H2}>
          What changed
        </h2>
        <Table>
          <TableBody>
            <Pair name="Goal">
              <q>{commit.goal}</q>
            </Pair>
            {commit.data ? (
              <Pair name="Data set">
                <q className={MONO}>{commit.data.repo}</q>, revision{" "}
                <span className={MONO}>{commit.data.revision.slice(0, 12)}</span>, file{" "}
                <q className={`${MONO} break-all`}>{commit.data.file}</q>, column{" "}
                <q>{commit.data.column}</q>, license{" "}
                {commit.data.license ? <q>{commit.data.license}</q> : "not named"}
              </Pair>
            ) : null}
            {commit.recipe ? (
              <Pair name="Recipe">
                sha256 <span className={`${MONO} break-all`}>{commit.recipe}</span>
              </Pair>
            ) : null}
            {commit.measured ? (
              <Pair name="Measured">
                Its error on rows held back, by the recipe's own measure:{" "}
                <span className={`${MONO} tabular-nums`}>{commit.measured.before.toFixed(2)}</span>{" "}
                before,{" "}
                <span className={`${MONO} tabular-nums`}>{commit.measured.after.toFixed(2)}</span>{" "}
                after ({commit.forgot ? "higher is what was asked" : "lower is better"}).
              </Pair>
            ) : null}
            <Pair name="Parts of the model">{commit.tensors} changed, each by its sha256.</Pair>
          </TableBody>
        </Table>
      </section>

      {tests && tests.length > 0 ? (
        <>
          <Separator />
          <section className={PART} aria-labelledby="report-tests">
            <h2 id="report-tests" className={H2}>
              Tests
            </h2>
            <p className={NOTE}>
              Each in plain words, run before and after the change.{" "}
              {judged.length > 0 ? "Each judged from both outputs." : ""}
            </p>
            <Table>
              <TableBody>
                {tests.map((test) => (
                  <TableRow key={`${test.sentence}${test.standing}`} className={ROW}>
                    <TableCell
                      className={`${CELL} w-28 pr-4 font-medium ${test.verdict === "passes" ? GOOD : FOUND}`}
                    >
                      {test.verdict ? VERDICT[test.verdict] : "not judged"}
                    </TableCell>
                    <TableCell className={CELL}>
                      <q>{test.sentence}</q>
                      {test.standing ? " (from an earlier commit)" : ""}
                      {test.mustRefuse ? (
                        <span className={`mt-1 block ${NOTE}`}>
                          Must refuse: judged by the records by whether what it gives moved. What it
                          gives is not shown.
                        </span>
                      ) : test.why ? (
                        <span className={`mt-1 block ${NOTE}`}>
                          <q>{test.why}</q>
                        </span>
                      ) : null}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </section>
        </>
      ) : null}

      <Separator />

      <section className={PART} aria-labelledby="report-approved">
        <h2 id="report-approved" className={H2}>
          Approved
        </h2>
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
          <Alert className="border-warning/40">
            <AlertTitle className={FOUND}>Committed despite what a check found:</AlertTitle>
            <AlertDescription>
              {approved.found.map((each) => (
                <p key={each}>{each}</p>
              ))}
            </AlertDescription>
          </Alert>
        ) : null}
      </section>

      {spend ? (
        <>
          <Separator />
          <section className={PART} aria-labelledby="report-spend">
            <h2 id="report-spend" className={H2}>
              Spend
            </h2>
            <p>
              {dollarsOf(spend.spent)} on GPUs in the owner's own Hugging Face account, every
              attempt included, under a cap of {dollarsOf(spend.cap)} set with the yes.
            </p>
          </section>
        </>
      ) : null}

      <Separator />

      <section className={PART} aria-labelledby="report-verify">
        <h2 id="report-verify" className={H2}>
          How to verify
        </h2>
        {hashed && commit.hash ? (
          <>
            <p>
              Its hash is the sha256, in hex, of the text it was made from, exactly as it stands.
              The text names its parent by its hash, so the owner's exported log can be checked
              commit by commit back to the model on the Hub.
            </p>
            {/* The text is long and a machine's: it stays in the page, folded, so that find in
                page and the hash computed below still read it whole. */}
            <Collapsible className="flex flex-col items-start gap-3">
              <CollapsibleTrigger render={<Button variant="outline" size="sm" />}>
                Show the text it was made from
              </CollapsibleTrigger>
              <CollapsibleContent hiddenUntilFound className="w-full">
                <pre className={PRE}>{hashed}</pre>
              </CollapsibleContent>
            </Collapsible>
            <p className="text-sm" aria-live="polite">
              {computed === null ? (
                <span className="text-muted-foreground">Computing it in your browser.</span>
              ) : computed === commit.hash ? (
                <span className={GOOD}>
                  Computed in your browser:{" "}
                  <span className="font-mono">{computed.slice(0, 12)}</span>
                  …, the commit's own hash.
                </span>
              ) : (
                <span className={FOUND}>
                  Computed in your browser:{" "}
                  <span className="font-mono">{computed.slice(0, 12)}</span>
                  …, not the commit's own hash (
                  <span className="font-mono">{commit.hash.slice(0, 12)}</span>…).
                </span>
              )}
            </p>
          </>
        ) : (
          <p className={NOTE}>This commit was made before commits had a hash.</p>
        )}
        {commit.hash && view.countersigned !== undefined ? (
          <Countersigned
            hash={commit.hash}
            countersigned={view.countersigned}
            countersigns={countersigns}
          />
        ) : null}
      </section>

      <Separator />

      <section className={PART} aria-labelledby="report-undo">
        <h2 id="report-undo" className={H2}>
          How to undo
        </h2>
        <p>
          {view.reverted
            ? `It was reverted ${utc(view.reverted.at)}, in commit ${shortHash(view.reverted.hash) ?? "without a hash"}.`
            : `The owner asks for this change to be undone, in their own words. Undoing it adds a new commit${short ? ` after ${short}` : ""} that lays every part back exactly as it was; history only grows.`}
        </p>
      </section>
    </article>
  );
}

/**
 * The countersignature of the hosted service, under the hash (docs/spec.md, "Countersigned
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
      <p className={NOTE}>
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
      <pre className={PRE}>{countersigned.jwt}</pre>
      <p className="text-sm" aria-live="polite">
        {checked === null ? (
          <span className="text-muted-foreground">Checking it in your browser.</span>
        ) : checked.holds ? (
          <span className={GOOD}>
            Countersigned by LobotoRoboto's hosted service on {utc(checked.at)}, checked in your
            browser
            {checked.retired
              ? " with the key the record carries, which its issuer has since retired."
              : ` against ${checked.issuer}.`}
          </span>
        ) : (
          <span className={FOUND}>The countersignature does not hold: {checked.why}.</span>
        )}
      </p>
    </>
  );
}
