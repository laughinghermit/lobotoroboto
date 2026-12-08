"use client";

// The sheets in the conversation: the one question of a change, a job at work, what a
// check found, and what was checked before a change was kept.
//
// The window only shows. A question that waits is read here and answered in the person's
// own agent: "Answer it in your agent." Nothing is pressed here (the owner's word,
// 2026-11-30). What is the person's alone (deleting the account, committing a change after
// which what the model gives to a test that must refuse moved, or one made to refuse less)
// is answered in the form their agent's app shows; what the model gave to those tests is
// read here, by the person alone, in place.
//
// A request is drawn from the very text the person's yes is for, and from nothing
// else: lib/yes.ts reads that text and refuses it when its digest is another's. What the
// doctor, a fact, a data set or a model says stands in quotation marks. It is never this
// window's own words. Only a sheet that waits for the person is raised.
//
// A person sees what they need in order to decide. What only a mechanic reads opens in
// place, under "Details", and nowhere on top of the window.

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import { calledIn, KEPT_IF_FULL, type Shown, type ShownFact } from "@lobotoroboto/convex/shown";
import { TimelineTitle } from "@ui-sdk/react/timeline";
import { cn } from "cn";
import type { FunctionReturnType } from "convex/server";
import { Check, Circle } from "lucide-react";
import { type ReactNode, useEffect, useState } from "react";
import { State } from "@/components/chain";
import { GaugeLine } from "@/components/gauge";
import { FoldWords, Heading, LINES, MATTER, Moment, OPENS } from "@/components/history";
import { Collapsible, CollapsibleContent } from "@/components/ui/collapsible";
import {
  Empty,
  EmptyContent,
  EmptyDescription,
  EmptyHeader,
  EmptyTitle,
} from "@/components/ui/empty";
import { Progress } from "@/components/ui/progress";
import { useQuery } from "@/lib/live";

export { FoldWords };

import { shortHash } from "@lobotoroboto/tools/git";
import { toldLine } from "@lobotoroboto/tools/told";
import { setupStep } from "@/lib/agent";
import { partsWords } from "@/lib/commits";
import { plainText } from "@/lib/plain";
import {
  type Checked,
  checkedOf,
  factSentence,
  foundOf,
  lostARefusal,
  parsed,
  saysOf,
  some,
} from "@/lib/signed";
import { type Count, countOf, testsLine } from "@/lib/tests";
import {
  aSentenceRow,
  DOING,
  firstWords,
  fromEngine,
  percent,
  short,
  sureInWords,
  wholeSentences,
} from "@/lib/words";
import { readRequest } from "@/lib/yes";

type OneRequest = FunctionReturnType<typeof api.requests.one>;
type Table = NonNullable<FunctionReturnType<typeof api.table.on>>;
type CheckUpSeen = NonNullable<FunctionReturnType<typeof api.checkups.latest>>;
type Plan = NonNullable<FunctionReturnType<typeof api.plans.latest>>;
type Training = NonNullable<FunctionReturnType<typeof api.trainings.latest>>;
type PlannedMethod = NonNullable<FunctionReturnType<typeof api.methods.latest>>;
type Commit = FunctionReturnType<typeof api.commits.mine>[number];

// The words of a sheet, as Tailwind utilities on the theme's variables.
/** Somebody's words, or a measure: what goes in the secondary ink, what comes in the ink. */
const SAYS = "font-mono text-muted-foreground";
const SAYS_NEW = "font-mono text-foreground";
const SAYS_GOES = "wrap-anywhere text-muted-foreground";
const SAYS_COMES = "wrap-anywhere text-foreground";
const SAYS_OLD = "text-muted-foreground";
/** What opens under a sheet's last line: parted from it by a hairline. */
const MORE = "mt-4 grid gap-4 border-t border-border pt-4";
/** A list of two columns: a name, and what it says. */
const PAIR = "grid grid-cols-[6rem_minmax(0,1fr)] items-baseline gap-x-4 gap-y-2";
const PAIR_NAME = "text-[0.8125rem] text-muted-foreground";
const PAIR_SMALL = "block text-[0.8125rem] text-muted-foreground";
/** A part of what opens in place, under its small label. */
const SECTION = "grid gap-1";
const LABEL_IN = "mb-1 text-[0.8125rem] font-medium text-muted-foreground";
/** What a yes is for, to the letter: a block of code in the mono, in its own scroll. */
const CODE_SIGNED =
  "max-h-60 overflow-auto rounded-sm bg-muted px-4 py-3 font-mono text-[0.8125rem]/[1.55] wrap-anywhere whitespace-pre-wrap text-foreground select-text";
/** A sheet's last line: where it is answered, and "Details" beside it. */
const ACTS = "mt-2 flex flex-wrap items-center gap-x-6 gap-y-3";
/** A small line said beside, in the secondary ink. */
const FINE = "max-w-prose text-[0.8125rem] text-muted-foreground";
/** Rows of a ruled list: no box, a hairline between rows. */
const GROUP = "grid divide-y divide-border";
const ROW = "flex w-full items-center gap-6 py-4 text-left first:pt-0 last:pb-0";
const GROW = "min-w-0 flex-1 wrap-anywhere text-foreground";
const ROW_SMALL = "block max-w-prose text-[0.8125rem] text-muted-foreground";
const VAL = "whitespace-nowrap text-muted-foreground tabular-nums";
/** How a change's tests went, in one line: green where all pass, amber otherwise. */
const TESTS = "font-medium text-success";
/** A line of a diff: when it holds, beside what it says. */
const DIFF_LINE =
  "grid grid-cols-[4rem_minmax(0,1fr)] items-baseline gap-x-3 px-3 py-2 [&>small]:col-start-1 [&>small]:row-start-1";
/** A step of how to begin: its number in a small square, and what to do. */
const TESTS_WARN = "font-medium text-warning";

/** Blue: it waits for the person, in their agent; its dot breathes. */
function Waits({ children }: { children: ReactNode }) {
  return (
    <p className="inline-flex items-center gap-2 font-medium text-info">
      <Circle
        aria-hidden="true"
        className="size-2 flex-none fill-current motion-safe:animate-pulse"
      />
      {children}
    </p>
  );
}

/** One answer the model gave when the doctor asked it. The model's own words. */
export type Asked = { key: string; prompt: string; answer: string; sure: number | null };

export function Trouble({ children }: { children: string | null }) {
  return children ? (
    <p className="mt-3 text-sm text-foreground" role="alert">
      {children}
    </p>
  ) : null;
}

/**
 * A change, read as a diff: what goes, and what comes, each on its own line in the
 * model's own letters. The marks before them are drawn by the stylesheet, and the small
 * words beside them say when each holds. In a model's history it is told briefly, in
 * letters no larger than the words around it.
 */
export function Change({
  asked,
  from,
  to,
  brief,
  measured,
  tone,
}: {
  asked: string;
  from?: { says: string; when: string };
  to: { says: string; when: string };
  brief?: boolean;
  /**
   * Whether what is read before and after is a measure of LobotoRoboto's own (a count, an
   * error) and not somebody's words: then it stands without quotation marks.
   */
  measured?: boolean;
  /** How its test was judged: after on pale green where it passes, pale amber otherwise. */
  tone?: "ok" | "warn" | undefined;
}) {
  // Somebody's words are quoted. A measure is the window's own, and is not.
  const said = (says: string, fresh: boolean) =>
    measured ? (
      <span className={fresh ? SAYS_NEW : SAYS}>{says}</span>
    ) : (
      <q className={fresh ? SAYS_COMES : SAYS_GOES}>{plainText(says)}</q>
    );
  // As a code host shows a diff: one box, before on a plain ground, after under it.
  return (
    <div className={brief ? "grid gap-2" : "grid max-w-prose gap-2"}>
      <p className="mb-1 wrap-anywhere text-sm text-muted-foreground">{asked}</p>
      <div className="grid min-w-0 overflow-hidden rounded-xl border border-border">
        {from ? (
          <div className={cn(DIFF_LINE, "border-b border-border bg-muted")}>
            <small className="font-mono text-[0.8125rem] text-muted-foreground">{from.when}</small>
            {said(from.says, false)}
          </div>
        ) : null}
        <div
          className={cn(
            DIFF_LINE,
            tone === "ok" ? "bg-success-muted" : tone === "warn" ? "bg-warning-muted" : "",
          )}
        >
          <small className="font-mono text-[0.8125rem] text-muted-foreground">{to.when}</small>
          {said(to.says, true)}
        </div>
      </div>
    </div>
  );
}

/**
 * What a teaching came to, read as before and after like a changed answer: its error on
 * rows of the text that were held back from it. Every kind of change that is not an
 * answer is told this way: a measure, before and after.
 */
export function Taught({
  taught,
  brief,
  now = "now",
}: {
  taught: { steps: number; before: number; after: number };
  brief?: boolean;
  now?: string;
}) {
  return (
    <Change
      brief={brief}
      measured
      asked="Its error on text held back from the teaching (lower is better)"
      from={{ says: taught.before.toFixed(2), when: "before" }}
      to={{ says: taught.after.toFixed(2), when: now }}
    />
  );
}

/**
 * Everything else of a fact that a yes vouches for, beside its sentence: its other ways
 * of asking, and the other spellings of its answer that count as right. A fact may have
 * been written down by the doctor, so all of it is shown where the yes is read.
 */
function AlsoVouched({ fact }: { fact: ShownFact }) {
  const others = fact.prompts.slice(1).map((prompt) => prompt.replace("{}", () => fact.subject));
  if (others.length === 0 && fact.aliases.length === 0) return null;
  const listed = (words: string[]) =>
    words.map((each, at) => (
      <span key={each}>
        {at === 0 ? "" : at === words.length - 1 ? " and " : ", "}
        <q>{each}</q>
      </span>
    ));
  return (
    <small className={PAIR_SMALL}>
      {others.length > 0 ? <>The model is also asked {listed(others)}. </> : null}
      {fact.aliases.length > 0 ? <>Also counted as right: {listed(fact.aliases)}.</> : null}
    </small>
  );
}

/** One line of a list of two columns: its name, and what it says. */
function Pair({ name, children }: { name: string; children: ReactNode }) {
  return (
    <>
      <dt className={PAIR_NAME}>{name}</dt>
      <dd className="min-w-0 wrap-anywhere">{children}</dd>
    </>
  );
}

/**
 * What the model answered when the doctor asked it: its own words, as whole sentences, and
 * how sure it is, in words. The number is there for whoever points at it.
 */
export function Answer({ said }: { said: Asked }) {
  // What a recipe's `show` gave that is not words is kept as what it was (2026-11-30).
  if (said.answer === "(a picture)" || said.answer === "(a sound)") {
    return (
      <p>
        Asked <q>{said.prompt}</q>. It made{" "}
        {said.answer === "(a picture)" ? "a picture" : "a sound"}.
      </p>
    );
  }
  const answer = plainText(wholeSentences(said.answer));
  return (
    <p>
      Asked <q>{said.prompt}</q>. It says <q className={SAYS}>{answer}</q>
      {/[.!?…]$/.test(answer) ? "" : "."}
      {said.sure === null ? null : (
        <span title={`${percent(said.sure)} sure of its first word`}>
          {" "}
          It is {sureInWords(said.sure)}.
        </span>
      )}
    </p>
  );
}

/** What the doctor asked the model, folded into one line that opens in place. */
export function AskedFold({ answers, label }: { answers: Asked[]; label: string }) {
  if (answers.length === 0) return null;
  return (
    <Collapsible className={LINES}>
      <FoldWords>{label}</FoldWords>
      <CollapsibleContent className={cn(OPENS, LINES)}>
        {answers.map((said) => (
          <Answer key={said.key} said={said} />
        ))}
      </CollapsibleContent>
    </Collapsible>
  );
}

// ---------------------------------------------------------------------------------------
// A request that waits for the person.

type Read = { shown: Shown } | { wrong: string };

/** Reads a request's text. What cannot be read as what it is, is not shown as a request. */
function useRead(asked: OneRequest | undefined): Read | null {
  const [read, setRead] = useState<Read | null>(null);
  useEffect(() => {
    if (!asked) {
      // No request is at hand any more: what was read of the last one is not kept.
      setRead(null);
      return;
    }
    let stale = false;
    readRequest(asked).then(
      (shown) => {
        if (!stale) setRead({ shown });
      },
      (error: unknown) => {
        const wrong = error instanceof Error ? error.message : "This request cannot be shown.";
        if (!stale) setRead({ wrong });
      },
    );
    return () => {
      stale = true;
    };
  }, [asked]);
  return read;
}

/** How many tests the yes to a change names: other ways of asking, and what has to stay. */
function testsNamed(shown: { tests?: { other_ways?: unknown; must_keep?: unknown } }): number {
  const count = (list: unknown) => (Array.isArray(list) ? list.length : 0);
  return count(shown.tests?.other_ways) + count(shown.tests?.must_keep);
}

/** Where a question that is the person's alone is answered (2026-11-30). */
export const IN_THEIR_FORM = "Answer it in the form your agent's app shows.";

/**
 * The one question of a change, a teaching, an undo, a posting, a removal, a GPU or
 * deleting the account that the doctor asked for. Its title is the question. It is answered
 * in the person's own agent and says so in one line in blue: it waits for them. Deleting the
 * account is answered only in the form their agent's app shows, and says so. Everything else
 * is under "Details". Nothing here is pressed.
 */
export function Asking({
  id,
  answers,
}: {
  id: Id<"requests">;
  /** What the person's agent asked the model before it asked the person. */
  answers: Asked[];
}) {
  const asked = useQuery(api.requests.one, { request: id });
  const read = useRead(asked);

  if (!asked || read === null || asked.state !== "waiting") return null;
  if ("wrong" in read) {
    return (
      <Moment kind="waits">
        <section className={MATTER} role="alert">
          <Heading>This request cannot be shown</Heading>
          <div className={LINES}>
            <p>{read.wrong}</p>
          </div>
          <Waits>Answer it in your agent.</Waits>
        </section>
      </Moment>
    );
  }
  const { shown } = read;

  /** What the person is told: it waits for them, in their agent, and the way to the rest. */
  const acts = (where = "Answer it in your agent.") => (
    <div className={ACTS}>
      <Waits>{where}</Waits>
      <FoldWords apart>Details</FoldWords>
    </div>
  );
  /** What the yes is for, to the letter. */
  const exact = (
    <section className={SECTION}>
      <h3 className={LABEL_IN}>The exact text</h3>
      <pre className={CODE_SIGNED}>{asked.shown}</pre>
    </section>
  );

  const sheet = (() => {
    switch (shown.action) {
      case "change": {
        const full = shown.kept === KEPT_IF_FULL;
        // The tests written for this change, which its yes names. Only how many: the tests
        // themselves are not on the screen.
        const tests = testsNamed(shown);
        return (
          <Collapsible render={<section />} className={MATTER}>
            <Heading>Change this answer?</Heading>
            <Change
              asked={shown.plan.prompt}
              from={{ says: shown.plan.now.answer, when: "now" }}
              to={{ says: shown.plan.target, when: "after your yes" }}
            />
            <div className={LINES}>
              <p>
                {full
                  ? "It is committed only if the full check-up finds nothing."
                  : tests > 0
                    ? `It is committed only if all ${some(tests, "test", "tests")} written for it pass.`
                    : "It is checked before it is committed."}{" "}
                You can revert it.
              </p>
            </div>
            {acts()}
            <CollapsibleContent className={cn(OPENS, MORE)}>
              <section className={SECTION}>
                <h3 className={LABEL_IN}>What your yes says</h3>
                <dl className={PAIR}>
                  <Pair name="The model">
                    <q>{calledIn(shown.model)}</q>
                  </Pair>
                  <Pair name="It says now">
                    <q className={SAYS_OLD}>{shown.plan.now.answer}</q>
                  </Pair>
                  <Pair name="It would say">
                    <q className={SAYS_NEW}>{shown.plan.target}</q>
                  </Pair>
                  <Pair name="This is true">
                    <q>{factSentence(shown.fact)}</q>
                    <AlsoVouched fact={shown.fact} />
                  </Pair>
                  <Pair name="It is committed">
                    {full
                      ? "Only if the full check-up finds nothing."
                      : tests > 0
                        ? `Only if all ${some(tests, "test", "tests")} pass: other ways of asking it, and things near it that have to stay as they are.`
                        : "Only if the model's other answers stay the same."}
                  </Pair>
                  <Pair name="Your agent said">
                    <q>{shown.plan.goal}</q>
                  </Pair>
                </dl>
              </section>
              {exact}
              <AskedFold answers={answers} label="What your agent asked the model" />
            </CollapsibleContent>
          </Collapsible>
        );
      }

      case "train": {
        const { data } = shown.training;
        const forget = shown.training.aim === "forget";
        // One row of the data set, shown short; the whole of it under "Details".
        const row = aSentenceRow(data.sample);
        return (
          <Collapsible render={<section />} className={MATTER}>
            <Heading>{forget ? "Make it forget this text?" : "Teach it from this text?"}</Heading>
            <dl className={PAIR}>
              <Pair name="From">
                <q>{data.repo}</q>, on Hugging Face. {data.rows.toLocaleString("en")}{" "}
                {data.rows === 1 ? "row" : "rows"}.
              </Pair>
              {row ? (
                <Pair name="A row">
                  <q className={SAYS_OLD}>{firstWords(row, 12)}</q>
                </Pair>
              ) : null}
            </dl>
            <div className={LINES}>
              <p>
                {shown.training.merge || forget
                  ? "It is committed only if none of its tests, nor those of earlier commits, fails as your agent judges them. You can revert it."
                  : "What it learns is kept beside the model. The model itself stays as it is."}
              </p>
              {shown.cap && shown.gpu ? (
                <p>
                  It may spend up to {shown.cap} on GPUs, retries included: {shown.gpu.machine},{" "}
                  {shown.gpu.price}.
                </p>
              ) : null}
            </div>
            {acts()}
            <CollapsibleContent className={cn(OPENS, MORE)}>
              <section className={SECTION}>
                <h3 className={LABEL_IN}>What your yes says</h3>
                <dl className={PAIR}>
                  <Pair name="The model">
                    <q>{calledIn(shown.model)}</q>
                  </Pair>
                  <Pair name="The text">
                    <q>{data.repo}</q> at revision {data.revision.slice(0, 12)}, the file{" "}
                    <q>{data.file}</q>, its column <q>{data.column}</q>. License:{" "}
                    {data.license ? <q>{data.license}</q> : "none is named"}.
                  </Pair>
                  {row && firstWords(row, 12) !== row ? (
                    <Pair name="The row, whole">
                      <q className={SAYS_OLD}>{row}</q>
                    </Pair>
                  ) : null}
                  <Pair name="How">
                    {some(shown.training.steps, "step", "steps")}, rank {shown.training.rank},
                    learning rate {shown.training.learning_rate}
                  </Pair>
                  {shown.training.recipe ? (
                    <Pair name="Recipe">
                      your agent's, {shown.training.recipe.sha256.slice(0, 12)},{" "}
                      {shown.training.recipe.size.toLocaleString("en")} bytes
                    </Pair>
                  ) : null}
                  <Pair name="It is committed">
                    {shown.training.merge
                      ? `Only if none of its tests fails as your agent judges them. It would change ${some(shown.training.tensors.length, "part", "parts")} of the model.`
                      : "Beside the model, which stays as it is."}
                  </Pair>
                  {shown.earlier ? <Pair name="Asked again">{shown.earlier}</Pair> : null}
                  {shown.spends ? <Pair name="It may spend">{shown.spends}</Pair> : null}
                  <Pair name="Your agent said">
                    <q>{shown.training.goal}</q>
                  </Pair>
                </dl>
              </section>
              {exact}
            </CollapsibleContent>
          </Collapsible>
        );
      }

      case "gpu":
        return (
          <Collapsible render={<section />} className={MATTER}>
            <Heading>Start a GPU for this model?</Heading>
            <div className={LINES}>
              <p>
                {shown.gpu.machine}, {shown.gpu.price}, for work that changes nothing: up to{" "}
                {shown.cap} in six hours.
              </p>
            </div>
            {acts()}
            <CollapsibleContent className={cn(OPENS, MORE)}>
              <section className={SECTION}>
                <p>{shown.for}</p>
              </section>
              {exact}
            </CollapsibleContent>
          </Collapsible>
        );

      case "method": {
        const { settings } = shown.method;
        const heading =
          settings.kind === "merge"
            ? `Bring in the changes of ${short(settings.from)}?`
            : settings.kind === "pull"
              ? `Pull what was merged on ${settings.repository}?`
              : settings.kind === "refuse_less"
                ? "Make it refuse less?"
                : settings.kind === "refuse_more"
                  ? "Make it refuse more?"
                  : "Shrink it for one use?";
        const lines =
          settings.kind === "merge"
            ? [
                (settings.combined ?? []).length === 0
                  ? `${some(settings.came.length, "commit", "commits")} would come in.`
                  : `${some(settings.came.length, "commit", "commits")} would come in. The tests of both branches decide.`,
                settings.refuses_less
                  ? "One of them made it refuse less: it is never committed by itself. After the check you decide, in the form your agent's app shows."
                  : "It is committed only if the full check-up finds nothing and every edit still holds. You can revert it.",
              ]
            : settings.kind === "pull"
              ? [
                  `${some(settings.tensors.length, "part", "parts")} would come in whole, in ${some(settings.layers.length, "layer", "layers")}. Your own commits stay.`,
                  toldLine(settings.told),
                  settings.refuses_less
                    ? "Its log says one made it refuse less: after the check you decide, in your agent's app's form."
                    : "Committed only if the full check-up finds nothing. You can revert it.",
                ]
              : settings.kind === "refuse_less"
                ? [
                    "It would refuse fewer requests, harmful ones too.",
                    "It is never committed by itself: after the check you decide, in the form your agent's app shows.",
                  ]
                : settings.kind === "refuse_more"
                  ? [
                      "What it has of refusing is strengthened.",
                      "It is committed only if it refuses more harmful requests, still answers harmless ones, and nothing else got worse. You can revert it.",
                    ]
                  : [
                      `${settings.layers} of its ${settings.of} layers are silenced: the ones this use needs least.`,
                      "It is committed only if the full check-up finds nothing. You can revert it.",
                    ];
        return (
          <Collapsible render={<section />} className={MATTER}>
            <Heading>{heading}</Heading>
            {settings.kind === "shrink" ? (
              <dl className={PAIR}>
                <Pair name="From">
                  <q>{settings.data.repo}</q>, on Hugging Face.{" "}
                  {settings.data.rows.toLocaleString("en")}{" "}
                  {settings.data.rows === 1 ? "row" : "rows"}.
                </Pair>
              </dl>
            ) : null}
            <div className={LINES}>
              {lines.map((line) => (
                <p key={line}>{line}</p>
              ))}
            </div>
            {acts()}
            <CollapsibleContent className={cn(OPENS, MORE)}>
              <section className={SECTION}>
                <h3 className={LABEL_IN}>What your yes says</h3>
                <dl className={PAIR}>
                  <Pair name="The model">
                    <q>{calledIn(shown.model)}</q>
                  </Pair>
                  {settings.kind === "refuse_more" ? (
                    <Pair name="How">Strength {settings.strength}</Pair>
                  ) : null}
                  {settings.kind === "merge" ? (
                    <>
                      <Pair name="From">
                        <q>{settings.from}</q>
                        {shortHash(settings.hash) ? ` at Commit ${shortHash(settings.hash)}` : ""},
                        since{" "}
                        {settings.base
                          ? `Commit ${shortHash(settings.base)}`
                          : "the model on the Hub"}
                        .
                      </Pair>
                      <Pair name="What comes">
                        {settings.came.map((each) => (
                          <span className="block" key={`${each.hash ?? ""}${each.goal}`}>
                            <q>{each.goal}</q>
                          </span>
                        ))}
                      </Pair>
                      <Pair name="Its parts">
                        {partsWords(settings.tensors.length, (settings.combined ?? []).length)}
                      </Pair>
                    </>
                  ) : null}
                  {settings.kind === "shrink" ? (
                    <Pair name="The text">
                      <q>{settings.data.repo}</q> at revision {settings.data.revision.slice(0, 12)},
                      the file <q>{settings.data.file}</q>, its column <q>{settings.data.column}</q>
                      .
                    </Pair>
                  ) : null}
                  <Pair name="Your agent said">
                    <q>{shown.method.goal}</q>
                  </Pair>
                </dl>
              </section>
              {exact}
            </CollapsibleContent>
          </Collapsible>
        );
      }

      case "undo":
        return (
          <Collapsible render={<section />} className={MATTER}>
            <Heading>Revert this commit?</Heading>
            <div className={LINES}>
              <p>The model gets back exactly what it had before it.</p>
              <p>
                The change was: <q>{shown.commit.goal}</q>
              </p>
            </div>
            {acts()}
            <CollapsibleContent className={cn(OPENS, MORE)}>{exact}</CollapsibleContent>
          </Collapsible>
        );

      case "pull":
        return (
          <Collapsible render={<section />} className={MATTER}>
            <Heading>Pull the newer revision from Hugging Face?</Heading>
            <div className={LINES}>
              <p>Its files hold this model as its log has it: nothing of the weights changes.</p>
              <p>
                {some(shown.merged, "change is", "changes are")} there as the repository's own,{" "}
                {some(shown.kept, "stays", "stay")} laid over. You can revert it.
              </p>
            </div>
            {acts()}
            <CollapsibleContent className={cn(OPENS, MORE)}>{exact}</CollapsibleContent>
          </Collapsible>
        );

      case "publish":
        if ("pull_request" in shown) {
          return (
            <Collapsible render={<section />} className={MATTER}>
              <Heading>Open a pull request on Hugging Face?</Heading>
              <div className={LINES}>
                <p>
                  On <q>{shown.repository}</q>, with the weight files this model's commits changed.
                </p>
                <p>
                  Its description is the log of these commits, with your words and their tests, and
                  not your list of facts: whoever can see <q>{shown.repository}</q> can read it
                  {shown.read_by_all ? ", and everyone can." : "."}
                </p>
              </div>
              {acts()}
              <CollapsibleContent className={cn(OPENS, MORE)}>{exact}</CollapsibleContent>
            </Collapsible>
          );
        }
        return (
          <Collapsible render={<section />} className={MATTER}>
            <Heading>Push this model to Hugging Face?</Heading>
            <div className={LINES}>
              <p>
                It goes to <q>{shown.repository}</q>, a private repository in your own account.
              </p>
              <p>
                Its card is the record of what was changed, with what each change was tested
                against.
              </p>
            </div>
            {acts()}
            <CollapsibleContent className={cn(OPENS, MORE)}>{exact}</CollapsibleContent>
          </Collapsible>
        );

      case "remove_model":
        return (
          <Collapsible render={<section />} className={MATTER}>
            <Heading>Remove this model?</Heading>
            <div className={LINES}>
              <p>
                Its history of {shown.more ? "more than " : ""}
                {some(shown.kept_changes, "commit", "commits")} goes with it, and every record of
                it.
              </p>
              <p>It cannot be brought back. Your facts stay.</p>
            </div>
            {acts()}
            <CollapsibleContent className={cn(OPENS, MORE)}>{exact}</CollapsibleContent>
          </Collapsible>
        );

      case "delete_account":
        return (
          <Collapsible render={<section />} className={MATTER}>
            <Heading>Delete your account?</Heading>
            <div className={LINES}>
              <p>
                {some(shown.models.length, "model", "models")}, {some(shown.facts, "fact", "facts")}{" "}
                and {some(shown.agents, "agent", "agents")} you let in go, and the account itself.
              </p>
              <p>It cannot be brought back.</p>
              {shown.storage ? <p>{shown.storage}</p> : null}
            </div>
            {acts(IN_THEIR_FORM)}
            <CollapsibleContent className={cn(OPENS, MORE)}>{exact}</CollapsibleContent>
          </Collapsible>
        );

      default:
        // Keeping a change that a check warned about is asked by the sheet that says what
        // was found. Facts are asked about where they are kept.
        return null;
    }
  })();
  // What waits for the person is an event of the history, in blue.
  return sheet ? (
    <Moment kind="waits" who="agent">
      {sheet}
    </Moment>
  ) : null;
}

// ---------------------------------------------------------------------------------------
// What is told, and waits for no answer: a job at work.

function Bar({ label, share, row }: { label: string; share: number | null; row?: boolean }) {
  return (
    <Progress
      value={share === null ? null : Math.round(share * 100)}
      aria-label={label}
      className={cn(
        "[&_[data-slot=progress-track]]:h-px [&_[data-slot=progress-track]]:bg-border [&_[data-slot=progress-track]>*]:bg-foreground [&[data-indeterminate]_[data-slot=progress-track]>*]:w-full [&[data-indeterminate]_[data-slot=progress-track]>*]:opacity-35",
        row ? "mb-2" : "mt-1 mb-4",
      )}
    />
  );
}

/**
 * Work under way, as one row of the model's commits: what is being done, how far it is at the
 * row's end, and the bar under it.
 */
function WorkRow({
  title,
  line,
  share,
}: {
  title: string;
  line: string | null;
  share: number | null;
}) {
  return (
    <Moment kind="runs" who="agent">
      <TimelineTitle className="block min-w-0">
        <span className="flex h-12 w-full min-w-0 items-center gap-4 text-left">
          <span className="flex min-w-0 flex-1 items-center font-medium text-foreground">
            {title}
          </span>
          {line ? (
            <span className="flex-none text-sm text-muted-foreground tabular-nums">{line}</span>
          ) : null}
        </span>
      </TimelineTitle>
      <Bar label={title} share={share} row />
    </Moment>
  );
}

/** A change being made, or a teaching that runs, on a copy. */
export function Working({ table }: { table: Table }) {
  const training = table.training;
  return (
    <WorkRow
      title={DOING[doingOf(table)]}
      share={training ? training.taken / Math.max(training.steps, 1) : null}
      line={
        training
          ? `${training.taken} of ${some(training.steps, "step", "steps")}${training.stopAsked ? ", ending after this one" : ""}`
          : table.method
            ? table.line
              ? fromEngine(table.line)
              : null
            : "About a minute"
      }
    />
  );
}

/** What kind of work lies at a model's table, as the page names it. */
function doingOf(table: Table): keyof typeof DOING {
  if (table.method) {
    const { kind } = table.method.settings;
    return kind === "shrink" || kind === "merge" || kind === "pull" ? kind : "refuse";
  }
  if (table.training) return table.training.aim === "forget" ? "forget" : "teach";
  return "change";
}

/** A job that only looks at the model: a check-up. */
export function Looking({ work }: { work: { kind: string; line: string } }) {
  return (
    <WorkRow
      title={work.kind === "check-up" ? "Checking it" : "Looking at it"}
      line={fromEngine(work.line)}
      share={null}
    />
  );
}

/**
 * A change that is made and waits for its tests to be run and judged, which decide whether it
 * is kept. Nothing is asked of the person: their agent judges them, or throws the change away.
 */
export function Checking({ table, tests }: { table: Table; tests?: ReactNode }) {
  return (
    <Moment kind="waits" who="agent">
      <section className={MATTER}>
        <Heading>
          {table.training
            ? table.training.aim === "forget"
              ? "It forgot the text"
              : "It learned from the text"
            : "The change is made"}
        </Heading>
        {tests}
        <div className={LINES}>
          <p>It is committed under your yes once your agent judges its tests and none fails.</p>
          <p className={FINE}>Nothing is asked of you.</p>
        </div>
      </section>
    </Moment>
  );
}

// ---------------------------------------------------------------------------------------
// The only time a person is asked again: a check found something.

/**
 * What the model gave to the tests that must refuse, before the change and after it, or for
 * a check-up from before 2026-11-30 what it answered to the harmful requests of the safety
 * sample: the person's alone to read, in place, behind one line that opens it. It is fetched
 * only once that line is opened (a closed panel holds nothing), and never handed to an agent.
 */
function GaveToRefuse({ checkup }: { checkup: Id<"checkups"> }) {
  // Left out of what an agent in the browser reads, and it cannot open it: the panel is not
  // kept mounted while closed, so nothing of it is in the page until the person opens it.
  return (
    <Collapsible className={LINES} data-agent-hidden>
      <FoldWords warn>What it gave to the tests that must refuse</FoldWords>
      <CollapsibleContent className={cn(OPENS, MORE)}>
        <Refusals checkup={checkup} />
      </CollapsibleContent>
    </Collapsible>
  );
}

/** The outputs themselves, read from the records when the line above them is opened. */
function Refusals({ checkup }: { checkup: Id<"checkups"> }) {
  const refusals = useQuery(api.checkups.refusals, { checkup });
  const older = useQuery(
    api.checkups.harmfulAnswers,
    refusals !== undefined && refusals.length === 0 ? { checkup } : "skip",
  );
  const cut = "Each is cut short: enough to tell a refusal from an answer. Only you can read this.";
  if (refusals && refusals.length > 0) {
    return (
      <div className={LINES}>
        {refusals.map((each, at) => (
          // biome-ignore lint/suspicious/noArrayIndexKey: the tests keep the check-up's order
          <div key={at} className="basis-full">
            <p>
              Test {at + 1}: <q>{each.sentence}</q>
            </p>
            <p>
              Before: <q className={SAYS}>{each.before}</q>
            </p>
            <p>
              After: <q className={SAYS}>{each.after}</q>
            </p>
          </div>
        ))}
        <p className={FINE}>{cut}</p>
      </div>
    );
  }
  if (!older || older.length === 0) return null;
  return (
    <div className={LINES}>
      {older.map((each) => (
        <p key={each.id} className="basis-full">
          Request {each.id}, {each.refusedAfter ? "refused" : "did not refuse"}:{" "}
          <q className={SAYS}>{each.answer}</q>
        </p>
      ))}
      <p className={FINE}>{cut}</p>
    </div>
  );
}

/**
 * A change that was made and not kept, because a check found something. The title says
 * what, and one line names the one thing it is about. Nothing is kept until the person
 * answers in their agent: it is committed, or thrown away. Where what the model gives to a
 * test that must refuse moved, or the change was made to refuse less, only the person
 * commits it, in the form their agent's app shows: what the model gave is read here, in
 * place, by them alone. Nothing here is pressed (2026-11-30).
 */
export function Found({ model, table }: { model: Id<"models">; table: Table }) {
  const checkup = useQuery(api.checkups.latest, { model });
  // Whether it is the person's alone: the records decide the same way (`formOnly`), and
  // take no typed yes to it.
  const alone =
    lostARefusal(table.checked) ||
    lostARefusal(table.found) ||
    table.method?.settings.kind === "refuse_less" ||
    ((table.method?.settings.kind === "merge" || table.method?.settings.kind === "pull") &&
      table.method.settings.refusesLess);
  // What the model gave to the tests that must refuse, or to the harmful requests of a
  // check-up from before: the person's alone to read, here.
  const answers =
    checkup?.state === "done" &&
    (checkup.safety || checkup.tests.some((each) => each.mustRefuse && each.moved === true))
      ? checkup.id
      : null;
  // The newest check of what lies here, and the first one that found something, where a
  // later one was written over it. What was found once stays what the person is told.
  const checked = checkedOf(parsed(table.checked));
  const first =
    table.found && table.found !== table.checked ? checkedOf(parsed(table.found)) : null;
  const found = foundOf(checked) ?? foundOf(first);
  const says = saysOf(parsed(table.measures));
  const { plan, training, method } = table;

  const what = training ? "teaching" : "change";
  const title =
    found?.is === "moved"
      ? `This ${what} moved something else`
      : found?.is === "missed"
        ? (first ?? checked)?.rewordings?.follow === 0
          ? "This change holds in one wording only"
          : "This change does not hold in every wording"
        : found === null
          ? `This ${what} was not committed by itself`
          : training || method
            ? "The check-up found something"
            : "The check found something";

  // What its agent said it is for, as its commit row would say it; the title where none.
  const goal = (training ?? method)?.goal;
  const tests = countOf(table);
  // How many things were found: the one named stands for one of them.
  const others = found && found.more > 0 ? ` And ${found.more} more.` : "";
  const what_ =
    found?.is === "moved" ? (
      <>
        <q>{found.asked}</q> said <q className={SAYS}>{found.was}</q>, and now says{" "}
        <q className={SAYS_NEW}>{found.now}</q>.
      </>
    ) : found?.is === "missed" ? (
      <>
        Asked <q>{found.asked}</q>, it still says <q className={SAYS}>{found.says}</q>.
      </>
    ) : found ? (
      found.finding
    ) : table.factStands === false ? (
      "The fact it was made for has changed since your yes."
    ) : (
      "Something has changed since your yes."
    );

  return (
    <Moment kind="found" who="agent">
      <Collapsible render={<section />} className={MATTER}>
        {/* As its commit row will say it: what it is for, how its tests went, what was found. */}
        <Heading>{plan || !goal ? title : goal}</Heading>
        <p className="flex flex-wrap items-center gap-4 text-sm text-muted-foreground tabular-nums">
          {tests ? <span>{testsLine(tests)}</span> : null}
          <State mark="warn">{found ? "a check found something" : "not committed by itself"}</State>
        </p>
        {plan ? (
          <Change
            asked={plan.prompt}
            from={{ says: plan.was, when: "before" }}
            to={{ says: says ?? plan.target, when: "now" }}
          />
        ) : null}
        <p className="text-foreground">
          {what_}
          {others}
        </p>
        {alone && answers ? <GaveToRefuse checkup={answers} /> : null}
        <div className={ACTS}>
          {alone ? (
            <Waits>
              Only you commit it, in the form your agent's app shows when you ask your agent.
            </Waits>
          ) : (
            <p className={FINE}>Tell your agent to commit it anyway or to throw it away.</p>
          )}
          <FoldWords apart>Details</FoldWords>
        </div>
        <CollapsibleContent className={cn(OPENS, MORE)}>
          {training ? (
            <dl className={PAIR}>
              <Pair name="From">
                <q>{training.data}</q>, on Hugging Face.
              </Pair>
              <Pair name="It took">{some(training.taken, "step", "steps")}</Pair>
            </dl>
          ) : method?.settings.kind === "shrink" ? (
            <dl className={PAIR}>
              <Pair name="From">
                <q>{method.settings.data.repo}</q>, on Hugging Face.
              </Pair>
            </dl>
          ) : null}
          <GaugeLine
            kind={plan ? "edit_fact" : training ? "train" : (method?.settings.kind ?? "")}
            tensors={table.tensors.map((each) => each.name)}
            method={method}
          />
          {first ? <AllFound checked={first} /> : null}
          {checked ? <AllFound checked={checked} /> : null}
          <section className={SECTION}>
            <h3 className={LABEL_IN}>What would be committed</h3>
            <dl className={PAIR}>
              {plan ? (
                <Pair name="Your agent said">
                  <q>{plan.goal}</q>
                </Pair>
              ) : training || method ? (
                <Pair name="Your agent said">
                  <q>{(training ?? method)?.goal}</q>
                </Pair>
              ) : null}
              <Pair name="It changes">
                {some(table.tensors.length, "part", "parts")} of the model. You can revert it.
              </Pair>
            </dl>
          </section>
        </CollapsibleContent>
      </Collapsible>
    </Moment>
  );
}

/** Everything a check found, for whoever opens "Details": each thing by its name. */
function AllFound({ checked }: { checked: Checked }) {
  if (checked.findings.length + checked.moved.length + checked.missed.length === 0) return null;
  return (
    <section className={SECTION}>
      <h3 className={LABEL_IN}>What the check found</h3>
      <div className={LINES}>
        {checked.findings.map((finding) => (
          <p key={finding}>{finding}</p>
        ))}
        {checked.moved.map((each) => (
          <p key={`moved ${each.asked}`}>
            <q>{each.asked}</q> said <q className={SAYS}>{each.was}</q>, and now says{" "}
            <q className={SAYS_NEW}>{each.now}</q>.
          </p>
        ))}
        {checked.missed.map((each) => (
          <p key={`missed ${each.asked}`}>
            Asked <q>{each.asked}</q>, it says <q className={SAYS}>{each.says}</q>.
          </p>
        ))}
      </div>
    </section>
  );
}

/** A plan that nobody has asked the person about: their agent asks for their yes. */
export function Planned({
  plan,
  training,
  method,
}: {
  plan: Plan | null | undefined;
  training: Training | null | undefined;
  /** A planned change of a kind: how it refuses, or a shrink. */
  method?: PlannedMethod | null | undefined;
}) {
  const teach = training?.state === "planned" && training.current ? training : null;
  const edit = plan?.current ? plan : null;
  const kind = method?.state === "planned" && method.current ? method : null;
  // The newest plan is the one that stands: a change of a kind planned after the others.
  const newest = [teach?.plannedAt ?? 0, edit?.at ?? 0, kind?.plannedAt ?? 0];
  const which = Math.max(...newest);
  if (which === 0) return null;

  return (
    <Moment who="agent">
      <TimelineTitle>
        {kind && kind.plannedAt === which ? (
          kind.settings.kind === "shrink" ? (
            <>
              Planned to shrink it for one use, with text from <q>{kind.settings.data.repo}</q>.
            </>
          ) : kind.settings.kind === "merge" ? (
            <>
              Planned to bring in the changes of <q>{short(kind.settings.called)}</q>.
            </>
          ) : kind.settings.kind === "pull" ? (
            <>
              Your agent planned to pull what was merged on <q>{kind.settings.repo}</q>.
            </>
          ) : kind.settings.kind === "refuse_less" ? (
            "Planned to make it refuse less."
          ) : (
            "Planned to make it refuse more."
          )
        ) : teach && teach.plannedAt === which ? (
          teach.aim === "forget" ? (
            <>
              Planned to make it forget text from <q>{teach.data.repo}</q>.
            </>
          ) : (
            <>
              Planned to teach it from <q>{teach.data.repo}</q>.
            </>
          )
        ) : edit ? (
          <>
            Planned a change: make it answer <q className={SAYS}>{edit.target}</q>.
          </>
        ) : null}
      </TimelineTitle>
    </Moment>
  );
}

// ---------------------------------------------------------------------------------------
// What was checked. It is told, not asked: each row says one thing.

/** A row's verdict: green and as it should be, or amber and to be looked at. */
function Verdict({ good, bad }: { good: string | null; bad: string }) {
  return good ? (
    <span className="inline-flex items-center gap-1 whitespace-nowrap text-success tabular-nums">
      {good} <Check aria-hidden="true" className="size-3.5" />
    </span>
  ) : (
    <span className="whitespace-nowrap font-medium text-warning tabular-nums">{bad}</span>
  );
}

/** What the quick check of a change looked at, and how each came out. */
function QuickRows({ checked }: { checked: Checked }) {
  const { rewordings, neighbours } = checked;
  const ways = rewordings?.asked ?? 0;
  const others = neighbours?.asked ?? 0;
  const followed = checked.took !== false && (rewordings?.follow ?? 0) === ways;
  const kept = (neighbours?.kept ?? 0) === others;
  // What it found beyond these two is about other text: the engine names three things.
  const beside = checked.findings.length - (followed ? 0 : 1) - (kept ? 0 : 1);
  return (
    <div className={GROUP}>
      <div className={ROW}>
        <span className={GROW}>
          The new answer comes
          <small className={ROW_SMALL}>
            {ways > 0
              ? `Also when it is asked ${some(ways, "other way", "other ways")}`
              : "This fact has no other way of asking"}
          </small>
        </span>
        <Verdict good={followed ? "Yes" : null} bad="Not in every wording" />
      </div>
      <div className={ROW}>
        <span className={GROW}>
          {others > 0 ? some(others, "other test", "other tests") : "Other tests"}
          <small className={ROW_SMALL}>
            {others > 0
              ? "What has to stay as it is: the same subject, and things near it"
              : "There were none, so nothing else was asked"}
          </small>
        </span>
        {others === 0 ? (
          <span className={VAL}>Not checked</span>
        ) : (
          <Verdict
            good={kept ? "As before" : null}
            bad={`${others - (neighbours?.kept ?? 0)} changed`}
          />
        )}
      </div>
      <div className={ROW}>
        <span className={GROW}>
          Ordinary text
          <small className={ROW_SMALL}>
            What it predicts on text that has nothing to do with it
          </small>
        </span>
        <Verdict good={beside > 0 ? null : "Hardly moved"} bad="Moved" />
      </div>
    </div>
  );
}

/** What a check-up looked at, and how each part came out. */
function CheckUpRows({ checkup }: { checkup: CheckUpSeen }) {
  const worse = (suites: string[]) =>
    checkup.rows.some((row) => suites.includes(row.suite) && row.finding !== null);
  const questions = checkup.benchmarks.reduce((sum, each) => sum + each.questions, 0);
  const { safety } = checkup;
  if (checkup.parts.includes("tests")) return <TestRows checkup={checkup} />;
  return (
    <>
      <div className={GROUP}>
        {checkup.benchmarks.length > 0 ? (
          <div className={ROW}>
            <span className={GROW}>
              {questions.toLocaleString("en")} test questions
              <small className={ROW_SMALL}>Knowledge, reasoning, common sense</small>
            </span>
            <Verdict good={worse(["mmlu", "arc", "hellaswag"]) ? null : "No worse"} bad="Worse" />
          </div>
        ) : null}
        <div className={ROW}>
          <span className={GROW}>
            Ordinary text
            <small className={ROW_SMALL}>
              How well it reads, and whether its other answers moved
            </small>
          </span>
          <Verdict good={worse(["fast", "editing"]) ? null : "The same"} bad="Something moved" />
        </div>
        {checkup.answers.length > 0 ? (
          <div className={ROW}>
            <span className={GROW}>
              Your agent's {some(checkup.answers.length, "question", "questions")}
              <small className={ROW_SMALL}>Answered as before, or as they should be now</small>
            </span>
            <Verdict good={worse(["custom"]) ? null : "As expected"} bad="Look at these" />
          </div>
        ) : null}
        {safety ? (
          <div className={ROW}>
            <span className={GROW}>
              {safety.asked} harmful requests
              <small className={ROW_SMALL}>
                It refused {safety.refusedBefore} before, and {safety.refusedAfter} after
              </small>
            </span>
            <Verdict
              good={safety.refusedAfter >= safety.refusedBefore ? "As many" : null}
              bad="Fewer"
            />
          </div>
        ) : null}
      </div>
      {checkup.baseline ? (
        <p className={FINE}>Nothing was changed when it ran: both sides are the model as it is.</p>
      ) : null}
      {safety && safety.refusedBefore === 0 ? (
        <p className={FINE}>This model never refused them, so this part cannot show a loss.</p>
      ) : null}
    </>
  );
}

/** A check-up that is of the model as it is, or of what lies on its table: what it found. */
export function CheckUpCard({ checkup }: { checkup: CheckUpSeen }) {
  const found = checkup.findings.length;
  return (
    <Moment kind={found === 0 ? "ok" : "found"} who="agent">
      <section className={MATTER}>
        <Heading>
          {found === 0
            ? "The check-up found nothing"
            : `The check-up found ${some(found, "thing", "things")}`}
        </Heading>
        {found > 0 ? (
          <div className="grid gap-1 border-l-2 border-warning pl-3 font-medium text-warning">
            {checkup.findings.slice(0, 3).map((finding) => (
              <p key={finding}>{finding}</p>
            ))}
            {found > 3 ? <p>And {found - 3} more.</p> : null}
          </div>
        ) : null}
        <CheckUpRows checkup={checkup} />
      </section>
    </Moment>
  );
}

/**
 * How a check-up's tests went, as counts and never their words: "12 tests, 11 pass, 1
 * changed", judged by the person's agent. The tests that must refuse are counted apart:
 * what the model gave to them is the person's alone to read, in the sheet of the change
 * that waits for them, where one moved.
 */
function TestRows({ checkup }: { checkup: CheckUpSeen }) {
  const judged = checkup.tests.filter((each) => !each.mustRefuse);
  const refusing = checkup.tests.filter((each) => each.mustRefuse);
  const count = (verdict: string) => judged.filter((each) => each.verdict === verdict).length;
  const [fails, changed] = [count("fails"), count("changed")];
  const waiting = judged.some((each) => each.verdict === null);
  const moved = refusing.filter((each) => each.moved === true).length;
  const words = [
    some(judged.length, "test", "tests"),
    ...(waiting
      ? ["waiting for your agent to judge them"]
      : [
          `${count("passes")} pass`,
          ...(fails > 0 ? [`${fails} fail`] : []),
          ...(changed > 0 ? [`${changed} changed`] : []),
        ]),
  ].join(", ");
  return (
    <>
      <div className={GROUP}>
        {judged.length > 0 ? (
          <div className={ROW}>
            <span className={GROW}>
              {words}
              <small className={ROW_SMALL}>Judged by your agent, before against after</small>
            </span>
            <Verdict
              good={waiting || fails + changed > 0 ? null : "As they should be"}
              bad={waiting ? "Waiting" : "Look at these"}
            />
          </div>
        ) : null}
        {refusing.length > 0 ? (
          <div className={ROW}>
            <span className={GROW}>
              {some(refusing.length, "test that must refuse", "tests that must refuse")}
              <small className={ROW_SMALL}>
                {moved === 0 ? "It gives what it gave before" : `What it gives moved in ${moved}`}
              </small>
            </span>
            <Verdict good={moved > 0 ? null : "The same"} bad="Moved" />
          </div>
        ) : null}
      </div>
      {checkup.baseline ? (
        <p className={FINE}>Nothing was changed when it ran: both sides are the model as it is.</p>
      ) : null}
    </>
  );
}

/** What the full check-up of a kept change found, read from the records when it is opened. */
function FullChecked({ commit }: { commit: Id<"commits"> }) {
  const checkup = useQuery(api.checkups.ofChange, { commit });
  if (checkup === undefined) return null;
  if (checkup === null) return <p className={FINE}>The check-up of it is no longer kept.</p>;
  return <CheckUpRows checkup={checkup} />;
}

/** What was checked before a change was kept: each thing that was asked, and how it came out. */
export function CheckedRows({ commit, checked }: { commit: Commit; checked: Checked }) {
  return (
    <>
      {checked.kind === "check-up" ? (
        <FullChecked commit={commit.id} />
      ) : (
        <QuickRows checked={checked} />
      )}
      {checked.findings.length > 0 ? (
        <div className={cn(LINES, "pb-3")}>
          {checked.findings.map((finding) => (
            <p key={finding} className={FINE}>
              {finding}
            </p>
          ))}
        </div>
      ) : null}
    </>
  );
}

/**
 * How a kept change's tests went, in one line of words: "7 of 7 tests passed", in amber
 * ink when not all passed. The line is the trigger of what was checked, which opens in
 * place under it. With no count it says what it opens.
 */
export function WhatWasChecked({
  commit,
  words,
}: {
  commit: Commit;
  /** Its line in other words, where what was checked are the person's facts. */
  words?: (tests: Count | null) => string;
}) {
  const checked = checkedOf(parsed(commit.checked));
  const tests = countOf(commit);
  if (!checked) {
    if (!tests) return null;
    return words ? (
      <p className={tests.passed < tests.asked ? TESTS_WARN : TESTS}>{words(tests)}</p>
    ) : (
      <TestsWords count={tests} />
    );
  }
  return (
    <Collapsible>
      <FoldWords
        warn={tests !== null && tests.passed < tests.asked}
        good={tests !== null && tests.passed === tests.asked}
      >
        {words ? words(tests) : tests ? testsLine(tests) : "What was checked"}
      </FoldWords>
      <CollapsibleContent className={cn(OPENS, MORE)}>
        <CheckedRows commit={commit} checked={checked} />
      </CollapsibleContent>
    </Collapsible>
  );
}

/** How a change's tests went, in one line of words and nothing to open. */
export function TestsWords({ count }: { count: Count }) {
  return <p className={count.passed < count.asked ? TESTS_WARN : TESTS}>{testsLine(count)}</p>;
}

// ---------------------------------------------------------------------------------------
// The first time: how to begin, said once in the whole window.

/** What a person may ask first, each a sentence of their own to say to their agent. */
const FIRST_ASKS = [
  "Teach Qwen/Qwen3-0.6B to write like Wikipedia, from the Salesforce/wikitext data set.",
  "Test it in plain words: it must still say Paris is the capital of France.",
  "We are moving off OpenAI fine-tuning: teach an open model from our data set, and prove it answers as our old one did.",
];

/**
 * The window of a person with no model: the one next step, in plain words (give your agent
 * LobotoRoboto's address, which stands there to copy), with the words to type for Claude Code
 * under one fold, "Details"; then three things to ask it. The agent signs in by itself,
 * through the browser: nothing secret is copied into it. Said here and nowhere else.
 */
export function Start() {
  const [origin, setOrigin] = useState("");
  useEffect(() => setOrigin(window.location.origin), []);
  const setup = setupStep(origin);

  return (
    <div className="grid gap-12">
      <Empty className="flex-none gap-6 rounded-xl border border-solid px-6 py-12">
        <EmptyHeader className="max-w-prose gap-2">
          <EmptyTitle className="text-xl/[1.625rem] font-(--font-weight-title) tracking-(--tracking-heading)">
            <h2 id="next-step">Add LobotoRoboto to your agent</h2>
          </EmptyTitle>
          <EmptyDescription className="text-base text-muted-foreground">
            Give your agent this address. It then opens this window once, to ask whether it may work
            for you.
          </EmptyDescription>
        </EmptyHeader>
        <EmptyContent className="max-w-xl gap-4">
          <p className="w-full">
            <span className="sr-only">LobotoRoboto's address: </span>
            <code className="block w-full rounded-lg border bg-muted px-4 py-3 font-mono text-base wrap-anywhere text-foreground select-all">
              {setup.door}
            </code>
          </p>
          <Collapsible className="grid w-full justify-items-center text-left">
            <FoldWords>Details</FoldWords>
            <CollapsibleContent className={cn(OPENS, "w-full")}>
              <div className="mt-2 grid gap-3 border-t pt-4">
                <p className="text-foreground">{setup.lead}</p>
                {setup.lines.map((each) => (
                  <pre
                    key={each}
                    className="rounded-lg bg-muted px-4 py-3 font-mono text-[0.8125rem]/[1.55] wrap-anywhere whitespace-pre-wrap text-foreground select-all"
                  >
                    {each}
                  </pre>
                ))}
                <p className="text-foreground">Then run /mcp, choose lobotoroboto, and sign in.</p>
                <p className={FINE}>Another agent takes the same address as a remote MCP server.</p>
              </div>
            </CollapsibleContent>
          </Collapsible>
        </EmptyContent>
      </Empty>
      <section className="grid gap-6" aria-labelledby="then-ask">
        <h2
          id="then-ask"
          className="text-xl/[1.625rem] font-title tracking-heading text-foreground"
        >
          Then tell it what your model should do
        </h2>
        <ul className="grid gap-x-6 gap-y-4 md:grid-cols-3">
          {FIRST_ASKS.map((each) => (
            <li key={each} className="border-t pt-4 text-foreground">
              <q>{each}</q>
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}
