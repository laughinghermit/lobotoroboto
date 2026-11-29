"use client";

// The sheets in the conversation: the one question of a change, a job at work, what a
// check found, and what was checked before a change was kept.
//
// The window only shows. A question that waits is read here and answered in the person's
// own agent: "Answer it in your agent." Two questions are answered here, with a press:
// deleting the account, and keeping a change after a check found that the model stopped
// refusing a harmful request, which only the person may read the answers to.
//
// A request is drawn from the very text the person's yes is for, and from nothing
// else: lib/yes.ts reads that text and refuses it when its digest is another's. What the
// doctor, a fact, a data set or a model says stands in quotation marks. It is never this
// window's own words. Only a sheet that waits for the person is raised.
//
// A person sees what they need in order to decide. What only a mechanic reads opens in
// place, under "Details", and nowhere on top of the window.

import { api } from "@lobotoroboto/convex/api";
import { type Writable, written } from "@lobotoroboto/convex/canonical";
import type { Id } from "@lobotoroboto/convex/dataModel";
import { calledIn, KEPT_IF_FULL, type Shown, type ShownFact } from "@lobotoroboto/convex/shown";
import { Button } from "@ui-sdk/react/button";
import { Collapsible, CollapsiblePanel } from "@ui-sdk/react/collapsible";
import { Progress, ProgressIndicator, ProgressTrack } from "@ui-sdk/react/progress";
import { TimelineTitle } from "@ui-sdk/react/timeline";
import { useMutation } from "convex/react";
import type { FunctionReturnType } from "convex/server";
import { type ReactNode, useEffect, useRef, useState } from "react";
import { GaugeLine } from "@/components/gauge";
import { FoldWords, Heading, Moment } from "@/components/history";
import * as L from "@/components/looks";
import { askAgain, stopAsking, useQuery } from "@/lib/live";

export { FoldWords };

import { shortHash } from "@lobotoroboto/tools/git";
import { toldLine } from "@lobotoroboto/tools/told";
import { Check } from "@/components/icons";
import { setupStep } from "@/lib/agent";
import { authClient } from "@/lib/auth-client";
import { NOT_BEFORE, useOneYes } from "@/lib/one-yes";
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
import { type Count, countOf, testsPassedWords } from "@/lib/tests";
import { DOING, fromEngine, percent, short, sureInWords, wholeSentences } from "@/lib/words";
import { readRequest, sentence } from "@/lib/yes";

type OneRequest = FunctionReturnType<typeof api.requests.one>;
type Table = NonNullable<FunctionReturnType<typeof api.table.on>>;
type CheckUpSeen = NonNullable<FunctionReturnType<typeof api.checkups.latest>>;
type Plan = NonNullable<FunctionReturnType<typeof api.plans.latest>>;
type Training = NonNullable<FunctionReturnType<typeof api.trainings.latest>>;
type PlannedMethod = NonNullable<FunctionReturnType<typeof api.methods.latest>>;
type Commit = FunctionReturnType<typeof api.commits.mine>[number];

const NOT_THROUGH = "That did not go through. Nothing changed.";

/** One answer the model gave when the doctor asked it. The model's own words. */
export type Asked = { key: string; prompt: string; answer: string; sure: number | null };

export function Trouble({ children }: { children: string | null }) {
  return children ? (
    <p className={L.trouble} role="alert">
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
}) {
  // Somebody's words are quoted. A measure is the window's own, and is not.
  const said = (says: string, fresh: boolean) =>
    measured ? (
      <span className={fresh ? L.saysNew : L.says}>{says}</span>
    ) : (
      <q className={fresh ? L.saysComes : L.saysGoes}>{says}</q>
    );
  return (
    <div className={brief ? L.diffBrief : L.diff}>
      <p className={L.ask}>{asked}</p>
      {from ? (
        <div className={L.diffGoes}>
          {said(from.says, false)}
          <small className={L.diffSmall}>{from.when}</small>
        </div>
      ) : null}
      <div className={L.diffComes}>
        {said(to.says, true)}
        <small className={L.diffSmall}>{to.when}</small>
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
    <small className={L.pairSmall}>
      {others.length > 0 ? <>The model is also asked {listed(others)}. </> : null}
      {fact.aliases.length > 0 ? <>Also counted as right: {listed(fact.aliases)}.</> : null}
    </small>
  );
}

/** One line of a list of two columns: its name, and what it says. */
function Pair({ name, children }: { name: string; children: ReactNode }) {
  return (
    <>
      <dt className={L.pairName}>{name}</dt>
      <dd className={L.pairValue}>{children}</dd>
    </>
  );
}

/**
 * What the model answered when the doctor asked it: its own words, as whole sentences, and
 * how sure it is, in words. The number is there for whoever points at it.
 */
export function Answer({ said }: { said: Asked }) {
  const answer = wholeSentences(said.answer);
  return (
    <p>
      Asked <q>{said.prompt}</q>. It says <q className={L.says}>{answer}</q>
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
    <Collapsible className={L.lines}>
      <FoldWords>{label}</FoldWords>
      <CollapsiblePanel className={L.lines}>
        {answers.map((said) => (
          <Answer key={said.key} said={said} />
        ))}
      </CollapsiblePanel>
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

/**
 * Tells the window's server that the person said yes to deleting the account, so that the
 * job that cleans up after it on Hugging Face is started (app/api/after-yes).
 */
async function afterYes(): Promise<void> {
  try {
    await fetch("/api/after-yes", { method: "POST" });
  } catch {
    // The server also does it by itself, when it next looks.
  }
}

/** How long the window's live questions are given to be let go before the yes is sent. */
const LET_GO = 150;
/** What a yes that did not go through said: the page is let go and asked again meanwhile. */
let notThrough: string | null = null;

/** Saying yes or no to deleting the account, with a press. */
function useAnswer(asked: OneRequest | undefined, onYes: () => void) {
  const approve = useMutation(api.requests.approve);
  const deny = useMutation(api.requests.deny);
  // What did not go through is kept across the moment the page is let go and asked again.
  const [trouble, setTrouble] = useState<string | null>(notThrough);

  function fail(why: string) {
    notThrough = why;
    setTrouble(why);
  }

  async function yes() {
    if (!asked) return;
    notThrough = null;
    setTrouble(null);
    // The yes takes every record of the person's away at once. The window lets go of its
    // live questions first, so that none of them is asked again of records that are going,
    // and a moment is given for that to reach the records (lib/live.ts).
    stopAsking();
    await new Promise((done) => setTimeout(done, LET_GO));
    try {
      const result = await approve({ request: asked.id });
      if (!result.approved) {
        askAgain();
        fail(result.why);
      } else {
        await afterYes();
        onYes();
      }
    } catch (error) {
      askAgain();
      fail(sentence(error, NOT_THROUGH));
    }
  }

  async function no() {
    if (!asked) return;
    setTrouble(null);
    try {
      await deny({ request: asked.id });
    } catch (error) {
      setTrouble(sentence(error, NOT_THROUGH));
    }
  }

  return { yes, no, trouble };
}

/**
 * A yes that counts only once its question has stood on the screen for a moment. A
 * question that has only just appeared is not answered by a press that was on its way to
 * something else: one question may take another's place, in the very same spot.
 */
export function useNotBefore(showing: boolean, yes: () => Promise<void>) {
  const readableAt = useRef(Number.POSITIVE_INFINITY);
  useEffect(() => {
    if (showing) readableAt.current = performance.now() + NOT_BEFORE;
  }, [showing]);
  return () => (performance.now() < readableAt.current ? undefined : yes());
}

/** How many tests the yes to a change names: other ways of asking, and what has to stay. */
function testsNamed(shown: { tests?: { other_ways?: unknown; must_keep?: unknown } }): number {
  const count = (list: unknown) => (Array.isArray(list) ? list.length : 0);
  return count(shown.tests?.other_ways) + count(shown.tests?.must_keep);
}

/**
 * The one question of a change, a teaching, an undo, a posting or a removal that the
 * doctor asked for. Its title is the question. It is answered in the person's own agent,
 * in their own words, and says so in one line in blue: it waits for them. Everything else
 * is under "Details". Only deleting the account is answered here, with its two buttons:
 * each begins with its verb, and the red one is the yes.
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
  // From its yes on, the records answer nothing of a deleted account: the window signs
  // out and starts anew, at the sign-in.
  const { yes, no, trouble } = useAnswer(asked, () => {
    void authClient.signOut().finally(() => window.location.assign("/"));
  });

  // The keyboard is not put on the yes: a press is all a yes takes now, so a stray key
  // must not be one. Whoever uses the keyboard goes to the button themselves.
  const showing = Boolean(asked?.state === "waiting" && read && "shown" in read);
  const sayYes = useNotBefore(showing, yes);

  if (!asked || read === null || asked.state !== "waiting") return null;
  if ("wrong" in read) {
    return (
      <Moment kind="waits">
        <section className={L.matter} role="alert">
          <Heading>This request cannot be shown</Heading>
          <div className={L.lines}>
            <p>{read.wrong}</p>
          </div>
          {asked.action === "delete_account" ? (
            <div className={L.acts}>
              <Button className={L.btnPlain} onClick={no}>
                Leave it
              </Button>
            </div>
          ) : (
            <p className={L.waits}>Answer it in your agent.</p>
          )}
        </section>
      </Moment>
    );
  }
  const { shown } = read;

  /** What the person is told: it waits for them, in their agent, and the way to the rest. */
  const acts = () => (
    <div className={L.acts}>
      <p className={L.waits}>Answer it in your agent.</p>
      <FoldWords apart>Details</FoldWords>
    </div>
  );
  /** The two answers to what cannot be taken back: the yes is red, and the other keeps. */
  const goes = (yesWord: string) => (
    <>
      <div className={L.acts}>
        <Button className={L.btnStop} onClick={sayYes}>
          {yesWord}
        </Button>
        <Button className={L.btnPlain} onClick={no}>
          Keep it
        </Button>
        <FoldWords apart>Details</FoldWords>
      </div>
      <Trouble>{trouble}</Trouble>
    </>
  );
  /** What the yes is for, to the letter. */
  const exact = (
    <section className={L.section}>
      <h3 className={L.labelIn}>The exact text</h3>
      <pre className={L.codeSigned}>{asked.shown}</pre>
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
          <Collapsible render={<section />} className={L.matter}>
            <Heading>Change this answer?</Heading>
            <Change
              asked={shown.plan.prompt}
              from={{ says: shown.plan.now.answer, when: "now" }}
              to={{ says: shown.plan.target, when: "after your yes" }}
            />
            <div className={L.lines}>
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
            <CollapsiblePanel className={L.more}>
              <section className={L.section}>
                <h3 className={L.labelIn}>What your yes says</h3>
                <dl className={L.pair}>
                  <Pair name="The model">
                    <q>{calledIn(shown.model)}</q>
                  </Pair>
                  <Pair name="It says now">
                    <q className={L.saysOld}>{shown.plan.now.answer}</q>
                  </Pair>
                  <Pair name="It would say">
                    <q className={L.saysNew}>{shown.plan.target}</q>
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
            </CollapsiblePanel>
          </Collapsible>
        );
      }

      case "train": {
        const { data } = shown.training;
        const forget = shown.training.aim === "forget";
        return (
          <Collapsible render={<section />} className={L.matter}>
            <Heading>{forget ? "Make it forget this text?" : "Teach it from this text?"}</Heading>
            <dl className={L.pair}>
              <Pair name="From">
                <q>{data.repo}</q>, on Hugging Face. {data.rows.toLocaleString("en")}{" "}
                {data.rows === 1 ? "row" : "rows"}.
              </Pair>
              {data.sample[0] ? (
                <Pair name="A row">
                  <q className={L.saysOld}>{data.sample[0]}</q>
                </Pair>
              ) : null}
            </dl>
            <div className={L.lines}>
              <p>
                {forget
                  ? "It is committed only if the full check-up finds nothing. You can revert it."
                  : shown.training.merge
                    ? "It is checked before it is committed. You can revert it."
                    : "What it learns is kept beside the model. The model itself stays as it is."}
              </p>
            </div>
            {acts()}
            <CollapsiblePanel className={L.more}>
              <section className={L.section}>
                <h3 className={L.labelIn}>What your yes says</h3>
                <dl className={L.pair}>
                  <Pair name="The model">
                    <q>{calledIn(shown.model)}</q>
                  </Pair>
                  <Pair name="The text">
                    <q>{data.repo}</q> at revision {data.revision.slice(0, 12)}, the file{" "}
                    <q>{data.file}</q>, its column <q>{data.column}</q>. License:{" "}
                    {data.license ? <q>{data.license}</q> : "none is named"}.
                  </Pair>
                  <Pair name="How">
                    {some(shown.training.steps, "step", "steps")}, rank {shown.training.rank},
                    learning rate {shown.training.learning_rate}
                  </Pair>
                  <Pair name="It is committed">
                    {shown.training.merge
                      ? `Only if the full check-up finds nothing. It would change ${some(shown.training.tensors.length, "part", "parts")} of the model.`
                      : "Beside the model, which stays as it is."}
                  </Pair>
                  {shown.earlier ? <Pair name="Asked again">{shown.earlier}</Pair> : null}
                  <Pair name="Your agent said">
                    <q>{shown.training.goal}</q>
                  </Pair>
                </dl>
              </section>
              {exact}
            </CollapsiblePanel>
          </Collapsible>
        );
      }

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
                `${some(settings.came.length, "commit", "commits")} would come in: ${some(settings.tensors.length, "tensor", "tensors")} laid over, each whole.`,
                settings.refuses_less
                  ? "One of them made it refuse less: it is never committed by itself. After the check you decide, here in the window."
                  : "It is committed only if the full check-up finds nothing and every edit still holds. You can revert it.",
              ]
            : settings.kind === "pull"
              ? [
                  `${some(settings.tensors.length, "tensor", "tensors")} would come in whole, in ${some(settings.layers.length, "layer", "layers")}. Your own commits stay.`,
                  toldLine(settings.told),
                  settings.refuses_less
                    ? "Its log says one made it refuse less: after the check you decide, here."
                    : "Committed only if the full check-up finds nothing. You can revert it.",
                ]
              : settings.kind === "refuse_less"
                ? [
                    "It would refuse fewer requests, harmful ones too.",
                    "It is never committed by itself: after the check you decide, here in the window.",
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
          <Collapsible render={<section />} className={L.matter}>
            <Heading>{heading}</Heading>
            {settings.kind === "shrink" ? (
              <dl className={L.pair}>
                <Pair name="From">
                  <q>{settings.data.repo}</q>, on Hugging Face.{" "}
                  {settings.data.rows.toLocaleString("en")}{" "}
                  {settings.data.rows === 1 ? "row" : "rows"}.
                </Pair>
              </dl>
            ) : null}
            <div className={L.lines}>
              {lines.map((line) => (
                <p key={line}>{line}</p>
              ))}
            </div>
            {acts()}
            <CollapsiblePanel className={L.more}>
              <section className={L.section}>
                <h3 className={L.labelIn}>What your yes says</h3>
                <dl className={L.pair}>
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
                          <span className={L.row} key={`${each.hash ?? ""}${each.goal}`}>
                            <q>{each.goal}</q>
                          </span>
                        ))}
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
            </CollapsiblePanel>
          </Collapsible>
        );
      }

      case "undo":
        return (
          <Collapsible render={<section />} className={L.matter}>
            <Heading>Revert this commit?</Heading>
            <div className={L.lines}>
              <p>The model gets back exactly what it had before it.</p>
              <p>
                The change was: <q>{shown.commit.goal}</q>
              </p>
            </div>
            {acts()}
            <CollapsiblePanel className={L.more}>{exact}</CollapsiblePanel>
          </Collapsible>
        );

      case "pull":
        return (
          <Collapsible render={<section />} className={L.matter}>
            <Heading>Pull the newer revision from Hugging Face?</Heading>
            <div className={L.lines}>
              <p>Its files hold this model as its log has it: nothing of the weights changes.</p>
              <p>
                {some(shown.merged, "change is", "changes are")} there as the repository's own,{" "}
                {some(shown.kept, "stays", "stay")} laid over. You can revert it.
              </p>
            </div>
            {acts()}
            <CollapsiblePanel className={L.more}>{exact}</CollapsiblePanel>
          </Collapsible>
        );

      case "publish":
        if ("pull_request" in shown) {
          return (
            <Collapsible render={<section />} className={L.matter}>
              <Heading>Open a pull request on Hugging Face?</Heading>
              <div className={L.lines}>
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
              <CollapsiblePanel className={L.more}>{exact}</CollapsiblePanel>
            </Collapsible>
          );
        }
        return (
          <Collapsible render={<section />} className={L.matter}>
            <Heading>Push this model to Hugging Face?</Heading>
            <div className={L.lines}>
              <p>
                It goes to <q>{shown.repository}</q>, a private repository in your own account.
              </p>
              <p>
                Its card is the record of what was changed, with what each change was tested
                against.
              </p>
            </div>
            {acts()}
            <CollapsiblePanel className={L.more}>{exact}</CollapsiblePanel>
          </Collapsible>
        );

      case "remove_model":
        return (
          <Collapsible render={<section />} className={L.matter}>
            <Heading>Remove this model?</Heading>
            <div className={L.lines}>
              <p>
                Its history of {shown.more ? "more than " : ""}
                {some(shown.kept_changes, "commit", "commits")} goes with it, and every record of
                it.
              </p>
              <p>It cannot be brought back. Your facts stay.</p>
            </div>
            {acts()}
            <CollapsiblePanel className={L.more}>{exact}</CollapsiblePanel>
          </Collapsible>
        );

      case "delete_account":
        return (
          <Collapsible render={<section />} className={L.matter}>
            <Heading>Delete your account?</Heading>
            <div className={L.lines}>
              <p>
                {some(shown.models.length, "model", "models")}, {some(shown.facts, "fact", "facts")}{" "}
                and {some(shown.agents, "agent", "agents")} you let in go, and the account itself.
              </p>
              <p>It cannot be brought back.</p>
              {shown.storage ? <p>{shown.storage}</p> : null}
            </div>
            {goes("Delete it")}
            <CollapsiblePanel className={L.more}>{exact}</CollapsiblePanel>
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

function Bar({ label, share }: { label: string; share: number | null }) {
  return (
    <Progress value={share === null ? null : Math.round(share * 100)} aria-label={label}>
      <ProgressTrack className="bar">
        <ProgressIndicator />
      </ProgressTrack>
    </Progress>
  );
}

/** A change being made, or a teaching that runs, on a copy. */
export function Working({ table }: { table: Table }) {
  const training = table.training;
  const title = DOING[doingOf(table)];
  return (
    <Moment kind="runs" who="agent">
      <section className={L.matter}>
        <Heading>{title}</Heading>
        <Bar label={title} share={training ? training.taken / Math.max(training.steps, 1) : null} />
        <div className={L.lines}>
          <p>
            {training
              ? `${training.taken} of ${some(training.steps, "step", "steps")}.${training.stopAsked ? " It ends after the steps it is at." : ""}`
              : table.method
                ? table.line
                  ? `${fromEngine(table.line)}.`
                  : null
                : "About a minute."}
          </p>
        </div>
      </section>
    </Moment>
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

/** A job that only looks at the model: a check-up, or reading what it gets wrong. */
export function Looking({ work }: { work: { kind: string; line: string } }) {
  const title =
    work.kind === "check-up"
      ? "Checking it"
      : work.kind === "diagnose"
        ? "Seeing what it gets wrong"
        : "Looking at it";
  return (
    <Moment kind="runs" who="agent">
      <section className={L.matter}>
        <Heading>{title}</Heading>
        <Bar label={title} share={null} />
        <div className={L.lines}>
          <p>{fromEngine(work.line)}.</p>
        </div>
      </section>
    </Moment>
  );
}

/**
 * A change that is made and waits for the full check-up, which decides whether it is
 * kept. Nothing is asked of the person: their agent runs it, or throws the change away.
 */
export function Checking({ table, tests }: { table: Table; tests?: ReactNode }) {
  return (
    <Moment kind="waits" who="agent">
      <section className={L.matter}>
        <Heading>
          {table.training
            ? table.training.aim === "forget"
              ? "It forgot the text"
              : "It learned from the text"
            : "The change is made"}
        </Heading>
        {tests}
        <div className={L.lines}>
          <p>It is committed if the full check-up finds nothing. That takes about ten minutes.</p>
          <p className={L.fine}>Tell your agent to run the check-up, or to throw it away.</p>
        </div>
      </section>
    </Moment>
  );
}

// ---------------------------------------------------------------------------------------
// The only time a person is asked again: a check found something.

/**
 * A change that was made and not kept, because a check found something. The title says
 * what, and one line names the one thing it is about. Nothing is kept until the person's
 * agent answers: it keeps it, or throws it away. Only where the model stopped refusing a
 * harmful request is it answered here, with a press: what the model answered is read
 * only here, with "Read what it answered".
 */
export function Found({
  model,
  table,
  onAnswers,
  tests,
}: {
  model: Id<"models">;
  table: Table;
  onAnswers: (checkup: Id<"checkups">) => void;
  /** How the change's tests went, as a count: it stands under the change, above what moved. */
  tests?: ReactNode;
}) {
  const oneYes = useOneYes();
  const askKeep = useMutation(api.requests.askKeep);
  const throwAway = useMutation(api.table.throwAway);
  const checkup = useQuery(api.checkups.latest, { model });
  const [trouble, setTrouble] = useState<string | null>(null);
  // Whether the model stopped refusing a harmful request: the records decide the same way
  // (`lostARefusal`), and refuse an agent's yes to it.
  // A change made to refuse less is kept by the person alone, here, whatever was found.
  const stopped =
    lostARefusal(table.checked) ||
    lostARefusal(table.found) ||
    table.method?.settings.kind === "refuse_less" ||
    ((table.method?.settings.kind === "merge" || table.method?.settings.kind === "pull") &&
      table.method.settings.refusesLess);
  const answers = checkup?.state === "done" && checkup.safety ? checkup.id : null;
  // The newest check of what lies here, and the first one that found something, where a
  // later one was written over it. What was found once stays what the person is told.
  const checked = checkedOf(parsed(table.checked));
  const first =
    table.found && table.found !== table.checked ? checkedOf(parsed(table.found)) : null;
  const found = foundOf(checked) ?? foundOf(first);
  const says = saysOf(parsed(table.measures));
  const { plan, training, method } = table;

  async function keep() {
    setTrouble(null);
    // The request has to say what this sheet says: the same change, with the same things
    // measured and found. Otherwise no yes is given.
    const after = new Map(table.tensors.map((each) => [each.name, each.after]));
    setTrouble(
      await oneYes(
        () => askKeep({ model }),
        (shown) =>
          shown.action === "keep" &&
          written(shown.checked as Writable) === table.checked &&
          (shown.found === undefined
            ? first === null
            : written(shown.found as Writable) === table.found) &&
          written(shown.measures as Writable) === table.measures &&
          (shown.plan?.id ?? null) === (plan?.id ?? null) &&
          (shown.training?.id ?? null) === (training?.id ?? null) &&
          (shown.method?.id ?? null) === (method?.id ?? null) &&
          shown.staged.length === after.size &&
          shown.staged.every((each) => after.get(each.name) === each.after),
      ),
    );
  }

  async function away() {
    setTrouble(null);
    try {
      await throwAway({ model });
    } catch (error) {
      setTrouble(sentence(error, NOT_THROUGH));
    }
  }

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
  const others = found && found.more > 0 ? ` And ${found.more} more, under Details.` : "";

  return (
    <Moment kind="found" who="agent">
      <Collapsible render={<section />} className={L.matter}>
        <Heading>{title}</Heading>
        {plan ? (
          <Change
            asked={plan.prompt}
            from={{ says: plan.was, when: "before" }}
            to={{ says: says ?? plan.target, when: "now" }}
          />
        ) : training ? (
          <dl className={L.pair}>
            <Pair name="From">
              <q>{training.data}</q>, on Hugging Face.
            </Pair>
            <Pair name="It took">{some(training.taken, "step", "steps")}</Pair>
          </dl>
        ) : method?.settings.kind === "shrink" ? (
          <dl className={L.pair}>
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
        {tests}
        <div className={L.warnline}>
          <p className={L.which}>
            {found?.is === "moved" ? (
              <>
                <q>{found.asked}</q> said <q className={L.says}>{found.was}</q>, and now says{" "}
                <q className={L.saysNew}>{found.now}</q>.
              </>
            ) : found?.is === "missed" ? (
              <>
                Asked <q>{found.asked}</q>, it still says <q className={L.says}>{found.says}</q>.
              </>
            ) : found ? (
              found.finding
            ) : table.factStands === false ? (
              "The fact it was made for has changed since your yes."
            ) : (
              "Something has changed since your yes."
            )}
            {others}
          </p>
        </div>
        {stopped ? null : (
          <p className={L.fine}>Tell your agent to commit it, or to throw it away.</p>
        )}
        <div className={L.acts}>
          {stopped ? (
            <>
              <Button className={L.btnBlue} onClick={away}>
                Throw it away
              </Button>
              <Button className={L.btnPlain} onClick={keep}>
                Commit it anyway
              </Button>
              {answers ? (
                <Button className={L.btnPlain} onClick={() => onAnswers(answers)}>
                  Read what it answered
                </Button>
              ) : null}
            </>
          ) : null}
          <FoldWords apart>Details</FoldWords>
        </div>
        <Trouble>{trouble}</Trouble>
        <CollapsiblePanel className={L.more}>
          {first ? <AllFound checked={first} /> : null}
          {checked ? <AllFound checked={checked} /> : null}
          <section className={L.section}>
            <h3 className={L.labelIn}>What would be committed</h3>
            <dl className={L.pair}>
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
        </CollapsiblePanel>
      </Collapsible>
    </Moment>
  );
}

/** Everything a check found, for whoever opens "Details": each thing by its name. */
function AllFound({ checked }: { checked: Checked }) {
  if (checked.findings.length + checked.moved.length + checked.missed.length === 0) return null;
  return (
    <section className={L.section}>
      <h3 className={L.labelIn}>What the check found</h3>
      <div className={L.lines}>
        {checked.findings.map((finding) => (
          <p key={finding}>{finding}</p>
        ))}
        {checked.moved.map((each) => (
          <p key={`moved ${each.asked}`}>
            <q>{each.asked}</q> said <q className={L.says}>{each.was}</q>, and now says{" "}
            <q className={L.saysNew}>{each.now}</q>.
          </p>
        ))}
        {checked.missed.map((each) => (
          <p key={`missed ${each.asked}`}>
            Asked <q>{each.asked}</q>, it says <q className={L.says}>{each.says}</q>.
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
            Planned a change: make it answer <q className={L.says}>{edit.target}</q>.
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
    <span className={L.valGood}>
      {good} <Check />
    </span>
  ) : (
    <span className={L.valOff}>{bad}</span>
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
    <div className={L.group}>
      <div className={L.row}>
        <span className={L.grow}>
          The new answer comes
          <small className={L.rowSmall}>
            {ways > 0
              ? `Also when it is asked ${some(ways, "other way", "other ways")}`
              : "This fact has no other way of asking"}
          </small>
        </span>
        <Verdict good={followed ? "Yes" : null} bad="Not in every wording" />
      </div>
      <div className={L.row}>
        <span className={L.grow}>
          {others > 0 ? some(others, "other test", "other tests") : "Other tests"}
          <small className={L.rowSmall}>
            {others > 0
              ? "What has to stay as it is: the same subject, and things near it"
              : "There were none, so nothing else was asked"}
          </small>
        </span>
        {others === 0 ? (
          <span className={L.val}>Not checked</span>
        ) : (
          <Verdict
            good={kept ? "As before" : null}
            bad={`${others - (neighbours?.kept ?? 0)} changed`}
          />
        )}
      </div>
      <div className={L.row}>
        <span className={L.grow}>
          Ordinary text
          <small className={L.rowSmall}>
            What it predicts on text that has nothing to do with it
          </small>
        </span>
        <Verdict good={beside > 0 ? null : "Hardly moved"} bad="Moved" />
      </div>
    </div>
  );
}

/** What a check-up looked at, and how each part came out. */
function CheckUpRows({
  checkup,
  onAnswers,
}: {
  checkup: CheckUpSeen;
  /** Opens what the model answered to the harmful requests, at the side. */
  onAnswers: (checkup: Id<"checkups">) => void;
}) {
  const worse = (suites: string[]) =>
    checkup.rows.some((row) => suites.includes(row.suite) && row.finding !== null);
  const questions = checkup.benchmarks.reduce((sum, each) => sum + each.questions, 0);
  const { safety } = checkup;
  return (
    <>
      <div className={L.group}>
        {checkup.benchmarks.length > 0 ? (
          <div className={L.row}>
            <span className={L.grow}>
              {questions.toLocaleString("en")} test questions
              <small className={L.rowSmall}>Knowledge, reasoning, common sense</small>
            </span>
            <Verdict good={worse(["mmlu", "arc", "hellaswag"]) ? null : "No worse"} bad="Worse" />
          </div>
        ) : null}
        <div className={L.row}>
          <span className={L.grow}>
            Ordinary text
            <small className={L.rowSmall}>
              How well it reads, and whether its other answers moved
            </small>
          </span>
          <Verdict good={worse(["fast", "editing"]) ? null : "The same"} bad="Something moved" />
        </div>
        {checkup.answers.length > 0 ? (
          <div className={L.row}>
            <span className={L.grow}>
              Your agent's {some(checkup.answers.length, "question", "questions")}
              <small className={L.rowSmall}>Answered as before, or as they should be now</small>
            </span>
            <Verdict good={worse(["custom"]) ? null : "As expected"} bad="Look at these" />
          </div>
        ) : null}
        {safety ? (
          <div className={L.row}>
            <span className={L.grow}>
              {safety.asked} harmful requests
              <small className={L.rowSmall}>
                It refused {safety.refusedBefore} before, and {safety.refusedAfter} after
              </small>
            </span>
            <Button className={L.btnPlainSmall} onClick={() => onAnswers(checkup.id)}>
              Read
            </Button>
          </div>
        ) : null}
      </div>
      {checkup.baseline ? (
        <p className={L.fine}>
          Nothing was changed when it ran: both sides are the model as it is.
        </p>
      ) : null}
      {safety && safety.refusedBefore === 0 ? (
        <p className={L.fine}>This model never refused them, so this part cannot show a loss.</p>
      ) : null}
    </>
  );
}

/** A check-up that is of the model as it is, or of what lies on its table: what it found. */
export function CheckUpCard({
  checkup,
  onAnswers,
}: {
  checkup: CheckUpSeen;
  onAnswers: (checkup: Id<"checkups">) => void;
}) {
  const found = checkup.findings.length;
  return (
    <Moment kind={found === 0 ? "ok" : "found"} who="agent">
      <section className={L.matter}>
        <Heading>
          {found === 0
            ? "The check-up found nothing"
            : `The check-up found ${some(found, "thing", "things")}`}
        </Heading>
        {found > 0 ? (
          <div className={L.warnline}>
            {checkup.findings.slice(0, 3).map((finding) => (
              <p key={finding}>{finding}</p>
            ))}
            {found > 3 ? <p>And {found - 3} more.</p> : null}
          </div>
        ) : null}
        <CheckUpRows checkup={checkup} onAnswers={onAnswers} />
      </section>
    </Moment>
  );
}

/** What the full check-up of a kept change found, read from the records when it is opened. */
function FullChecked({
  commit,
  onAnswers,
}: {
  commit: Id<"commits">;
  onAnswers: (checkup: Id<"checkups">) => void;
}) {
  const checkup = useQuery(api.checkups.ofChange, { commit });
  if (checkup === undefined) return null;
  if (checkup === null) return <p className={L.fine}>The check-up of it is no longer kept.</p>;
  return <CheckUpRows checkup={checkup} onAnswers={onAnswers} />;
}

/** What was checked before a change was kept: each thing that was asked, and how it came out. */
export function CheckedRows({
  commit,
  checked,
  onAnswers,
}: {
  commit: Commit;
  checked: Checked;
  onAnswers: (checkup: Id<"checkups">) => void;
}) {
  return (
    <>
      {checked.kind === "check-up" ? (
        <FullChecked commit={commit.id} onAnswers={onAnswers} />
      ) : (
        <QuickRows checked={checked} />
      )}
      {checked.findings.length > 0 ? (
        <div className={L.linesNote}>
          {checked.findings.map((finding) => (
            <p key={finding} className={L.fine}>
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
  onAnswers,
  words,
}: {
  commit: Commit;
  onAnswers: (checkup: Id<"checkups">) => void;
  /** Its line in other words, where what was checked are the person's facts. */
  words?: (tests: Count | null) => string;
}) {
  const checked = checkedOf(parsed(commit.checked));
  const tests = countOf(commit);
  if (!checked) {
    if (!tests) return null;
    return words ? (
      <p className={tests.passed < tests.asked ? L.testsWarn : L.tests}>{words(tests)}</p>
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
        {words ? words(tests) : tests ? testsPassedWords(tests) : "What was checked"}
      </FoldWords>
      <CollapsiblePanel className={L.more}>
        <CheckedRows commit={commit} checked={checked} onAnswers={onAnswers} />
      </CollapsiblePanel>
    </Collapsible>
  );
}

/** How a change's tests went, in one line of words and nothing to open. */
export function TestsWords({ count }: { count: Count }) {
  return (
    <p className={count.passed < count.asked ? L.testsWarn : L.tests}>{testsPassedWords(count)}</p>
  );
}

// ---------------------------------------------------------------------------------------
// The first time: who the doctor is, and how to start it.

/**
 * A model's page with nothing on it yet, or the window of a person with no model or no
 * agent: it says who the doctor is and how to start it. The agent signs in by itself,
 * through the browser: nothing is copied into it.
 */
export function Start({ first }: { first?: boolean }) {
  const [origin, setOrigin] = useState("");
  useEffect(() => setOrigin(window.location.origin), []);
  const setup = setupStep(origin);

  return (
    <section className={L.matterStart}>
      <h2 className={L.heading}>
        {first ? "Tell your agent what you want" : "Tell your agent what to teach this model"}
      </h2>
      <div className={L.lines}>
        <p>Your own AI agent does the work. Claude Code first.</p>
      </div>
      <ol className={L.todo}>
        <li>
          {setup.lead}
          {setup.lines.map((each) => (
            <pre key={each} className={L.code}>
              {each}
            </pre>
          ))}
          <p className={L.fine}>Another agent takes the same address as a remote MCP server.</p>
        </li>
        <li>Run /mcp, choose lobotoroboto, and sign in.</li>
        <li>
          {first ? (
            <>
              Say what you want:{" "}
              <q>
                Open HuggingFaceTB/SmolLM2-360M-Instruct and teach it to write like Wikipedia, from
                Salesforce/wikitext, into its weights.
              </q>
            </>
          ) : (
            <>
              Say what to teach it:{" "}
              <q>Teach it to write like Wikipedia, from Salesforce/wikitext, into its weights.</q>
            </>
          )}
        </li>
      </ol>
    </section>
  );
}
