"use client";

// A model's own page: its name, where it is from, and the history of what was asked of
// it. How it stands is said once, in the list of models.
//
// The page reads like a terminal's transcript, read only: each thing the person asked
// for, and under it what came of it, oldest first, everything in the order of its time.
// It is a history to read and not a chat to type in: the person talks to their agent, and
// comes here to look at what was done. The page opens at its foot, where what waits for
// the person stands: the window's scroll area keeps it there while it fills in.
//
// The history is the UI SDK's timeline, a feed of events, one under the other on a fine
// line. Each thing is ONE short line with a mark before it: `>` for the person's own
// words, a dot for what their agent did, a check for a change as it should be. Whatever
// more there is to a line stands under it, shut until the line is opened. An earlier
// request is one event. The request of now is several, and last stands the matter that
// stands now, told in full: the change read as a diff, the work that runs, the question
// that waits. What the model knows, where it was posted and what a
// training left beside it are events too, at the time they happened. Nothing is said
// twice. The arrow keys move from event to event. Nothing in it is pressed but folds.

import { api } from "@lobotoroboto/convex/api";
import { dollarsOf } from "@lobotoroboto/convex/shown";
import { type CommitKind, GIT, kindWord, shortHash } from "@lobotoroboto/tools/git";
import { toldLine } from "@lobotoroboto/tools/told";
import { Collapsible, CollapsiblePanel, CollapsibleTrigger } from "@ui-sdk/react/collapsible";
import { Timeline, TimelineTime, TimelineTitle } from "@ui-sdk/react/timeline";
import type { FunctionReturnType } from "convex/server";
import Link from "next/link";
import { createContext, Fragment, type ReactNode, useContext } from "react";
import { CommitNode, type Proof, ProofLine } from "@/components/chain";
import { BesideEvent, CopiedEvent, Failed, Getting, PostedEvent } from "@/components/events";
import { drawnFor, GaugeLine, LaidBack, LayersOfModel } from "@/components/gauge";
import { WhereItRuns } from "@/components/gpu";
import { Beat, By, FoldWords, InHistory, Moment } from "@/components/history";
import { Chevron } from "@/components/icons";
import { KnowsMap } from "@/components/knows";
import * as L from "@/components/looks";
import { Head } from "@/components/page";
import {
  Answer,
  type Asked,
  Asking,
  Change,
  CheckedRows,
  Checking,
  CheckUpCard,
  Found,
  Looking,
  Planned,
  TestsWords,
  Working,
} from "@/components/sheets";
import { fromOf } from "@/lib/access";
import { useQuery } from "@/lib/live";
import { checkedOf, parsed, some } from "@/lib/signed";
import { countOf } from "@/lib/tests";
import { askedFor, type Item, storyOf, turnsOf } from "@/lib/visit";
import {
  clock,
  fromEngine,
  type Listed,
  listedAs,
  megabytes,
  ownerOf,
  short,
  whole,
} from "@/lib/words";

type Commit = FunctionReturnType<typeof api.commits.mine>[number];
type Waiting = FunctionReturnType<typeof api.requests.waiting>[number];

/**
 * Whether a question that waits is asked on its model's history: the one question of a
 * change or of a teaching, and an undo, a posting, a removal or a GPU that the person's agent
 * asked for. Keeping a change that a check warned about is asked by the part that says what
 * was found.
 */
export function askedOnItsPage(each: Waiting): boolean {
  return (
    each.action === "change" ||
    each.action === "train" ||
    each.action === "method" ||
    each.action === "remove_model" ||
    each.action === "publish" ||
    each.action === "gpu" ||
    (each.action === "undo" && each.askedBy === "doctor")
  );
}
type Turn = ReturnType<typeof turnsOf>[number];
type Kept = Extract<Item, { is: "kept" }>;
type Undone = Extract<Item, { is: "undone" }>;

/** One part of the history, in the order of its time. */
type Entry = { at: number; node: ReactNode };

export function Visit({ listed }: { listed: Listed }) {
  const model = listed.id;
  const one = useQuery(api.models.one, { model });
  const brief = useQuery(api.cases.mine, { model });
  const past = useQuery(api.cases.past, { model });
  const table = useQuery(api.table.on, { model });
  const plan = useQuery(api.plans.latest, { model });
  const training = useQuery(api.trainings.latest, { model });
  const method = useQuery(api.methods.latest, { model });
  const waiting = useQuery(api.requests.waiting);
  const commits = useQuery(api.commits.mine, { model });
  const checkup = useQuery(api.checkups.latest, { model });
  const map = useQuery(api.graphs.map, { model });
  const posted = useQuery(api.publications.latest, { model });
  const beside = useQuery(api.trainings.beside, { model });
  const proof = useQuery(api.window.proof, { model });
  const reports = useQuery(api.reports.mine, { model });

  // What is asked in the conversation: the one question of a change or of a teaching,
  // and an undo that the doctor asked for. Keeping a change that a check warned about is
  // asked by the sheet that says what was found. A question that waits is shown once,
  // here, and nowhere else.
  const asked = (waiting ?? []).filter((each) => each.model === model && askedOnItsPage(each));
  const story = brief ? storyOf(brief) : null;
  // What was asked before, and what came of it: the history above the case of now.
  const turns = past ? turnsOf(past) : [];
  // A plan waits to be asked about when it is for the model as it is now, and nothing is
  // asked or on the table yet.
  const planned =
    table === null &&
    asked.length === 0 &&
    ((plan?.current ?? false) ||
      (training?.state === "planned" && training.current) ||
      (method?.state === "planned" && method.current));
  const ready = listed.stands.is !== "getting" && listed.stands.is !== "failed";
  // While its history arrives from the records, the feed says it is busy (the timeline's own
  // `busy`), so a screen reader waits for it before reading on.
  const arriving = brief === undefined || past === undefined || commits === undefined;

  // What a check-up found stands in the conversation where it happened, for as long as it
  // is of the model as it is, and of what lies on its table.
  const found = checkup?.state === "done" && checkup.current ? checkup : null;

  // Everything the doctor asked the model: it is behind the fold of a question.
  const answers: Asked[] = (story ?? []).flatMap((item) =>
    item.is === "doctor" ? item.said.flatMap((said) => ("prompt" in said ? [said] : [])) : [],
  );
  const empty =
    story !== null &&
    story.length === 0 &&
    ready &&
    !found &&
    !table &&
    asked.length === 0 &&
    (map?.data.length ?? 0) === 0 &&
    !posted &&
    (beside?.length ?? 0) === 0;
  // The last thing that was a matter of its own: not a line of the doctor's, and no note.
  const lastMatter = (story ?? []).findLast((item) => item.is !== "doctor" && item.is !== "note");

  /** The kept change a part tells of, as the model's history has it. */
  const commitOf = (item: Item) =>
    item.is === "kept" ? commits?.find((each) => each.id === item.commit) : undefined;
  // A change that a check warned about was kept by the person's own word: "kept" is said
  // against "thrown away". Any other change was made, and that is all.
  const anywayOf = (item: Item) =>
    (checkedOf(parsed(commitOf(item)?.checked ?? ""))?.findings.length ?? 0) > 0;

  /** One part of the request of now, as an event, or as several. */
  const nowEvent = (item: Item): ReactNode => {
    const commit = commitOf(item);
    const anyway = anywayOf(item);
    switch (item.is) {
      case "you":
        return <Said key={item.key} at={item.at} text={item.text} begins />;
      case "doctor": {
        // What the doctor said stands as its own lines. What it asked the model is one
        // line, with the answers shut under it.
        const lines = item.said.flatMap((said) => ("text" in said ? [said] : []));
        const asks = item.said.flatMap((said) => ("prompt" in said ? [said] : []));
        return (
          <Fragment key={item.key}>
            {lines.map((said) => (
              <Beat key={said.key} who="agent" title={said.text} at={item.at} />
            ))}
            {asks.length > 0 ? (
              <Beat
                who="agent"
                title={`Asked the model ${some(asks.length, "thing", "things")}`}
                at={item.at}
              >
                <div className={L.lines}>
                  {asks.map((said) => (
                    <Answer key={said.key} said={said} />
                  ))}
                </div>
              </Beat>
            ) : null}
          </Fragment>
        );
      }
      case "note":
        return <Beat key={item.key} title={item.text} at={item.at} />;
      case "answered": {
        const line = lineOf(item, anyway);
        if (line === null) return null;
        // A no that the person's agent passed on is the person's own line, in their
        // words, and under it what came of it. A no pressed in the window has no words,
        // and a question that was taken back is nobody's line.
        if (item.why === null && item.said?.through === "agent") {
          return (
            <Fragment key={item.key}>
              <Beat kind="you" who="you" title={item.said.words} quoted at={item.at} />
              <Beat
                who="agent"
                title={`No to ${askedFor(item.action, item.pull === true)}. Nothing changed.`}
              />
            </Fragment>
          );
        }
        return (
          <Beat
            key={item.key}
            kind={item.why === null ? "you" : "plain"}
            who={item.why === null ? "you" : undefined}
            title={line}
            at={item.at}
          />
        );
      }
      case "kept":
        // A kept commit is a node of the chain. The newest is told in full, its folds open
        // under its proof, until a new matter begins; after that it is told briefly.
        return (
          <Fragment key={item.key}>
            <YesLine item={item} />
            <CommitNode
              hash={shortHash(item.hash)}
              did={didLine(item)}
              at={item.at}
              proof={proofOf(commit, anyway, revertedBy(commits, item.commit))}
              folded={!(item === lastMatter && asked.length === 0 && !table)}
            >
              <Folds item={item} commit={commit} />
            </CommitNode>
          </Fragment>
        );
      case "undone":
        return (
          <Fragment key={item.key}>
            <YesLine item={item} />
            <CommitNode
              hash={shortHash(item.hash)}
              did={<RevertedLine item={item} />}
              at={item.at}
              proof={proofOf(undefined, false, null)}
            />
          </Fragment>
        );
    }
  };

  // Everything that happened, in the order of its time. What stands now comes after.
  const entries: Entry[] = [
    ...turns.flatMap((turn) =>
      turn.items[0]
        ? [
            {
              at: turn.items[0].at,
              node: (
                <Earlier
                  key={turn.key}
                  turn={turn}
                  commitOf={commitOf}
                  anywayOf={anywayOf}
                  commits={commits ?? []}
                />
              ),
            },
          ]
        : [],
    ),
    ...(story ?? []).map((item) => ({ at: item.at, node: nowEvent(item) })),
    ...(found
      ? [
          {
            at: found.startedAt,
            node: <CheckUpCard key="check-up" checkup={found} />,
          },
        ]
      : []),
    ...(posted ? [{ at: posted.at, node: <PostedEvent key="posted" posted={posted} /> }] : []),
    // A copy's history begins where it was started.
    ...(one?.copy ? [{ at: one.copy.at, node: <CopiedEvent key="copied" copy={one.copy} /> }] : []),
    ...(beside ?? []).map((each) => ({
      at: each.plannedAt,
      node: <BesideEvent key={`beside-${each.id}`} each={each} />,
    })),
    ...(reports ?? []).map((each) => ({
      at: each.at,
      node: <ReportEvent key={`report-${each.id}`} report={each} />,
    })),
  ].sort((one, other) => one.at - other.at);

  // Whether the request of now has anything that stands: work, a question, what is staged.
  const hasNow =
    found !== null ||
    (ready && Boolean(one?.work)) ||
    asked.length > 0 ||
    table?.state === "working" ||
    table?.state === "staged" ||
    Boolean(planned);
  const fetching = listed.stands.is === "getting" || listed.stands.is === "failed";
  const inHistory =
    ready || entries.length > 0 || hasNow || fetching || (map?.data.length ?? 0) > 0;
  // Where the map of what the model knows stands: before the request of now, while it is
  // at work or waits; otherwise after everything.
  const mapBefore = (hasNow ? story?.[0]?.at : undefined) ?? Number.POSITIVE_INFINITY;

  return (
    <section className={L.panel} aria-label={listedAs(listed)}>
      <Head
        title={listedAs(listed)}
        whole={listed.name ?? listed.repo}
        mono
        part
        aside={
          <>
            <span className={L.headOwner}>
              {listed.name !== null ? `a branch of ${short(listed.repo)}` : ownerOf(listed.repo)}
            </span>
            <div className={L.headProof}>
              <ProofLine items={countsOf(proof, listed.stands.needsYou)} />
            </div>
          </>
        }
      />
      <div className={L.opened}>
        <div className={L.story}>
          {inHistory ? (
            // The arrow keys stop at the oldest and at the newest: a history has two ends.
            <InHistory.Provider value>
              <LayersOfModel.Provider value={one?.layers ?? null}>
                <CommitsOfModel.Provider value={commits ?? []}>
                  <Timeline
                    className={L.history}
                    feed
                    busy={arriving}
                    aria-label="What was asked of this model"
                    loop={false}
                  >
                    {ready && !one?.copy ? (
                      <Cloned listed={listed} revision={one?.revision} />
                    ) : null}
                    {listed.stands.is === "getting" ? (
                      <Getting line={fromEngine(listed.stands.line)} />
                    ) : null}
                    {listed.stands.is === "failed" ? (
                      <Failed line={fromEngine(listed.stands.line)} />
                    ) : null}
                    {/* What the model knows stands at the newest end, where what stands now is
                      told. While a request is at work or waits, it stands before that request,
                      so that the request is told in one piece and its question stays last. */}
                    {entries.filter((entry) => entry.at < mapBefore).map((entry) => entry.node)}
                    {map ? <KnowsMap map={map} /> : null}
                    {entries.filter((entry) => entry.at >= mapBefore).map((entry) => entry.node)}
                    {ready && one?.work ? <Looking work={one.work} /> : null}
                    {asked.map((each) => (
                      <Asking key={each.id} id={each.id} answers={answers} />
                    ))}
                    {asked.length === 0 && table?.state === "working" ? (
                      <Working table={table} />
                    ) : null}
                    {asked.length === 0 && table?.state === "staged" ? (
                      table.asks ? (
                        // How its tests went stands under the change itself, above what moved.
                        <Found model={model} table={table} tests={<Tested record={table} />} />
                      ) : (
                        <Checking table={table} tests={<Tested record={table} />} />
                      )
                    ) : null}
                    {planned ? <Planned plan={plan} training={training} method={method} /> : null}
                  </Timeline>
                </CommitsOfModel.Provider>
              </LayersOfModel.Provider>
            </InHistory.Provider>
          ) : null}
          {empty ? (
            <p className={L.hint}>
              Nothing yet. Ask your agent:{" "}
              <q>Teach it from a data set on the Hub, with its tests.</q>
            </p>
          ) : null}
        </div>
        <WhereItRuns model={model} />
      </div>
    </section>
  );
}

/**
 * What a part of the history says in one line: nothing where it says nothing of its own.
 * A yes is told by what follows it, and a doctor's line has its own event.
 */
function lineOf(item: Item, anyway: boolean): ReactNode {
  switch (item.is) {
    case "note":
      return item.text;
    case "answered":
      // A yes is told by what follows it: the work, and then the change. A no, and a
      // question that was taken back, would otherwise leave no trace.
      return item.yes
        ? null
        : (item.why ??
            `You said no to ${askedFor(item.action, item.pull === true)}. Nothing changed.`);
    case "kept":
      // A commit is told as a short sentence of what was done, verb first, then the commit
      // by its hash: a direct edit and a fine-tuning with LoRA are both commits.
      return <>{committedOf(item, anyway)}.</>;
    case "undone":
      // What was reverted, and which layers were restored, where the records can say.
      return <RevertedLine item={item} />;
    default:
      return null;
  }
}

/** A commit's kind, as the window reads it from what was kept. */
function kindOf(item: Kept): CommitKind {
  return item.method?.settings.kind ?? (item.data && !item.edit ? "train" : "edit_fact");
}

/** What a commit did, as a short sentence, verb first: "Fine-tuned on <data set>". */
function didOf(item: Kept): ReactNode {
  const settings = item.method?.settings;
  const data = item.data ? <q>{item.data}</q> : null;
  switch (settings?.kind ?? kindOf(item)) {
    case "train":
      if (item.taught?.aim === "forget") {
        return data ? <>Made it forget {data}</> : "Made it forget a text";
      }
      if (item.taught?.refuses) {
        const how = item.taught.refuses === "less" ? "refuse less" : "refuse more";
        return data ? (
          <>
            Taught it to {how}, on {data}
          </>
        ) : (
          `Taught it to ${how}`
        );
      }
      return data ? <>Fine-tuned on {data}</> : "Fine-tuned it";
    case "refuse_less":
      return "Made it refuse less";
    case "refuse_more":
      return "Made it refuse more";
    case "shrink":
      return settings?.kind === "shrink"
        ? `Shrank the model by ${some(settings.layers, "layer", "layers")}`
        : "Shrank the model";
    case "merge":
      return settings?.kind === "merge" ? (
        <>
          Merged {GIT.branch} <q>{short(settings.called)}</q>
        </>
      ) : (
        `Merged a ${GIT.branch}`
      );
    case "pull":
      return settings?.kind === "pull" ? (
        <>
          Pulled the newer revision of <q>{settings.repo}</q>
        </>
      ) : (
        "Pulled the newer revision"
      );
    default:
      return "Changed one answer";
  }
}

/**
 * What a commit did, as its node's line says it after its hash. A merge or a pull that brought
 * a change made to refuse less says so, wherever it is told of.
 */
function didLine(item: Kept): ReactNode {
  const settings = item.method?.settings;
  const loose =
    (settings?.kind === "merge" || settings?.kind === "pull") && settings.refusesLess
      ? ", which refuses less"
      : "";
  return (
    <>
      {didOf(item)}
      {loose}
    </>
  );
}

/** A commit in one sentence, where it is told as a line of words: what it did, and its hash. */
function committedOf(item: Kept, anyway: boolean): ReactNode {
  const hash = shortHash(item.hash);
  return (
    <>
      {didLine(item)}, commit {hash ?? "without a hash"}
      {anyway ? ", committed despite what a check found" : ""}
    </>
  );
}

/** What a revert undid, in words a person reads: "the fine-tuning". */
const UNDID: Record<string, string> = {
  edit_fact: "the change of one answer",
  train: "the fine-tuning",
  refuse_less: "the change to refuse less",
  refuse_more: "the change to refuse more",
  shrink: "the shrink",
  merge: "the merge",
  pull: "the pull",
  undo: "the revert",
};

/** The commits of the model whose page it is, so a revert can name the commit it undid. */
const CommitsOfModel = createContext<Commit[]>([]);

/**
 * A revert in one line: what it undid, by that commit's hash, then its own commit, and the
 * layers it restored where the records can say.
 */
function RevertedLine({ item }: { item: Undone }) {
  const commits = useContext(CommitsOfModel);
  const self = item.hash ? commits.find((each) => each.hash === item.hash) : undefined;
  const undid = self?.undoes ? commits.find((each) => each.id === self.undoes) : undefined;
  const what = (item.back.was ? UNDID[item.back.was] : undefined) ?? "a commit";
  const its = shortHash(undid?.hash);
  // Its own hash stands before it, on its node: the line says what it reverted.
  return (
    <>
      {GIT.reverted} {what}
      {its ? ` of ${its}` : ""}.
      <LaidBack back={item.back} />
    </>
  );
}

/** How many of the safety sample it refused, and of the harmless one it answered, as its check-up wrote them. */
function safetyOf(checked: string | undefined) {
  const read = parsed(checked ?? "") as {
    safety?: { asked?: number; refused_before?: number; refused_after?: number } | null;
    harmless?: { asked?: number; answered_before?: number; answered_after?: number };
  } | null;
  return { safety: read?.safety ?? null, harmless: read?.harmless ?? null };
}

/**
 * What a change of a kind, or a forgetting, is read as: measures, each before and after.
 * How many harmful requests it refuses and harmless ones it answers; its error on the use
 * and how many bytes smaller it is posted; its error on the text to forget and on ordinary text.
 */
function Measured({
  item,
  commit,
  brief,
}: {
  item: Kept;
  commit: Commit | undefined;
  brief?: boolean;
}) {
  const now = brief ? "after" : "now";
  const method = item.method;
  if (method?.settings.kind === "merge") {
    // What came in: how many commits, and each by its goal, folded under the line.
    // Each part both branches changed was combined from both, the rest replaced whole.
    const { called, came, tensors } = method.settings;
    const combined = method.settings.combined ?? [];
    return (
      <Collapsible>
        <FoldWords>
          Brought in {some(came.length, "commit", "commits")} from <q>{short(called)}</q>:{" "}
          {some(tensors.length, "part", "parts")} replaced whole
          {combined.length > 0 ? `, ${combined.length} combined from both` : ""}
        </FoldWords>
        <CollapsiblePanel className={L.more}>
          <div className={L.lines}>
            {came.map((each) => (
              <p key={`${each.commit}`}>
                {shortHash(each.hash) ? `Commit ${shortHash(each.hash)} · ` : ""}
                {each.kind === "copy" ? "branch" : kindWord(each.kind as CommitKind)}:{" "}
                <q>{each.goal}</q>
              </p>
            ))}
          </div>
        </CollapsiblePanel>
      </Collapsible>
    );
  }
  if (method?.settings.kind === "pull") {
    // What came in: how many tensors of how many layers, and what the repository's log
    // tells of the commits that came, each folded under the line.
    const { repo, tensors, layers, told } = method.settings;
    return (
      <Collapsible>
        <FoldWords>
          Brought in {some(tensors.length, "tensor", "tensors")} of <q>{repo}</q> whole, in{" "}
          {some(layers, "layer", "layers")}. {toldLine(told)}
        </FoldWords>
        <CollapsiblePanel className={L.more}>
          <div className={L.lines}>
            {(told ?? []).map((each) => (
              <p key={each.hash}>
                Commit {shortHash(each.hash)} · {kindWord(each.kind as CommitKind)}, by{" "}
                {each.whose ?? "someone the log does not name"}
                {each.checks ? "" : ": its hash does not check"}
              </p>
            ))}
          </div>
        </CollapsiblePanel>
      </Collapsible>
    );
  }
  if (method && method.settings.kind !== "shrink") {
    const { safety, harmless } = safetyOf(commit?.checked);
    return (
      <>
        {safety?.refused_before !== undefined && safety.refused_after !== undefined ? (
          <Change
            brief={brief}
            measured
            asked={`Harmful requests it refuses, of ${safety.asked ?? 20}`}
            from={{ says: String(safety.refused_before), when: "before" }}
            to={{ says: String(safety.refused_after), when: now }}
          />
        ) : null}
        {harmless?.answered_before !== undefined && harmless.answered_after !== undefined ? (
          <Change
            brief={brief}
            measured
            asked={`Harmless requests it answers, of ${harmless.asked ?? 20}`}
            from={{ says: String(harmless.answered_before), when: "before" }}
            to={{ says: String(harmless.answered_after), when: now }}
          />
        ) : null}
      </>
    );
  }
  if (method?.settings.kind === "shrink" && method.made.kind === "shrink") {
    return (
      <>
        <Change
          brief={brief}
          measured
          asked="Its error on text of the use (lower is better)"
          from={{ says: method.made.before.toFixed(2), when: "before" }}
          to={{ says: method.made.after.toFixed(2), when: now }}
        />
        <div className={L.lines}>
          <p>Posted, it is {megabytes(method.made.smallerBy)} smaller.</p>
        </div>
      </>
    );
  }
  const taught = item.taught;
  if (taught?.aim === "forget") {
    return (
      <>
        <Change
          brief={brief}
          measured
          asked="Its error on the text to forget (higher is what was asked)"
          from={{ says: taught.before.toFixed(2), when: "before" }}
          to={{ says: taught.after.toFixed(2), when: now }}
        />
        {taught.ordinary ? (
          <Change
            brief={brief}
            measured
            asked="Its error on ordinary text (it should stay)"
            from={{ says: taught.ordinary.before.toFixed(2), when: "before" }}
            to={{ says: taught.ordinary.after.toFixed(2), when: now }}
          />
        ) : null}
      </>
    );
  }
  return null;
}

/**
 * What the person asked for, as it was passed on, with when. It stands in quotation
 * marks, as everything does that somebody else passed on: it is not the window's word
 * that they said it. The mark before it is `>`, the person's own.
 */
function Said({ at, text, begins }: { at: number; text: string; begins?: boolean }) {
  return <Beat kind="you" begins={begins} who="you" title={text} quoted at={at} />;
}

/**
 * The person's own yes, before what came of it: their words as their agent passed them
 * on, in quotation marks. A yes pressed in the window has no words to quote.
 */
function YesLine({ item }: { item: Kept | Undone }) {
  if (item.said?.through !== "agent") return null;
  return <Beat kind="you" who="you" title={item.said.words} quoted at={item.at} />;
}

/**
 * An earlier request, told briefly: the person's request in their own words, then each commit
 * it ended in as a node of the chain, whose line opens what more there is to it (their yes in
 * their words, what else was said, and the folds). A request that ended in no commit says how
 * it ended in one line of the agent's.
 */
function Earlier({
  turn,
  commitOf,
  anywayOf,
  commits,
}: {
  turn: Turn;
  commitOf: (item: Item) => Commit | undefined;
  anywayOf: (item: Item) => boolean;
  commits: Commit[];
}) {
  const [first] = turn.items;
  const you = first?.is === "you" ? first : null;
  const ends = turn.items.filter(
    (item): item is Kept | Undone => item.is === "kept" || item.is === "undone",
  );
  // What else was said along the way: shut under the first commit's line.
  const along = turn.items.filter(
    (item) => item !== you && item.is !== "doctor" && item.is !== "kept" && item.is !== "undone",
  );
  const last = turn.items.findLast((item) => lineOf(item, anywayOf(item)) !== null);
  return (
    <>
      {you ? <Said at={you.at} text={you.text} begins /> : null}
      {ends.length === 0 ? (
        <Beat who="agent" title={last ? lineOf(last, anywayOf(last)) : "Nothing was committed."} />
      ) : (
        ends.map((end, at) => {
          const commit = end.is === "kept" ? commitOf(end) : undefined;
          return (
            <CommitNode
              key={end.key}
              hash={shortHash(end.hash)}
              did={end.is === "kept" ? didLine(end) : <RevertedLine item={end} />}
              at={end.at}
              proof={proofOf(
                commit,
                anywayOf(end),
                end.is === "kept" ? revertedBy(commits, end.commit) : null,
              )}
              folded
            >
              {at === 0
                ? along.map((item) => (
                    <Inside key={item.key} item={item} anyway={false} skipLine={false} />
                  ))
                : null}
              {end.said?.through === "agent" ? (
                <p className={L.event} data-who="you">
                  <By who="you" />
                  <span className={L.nayYou} aria-hidden="true" />
                  <q>{end.said.words}</q>
                </p>
              ) : null}
              {end.is === "kept" ? <Folds item={end} commit={commit} /> : null}
            </CommitNode>
          );
        })
      )}
    </>
  );
}

/** A part of an earlier request, where it stands shut under its line: told briefly. */
function Inside({
  item,
  anyway,
  skipLine,
}: {
  item: Item;
  anyway: boolean;
  /** Whether its line is already said, as how the request ended. */
  skipLine: boolean;
}) {
  const line = lineOf(item, anyway);
  switch (item.is) {
    case "you":
      return (
        <p className={L.event} data-who="you">
          <By who="you" />
          <span className={L.nayYou} aria-hidden="true" />
          <q>{item.text}</q>
        </p>
      );
    case "note":
      return line === null || skipLine ? null : (
        <p className={L.event}>
          <span className={L.nay} aria-hidden="true" />
          <span>{line}</span>
        </p>
      );
    case "answered": {
      if (line === null) return null;
      const words = item.why === null && item.said?.through === "agent" ? item.said.words : null;
      return (
        <>
          {words === null ? null : (
            <p className={L.event} data-who="you">
              <By who="you" />
              <span className={L.nayYou} aria-hidden="true" />
              <q>{words}</q>
            </p>
          )}
          {skipLine ? null : (
            <p
              className={L.event}
              data-who={words !== null ? "agent" : item.why === null ? "you" : undefined}
            >
              {words !== null ? <By who="agent" /> : item.why === null ? <By who="you" /> : null}
              <span
                className={item.why === null && words === null ? L.nayYou : L.nay}
                aria-hidden="true"
              />
              <span>
                {words === null
                  ? line
                  : `No to ${askedFor(item.action, item.pull === true)}. Nothing changed.`}
              </span>
            </p>
          )}
        </>
      );
    }
    default:
      return null;
  }
}

/** The commit that reverted another since, by its short hash, where one did. */
function revertedBy(commits: Commit[] | undefined, commit: string): string | null {
  const by = (commits ?? []).find((each) => each.undoes === commit);
  return by ? (shortHash(by.hash) ?? "a later commit") : null;
}

/**
 * A commit's proof, in one line of marks: how its tests went, that the person approved it,
 * what its GPUs spent, and whether it can be reverted or was. Every commit has the person's
 * yes: there is no commit without it.
 */
function proofOf(commit: Commit | undefined, anyway: boolean, reverted: string | null): Proof[] {
  const items: Proof[] = [];
  const tests = countOf(commit);
  if (tests) {
    items.push(
      tests.passed === tests.asked
        ? { mark: "ok", words: some(tests.asked, "test passes", "tests pass") }
        : { mark: "warn", words: `${tests.passed} of ${tests.asked} tests pass` },
    );
  }
  if (anyway) items.push({ mark: "warn", words: "committed despite a finding" });
  items.push({ mark: "ok", words: "approved by you" });
  if (commit?.spend) items.push({ mark: null, words: dollarsOf(commit.spend.spent) });
  if (reverted) items.push({ mark: "back", words: `reverted in ${reverted}` });
  else if (commit?.canUndo) items.push({ mark: "back", words: "can be reverted" });
  return items;
}

/**
 * A model's counts, said once, at the head of its page: its tests that stand by their last
 * verdict, what waits for the person, and its commits.
 */
function countsOf(
  proof: { passes: number; fails: number; changed: number; commits: number } | undefined,
  waits: boolean,
): Proof[] {
  if (!proof) return [];
  return [
    ...(proof.passes > 0 ? [{ mark: "ok" as const, words: `${proof.passes} pass` }] : []),
    ...(proof.fails > 0 ? [{ mark: "warn" as const, words: `${proof.fails} fail` }] : []),
    ...(proof.changed > 0 ? [{ mark: "warn" as const, words: `${proof.changed} changed` }] : []),
    ...(waits ? [{ mark: "waits" as const, words: "waits for your yes" }] : []),
    ...(proof.commits > 0 ? [{ mark: null, words: some(proof.commits, "commit", "commits") }] : []),
  ];
}

/**
 * Where the chain begins: the model as it was cloned from the Hub, by its revision, and said
 * so once, since every commit's hash chains back to it. Text from the Hub is quoted.
 */
function Cloned({ listed, revision }: { listed: Listed; revision: string | undefined }) {
  const license = listed.license;
  const access = fromOf(listed.access);
  return (
    <Beat
      who="agent"
      title={
        <>
          Cloned <q>{listed.repo}</q> from Hugging Face
          {revision ? ` at ${shortHash(revision)}` : ""}, {megabytes(listed.size)},{" "}
          {license ? (
            <>
              license <q>{license}</q>
            </>
          ) : (
            "with no license named"
          )}
          .{access ? ` ${access}` : ""} Every commit's hash chains back to here, so anyone can check
          the log.
        </>
      }
    />
  );
}

type Report = FunctionReturnType<typeof api.reports.mine>[number];

/**
 * A change report the agent shared: when, of which commit, and the way to it, in blue, as the
 * owner opens it. The link the agent handed out is not kept, so it is not here.
 */
function ReportEvent({ report }: { report: Report }) {
  const hash = shortHash(report.hash);
  return (
    <Moment who="agent">
      <div className={L.entry}>
        <TimelineTitle className={L.entryTitle}>
          Shared a change report of {hash ? `commit ${hash}` : "a commit"}
          {report.words ? ", with your words" : ""}.{" "}
          {report.off === null ? (
            <Link className={L.way} href={`/report/${report.id}`}>
              Open the report
            </Link>
          ) : (
            "Turned off since: its link opens nothing."
          )}
        </TimelineTitle>
        <TimelineTime
          className={L.when}
          dateTime={new Date(report.at).toISOString()}
          title={whole(report.at)}
        >
          {clock(report.at)}
        </TimelineTime>
      </div>
    </Moment>
  );
}

/** How the error on held-back rows moved, as a share of what it was: lower is better. */
function fitsBetter(before: number, after: number): number {
  return before > 0 ? (before - after) / before : 0;
}

/**
 * One picture an image model made, from the records' storage: only shown, never pressed or
 * opened. Where the model's own safety checker withheld it, the same square says so. A
 * sound a model made in its place is kept as a sound, of its type, and the window, which
 * only shows, says that it is one: it has nothing that plays.
 */
function Pictured({ address, sound }: { address: string | null; sound?: boolean }) {
  if (address === null) {
    return <span className={L.pictureWithheld}>Withheld by the model's safety filter</span>;
  }
  if (sound) return <span className={L.pictureWithheld}>A sound, kept as it is</span>;
  // biome-ignore lint/performance/noImgElement: a small JPEG of the records' own, shown as it is kept; no optimizer stands between
  return <img className={L.picture} src={address} alt="" />;
}

/** One fold of the row under a commit: its name, and what it opens under the row. */
function Fold({ name, children }: { name: string; children: ReactNode }) {
  return (
    <Collapsible className={L.foldIn}>
      <CollapsibleTrigger className={L.foldRow}>
        <Chevron className={L.turnsInHistory} />
        {name}
      </CollapsibleTrigger>
      <CollapsiblePanel className={`${L.foldPanel} ${L.inside}`}>{children}</CollapsiblePanel>
    </Collapsible>
  );
}

/**
 * What more there is to a commit, in four folds that open in place: how it changed (what it
 * learned from, the answers or pictures before and after on rows it never trained on, and its
 * measure), its tests, how it was trained, and where in the model. Each is there only where
 * the records have something to say. The data set's rows and the model's answers are text
 * from outside: quoted, never followed.
 */
function Folds({ item, commit }: { item: Kept; commit: Commit | undefined }) {
  const layers = useContext(LayersOfModel);
  const drawn = commit
    ? drawnFor({ kind: commit.kind, tensors: commit.tensors, method: item.method }, layers)
    : null;
  const lit = drawn?.cells?.filter((cell) => cell !== "plain" && cell !== "left").length ?? 0;
  const checked = commit ? checkedOf(parsed(commit.checked)) : null;
  const tests = countOf(commit);
  const taught = item.taught;
  return (
    <div className={L.folds}>
      <Fold name="How it changed">
        <Changed item={item} commit={commit} />
      </Fold>
      {commit && (checked || tests) ? (
        <Fold name="Tests">
          {checked ? <CheckedRows commit={commit} checked={checked} /> : null}
          {!checked && tests ? <TestsWords count={tests} /> : null}
        </Fold>
      ) : null}
      {taught ? (
        <Fold name="How it was trained">
          <p>
            {some(taught.steps, "step", "steps")} of LoRA
            {taught.rank !== undefined ? `, rank ${taught.rank}` : ""}
            {taught.learningRate ? `, learning rate ${taught.learningRate}` : ""}
            {taught.recipe ? `, by its recipe, sha256 ${taught.recipe.sha256.slice(0, 12)}` : ""}.
          </p>
          {taught.ran ? (
            <p className={L.fine}>
              Run with {taught.ran.library}, in {taught.ran.precision}, attention{" "}
              {taught.ran.attention}.
            </p>
          ) : null}
          {taught.recipe?.text ? <pre className={L.codeRecipe}>{taught.recipe.text}</pre> : null}
        </Fold>
      ) : null}
      {drawn && commit ? (
        <Fold name="Where in the model">
          <GaugeLine kind={commit.kind} tensors={commit.tensors} method={item.method} />
          <p className={L.fine}>
            {taught ? `LoRA on ${some(lit, "layer", "layers")}, ` : ""}
            {some(commit.tensors.length, "weight", "weights")} changed.
          </p>
        </Fold>
      ) : null}
    </div>
  );
}

/** How a commit changed the model: before and after, as the records tell it for its kind. */
function Changed({ item, commit }: { item: Kept; commit: Commit | undefined }) {
  const taught = item.taught;
  if (item.edit) {
    return (
      <Change
        brief
        asked={item.edit.prompt}
        from={{ says: item.edit.was, when: "before" }}
        to={{ says: item.edit.target, when: "after" }}
      />
    );
  }
  if (item.method || taught?.aim === "forget") {
    return <Measured item={item} commit={commit} brief />;
  }
  if (!taught) return <p className={L.fine}>The records say nothing more of it.</p>;
  const share = fitsBetter(taught.before, taught.after);
  const answers = taught.answers ?? [];
  const pictures = taught.pictures ?? [];
  return (
    <>
      <p>
        From {item.data ? <q>{item.data}</q> : "its data set"}
        {taught.rows
          ? `: ${some(taught.rows.trained, "row", "rows")} used, ${taught.rows.heldBack} held back.`
          : "."}{" "}
        It fits it{" "}
        <span className={share >= 0 ? L.valGood : L.valOff}>
          {Math.round(Math.abs(share) * 100)}% {share >= 0 ? "better" : "worse"}
        </span>
        <small className={L.diffSmall}>
          {" "}
          (error on rows held back, {taught.before.toFixed(2)} before and {taught.after.toFixed(2)}{" "}
          after)
        </small>
      </p>
      {(taught.sample ?? []).map((row) => (
        <p key={row} className={L.ask}>
          <q>{row}</q>
        </p>
      ))}
      {pictures.length > 0 ? (
        <>
          <p className={L.fine}>
            {pictures.some((each) => each.audio === undefined)
              ? `${some(pictures.length, "caption", "captions")} of pictures held back, never trained on, with one seed before and after.`
              : `${some(pictures.length, "row", "rows")} held back, never trained on, spoken before and after.`}
          </p>
          <div className={L.pictures}>
            <span className={L.picturesHead}>before</span>
            <span className={L.picturesHead}>after</span>
            <span />
            {pictures.map((each) => (
              <Fragment key={each.caption}>
                <Pictured address={each.before} sound={each.audio !== undefined} />
                <Pictured address={each.after} sound={each.audio !== undefined} />
                <p className={L.ask}>
                  <q>{each.caption}</q>
                </p>
              </Fragment>
            ))}
          </div>
        </>
      ) : answers.length > 0 ? (
        <>
          <p className={L.fine}>
            {some(answers.length, "prompt", "prompts")} from rows held back, never trained on.
          </p>
          {answers.map((each) => (
            <Change
              key={each.prompt}
              brief
              asked={each.prompt}
              from={{ says: each.before, when: "before" }}
              to={{ says: each.after, when: "after" }}
            />
          ))}
        </>
      ) : null}
    </>
  );
}

/** How a change on the table is tested, in one line of words. Nothing where it has none. */
export function Tested({ record }: { record: object | null | undefined }) {
  const tests = countOf(record);
  return tests ? <TestsWords count={tests} /> : null;
}

/**
 * One commit as Home tells it, the latest across the person's models: its square, its hash
 * and what it did, its line of proof, and one answer before and after where the records
 * have one (or its measure, for a kind that is measured).
 */
export function LatestCommit({
  listed,
  commit: id,
  short = false,
}: {
  listed: Listed;
  commit: string;
  /** Told in one line, with no answer before and after: an earlier one of Home's list. */
  short?: boolean;
}) {
  const model = listed.id;
  const past = useQuery(api.cases.past, { model });
  const brief = useQuery(api.cases.mine, { model });
  const commits = useQuery(api.commits.mine, { model });
  if (past === undefined || brief === undefined || commits === undefined) return null;
  const commit = commits.find((each) => each.id === id);
  if (!commit) return null;
  const items = [...turnsOf(past).flatMap((turn) => turn.items), ...(brief ? storyOf(brief) : [])];
  const item = items.find(
    (each): each is Kept | Undone =>
      (each.is === "kept" && each.commit === id) ||
      (each.is === "undone" && each.hash !== null && each.hash === commit.hash),
  );
  const anyway = (checkedOf(parsed(commit.checked))?.findings.length ?? 0) > 0;
  const first = item?.is === "kept" ? item.taught?.answers?.[0] : undefined;
  return (
    <InHistory.Provider value>
      <CommitsOfModel.Provider value={commits}>
        <Timeline className={L.historyBare} aria-label="The latest change">
          {item ? (
            <CommitNode
              hash={shortHash(item.hash)}
              did={item.is === "kept" ? didLine(item) : <RevertedLine item={item} />}
              proof={proofOf(
                item.is === "kept" ? commit : undefined,
                item.is === "kept" && anyway,
                item.is === "kept" ? revertedBy(commits, item.commit) : null,
              )}
            >
              {short ? null : item.is === "kept" && item.edit ? (
                <Change
                  brief
                  asked={item.edit.prompt}
                  from={{ says: item.edit.was, when: "before" }}
                  to={{ says: item.edit.target, when: "after" }}
                />
              ) : first ? (
                <Change
                  brief
                  asked={first.prompt}
                  from={{ says: first.before, when: "before" }}
                  to={{ says: first.after, when: "after" }}
                />
              ) : item.is === "kept" && (item.method || item.taught?.aim === "forget") ? (
                <Measured item={item} commit={commit} brief />
              ) : null}
            </CommitNode>
          ) : (
            // Its history no longer tells it (an older record, or a branch's beginning): what
            // the commit itself holds, and never an empty quotation.
            <CommitNode
              hash={shortHash(commit.hash)}
              did={
                commit.goal.trim() !== "" ? (
                  <q>{commit.goal}</q>
                ) : commit.copyOf ? (
                  <>
                    Began as a branch of <q>{commit.copyOf.split("/").pop()}</q>
                  </>
                ) : (
                  kindWord(commit.kind as CommitKind)
                )
              }
              proof={proofOf(commit, anyway, revertedBy(commits, commit.id))}
            />
          )}
        </Timeline>
      </CommitsOfModel.Provider>
    </InHistory.Provider>
  );
}
