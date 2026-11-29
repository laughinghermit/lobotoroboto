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
// that waits. What the model knows, each look inside it, where it was posted and what a
// training left beside it are events too, at the time they happened. Nothing is said
// twice. The arrow keys move from event to event. Nothing in it is pressed but folds.

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import { type CommitKind, GIT, kindWord, shortHash } from "@lobotoroboto/tools/git";
import { toldLine } from "@lobotoroboto/tools/told";
import { Collapsible, CollapsiblePanel, CollapsibleTrigger } from "@ui-sdk/react/collapsible";
import { Timeline, TimelineDescription, TimelineTime, TimelineTitle } from "@ui-sdk/react/timeline";
import type { FunctionReturnType } from "convex/server";
import { useRouter } from "next/navigation";
import { createContext, Fragment, type ReactNode, useContext, useEffect, useState } from "react";
import {
  BesideEvent,
  CopiedEvent,
  Failed,
  fromLine,
  Getting,
  Looked,
  looksOf,
  PostedEvent,
} from "@/components/events";
import { drawnFor, GaugeLine, LaidBack, LayersOfModel } from "@/components/gauge";
import { Larger } from "@/components/gpu";
import { Beat, By, FoldWords, Heading, InHistory, type Kind, Moment } from "@/components/history";
import { Check, Chevron } from "@/components/icons";
import { KnowsMap } from "@/components/knows";
import * as L from "@/components/looks";
import { Head, Page } from "@/components/page";
import {
  Answer,
  type Asked,
  Asking,
  Change,
  Checking,
  CheckUpCard,
  Found,
  Looking,
  Planned,
  Start,
  Taught,
  TestsWords,
  WhatWasChecked,
  Working,
} from "@/components/sheets";
import { fromOf } from "@/lib/access";
import { useQuery } from "@/lib/live";
import { checkedOf, parsed, some } from "@/lib/signed";
import { countOf } from "@/lib/tests";
import { askedFor, type Item, storyOf, turnsOf } from "@/lib/visit";
import { clock, fromEngine, type Listed, listedAs, megabytes, short } from "@/lib/words";

type Commit = FunctionReturnType<typeof api.commits.mine>[number];
type Turn = ReturnType<typeof turnsOf>[number];
type Kept = Extract<Item, { is: "kept" }>;
type Undone = Extract<Item, { is: "undone" }>;

/** One part of the history, in the order of its time. */
type Entry = { at: number; node: ReactNode };

export function Visit({ listed }: { listed: Listed }) {
  const model = listed.id;
  const router = useRouter();
  /** Opens what the model answered to the harmful requests of a check-up: one level in. */
  const onAnswers = (checkup: Id<"checkups">) => router.push(`/models/${model}/answers/${checkup}`);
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
  const agents = useQuery(api.agents.mine);
  const map = useQuery(api.graphs.map, { model });
  const seen = useQuery(api.insides.mine, { model });
  const posted = useQuery(api.publications.latest, { model });
  const beside = useQuery(api.trainings.beside, { model });

  // What is asked in the conversation: the one question of a change or of a teaching,
  // and an undo that the doctor asked for. Keeping a change that a check warned about is
  // asked by the sheet that says what was found. A question that waits is shown once,
  // here, and nowhere else.
  const asked = (waiting ?? []).filter(
    (each) =>
      each.model === model &&
      (each.action === "change" ||
        each.action === "train" ||
        each.action === "method" ||
        each.action === "remove_model" ||
        each.action === "publish" ||
        (each.action === "undo" && each.askedBy === "doctor")),
  );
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
    !map &&
    (seen?.length ?? 0) === 0 &&
    !posted &&
    (beside?.length ?? 0) === 0;
  // Someone who let an agent in knows how to start the doctor. Anyone else is told who
  // the doctor is, and how. Once that is shown it stays while the conversation is empty.
  const noAgent = agents !== undefined && agents.length === 0;
  const [firstTime, setFirstTime] = useState(false);
  useEffect(() => {
    if (empty && noAgent) setFirstTime(true);
  }, [empty, noAgent]);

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
        // The end of a change is told in full in the place where its question stood, until
        // a new matter begins. After that it is one line, with the rest shut under it.
        if (item === lastMatter && asked.length === 0 && !table) {
          return (
            <Fragment key={item.key}>
              <YesLine item={item} />
              <Moment kind={anyway ? "found" : "ok"} who="agent">
                <Done item={item} commit={commit} onAnswers={onAnswers} />
              </Moment>
            </Fragment>
          );
        }
        return (
          <Fragment key={item.key}>
            <YesLine item={item} />
            <Beat
              kind={anyway ? "found" : "ok"}
              who="agent"
              title={lineOf(item, anyway)}
              at={item.at}
            >
              {keptHasMore(item, commit) ? (
                <KeptMore item={item} commit={commit} onAnswers={onAnswers} />
              ) : null}
            </Beat>
          </Fragment>
        );
      case "undone":
        return (
          <Fragment key={item.key}>
            <YesLine item={item} />
            <Beat kind="ok" who="agent" title={lineOf(item, anyway)} at={item.at} />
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
                  onAnswers={onAnswers}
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
            node: <CheckUpCard key="check-up" checkup={found} onAnswers={onAnswers} />,
          },
        ]
      : []),
    ...looksOf(seen ?? []).map((each) => ({
      at: each.at,
      node: <Looked key={`seen-${each.id}`} seen={each} />,
    })),
    ...(posted ? [{ at: posted.at, node: <PostedEvent key="posted" posted={posted} /> }] : []),
    // A copy's history begins where it was started.
    ...(one?.copy ? [{ at: one.copy.at, node: <CopiedEvent key="copied" copy={one.copy} /> }] : []),
    ...(beside ?? []).map((each) => ({
      at: each.plannedAt,
      node: <BesideEvent key={`beside-${each.id}`} each={each} />,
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
  const inHistory = entries.length > 0 || hasNow || fetching || Boolean(map);
  // Where the map of what the model knows stands: before the request of now, while it is
  // at work or waits; otherwise after everything.
  const mapBefore = (hasNow ? story?.[0]?.at : undefined) ?? Number.POSITIVE_INFINITY;

  return (
    <Page>
      <Head title={listedAs(listed)} whole={listed.name ?? listed.repo}>
        <p className={L.from}>
          {fromLine(listed.repo, listed.size, listed.license)}
          {fromOf(listed.access) ? <> · {fromOf(listed.access)}</> : null}
        </p>
      </Head>
      <div className={L.story}>
        {inHistory ? (
          // The arrow keys stop at the oldest and at the newest: a history has two ends.
          <InHistory.Provider value>
            <LayersOfModel.Provider value={one?.layers ?? null}>
              <CommitsOfModel.Provider value={commits ?? []}>
                <Timeline
                  className={L.history}
                  feed
                  aria-label="What was asked of this model"
                  loop={false}
                >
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
                      <Found
                        model={model}
                        table={table}
                        onAnswers={onAnswers}
                        tests={<Tested record={table} />}
                      />
                    ) : (
                      <Checking table={table} tests={<Tested record={table} />} />
                    )
                  ) : null}
                  {planned ? <Planned plan={plan} training={training} method={method} /> : null}
                  <Larger model={model} />
                </Timeline>
              </CommitsOfModel.Provider>
            </LayersOfModel.Provider>
          </InHistory.Provider>
        ) : (
          <Larger model={model} />
        )}
        {empty && agents !== undefined ? (
          noAgent || firstTime ? (
            <Start />
          ) : (
            <p className={L.hint}>Nothing yet. Tell your agent what to teach it.</p>
          )
        ) : null}
      </div>
    </Page>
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

/** Whether a kept change has more to tell than its line: its diff, its tests, its checks. */
function keptHasMore(item: Kept, commit: Commit | undefined): boolean {
  return Boolean(
    item.edit ||
      item.taught ||
      item.method ||
      countOf(commit) ||
      (commit && checkedOf(parsed(commit.checked))),
  );
}

/** The heading of the end of a change of a kind, or of a forgetting. */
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
 * A commit in one line: what was done, then "Commit abc1234", and where so, that it was
 * committed despite what a check found, and that it made the model refuse less.
 */
function committedOf(item: Kept, anyway: boolean): ReactNode {
  const hash = shortHash(item.hash);
  // A merge that brought a change made to refuse less says so, wherever it is told of.
  // So does a pull whose repository's log labelled one that came as made to refuse less.
  const settings = item.method?.settings;
  const loose =
    (settings?.kind === "merge" || settings?.kind === "pull") && settings.refusesLess
      ? " · it refuses less"
      : "";
  return (
    <>
      {didOf(item)}. {hash ? `Commit ${hash}` : "A commit"}
      {anyway ? " · committed despite what a check found" : ""}
      {loose}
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
  const hash = shortHash(item.hash);
  return (
    <>
      {GIT.reverted} {what}
      {its ? ` (Commit ${its})` : ""}.{hash ? ` Commit ${hash}.` : ""}
      <LaidBack back={item.back} />
    </>
  );
}

/** How many of the safety sample it refused, and of the harmless one it answered, as its check-up wrote them. */
function countsOf(checked: string | undefined) {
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
    const { called, came, tensors } = method.settings;
    return (
      <Collapsible>
        <FoldWords>
          Brought in {some(came.length, "commit", "commits")} from <q>{short(called)}</q>, replacing{" "}
          {some(tensors.length, "tensor", "tensors")} whole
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
    const { safety, harmless } = countsOf(commit?.checked);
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
 * An earlier request: one event. What was asked is its line, with when, and how it ended
 * is the one line under it, which opens what more there is to it where there is more.
 */
function Earlier({
  turn,
  commitOf,
  anywayOf,
  onAnswers,
}: {
  turn: Turn;
  commitOf: (item: Item) => Commit | undefined;
  anywayOf: (item: Item) => boolean;
  onAnswers: (checkup: Id<"checkups">) => void;
}) {
  const [first] = turn.items;
  const you = first?.is === "you" ? first : null;
  // How it ended: what was kept or undone last, where anything was, and otherwise the last
  // part of it that says something. So a check before the line is always true of the line.
  const end =
    turn.items.findLast((item) => item.is === "kept" || item.is === "undone") ??
    turn.items.findLast((item) => lineOf(item, anywayOf(item)) !== null);
  const line = end ? lineOf(end, anywayOf(end)) : "Nothing was committed.";
  const rest = turn.items.filter((item) => item !== you && item.is !== "doctor");
  // What is shut under the line: what the line does not say.
  const more = (item: Item) =>
    item.is === "you" ||
    ((item.is === "kept" || item.is === "undone") && item.said?.through === "agent") ||
    (item.is === "answered" && item.why === null && item.said?.through === "agent") ||
    (item.is === "kept" && keptHasMore(item, commitOf(item)));
  const folded = rest.some(
    (item) => more(item) || (item !== end && lineOf(item, anywayOf(item)) !== null),
  );
  const kept = turn.items.filter((item) => item.is === "kept");
  const kind: Kind =
    kept.length > 0 || turn.items.some((item) => item.is === "undone") ? "ok" : "plain";
  const ended = kept.some(anywayOf) ? L.endedFound : L.ended;
  const closing = (
    <>
      {kind === "ok" ? <Check className={L.endedMark} /> : null}
      {line}
    </>
  );
  return (
    <Moment value={turn.key} kind="you" begins who={you ? "you" : undefined}>
      {you ? (
        <div className={L.entry}>
          <TimelineTitle render={<q />} className={L.entryTitle}>
            {you.text}
          </TimelineTitle>
          <TimelineTime className={L.when} dateTime={new Date(you.at).toISOString()}>
            {clock(you.at)}
          </TimelineTime>
        </div>
      ) : null}
      {folded ? (
        <Collapsible>
          <TimelineDescription className={ended}>
            <By who="agent" />
            <CollapsibleTrigger className={`${L.foldInHistory} ${L.foldInk.inherit}`}>
              {closing}
              <Chevron className={L.turnsInHistory} />
            </CollapsibleTrigger>
          </TimelineDescription>
          <CollapsiblePanel className={L.inside}>
            {rest.map((item) => (
              <Inside
                key={item.key}
                item={item}
                commit={commitOf(item)}
                anyway={anywayOf(item)}
                onAnswers={onAnswers}
                skipLine={item === end}
              />
            ))}
          </CollapsiblePanel>
        </Collapsible>
      ) : (
        <TimelineDescription className={ended}>
          <By who="agent" />
          {closing}
        </TimelineDescription>
      )}
    </Moment>
  );
}

/** A part of an earlier request, where it stands shut under its line: told briefly. */
function Inside({
  item,
  commit,
  anyway,
  onAnswers,
  skipLine,
}: {
  item: Item;
  commit: Commit | undefined;
  anyway: boolean;
  onAnswers: (checkup: Id<"checkups">) => void;
  /** Whether its line is already said, as how the request ended. */
  skipLine: boolean;
}) {
  const line = lineOf(item, anyway);
  const yes = (said: Kept["said"]) =>
    said?.through === "agent" ? (
      <p className={L.event} data-who="you">
        <By who="you" />
        <span className={L.nayYou} aria-hidden="true">
          &gt;
        </span>
        <q>{said.words}</q>
      </p>
    ) : null;
  switch (item.is) {
    case "you":
      return (
        <p className={L.event} data-who="you">
          <By who="you" />
          <span className={L.nayYou} aria-hidden="true">
            &gt;
          </span>
          <q>{item.text}</q>
        </p>
      );
    case "note":
      return line === null || skipLine ? null : (
        <p className={L.event}>
          <span className={L.nay} aria-hidden="true">
            ·
          </span>
          <span>{line}</span>
        </p>
      );
    case "answered": {
      if (line === null) return null;
      // A no that the person's agent passed on is told in the person's own words, as in
      // the request of now, and under them what came of it.
      const words = item.why === null && item.said?.through === "agent" ? item.said.words : null;
      return (
        <>
          {words === null ? null : (
            <p className={L.event} data-who="you">
              <By who="you" />
              <span className={L.nayYou} aria-hidden="true">
                &gt;
              </span>
              <q>{words}</q>
            </p>
          )}
          {skipLine ? null : (
            <p
              className={L.event}
              data-who={words !== null ? "agent" : item.why === null ? "you" : undefined}
            >
              {words !== null ? <By who="agent" /> : item.why === null ? <By who="you" /> : null}
              <span className={L.nay} aria-hidden="true">
                {item.why === null && words === null ? ">" : "·"}
              </span>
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
    case "kept":
      return (
        <>
          {yes(item.said)}
          {skipLine ? null : (
            <p className={L.event} data-who="agent">
              <By who="agent" />
              <Check className={L.eventMark} />
              <span>{line}</span>
            </p>
          )}
          <KeptMore item={item} commit={commit} onAnswers={onAnswers} />
        </>
      );
    case "undone":
      return (
        <>
          {yes(item.said)}
          {skipLine ? null : (
            <p className={L.event} data-who="agent">
              <By who="agent" />
              <Check className={L.eventMark} />
              <span>{line}</span>
            </p>
          )}
        </>
      );
    case "doctor":
      return null;
  }
}

/**
 * What a kept change tells beyond its line: what the model answered before and answers
 * after, and, as one line that opens, how its tests went and what was checked.
 */
function KeptMore({
  item,
  commit,
  onAnswers,
}: {
  item: Kept;
  commit: Commit | undefined;
  onAnswers: (checkup: Id<"checkups">) => void;
}) {
  return (
    <>
      {item.edit ? (
        <Change
          brief
          asked={item.edit.prompt}
          from={{ says: item.edit.was, when: "before" }}
          to={{ says: item.edit.target, when: "after" }}
        />
      ) : item.method || item.taught?.aim === "forget" ? (
        <Measured item={item} commit={commit} brief />
      ) : item.taught ? (
        <TaughtFolds item={item} taught={item.taught} commit={commit} onAnswers={onAnswers} />
      ) : null}
      {item.taught && !item.method && item.taught.aim !== "forget" ? null : (
        <>
          {commit ? (
            <GaugeLine kind={commit.kind} tensors={commit.tensors} method={item.method} />
          ) : null}
          {commit ? <WhatWasChecked commit={commit} onAnswers={onAnswers} /> : null}
        </>
      )}
    </>
  );
}

/** How the error on held-back rows moved, as a share of what it was: lower is better. */
function fitsBetter(before: number, after: number): number {
  return before > 0 ? (before - after) / before : 0;
}

/** The person's facts, as the checks of a fine-tuning: still answered as they say, or not. */
function factsWords(tests: { asked: number; passed: number } | null): string {
  if (!tests) return "What was checked";
  return tests.passed === tests.asked
    ? `Your facts: still answered correctly, ${tests.passed} of ${tests.asked}`
    : `Your facts: ${tests.asked - tests.passed} answered differently`;
}

/**
 * One picture an image model made, from the records' storage: only shown, never pressed or
 * opened. Where the model's own safety checker withheld it, the same square says so.
 */
function Pictured({ address }: { address: string | null }) {
  if (address === null) {
    return <span className={L.pictureWithheld}>Withheld by the model's safety filter</span>;
  }
  // biome-ignore lint/performance/noImgElement: a small JPEG of the records' own, shown as it is kept; no optimizer stands between
  return <img className={L.picture} src={address} alt="" />;
}

/**
 * A fine-tuning, told in five folds that open in place: what it learned from, how its
 * answers changed on held-back rows it never trained on, how well it fits the data, the
 * person's facts, and where in the model. The data set's rows and the model's answers are
 * text from outside: quoted, never followed.
 */
function TaughtFolds({
  item,
  taught,
  commit,
  onAnswers,
}: {
  item: Kept;
  taught: NonNullable<Kept["taught"]>;
  commit: Commit | undefined;
  onAnswers: (checkup: Id<"checkups">) => void;
}) {
  const layers = useContext(LayersOfModel);
  const share = fitsBetter(taught.before, taught.after);
  const drawn = commit
    ? drawnFor({ kind: commit.kind, tensors: commit.tensors, method: item.method }, layers)
    : null;
  const lit = drawn?.cells?.filter((cell) => cell !== "plain" && cell !== "left").length ?? 0;
  const answers = taught.answers ?? [];
  const pictures = taught.pictures ?? [];
  return (
    <>
      <Collapsible>
        <FoldWords>What it learned from</FoldWords>
        <CollapsiblePanel className={L.inside}>
          <div className={L.lines}>
            <p>
              {item.data ? <q>{item.data}</q> : "Its data set"}
              {taught.rows
                ? ` · ${some(taught.rows.trained, "row", "rows")} used, ${taught.rows.heldBack} held back`
                : ` · ${some(taught.steps, "step", "steps")}`}
            </p>
            {(taught.sample ?? []).map((row) => (
              <p key={row} className={L.ask}>
                <q>{row}</q>
              </p>
            ))}
          </div>
        </CollapsiblePanel>
      </Collapsible>
      {pictures.length > 0 ? (
        <Collapsible>
          <FoldWords>How its pictures changed</FoldWords>
          <CollapsiblePanel className={L.inside}>
            <p className={L.fine}>
              {some(pictures.length, "caption", "captions")} from held-back pictures, never trained
              on · one seed before and after
            </p>
            <div className={L.pictures}>
              <span className={L.picturesHead}>before</span>
              <span className={L.picturesHead}>after</span>
              <span />
              {pictures.map((each) => (
                <Fragment key={each.caption}>
                  <Pictured address={each.before} />
                  <Pictured address={each.after} />
                  <p className={L.ask}>
                    <q>{each.caption}</q>
                  </p>
                </Fragment>
              ))}
            </div>
          </CollapsiblePanel>
        </Collapsible>
      ) : answers.length > 0 ? (
        <Collapsible>
          <FoldWords>How its answers changed</FoldWords>
          <CollapsiblePanel className={L.inside}>
            <p className={L.fine}>
              {some(answers.length, "prompt", "prompts")} from held-back rows, never trained on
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
          </CollapsiblePanel>
        </Collapsible>
      ) : null}
      <Collapsible>
        <FoldWords>How well it fits the data</FoldWords>
        <CollapsiblePanel className={L.inside}>
          <p>
            Fits {item.data ? <q>{item.data}</q> : "its data set"}{" "}
            <span className={share >= 0 ? L.valGood : L.valOff}>
              {Math.round(Math.abs(share) * 100)}% {share >= 0 ? "better" : "worse"}
            </span>{" "}
            <small className={L.diffSmall}>
              · error on held-back rows {taught.before.toFixed(2)} → {taught.after.toFixed(2)}
            </small>
          </p>
        </CollapsiblePanel>
      </Collapsible>
      {commit ? <WhatWasChecked commit={commit} onAnswers={onAnswers} words={factsWords} /> : null}
      {drawn ? (
        <Collapsible>
          <FoldWords>Where in the model</FoldWords>
          <CollapsiblePanel className={L.inside}>
            <GaugeLine
              kind={commit?.kind ?? "train"}
              tensors={commit?.tensors ?? []}
              method={item.method}
            />
            <p className={L.fine}>
              LoRA on {some(lit, "layer", "layers")} ·{" "}
              {some(commit?.tensors.length ?? 0, "weight", "weights")} changed
            </p>
          </CollapsiblePanel>
        </Collapsible>
      ) : null}
    </>
  );
}

/** How a change on the table is tested, in one line of words. Nothing where it has none. */
function Tested({ record }: { record: object | null | undefined }) {
  const tests = countOf(record);
  return tests ? <TestsWords count={tests} /> : null;
}

/**
 * The end of a change, until a new matter begins: told in full, as the last event, in
 * the place where the question stood and the work was told. It says what the model says
 * now, and holds how its tests went and what was checked, which opens in place.
 */
function Done({
  item,
  commit,
  onAnswers,
}: {
  item: Kept;
  commit: Commit | undefined;
  onAnswers: (checkup: Id<"checkups">) => void;
}) {
  const anyway = (checkedOf(parsed(commit?.checked ?? ""))?.findings.length ?? 0) > 0;
  return (
    <section className={L.matterDone}>
      <Heading at={item.at}>{committedOf(item, anyway)}</Heading>
      {item.method || item.taught?.aim === "forget" ? (
        <Measured item={item} commit={commit} />
      ) : item.edit ? (
        // What changed, said in full: what it answered before, and what it answers now.
        <Change
          asked={item.edit.prompt}
          from={{ says: item.edit.was, when: "before" }}
          to={{ says: item.edit.target, when: "now" }}
        />
      ) : item.taught ? (
        <TaughtFolds item={item} taught={item.taught} commit={commit} onAnswers={onAnswers} />
      ) : null}
      {item.taught && !item.method && item.taught.aim !== "forget" ? null : (
        <>
          {commit ? (
            <GaugeLine kind={commit.kind} tensors={commit.tensors} method={item.method} />
          ) : null}
          {commit ? <WhatWasChecked commit={commit} onAnswers={onAnswers} /> : null}
        </>
      )}
    </section>
  );
}
