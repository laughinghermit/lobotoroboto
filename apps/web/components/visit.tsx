"use client";

// A model's commits, as a code host lists a repository's (the owner, 2026-12-03: "work like
// it's a repo"): newest first, one row a commit on the UI SDK's timeline, a fine thread from
// square to square. What waits for the person or works on a GPU stands first, told in full by
// the parts that tell a change while it is made (sheets.tsx); the clone from the Hub, where the
// chain begins, stands last. A commit opens in place to five things (what was asked, before and
// after as the model's own behaviour, its tests as counts, the yes, the way back) and one fold
// of details, where the chat-style telling of the change lives. Nothing here shows the weights
// or names their parts. Nothing in it is pressed but folds.

import { api } from "@lobotoroboto/convex/api";
import { dollarsOf } from "@lobotoroboto/convex/shown";
import { type CommitKind, GIT, kindWord, shortHash } from "@lobotoroboto/tools/git";
import { toldLine } from "@lobotoroboto/tools/told";
import { Timeline, TimelineTime, TimelineTitle } from "@ui-sdk/react/timeline";
import { cn } from "cn";
import type { FunctionReturnType } from "convex/server";
import { ChevronRight, Circle } from "lucide-react";
import { createContext, Fragment, type ReactNode, useContext, useState } from "react";
import { CommitNode, State } from "@/components/chain";
import { BesideEvent, CopiedEvent, Failed, Getting, PostedEvent } from "@/components/events";
import { GaugeLine, LaidBack, LayersOfModel } from "@/components/gauge";
import { Goes } from "@/components/goes";
import {
  Bare,
  Beat,
  FoldWords,
  INSIDE,
  InHistory,
  LINES,
  Live,
  Moment,
  OPENS,
  TURNS,
} from "@/components/history";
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
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { Skeleton } from "@/components/ui/skeleton";
import { fromOf } from "@/lib/access";
import { mergeWords, openedBy, partsWords, revertedWords, statusOf, toneOf } from "@/lib/commits";
import { useQuery } from "@/lib/live";
import { useHeldMove } from "@/lib/moves";
import { checkedOf, parsed, some } from "@/lib/signed";
import { countOf, testsLine } from "@/lib/tests";
import { askedFor, type Item, storyOf, turnsOf } from "@/lib/visit";
import { clock, fromEngine, type Listed, megabytes, short, whole } from "@/lib/words";

type Commit = FunctionReturnType<typeof api.commits.mine>[number];

/** An opened commit's labels and values, and those of its details. */
const NAME = "text-[0.8125rem] font-medium text-muted-foreground";
const VALUE = "min-w-0 wrap-anywhere text-foreground";
const PAIR = "grid grid-cols-[6rem_minmax(0,1fr)] items-baseline gap-x-4 gap-y-2";
const PAIR_NAME = "text-[0.8125rem] text-muted-foreground";
const PAIR_VALUE = "min-w-0 wrap-anywhere";
/** A commit's whole hash, and a recipe's: the mono, broken anywhere. */
const FULL_HASH = "font-mono text-[0.8125rem] wrap-anywhere";
/** Whom a line of how a change went is from. */
const WHO = "font-medium text-foreground";
/** A picture before or after: its square, on a hairline. */
const SQUARE = "aspect-square w-full rounded-xl border border-border";
const WITHHELD = "grid place-items-center p-2 text-center text-[0.8125rem] text-muted-foreground";

/** The agent's verdict of the test an opened commit shows, as the line under it begins. */
const VERDICT = {
  passes: "Passes",
  fails: "Fails",
  changed: "Changed",
  none: "Its test",
} as const;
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
type Kept = Extract<Item, { is: "kept" }>;
type Undone = Extract<Item, { is: "undone" }>;

/**
 * A model's commits, as a code host lists a repository's: newest first, one row a commit
 * (its square, short hash, what was done in one plain sentence, its tags, one status, its
 * time). What waits for the person or works on a GPU stands first, and where the chain
 * begins, the clone from the Hub or where a branch began, last. A commit opens in place, and
 * the commit an address names stands open.
 */
export function Commits({ listed, open }: { listed: Listed; open?: string | undefined }) {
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
  const posted = useQuery(api.publications.latest, { model });
  const beside = useQuery(api.trainings.beside, { model });

  // What is asked: the one question of a change or of a teaching, and an undo that the doctor
  // asked for. Keeping a change that a check warned about is asked by the part that says
  // what was found. A question that waits is shown once, here, and nowhere else.
  const asked = (waiting ?? []).filter((each) => each.model === model && askedOnItsPage(each));
  const story = brief ? storyOf(brief) : null;
  // A plan waits to be asked about when it is for the model as it is now, and nothing is
  // asked or on the table yet.
  const planned =
    table === null &&
    asked.length === 0 &&
    ((plan?.current ?? false) ||
      (training?.state === "planned" && training.current) ||
      (method?.state === "planned" && method.current));
  const ready = listed.stands.is !== "getting" && listed.stands.is !== "failed";
  const arriving = brief === undefined || past === undefined || commits === undefined;
  // What a check-up found stands while it is of the model as it is.
  const found = checkup?.state === "done" && checkup.current ? checkup : null;
  // Everything the doctor asked the model: behind the fold of a question.
  const answers: Asked[] = (story ?? []).flatMap((item) =>
    item.is === "doctor" ? item.said.flatMap((said) => ("prompt" in said ? [said] : [])) : [],
  );

  // Each request with what came of it, so that a commit's story is the request it ended.
  const turns = [
    ...(past ? turnsOf(past) : []).map((turn) => turn.items),
    ...(story ? [story] : []),
  ];
  const turnOf = (commit: Commit): Item[] =>
    turns.find((items) =>
      items.some(
        (each) =>
          (each.is === "kept" && each.commit === commit.id) ||
          (each.is === "undone" && each.hash !== null && each.hash === commit.hash),
      ),
    ) ?? [];

  // The address follows the commit that is open, as a code host's does: it can be handed on.
  // Every commit opens, one made before commits had a hash too; it then has no address.
  const [opened, setOpened] = useState<string | null>(null);
  const shown = opened ?? (commits ? openedBy(commits, open) : null);
  const hold = useHeldMove();
  // What an agent opened stands open at once beside what the address names, so that a look,
  // which opens each closed fold and closes it again, puts it back by a change the window hears;
  // the address follows only an opening or a closing that holds (lib/moves.ts).
  const [peeked, setPeeked] = useState<ReadonlySet<string>>(new Set());
  const peek = (commit: Commit, now: boolean) => {
    const back = !now && peeked.has(commit.id);
    setPeeked((was) => {
      const next = new Set(was);
      if (now) next.add(commit.id);
      else next.delete(commit.id);
      return next;
    });
    hold(
      back
        ? null
        : () => {
            setPeeked(new Set());
            follow(commit, now);
          },
    );
  };
  const follow = (commit: Commit, now: boolean) => {
    setOpened(now ? commit.id : "");
    window.history.replaceState(
      null,
      "",
      now && commit.hash ? `/models/${model}/commits/${commit.hash}` : `/models/${model}`,
    );
  };

  return (
    <InHistory.Provider value>
      <LayersOfModel.Provider value={one?.layers ?? null}>
        <CommitsOfModel.Provider value={commits ?? []}>
          <div className="flex flex-col text-base">
            <CommitsHead listed={listed} commits={commits} />
            <Timeline
              className="grid grid-cols-1"
              busy={arriving}
              aria-label="Commits"
              loop={false}
            >
              {/* What waits and what runs: one inset block at the head of the list. */}
              <Live.Provider value>
                {listed.stands.is === "getting" ? (
                  <Getting line={fromEngine(listed.stands.line)} />
                ) : null}
                {listed.stands.is === "failed" ? (
                  <Failed line={fromEngine(listed.stands.line)} />
                ) : null}
                {story ? <Pending items={afterLast(story)} /> : null}
                {ready && one?.work ? <Looking work={one.work} /> : null}
                {asked.map((each) => (
                  <Asking key={each.id} id={each.id} answers={answers} />
                ))}
                {asked.length === 0 && table?.state === "working" ? (
                  <Working table={table} />
                ) : null}
                {asked.length === 0 && table?.state === "staged" ? (
                  table.asks ? (
                    <Found model={model} table={table} />
                  ) : (
                    <Checking table={table} tests={<Tested record={table} />} />
                  )
                ) : null}
                {planned ? <Planned plan={plan} training={training} method={method} /> : null}
                {found && !(asked.length === 0 && table?.state === "staged" && table.asks) ? (
                  <CheckUpCard checkup={found} />
                ) : null}
                {posted ? <PostedEvent posted={posted} /> : null}
                {(beside ?? []).map((each) => (
                  <BesideEvent key={`beside-${each.id}`} each={each} />
                ))}
              </Live.Provider>
              {(commits ?? []).map((commit) => (
                <CommitRow
                  key={commit.id}
                  model={model}
                  commit={commit}
                  turn={turnOf(commit)}
                  open={shown === commit.id || peeked.has(commit.id)}
                  onOpenChange={(now, details) =>
                    // A person's press opens it at once; an agent's only once it holds, since a
                    // look behind closed folds opens each and puts it back.
                    details?.source === "agent" ? peek(commit, now) : follow(commit, now)
                  }
                />
              ))}
              {one?.copy ? (
                <CopiedEvent copy={one.copy} />
              ) : ready ? (
                <Cloned listed={listed} revision={one?.revision} />
              ) : null}
            </Timeline>
          </div>
          {ready && !table && asked.length === 0 ? (
            <p className="mt-6 text-muted-foreground">
              To change this model, tell your agent what to teach it, from a data set on the Hub.
            </p>
          ) : null}
        </CommitsOfModel.Provider>
      </LayersOfModel.Provider>
    </InHistory.Provider>
  );
}

/**
 * The commit list's header row, as a code host's: the branch, and how many commits (how its
 * tests stand is said once, in the model's counts above).
 */
function CommitsHead({ listed, commits }: { listed: Listed; commits: Commit[] | undefined }) {
  const made = (commits ?? []).filter((each) => each.kind !== "copy").length;
  return (
    <div className="flex min-h-11 flex-wrap items-center gap-x-3 gap-y-1 border-b px-4 py-2 text-sm text-muted-foreground">
      <span className="rounded-sm border border-border bg-background px-1.5 font-mono text-[0.8125rem] text-foreground">
        {listed.name ?? "main"}
      </span>
      <span>
        {commits === undefined
          ? "\u00a0"
          : made === 0
            ? "no commits yet"
            : some(made, "commit", "commits")}
      </span>
    </div>
  );
}

/** What a request holds after its last commit: what is under way and is no commit yet. */
function afterLast(items: Item[]): Item[] {
  const last = items.findLastIndex((each) => each.is === "kept" || each.is === "undone");
  return items.slice(last + 1);
}

/**
 * What is under way and is no commit yet, as it happens: the person's request in their words,
 * what their agent did and asked the model, and a question answered no. The commit it ends in
 * becomes a row, and this telling moves under that commit's details.
 */
function Pending({ items }: { items: Item[] }) {
  return (
    <>
      {items.map((item) => {
        switch (item.is) {
          case "you":
            return (
              <Beat
                key={item.key}
                kind="you"
                begins
                title={
                  <Said who="you" quoted>
                    {item.text}
                  </Said>
                }
                at={item.at}
              />
            );
          case "doctor": {
            const lines = item.said.flatMap((said) => ("text" in said ? [said] : []));
            const asks = item.said.flatMap((said) => ("prompt" in said ? [said] : []));
            return (
              <Fragment key={item.key}>
                {lines.map((said) => (
                  <Beat key={said.key} title={<Said who="agent">{said.text}</Said>} at={item.at} />
                ))}
                {asks.length > 0 ? (
                  <PendingFold
                    title={
                      <Said who="agent">{`Asked the model ${some(asks.length, "thing", "things")}`}</Said>
                    }
                    at={item.at}
                  >
                    <div className={LINES}>
                      {asks.map((said) => (
                        <Answer key={said.key} said={said} />
                      ))}
                    </div>
                  </PendingFold>
                ) : null}
              </Fragment>
            );
          }
          case "note":
            return <Beat key={item.key} title={item.text} at={item.at} />;
          case "answered": {
            const line = lineOf(item, false);
            if (line === null) return null;
            if (item.why === null && item.said?.through === "agent") {
              return (
                <Fragment key={item.key}>
                  <Beat
                    kind="you"
                    title={
                      <Said who="you" quoted>
                        {item.said.words}
                      </Said>
                    }
                    at={item.at}
                  />
                  <Beat
                    title={
                      <Said who="agent">{`No to ${askedFor(item.action, item.pull === true)}. Nothing changed.`}</Said>
                    }
                  />
                </Fragment>
              );
            }
            return (
              <Beat
                key={item.key}
                kind={item.why === null ? "you" : "plain"}
                title={item.why === null ? <Said who="you">{line}</Said> : line}
                at={item.at}
              />
            );
          }
          default:
            return null;
        }
      })}
    </>
  );
}

/**
 * What a check found, in one line, for a commit kept after it: its first finding as written
 * down, and how many more. A finding names a test, never what a model gave to one that must
 * refuse.
 */
function foundWords(found: string[] | null): string {
  const first = found?.[0]?.trim();
  if (!first || !found) return "A check found something, and you committed it anyway.";
  return `${first.replace(/[.\s]*$/, ".")}${found.length > 1 ? ` And ${found.length - 1} more.` : ""} You committed it anyway.`;
}

/** A line of the work under way that opens, told as a commit's row is: the mark at its end. */
function PendingFold({
  title,
  at,
  children,
}: {
  title: ReactNode;
  at: number;
  children: ReactNode;
}) {
  return (
    <Moment>
      <Collapsible>
        <TimelineTitle className="block min-w-0">
          <CollapsibleTrigger className="group/fold flex h-12 w-full min-w-0 items-center gap-4 rounded-sm text-left transition-colors focus-visible:outline-2 focus-visible:outline-offset-3 focus-visible:outline-ring">
            <span className="flex min-w-0 flex-1 items-center">
              <span className="min-w-0 truncate font-medium text-foreground group-hover/fold:underline [&_q]:font-mono">
                {title}
              </span>
              <ChevronRight aria-hidden="true" className={cn(TURNS, "ml-2")} />
            </span>
            <TimelineTime
              className="w-24 flex-none text-right text-[0.8125rem] whitespace-nowrap text-muted-foreground tabular-nums"
              dateTime={new Date(at).toISOString()}
              title={whole(at)}
            >
              {clock(at)}
            </TimelineTime>
          </CollapsibleTrigger>
        </TimelineTitle>
        <CollapsibleContent
          className={cn(OPENS, "-mr-4 -ml-12 grid gap-4 border-t border-border py-4 pr-4 pl-12")}
        >
          {children}
        </CollapsibleContent>
      </Collapsible>
    </Moment>
  );
}

/** A line of the work under way, with whose it is said before it, in its own words. */
function Said({
  who,
  quoted,
  children,
}: {
  who: "you" | "agent";
  quoted?: boolean;
  children: ReactNode;
}) {
  return (
    <>
      <span className={WHO}>{who === "you" ? "You" : "Agent"} </span>
      {quoted ? <q>{children}</q> : children}
    </>
  );
}

/**
 * A commit's one sentence, as a code host shows a commit's message: its goal, as the person
 * approved it; where it has none, what it did, from its story or from the commit itself.
 */
function sentenceOf(commit: Commit, item: Kept | Undone | undefined, commits: Commit[]): ReactNode {
  // A revert says what it reverted: the commit's own message, after its hash.
  if (commit.kind === "undo") {
    return revertedWords(commits.find((each) => each.id === commit.undoes));
  }
  if (commit.goal.trim() !== "" && commit.kind !== "copy") {
    return (
      <>
        {commit.goal}
        {commit.refusesLess ? ", which refuses less" : ""}
      </>
    );
  }
  if (item?.is === "kept") return didLine(item);
  if (item?.is === "undone") return <RevertedLine item={item} />;
  if (commit.copyOf) {
    return (
      <>
        Began as a {GIT.branch} of <q>{short(commit.copyOf)}</q>
      </>
    );
  }
  return commit.goal.trim() !== "" ? <q>{commit.goal}</q> : kindWord(commit.kind as CommitKind);
}

/** One commit of the list: its row, and what it opens to. */
function CommitRow({
  model,
  commit,
  turn,
  open,
  onOpenChange,
}: {
  model: Listed["id"];
  commit: Commit;
  turn: Item[];
  open: boolean;
  onOpenChange: (open: boolean, details?: { source?: string }) => void;
}) {
  const commits = useContext(CommitsOfModel);
  const item = turn.find(
    (each): each is Kept | Undone =>
      (each.is === "kept" && each.commit === commit.id) ||
      (each.is === "undone" && each.hash !== null && each.hash === commit.hash),
  );
  const anyway = (checkedOf(parsed(commit.checked))?.findings.length ?? 0) > 0;
  const reverted = revertedBy(commits, commit.id);
  return (
    <CommitNode
      row
      hash={shortHash(commit.hash)}
      did={sentenceOf(commit, item, commits)}
      tags={commit.tags}
      at={commit.at}
      proof={statusOf(commit, anyway, reverted)}
      tone={toneOf(commit, anyway)}
      open={open}
      onOpenChange={onOpenChange}
    >
      {commit.kind === "copy" ? null : (
        <Opened model={model} commit={commit} item={item} turn={turn} reverted={reverted} />
      )}
    </CommitNode>
  );
}

/** How the person's yes came, in one sentence. */
function approvedWords(approved: {
  through: string | null;
  form: boolean;
  at: number | null;
  words: string | null;
}): ReactNode {
  const when = approved.at ? (
    <>
      ,{" "}
      <time dateTime={new Date(approved.at).toISOString()} title={whole(approved.at)}>
        {clock(approved.at)}
      </time>
    </>
  ) : null;
  if (approved.through === "agent" && approved.form) {
    return <>By you, in a form your agent's app showed you{when}.</>;
  }
  if (approved.through === "agent") {
    return (
      <>
        By you, in your agent
        {approved.words ? (
          <>
            : <q>{approved.words}</q>
          </>
        ) : null}
        {when}.
      </>
    );
  }
  if (approved.through === "window") return <>By you, in the window{when}.</>;
  return <>By you{when}.</>;
}

/**
 * A commit opened, as labelled rows: what you asked, what changed, before and after, how its
 * tests went, the yes, and whether it can be reverted; and one fold, "Details", for the rest. Read from the report's own view
 * of it (`reports.ofCommit`), so a commit is told one way wherever it is told; only while it
 * is open.
 */
function Opened({
  model,
  commit,
  item,
  turn,
  reverted,
}: {
  model: Listed["id"];
  commit: Commit;
  item: Kept | Undone | undefined;
  turn: Item[];
  reverted: string | null;
}) {
  const view = useQuery(api.reports.ofCommit, { model, commit: commit.id });
  const reports = useQuery(api.reports.mine, { model });
  const commits = useContext(CommitsOfModel);
  // Its room held while its record arrives, so the rows under it do not jump.
  if (view === undefined) {
    return <Skeleton className="block min-h-60 animate-none bg-transparent" aria-busy="true" />;
  }
  const you = turn.find((each) => each.is === "you");
  // What the person asked, in their words: as their turn tells it, or as the commit's record.
  const asked = you?.text ?? view?.approved.asked ?? null;
  const kept = item?.is === "kept" ? item : undefined;
  const tests = countOf(commit);
  const checked = checkedOf(parsed(commit.checked));
  const report = (reports ?? []).find((each) => each.hash === commit.hash && each.off === null);
  const parent = commits.find((each) => each.hash !== null && each.hash === commit.parentHash);
  const taught = kept?.taught;
  // A merge is said by what came in: it has no answer of its own before and after.
  const merged = kept?.method?.settings.kind === "merge" ? kept : undefined;
  return (
    <>
      <dl className="grid grid-cols-1 items-baseline gap-x-4 gap-y-3 md:grid-cols-[8.5rem_minmax(0,70ch)]">
        {asked ? (
          <>
            <dt className={NAME}>You asked</dt>
            <dd className={VALUE}>
              <q>{asked}</q>
            </dd>
          </>
        ) : null}
        <dt className={NAME}>What changed</dt>
        <dd className={VALUE}>
          {merged ? (
            <Measured item={merged} commit={commit} brief />
          ) : kept ? (
            didLine(kept)
          ) : (
            sentenceOf({ ...commit, goal: "" }, item, commits)
          )}
        </dd>
        {kept && !merged ? (
          <>
            <dt className={NAME}>Before and after</dt>
            <dd className={VALUE}>
              {view?.shown ? (
                <>
                  <Change
                    brief
                    asked={view.shown.asked}
                    from={{ says: view.shown.before, when: "before" }}
                    to={{ says: view.shown.after, when: "after" }}
                    tone={
                      view.shown.verdict === "passes"
                        ? "ok"
                        : view.shown.verdict
                          ? "warn"
                          : undefined
                    }
                  />
                  {view.shown.sentence ? (
                    <p className="mt-3 flex flex-wrap items-baseline gap-x-2 gap-y-1 text-[0.8125rem] text-muted-foreground">
                      <State
                        mark={
                          view.shown.verdict === "passes"
                            ? "ok"
                            : view.shown.verdict
                              ? "warn"
                              : null
                        }
                      >
                        {VERDICT[view.shown.verdict ?? "none"]}
                      </State>
                      <q>{view.shown.sentence}</q>
                      {view.shown.why ? <span>{view.shown.why}</span> : null}
                    </p>
                  ) : null}
                </>
              ) : (
                <BeforeAfter item={kept} commit={commit} />
              )}
            </dd>
          </>
        ) : null}
        <dt className={NAME}>Tests</dt>
        <dd className={VALUE}>
          {tests
            ? testsLine(tests)
            : commit.kind === "undo"
              ? "Nothing to test: a revert gives back what was."
              : "None written down."}
        </dd>
        {view?.approved.anyway ? (
          <>
            <dt className={NAME}>Found</dt>
            <dd className={VALUE}>{foundWords(view.approved.found)}</dd>
          </>
        ) : null}
        <dt className={NAME}>Approved</dt>
        <dd className={VALUE}>{view ? approvedWords(view.approved) : "By you."}</dd>
        <dt className={NAME}>Revert</dt>
        <dd className={VALUE}>
          {reverted
            ? `Reverted in ${reverted}.`
            : commit.canUndo
              ? "Can be reverted. To undo this change, ask your agent to put it back. Undoing is free."
              : "Cannot be reverted now: a later commit changed what it changed."}
        </dd>
      </dl>
      <Collapsible>
        <CollapsibleTrigger className="group/fold inline-flex items-center gap-2 self-start rounded-md text-[0.8125rem] font-medium text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-2 focus-visible:outline-offset-3 focus-visible:outline-ring">
          <ChevronRight aria-hidden="true" className={TURNS} />
          Details
        </CollapsibleTrigger>
        <CollapsibleContent className={cn(OPENS, INSIDE)}>
          <dl className={PAIR}>
            <dt className={PAIR_NAME}>Commit</dt>
            <dd className={cn(PAIR_VALUE, FULL_HASH)}>
              {commit.hash ?? "Made before commits were hashed."}
            </dd>
            <dt className={PAIR_NAME}>Parent</dt>
            <dd className={cn(PAIR_VALUE, FULL_HASH)}>
              {commit.parentHash ??
                (parent ? "written before hashes" : "the model as it was cloned from the Hub")}
            </dd>
            {view?.commit.data ? (
              <>
                <dt className={PAIR_NAME}>Trained on</dt>
                <dd className={PAIR_VALUE}>
                  <q>{view.commit.data.repo}</q>
                  {view.commit.recipe ? (
                    <>
                      , by its recipe{" "}
                      <span className={FULL_HASH}>{view.commit.recipe.slice(0, 12)}</span>
                    </>
                  ) : null}
                </dd>
              </>
            ) : null}
            {taught && taught.aim !== "forget" ? (
              <>
                <dt className={PAIR_NAME}>Learned</dt>
                <dd className={PAIR_VALUE}>{learnedWords(taught.before, taught.after)}</dd>
              </>
            ) : null}
            {kept ? (
              <>
                <dt className={PAIR_NAME}>Where</dt>
                <dd className={PAIR_VALUE}>
                  <GaugeLine
                    words
                    kind={commit.kind}
                    tensors={commit.tensors}
                    method={kept.method}
                  />
                </dd>
              </>
            ) : null}
            {commit.spend ? (
              <>
                <dt className={PAIR_NAME}>Spent</dt>
                <dd className={PAIR_VALUE}>
                  {dollarsOf(commit.spend.spent)} of a cap of {dollarsOf(commit.spend.cap)}
                </dd>
              </>
            ) : null}
            {report ? (
              <>
                <dt className={PAIR_NAME}>Report</dt>
                <dd className={PAIR_VALUE}>
                  <Goes
                    className="font-medium text-info underline-offset-4 hover:underline"
                    href={`/report/${report.id}`}
                  >
                    Open the change report
                  </Goes>
                </dd>
              </>
            ) : null}
          </dl>
          {/* What its tests found is read here only where something is to be read: the counts
            stand above. What a test that must refuse gave stays out of an agent's sight. */}
          {checked && tests && tests.passed < tests.asked ? (
            <CheckedRows commit={commit} checked={checked} />
          ) : null}
          {turn.length > 0 ? <HowItWent turn={ownPart(turn, commit)} /> : null}
        </CollapsibleContent>
      </Collapsible>
    </>
  );
}

/** How well a training learned, in plain words first, its two numbers after. */
function learnedWords(before: number, after: number): ReactNode {
  const share = fitsBetter(before, after);
  const much = Math.abs(share) < 0.02 ? "a little" : Math.abs(share) < 0.15 ? "" : "much";
  return (
    <>
      Fits its data {much ? `${much} ` : ""}
      {share >= 0 ? "better" : "worse"}
      <small className="text-[0.8125rem] text-muted-foreground">
        {" "}
        (error on rows held back, {before.toFixed(2)} to {after.toFixed(2)})
      </small>
    </>
  );
}

/**
 * Before and after, as behaviour: what the model gave before and gives now to the change's
 * own question (the first row held back), or for a kind that is measured, its measure.
 */
function BeforeAfter({ item, commit }: { item: Kept; commit: Commit }) {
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
  const picture = item.taught?.pictures?.[0];
  if (picture) {
    return (
      <div className="grid grid-cols-[7rem_7rem_minmax(0,1fr)] items-center gap-x-6 gap-y-3 wrap-anywhere">
        <span className="text-center text-[0.8125rem] text-muted-foreground">before</span>
        <span className="text-center text-[0.8125rem] text-muted-foreground">after</span>
        <span />
        <Pictured address={picture.before} sound={picture.audio !== undefined} />
        <Pictured address={picture.after} sound={picture.audio !== undefined} />
        <p className="mb-1 wrap-anywhere text-sm text-muted-foreground">
          <q>{picture.caption}</q>
        </p>
      </div>
    );
  }
  const first = item.taught?.answers?.[0];
  if (first) {
    return (
      <Change
        brief
        asked={first.prompt}
        from={{ says: first.before, when: "before" }}
        to={{ says: first.after, when: "after" }}
      />
    );
  }
  if (item.method || item.taught?.aim === "forget") {
    return <Measured item={item} commit={commit} brief />;
  }
  return <>Nothing to set side by side: the records hold no answer before and after.</>;
}

/**
 * The part of a request that ended in this commit: from just after the commit before it in
 * the same request, to this one.
 */
function ownPart(turn: Item[], commit: Commit): Item[] {
  const ends = (each: Item) =>
    (each.is === "kept" && each.commit === commit.id) ||
    (each.is === "undone" && each.hash !== null && each.hash === commit.hash);
  const at = turn.findIndex(ends);
  if (at < 0) return turn;
  const before = turn
    .slice(0, at)
    .findLastIndex((each) => each.is === "kept" || each.is === "undone");
  return turn.slice(before + 1, at + 1);
}

/** One line of how a change went: "You" or "Agent" before it, in the page's words. */
function Line({ who, children }: { who?: "you" | "agent"; children: ReactNode }) {
  return (
    <p className="relative flex items-start gap-3 text-muted-foreground [&>span]:min-w-0 [&>span]:wrap-anywhere">
      <Circle
        aria-hidden="true"
        className={cn(
          "mt-2 size-2 flex-none text-muted-foreground",
          who === "you" && "fill-current",
        )}
      />
      <span>
        {who ? <span className={WHO}>{who === "you" ? "You" : "Agent"} </span> : null}
        {children}
      </span>
    </p>
  );
}

/** How a change went, told as a chat: the request, the agent's steps, the question, the answer. */
function HowItWent({ turn }: { turn: Item[] }) {
  return (
    <div className={LINES}>
      <p className={PAIR_NAME}>How it went</p>
      {turn.map((item) => {
        switch (item.is) {
          case "you":
            return (
              <Line key={item.key} who="you">
                <q>{item.text}</q>
              </Line>
            );
          case "doctor":
            return item.said.flatMap((said) =>
              "text" in said
                ? [
                    <Line key={said.key} who="agent">
                      {said.text}
                    </Line>,
                  ]
                : [],
            );
          case "kept":
          case "undone":
            return item.said?.through === "agent" ? (
              <Line key={item.key} who="you">
                <q>{item.said.words}</q>
              </Line>
            ) : null;
          default: {
            const line = lineOf(item, false);
            return line === null ? null : <Line key={item.key}>{line}</Line>;
          }
        }
      })}
    </div>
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
        <FoldWords>{mergeWords(came.length, short(called))}</FoldWords>
        <CollapsibleContent className={cn(OPENS, "mt-4 grid gap-4 border-t border-border pt-4")}>
          <div className={LINES}>
            <p>{partsWords(tensors.length, combined.length)}</p>
            {came.map((each) => (
              <p key={`${each.commit}`}>
                {shortHash(each.hash) ? `Commit ${shortHash(each.hash)} · ` : ""}
                {each.kind === "copy" ? "branch" : kindWord(each.kind as CommitKind)}:{" "}
                <q>{each.goal}</q>
              </p>
            ))}
          </div>
        </CollapsibleContent>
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
          Brought in {some(tensors.length, "part", "parts")} of <q>{repo}</q> whole, in{" "}
          {some(layers, "layer", "layers")}. {toldLine(told)}
        </FoldWords>
        <CollapsibleContent className={cn(OPENS, "mt-4 grid gap-4 border-t border-border pt-4")}>
          <div className={LINES}>
            {(told ?? []).map((each) => (
              <p key={each.hash}>
                Commit {shortHash(each.hash)} · {kindWord(each.kind as CommitKind)}, by{" "}
                {each.whose ?? "someone the log does not name"}
                {each.checks ? "" : ": its hash does not check"}
              </p>
            ))}
          </div>
        </CollapsibleContent>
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
        <div className={LINES}>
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

/** The commit that reverted another since, by its short hash, where one did. */
function revertedBy(commits: Commit[] | undefined, commit: string): string | null {
  const by = (commits ?? []).find((each) => each.undoes === commit);
  return by ? (shortHash(by.hash) ?? "a later commit") : null;
}

/**
 * Where the chain begins: the model as it was cloned from the Hub, by its revision, and said
 * so once, since every commit's hash chains back to it. Text from the Hub is quoted.
 */
function Cloned({ listed, revision }: { listed: Listed; revision: string | undefined }) {
  // What it was cloned from, its size and license, stand in the page's About: said once.
  const access = fromOf(listed.access);
  return (
    <Beat
      title={
        <>
          Cloned from Hugging Face{revision ? ` at ${shortHash(revision)}` : ""}.
          {access ? ` ${access}` : ""} Every change since is written down from here, each linked to
          the one before.
        </>
      }
    />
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
    return <span className={cn(SQUARE, WITHHELD)}>Withheld by the model's safety filter</span>;
  }
  if (sound) return <span className={cn(SQUARE, WITHHELD)}>A sound, kept as it is</span>;
  // biome-ignore lint/performance/noImgElement: a small JPEG of the records' own, shown as it is kept; no optimizer stands between
  return <img className={cn(SQUARE, "block object-cover")} src={address} alt="" />;
}

/** How a change on the table is tested, in one line of words. Nothing where it has none. */
export function Tested({ record }: { record: object | null | undefined }) {
  const tests = countOf(record);
  return tests ? <TestsWords count={tests} /> : null;
}

/**
 * One commit as Home tells it, the latest across the person's models: the same row as its
 * model's commit list has, leading to that commit opened on its model's page.
 */
export function LatestCommit({ listed, commit: id }: { listed: Listed; commit: string }) {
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
  const reverted = revertedBy(commits, commit.id);
  return (
    <InHistory.Provider value>
      <Bare.Provider value>
        <CommitsOfModel.Provider value={commits}>
          <Timeline className="grid min-w-0 grid-cols-1" aria-label="The latest change">
            <CommitNode
              row
              hash={shortHash(commit.hash)}
              did={
                commit.hash ? (
                  <Goes
                    className="text-foreground hover:underline"
                    href={`/models/${model}/commits/${commit.hash}`}
                  >
                    {sentenceOf(commit, item, commits)}
                  </Goes>
                ) : (
                  sentenceOf(commit, item, commits)
                )
              }
              tags={commit.tags}
              proof={statusOf(commit, anyway, reverted)}
              tone={toneOf(commit, anyway)}
            />
          </Timeline>
        </CommitsOfModel.Provider>
      </Bare.Provider>
    </InHistory.Provider>
  );
}
