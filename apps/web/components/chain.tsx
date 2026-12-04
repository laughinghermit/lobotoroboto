"use client";

// The history as a visible hash chain (the owner's north, 2026-11-30: change control for AI
// models). Every kept commit is a node on the history's thread: its short hash in full ink,
// what it did, and under it one line of proof, as a CI's status line is: how its tests went,
// the person's yes, what it spent, whether it can be reverted. The marks carry the meaning:
// green ✓ as it should be, amber ! what a check found, blue ● waits for the person, ↺ it can
// be taken back. The same line says a model's proof at the head of its page, and a commit's
// on its change report.

import { Collapsible, CollapsiblePanel, CollapsibleTrigger } from "@ui-sdk/react/collapsible";
import { TimelineDescription, TimelineTime, TimelineTitle } from "@ui-sdk/react/timeline";
import { type ReactNode, useContext, useId } from "react";
import { clock, whole } from "../lib/words";
import { InHistory, Moment } from "./history";
import { Back, Bang, Check, Chevron } from "./icons";
import * as L from "./looks";

/** One item of proof: its mark, and a few words that say it. */
export type Proof = { mark: "ok" | "warn" | "waits" | "back" | null; words: string };

/** The mark of an item: drawn, since the face has no ✓ and no ↺; a screen reader has the words. */
function Mark({ mark }: { mark: NonNullable<Proof["mark"]> }) {
  if (mark === "waits") return <i className={L.proofDot} aria-hidden="true" />;
  const Drawn = mark === "ok" ? Check : mark === "warn" ? Bang : Back;
  return <Drawn className={L.proofMark[mark]} />;
}

/** The pill each mark of proof stands in. */
const PILL_OF = { ok: "ok", warn: "warn", waits: "tap", back: "plain", none: "plain" } as const;

/** A model's state in the list, as the same marks say it; a ring while work runs on it. */
export function StateMark({ mark }: { mark: "ok" | "warn" | "waits" | "runs" | null }) {
  return (
    <span className={L.listMark} aria-hidden="true">
      {mark === "runs" ? <i className={L.proofRing} /> : mark ? <Mark mark={mark} /> : null}
    </span>
  );
}

/** One line of proof: its items set apart by room, never by dots. Nothing where it has none. */
export function ProofLine({ items, small }: { items: Proof[]; small?: boolean }) {
  if (items.length === 0) return null;
  return (
    <p className={small ? L.proofSmall : L.proof}>
      {items.map((each) => (
        <span key={each.words} className={L.proofItem}>
          {each.mark ? <Mark mark={each.mark} /> : null}
          {each.words}
        </span>
      ))}
    </p>
  );
}

/**
 * One kept commit, as a node on the thread: its short hash, what it did and when, its line
 * of proof, and what more there is to it. `folded`: what more there is opens under its line,
 * as an earlier change is told briefly; otherwise it stands under the proof, as the change of
 * now is told in full.
 */
export function CommitNode({
  hash,
  did,
  at,
  proof,
  folded,
  tone,
  row,
  open,
  onOpenChange,
  tags,
  children,
}: {
  hash: string | null;
  did: ReactNode;
  at?: number | undefined;
  proof: Proof[];
  folded?: boolean;
  /**
   * How its square is drawn: green where its tests pass, amber where a check found
   * something, in the ink where it has no tests (a revert, a branch's start). Taken from its
   * proof where it is not given.
   */
  tone?: "ok" | "warn";
  /**
   * One row of a repository's commit list: its proof (one status) stands on the same line as
   * what it did, before its time, and nothing stands under it until it is opened.
   */
  row?: boolean;
  /** Whether it stands open: the commit an address names. */
  open?: boolean;
  onOpenChange?: (open: boolean, details?: { source?: string }) => void;
  /** The names given to it, as git's tags: a small word after what it did. */
  tags?: string[];
  children?: ReactNode;
}) {
  const drawn =
    tone ??
    (proof.some((each) => each.mark === "warn")
      ? "warn"
      : proof.some((each) => each.mark === "ok" && /tests? pass/.test(each.words))
        ? "ok"
        : undefined);
  const when =
    at === undefined ? null : (
      <TimelineTime className={L.when} dateTime={new Date(at).toISOString()} title={whole(at)}>
        {clock(at)}
      </TimelineTime>
    );
  // The hash and what it did are two words to whoever reads the text (a screen reader, an
  // agent in the browser), though room alone parts them on the screen.
  const line = (
    <>
      {hash ? <span className={L.hash}>{hash}</span> : null}
      {hash ? <span className="sr-only"> </span> : null}
      <span className={L.did}>{did}</span>
      {(tags ?? []).map((tag) => (
        <span key={tag} className={L.tag}>
          <span className="sr-only">, tagged </span>
          {tag}
        </span>
      ))}
    </>
  );
  // How its tests went is the event's description, where it stands in a history: read with it.
  const inside = useContext(InHistory);
  const named = useId();
  const told = inside ? (
    <TimelineDescription render={<div />}>
      <ProofLine items={proof} />
    </TimelineDescription>
  ) : (
    <ProofLine items={proof} />
  );
  if (row) {
    // One line, every row the same height: the sentence ends in an ellipsis where it is
    // longer than the room, and is read whole by a screen reader and an agent.
    const rowLine = (
      <>
        {hash ? <span className={L.rowHash}>{hash}</span> : null}
        {hash ? <span className="sr-only"> </span> : null}
        <span className={`${L.did} ${L.rowDid}`}>{did}</span>
        {(tags ?? []).map((tag) => (
          <span key={tag} className={L.rowTag}>
            <span className="sr-only">, tagged </span>
            {tag}
          </span>
        ))}
      </>
    );
    // A repository's row: the whole line is what opens it (one target, its full width): what
    // it did, its status and its time; opened, what more there is stands under it.
    // Each status a pill in its colour's meaning: green as it should be, amber found,
    // blue waits for the person, grey a plain state (reverted, as it was).
    const status = (
      <span className={L.rowStatus}>
        {proof.map((each) => (
          <span key={each.words} className={L.pill[PILL_OF[each.mark ?? "none"]]}>
            {each.mark ? <Mark mark={each.mark} /> : null}
            {each.words}
          </span>
        ))}
      </span>
    );
    const time =
      at === undefined ? null : (
        <TimelineTime className={L.whenRow} dateTime={new Date(at).toISOString()} title={whole(at)}>
          {clock(at)}
        </TimelineTime>
      );
    return (
      <Moment kind="commit" tone={drawn}>
        {children ? (
          // The row's fold is named by its hash and sentence alone, so that what reads it (the
          // bridge's snapshot among them) has a short name for it, without its status and time.
          <Collapsible open={open} onOpenChange={onOpenChange} role="group" aria-labelledby={named}>
            <TimelineTitle className={L.rowTitle}>
              <CollapsibleTrigger className={L.rowTrigger}>
                <span id={named} className={L.rowSentence}>
                  {rowLine}
                  <Chevron className={L.turnsAfter} />
                </span>
                {status}
                {time}
              </CollapsibleTrigger>
            </TimelineTitle>
            <CollapsiblePanel className={`${L.opens} ${L.rowOpen}`}>{children}</CollapsiblePanel>
          </Collapsible>
        ) : (
          <TimelineTitle className={L.rowTitle}>
            <span className={L.rowLine}>
              <span className={L.rowSentence}>{rowLine}</span>
              {status}
              {time}
            </span>
          </TimelineTitle>
        )}
      </Moment>
    );
  }
  return (
    <Moment kind="commit" who="agent" tone={drawn}>
      {folded && children ? (
        <Collapsible>
          <div className={L.entry}>
            <TimelineTitle className={L.nodeTitle}>
              <CollapsibleTrigger className={L.nodeFold}>
                {line}
                <Chevron className={L.turnsAfter} />
              </CollapsibleTrigger>
            </TimelineTitle>
            {when}
          </div>
          <div className={L.nodeBody}>
            {told}
            <CollapsiblePanel className={`${L.opens} ${L.inside}`}>{children}</CollapsiblePanel>
          </div>
        </Collapsible>
      ) : (
        <>
          <div className={L.entry}>
            <TimelineTitle className={L.nodeTitle}>{line}</TimelineTitle>
            {when}
          </div>
          <div className={L.nodeBody}>
            {told}
            {children ? <div className={L.nodeMore}>{children}</div> : null}
          </div>
        </>
      )}
    </Moment>
  );
}
