"use client";

// The history as a visible hash chain (the owner's north, 2026-11-30: change control for AI
// models). Every kept commit is a node of the history: its short hash in the mono, what it
// did, and one line of proof, as a CI's status line is: how its tests went, the person's yes,
// what it spent, whether it can be reverted. The marks carry the meaning: green ✓ as it should
// be, amber ! what a check found, blue ● waits for the person, ↺ it can be taken back. The same
// line says a model's proof at the head of its page, and a commit's on its change report.

import { TimelineDescription, TimelineTime, TimelineTitle } from "@ui-sdk/react/timeline";
import { cn } from "cn";
import { Check, ChevronRight, Circle, CircleAlert, RotateCcw } from "lucide-react";
import { type ReactNode, useContext, useId } from "react";
import { Badge } from "@/components/ui/badge";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { clock, whole } from "../lib/words";
import { INSIDE, InHistory, Moment, OPENS, TURNS, WHEN } from "./history";

/** One item of proof: its mark, and a few words that say it. */
export type Proof = { mark: "ok" | "warn" | "waits" | "back" | null; words: string };

/** The mark of an item, an icon beside its words; a screen reader has the words. */
function Mark({ mark }: { mark: NonNullable<Proof["mark"]> }) {
  if (mark === "waits") {
    return <Circle aria-hidden="true" className="size-2 fill-current text-info" />;
  }
  if (mark === "ok") return <Check aria-hidden="true" className="size-3.5 text-success" />;
  if (mark === "warn") return <CircleAlert aria-hidden="true" className="size-3.5 text-warning" />;
  return <RotateCcw aria-hidden="true" className="size-3.5 text-muted-foreground" />;
}

/** The ground and ink of a state's pill, by its mark: one meaning a colour. */
const PILL: Record<NonNullable<Proof["mark"]> | "none", string> = {
  ok: "bg-success-muted text-success",
  warn: "bg-warning-muted text-warning",
  waits: "bg-info-muted text-info",
  back: "bg-muted text-muted-foreground",
  none: "bg-muted text-muted-foreground",
};

/** A state, as a small round pill with its word: green, amber, blue, or plain. */
export function State({ mark, children }: { mark: Proof["mark"]; children: ReactNode }) {
  return (
    <Badge
      variant="secondary"
      className={cn("h-6 px-2 text-[0.8125rem] tabular-nums", PILL[mark ?? "none"])}
    >
      {children}
    </Badge>
  );
}

/** A model's state in the list, as the same marks say it; a ring while work runs on it. */
export function StateMark({ mark }: { mark: "ok" | "warn" | "waits" | "runs" | null }) {
  return (
    <span className="grid h-6 w-4 flex-none place-items-center" aria-hidden="true">
      {mark === "runs" ? (
        <Circle className="size-2 text-muted-foreground motion-safe:animate-pulse" />
      ) : mark ? (
        <Mark mark={mark} />
      ) : null}
    </span>
  );
}

/** One line of proof: its items set apart by room, never by dots. Nothing where it has none. */
export function ProofLine({ items, small }: { items: Proof[]; small?: boolean }) {
  if (items.length === 0) return null;
  return (
    <p
      className={cn(
        "flex flex-wrap items-center gap-x-6 gap-y-1 text-muted-foreground tabular-nums",
        small ? "text-[0.8125rem]" : "text-sm",
      )}
    >
      {items.map((each) => (
        <span key={each.words} className="inline-flex items-center gap-1 whitespace-nowrap">
          {each.mark ? <Mark mark={each.mark} /> : null}
          {each.words}
        </span>
      ))}
    </p>
  );
}

/** The short hash: seven letters of the mono's even widths. */
const HASH = "mr-3 font-mono font-medium text-foreground tabular-nums";
/** A tag given to a commit: a small word in the mono after what it did. */
const TAG = "ml-3 font-mono text-[0.8125rem] text-muted-foreground";

/**
 * One kept commit, as a node of the history: its short hash, what it did and when, its line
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
  const time = (className: string) =>
    at === undefined ? null : (
      <TimelineTime className={className} dateTime={new Date(at).toISOString()} title={whole(at)}>
        {clock(at)}
      </TimelineTime>
    );
  // The hash and what it did are two words to whoever reads the text (a screen reader, an
  // agent in the browser), though room alone parts them on the screen.
  const words = (didClass: string) => (
    <>
      {hash ? <span className={HASH}>{hash}</span> : null}
      {hash ? <span className="sr-only"> </span> : null}
      <span className={didClass}>{did}</span>
      {(tags ?? []).map((tag) => (
        <span key={tag} className={TAG}>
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
    const sentence = words(
      "min-w-0 truncate font-medium text-foreground group-hover/fold:underline [&_q]:font-mono",
    );
    // Each status a small pill in its colour's meaning: green as it should be, amber found,
    // blue waits for the person, grey a plain state (reverted, as it was).
    const status = (
      <span className="flex min-w-40 flex-none items-center gap-2">
        {proof.map((each) => (
          <State key={each.words} mark={each.mark}>
            {each.mark ? <Mark mark={each.mark} /> : null}
            {each.words}
          </State>
        ))}
      </span>
    );
    const rowTime = time(
      "w-24 flex-none text-right text-[0.8125rem] whitespace-nowrap text-muted-foreground tabular-nums",
    );
    return (
      <Moment kind="commit" tone={drawn}>
        {children ? (
          // The row's fold is named by its hash and sentence alone, so that what reads it (the
          // bridge's snapshot among them) has a short name for it, without its status and time.
          <Collapsible open={open} onOpenChange={onOpenChange} role="group" aria-labelledby={named}>
            <TimelineTitle className="block min-w-0">
              <CollapsibleTrigger className="group/fold flex h-12 w-full min-w-0 items-center gap-4 rounded-sm text-left transition-colors focus-visible:outline-2 focus-visible:outline-offset-3 focus-visible:outline-ring">
                <span id={named} className="flex min-w-0 flex-1 items-center">
                  {sentence}
                  <ChevronRight aria-hidden="true" className={cn(TURNS, "ml-2")} />
                </span>
                {status}
                {rowTime}
              </CollapsibleTrigger>
            </TimelineTitle>
            <CollapsibleContent
              className={cn(
                OPENS,
                "-mr-4 -ml-12 grid gap-4 border-t border-border py-4 pr-4 pl-12",
              )}
            >
              {children}
            </CollapsibleContent>
          </Collapsible>
        ) : (
          <TimelineTitle className="block min-w-0">
            <span className="flex h-12 w-full min-w-0 items-center gap-4 text-left">
              <span className="flex min-w-0 flex-1 items-center">{sentence}</span>
              {status}
              {rowTime}
            </span>
          </TimelineTitle>
        )}
      </Moment>
    );
  }
  const line = words("text-foreground [&_q]:font-mono");
  const when = time(WHEN);
  return (
    <Moment kind="commit" who="agent" tone={drawn}>
      {folded && children ? (
        <Collapsible>
          <div className="flex min-w-0 items-baseline gap-4">
            <TimelineTitle className="min-w-0 flex-1 wrap-anywhere">
              <CollapsibleTrigger className="group/fold block w-full rounded-sm text-left">
                {line}
                <ChevronRight aria-hidden="true" className={cn(TURNS, "ml-2 inline")} />
              </CollapsibleTrigger>
            </TimelineTitle>
            {when}
          </div>
          <div className="grid gap-3 pt-1">
            {told}
            <CollapsibleContent className={cn(OPENS, INSIDE)}>{children}</CollapsibleContent>
          </div>
        </Collapsible>
      ) : (
        <>
          <div className="flex min-w-0 items-baseline gap-4">
            <TimelineTitle className="min-w-0 flex-1 wrap-anywhere">{line}</TimelineTitle>
            {when}
          </div>
          <div className="grid gap-3 pt-1">
            {told}
            {children ? <div className="grid gap-4">{children}</div> : null}
          </div>
        </>
      )}
    </Moment>
  );
}
