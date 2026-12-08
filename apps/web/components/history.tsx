"use client";

// The parts a model's history is made of: one event of the UI SDK's timeline. The page's
// matters (a question, work that runs, what a check found, the end of a change) are told
// as events where they stand in the history, and as they were everywhere else: the
// same markup serves both, so that a matter is drawn once.
//
// An event is a mark and a title: one short line, ruled from the next as a repository's list
// is. What more there is to it stands under that line and is shut until a person opens it,
// except the matter that stands now, which is told in full. The UI SDK brings the timeline and
// no look; shadcn's collapsible opens what is shut, and lucide's icons are the marks.

import {
  TimelineConnector,
  TimelineItem,
  TimelineMarker,
  TimelineTime,
  TimelineTitle,
} from "@ui-sdk/react/timeline";
import { cn } from "cn";
import { Check, ChevronRight, Circle, SquareDot } from "lucide-react";
import { createContext, type ReactNode, useContext } from "react";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { clock, whole } from "../lib/words";

/** Whether what is drawn stands in a model's history: then it is an event of its timeline. */
export const InHistory = createContext(false);
/** Whether a line is the live matter at the head of the commit list: what waits and what runs. */
export const Live = createContext(false);
/**
 * Whether a history stands bare, beside other parts (Home's latest change): no rules between
 * its lines, its mark at the line's left edge.
 */
export const Bare = createContext(false);

/**
 * What an event is, and so what its mark says. A filled dot: the person's own words. A small
 * ring: the agent did it, or it happened. Blue: it waits for the person. Green with a check: a
 * change that is as it should be. Amber: a check found something. A ring that breathes: work
 * that runs. A small rounded square: a kept commit, a node of the chain.
 */
export type Kind = "plain" | "you" | "waits" | "ok" | "found" | "runs" | "commit";

/**
 * Whom a line is from: the person ("You": what they asked, their yes or no in their words) or
 * their agent ("Agent": what it did, asked and found, and what came of it). A line that is
 * neither's (the model being fetched, where a branch began, a GPU's line, a failure of the
 * service) has none.
 */
export type Who = "you" | "agent";

const WORD: Record<Who, string> = { you: "You", agent: "Agent" };

/** What opens in place grows to its height and shuts the same way, by the UI SDK's measure. */
export const OPENS =
  "h-(--collapsible-panel-height) overflow-hidden transition-[height] duration-200 ease-[cubic-bezier(0.2,0,0,1)] data-starting-style:h-0 data-ending-style:h-0 motion-reduce:transition-none";
/** What opens under a line of a history: set in by a hairline at its left. */
export const INSIDE = "relative mt-2 grid max-w-prose gap-2 border-l border-border pl-4";
/** A time at a line's far end: the label's size, in the secondary ink, its figures even. */
export const WHEN =
  "ml-auto flex-none text-[0.8125rem]/[1.125rem] whitespace-nowrap text-muted-foreground tabular-nums";
/** The mark that turns, beside a fold's words, while what it opens is open. */
export const TURNS =
  "size-3.5 flex-none text-muted-foreground transition-transform duration-200 group-aria-expanded/fold:rotate-90 motion-reduce:transition-none";

/**
 * The word of whom a line is from. The commit list says it in the line's own words where it
 * matters, so the word stands out of sight here, as it did; it keeps the line's attribute.
 */
export function By({ who }: { who: Who }) {
  return <span className="hidden">{WORD[who]}</span>;
}

/** The mark of an event, by its kind: a lucide icon, one size, hidden from a screen reader. */
function MarkOf({ kind, tone }: { kind: Kind; tone?: "ok" | "warn" | undefined }) {
  switch (kind) {
    case "ok":
      return <Check aria-hidden="true" className="size-4 text-success" />;
    case "commit":
      return (
        <SquareDot
          aria-hidden="true"
          className={cn(
            "size-5",
            tone === "ok" ? "text-success" : tone === "warn" ? "text-warning" : "text-foreground",
          )}
        />
      );
    case "you":
      return <Circle aria-hidden="true" className="size-2.5 fill-current text-muted-foreground" />;
    case "waits":
      return (
        <Circle
          aria-hidden="true"
          className="size-2.5 fill-current text-info motion-safe:animate-pulse"
        />
      );
    case "found":
      return <Circle aria-hidden="true" className="size-2.5 fill-current text-warning" />;
    case "runs":
      return (
        <Circle
          aria-hidden="true"
          className="size-2.5 text-muted-foreground motion-safe:animate-pulse"
        />
      );
    default:
      return <Circle aria-hidden="true" className="size-2.5 text-muted-foreground" />;
  }
}

/**
 * One event of the history, or, where the page is not a history, only what it holds. What
 * waits and what runs is the current event: the keyboard lands on it first.
 */
export function Moment({
  kind = "plain",
  value,
  begins,
  who,
  tone,
  children,
}: {
  kind?: Kind;
  /** A commit's square: green where its tests pass, amber where a check found something. */
  tone?: "ok" | "warn" | undefined;
  /** Whom the line is from. None where it is neither's. */
  who?: Who;
  /** Names the event for the timeline's own keys. */
  value?: string;
  /** Whether it begins a request: a little more room stands over it. */
  begins?: boolean;
  children: ReactNode;
}) {
  const inside = useContext(InHistory);
  const live = useContext(Live);
  const bare = useContext(Bare);
  if (!inside) return <>{children}</>;
  return (
    <TimelineItem
      value={value}
      data-who={who}
      data-kind={kind}
      data-live={live ? "" : undefined}
      className={cn(
        "group/moment relative rounded-sm focus-visible:outline-2 focus-visible:outline-offset-3 focus-visible:outline-ring",
        bare
          ? "pl-8"
          : "flex min-h-12 flex-col justify-center border-b border-border pr-4 pl-12 transition-colors last:border-b-0 hover:bg-muted/50",
        !bare &&
          live &&
          "justify-start bg-muted pt-3 pb-4 hover:bg-muted [&:has(+[data-live])]:border-b-0 [&:has(+[data-live])]:pb-0 [[data-live]+&_time]:hidden",
        begins && "mt-4 first:mt-0",
      )}
      // Only what waits for the person is the history's current step (the timeline's own
      // `aria-current="step"`, where Tab lands first): one question waits at a time. Work that
      // runs is told, not asked.
      status={kind === "waits" ? "current" : "complete"}
    >
      {who ? <By who={who} /> : null}
      <TimelineMarker
        data-kind={kind}
        data-tone={tone}
        className={cn("absolute top-3 grid size-6 place-items-center", bare ? "left-0" : "left-4")}
      >
        <MarkOf kind={kind} tone={tone} />
      </TimelineMarker>
      <TimelineConnector className="hidden" />
      {children}
    </TimelineItem>
  );
}

/**
 * The words that open something in place, with a small mark that turns when it is open.
 * They are the trigger of shadcn's collapsible: what they open is its content, in the same
 * part of the page, and the part that holds both is its root. Nothing is put on top of the
 * window.
 */
export function FoldWords({
  children,
  warn,
  good,
  apart,
}: {
  children: ReactNode;
  /** Amber: what it says is what a check found. */
  warn?: boolean;
  /** Green: what it says is as it should be. */
  good?: boolean;
  /** Whether it stands at the far end of a sheet's line, as "Details" does. */
  apart?: boolean;
}) {
  // Where it stands in a history it keeps the line's own ink and weight.
  const inHistory = useContext(InHistory);
  const whole = inHistory && !apart;
  return (
    <CollapsibleTrigger
      className={cn(
        "group/fold items-center gap-2 rounded-md text-left transition-colors hover:text-foreground focus-visible:outline-2 focus-visible:outline-offset-3 focus-visible:outline-ring",
        whole ? "flex w-full" : "inline-flex min-h-8 self-start font-medium",
        warn
          ? "text-warning hover:text-warning"
          : good
            ? "text-success hover:text-success"
            : whole
              ? "text-inherit"
              : "text-muted-foreground",
        apart && "text-sm",
      )}
    >
      <ChevronRight aria-hidden="true" className={TURNS} />
      <span className="min-w-0">{children}</span>
    </CollapsibleTrigger>
  );
}

/** A time, as a timeline's own: said relatively, its whole date where the pointer rests. */
function When({ at, className }: { at: number; className?: string }) {
  return (
    <TimelineTime
      className={cn(WHEN, className)}
      dateTime={new Date(at).toISOString()}
      title={whole(at)}
    >
      {clock(at)}
    </TimelineTime>
  );
}

/** An event's line: its title, and when it was at the far end. */
const ENTRY = "flex min-w-0 items-baseline gap-4";
/** The title of an event's line: the agent's in the secondary ink, the person's in the ink. */
const ENTRY_TITLE =
  "min-w-0 flex-1 wrap-anywhere text-muted-foreground group-data-[kind=ok]/moment:text-foreground group-data-[kind=you]/moment:font-medium group-data-[kind=you]/moment:text-foreground";

/**
 * One thing that was done or said, as an event: its mark, one line as its title, when it
 * was at the line's far end, and what more there is to it shut under the line. The line
 * itself opens it.
 */
export function Beat({
  kind = "plain",
  begins,
  who,
  title,
  quoted,
  at,
  children,
}: {
  kind?: Kind;
  begins?: boolean;
  /** Whom it is from: none where it is neither's. */
  who?: Who;
  title: ReactNode;
  /** Whether the title is somebody's words passed on: it stands in quotation marks. */
  quoted?: boolean;
  at?: number;
  children?: ReactNode;
}) {
  const when = at === undefined ? null : <When at={at} />;
  return (
    <Moment kind={kind} begins={begins} who={who}>
      {children ? (
        <Collapsible>
          <div className={ENTRY}>
            <TimelineTitle className={ENTRY_TITLE}>
              <FoldWords>{title}</FoldWords>
            </TimelineTitle>
            {when}
          </div>
          <CollapsibleContent className={cn(OPENS, INSIDE)}>{children}</CollapsibleContent>
        </Collapsible>
      ) : (
        <div className={ENTRY}>
          {quoted ? (
            <TimelineTitle render={<q />} className={ENTRY_TITLE}>
              {title}
            </TimelineTitle>
          ) : (
            <TimelineTitle className={ENTRY_TITLE}>{title}</TimelineTitle>
          )}
          {when}
        </div>
      )}
    </Moment>
  );
}

/** A matter's heading in the history: the body's size, green where it is as it should be. */
const HEADING =
  "pr-24 text-base font-(--font-weight-title) tracking-(--tracking-heading) text-foreground group-data-[kind=ok]/moment:text-success";

/**
 * A matter's heading: the title of its event where it stands in the history, with when it
 * was where that is known, and a plain heading anywhere else.
 */
export function Heading({ at, children }: { at?: number; children: ReactNode }) {
  const inside = useContext(InHistory);
  if (!inside) {
    return (
      <h2 className="text-xl/[1.625rem] font-title tracking-heading text-foreground">{children}</h2>
    );
  }
  return (
    <>
      {/* biome-ignore lint/a11y/useHeadingContent: the title renders its children as the heading's content */}
      <TimelineTitle render={<h2 />} className={HEADING}>
        {children}
      </TimelineTitle>
      {at === undefined ? null : <When at={at} className="absolute top-1 right-0" />}
    </>
  );
}

/** The words a matter is told in, one paragraph under another, held to the reading measure. */
export const LINES = "grid gap-2 wrap-anywhere text-muted-foreground [&_p]:max-w-prose";
/** A matter, as it stands on the page or in the history: no box, its parts one under another. */
export const MATTER = "relative grid max-w-prose gap-3";
