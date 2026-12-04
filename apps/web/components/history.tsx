"use client";

// The parts a model's history is made of: one event of the UI SDK's timeline. The page's
// matters (a question, work that runs, what a check found, the end of a change) are told
// as events where they stand in the history, and as they were everywhere else: the
// same markup serves both, so that a matter is drawn once.
//
// An event is a mark on a fine line, and a title: one short line. What more there is to
// it stands under that line and is shut until a person opens it, except the matter that
// stands now, which is told in full. The UI SDK brings no look: the marks and the line are
// drawn by the stylesheet.

import { Collapsible, CollapsiblePanel, CollapsibleTrigger } from "@ui-sdk/react/collapsible";
import {
  TimelineConnector,
  TimelineItem,
  TimelineMarker,
  TimelineTime,
  TimelineTitle,
} from "@ui-sdk/react/timeline";
import { createContext, type ReactNode, useContext } from "react";
import { clock, whole } from "../lib/words";
import { Check, Chevron } from "./icons";
import * as L from "./looks";

/** Whether what is drawn stands in a model's history: then it is an event of its timeline. */
export const InHistory = createContext(false);
/** Whether a line is the live matter at the head of the commit list: what waits and what runs. */
export const Live = createContext(false);

/**
 * What an event is, and so what its mark says. A filled dot: the person's own words. A small
 * ring: the agent did it, or it happened. Blue: it waits for the person. Green with a check: a
 * change that is as it should be. Amber: a check found something. A ring that breathes: work
 * that runs. A small rounded square, the logo's own corner: a kept commit, a node of the chain.
 */
export type Kind = "plain" | "you" | "waits" | "ok" | "found" | "runs" | "commit";

/**
 * Whom a line is from, said in the first column: the person ("You": what they asked, their
 * yes or no in their words) or their agent ("Agent": what it did, asked and found, and what
 * came of it). A line that is neither's (the model being fetched, where a branch began, a
 * GPU's line, a failure of the service) has none, and its column stays empty.
 */
export type Who = "you" | "agent";

const WORD: Record<Who, string> = { you: "You", agent: "Agent" };

/**
 * The word in the first column. It is the line's text for a screen reader too, said once:
 * a run of the agent's lines is told by its first, and the stylesheet takes the word out of
 * sight on the ones that follow, where a screen reader still has it.
 */
export function By({ who }: { who: Who }) {
  return <span className={L.by}>{WORD[who]}</span>;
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
  /** Whom the line is from, in the first column. None where it is neither's. */
  who?: Who;
  /** Names the event for the timeline's own keys. */
  value?: string;
  /** Whether it begins a request: a little more room stands over it. */
  begins?: boolean;
  children: ReactNode;
}) {
  const inside = useContext(InHistory);
  const live = useContext(Live);
  if (!inside) return <>{children}</>;
  return (
    <TimelineItem
      value={value}
      data-who={who}
      className={`moment ${kind}${live ? " live" : ""} ${L.moment}${begins ? ` ${L.momentBegins}` : ""}`}
      // Only what waits for the person is the history's current step (the timeline's own
      // `aria-current="step"`, where Tab lands first): one question waits at a time. Work that
      // runs is told, not asked.
      status={kind === "waits" ? "current" : "complete"}
    >
      {who ? <By who={who} /> : null}
      <TimelineMarker className={`${L.pin[kind]} ${kind}`} data-tone={tone}>
        {kind === "ok" ? <Check /> : null}
      </TimelineMarker>
      <TimelineConnector className={L.thread} />
      {children}
    </TimelineItem>
  );
}

/**
 * The words that open something in place, with a small mark that turns when it is open.
 * They are the trigger of the UI SDK's collapsible: what they open is its panel, in the
 * same part of the page, and the part that holds both is its root. Nothing is put on top
 * of the window.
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
  /** Whether it stands at the far end of a sheet's buttons, as "Details" does. */
  apart?: boolean;
}) {
  // Where it stands in a history it keeps its own ink and weight, and the whole line takes
  // the pointer's tint.
  const inHistory = useContext(InHistory);
  const ink = warn ? "warn" : good ? "good" : inHistory ? "inherit" : "tap";
  const place = apart ? (inHistory ? L.foldActsInHistory : L.foldActsOnPage) : "";
  return (
    <CollapsibleTrigger
      className={`${inHistory && !apart ? L.foldInHistory : L.foldOnPage} ${L.foldInk[ink]} ${place}${warn ? " warn" : good ? " good" : ""}`}
    >
      <Chevron className={inHistory ? L.turnsInHistory : L.turns} />
      {children}
    </CollapsibleTrigger>
  );
}

/**
 * One thing that was done or said, as an event: its mark, one line as its title, when it
 * was at the line's far end, and what more there is to it shut under the line. The line
 * itself opens it. Whom it is from is said in the first column.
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
  const when =
    at === undefined ? null : (
      <TimelineTime className={L.when} dateTime={new Date(at).toISOString()} title={whole(at)}>
        {clock(at)}
      </TimelineTime>
    );
  return (
    <Moment kind={kind} begins={begins} who={who}>
      {children ? (
        <Collapsible>
          <div className={L.entry}>
            <TimelineTitle className={L.entryTitle}>
              <FoldWords>{title}</FoldWords>
            </TimelineTitle>
            {when}
          </div>
          <CollapsiblePanel className={`${L.opens} ${L.inside}`}>{children}</CollapsiblePanel>
        </Collapsible>
      ) : (
        <div className={L.entry}>
          {quoted ? (
            <TimelineTitle render={<q />} className={L.entryTitle}>
              {title}
            </TimelineTitle>
          ) : (
            <TimelineTitle className={L.entryTitle}>{title}</TimelineTitle>
          )}
          {when}
        </div>
      )}
    </Moment>
  );
}

/**
 * A matter's heading: the title of its event where it stands in the history, with when it
 * was where that is known, and a plain heading anywhere else.
 */
export function Heading({ at, children }: { at?: number; children: ReactNode }) {
  const inside = useContext(InHistory);
  if (!inside) return <h2 className={L.heading}>{children}</h2>;
  return (
    <>
      {/* biome-ignore lint/a11y/useHeadingContent: the title renders its children as the heading's content */}
      <TimelineTitle render={<h2 />} className={L.heading}>
        {children}
      </TimelineTitle>
      {at === undefined ? null : (
        <TimelineTime
          className={L.whenMatter}
          dateTime={new Date(at).toISOString()}
          title={whole(at)}
        >
          {clock(at)}
        </TimelineTime>
      )}
    </>
  );
}
