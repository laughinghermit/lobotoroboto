"use client";

// The events of a model's history that are not requests and what came of them: what the
// model knows of the person's facts, each look inside it, where it was posted, what a
// training left beside it, and how it is fetched. Each is told at the time it happened,
// among the requests, as one line, with what more there is to it shut under the line.
//
// What a model says, what a fact says and what the Hub says stand in quotation marks.

import type { api } from "@lobotoroboto/convex/api";
import { GIT, shortHash } from "@lobotoroboto/tools/git";
import { Collapsible, CollapsiblePanel } from "@ui-sdk/react/collapsible";
import { Progress, ProgressIndicator, ProgressTrack } from "@ui-sdk/react/progress";
import { TimelineTime, TimelineTitle } from "@ui-sdk/react/timeline";
import type { FunctionReturnType } from "convex/server";
import { BesideLine } from "@/components/gauge";
import { Beat, FoldWords, Heading, Moment } from "@/components/history";
import * as L from "@/components/looks";
import { some } from "@/lib/signed";
import { clock, fromEngine, megabytes, percent, short } from "@/lib/words";

type Graph = NonNullable<FunctionReturnType<typeof api.graphs.latest>>;
type Seen = FunctionReturnType<typeof api.insides.mine>[number];
type Posted = NonNullable<FunctionReturnType<typeof api.publications.latest>>;
type Beside = FunctionReturnType<typeof api.trainings.beside>[number];

const STANDS: Record<string, string> = {
  contradicted: "Wrong",
  disputed: "Disputed",
  unknown: "Not settled",
};

function Answered({ edge }: { edge: Graph["edges"][number] }) {
  return (
    <div className={L.row}>
      <span className={L.grow}>
        <q>{edge.prompt}</q>
        <small className={L.rowSmall}>
          It says <q className={L.says}>{edge.said}</q>, {percent(edge.probability)} sure. Your
          facts say <q>{edge.expected}</q>
          {edge.checked ? "." : ", which you have not confirmed."}
        </small>
      </span>
      {edge.state === "verified" ? null : (
        <span className={edge.state === "contradicted" ? L.valOff : L.val}>
          {STANDS[edge.state] ?? edge.state}
        </span>
      )}
    </div>
  );
}

/**
 * What the model knows of the person's facts, where the doctor has asked it: how many of
 * its answers match them, in one line, amber where any is wrong. Under the line, every
 * answer, the ones it gets wrong first.
 */
export function Knows({ graph }: { graph: Graph }) {
  const off = graph.edges.filter((edge) => edge.state !== "verified");
  const right = graph.edges.filter((edge) => edge.state === "verified");
  const wrong = graph.edges.some((edge) => edge.state === "contradicted");
  return (
    <Beat
      kind={wrong ? "found" : "plain"}
      who="agent"
      title={`What it knows: ${right.length} of ${graph.edges.length} answers match your facts`}
      at={graph.readAt}
    >
      {graph.current ? null : <p className={L.fine}>The model has changed since it was asked.</p>}
      <div className={L.group}>
        {[...off, ...right].map((edge) => (
          <Answered key={edge.fact} edge={edge} />
        ))}
      </div>
    </Beat>
  );
}

/**
 * Looks that asked the same thing of the same state of the model are one look inside: a
 * walk through the layers and a trace of where the answer forms are two readings of one
 * question, and the page says a thing once. Its time is the newer one's.
 */
export function looksOf(seen: Seen[]): Seen[] {
  const merged = new Map<string, Seen>();
  for (const each of seen) {
    const key = `${each.current}\n${each.prompt}`;
    const other = merged.get(key);
    if (!other) {
      merged.set(key, each);
      continue;
    }
    const [newer, older] = each.at >= other.at ? [each, other] : [other, each];
    merged.set(key, {
      ...newer,
      trace: newer.trace ?? older.trace,
      lens: newer.lens ?? older.lens,
    });
  }
  return [...merged.values()];
}

/** One thing the agent asked the model while it looked inside: the answer, then the layers. */
export function Looked({ seen }: { seen: Seen }) {
  return (
    <Beat
      who="agent"
      title={
        <>
          Looked inside: asked <q>{seen.prompt}</q>
          {seen.current ? "" : " (before the model changed)"}
        </>
      }
      at={seen.at}
    >
      {seen.trace ? (
        <p>
          It answers <q className={L.says}>{seen.trace.answer}</q>,{" "}
          {percent(seen.trace.probability)} sure. With <q>{seen.trace.subject}</q> blurred it is{" "}
          {percent(seen.trace.blurred)} sure. A change would try the layers{" "}
          {seen.trace.candidates.join(", ")}.
        </p>
      ) : null}
      {seen.lens ? (
        <Collapsible>
          <FoldWords>What it reads after each layer</FoldWords>
          <CollapsiblePanel className={L.group}>
            {seen.lens.map((layer) => (
              <div key={layer.layer} className={L.row}>
                <span className={L.grow}>After layer {layer.layer}</span>
                <span className={L.val}>
                  {layer.top[0] ? (
                    <>
                      <q className={L.says}>{layer.top[0].text}</q>{" "}
                      {percent(layer.top[0].probability)}
                    </>
                  ) : null}
                </span>
              </div>
            ))}
          </CollapsiblePanel>
        </Collapsible>
      ) : null}
    </Beat>
  );
}

/**
 * Where a copy's history begins: one line, of what it is a copy of and where that stood.
 * What it began with is told in its sheet, which the person's agent hands over.
 */
export function CopiedEvent({
  copy,
}: {
  copy: { of: string; at: number; kept: number; refusesLess: boolean; from?: string | null };
}) {
  const stood =
    copy.kept === 0 ? "with no commit in it" : `with ${some(copy.kept, "commit", "commits")}`;
  // A change it began with that made the model refuse less is said here, as it is said of
  // the model it was made on.
  const loose = copy.refusesLess ? " It refuses less." : "";
  // The commit it began at, by its hash, as git names a point.
  const at = shortHash(copy.from);
  return (
    <Beat
      title={`A ${GIT.branch} of ${short(copy.of)}${at ? ` at ${at}` : ""}, as it stood then, ${stood}.${loose}`}
      at={copy.at}
    />
  );
}

/** How the model's newest posting to Hugging Face stands, in one line. */
export function PostedEvent({ posted }: { posted: Posted }) {
  if (posted.state === "posting") {
    return (
      <Beat
        kind="runs"
        who="agent"
        title={`${posted.pullRequest === null ? "Pushing it to Hugging Face" : `Opening a pull request on ${posted.repo}`}. ${fromEngine(posted.line)}`}
        at={posted.at}
      />
    );
  }
  if (posted.state === "failed") return <Beat title={fromEngine(posted.line)} at={posted.at} />;
  return (
    <Moment kind={posted.current ? "ok" : "plain"} who="agent">
      <div className={L.entry}>
        <TimelineTitle className={L.entryTitle}>
          {posted.pullRequest === null ? (
            <>
              {GIT.pushed} to <q>{posted.repo}</q>.{" "}
            </>
          ) : (
            // A pull request is one line too: where, and its number there. Review and merge
            // are Hugging Face's.
            <>
              Opened a pull request on <q>{posted.repo}</q>, #{posted.pullRequest}
              {posted.draft ? ", a draft: mark it ready there before it can be merged" : ""}.{" "}
            </>
          )}
          {posted.url ? (
            <a className={L.way} href={posted.url} target="_blank" rel="noreferrer">
              Open it on Hugging Face
            </a>
          ) : null}
          {posted.current
            ? ""
            : posted.pullRequest === null
              ? " The model has new commits since: push it again to bring it up to date."
              : " The model has new commits since: open another pull request to bring them."}
        </TimelineTitle>
        <time className={L.when} dateTime={new Date(posted.at).toISOString()}>
          {clock(posted.at)}
        </time>
      </div>
    </Moment>
  );
}

/**
 * What a training left beside the model, when the person chose not to merge it. Its line is
 * how it was done and that it stands beside the model: no layer changed, so no strip.
 */
export function BesideEvent({ each }: { each: Beside }) {
  return (
    <Moment who="agent">
      <div className={L.entry}>
        <TimelineTitle className={L.entryTitle}>
          <q>{each.name}</q>: {some(each.taken, "step", "steps")} on text from{" "}
          <q>{each.data.repo}</q>.
        </TimelineTitle>
        <TimelineTime className={L.when} dateTime={new Date(each.plannedAt).toISOString()}>
          {clock(each.plannedAt)}
        </TimelineTime>
      </div>
      <BesideLine />
    </Moment>
  );
}

/** The model on its way from Hugging Face: the first event of its page. */
export function Getting({ line }: { line: string }) {
  return (
    <Moment kind="runs">
      <section className={L.matter}>
        <Heading>Getting the model</Heading>
        <Progress value={null} aria-label="Getting the model">
          <ProgressTrack className="bar">
            <ProgressIndicator />
          </ProgressTrack>
        </Progress>
        <div className={L.lines}>
          <p>{line}. Every file is checked as it arrives.</p>
        </div>
      </section>
    </Moment>
  );
}

/** The model that could not be fetched. */
export function Failed({ line }: { line: string }) {
  return (
    <Moment>
      <section className={L.matter}>
        <Heading>The model could not be fetched</Heading>
        <div className={L.lines}>
          <p>{line}</p>
        </div>
      </section>
    </Moment>
  );
}

/** Where the model is from, in one quiet line under its name. Text from the Hub is quoted. */
export function fromLine(repo: string, size: number, license: string | null) {
  const slash = repo.indexOf("/");
  const owner = slash > 0 ? repo.slice(0, slash) : null;
  return (
    <>
      from {owner ? <q>{owner}</q> : null}
      {owner ? " on " : ""}Hugging Face · {megabytes(size)} ·{" "}
      {license ? (
        <>
          license <q>{license}</q>
        </>
      ) : (
        "names no license"
      )}
    </>
  );
}
