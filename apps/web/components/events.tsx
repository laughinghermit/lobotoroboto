"use client";

// The events of a model's history that are not requests and what came of them: where it
// was posted, what a training left beside it, and how it is fetched. Each is told at the time it happened,
// among the requests, as one line, with what more there is to it shut under the line.
//
// What a model says, what a fact says and what the Hub says stand in quotation marks.

import type { api } from "@lobotoroboto/convex/api";
import { GIT, shortHash } from "@lobotoroboto/tools/git";
import { TimelineTime, TimelineTitle } from "@ui-sdk/react/timeline";
import type { FunctionReturnType } from "convex/server";
import { BesideLine } from "@/components/gauge";
import { Beat, Heading, LINES, MATTER, Moment, WHEN } from "@/components/history";
import { some } from "@/lib/signed";
import { clock, fromEngine, megabytes, short, whole } from "@/lib/words";

type Posted = NonNullable<FunctionReturnType<typeof api.publications.latest>>;
type Beside = FunctionReturnType<typeof api.trainings.beside>[number];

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
      title={`Branched from ${short(copy.of)}${at ? ` at commit ${at}` : ""}, as it stood then, ${stood}.${loose}`}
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
      <div className="flex min-w-0 items-baseline gap-4">
        <TimelineTitle className="min-w-0 flex-1 wrap-anywhere text-muted-foreground">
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
            <a
              className="font-medium text-info underline-offset-4 hover:underline"
              href={posted.url}
              target="_blank"
              rel="noreferrer"
            >
              Open it on Hugging Face
            </a>
          ) : null}
          {posted.current
            ? ""
            : posted.pullRequest === null
              ? " The model has new commits since: push it again to bring it up to date."
              : " The model has new commits since: open another pull request to bring them."}
        </TimelineTitle>
        <time
          className={WHEN}
          dateTime={new Date(posted.at).toISOString()}
          title={whole(posted.at)}
        >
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
      <div className="flex min-w-0 items-baseline gap-4">
        <TimelineTitle className="min-w-0 flex-1 wrap-anywhere text-muted-foreground">
          <q>{each.name}</q>: {some(each.taken, "step", "steps")} on text from{" "}
          <q>{each.data.repo}</q>.
        </TimelineTitle>
        <TimelineTime
          className={WHEN}
          dateTime={new Date(each.plannedAt).toISOString()}
          title={whole(each.plannedAt)}
        >
          {clock(each.plannedAt)}
        </TimelineTime>
      </div>
      <BesideLine />
    </Moment>
  );
}

/**
 * The model on its way from Hugging Face: the first event of its page. Its ring breathes, as
 * all work that runs does; nothing else moves beside it.
 */
export function Getting({ line }: { line: string }) {
  return (
    <Moment kind="runs">
      <section className={MATTER}>
        <Heading>Getting the model</Heading>
        <div className={LINES}>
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
      <section className={MATTER}>
        <Heading>The model could not be fetched</Heading>
        <div className={LINES}>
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
