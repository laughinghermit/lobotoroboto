"use client";

// Home: what needs the person now, from the top of the page, on the whole grid (the owner's
// word, 2026-12-02: "Why does it look so empty?"). At the left, in one line, how many questions
// wait for their answer, then each, told in full, ending "Answer it in your agent.", under the
// name of the model it is about; with nothing waiting, the one line to say to their agent
// next. At the right their latest changes across their models, newest first, each with what
// came of it, the newest a little more fully; over them, one line while work runs. A person
// with no model yet reads here how to connect their agent (said once, in the whole window).
// Nothing here is pressed: the names of the models lead to their histories. Whoever is not
// signed in reads the landing page here instead.

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import Link from "next/link";
import { Goes } from "@/components/goes";
import { Landing } from "@/components/landing";
import * as L from "@/components/looks";
import { Head } from "@/components/page";
import { Asking, Found, Start } from "@/components/sheets";
import { SignedIn, Title, useWindow, Waiting } from "@/components/shell";
import { askedOnItsPage, LatestCommit } from "@/components/visit";
import { useQuery } from "@/lib/live";
import { clock, type Listed, listedAs, ownerOf, whole } from "@/lib/words";

/** Home for whoever is in; the landing page for whoever is not. */
export function Home() {
  const { standing } = useWindow();
  if (standing === "out") return <Landing />;
  return (
    <SignedIn>
      <Title where="Home" />
      <Now />
    </SignedIn>
  );
}

/** A count of questions, said once, in words. */
function waitWords(count: number): string {
  if (count === 0) return "Nothing waits for you.";
  if (count === 1) return "One question waits for you.";
  return `${count} questions wait for you.`;
}

function Now() {
  const { models, name } = useWindow();
  const waiting = useQuery(api.requests.waiting);
  // The latest changes come with the rest, so the panel never grows under the person's eyes.
  const latest = useQuery(api.commits.latest, {});
  if (models === undefined || waiting === undefined || latest === undefined) return <Waiting />;
  if (models.length === 0) return <Connect />;

  const byId = new Map(models.map((each) => [each.id, each]));
  // What waits: each question the person's agent asked about a model, as its history asks
  // it; a finding to keep or throw away, as its history tells it; and deleting the account.
  const asked = waiting.filter(
    (each) =>
      each.action === "delete_account" ||
      (each.model !== null && byId.has(each.model) && askedOnItsPage(each)),
  );
  const found = models.filter(
    (each) =>
      (each.stands.is === "staged" && each.stands.asks) ||
      (each.stands.is === "asked" && each.stands.action === "keep"),
  );
  const count = asked.length + found.length;

  const working = models.filter(
    (each) => each.stands.is === "working" || each.stands.is === "staged",
  );

  return (
    <div className={L.homeView}>
      <section className={L.homeWaits} aria-labelledby="waits">
        <h1 id="waits" className={L.homeTitle}>
          {waitWords(count)}
        </h1>
        {count > 0 ? (
          <div className={L.homeAsked}>
            {asked.map((each) => {
              const listed = each.model ? byId.get(each.model) : undefined;
              return (
                <div key={each.id} className={L.homeOneAsked}>
                  {listed ? (
                    <div className={L.panelHead}>
                      <ModelRef listed={listed} me={name} />
                    </div>
                  ) : null}
                  <div className={L.panelBody}>
                    <Asking id={each.id} answers={[]} />
                  </div>
                </div>
              );
            })}
            {found.map((listed) => (
              <div key={listed.id} className={L.homeOneAsked}>
                <div className={L.panelHead}>
                  <ModelRef listed={listed} me={name} />
                </div>
                <div className={L.panelBody}>
                  <FoundOn model={listed.id} />
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className={L.homeNext}>
            <p className={L.say}>Tell your agent what to change in a model, in your own words:</p>
            <p className={L.homeSay}>
              <q>Teach it to write like Wikipedia, from Salesforce/wikitext.</q>
            </p>
          </div>
        )}
      </section>
      <section className={L.homeLatest} aria-labelledby="latest">
        {working.map((listed) => (
          <p key={listed.id} className={L.homeWorking}>
            <span className={L.gpuDot} aria-hidden="true" />
            <Goes href={`/models/${listed.id}`} className={L.modelRefName}>
              {listedAs(listed)}
            </Goes>
            <span>
              {listed.stands.is === "staged" ? "is staged: its tests run." : "is at work."}
            </span>
          </p>
        ))}
        <Latest models={models} me={name} />
      </section>
    </div>
  );
}

/** The name of the model a part is about, which leads to its history, and whose it is. */
function ModelRef({ listed, me }: { listed: Listed; me: string | null }) {
  return (
    <p className={L.modelRef}>
      <Goes href={`/models/${listed.id}`} className={L.modelRefName}>
        {listedAs(listed)}
      </Goes>
      <span className={L.modelRefFrom}>{whose(listed, me)}</span>
    </p>
  );
}

/** A finding that waits, as the model's history tells it. */
function FoundOn({ model }: { model: Id<"models"> }) {
  const table = useQuery(api.table.on, { model });
  if (table?.state !== "staged") return null;
  return <Found model={model} table={table} />;
}

/**
 * The latest changes across the person's models, newest first, as the records list them: each
 * with what came of it, the newest a little more fully.
 */
function Latest({ models, me }: { models: Listed[]; me: string | null }) {
  const latest = useQuery(api.commits.latest, {});
  return (
    <div className={L.panel}>
      <div className={L.panelHead}>
        <h2 id="latest" className={L.panelTitle}>
          Latest changes
        </h2>
      </div>
      {latest && latest.length > 0 ? (
        <ol className={L.homeChanges}>
          {latest.map((each, _at) => {
            const listed = models.find((one) => one.id === each.model);
            if (!listed) return null;
            return (
              <li key={each.commit} className={L.homeChange}>
                <p className={L.modelRef}>
                  <Goes href={`/models/${listed.id}`} className={L.modelRefName}>
                    {listedAs(listed)}
                  </Goes>
                  <span className={L.modelRefFrom}>{whose(listed, me)}</span>
                  <time
                    className={L.partWhen}
                    dateTime={new Date(each.at).toISOString()}
                    title={whole(each.at)}
                  >
                    {clock(each.at)}
                  </time>
                </p>
                <LatestCommit listed={listed} commit={each.commit} />
              </li>
            );
          })}
        </ol>
      ) : latest ? (
        <p className={L.panelEmpty}>
          Nothing is committed yet. Each change your agent commits is told here, with how its tests
          went.
        </p>
      ) : null}
    </div>
  );
}

/** Whose a model is, in a word: a branch, yours, or its owner's. */
function whose(listed: Listed, me: string | null): string {
  const owner = ownerOf(listed.repo);
  return listed.name !== null ? "a branch" : owner === me ? "yours" : owner;
}

/** How to begin, for a person with no model: said here, once in the whole window. */
function Connect() {
  return (
    <div className={L.homeView}>
      <div className={L.homeWaits}>
        <Head title="Connect your agent">
          <p className={L.headSays}>
            Work on a model like a repo: your agent changes it, every change is tested, waits for
            your yes and can be undone, and the record is yours to audit.
          </p>
        </Head>
      </div>
      <div className={L.homeLatest}>
        <Start />
      </div>
    </div>
  );
}
