"use client";

// Home: what needs the person now. The lockup in the bar leads here. First, in one line, how
// many questions wait for their answer; then each, told in full, ending "Answer it in your
// agent.", under the name of the model it is about; and beside them the latest change across
// their models, with its hash, how its tests went and one answer before and after. A person
// with no model yet reads here how to connect their agent (said once, in the whole window).
// Nothing here is pressed: the names of the models lead to their histories. Whoever is not
// signed in reads the landing page here instead.

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { Landing } from "@/components/landing";
import * as L from "@/components/looks";
import { Head, Page } from "@/components/page";
import { Asking, Found, Start } from "@/components/sheets";
import { SignedIn, Title, useWindow, Waiting } from "@/components/shell";
import { askedOnItsPage, LatestCommit, Tested } from "@/components/visit";
import { useQuery } from "@/lib/live";
import { clock, type Listed, listedAs, ownerOf } from "@/lib/words";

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
  if (models === undefined || waiting === undefined) return <Waiting />;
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

  return (
    <div className={L.homeView}>
      <h1 className={L.homeTitle}>{waitWords(count)}</h1>
      <div className={L.homeColumns}>
        {count > 0 ? (
          <section className={L.homePart} aria-labelledby="waits">
            <div className={L.partHead}>
              <h2 id="waits" className={L.partTitle}>
                Waits for you
              </h2>
            </div>
            <div className={L.homeAsked}>
              {asked.map((each) => {
                const listed = each.model ? byId.get(each.model) : undefined;
                return (
                  <div key={each.id} className={L.homeOneAsked}>
                    {listed ? <ModelRef listed={listed} me={name} /> : null}
                    <Asking id={each.id} answers={[]} />
                  </div>
                );
              })}
              {found.map((listed) => (
                <div key={listed.id} className={L.homeOneAsked}>
                  <ModelRef listed={listed} me={name} />
                  <FoundOn model={listed.id} />
                </div>
              ))}
            </div>
          </section>
        ) : null}
        <Latest models={models} me={name} />
      </div>
    </div>
  );
}

/** The name of the model a part is about, which leads to its history, and whose it is. */
function ModelRef({ listed, me }: { listed: Listed; me: string | null }) {
  const owner = ownerOf(listed.repo);
  return (
    <p className={L.modelRef}>
      <Link href={`/models/${listed.id}`} className={L.modelRefName}>
        {listedAs(listed)}
      </Link>
      <span className={L.modelRefFrom}>
        {listed.name !== null ? "a branch" : owner === me ? "yours" : owner}
      </span>
    </p>
  );
}

/** A finding that waits, as the model's history tells it. */
function FoundOn({ model }: { model: Id<"models"> }) {
  const table = useQuery(api.table.on, { model });
  if (table?.state !== "staged") return null;
  return <Found model={model} table={table} tests={<Tested record={table} />} />;
}

type Newest = { model: Id<"models">; commit: string; at: number };

/**
 * The latest change across the person's models: each model's newest commit is asked for, and
 * the newest of them all is told.
 */
function Latest({ models, me }: { models: Listed[]; me: string | null }) {
  const [heads, setHeads] = useState<Record<string, Newest | null>>({});
  const report = useCallback((model: Id<"models">, newest: Newest | null) => {
    setHeads((was) =>
      was[model]?.commit === newest?.commit && model in was ? was : { ...was, [model]: newest },
    );
  }, []);
  const newest = Object.values(heads)
    .filter((each): each is Newest => each !== null)
    .filter((each) => models.some((listed) => listed.id === each.model))
    .sort((one, other) => other.at - one.at)[0];
  const listed = newest ? models.find((each) => each.id === newest.model) : undefined;
  const asked = models.every((each) => each.id in heads);
  return (
    <section className={L.homePart} aria-labelledby="latest">
      {models.map((each) => (
        <HeadOf key={each.id} model={each.id} report={report} />
      ))}
      <div className={L.partHead}>
        <h2 id="latest" className={L.partTitle}>
          Latest change
        </h2>
        {newest ? (
          <time className={L.partWhen} dateTime={new Date(newest.at).toISOString()}>
            {clock(newest.at)}
          </time>
        ) : null}
      </div>
      {newest && listed ? (
        <>
          <ModelRef listed={listed} me={me} />
          <LatestCommit listed={listed} commit={newest.commit} />
        </>
      ) : asked ? (
        <p className={L.say}>Nothing is committed yet.</p>
      ) : null}
    </section>
  );
}

/** Asks for one model's newest commit, and says it to `report`. Draws nothing. */
function HeadOf({
  model,
  report,
}: {
  model: Id<"models">;
  report: (model: Id<"models">, newest: Newest | null) => void;
}) {
  const commits = useQuery(api.commits.mine, { model });
  const head = commits?.[0];
  const known = commits !== undefined;
  useEffect(() => {
    if (!known) return;
    report(model, head ? { model, commit: head.id, at: head.at } : null);
  }, [known, head?.id, head?.at, model, report, head]);
  return null;
}

/** How to begin, for a person with no model: said here, once in the whole window. */
function Connect() {
  return (
    <Page>
      <Head title="Connect your agent">
        <p className={L.headSays}>
          Work on a model like a repo: your agent changes it, every change is tested, waits for your
          yes and can be undone, and the record is yours to audit.
        </p>
      </Head>
      <Start />
    </Page>
  );
}
