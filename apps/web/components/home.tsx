"use client";

// Home: what needs the person now, from the top of the page, on the whole grid (the owner's
// word, 2026-12-02: "Why does it look so empty?"). At the left, in one line, how many questions
// wait for their answer, then each, told in full, ending "Answer it in your agent.", under the
// name of the model it is about; with nothing waiting, the one line to say to their agent
// next. At the right their latest changes across their models, newest first, each with what
// came of it, the newest a little more fully; over them, one line while work runs. A person
// with no model yet reads here how to connect their agent (said once, in the whole window):
// the one next step, from the top of the page, on the content width.
// Nothing here is pressed: the names of the models lead to their histories. Whoever is not
// signed in reads the landing page here instead.

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import { Circle } from "lucide-react";
import { Goes } from "@/components/goes";
import { Landing } from "@/components/landing";
import { Head, Page } from "@/components/page";
import { Asking, Found, Start } from "@/components/sheets";
import { SignedIn, Title, useWindow, Waiting } from "@/components/shell";
import { Card, CardContent, CardHeader } from "@/components/ui/card";
import { askedOnItsPage, LatestCommit } from "@/components/visit";
import { useQuery } from "@/lib/live";
import { clock, type Listed, listedAs, ownerOf, whole } from "@/lib/words";

/** Home's two parts on the grid: what waits at the left, the latest changes at the right. */
const VIEW =
  "mx-auto grid w-full max-w-[1200px] items-start gap-x-6 gap-y-16 px-6 py-10 lg:grid-cols-12";
const WAITS = "grid min-w-0 content-start gap-8 lg:col-span-5";
const LATEST = "grid min-w-0 content-start gap-4 lg:col-span-7 lg:col-start-6";
/** A panel's head row, on the secondary ground. */
const HEAD_ROW =
  "flex min-h-11 flex-wrap items-center gap-x-3 gap-y-1 border-b bg-muted px-4 py-2 text-sm text-muted-foreground";
/** The name of a model, in the mono: a way to its history, in the ink. */
const MODEL_NAME = "font-mono font-medium text-foreground hover:underline";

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
    <div className={VIEW}>
      <section className={WAITS} aria-labelledby="waits">
        <h1 id="waits" className="text-[2rem]/[2.5rem] font-title tracking-title text-foreground">
          {waitWords(count)}
        </h1>
        {count > 0 ? (
          <div className="grid gap-6">
            {asked.map((each) => {
              const listed = each.model ? byId.get(each.model) : undefined;
              return (
                <Card key={each.id} className="gap-0 py-0">
                  {listed ? (
                    <CardHeader className={HEAD_ROW}>
                      <ModelRef listed={listed} me={name} />
                    </CardHeader>
                  ) : null}
                  <CardContent className="grid min-w-0 gap-4 p-4 text-base">
                    <Asking id={each.id} answers={[]} />
                  </CardContent>
                </Card>
              );
            })}
            {found.map((listed) => (
              <Card key={listed.id} className="gap-0 py-0">
                <CardHeader className={HEAD_ROW}>
                  <ModelRef listed={listed} me={name} />
                </CardHeader>
                <CardContent className="grid min-w-0 gap-4 p-4 text-base">
                  <FoundOn model={listed.id} />
                </CardContent>
              </Card>
            ))}
          </div>
        ) : (
          <div className="grid gap-2">
            <p className="max-w-prose text-muted-foreground">
              Tell your agent what to change in a model, in your own words:
            </p>
            <p className="text-foreground">
              <q>Teach it to write like Wikipedia, from Salesforce/wikitext.</q>
            </p>
          </div>
        )}
      </section>
      <section className={LATEST} aria-labelledby="latest">
        {working.map((listed) => (
          <p key={listed.id} className="flex items-center gap-3 text-muted-foreground">
            <Circle
              aria-hidden="true"
              className="size-2 flex-none fill-current motion-safe:animate-pulse"
            />
            <Goes href={`/models/${listed.id}`} className={MODEL_NAME}>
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
    <p className="flex flex-wrap items-baseline gap-x-3">
      <Goes href={`/models/${listed.id}`} className={MODEL_NAME}>
        {listedAs(listed)}
      </Goes>
      <span className="text-[0.8125rem] text-muted-foreground">{whose(listed, me)}</span>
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
    <Card className="gap-0 py-0 text-base">
      <CardHeader className={HEAD_ROW}>
        <h2 id="latest" className="text-sm font-medium text-foreground">
          Latest changes
        </h2>
      </CardHeader>
      {latest && latest.length > 0 ? (
        <ol className="grid min-w-0 grid-cols-1">
          {latest.map((each, _at) => {
            const listed = models.find((one) => one.id === each.model);
            if (!listed) return null;
            return (
              <li
                key={each.commit}
                className="grid min-w-0 grid-cols-1 gap-2 border-b border-border px-4 py-4 last:border-b-0"
              >
                <p className="flex flex-wrap items-baseline gap-x-3">
                  <Goes href={`/models/${listed.id}`} className={MODEL_NAME}>
                    {listedAs(listed)}
                  </Goes>
                  <span className="text-[0.8125rem] text-muted-foreground">
                    {whose(listed, me)}
                  </span>
                  <time
                    className="ml-auto text-[0.8125rem] whitespace-nowrap text-muted-foreground tabular-nums"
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
        <p className="px-4 py-4 text-muted-foreground">
          Nothing is committed yet. Each change your agent commits is told here, with how its tests
          went.
        </p>
      ) : null}
    </Card>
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
    <Page>
      <Head title="Connect your agent">
        <p className="max-w-prose">
          Work on a model like a repo: your agent changes it, every change is tested, waits for your
          yes and can be undone, and each step is written down for you to check.
        </p>
      </Head>
      <Start />
    </Page>
  );
}
