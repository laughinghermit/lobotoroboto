"use client";

// Models, as a code host shows repositories (the owner, 2026-12-03: "work like it's a repo";
// "the repos are the AI"; "simple and intuitive"). The list: one row a model, ruled, grouped by
// whose repository on Hugging Face it comes from. A model's page: its name and one sentence of
// how it stands, then a main column with three tabs on the page (Commits, Branches, Audit),
// shadcn's tabs as links, and an About column at its right of labelled rows (under the header
// in a narrow window). The address says which tab, and moving between them never redraws the
// header. Moving around answers nothing, so all of it is ink. Every part keeps its room while
// its records arrive, so nothing moves.

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import { GIT, shortHash } from "@lobotoroboto/tools/git";
import { cn } from "cn";
import { GitBranch, GitCommitHorizontal, ShieldCheck } from "lucide-react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { type ReactNode, useEffect, useState } from "react";
import { StateMark } from "@/components/chain";
import { Goes } from "@/components/goes";
import { WhereItRuns } from "@/components/gpu";
import { Learned } from "@/components/knows";
import { InText } from "@/components/page";
import { Title, useWindow, Waiting } from "@/components/shell";
import { Card, CardContent, CardFooter, CardHeader } from "@/components/ui/card";
import { Empty, EmptyDescription, EmptyHeader, EmptyTitle } from "@/components/ui/empty";
import { Item, ItemContent, ItemMedia } from "@/components/ui/item";
import { Separator } from "@/components/ui/separator";
import { Skeleton } from "@/components/ui/skeleton";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { askedOnItsPage, Commits } from "@/components/visit";
import { standsLine } from "@/lib/commits";
import { useQuery } from "@/lib/live";
import { useAgentTabs } from "@/lib/moves";
import { some } from "@/lib/signed";
import { testsLine } from "@/lib/tests";
import {
  clock,
  groupsOf,
  kindOfModel,
  type Listed,
  licenseName,
  listedAs,
  markOf,
  megabytes,
  ownerOf,
  parametersOf,
  short,
  waitsFirst,
  whole,
} from "@/lib/words";

/** A page of the window, under the shell's header: the content width, 24 at each side. */
const PAGE = "mx-auto flex w-full max-w-[1200px] flex-col gap-8 px-6 py-10";
/** A page's one heading. */
const H1 = "text-[2rem]/[2.5rem] font-title tracking-title text-foreground";
/** An empty place, from the top of the page: what is so, and the next step, in one line. */
const NONE = "flex-none rounded-xl border border-solid px-6 py-16";
const NONE_TITLE =
  "text-xl/[1.625rem] font-(--font-weight-title) tracking-(--tracking-heading) text-foreground";
/** What a page says of itself, held to the reading measure. */
const SAY = "max-w-prose text-muted-foreground";
/** A panel's head row: the list's name and counts, on the secondary ground. */
const HEAD_ROW =
  "flex min-h-11 flex-wrap items-center gap-x-3 gap-y-1 border-b bg-muted px-4 py-2 text-sm text-muted-foreground";
/** A ruled row of a panel's list, and its link: a ground under the pointer. */
const ROW_ITEM = "border-b border-border last:border-b-0";
const ROW_LINK =
  "group/row flex-nowrap items-baseline gap-4 rounded-none border-0 px-4 py-3 text-base text-foreground";
/** What a machine names, set in the mono on a chip: a revision, a branch. */
const CHIP =
  "rounded-sm border border-border bg-muted px-1.5 font-mono text-[0.8125rem] text-foreground";
/** A time at a row's end: the label's size, its figures even. */
const WHEN =
  "ml-auto flex-none text-[0.8125rem] whitespace-nowrap text-muted-foreground tabular-nums";

/** A time, said relatively, its whole date where the pointer rests. */
function When({ at }: { at: number }) {
  return (
    <time className={WHEN} dateTime={new Date(at).toISOString()} title={whole(at)}>
      {clock(at)}
    </time>
  );
}

/** How a model's standing tests went, as counts, in the one line (`testsLine`). */
function testsWords(tests: { passes: number; fails: number; changed: number }): string | null {
  const asked = tests.passes + tests.fails + tests.changed;
  if (asked === 0) return null;
  return testsLine({ asked, passed: tests.passes, fails: tests.fails, changed: tests.changed });
}

/** The person's models, as a list of repositories. */
export function Repositories() {
  const { models, name } = useWindow();
  if (models === undefined) return <Waiting />;
  if (models.length === 0) {
    return (
      <div className={PAGE}>
        <Title where="Models" />
        <h1 className={H1}>Models</h1>
        <Empty className={NONE}>
          <EmptyHeader className="max-w-prose">
            <EmptyTitle className={NONE_TITLE}>
              <h2>No models yet</h2>
            </EmptyTitle>
            <EmptyDescription className="text-base">
              Your models appear here as your agent works on them. <InText href="/">Home</InText>{" "}
              says how to connect it.
            </EmptyDescription>
          </EmptyHeader>
        </Empty>
      </div>
    );
  }
  const groups = groupsOf(models, name);
  return (
    <div className={PAGE}>
      <Title where="Models" />
      <h1 className={H1}>Models</h1>
      <nav aria-label="Your models" className="grid gap-6">
        {groups.map((group, at) => (
          <Card key={group.owner} className="gap-0 py-0">
            <CardHeader className={HEAD_ROW}>
              <p id={`owner-${at}`}>
                {groups.length > 1 ? group.owner : some(group.models.length, "model", "models")}
              </p>
            </CardHeader>
            <ul aria-labelledby={`owner-${at}`} className="grid">
              {group.models.map((each) => {
                const { mark, says } = markOf(each.stands);
                const tests = testsWords(each.tests);
                return (
                  <li key={each.id} className={ROW_ITEM}>
                    <Item
                      render={(props) => (
                        <Goes
                          href={`/models/${each.id}`}
                          title={each.name ?? each.repo}
                          className={props.className}
                        >
                          {props.children}
                        </Goes>
                      )}
                      className={ROW_LINK}
                    >
                      <ItemMedia className="self-center">
                        <StateMark mark={mark} />
                      </ItemMedia>
                      <ItemContent className="min-w-0 flex-row items-baseline gap-3">
                        <span className="min-w-0 truncate font-mono group-hover/row:underline">
                          {listedAs(each)}
                        </span>
                        <span className="min-w-0 truncate text-[0.8125rem] text-muted-foreground">
                          {each.name !== null
                            ? `a ${GIT.branch} of ${short(each.repo)}`
                            : ownerOf(each.repo)}
                        </span>
                      </ItemContent>
                      {says ? (
                        <span
                          className={cn(
                            "text-[0.8125rem] font-medium",
                            mark === "waits" ? "text-info" : "text-warning",
                          )}
                        >
                          {says}
                        </span>
                      ) : null}
                      <span className="flex-none text-[0.8125rem] text-muted-foreground tabular-nums">
                        {[
                          each.commits === 0
                            ? "no commits yet"
                            : some(each.commits, "commit", "commits"),
                          tests ?? "no tests yet",
                        ].join(" · ")}
                      </span>
                      <When at={each.at} />
                    </Item>
                  </li>
                );
              })}
            </ul>
          </Card>
        ))}
      </nav>
      <p className="truncate text-muted-foreground">
        To add a model, tell your agent which one: <q>I want to work on Qwen/Qwen3-0.6B.</q>
      </p>
    </div>
  );
}

/** The tabs of a model's page, each by the end of its address. */
const TABS = [
  { value: "commits", name: "Commits", end: "", Icon: GitCommitHorizontal },
  { value: "branches", name: "Branches", end: "/branches", Icon: GitBranch },
  { value: "audit", name: "Audit", end: "/audit", Icon: ShieldCheck },
] as const;

/** The model an address names, among the person's; nothing while they arrive. */
function useListed(model: Id<"models">): Listed | null | undefined {
  const { models } = useWindow();
  if (models === undefined) return undefined;
  return models.find((each) => each.id === model) ?? null;
}

/** A model's page: its header and its tabs, around what the tab shows. */
export function Repo({ model, children }: { model: Id<"models">; children: ReactNode }) {
  const listed = useListed(model);
  const commits = useQuery(api.commits.mine, { model });
  const branches = useQuery(api.window.branches, { model });
  const path = usePathname();
  const router = useRouter();
  const part = path.split("/")[3];
  const shown = part === "branches" || part === "audit" ? part : "commits";
  // An agent in the browser moves by the bridge once its move holds (lib/moves.ts).
  const tabs_ = useAgentTabs<string>(shown, (value) => {
    const to = TABS.find((each) => each.value === value);
    if (to) router.push(`/models/${model}${to.end}`);
  });
  if (listed === undefined) return <RepoWaiting />;
  if (listed === null) {
    return (
      <div className={PAGE}>
        <Title where="Models" />
        <Empty className={NONE}>
          <EmptyHeader className="max-w-prose">
            <EmptyTitle className={NONE_TITLE}>
              <h1>That model is not here</h1>
            </EmptyTitle>
            <EmptyDescription className="text-base">
              It may have been removed. <InText href="/models">Your models</InText> are listed
              there.
            </EmptyDescription>
          </EmptyHeader>
        </Empty>
      </div>
    );
  }
  // A tab's count beside its name, as a code host's: none where there is none, and its room
  // held while the records arrive.
  const counted: Record<string, number | undefined> = {
    commits: commits?.filter((each) => each.kind !== "copy").length,
    branches: branches?.length,
  };
  return (
    <div className={cn(PAGE, "gap-6")}>
      <Title where={listedAs(listed)} />
      <RepoHead listed={listed} />
      <div className="grid min-w-0 items-start gap-6 lg:grid-cols-[minmax(0,1fr)_18.5rem]">
        <About listed={listed} />
        <Tabs
          value={tabs_.value}
          onValueChange={tabs_.onValueChange}
          className="min-w-0 gap-4 lg:col-start-1 lg:row-start-1"
        >
          <TabsList
            variant="line"
            aria-label="This model"
            className="w-full justify-start gap-6 rounded-none border-b border-border p-0 group-data-horizontal/tabs:h-10"
          >
            {TABS.map((tab) => {
              const count = counted[tab.value];
              return (
                <TabsTrigger
                  key={tab.value}
                  value={tab.value}
                  render={<Link href={`/models/${model}${tab.end}`} />}
                  className="flex-none px-0 text-sm font-normal text-muted-foreground data-[selected]:text-foreground group-data-horizontal/tabs:after:-bottom-px"
                >
                  <tab.Icon aria-hidden="true" />
                  {tab.name}
                  {tab.value !== "audit" && count === undefined ? (
                    <span className="invisible text-[0.8125rem] tabular-nums" aria-hidden="true">
                      0
                    </span>
                  ) : count ? (
                    <span className="text-[0.8125rem] text-muted-foreground tabular-nums">
                      <span className="sr-only">, </span>
                      {count}
                    </span>
                  ) : null}
                </TabsTrigger>
              );
            })}
          </TabsList>
          <TabsContent value={shown} className="min-w-0 text-base focus-visible:outline-none">
            {children}
          </TabsContent>
        </Tabs>
      </div>
    </div>
  );
}

/** A model's page while it arrives: the header's and the rows' room, held, still. */
function RepoWaiting() {
  return (
    <div className={PAGE} aria-busy="true">
      <span className="sr-only" role="status">
        Loading
      </span>
      <Skeleton className="h-20 animate-none bg-transparent" aria-hidden="true" />
      <div className="flex max-w-prose flex-col divide-y border-y" aria-hidden="true">
        <div className="h-8" />
        <div className="h-8" />
        <div className="h-8" />
      </div>
    </div>
  );
}

/**
 * A model's header: its name, and one sentence of how it stands (how the tests that stand
 * went). Where a question waits on another tab, one line says where; while a GPU works, where
 * it runs and its price.
 */
function RepoHead({ listed }: { listed: Listed }) {
  const model = listed.id;
  const proof = useQuery(api.window.proof, { model });
  const waiting = useQuery(api.requests.waiting);
  const path = usePathname();
  const asked = (waiting ?? []).some((each) => each.model === model && askedOnItsPage(each));
  const waits = waitsFirst(listed.stands, asked);
  const tab = path.split("/")[3];
  const elsewhere = tab !== undefined && tab !== "commits";
  return (
    <section className="grid min-h-20 content-start gap-2" aria-label="This model">
      <h1
        className="min-w-0 font-mono text-[2rem]/[2.5rem] font-title tracking-title wrap-anywhere text-foreground"
        title={listed.name ?? listed.repo}
      >
        {listedAs(listed)}
      </h1>
      {/* Its room is held while the records arrive: a space of the line's own height. */}
      {/* What waits for the person is said first; on another tab it leads to Commits. */}
      <p className={SAY}>
        {waits ? (
          <>
            {elsewhere ? (
              <Link
                className="font-medium text-info underline-offset-4 hover:underline"
                href={`/models/${model}`}
              >
                {waits}
              </Link>
            ) : (
              waits
            )}{" "}
          </>
        ) : null}
        {proof === undefined ? " " : standsLine(proof)}
      </p>
      <WhereItRuns model={model} />
    </section>
  );
}

/** One labelled row of the About column: its name, and its value. */
function Row({ name, wide, children }: { name: string; wide?: boolean; children: ReactNode }) {
  return (
    <>
      <dt className={cn("font-medium text-muted-foreground", wide && "col-span-full mt-2")}>
        {name}
      </dt>
      <dd
        className={cn(
          "min-w-0 wrap-anywhere text-foreground tabular-nums",
          wide && "col-span-full",
        )}
      >
        {children}
      </dd>
    </>
  );
}

/**
 * What a model is, as a code host's About column: labelled rows of its kind of AI, its size,
 * its license, the model it came from at its revision, the data set it learned from, and its
 * tags. Each row keeps its room while the records arrive.
 */
function About({ listed }: { listed: Listed }) {
  const model = listed.id;
  const one = useQuery(api.models.one, { model });
  const commits = useQuery(api.commits.mine, { model });
  const map = useQuery(api.graphs.map, { model });
  const waits = " ";
  const kind = one ? kindOfModel(one.classes, one.family) : null;
  const tags = (commits ?? []).flatMap((each) =>
    each.tags.map((tag) => ({ tag, hash: shortHash(each.hash) })),
  );
  return (
    <aside
      className="grid min-w-0 content-start gap-3 lg:col-start-2 lg:row-start-1"
      aria-label="About this model"
    >
      <h2 className="text-base font-title tracking-heading text-foreground">About</h2>
      <Separator />
      <dl className="grid grid-cols-[6rem_minmax(0,1fr)] items-baseline gap-x-4 gap-y-2 text-sm">
        <Row name="Type">{one === undefined ? waits : (kind ?? "not named")}</Row>
        <Row name="Parameters">
          {one === undefined ? waits : one?.parameters ? parametersOf(one.parameters) : "not said"}
        </Row>
        <Row name="Size">{megabytes(listed.size)}</Row>
        <Row name="License">{listed.license ? licenseName(listed.license) : "none named"}</Row>
        <Row
          wide
          name={
            listed.name !== null
              ? `A ${GIT.branch} of ${short(listed.repo)}, cloned from`
              : "Cloned from"
          }
        >
          <span className="font-mono wrap-anywhere">{listed.repo}</span>
          {one ? (
            <>
              {" "}
              <span className="whitespace-nowrap">
                at <span className={CHIP}>{shortHash(one.revision)}</span>
              </span>
            </>
          ) : null}
        </Row>
        {map && map.data.length > 0 ? (
          <Row wide name="Learned from">
            <Learned map={map} />
          </Row>
        ) : null}
        {tags.length > 0 ? (
          <>
            <dt className="col-span-full mt-2 font-medium text-muted-foreground">Tags</dt>
            <dd className="col-span-full flex flex-wrap gap-2">
              {tags.map((each) => (
                <span key={each.tag} className="inline-flex items-center gap-1">
                  <span className="font-mono text-[0.8125rem] font-medium text-foreground">
                    {each.tag}
                  </span>
                  <span className="sr-only"> at </span>
                  <span className={CHIP}>{each.hash ?? "a commit"}</span>
                </span>
              ))}
            </dd>
          </>
        ) : null}
      </dl>
    </aside>
  );
}

/** The commits of the model an address names: its first tab. */
export function RepoCommits({ model, open }: { model: Id<"models">; open?: string }) {
  const listed = useListed(model);
  if (!listed) return null;
  return <Commits key={listed.id} listed={listed} open={open} />;
}

/** A model's branches, each with where it stands (its tags stand in its About column). */
export function RepoBranches({ model }: { model: Id<"models"> }) {
  const branches = useQuery(api.window.branches, { model });
  if (branches === undefined) return null;
  return (
    <Card className="gap-0 py-0">
      {branches.length === 0 ? (
        <CardContent className="px-4 py-4 text-base text-muted-foreground">
          No {GIT.branch}es yet. Ask your agent: <q>Start a branch of this model called try.</q>
        </CardContent>
      ) : (
        <>
          <CardHeader className={HEAD_ROW}>
            {some(branches.length, GIT.branch, `${GIT.branch}es`)}
          </CardHeader>
          <ul className="grid" aria-label={`${GIT.branch}es`}>
            {branches.map((each) => (
              <li key={each.id} className={ROW_ITEM}>
                <Item
                  render={(props) => (
                    <Goes href={`/models/${each.id}`} className={props.className}>
                      {props.children}
                    </Goes>
                  )}
                  className={ROW_LINK}
                >
                  <ItemMedia className="self-center">
                    <StateMark mark={each.merged ? "ok" : null} />
                  </ItemMedia>
                  <ItemContent className="min-w-0">
                    <span className="min-w-0 truncate font-mono group-hover/row:underline">
                      {each.name}
                    </span>
                  </ItemContent>
                  <span className="flex-none text-[0.8125rem] text-muted-foreground tabular-nums">
                    {some(each.ahead, "commit", "commits")} ahead,{" "}
                    {each.merged ? "merged" : "not merged"}
                  </span>
                  <When at={each.at} />
                </Item>
              </li>
            ))}
          </ul>
        </>
      )}
    </Card>
  );
}

/** Whether a model's chain holds, checked here: each hash against its text and its parent. */
function useChainHolds(
  model: Id<"models">,
): { holds: boolean; hashed: number; before: number } | null {
  const chain = useQuery(api.commits.chain, { model });
  const [checked, setChecked] = useState<{
    holds: boolean;
    hashed: number;
    before: number;
  } | null>(null);
  useEffect(() => {
    if (chain === undefined) return;
    let gone = false;
    void (async () => {
      let holds = true;
      let hashed = 0;
      let earlier: string | null = null;
      for (const each of chain) {
        if (each.hash === null || each.hashed === null) {
          earlier = null;
          continue;
        }
        hashed++;
        const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(each.hashed));
        const hex = [...new Uint8Array(digest)]
          .map((byte) => byte.toString(16).padStart(2, "0"))
          .join("");
        if (hex !== each.hash || (earlier !== null && !each.hashed.includes(earlier))) {
          holds = false;
        }
        earlier = each.hash;
      }
      if (!gone) setChecked({ holds, hashed, before: chain.length - hashed });
    })();
    return () => {
      gone = true;
    };
  }, [chain]);
  return checked;
}

/** The first words of the sentence where every hash holds. */
const UNALTERED = "The record is unaltered:";

/** What the check of the record found, in one sentence, in plain words. */
function holdsWords(holds: { holds: boolean; hashed: number; before: number } | null): string {
  if (holds === null) return "Checking the record, here in your browser.";
  if (!holds.holds) {
    return "The record does not check: a commit no longer matches what was written down when it was made. Ask your agent for the log, and read where it breaks.";
  }
  const these = (count: number) =>
    count === 1 ? "This commit was" : `These ${count} commits were`;
  if (holds.hashed === 0) {
    return holds.before > 0
      ? `${these(holds.before)} made before LobotoRoboto sealed each commit, so there is nothing to check yet. Every new commit is sealed and linked to the one before.`
      : "No commits yet: the record begins at the model as it was cloned.";
  }
  const all =
    holds.hashed === 1
      ? `${UNALTERED} its one sealed commit checks out, here in your browser.`
      : `${UNALTERED} ${holds.before > 0 ? "the" : "all"} ${holds.hashed} sealed commits check out, here in your browser.`;
  return holds.before > 0
    ? `${all} ${some(holds.before, "earlier commit was", "earlier commits were")} made before LobotoRoboto sealed each commit.`
    : all;
}

/** A model's audit: whether its record is unaltered, the reports shared, and the log as a file. */
export function RepoAudit({ model }: { model: Id<"models"> }) {
  const listed = useListed(model);
  const holds = useChainHolds(model);
  const reports = useQuery(api.reports.mine, { model });
  if (!listed) return null;
  const live = (reports ?? []).filter((each) => each.off === null);
  return (
    <Card role="region" className="gap-0 py-0" aria-label="Audit">
      {holds?.holds && holds.hashed > 0 ? (
        // Green where every hash holds: its first words stand as the head's title.
        <CardHeader className="flex items-start gap-3 border-b bg-success-muted px-4 py-3 text-base text-foreground">
          <p>
            <span className="font-medium text-success">{UNALTERED}</span>
            {holdsWords(holds).slice(UNALTERED.length)}
          </p>
        </CardHeader>
      ) : (
        <CardHeader className={HEAD_ROW}>
          <p>{holdsWords(holds)}</p>
        </CardHeader>
      )}
      {live.length > 0 ? (
        <ul className="grid" aria-label="Change reports shared">
          {live.map((each) => (
            <li
              key={each.id}
              className="border-b border-border px-4 py-3 text-base text-foreground"
            >
              A change report of{" "}
              {shortHash(each.hash) ? `commit ${shortHash(each.hash)}` : "a commit"}
              {each.words ? ", with your words" : ""}, shared {clock(each.at)}.{" "}
              <Goes
                href={`/report/${each.id}`}
                className="font-medium text-info underline-offset-4 hover:underline"
              >
                Open the report
              </Goes>
            </li>
          ))}
        </ul>
      ) : (
        <p className="border-b border-border px-4 py-3 text-base text-foreground">
          No change report shared. Ask your agent:{" "}
          <q>Share a change report of the latest commit.</q>
        </p>
      )}
      <CardFooter className="min-h-11 rounded-none border-t-0 bg-transparent px-4 py-2 text-[0.8125rem] text-muted-foreground">
        <span>
          For the log as a file, ask your agent: <q>Export the log of {listedAs(listed)}.</q>
        </span>
      </CardFooter>
    </Card>
  );
}
