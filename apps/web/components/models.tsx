"use client";

// Models, as a code host shows repositories (the owner, 2026-12-03: "work like it's a repo";
// "the repos are the AI"; "simple and intuitive"). The list: one row a model, across the page,
// grouped by whose repository on Hugging Face it comes from. A model's page: its name and one
// sentence of how it stands, then a main column with three tabs on the page (Commits,
// Branches, Audit), the UI SDK's tabs as links, as the bar's are, and an About column at its
// right of labelled rows (under the header in a narrow window). The address says which tab,
// and moving between them never redraws the header. Moving around answers nothing, so all of
// it is ink. Every part keeps its room while its records arrive, so nothing moves.

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import { GIT, shortHash } from "@lobotoroboto/tools/git";
import { Tabs, TabsIndicator, TabsList, TabsPanel, TabsTab } from "@ui-sdk/react/tabs";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { type ReactNode, useEffect, useState } from "react";
import { StateMark } from "@/components/chain";
import { Goes } from "@/components/goes";
import { WhereItRuns } from "@/components/gpu";
import { Glyph } from "@/components/icons";
import { Learned } from "@/components/knows";
import * as L from "@/components/looks";
import { Head, Page } from "@/components/page";
import { Title, useWindow, Waiting } from "@/components/shell";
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

/** A time, said relatively, its whole date where the pointer rests. */
function When({ at }: { at: number }) {
  return (
    <time className={L.when} dateTime={new Date(at).toISOString()} title={whole(at)}>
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
      <Page reads>
        <Title where="Models" />
        <Head title="No models yet" />
        <p className={L.say}>
          Your models appear here as your agent works on them. <Link href="/">Home</Link> says how
          to connect it.
        </p>
      </Page>
    );
  }
  const groups = groupsOf(models, name);
  return (
    <Page>
      <Title where="Models" />
      <Head title="Models" />
      <nav aria-label="Your models" className={L.repos}>
        {groups.map((group, at) => (
          <div key={group.owner} className={L.listGroup}>
            {groups.length > 1 ? (
              <p id={`owner-${at}`} className={L.listOwner}>
                {group.owner}
              </p>
            ) : null}
            <ul
              aria-labelledby={groups.length > 1 ? `owner-${at}` : undefined}
              className={L.repoList}
            >
              {group.models.map((each) => {
                const { mark, says } = markOf(each.stands);
                const tests = testsWords(each.tests);
                return (
                  <li key={each.id} className={L.holds}>
                    <Goes
                      href={`/models/${each.id}`}
                      className={L.repo}
                      title={each.name ?? each.repo}
                    >
                      <StateMark mark={mark} />
                      <span className={L.repoName}>
                        <span className={L.repoModel}>{listedAs(each)}</span>
                        <span className={L.repoFrom}>
                          {each.name !== null
                            ? `a ${GIT.branch} of ${short(each.repo)}`
                            : ownerOf(each.repo)}
                        </span>
                      </span>
                      {says ? (
                        <span className={mark === "waits" ? L.modelSaysYou : L.modelSaysLook}>
                          {says}
                        </span>
                      ) : null}
                      <span className={L.repoSays}>
                        {[
                          each.commits === 0
                            ? "no commits yet"
                            : some(each.commits, "commit", "commits"),
                          tests ?? "no tests yet",
                        ].join(" · ")}
                      </span>
                      <When at={each.at} />
                    </Goes>
                  </li>
                );
              })}
            </ul>
          </div>
        ))}
      </nav>
      <p className={L.nextStepLine}>
        To add a model, tell your agent: <q>Clone Qwen/Qwen3-0.6B from Hugging Face.</q>
      </p>
    </Page>
  );
}

/** The tabs of a model's page, each by the end of its address. */
const TABS = [
  { value: "commits", name: "Commits", end: "", glyph: "commit" },
  { value: "branches", name: "Branches", end: "/branches", glyph: "branch" },
  { value: "audit", name: "Audit", end: "/audit", glyph: "audit" },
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
      <Page reads>
        <Title where="Models" />
        <Head title="That model is not here" />
        <p className={L.say}>
          It may have been removed. <Link href="/models">Your models</Link> are listed there.
        </p>
      </Page>
    );
  }
  // A tab's count beside its name, as a code host's: none where there is none, and its room
  // held while the records arrive.
  const counted: Record<string, number | undefined> = {
    commits: commits?.filter((each) => each.kind !== "copy").length,
    branches: branches?.length,
  };
  return (
    <div className={L.repoPage}>
      <Title where={listedAs(listed)} />
      <RepoHead listed={listed} />
      <div className={L.repoBody}>
        <About listed={listed} />
        <Tabs
          value={tabs_.value}
          onValueChange={tabs_.onValueChange}
          render={<div className={L.repoTabs} />}
        >
          <TabsList aria-label="This model" className={L.repoTabList}>
            {TABS.map((tab) => {
              const count = counted[tab.value];
              return (
                <TabsTab
                  key={tab.value}
                  value={tab.value}
                  render={<Link href={`/models/${model}${tab.end}`} />}
                  className={L.tab}
                >
                  <Glyph of={tab.glyph} className={L.tabGlyph} />
                  {tab.name}
                  {tab.value !== "audit" && count === undefined ? (
                    <span className={L.counterWaits} aria-hidden="true">
                      0
                    </span>
                  ) : count ? (
                    <span className={L.counter}>
                      <span className="sr-only">, </span>
                      {count}
                    </span>
                  ) : null}
                </TabsTab>
              );
            })}
            <TabsIndicator className={L.indicator} />
          </TabsList>
          <TabsPanel value={shown} className={L.tabPanel}>
            {children}
          </TabsPanel>
        </Tabs>
      </div>
    </div>
  );
}

/** A model's page while it arrives: the header's and the About column's room, held, still. */
function RepoWaiting() {
  return (
    <div className={L.repoPage} aria-busy="true">
      <span className="sr-only" role="status">
        Loading
      </span>
      <span className={L.repoHeadWaits} aria-hidden="true" />
      <span className={L.waitingRows} aria-hidden="true">
        <span className={L.waitingRow} />
        <span className={L.waitingRow} />
        <span className={L.waitingRow} />
      </span>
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
    <section className={L.repoHead} aria-label="This model">
      <h1 className={L.repoTitle} title={listed.name ?? listed.repo}>
        {listedAs(listed)}
      </h1>
      {/* Its room is held while the records arrive: a space of the line's own height. */}
      {/* What waits for the person is said first; on another tab it leads to Commits. */}
      <p className={L.repoStands}>
        {waits ? (
          <>
            {elsewhere ? (
              <Link className={L.way} href={`/models/${model}`}>
                {waits}
              </Link>
            ) : (
              waits
            )}{" "}
          </>
        ) : null}
        {proof === undefined ? "\u00a0" : standsLine(proof)}
      </p>
      <WhereItRuns model={model} />
    </section>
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
  const waits = "\u00a0";
  const kind = one ? kindOfModel(one.classes, one.family) : null;
  const tags = (commits ?? []).flatMap((each) =>
    each.tags.map((tag) => ({ tag, hash: shortHash(each.hash) })),
  );
  return (
    <aside className={L.repoAboutPane} aria-label="About this model">
      <h2 className={L.aboutTitle}>About</h2>
      <dl className={L.aboutRows}>
        <dt className={L.aboutName}>Type</dt>
        <dd className={L.aboutValue}>{one === undefined ? waits : (kind ?? "not named")}</dd>
        <dt className={L.aboutName}>Parameters</dt>
        <dd className={L.aboutValue}>
          {one === undefined ? waits : one?.parameters ? parametersOf(one.parameters) : "not said"}
        </dd>
        <dt className={L.aboutName}>Size</dt>
        <dd className={L.aboutValue}>{megabytes(listed.size)}</dd>
        <dt className={L.aboutName}>License</dt>
        <dd className={L.aboutValue}>
          {listed.license ? licenseName(listed.license) : "none named"}
        </dd>
        <dt className={L.aboutNameWide}>
          {listed.name !== null
            ? `A ${GIT.branch} of ${short(listed.repo)}, cloned from`
            : "Cloned from"}
        </dt>
        <dd className={L.aboutValueWide}>
          <span className={L.named}>{listed.repo}</span>
          {one ? (
            <>
              {" "}
              <span className={L.aboutAt}>
                at <span className={L.chip}>{shortHash(one.revision)}</span>
              </span>
            </>
          ) : null}
        </dd>
        {map && map.data.length > 0 ? (
          <>
            <dt className={L.aboutNameWide}>Learned from</dt>
            <dd className={L.aboutValueWide}>
              <Learned map={map} />
            </dd>
          </>
        ) : null}
        {tags.length > 0 ? (
          <>
            <dt className={L.aboutNameWide}>Tags</dt>
            <dd className={L.aboutTags}>
              {tags.map((each) => (
                <span key={each.tag} className={L.aboutTag}>
                  <span className={L.tagPill}>{each.tag}</span>
                  <span className="sr-only"> at </span>
                  <span className={L.chip}>{each.hash ?? "a commit"}</span>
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
    <div className={L.repoPartList}>
      {branches.length === 0 ? (
        <p className={L.hint}>
          No {GIT.branch}es yet. Ask your agent: <q>Start a branch of this model called try.</q>
        </p>
      ) : (
        <div className={L.panel}>
          <div className={L.panelHead}>{some(branches.length, GIT.branch, `${GIT.branch}es`)}</div>
          <ul className={L.panelList} aria-label={`${GIT.branch}es`}>
            {branches.map((each) => (
              <li key={each.id} className={L.holds}>
                <Goes href={`/models/${each.id}`} className={L.repo}>
                  <StateMark mark={each.merged ? "ok" : null} />
                  <span className={L.repoName}>
                    <span className={L.repoModel}>{each.name}</span>
                  </span>
                  <span className={L.repoSays}>
                    {some(each.ahead, "commit", "commits")} ahead,{" "}
                    {each.merged ? "merged" : "not merged"}
                  </span>
                  <When at={each.at} />
                </Goes>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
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

/** What the check of the record found, in one sentence. */
function holdsWords(holds: { holds: boolean; hashed: number; before: number } | null): string {
  if (holds === null) return "Checking the record here, in your browser.";
  if (!holds.holds) {
    return "The record does not check: a commit's hash does not match what it holds. Ask your agent for the log, and read where it breaks.";
  }
  const these = (count: number) =>
    count === 1 ? "This commit was" : `These ${count} commits were`;
  if (holds.hashed === 0) {
    return holds.before > 0
      ? `${these(holds.before)} made before LobotoRoboto hashed commits, so there is nothing to check yet. Every new commit is hashed and chained.`
      : "No commits yet: the record begins at the model as it was cloned.";
  }
  const all = `${UNALTERED} the hashes of ${holds.before > 0 ? "the" : "all"} ${some(holds.hashed, "commit", "commits")} check out, here in your browser.`;
  return holds.before > 0
    ? `${all} ${some(holds.before, "earlier commit was", "earlier commits were")} made before LobotoRoboto hashed commits.`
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
    <div className={L.repoPartList}>
      <section className={L.panel} aria-label="Audit">
        {holds?.holds && holds.hashed > 0 ? (
          // Green where every hash holds: its first words stand as the head's title.
          <div className={L.holdsHead}>
            <p>
              <span className={L.holdsBannerTitle}>{UNALTERED}</span>
              {holdsWords(holds).slice(UNALTERED.length)}
            </p>
          </div>
        ) : (
          <div className={L.panelHead}>
            <p>{holdsWords(holds)}</p>
          </div>
        )}
        {live.length > 0 ? (
          <ul className={L.auditRows} aria-label="Change reports shared">
            {live.map((each) => (
              <li key={each.id} className={L.auditRow}>
                A change report of{" "}
                {shortHash(each.hash) ? `commit ${shortHash(each.hash)}` : "a commit"}
                {each.words ? ", with your words" : ""}, shared {clock(each.at)}.{" "}
                <Goes href={`/report/${each.id}`} className={L.way}>
                  Open the report
                </Goes>
              </li>
            ))}
          </ul>
        ) : (
          <p className={L.auditRow}>
            No change report shared. Ask your agent:{" "}
            <q>Share a change report of the latest commit.</q>
          </p>
        )}
        <p className={L.panelFoot}>
          <span>
            For the log as a file, ask your agent: <q>Export the log of {listedAs(listed)}.</q>
          </span>
        </p>
      </section>
    </div>
  );
}
