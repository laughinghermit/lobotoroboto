"use client";

// What the model knows: one event of its history, at the newest end, where what stands now
// is told. Its line opens in place (the UI SDK's collapsible) onto the UI SDK's tree: each
// subject of the person's facts with how the model answers them, counted, and the commits
// that changed it or were checked against it; then the data sets the model learned from.
// Names, hashes and counts only, as a test run's output is: never a fact's sentence and
// never an answer of the model. It is made by the same outline as the knowledge bundle that
// the agent hands over with `log` (`@lobotoroboto/convex/knows`).

import type { api } from "@lobotoroboto/convex/api";
import { Collapsible, CollapsiblePanel, CollapsibleTrigger } from "@ui-sdk/react/collapsible";
import { TimelineTitle } from "@ui-sdk/react/timeline";
import {
  Tree,
  TreeGroup,
  TreeItem,
  type TreeItemData,
  TreeItemIndicator,
  TreeItemLabel,
} from "@ui-sdk/react/tree";
import type { FunctionReturnType } from "convex/server";
import { Fragment, type ReactNode } from "react";
import { Moment } from "@/components/history";
import { Chevron } from "@/components/icons";
import * as L from "@/components/looks";
import { some } from "@/lib/signed";
import { day } from "@/lib/words";

type Map = NonNullable<FunctionReturnType<typeof api.graphs.map>>;
type Subject = Map["subjects"][number];
type Named = Map["data"][number]["commits"][number];

/** A commit, as a person reads it: "Commit abc1234". */
const commitOf = (hash: string | null) => (hash ? `Commit ${hash}` : "A commit");

/** What a commit did with a data set, in a verb a person reads. */
function usedTo(commit: Named): string {
  if (commit.forgetting) return "make it forget";
  if (commit.kind === "shrink") return "shrink it";
  return "fine-tune";
}

/** Words joined by the quiet dot the history uses. */
function joined(parts: ReactNode[]): ReactNode {
  return parts.map((part, index) => (
    // The parts are a fixed few words in a fixed order.
    // biome-ignore lint/suspicious/noArrayIndexKey: their order never changes
    <Fragment key={index}>
      {index > 0 ? " · " : null}
      {part}
    </Fragment>
  ));
}

/** How a commit's checks went, and what came of it after. */
function afterwards(commit: Named): ReactNode[] {
  const parts: ReactNode[] = [];
  if (commit.checks) {
    const all = commit.checks.passed === commit.checks.of;
    parts.push(
      <span className={all ? L.valGood : L.valOff}>
        {commit.checks.of === 1
          ? all
            ? "its check passed"
            : "its check failed"
          : `passed ${commit.checks.passed} of ${commit.checks.of} checks`}
      </span>,
    );
  }
  if (commit.reverted) {
    parts.push(`later reverted${commit.revertedBy ? ` (Commit ${commit.revertedBy})` : ""}`);
  }
  if (commit.refusesLess) parts.push("made it refuse less");
  return parts;
}

/** How the model answers a subject's facts, counted: green as they say, amber otherwise. */
function counts(subject: Subject): ReactNode[] {
  const parts: ReactNode[] = [subject.facts === 1 ? "1 fact" : `${subject.facts} of your facts`];
  if (subject.verified > 0) {
    parts.push(<span className={L.valGood}>{subject.verified} answered correctly</span>);
  }
  if (subject.contradicted > 0) {
    parts.push(<span className={L.valOff}>{subject.contradicted} answered differently</span>);
  }
  if (subject.unknown > 0) parts.push(`${subject.unknown} not settled`);
  if (subject.disputed > 0) parts.push(`${subject.disputed} disputed`);
  if (subject.notAsked > 0) parts.push(`${subject.notAsked} not checked yet`);
  if (subject.commits.length === 0) parts.push("no change affected it");
  return parts;
}

/** One row of the tree: the turning mark where it opens, its name, and what it says. */
function Row({ branch, name, children }: { branch: boolean; name: string; children: ReactNode }) {
  return (
    <TreeItemLabel className={L.treeRow}>
      {branch ? (
        <TreeItemIndicator className={L.treeTurns}>
          <Chevron className={L.wayMark} />
        </TreeItemIndicator>
      ) : (
        <span className={L.treeSpace} />
      )}
      <span className={L.treeName}>{name}</span>
      <span className={L.grow}>{children}</span>
    </TreeItemLabel>
  );
}

/** The header's plain words after "What the model knows". */
function headWords(map: Map): string {
  if (map.facts === 0) {
    return map.data.length === 0
      ? ": none of your facts yet"
      : `: none of your facts yet · learned from ${some(map.data.length, "data set", "data sets")}`;
  }
  const against = `against your ${some(map.facts, "fact", "facts")}`;
  if (map.readAt === null) return `: not checked yet ${against}`;
  return `, checked ${day(map.readAt)} ${against}${map.current ? "" : ", before the newest change"}`;
}

export function KnowsMap({ map }: { map: Map }) {
  const wrong = map.subjects.some((subject) => subject.contradicted > 0);
  const subjectValue = (subject: Subject) => `subject:${subject.key}`;
  const dataValue = (repo: string) => `data:${repo}`;
  // Each tree is given its whole hierarchy, so its keys know every row, shut ones too.
  const subjectItems: TreeItemData[] = map.subjects.map((subject) => ({
    value: subjectValue(subject),
    label: subject.title,
    ...(subject.commits.length > 0
      ? {
          children: subject.commits.map((commit) => ({
            value: `${subjectValue(subject)}:${commit.commit}`,
            label: commitOf(commit.hash),
          })),
        }
      : {}),
  }));
  const dataItems: TreeItemData[] = map.data.map((data) => ({
    value: dataValue(data.repo),
    label: data.repo,
    ...(data.commits.length > 1
      ? {
          children: data.commits.map((commit) => ({
            value: `${dataValue(data.repo)}:${commit.commit}`,
            label: commitOf(commit.hash),
          })),
        }
      : {}),
  }));
  return (
    <Moment kind={wrong ? "found" : "plain"} who="agent">
      <Collapsible>
        <div className={L.entry}>
          <TimelineTitle className={L.entryTitle}>
            <CollapsibleTrigger className={`${L.foldInHistory} ${L.foldInk.inherit}`}>
              <span className={L.foldInk.tap}>What the model knows</span>
              {headWords(map)}
              <Chevron className={L.turnsInHistory} />
            </CollapsibleTrigger>
          </TimelineTitle>
        </div>
        <CollapsiblePanel className={L.inside}>
          {map.subjects.length > 0 ? <p className={L.labelIn}>Subjects</p> : null}
          {map.subjects.length > 0 ? (
            <Tree
              aria-label="Subjects"
              mode="none"
              items={subjectItems}
              defaultExpanded={map.subjects[0] ? [subjectValue(map.subjects[0])] : []}
              className={L.tree}
            >
              {map.subjects.map((subject) => (
                <TreeItem key={subject.key} value={subjectValue(subject)}>
                  <Row branch={subject.commits.length > 0} name={subject.title}>
                    {joined(counts(subject))}
                  </Row>
                  {subject.commits.length > 0 ? (
                    <TreeGroup className={L.inside}>
                      {subject.commits.map((commit) => (
                        <TreeItem
                          key={commit.commit}
                          value={`${subjectValue(subject)}:${commit.commit}`}
                        >
                          <Row branch={false} name={commitOf(commit.hash)}>
                            {joined([
                              commit.changed ? "changed this" : "was checked against this",
                              ...afterwards(commit),
                            ])}
                          </Row>
                        </TreeItem>
                      ))}
                    </TreeGroup>
                  ) : null}
                </TreeItem>
              ))}
            </Tree>
          ) : null}
          {map.data.length > 0 ? <p className={L.labelIn}>Data sets</p> : null}
          {map.data.length > 0 ? (
            <Tree aria-label="Data sets" mode="none" items={dataItems} className={L.tree}>
              {map.data.map((data) => {
                const [only] = data.commits;
                return (
                  <TreeItem key={data.repo} value={dataValue(data.repo)}>
                    <Row branch={data.commits.length > 1} name={data.repo}>
                      {only && data.commits.length === 1
                        ? `used to ${usedTo(only)} in ${commitOf(only.hash)}${only.reverted ? " (reverted)" : ""}`
                        : `used in ${some(data.commits.length, "commit", "commits")}`}
                    </Row>
                    {data.commits.length > 1 ? (
                      <TreeGroup className={L.inside}>
                        {data.commits.map((commit) => (
                          <TreeItem
                            key={commit.commit}
                            value={`${dataValue(data.repo)}:${commit.commit}`}
                          >
                            <Row branch={false} name={commitOf(commit.hash)}>
                              {`used to ${usedTo(commit)}${commit.reverted ? " (reverted)" : ""}`}
                            </Row>
                          </TreeItem>
                        ))}
                      </TreeGroup>
                    ) : null}
                  </TreeItem>
                );
              })}
            </Tree>
          ) : null}
        </CollapsiblePanel>
      </Collapsible>
    </Moment>
  );
}
