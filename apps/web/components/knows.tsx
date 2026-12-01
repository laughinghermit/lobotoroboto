"use client";

// What the model learned: one event of its history, at the newest end, where what stands now
// is told. Its line opens in place (the UI SDK's collapsible) onto the UI SDK's tree: each
// data set its commits learned from, forgot or kept doing as it did, and the commits that
// used it. The same for every kind of model. Names and hashes only: never a test's words and
// never what the model gave. How its tests stand is said once, at the head of the page. It is
// made by the same records as the knowledge bundle that the agent hands over with `log`
// (`@lobotoroboto/convex/knows`).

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
import type { ReactNode } from "react";
import { Moment } from "@/components/history";
import { Chevron } from "@/components/icons";
import * as L from "@/components/looks";
import { some } from "@/lib/signed";

type Map = NonNullable<FunctionReturnType<typeof api.graphs.map>>;
type Used = Map["data"][number]["commits"][number];

/** A commit, as a person reads it: "commit abc1234". */
const commitOf = (hash: string | null) => (hash ? `commit ${hash}` : "a commit");

/** What a commit did with a data set, in words a person reads. */
const DID: Record<Used["role"], string> = {
  learned: "learned from it",
  forgot: "forgot it",
  kept: "kept doing it as it did",
  shrunk: "was shrunk for it",
};

/** What one commit did with a data set, and whether it still stands. */
const usedLine = (used: Used) =>
  `${DID[used.role]} in ${commitOf(used.hash)}${used.reverted ? " (reverted)" : ""}`;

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

export function KnowsMap({ map }: { map: Map }) {
  if (map.data.length === 0) return null;
  const dataValue = (repo: string) => `data:${repo}`;
  // The tree is given its whole hierarchy, so its keys know every row, shut ones too.
  const items: TreeItemData[] = map.data.map((data) => ({
    value: dataValue(data.repo),
    label: data.repo,
    ...(data.commits.length > 1
      ? {
          children: data.commits.map((used) => ({
            value: `${dataValue(data.repo)}:${used.commit}:${used.role}`,
            label: commitOf(used.hash),
          })),
        }
      : {}),
  }));
  return (
    <Moment kind="plain" who="agent">
      <Collapsible>
        <div className={L.entry}>
          <TimelineTitle className={L.entryTitle}>
            <CollapsibleTrigger className={`${L.foldInHistory} ${L.foldInk.inherit}`}>
              <span className={L.foldInk.tap}>What it learned</span>
              {`: ${some(map.data.length, "data set", "data sets")}`}
              <Chevron className={L.turnsInHistory} />
            </CollapsibleTrigger>
          </TimelineTitle>
        </div>
        <CollapsiblePanel className={L.inside}>
          <Tree aria-label="Data sets" mode="none" items={items} className={L.tree}>
            {map.data.map((data) => {
              const [only] = data.commits;
              return (
                <TreeItem key={data.repo} value={dataValue(data.repo)}>
                  <Row branch={data.commits.length > 1} name={data.repo}>
                    {only && data.commits.length === 1
                      ? usedLine(only)
                      : `used in ${some(data.commits.length, "commit", "commits")}`}
                  </Row>
                  {data.commits.length > 1 ? (
                    <TreeGroup className={L.inside}>
                      {data.commits.map((used) => (
                        <TreeItem
                          key={`${used.commit}:${used.role}`}
                          value={`${dataValue(data.repo)}:${used.commit}:${used.role}`}
                        >
                          <Row branch={false} name={commitOf(used.hash)}>
                            {DID[used.role]}
                            {used.reverted ? " (reverted)" : ""}
                          </Row>
                        </TreeItem>
                      ))}
                    </TreeGroup>
                  ) : null}
                </TreeItem>
              );
            })}
          </Tree>
        </CollapsiblePanel>
      </Collapsible>
    </Moment>
  );
}
