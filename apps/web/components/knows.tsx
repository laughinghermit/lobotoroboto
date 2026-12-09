"use client";

// What the model learned, a row of its About column: the UI SDK's tree of each data set its
// commits learned from, forgot or kept doing as it did, by its name, and the commits that used
// it, where more than one did (that row opens in place). The same for every kind of model. Names and hashes only: never a test's words and
// never what the model gave. How its tests stand is said once, at the head of the page. It is
// made by the same records as the knowledge bundle that the agent hands over with `log`
// (`@lobotoroboto/convex/knows`).

import type { api } from "@lobotoroboto/convex/api";
import {
  Tree,
  TreeGroup,
  TreeItem,
  type TreeItemData,
  TreeItemIndicator,
  TreeItemLabel,
} from "@ui-sdk/react/tree";
import type { FunctionReturnType } from "convex/server";
import { ChevronRight } from "lucide-react";
import type { ReactNode } from "react";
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
    <TreeItemLabel className="flex min-w-0 items-baseline gap-2 rounded-md px-1 hover:bg-muted">
      {branch ? (
        <TreeItemIndicator className="flex-none text-muted-foreground transition-transform duration-200 data-expanded:rotate-90 motion-reduce:transition-none">
          <ChevronRight aria-hidden="true" className="size-3.5" />
        </TreeItemIndicator>
      ) : (
        <span className="size-3.5 flex-none" />
      )}
      <span className="grid min-w-0 flex-1">
        <span className="font-mono wrap-anywhere text-foreground">{name}</span>
        <span className="text-muted-foreground">{children}</span>
      </span>
    </TreeItemLabel>
  );
}

export function Learned({ map }: { map: Map }) {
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
    <Tree aria-label="Data sets" mode="none" items={items} className="grid gap-1">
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
              <TreeGroup className="relative mt-1 grid gap-1 border-l border-border pl-4">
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
  );
}
