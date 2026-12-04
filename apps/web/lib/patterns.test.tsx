// @vitest-environment jsdom
//
// The window's moving parts hold their accessibility patterns, checked by the UI SDK's own
// `checkPattern` (roles, names, states, the references between parts and the keys): the bar's
// tabs and a model's tabs, the tree of what a model learned from, and a fold that opens in place.
// Each is drawn here as the window draws it, with its parts, names and props, without the records
// behind it.

import { checkPattern, settle } from "@ui-sdk/core/testing";
import { Collapsible, CollapsiblePanel, CollapsibleTrigger } from "@ui-sdk/react/collapsible";
import { Tabs, TabsIndicator, TabsList, TabsPanel, TabsTab } from "@ui-sdk/react/tabs";
import { Tree, TreeGroup, TreeItem, TreeItemLabel } from "@ui-sdk/react/tree";
import { act, type ReactNode, useState } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, describe, it } from "vitest";
import * as L from "../components/looks";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
Element.prototype.getAnimations ??= () => [];

let gone: (() => void) | null = null;
afterEach(() => {
  gone?.();
  gone = null;
});

/** Draws `what` into the page and waits for it to settle; the element around it comes back. */
async function drawn(what: ReactNode): Promise<HTMLElement> {
  const holder = document.createElement("div");
  document.body.append(holder);
  const root = createRoot(holder);
  await act(async () => {
    root.render(what);
  });
  await act(settle);
  gone = () => {
    act(() => root.unmount());
    holder.remove();
  };
  return holder;
}

/**
 * Route tabs as the bar and a model's page draw them: a named list of links, one panel. The
 * window's value follows the address a link moves to; here, with no router, it follows the tab.
 */
function RouteTabs({ name, tabs }: { name: string; tabs: string[] }) {
  const [value, setValue] = useState<string | null>(tabs[0] ?? null);
  return (
    <Tabs value={value} onValueChange={setValue}>
      <TabsList aria-label={name}>
        {tabs.map((tab) => (
          <TabsTab key={tab} value={tab} render={<a href={`/${tab}`} />} className={L.tab}>
            {tab}
          </TabsTab>
        ))}
        <TabsIndicator className={L.indicator} />
      </TabsList>
      <TabsPanel value={value ?? ""}>The page.</TabsPanel>
    </Tabs>
  );
}

describe("the window's moving parts hold their patterns", () => {
  it("the bar's tabs", async () => {
    await checkPattern(
      await drawn(<RouteTabs name="Pages" tabs={["models", "guide", "settings"]} />),
      "tabs",
    );
  });

  it("a model's tabs", async () => {
    await checkPattern(
      await drawn(<RouteTabs name="This model" tabs={["commits", "branches", "audit"]} />),
      "tabs",
    );
  });

  it("the tree of the data sets a model learned from", async () => {
    await checkPattern(
      await drawn(
        <Tree aria-label="Data sets" mode="none">
          <TreeItem value="wikitext">
            <TreeItemLabel>Salesforce/wikitext, used in 2 commits</TreeItemLabel>
            <TreeGroup>
              <TreeItem value="wikitext:a">
                <TreeItemLabel>a1b2c3d, taught</TreeItemLabel>
              </TreeItem>
              <TreeItem value="wikitext:b">
                <TreeItemLabel>e4f5a6b, kept</TreeItemLabel>
              </TreeItem>
            </TreeGroup>
          </TreeItem>
          <TreeItem value="alpaca">
            <TreeItemLabel>tatsu-lab/alpaca, taught in 9c8d7e6</TreeItemLabel>
          </TreeItem>
        </Tree>,
      ),
      "tree",
    );
  });

  it("a fold that opens in place, as a commit's row and its details do", async () => {
    await checkPattern(
      await drawn(
        <Collapsible>
          <CollapsibleTrigger className={L.foldRow}>Details</CollapsibleTrigger>
          <CollapsiblePanel className={`${L.opens} ${L.inside}`}>
            How the change went.
          </CollapsiblePanel>
        </Collapsible>,
      ),
      "disclosure",
    );
  });

  it("a commit's row, a group named by its hash and sentence, that opens in place", async () => {
    await checkPattern(
      await drawn(
        <Collapsible role="group" aria-labelledby="named">
          <CollapsibleTrigger className={L.rowTrigger}>
            <span id="named" className={L.rowSentence}>
              <span className={L.rowHash}>3e68754</span> Teach it the way an encyclopedia is written
            </span>
            <span className={L.rowStatus}>3 tests pass</span>
            <span className={L.whenRow}>just now</span>
          </CollapsibleTrigger>
          <CollapsiblePanel className={`${L.opens} ${L.rowOpen}`}>You asked.</CollapsiblePanel>
        </Collapsible>,
      ),
      "disclosure",
    );
  });
});
