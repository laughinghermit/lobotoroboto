// @vitest-environment jsdom
//
// The window's moving parts hold their accessibility patterns, checked by the UI SDK's own
// `checkPattern` (roles, names, states, the references between parts and the keys): a model's
// tabs, the tree of what a model learned from, a fold that opens in place, and a commit's row.
// Each is the window's own part, drawn with its props, without the records behind it.

import { checkPattern, settle } from "@ui-sdk/core/testing";
import { Timeline } from "@ui-sdk/react/timeline";
import { act, type ReactNode, useState } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, describe, expect, it } from "vitest";
import { CommitNode } from "../components/chain";
import { FoldWords, InHistory } from "../components/history";
import { Learned } from "../components/knows";
import { Collapsible, CollapsibleContent } from "../components/ui/collapsible";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "../components/ui/tabs";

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
 * A model's tabs as its page draws them: a named list of links, one panel. The page's value
 * follows the address a link moves to; here, with no router, it follows the tab.
 */
function ModelTabs() {
  const tabs = ["commits", "branches", "audit"];
  const [value, setValue] = useState<string | null>("commits");
  return (
    <Tabs value={value} onValueChange={setValue}>
      <TabsList variant="line" aria-label="This model">
        {tabs.map((tab) => (
          <TabsTrigger key={tab} value={tab} render={<a href={`/models/m/${tab}`} />}>
            {tab}
          </TabsTrigger>
        ))}
      </TabsList>
      <TabsContent value={value ?? ""}>The page.</TabsContent>
    </Tabs>
  );
}

type Map = Parameters<typeof Learned>[0]["map"];

const learned = {
  data: [
    {
      repo: "Salesforce/wikitext",
      commits: [
        { commit: "c1", hash: "a1b2c3d", role: "learned", reverted: false },
        { commit: "c2", hash: "e4f5a6b", role: "kept", reverted: true },
      ],
    },
    {
      repo: "tatsu-lab/alpaca",
      commits: [{ commit: "c3", hash: "9c8d7e6", role: "learned", reverted: false }],
    },
  ],
} as unknown as Map;

describe("the window's moving parts hold their patterns", () => {
  it("a model's tabs", async () => {
    const page = await drawn(<ModelTabs />);
    await checkPattern(page, "tabs");
    expect(page.querySelector('[role="tablist"]')?.getAttribute("aria-label")).toBe("This model");
  });

  it("the tree of the data sets a model learned from", async () => {
    const page = await drawn(<Learned map={learned} />);
    await checkPattern(page, "tree");
    const tree = page.querySelector('[role="tree"]');
    expect(tree?.getAttribute("aria-label")).toBe("Data sets");
    // Names first, then what each commit did with it, in words; a reverted one says so.
    expect(tree?.textContent).toContain("Salesforce/wikitext");
    expect(tree?.textContent).toContain("used in 2 commits");
    expect(tree?.textContent).toContain("learned from it in commit 9c8d7e6");
  });

  it("a fold that opens in place, as a sheet's details do", async () => {
    const page = await drawn(
      <Collapsible>
        <FoldWords apart>Details</FoldWords>
        <CollapsibleContent>How the change went.</CollapsibleContent>
      </Collapsible>,
    );
    await checkPattern(page, "disclosure");
    const trigger = page.querySelector("button");
    expect(trigger?.textContent).toBe("Details");
    expect(trigger?.getAttribute("aria-expanded")).toBe("false");
    // Shut, it holds nothing: what it opens is not in the page until it is opened.
    expect(page.textContent).not.toContain("How the change went.");
  });

  it("a commit's row, a group named by its hash and sentence, that opens in place", async () => {
    const page = await drawn(
      <InHistory.Provider value>
        <Timeline aria-label="Commits">
          <CommitNode
            row
            hash="3e68754"
            did="Teach it the way an encyclopedia is written"
            proof={[{ mark: "ok", words: "3 tests pass" }]}
            at={Date.now()}
          >
            You asked.
          </CommitNode>
        </Timeline>
      </InHistory.Provider>,
    );
    await checkPattern(page, "disclosure");
    const group = page.querySelector('[role="group"]');
    const name = document.getElementById(group?.getAttribute("aria-labelledby") ?? "");
    // Its name is the hash and the sentence alone, without its status and its time.
    expect(name?.textContent).toBe("3e68754 Teach it the way an encyclopedia is written");
    expect(group?.textContent).toContain("3 tests pass");
  });
});
