// @vitest-environment jsdom
import { act, type ReactNode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeAll, describe, expect, it } from "vitest";
import { allow, linkNamed } from "@/lib/bridge";
import { InShell, Loading, OutShell, pageOf, Waiting } from "./shell";

// The window's shell (docs/the-window.md): shadcn's sidebar for a person who is in, a plain
// header for whoever is not, and every way to move a link the UI SDK's bridge can follow.

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

beforeAll(() => {
  // The sidebar asks whether the window is narrow; jsdom has no media queries of its own.
  window.matchMedia ??= ((query: string) => ({
    matches: false,
    media: query,
    onchange: null,
    addEventListener() {},
    removeEventListener() {},
    addListener() {},
    removeListener() {},
    dispatchEvent: () => false,
  })) as typeof window.matchMedia;
});

let root: Root | null = null;

function show(node: ReactNode): HTMLElement {
  const box = document.createElement("div");
  document.body.append(box);
  root = createRoot(box);
  act(() => root?.render(node));
  return box;
}

afterEach(() => {
  act(() => root?.unmount());
  root = null;
  document.body.innerHTML = "";
});

/** The links of a part, by their words, with where each leads. */
function links(within: Element) {
  return [...within.querySelectorAll("a[href]")].map((each) => ({
    words: (each.getAttribute("aria-label") ?? each.textContent ?? "").trim(),
    href: each.getAttribute("href"),
    current: each.getAttribute("aria-current"),
  }));
}

describe("the shell of a person who is in", () => {
  it("is the sidebar: Home as the lockup, then Models, Guide and Settings, and the person", () => {
    const page = show(
      <InShell path="/models/abc" name="ada" waits={false}>
        <p>the page</p>
      </InShell>,
    );
    expect(links(page)).toEqual([
      { words: "LobotoRoboto, home", href: "/", current: null },
      { words: "Models", href: "/models", current: "page" },
      { words: "Guide", href: "/guide", current: null },
      { words: "Settings", href: "/settings", current: null },
    ]);
    expect(page.querySelector('[data-slot="sidebar"]')).not.toBeNull();
    expect(page.querySelector('[data-slot="sidebar-footer"]')?.textContent).toContain("ada");
    expect(page.querySelector("main")?.textContent).toContain("the page");
    expect(page.querySelectorAll("main")).toHaveLength(1);
  });

  it("draws every way to move as a Button that is a link, which the bridge follows", () => {
    show(
      <InShell path="/" name="ada" waits={false}>
        <p>Home</p>
      </InShell>,
    );
    for (const name of ["Models", "Guide", "Settings", "LobotoRoboto, home"]) {
      expect(linkNamed(name)).toBe(true);
      expect(allow({ component: "button", action: "press", label: name })).toBe(true);
    }
    // The sidebar's toggle is a button that does something, never a link: refused.
    expect(linkNamed("Toggle Sidebar")).toBe(false);
    expect(allow({ component: "button", action: "press", label: "Toggle Sidebar" })).toBe(false);
  });

  it("marks Models with a dot, and says so in words, while something waits for the person", () => {
    const page = show(
      <InShell path="/" name="ada" waits>
        <p>Home</p>
      </InShell>,
    );
    const models = [...page.querySelectorAll("a")].find((each) =>
      each.textContent?.startsWith("Models"),
    );
    expect(models?.textContent).toBe("Models, something waits for you");
  });
});

describe("the shell of whoever is not in", () => {
  it("before signing in: a header with the mark alone and the guide's link, and no sidebar", () => {
    const page = show(
      <OutShell path="/" name={null} out>
        <p>Landing</p>
      </OutShell>,
    );
    expect(links(page)).toEqual([
      { words: "LobotoRoboto, home", href: "/", current: "page" },
      { words: "Guide", href: "/guide", current: null },
    ]);
    expect(page.querySelector('[data-slot="sidebar"]')).toBeNull();
    // In the bar the mark stands alone: the name is its label, never written beside it.
    expect(page.querySelector("header")?.textContent).toBe("Guide");
    expect(
      page.querySelector('header a[href="/"] span[aria-hidden="true"].rounded-none'),
    ).not.toBeNull();
  });

  it("before agreeing to the rules: the mark and the person's name, and nothing else to open", () => {
    const page = show(
      <OutShell path="/models" name="ada" out={false}>
        <p>Rules</p>
      </OutShell>,
    );
    expect(links(page).map((each) => each.href)).toEqual(["/"]);
    expect(page.querySelector("header")?.textContent).toContain("ada");
  });
});

describe("while the window waits", () => {
  it("the loading screen is the lockup and a line that says it loads", () => {
    const page = show(<Loading />);
    expect(page.querySelector("main")?.getAttribute("aria-busy")).toBe("true");
    expect(page.textContent).toContain("LobotoRoboto");
    expect(page.querySelector('[aria-label="Loading"]')).not.toBeNull();
  });

  it("a page that waits holds its room and tells a screen reader it loads", () => {
    const page = show(<Waiting />);
    expect(page.querySelector('[role="status"]')?.textContent).toBe("Loading");
    expect(page.firstElementChild?.getAttribute("aria-busy")).toBe("true");
  });
});

describe("which page an address is under", () => {
  it("is the first part of its path, and none for Home, the rules or a model's report", () => {
    expect(pageOf("/models")).toBe("models");
    expect(pageOf("/models/abc/commits/1234567")).toBe("models");
    expect(pageOf("/settings")).toBe("settings");
    expect(pageOf("/")).toBeNull();
    expect(pageOf("/rules")).toBeNull();
    expect(pageOf("/report/sample")).toBeNull();
  });
});
