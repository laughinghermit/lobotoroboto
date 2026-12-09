// @vitest-environment jsdom
import { RULES, RULES_VERSION } from "@lobotoroboto/convex/rulesOfUse";
import { act, type ReactNode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, describe, expect, it, vi } from "vitest";
import { THE_PERSONS } from "@/lib/bridge";

// Agreeing to the rules of use (docs/spec.md, "Consent"), and the sign-in before it: what is the
// person's alone is marked for them, and nothing is agreed before the box is ticked.

const agree = vi.fn(async (_: { version: string }) => null);
vi.mock("convex/react", () => ({
  useMutation: () => agree,
  Authenticated: ({ children }: { children: ReactNode }) => children,
}));
vi.mock("@/lib/live", () => ({ useQuery: () => undefined }));
vi.mock("@/lib/auth-client", () => ({
  authClient: { signOut: vi.fn(), signIn: { social: vi.fn() } },
}));

const { Agree, AGREE_WORDS } = await import("./agree");
const { SignIn } = await import("./first");

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
// The rules' contents follow the reading; jsdom lays nothing out, so nothing is ever in view.
globalThis.IntersectionObserver ??= class {
  observe() {}
  disconnect() {}
} as unknown as typeof IntersectionObserver;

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
  agree.mockClear();
});

function button(within: Element, words: string): HTMLElement {
  const found = [...within.querySelectorAll<HTMLElement>("button")].find(
    (each) => each.textContent?.trim() === words,
  );
  if (!found) throw new Error(`no button "${words}"`);
  return found;
}

describe("agreeing to the rules of use", () => {
  it("shows the rules whole, one checkbox and the two buttons, each marked for the person", () => {
    const page = show(<Agree />);
    expect(page.querySelector("h1")?.textContent).toBe(RULES.title);
    expect(page.querySelectorAll("section h2")).toHaveLength(RULES.parts.length);
    expect(page.textContent).toContain(AGREE_WORDS);
    expect(page.querySelector('[role="checkbox"]')?.getAttribute("data-agent-confirm")).toBe(
      THE_PERSONS.tick,
    );
    expect(button(page, "Agree and continue").getAttribute("data-agent-confirm")).toBe(
      THE_PERSONS.agree,
    );
    expect(button(page, "Sign out").getAttribute("data-agent-confirm")).toBe(THE_PERSONS.signOut);
    // Rendered once: one checkbox, one place to agree.
    expect(page.querySelectorAll('[role="checkbox"]')).toHaveLength(1);
  });

  it("agrees to the version shown only once the box is ticked", async () => {
    const page = show(<Agree />);
    const go = button(page, "Agree and continue");
    expect(go.getAttribute("aria-disabled") ?? go.getAttribute("disabled")).not.toBeNull();
    act(() => go.click());
    expect(agree).not.toHaveBeenCalled();

    act(() => (page.querySelector('[role="checkbox"]') as HTMLElement).click());
    expect(go.getAttribute("aria-disabled")).not.toBe("true");
    expect(go.hasAttribute("disabled")).toBe(false);
    await act(async () => go.click());
    expect(agree).toHaveBeenCalledWith({ version: RULES_VERSION });
  });
});

describe("the sign-in", () => {
  it("is one heading, one button marked for the person, and the link to the rules", () => {
    const page = show(<SignIn />);
    expect([...page.querySelectorAll("h1")].map((each) => each.textContent)).toEqual(["Sign in"]);
    expect(button(page, "Sign in with Hugging Face").getAttribute("data-agent-confirm")).toBe(
      THE_PERSONS.signIn,
    );
    const rules = page.querySelector('a[href="/rules"]');
    expect(rules?.textContent).toBe("rules of use");
    expect(rules?.getAttribute("data-slot")).toBe("button");
  });
});
