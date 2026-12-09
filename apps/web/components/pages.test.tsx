// @vitest-environment jsdom
import { getFunctionName } from "convex/server";
import { act, type ReactNode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, describe, expect, it, vi } from "vitest";
import { linkNamed, THE_PERSONS } from "@/lib/bridge";

// Settings (docs/the-window.md): the agents let in, the plan, and the account. What is pressed
// there is the person's alone, and marked so; deleting the account is asked of their agent.

const remove = vi.fn(async (_: { agent: string }) => null);
let agents: { id: string; name: string; letInAt: number; usedAt: number | null }[] = [];
vi.mock("convex/react", () => ({ useMutation: () => remove }));
vi.mock("@/lib/live", () => ({
  useQuery: (query: Parameters<typeof getFunctionName>[0]) => {
    const name = getFunctionName(query);
    if (name === "agents:mine") return agents;
    if (name === "agreements:mine") return { agreed: true, at: 0, agreedTo: "3" };
    if (name === "requests:waiting") return [];
    return undefined;
  },
}));
vi.mock("@/lib/auth-client", () => ({ authClient: { signOut: vi.fn() } }));

const { Settings } = await import("./pages");

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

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
  remove.mockClear();
});

describe("Settings", () => {
  it("says how to let an agent in where none is, and the account's three rows", () => {
    agents = [];
    const page = show(<Settings />);
    expect([...page.querySelectorAll("h2")].map((each) => each.textContent)).toEqual([
      "Your agents",
      "Plan and team",
      "Account",
    ]);
    expect(page.textContent).toContain("None yet. Home says how to connect your agent.");
    const signOut = [...page.querySelectorAll("button")].find(
      (each) => each.textContent === "Sign out",
    );
    expect(signOut?.getAttribute("data-agent-confirm")).toBe(THE_PERSONS.signOut);
    // The rules are a link the bridge follows; it says which version the person agreed to.
    const rules = page.querySelector('a[href="/rules"]');
    expect(rules?.textContent).toContain("You agreed to version 3.");
    expect(linkNamed(rules?.textContent ?? "")).toBe(true);
    // Deleting the account has no button: the row says to ask the agent.
    expect(page.textContent).toContain("Delete this account");
    expect(page.textContent).toContain("Ask your agent: its app asks you in a form.");
  });

  it("removes an agent by its own button, which is the person's alone", async () => {
    agents = [{ id: "a1", name: "Claude Code", letInAt: 0, usedAt: null }];
    const page = show(<Settings />);
    const take = page.querySelector<HTMLElement>('button[aria-label="Remove “Claude Code”"]');
    expect(take?.getAttribute("data-agent-confirm")).toBe(THE_PERSONS.remove);
    await act(async () => take?.click());
    expect(remove).toHaveBeenCalledWith({ agent: "a1" });
  });
});
