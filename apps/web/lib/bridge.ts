// An agent in the person's browser may read the window and move through it, by the UI SDK's
// bridge (docs/design.md, "The window"; the owner's word, 2026-12-02: "use UI SDK to its fullest
// agentic potential"). It changes nothing there: the MCP server stays the one way to do
// anything. This rule is the one both doors ask, the bridge's own and the browser's (WebMCP):
// a step may move between tabs, follow a link of the window, open or close what opens in place,
// or look at what a part holds; any other step is refused, and so is every step on a part marked for the person
// (`data-agent-confirm`), whatever it is.

import type { AgentAction, createAgent } from "@ui-sdk/react/agent";

/**
 * What only the person does in the window, each in the sentence the bridge hands an agent that
 * tries (`data-agent-confirm`): the agent is refused, and told to ask them to press it.
 */
export const THE_PERSONS = {
  signIn: "Signs you in with your Hugging Face account. Only you can sign in.",
  signOut: "Signs you out of LobotoRoboto. Only you can sign out.",
  tick: "Says you have read the rules of use and agree to them. Only you can agree.",
  agree: "Agrees to the rules of use. Only you can agree.",
  allow: "Lets this agent work on your models. Only you can let an agent in.",
  refuse: "Answers no to this agent. Only you can answer this.",
  remove: "Removes this agent, so it can no longer work for you. Only you can remove one.",
  subscribe: "Starts a paid plan. Only you can pick a plan.",
} as const;

/**
 * What moving or opening in place is, part by part: the bar's tabs and a model's are chosen
 * by their value; what opens in place opens and closes. Nothing else is named, and what is not
 * named is refused.
 */
const MOVES: Record<string, ReadonlySet<string>> = {
  tabs: new Set(["setValue"]),
  collapsible: new Set(["setOpen", "open", "close", "toggle", "press"]),
  accordion: new Set(["setValue", "open", "close", "toggle", "openAll", "closeAll"]),
  // A tree's branches open and close in place; picking or ticking in it is not moving.
  tree: new Set(["setExpanded", "expand", "collapse"]),
};

/**
 * A name's words without their spaces: the bridge reads the words of a link's parts with a space
 * between them where the page has none.
 */
const plain = (words: string) => words.replace(/\s+/g, "");

/**
 * Whether the button a step names is a link of the window (components/goes.tsx): an `<a>` drawn
 * by the UI SDK's Button with those words, and no button that does something with the same.
 */
export function linkNamed(label: string | undefined): boolean {
  if (!label || typeof document === "undefined") return false;
  const named = (element: Element) =>
    plain(element.getAttribute("aria-label") ?? element.textContent ?? "") === plain(label);
  const parts = [...document.querySelectorAll('[data-slot="button"]')].filter(named);
  return parts.length > 0 && parts.every((part) => part.matches("a[href]"));
}

/** Whether the bridge lets a step run: moving and opening in place only, never the person's. */
export function allow(
  step: Pick<AgentAction, "component" | "action" | "confirm"> & {
    args?: unknown[];
    label?: string | undefined;
  },
  isLink: (label: string | undefined) => boolean = linkNamed,
): boolean {
  if (step.confirm) return false;
  if (step.action === "expect") return true;
  const pressedBy = (step.args?.length ?? 0) > 0;
  // A link of the window is a Button drawn as a link: pressing it, by itself, moves to its page.
  if (step.component === "button" && step.action === "press" && !pressedBy) {
    return isLink(step.label);
  }
  // A press with a button's text finds that button anywhere inside the part, and a tab list
  // wraps a whole page: only a fold's own trigger, pressed without text, opens in place.
  if (step.action === "press" && pressedBy) return false;
  return MOVES[step.component]?.has(step.action) ?? false;
}

let bridge: ReturnType<typeof createAgent> | null = null;

/**
 * The bridge, made once, in the browser, by the shell: an agent in the person's browser reads it
 * as `window.agent` (the UI SDK's own way), and where the browser offers WebMCP its three tools
 * (`snapshot`, `query`, `act`) are registered with the same rule. They only read the window and
 * move through it; the MCP server's own tools are never offered here.
 */
export async function startBridge(): Promise<void> {
  if (bridge) return;
  const { createAgent: make, registerTools } = await import("@ui-sdk/react/agent");
  if (bridge) return;
  const only = (step: AgentAction) => allow(step);
  bridge = make({ allow: only });
  Object.assign(window, { agent: bridge });
  registerTools(bridge, { allow: only });
}
