// How a person adds LobotoRoboto's plugin to their own agent, at the address they are on.
// Once it is added, the agent signs in through the browser: nothing is copied or pasted.

/** True on the computer that holds the project (and before the page knows its address). */
export function onThisComputer(origin: string): boolean {
  if (origin === "") return true;
  try {
    const host = new URL(origin).hostname;
    return host === "localhost" || host === "127.0.0.1" || host === "[::1]" || host === "::1";
  } catch {
    return false;
  }
}

/** The line that installs the plugin, once its marketplace is added. */
const INSTALL = "/plugin install lobotoroboto@lobotoroboto";

/**
 * The two lines typed in Claude Code, once. Where no source is set, the line that adds the
 * marketplace cannot be given whole, and only the second is.
 */
export function installLines(source: string | undefined): string[] {
  return source ? [`/plugin marketplace add ${source}`, INSTALL] : [INSTALL];
}

/** The first step of the first steps: what is said, and the lines to type under it. */
export type PluginStep = { lead: string; lines: string[] };

/**
 * How the plugin is added: on the computer that holds the project, the line that starts
 * Claude Code with it; elsewhere the two lines typed in Claude Code, where `source` (the
 * setting `NEXT_PUBLIC_PLUGIN_SOURCE`) says where its marketplace is.
 */
export function pluginStep(origin: string, source: string | undefined): PluginStep {
  if (onThisComputer(origin)) {
    return { lead: "Start Claude Code with the plugin:", lines: ["claude --plugin-dir ./plugin"] };
  }
  if (source) return { lead: "Add the plugin in Claude Code:", lines: installLines(source) };
  return {
    lead: "Add the plugin in Claude Code: add LobotoRoboto's marketplace with /plugin marketplace add, then type:",
    lines: installLines(source),
  };
}
