// How a person adds LobotoRoboto to their own agent, at the address they are on: one MCP
// server, which serves its own skills. Once it is added, the agent signs in through the
// browser: nothing is copied or pasted.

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

/** The door's address, at the address the person is on. A laptop's, before the page knows. */
export function doorOf(origin: string): string {
  return `${origin === "" ? "http://localhost:3000" : origin}/api/mcp`;
}

/** The first step of the first steps: what is said, the line to type, and the address. */
export type SetupStep = { lead: string; lines: string[]; door: string };

/**
 * How LobotoRoboto is added: the one line typed in a terminal for Claude Code, and the
 * door's address for any other agent that takes a remote MCP server.
 */
export function setupStep(origin: string): SetupStep {
  const door = doorOf(origin);
  return {
    lead: "Add LobotoRoboto to Claude Code, in a terminal:",
    lines: [`claude mcp add --transport http lobotoroboto ${door}`],
    door,
  };
}
