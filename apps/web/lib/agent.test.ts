import { describe, expect, it } from "vitest";
import { doorOf, onThisComputer, setupStep } from "./agent";

describe("how a person adds LobotoRoboto", () => {
  it("knows this computer", () => {
    for (const each of [
      "",
      "http://localhost:3000",
      "http://127.0.0.1:3000",
      "http://[::1]:3000",
    ]) {
      expect(onThisComputer(each)).toBe(true);
    }
    expect(onThisComputer("https://lobotoroboto.com")).toBe(false);
  });
  it("adds one MCP server at the address the person is on", () => {
    expect(setupStep("https://x.app")).toEqual({
      lead: "Add LobotoRoboto to Claude Code, in a terminal:",
      lines: ["claude mcp add --transport http lobotoroboto https://x.app/api/mcp"],
      door: "https://x.app/api/mcp",
    });
    expect(doorOf("")).toBe("http://localhost:3000/api/mcp");
    expect(setupStep("http://localhost:3000").lines).toEqual([
      "claude mcp add --transport http lobotoroboto http://localhost:3000/api/mcp",
    ]);
  });
  it("never puts a code or a variable for one in a line", () => {
    for (const origin of ["", "https://x.app"]) {
      for (const line of setupStep(origin).lines) {
        expect(line).not.toMatch(/KEY|TOKEN|Bearer|lbt_|plugin/);
      }
    }
  });
});
