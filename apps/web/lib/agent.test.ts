import { describe, expect, it } from "vitest";
import { installLines, onThisComputer, pluginStep } from "./agent";

describe("how a person adds the plugin", () => {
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
  it("gives both install lines with a source, and the second alone without one", () => {
    expect(installLines(undefined)).toEqual(["/plugin install lobotoroboto@lobotoroboto"]);
    expect(installLines("")).toEqual(["/plugin install lobotoroboto@lobotoroboto"]);
    expect(installLines("owner/repo")).toEqual([
      "/plugin marketplace add owner/repo",
      "/plugin install lobotoroboto@lobotoroboto",
    ]);
  });
  it("starts Claude Code with the plugin on this computer, and installs it elsewhere", () => {
    expect(pluginStep("", "owner/repo").lines).toEqual(["claude --plugin-dir ./plugin"]);
    expect(pluginStep("https://x.app", "owner/repo")).toEqual({
      lead: "Add the plugin in Claude Code:",
      lines: ["/plugin marketplace add owner/repo", "/plugin install lobotoroboto@lobotoroboto"],
    });
    // Without a source it still says how, and names no address.
    const bare = pluginStep("https://x.app", undefined);
    expect(bare.lead).toContain("/plugin marketplace add");
    expect(bare.lines).toEqual(["/plugin install lobotoroboto@lobotoroboto"]);
  });
  it("never puts a code or a variable for one in a line", () => {
    for (const origin of ["", "https://x.app"]) {
      for (const line of pluginStep(origin, "owner/repo").lines) {
        expect(line).not.toMatch(/KEY|TOKEN|Bearer|lbt_/);
      }
    }
  });
});
