import { describe, expect, it } from "vitest";
import { guide } from "./guide";
import { llmsText } from "./llms";

const SITE = "https://lobotoroboto.example/";
const all = () => true;

describe("llms.txt", () => {
  it("has the name, a summary, key facts and each section", () => {
    const text = llmsText(SITE, "owner/lobotoroboto", all);
    expect(text.startsWith("# LobotoRoboto\n\n> ")).toBe(true);
    for (const part of ["## Docs", "## For agents", "## Optional"]) expect(text).toContain(part);
    expect(text).toContain("https://lobotoroboto.example/api/mcp");
    expect(text).toContain("https://lobotoroboto.example/guide");
    expect(text).toContain("https://github.com/owner/lobotoroboto/blob/main/docs/design.md");
    expect(text).toContain(
      "claude mcp add --transport http lobotoroboto https://lobotoroboto.example/api/mcp",
    );
    expect(text).toContain("https://github.com/owner/lobotoroboto/tree/main/skills");
    expect(text).not.toContain("plugin");
    expect(text).toContain("Hugging Face account");
  });

  it("leaves the repository's links out when no repository is set", () => {
    const text = llmsText(SITE, undefined, all);
    expect(text).not.toContain("github.com");
    expect(text).not.toContain("## Optional");
    expect(text).toContain("/guide");
  });

  it("links the measured results only where the file exists", () => {
    expect(llmsText(SITE, "owner/x", all)).toContain("docs/measured.md");
    expect(llmsText(SITE, "owner/x", (file) => file !== "measured.md")).not.toContain(
      "measured.md",
    );
  });
});

describe("the guide", () => {
  const sections = guide("https://lobotoroboto.example");
  const entries = sections.flatMap((each) => each.entries);

  it("is a cheat sheet: short sayings, short lines, no entry twice", () => {
    expect(entries.length).toBeGreaterThan(25);
    for (const entry of entries) {
      expect(entry.say.split(/\s+/).length, entry.say).toBeLessThanOrEqual(12);
      expect(entry.does.split(/\s+/).length, entry.does).toBeLessThanOrEqual(16);
    }
    expect(new Set(entries.map((each) => each.say)).size).toBe(entries.length);
  });
});
