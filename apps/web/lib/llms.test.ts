import { readFileSync } from "node:fs";
import { join } from "node:path";
import { KINDS_BRIEF, KINDS_SAID } from "@lobotoroboto/tools/kinds";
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
    // The window's bridge, said once and truly: it reads and moves, and changes nothing.
    expect(text).toContain("`window.agent`");
    expect(text).toContain("changes nothing");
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
  const sections = guide();
  const entries = sections.flatMap((each) => each.entries);

  it("is a cheat sheet: short sayings, short lines, no entry twice", () => {
    expect(entries.length).toBeGreaterThan(20);
    for (const entry of entries) {
      expect(entry.say.split(/\s+/).length, entry.say).toBeLessThanOrEqual(12);
      expect(entry.does.split(/\s+/).length, entry.does).toBeLessThanOrEqual(16);
    }
    expect(new Set(entries.map((each) => each.say)).size).toBe(entries.length);
  });
});

describe("the kinds LobotoRoboto fine-tunes", () => {
  const read = (path: string) =>
    readFileSync(join(process.cwd(), "../..", path), "utf8").replace(/\s+/g, " ");

  it("are named in the same words and order wherever they are named in full", () => {
    for (const path of ["AGENTS.md", "README.md", "docs/design.md", "skills/train/SKILL.md"]) {
      expect(read(path), path).toContain(KINDS_SAID);
    }
    expect(llmsText(SITE, undefined, all)).toContain(KINDS_SAID);
  });

  it("are said briefly on the first screen, by their types, in one line", () => {
    // The first screen's line of a note is at most about 90 letters wide (38rem at 13/16 of
    // a rem): the claim and the types fit it, where every line would wrap into a paragraph.
    expect(KINDS_BRIEF.length).toBeLessThanOrEqual(90);
    expect(KINDS_BRIEF).toBe(
      "Any AI LoRA can fine-tune: text, vision, audio, multimodal, tabular, robots and more.",
    );
  });
});
