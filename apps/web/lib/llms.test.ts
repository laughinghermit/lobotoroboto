import { readFileSync } from "node:fs";
import { join } from "node:path";
import { KINDS_BRIEF, KINDS_SAID } from "@lobotoroboto/tools/kinds";
import { describe, expect, it } from "vitest";
import { ASKED, GETS, IDENTITY, LIKE, QUESTIONS, REQUEST, STEPS } from "./guide";
import { llmsText } from "./llms";
import { PER_CHANGE } from "./tiers";

const SITE = "https://lobotoroboto.example/";
const all = () => true;

describe("llms.txt", () => {
  it("has the name, a summary, key facts and each section", () => {
    const text = llmsText(SITE, "owner/lobotoroboto", all);
    expect(text.startsWith(`# LobotoRoboto\n\n> ${IDENTITY} ${LIKE}`)).toBe(true);
    for (const part of ["## Docs", "## For agents", "## Optional"]) expect(text).toContain(part);
    expect(text).toContain("https://lobotoroboto.example/api/mcp");
    expect(text).toContain("https://lobotoroboto.example/guide");
    expect(text).toContain("https://github.com/owner/lobotoroboto/blob/main/docs/spec.md");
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

  it("links a document only where the file exists, and never what was measured", () => {
    expect(llmsText(SITE, "owner/x", all)).toContain("docs/spec.md");
    expect(llmsText(SITE, "owner/x", (file) => file !== "spec.md")).not.toContain("spec.md");
    expect(llmsText(SITE, "owner/x", all)).not.toContain("measured");
  });
});

describe("the guide", () => {
  const lines = [...STEPS, ...GETS]
    .map((each) => each.says)
    .concat([...ASKED, ...QUESTIONS].map((q) => q.answer));

  it("is a short explainer of the service: three steps, three gains, a few plain questions", () => {
    expect(STEPS).toHaveLength(3);
    expect(GETS).toHaveLength(3);
    expect(ASKED.length + QUESTIONS.length).toBeGreaterThanOrEqual(3);
    expect(ASKED.length + QUESTIONS.length).toBeLessThanOrEqual(6);
    // Each question is said once: none is both the landing page's and the guide's own.
    expect(ASKED.filter((a) => QUESTIONS.some((q) => q.asks === a.asks))).toEqual([]);
    for (const line of [...lines, REQUEST]) {
      expect(line.split(/\s+/).length, line).toBeLessThanOrEqual(45);
    }
  });

  it("names no command to say, and its prices are the ones lib/tiers.ts says", () => {
    for (const line of [...lines, REQUEST]) {
      expect(line, line).not.toMatch(/\b(clone|branch|merge|push|pull|tag|diff)\b/i);
    }
    expect(STEPS[1]?.says).toContain(PER_CHANGE);
    expect(QUESTIONS.find((q) => q.asks === "What does it cost?")?.answer).toContain(PER_CHANGE);
  });
});

describe("the kinds LobotoRoboto fine-tunes", () => {
  const read = (path: string) =>
    readFileSync(join(process.cwd(), "../..", path), "utf8").replace(/\s+/g, " ");

  it("are named in the same words and order wherever they are named in full", () => {
    for (const path of ["AGENTS.md", "docs/spec.md", "skills/train/SKILL.md"]) {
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
