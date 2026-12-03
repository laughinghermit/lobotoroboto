import { readdirSync, readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { compile } from "tailwindcss";
import { describe, expect, it } from "vitest";
import * as L from "../components/looks";
import { GUIDE_ORDER, guide } from "./guide";

// The window's look is held to a few measures (the owner's word, 2026-12-01: a premium,
// minimal single-page app). app/globals.css says them at its top, as the theme of Tailwind
// CSS (the one place they are declared), and the components use them as classes: the shared
// ones in components/looks.ts, the rest in the components themselves. This reads the
// stylesheet, the classes and what Tailwind makes of them, and checks each measure, so that
// the next change keeps them.

const root = new URL("..", import.meta.url).pathname;
const source = readFileSync(`${root}app/globals.css`, "utf8");
const css = source.replace(/\/\*[\s\S]*?\*\//g, "");

type Said = { rule: number; within: string; selector: string; property: string; value: string };

/** Every declaration of a stylesheet, with the rule it stands in. */
function declarationsOf(text: string): Said[] {
  const found: Said[] = [];
  const open: string[] = [];
  let rule = 0;
  let part = "";
  const said = () => {
    const at = part.indexOf(":");
    const selector = open.filter((each) => !each.startsWith("@")).join(" ");
    if (at !== -1 && selector !== "") {
      found.push({
        rule,
        within: open.filter((each) => each.startsWith("@")).join(" "),
        selector,
        property: part.slice(0, at).trim(),
        value: part
          .slice(at + 1)
          .trim()
          .replace(/\s+/g, " "),
      });
    }
    part = "";
  };
  for (const char of text) {
    if (char === "{") {
      open.push(part.trim().replace(/\s+/g, " "));
      rule++;
      part = "";
    } else if (char === "}") {
      said();
      open.pop();
    } else if (char === ";") {
      said();
    } else {
      part += char;
    }
  }
  return found;
}

// ---------------------------------------------------------------------------------------
// The theme: every token of `@theme`, and what the dark and the contrast blocks change.

/** The text between the braces that follow `head`, where `head` opens a block. */
function block(text: string, head: string, from = 0): string {
  const start = text.indexOf(head, from);
  if (start === -1) throw new Error(`No block ${head}`);
  let depth = 0;
  for (let at = text.indexOf("{", start); at < text.length; at++) {
    if (text[at] === "{") depth++;
    if (text[at] === "}" && --depth === 0) return text.slice(text.indexOf("{", start) + 1, at);
  }
  throw new Error(`Block ${head} does not end`);
}

const tokens = (text: string): Record<string, string> =>
  Object.fromEntries(
    [...text.matchAll(/(--[a-z0-9-]+):\s*([^;]+);/g)].map((each) => [
      each[1] ?? "",
      (each[2] ?? "").trim().replace(/\s+/g, " "),
    ]),
  );

/** One side of each `light-dark(light, dark)`: 0 the light's, 1 the dark's. A plain value is both. */
const side = (from: Record<string, string>, at: 0 | 1): Record<string, string> =>
  Object.fromEntries(
    Object.entries(from).map(([name, value]) => {
      const both = /^light-dark\((.+)\)$/.exec(value)?.[1];
      if (!both) return [name, value];
      // The comma between the two sides, outside any rgba( ).
      let depth = 0;
      for (let at_ = 0; at_ < both.length; at_++) {
        if (both[at_] === "(") depth++;
        if (both[at_] === ")") depth--;
        if (both[at_] === "," && depth === 0) {
          return [name, (at === 0 ? both.slice(0, at_) : both.slice(at_ + 1)).trim()];
        }
      }
      return [name, value];
    }),
  );
const themeBoth = tokens(block(css, "@theme static"));
// The light's values, by which every other test reads the theme.
const theme = side(themeBoth, 0);
// The dark follows the computer's setting: the second side of each colour.
const dark = side(themeBoth, 1);
const contrastBoth = tokens(block(block(css, "@media (prefers-contrast: more) {"), ":root"));
const contrast = side(contrastBoth, 0);
const darkContrast = side(contrastBoth, 1);

/** The tokens under one namespace, by their short names: `--text-body` is `body` of `--text-`. */
const under = (prefix: string) =>
  Object.fromEntries(
    Object.entries(theme)
      .filter(([name]) => name.startsWith(prefix) && !name.includes("--", prefix.length))
      .map(([name, value]) => [name.slice(prefix.length), value]),
  );

const stylesheet = declarationsOf(css);
const ownStylesheet = stylesheet.filter((each) => !each.property.startsWith("--"));

// Every length, in sixteenths of the unit: the stylesheet writes room and sizes in rem,
// one of which is 16 where a window is 1600 wide or less, and a fine line in pixels.
const pixels = (value: string) => [
  ...[...value.matchAll(/(-?\d*\.?\d+)px/g)].map((m) => Number(m[1])),
  ...[...value.matchAll(/(-?\d*\.?\d+)rem/g)].map((m) => Number(m[1]) * 16),
];
const rem = (pixel: number) => `${pixel / 16}rem`;

// ---------------------------------------------------------------------------------------
// The classes: every one the components use is a shared string of looks.ts or a hook.

const names = Object.keys(L) as (keyof typeof L)[];
/** The classes of each shared string, by the name it is exported under. */
const classesOf = (name: string): string[] => {
  const value = (L as Record<string, unknown>)[name];
  const strings =
    typeof value === "string" ? [value] : Object.values(value as Record<string, string>);
  return strings.flatMap((each) => each.split(/\s+/)).filter(Boolean);
};
const everyClass = [...new Set(names.flatMap((name) => classesOf(name)))];
/** Whether a string of classes holds one. */
const has = (name: string, token: string) => classesOf(name).includes(token);

/** The variants of a class and its utility: `hover:before:bg-hair` is two and `bg-hair`. */
function split(token: string): { variants: string[]; utility: string } {
  const parts: string[] = [];
  let depth = 0;
  let now = "";
  for (const char of token) {
    if (char === "[" || char === "(") depth++;
    if (char === "]" || char === ")") depth--;
    if (char === ":" && depth === 0) {
      parts.push(now);
      now = "";
    } else {
      now += char;
    }
  }
  return { variants: parts, utility: now };
}

/**
 * Old names that stay in the class lists as hooks: the browser checks and the tests find a
 * part by them, and the variants that say what a part stands in (`[.moment_&]:`) name them.
 * They carry no rule of their own: only the few of them that are named in `COMPONENT_CSS`
 * have one, because what they say depends on what stands beside a part.
 */
const HOOKS = [
  // A code host's devices (2026-12-03), named for the checks and the agent's bridge.
  "panel",
  "panel-head",
  "panel-row",
  "panel-inset",
  "panel-foot",
  "pill",
  "tag-pill",
  "chip",
  "counter",
  "diff-box",
  "glyph",
  "fact",
  "holds-head",
  "repos",
  "repo",
  "repo-name",
  "repo-head",
  "repo-tabs",
  "acts",
  "rules",
  "rules-side",
  "rules-text",
  "guide-grid",
  "guide-cell",
  "entry",
  "gauge",
  "agree",
  "alone",
  "ask",
  "avatar",
  "beat",
  "begins",
  "blue",
  "breathes",
  "brief",
  "btn",
  "cell",
  "check",
  "code",
  "comes",
  "commit-list",
  "diff",
  "dot",
  "edited",
  "event",
  "fine",
  "fold",
  "folds",
  "go",
  "goes",
  "good",
  "group",
  "group/fold",
  "group/moment",
  "head",
  "hint",
  "history",
  "bare",
  "holds",
  "home",
  "how",
  "inside",
  "kinds",
  "label",
  "landing",
  "large",
  "left",
  "line",
  "learned",
  "lines",
  "list",
  "loading",
  "lockup",
  "look",
  "main",
  "matter",
  "model",
  "models",
  "more",
  "nay",
  "new",
  "off",
  "page",
  "pair",
  "panel",
  "pin",
  "plain",
  "proof",
  "reach",
  "reads",
  "row",
  "say",
  "says",
  "section",
  "set",
  "settings",
  "shell",
  "shot",
  "glance",
  "reasons",
  "pricing",
  "tier",
  "closing",
  "foot",
  "signed",
  "step",
  "steps",
  "story",
  "tab",
  "tabpanel",
  "tabs",
  "tests",
  "thread",
  "todo",
  "topbar",
  "trouble",
  "tuned",
  "val",
  "values",
  "waiting",
  "waits",
  "warn",
  "warnline",
  "way",
  "when",
  "which",
  "who",
  "whole",
  "you",
  "hash",
  "opened",
  "aside",
];
/** The classes the stylesheet itself has a rule for, because they depend on their neighbours. */
const COMPONENT_CSS = [
  "bar",
  "font-mono",
  "beat",
  "blinks",
  "breathes",
  "by",
  "event",
  "group",
  "i",
  "indicator",
  "inside",
  "moment",
  "rest",
  "row",
  "section",
  "strip",
];

/** The classes of the stylesheet's own rules, outside the theme and the base. */
const classesOfStylesheet = [
  ...new Set(
    [...css.matchAll(/(?<![\w"/-])\.([a-z][a-z0-9-]*)(?![a-z0-9-])/g)].map((each) => each[1] ?? ""),
  ),
];

// Tailwind, as the window's build runs it: the stylesheet, and every class asked of it.
const need = createRequire(import.meta.url);
const compiler = await compile(source, {
  base: root,
  loadStylesheet: async (id: string, base: string) => {
    const path = need.resolve(id);
    return { path, base, content: readFileSync(path, "utf8") };
  },
});
/** Whether Tailwind makes a rule of a class. */
const real = (token: string): boolean => {
  const fresh = new Compiler(token);
  return fresh.ok;
};
class Compiler {
  static last = compiler.build([]);
  ok: boolean;
  constructor(token: string) {
    const next = compiler.build([token]);
    this.ok = next !== Compiler.last;
    Compiler.last = next;
  }
}
const known = new Map(everyClass.map((token) => [token, real(token)]));
const built = declarationsOf(Compiler.last.replace(/\/\*[\s\S]*?\*\//g, ""));
const ownBuilt = built.filter((each) => !each.property.startsWith("--"));
const ofBuilt = (property: RegExp) => ownBuilt.filter((each) => property.test(each.property));
const where = (each: Said) => `${each.selector} { ${each.property}: ${each.value} }`;
/** What a `var(--name)` stands for, in the theme. */
const resolved = (value: string) =>
  value.replace(/var\((--[a-z0-9-]+)\)/g, (_, name: string) => theme[name] ?? `?${name}`);

// The five sizes of letters and the height of line of each, in pixels where a browser's own
// size of letters is 16. The stylesheet writes them in rem, so that they follow the size a
// person set: 16 to one.
// The design system's five (USWDS, Baymard, Vercel's Geist): 13 on 20, 16 on 26, 20 on 28,
// 28 on 34, and 48 on 52 for the landing's headline only.
const SIZES = { small: rem(13), body: rem(16), lead: rem(20), title: rem(28), hero: rem(48) };
const LINE_OF: Record<string, string> = {
  [rem(13)]: rem(20),
  [rem(16)]: rem(26),
  [rem(20)]: rem(28),
  [rem(28)]: rem(34),
  [rem(48)]: rem(52),
};
const SIZE_VALUES = Object.values(SIZES);
// The unit all of them are measured in: the size a person set in their browser up to 1,280
// wide, then growing gently with the window to a sixteenth more at 1,920, and no further.
const FOLLOWS = "clamp(100%, 87.5% + 0.15625vw, 106.25%)";
const follows = (each: Said) => each.selector === "html" && each.value === FOLLOWS;

/** The window's own sources: its components and its pages. */
function sourcesOf(): string[] {
  return ["components", "app"].flatMap((folder) =>
    (readdirSync(`${root}${folder}`, { recursive: true }) as string[])
      .filter(
        (file) => file.endsWith(".tsx") && !file.startsWith("api") && !file.endsWith(".test.tsx"),
      )
      .map((file) => `${folder}/${file}`),
  );
}

describe("the window's letters", () => {
  it("has five sizes of letters, each with one height of line, and no more", () => {
    const sizes = Object.fromEntries(
      Object.entries(under("--text-")).filter(([name]) => !name.endsWith("-height")),
    );
    expect(sizes).toEqual(SIZES);
    for (const [name, size] of Object.entries(sizes)) {
      expect(theme[`--text-${name}--line-height`], name).toBe(LINE_OF[size]);
    }
    // The mono, a step smaller than the words beside it, is the one size said in em.
    expect(css).toMatch(/:where\(\.font-mono, code, kbd\) \{\s*font-size: 0\.9em;/);
    // Every size that is written, in the stylesheet and in what the classes make, is one of them.
    const others = [
      ...ofBuilt(/^font-size$/),
      ...ownStylesheet.filter((e) => e.property === "font-size"),
    ]
      .map((each) => ({ ...each, value: resolved(each.value) }))
      .filter(
        (each) =>
          !SIZE_VALUES.includes(each.value) &&
          each.value !== "0" &&
          each.value !== "0.9em" &&
          !follows(each),
      );
    expect(others.map(where)).toEqual([]);
    for (const each of [
      ...ofBuilt(/^font$/),
      ...ownStylesheet.filter((e) => e.property === "font"),
    ]) {
      const size = /([\d.]+rem) ?\/ ?([\d.]+rem)/.exec(each.value);
      if (!size) continue; // "inherit"
      expect(SIZE_VALUES, where(each)).toContain(size[1]);
      expect(size[2], where(each)).toBe(LINE_OF[size[1] ?? ""]);
    }
  });

  it("gives each size of letters one height of line", () => {
    const heights = ofBuilt(/^line-height$/).map((each) =>
      resolved(each.value.replace(/^var\(--tw-leading, (var\([^)]*\))\)$/, "$1")),
    );
    expect(heights.length).toBeGreaterThan(0);
    expect(heights.filter((value) => !Object.values(LINE_OF).includes(value))).toEqual([]);
    // No class asks for a height of line of its own.
    expect(everyClass.filter((each) => /^leading-/.test(split(each).utility))).toEqual([]);
    // In the stylesheet a size is said with its line, but in the column of whom a line is
    // from, which is set level with the line beside it.
    for (const size of ownStylesheet.filter((e) => e.property === "font-size")) {
      if (size.value === "0" || size.value === "0.9em" || follows(size)) continue;
      const height = ownStylesheet.find(
        (each) => each.rule === size.rule && each.property === "line-height",
      );
      expect(height, where(size)).toBeDefined();
      if (size.selector !== ".by") expect(height?.value, where(size)).toBe(LINE_OF[size.value]);
    }
  });

  it("lets the letters follow the window, and never go under a person's own size", () => {
    // The owner, 2026-11-26: "It doesnt fit my laptop well it looks realmy little". One rule
    // sizes every letter of the window, in units a person's own setting moves: 16 at 1,280
    // wide, 17 at 1,920 (the owner's word, 2026-12-02: "it's too big" at 19.2).
    expect(stylesheet.find((e) => e.selector === "html" && e.property === "font-size")?.value).toBe(
      FOLLOWS,
    );
    expect(
      [...ofBuilt(/^font-size$/), ...ownStylesheet.filter((e) => e.property === "font-size")]
        .filter((each) => /v[wh]|px/.test(each.value) && !follows(each))
        .map(where),
    ).toEqual([]);
    // The smallest letters are 13 in the unit: 13.8 at 1,920.
    expect(Math.min(...SIZE_VALUES.map((value) => Number.parseFloat(value) * 16))).toBe(13);
    // And nothing but a fine line is written in pixels: every other length is in the unit.
    expect(
      [...ownBuilt, ...ownStylesheet]
        .filter((each) => pixels(each.value.replace(/[\d.]+rem/g, "")).some((n) => Math.abs(n) > 2))
        .map(where),
    ).toEqual([]);
    expect(
      Object.entries(theme).filter(([, value]) =>
        pixels(value.replace(/[\d.]+rem/g, "")).some((n) => Math.abs(n) > 2),
      ),
    ).toEqual([]);
  });

  it("writes no size of letters in pixels, which a person's own size of letters would not move", () => {
    const fixed = [
      ...ofBuilt(/^(font-size|line-height|font)$/),
      ...ownStylesheet.filter((each) => /^(font-size|line-height|font)$/.test(each.property)),
    ].filter((each) => /\dpx/.test(each.value));
    expect(fixed.map(where)).toEqual([]);
  });

  it("has three weights of letters", () => {
    expect(Object.values(under("--font-weight-")).sort()).toEqual(["400", "500", "600"]);
    expect(
      ofBuilt(/^font-weight$/)
        .map((each) => resolved(each.value.replace(/^var\((--font-weight-[a-z]+)\)$/, "var($1)")))
        .filter((value) => !["400", "500", "600", "var(--tw-font-weight)"].includes(value)),
    ).toEqual([]);
    for (const each of [
      ...ofBuilt(/^font$/),
      ...ownStylesheet.filter((e) => e.property === "font"),
    ]) {
      const weight = /^(\d{3}) /.exec(each.value);
      if (weight) expect(["400", "500", "600"], where(each)).toContain(weight[1]);
    }
    // No label is set in capitals.
    expect(
      everyClass.filter((each) => /^(uppercase|tracking-widest)$/.test(split(each).utility)),
    ).toEqual([]);
  });

  it("is set in two faces, each with one role: Geist Sans for words, Geist Mono for what a machine names", () => {
    expect(
      Object.keys(under("--font-"))
        .filter((name) => !name.startsWith("weight-"))
        .sort(),
    ).toEqual(["mono", "sans"]);
    expect(theme["--font-sans"]).toMatch(/^var\(--font-geist-sans\)/);
    expect(theme["--font-mono"]).toMatch(/^var\(--font-geist-mono\)/);
    const body = ownStylesheet.find((each) => each.selector === "body" && each.property === "font");
    expect(body?.value).toBe("400 1rem / 1.625rem var(--font-sans)");
    const layout = readFileSync(`${root}app/layout.tsx`, "utf8");
    expect(layout).toContain("geist/font/sans");
    expect(layout).toContain("geist/font/mono");
    expect(layout).not.toMatch(/geist\/font\/(serif|pixel)/);
    // The mono stands only where a machine names or compares: a model's name, a hash, a data
    // set's name in what a commit did, a measure before and after, a code to type, and the
    // number of a step. A new name here is a new place for the mono.
    const MONO = names.filter((name) =>
      classesOf(name).some((each) => /(^|:)font-mono$/.test(each)),
    );
    expect(MONO.sort()).toEqual(
      [
        "chip",
        "code",
        "codeRecipe",
        "codeSigned",
        "did",
        "diffLabel",
        "fullHash",
        "hash",
        "headTitleMono",
        "headTitlePart",
        "named",
        "repoTitle",
        "repoModel",
        "rowHash",
        "modelName",
        "modelRefName",
        "reportTitle",
        "says",
        "saysNew",
        "stepMark",
        "val",
      ].sort(),
    );
    // A heading and the lockup are in the face of words.
    for (const name of ["headTitle", "lockup", "north", "homeTitle", "tab"]) {
      expect(has(name, "font-mono"), name).toBe(false);
    }
  });
});

describe("the window's room and shapes", () => {
  it("has three corners, and round for dots and pills", () => {
    expect(under("--radius-")).toEqual({
      sm: "0.25rem",
      md: "0.5rem",
      lg: "0.75rem",
      face: "32%",
      full: "50%",
      pill: "62.5rem",
    });
    expect(
      [
        ...ofBuilt(/^border-(top-|bottom-)?(left-|right-)?radius$/),
        ...ownStylesheet.filter((e) => /radius/.test(e.property)),
      ]
        .filter(
          (each) =>
            !["0.25rem", "0.5rem", "0.75rem", "32%", "50%", "62.5rem", "0", "2px"].includes(
              resolved(each.value),
            ),
        )
        .map(where),
    ).toEqual([]);
    // The logo's own corner is a commit's square and a step's number, and nothing else.
    const FACE = names.filter((name) =>
      classesOf(name).some((each) => /(^|:)rounded-face$/.test(each)),
    );
    expect(FACE.sort()).toEqual(["pin", "stepMark"]);
    expect(L.pin.commit).toContain("before:rounded-face");
  });

  it("keeps room in steps of 4, and sizes too", () => {
    // 1 is a fine line, and 2 seats a mark on its line.
    const fits = (n: number) => n % 4 === 0 || Math.abs(n) === 1 || Math.abs(n) === 2;
    const spacing = under("--spacing-");
    for (const [name, value] of Object.entries(spacing)) {
      // The edge is the gutter, or more where the window is wider than the content width.
      if (name === "--spacing-edge") continue;
      expect(pixels(resolved(value)).every(fits), `${name}: ${value}`).toBe(true);
    }
    // A class names room or a size only by a key of the theme.
    const ROOM =
      /^-?(px|py|pt|pr|pb|pl|p|mx|my|mt|mr|mb|ml|m|gap-x|gap-y|gap|inset-x|inset-y|inset|top|right|bottom|left|space-x|space-y)-(.+)$/;
    const SIZE = /^-?(min-w|min-h|max-w|max-h|size|w|h)-(.+)$/;
    const KEYS = new Set([
      ...Object.keys(spacing),
      "auto",
      "none",
      "full",
      "1/2",
      "dvh",
      "read",
      "strip",
    ]);
    const room: string[] = [];
    for (const token of everyClass) {
      const { utility } = split(token);
      const found = ROOM.exec(utility) ?? SIZE.exec(utility);
      if (found && !KEYS.has(found[2] ?? "")) room.push(token);
    }
    expect(room).toEqual([]);
    expect(everyClass.filter((each) => ROOM.test(split(each).utility)).length).toBeGreaterThan(60);
    const ownRoom = ownStylesheet.filter((each) =>
      /^(padding|margin|gap|row-gap|column-gap|inset|top|right|bottom|left)(-(top|right|bottom|left|block|inline))?$/.test(
        each.property,
      ),
    );
    expect(ownRoom.filter((each) => !pixels(resolved(each.value)).every(fits)).map(where)).toEqual(
      [],
    );
    // A line of reading is at most about 75 letters, and a page begins at its gutter: 64 in
    // the unit, 40 under 1,400 wide.
    expect(theme["--container-read"]).toBe("38rem");
    expect(theme["--spacing-gutter"]).toBe("4rem");
    expect(css).toMatch(/@media \(max-width: 1399px\) \{\s*:root \{\s*--spacing-gutter: 2\.5rem;/);
    expect(has("main", "px-edge") && has("topbar", "px-edge") && has("alone", "px-edge")).toBe(
      true,
    );
  });

  it("makes a main button 44 high and a small one 36", () => {
    expect(theme["--spacing-11"]).toBe("2.75rem");
    expect(theme["--spacing-9"]).toBe("2.25rem");
    expect(has("btnPlain", "h-11") && has("btnBlue", "h-11")).toBe(true);
    expect(has("btnPlainSmall", "h-9")).toBe(true);
    // Under a finger, whatever can be pressed is at least 44 high.
    for (const name of ["btnBlue", "btnPlain", "repo"]) {
      expect(has(name, "coarse:min-h-11"), name).toBe(true);
    }
    expect(has("btnPlainSmall", "coarse:after:h-11")).toBe(true);
    expect(has("foldOnPage", "coarse:after:h-11")).toBe(true);
  });

  it("has one bar across the top of every screen: the lockup, at most three tabs, and the person", () => {
    expect(theme["--spacing-bar"]).toBe("3.75rem");
    for (const token of [
      "sticky",
      "top-0",
      "h-bar",
      "border-b",
      "border-b-edge-soft",
      "bg-ground",
    ]) {
      expect(has("topbar", token), token).toBe(true);
    }
    const shell = readFileSync(`${root}components/shell.tsx`, "utf8");
    // Exactly three tabs, in this order; the lockup is Home, and leads to the root.
    expect(
      [...shell.matchAll(/\{ value: "(\w+)", name: "(\w+)", href: "([^"]+)" \}/g)].map((each) =>
        each.slice(1),
      ),
    ).toEqual([
      ["models", "Models", "/models"],
      ["guide", "Guide", "/guide"],
      ["settings", "Settings", "/settings"],
    ]);
    expect(shell).toMatch(/<Link\s+href="\/"\s+className=\{L\.home\}/);
    expect(shell).toContain("<Lockup />");
    // The tabs are the UI SDK's, each a link; the underline is its indicator.
    expect(shell).toContain('from "@ui-sdk/react/tabs"');
    expect(shell).toContain("render={<Link href={tab.href} />}");
    expect(shell).toContain('<TabsIndicator className="indicator" />');
    // One layout holds the bar, so moving between pages never draws it again.
    expect(readFileSync(`${root}app/(window)/layout.tsx`, "utf8")).toContain(
      "<Shell>{children}</Shell>",
    );
    // No side pane, no panes to resize, no strip at the foot, and no scroll of a pane's own.
    for (const file of sourcesOf()) {
      const text = readFileSync(`${root}${file}`, "utf8");
      expect(text, file).not.toMatch(/@ui-sdk\/react\/(resizable|scroll-area)|<footer\b/);
    }
  });

  it("stands the lockup, the logo and the name together, wherever the brand shows", () => {
    const lockup = readFileSync(`${root}components/lockup.tsx`, "utf8");
    expect(lockup).toContain('export const NAME = "LobotoRoboto";');
    expect(lockup).toMatch(/<Mark[^>]*\/>\s*\{NAME\}/);
    for (const file of ["components/shell.tsx", "components/caught.tsx", "app/providers.tsx"]) {
      expect(readFileSync(`${root}${file}`, "utf8"), file).toMatch(/<Lockup( large)? \/>/);
    }
    // The fault page of an agent's sign-in draws it too, inline, under its strict policy.
    const oauth = readFileSync(`${root}lib/server/oauth.ts`, "utf8");
    expect(oauth).toContain(`\${LOCKUP_SVG}LobotoRoboto`);
    expect(oauth).toContain(`default-src 'none'; style-src '\${FAULT_STYLE_HASH}'`);
  });
});

describe("the window's colours", () => {
  it("writes no colour outside the theme", () => {
    const COLOURS =
      /^(color|background(-color)?|border(-(top|right|bottom|left))?-color|outline-color|fill|stroke|text-decoration-color|accent-color|scrollbar-color|caret-color)$/;
    const OK =
      /^(var\(--color-[a-z-]+\)|transparent|inherit|currentColor|currentcolor|none|CanvasText|GrayText|var\(--color-edge\) transparent)$/;
    expect(
      [...ownBuilt, ...ownStylesheet]
        .filter((each) => COLOURS.test(each.property) && !OK.test(each.value))
        .map(where),
    ).toEqual([]);
    expect(
      [...ownBuilt, ...ownStylesheet]
        .filter((each) => /#[0-9a-f]{3,8}\b|rgba?\(|hsla?\(/i.test(each.value))
        .map(where),
    ).toEqual([]);
    expect(Object.keys(under("--color-")).sort()).toEqual(
      [
        "canvas",
        "cannot-undo",
        "edge",
        "edge-soft",
        "ground",
        "hover",
        "ink",
        "line",
        // The mark's own two, which stay the light's in the dark.
        "logo-face",
        "logo-ink",
        "mark",
        "marked",
        "note",
        "ok",
        "ok-pale",
        "picked",
        "plain-pale",
        "quiet",
        "tap",
        "tap-ground",
        "tap-ink",
        "tap-over",
        "tap-pale",
        "tap-press",
        "warn",
        "warn-mark",
        "warn-pale",
        "wash",
      ].sort(),
    );
    // The darkest ink is the logo's own navy.
    expect(theme["--color-ink"]).toBe(theme["--color-logo-ink"]);
    for (const token of [
      "bg-red-500",
      "text-blue-600",
      "bg-white",
      "text-black",
      "p-13",
      "text-xl",
      "rounded-xl",
      "font-bold",
    ]) {
      expect(real(token), token).toBe(false);
    }
  });

  it("colours a mark, a heading or a line, and never a whole event by the name of its kind", () => {
    for (const kind of ["waits", "ok", "found", "runs", "you", "plain"]) {
      expect(classesOfStylesheet, kind).not.toContain(kind);
    }
    // Green: done, and as it should be.
    const GREEN = names.filter((name) =>
      classesOf(name).some((each) => /(^|:)(text|bg|border|before:border|after:bg)-ok$/.test(each)),
    );
    expect(GREEN.sort()).toEqual(
      // And a green pill.
      [
        "foldInk",
        "heading",
        "holdsBannerMark",
        "holdsBannerTitle",
        "pill",
        "pin",
        "proofMark",
        "tests",
        "valGood",
      ].sort(),
    );
    // The commit's square is green where its tests pass, amber where a check found something.
    expect(L.pin.commit).toContain("data-[tone=ok]:before:border-ok");
    expect(L.pin.commit).toContain("data-[tone=warn]:before:border-warn-mark");
    // Amber: what a check found, as words or as a mark, and nothing else.
    const AMBER = names.filter((name) =>
      classesOf(name).some((each) =>
        /(^|:)(text|bg|border-l|before:bg|before:border|after:bg)-warn(-mark)?$/.test(each),
      ),
    );
    expect(AMBER.sort()).toEqual(
      [
        "foldInk",
        "foundWord",
        "modelSaysLook",
        "pill",
        "pin",
        "proofMark",
        "testsWarn",
        "valOff",
        "warnline",
      ].sort(),
    );
    // Red: what cannot be taken back, and nothing else.
    const RED = names.filter((name) =>
      classesOf(name).some((each) => /(^|:)text-cannot-undo$/.test(each)),
    );
    expect(RED).toEqual(["cannotUndo"]);
  });

  it("is blue at rest only where it waits for the person or is theirs to press", () => {
    // The owner's word, 2026-11-30: blue is yours to press, or it waits for you. At rest it
    // is a link, the ground of a page's one main button, and what waits; moving around the
    // window answers nothing, so the tabs and the list of models are ink. A new name here is a
    // new blue thing at rest.
    const AT_REST = /^(before:)?(text-tap|bg-tap|bg-tap-ground|border-tap)$/;
    const blue = names.filter((name) => classesOf(name).some((each) => AT_REST.test(each)));
    expect(blue.sort()).toEqual(
      [
        // A page's one main button: Sign in, Allow, Agree and continue.
        "btnBlue",
        // What waits for the person: the dot on the tab of their models, its mark on the
        // thread, its words and their dot, and its mark in a model's counts.
        "waitsDot",
        "pin",
        "proofDot",
        "waits",
        "modelSaysYou",
        // A question that waits, said in a model's header on another of its tabs.
        "repoWaits",
        // A way that leads somewhere, as a link does.
        "way",
        // A blue pill: what waits for the person, in their list.
        "pill",
      ].sort(),
    );
    // The tabs, the lockup and the list are never blue.
    for (const name of ["tab", "tabs", "home", "lockup", "repo", "modelName", "modelRefName"]) {
      expect(
        classesOf(name).filter((each) => /tap/.test(each)),
        name,
      ).toEqual([]);
    }
    expect(
      ownStylesheet.find((each) => each.selector === "a" && each.property === "color")?.value,
    ).toBe("var(--color-tap)");
  });

  it("keeps words 4.5 to 1 against their ground and marks 3 to 1, in the light and in the dark", () => {
    const colours = (from: Record<string, string>) =>
      Object.fromEntries(
        Object.entries(from)
          .filter(([name, value]) => name.startsWith("--color-") && /^#[0-9a-f]{6}$/i.test(value))
          .map(([name, value]) => [name.slice("--color-".length), value]),
      );
    const light = colours(theme);
    const night = { ...light, ...colours(dark) };
    const part = (hex: string, at: number) => {
      const s = Number.parseInt(hex.slice(at, at + 2), 16) / 255;
      return s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
    };
    const lightness = (hex: string) =>
      0.2126 * part(hex, 1) + 0.7152 * part(hex, 3) + 0.0722 * part(hex, 5);
    const ratio = (a: string, b: string) => {
      const [high, low] = [lightness(a), lightness(b)].sort((x, y) => y - x) as [number, number];
      return (high + 0.05) / (low + 0.05);
    };
    for (const [name, list] of [
      ["light", light],
      ["dark", night],
    ] as const) {
      const on = (fore: string, back: string) => ratio(list[fore] ?? "", list[back] ?? "");
      for (const [fore, back] of [
        ["ink", "ground"],
        ["ink", "wash"],
        ["quiet", "ground"],
        ["quiet", "wash"],
        ["note", "ground"],
        ["note", "wash"],
        ["tap", "ground"],
        ["tap", "wash"],
        ["tap-ink", "tap-ground"],
        ["ok", "ground"],
        ["warn", "ground"],
        ["cannot-undo", "ground"],
        // The canvas under the panels, and the soft grounds inside them.
        ["ink", "canvas"],
        ["quiet", "canvas"],
        ["note", "canvas"],
        ["tap", "canvas"],
        ["ink", "hover"],
        ["note", "hover"],
        ["ink", "picked"],
        ["note", "picked"],
        // A pill: its word in its colour on that colour's pale ground; a chip on its ground.
        ["ok", "ok-pale"],
        ["warn", "warn-pale"],
        ["tap", "tap-pale"],
        ["quiet", "plain-pale"],
        ["ink", "plain-pale"],
        ["ink", "ok-pale"],
        ["ink", "warn-pale"],
      ] as const) {
        expect(on(fore, back), `${name}: ${fore} on ${back}`).toBeGreaterThanOrEqual(4.5);
      }
      for (const back of ["ground", "wash", "canvas", "hover"] as const) {
        for (const mark of ["mark", "line", "edge", "warn-mark", "ok", "tap"] as const) {
          expect(on(mark, back), `${name}: ${mark} on ${back}`).toBeGreaterThanOrEqual(3);
        }
      }
      const veils = name === "dark" ? dark : theme;
      const under_ = (ground: string, veil: string) => {
        const [r, g, b, a] = (/rgba\(([^)]+)\)/.exec(veils[`--color-${veil}`] ?? "")?.[1] ?? "")
          .split(",")
          .map(Number) as [number, number, number, number];
        const mixed = (
          [
            [1, r],
            [3, g],
            [5, b],
          ] as const
        ).map(([at, over]) => {
          const below = Number.parseInt((list[ground] ?? "").slice(at, at + 2), 16);
          return Math.round(below * (1 - a) + over * a);
        });
        return `#${mixed.map((value) => value.toString(16).padStart(2, "0")).join("")}`;
      };
      for (const [words, ground, veil] of [
        ["tap-ink", "tap-ground", "tap-over"],
        ["tap-ink", "tap-ground", "tap-press"],
      ] as const) {
        expect(
          ratio(list[words] ?? "", under_(ground, veil)),
          `${name}: ${words} under ${veil}`,
        ).toBeGreaterThanOrEqual(4.5);
      }
    }
  });

  it("answers a person who asked for more contrast, or whose system forces its colours", () => {
    expect(css).toContain("@media (prefers-contrast: more) {");
    // Dark follows the computer, by `color-scheme`, with no media query to wait for.
    expect(css).toContain("color-scheme: light dark;");
    expect(Object.keys(contrast).length).toBeGreaterThan(3);
    expect(Object.keys(darkContrast).length).toBeGreaterThan(3);
    expect(has("btnBlue", "forced-colors:border")).toBe(true);
    expect(
      stylesheet
        .find(
          (each) => each.within === "@media (forced-colors: active)" && each.property === "border",
        )
        ?.selector.split(", "),
    ).toEqual(expect.arrayContaining([".bar", ".indicator"]));
  });
});

describe("a model's history", () => {
  it("draws the thread and its marks: a filled dot for you, a ring for the agent, a square for a commit", () => {
    expect(L.pin.you).toContain("before:bg-quiet");
    expect(L.pin.plain).toContain("before:border-mark");
    expect(L.pin.waits).toContain("before:bg-tap");
    expect(L.pin.found).toContain("before:bg-warn-mark");
    for (const token of [
      "before:size-5",
      "before:rounded-face",
      "before:border-2",
      "after:size-2",
    ]) {
      expect(L.pin.commit, token).toContain(token);
    }
    expect(has("thread", "w-px") && has("thread", "bg-line") && has("thread", "left-thread")).toBe(
      true,
    );
    // The column of marks stands after the column of whom, and the words after the marks.
    expect(theme["--spacing-by"]).toBe("4rem");
    expect(theme["--spacing-pin"]).toBe("calc(var(--spacing-by) + 0.5rem)");
    expect(theme["--spacing-thread"]).toBe("calc(var(--spacing-pin) + 0.75rem)");
    expect(theme["--spacing-moment"]).toBe("calc(var(--spacing-pin) + 2rem)");
    expect(L.pin.plain).toContain("left-pin");
    expect(has("moment", "pl-moment")).toBe(true);
    // No mark is a letter of a terminal's: the person's lines carry no ">".
    const history = readFileSync(`${root}components/history.tsx`, "utf8");
    expect(history).not.toMatch(/kind === "you" \? ">"/);
    expect(readFileSync(`${root}components/visit.tsx`, "utf8")).not.toContain("&gt;");
    // A time stands in the third ink.
    expect(has("when", "text-note")).toBe(true);
  });

  it("keeps a first column for whom a line is from, bare, with two words", () => {
    const said = (selector: string, property: string) =>
      ownStylesheet.find((each) => each.selector === selector && each.property === property)?.value;
    expect(said(".by", "width")).toBe("var(--spacing-by)");
    expect(said(".by", "text-align")).toBe("right");
    expect(said(".by", "color")).toBe("var(--color-note)");
    expect(said('[data-who="you"] > .by, .event[data-who="you"] > .by', "color")).toBe(
      "var(--color-ink)",
    );
    expect(said('[data-who="you"] > .by, .event[data-who="you"] > .by', "font-weight")).toBe("500");
    expect(
      said(
        '.moment[data-who="agent"] + .moment[data-who="agent"] > .by, .event[data-who="agent"] + .event[data-who="agent"] > .by',
        "clip-path",
      ),
    ).toBe("inset(50%)");
    const own = ownStylesheet.filter((each) => /(^|[ ,>])\.by\b/.test(each.selector));
    expect(
      own
        .filter((each) =>
          /^(background|background-color|box-shadow|border|outline)/.test(each.property),
        )
        .map(where),
    ).toEqual([]);
    const history = readFileSync(`${root}components/history.tsx`, "utf8");
    expect(history).toMatch(/Record<Who, string> = \{ you: "You", agent: "Agent" \}/);
    expect(history).toContain('<span className="by">{WORD[who]}</span>');
    for (const file of [
      "visit.tsx",
      "events.tsx",
      "sheets.tsx",
      "gpu.tsx",
      "gauge.tsx",
      "looks.ts",
    ]) {
      expect(readFileSync(`${root}components/${file}`, "utf8")).not.toMatch(/className="by"|"by /);
    }
  });

  it("draws the gauge of a change as a strip of cells in the page's own ink, and no box", () => {
    expect(L.cell.plain).toContain("bg-line");
    expect(L.cell.edited).toContain("bg-ink");
    expect(L.cell.tuned).toContain("bg-mark");
    expect(L.cell.left).toContain("bg-ground");
    expect(L.cell.left).toContain("border-mark");
    const gauge = [L.gauge, L.how, L.reach, ...Object.values(L.cell)].join(" ").split(/\s+/);
    for (const each of gauge.filter((one) => /colou?r|bg-|border|text-/.test(split(one).utility))) {
      expect(each, each).not.toMatch(/(tap|ok|warn|cannot-undo)/);
    }
    const stripCss = ownStylesheet.filter((each) => /^\.strip\b/.test(each.selector));
    expect(stripCss.length).toBeGreaterThan(2);
    expect(
      stripCss.filter((each) => /^(background|box-shadow|border|outline)/.test(each.property)),
    ).toEqual([]);
    expect(gauge.filter((each) => /transition|animate|hover:|active:/.test(each))).toEqual([]);
  });

  it("tells the GPU's line where it runs and what it costs beside the history, not at a foot", () => {
    const gpu = readFileSync(`${root}components/gpu.tsx`, "utf8");
    expect(gpu).toContain("<aside className={L.aside}");
    expect(readFileSync(`${root}components/models.tsx`, "utf8")).toContain(
      "<WhereItRuns model={model} />",
    );
    expect(has("gpuDot", "breathes")).toBe(true);
  });
});

describe("the window's surface and motion", () => {
  it("draws no box on a page: the page is the one surface", () => {
    // A ground, a shadow or an edge all around is a box. The bar has a ground; what is pressed
    // has one; a few small marks have one; and the one soft ground (wash) belongs to code, the
    // row of after in a diff, and the model picked in the list. Nothing else.
    const BOX =
      /^(bg-(?!transparent)|box-(edge|edge-strong|over|press)|shadow|outline(-\d)?$|border$|border-\d|border-(?!x|y|t|b|l|r|s|e|none)[a-z])/;
    const boxes = (name: string) =>
      classesOf(name)
        .filter((each) => {
          const { utility } = split(each);
          return BOX.test(utility) && !/^(border-[tblrxy]|border-\w+-)/.test(utility);
        })
        .filter((each) => !/^(border-[tblr]|border-[tblr]-)/.test(split(each).utility))
        .sort();
    const BAR = ["topbar"];
    const PRESSED = ["btnBlue", "btnPlain", "btnPlainSmall", "check", "repo", "rowGo", "treeRow"];
    const MARKS = [
      "avatar",
      "waitsDot",
      "pin",
      "cell",
      "nay",
      "nayYou",
      "proofDot",
      "proofRing",
      "gpuDot",
      "stepMark",
      "picture",
      "pictureWithheld",
      "waits",
    ];
    const WASH = ["code", "codeSigned", "codeRecipe", "diffComes"];
    // The thread of a history is a fine line.
    const LINES = ["thread"];
    // A screenshot of the window has a fine edge all around, so its white keeps to itself.
    const SHOTS = ["shot"];
    // The guide is one ruled grid: its edge is fine rules meeting, not a card (no ground).
    const RULED = ["guideBox"];
    // The tiers are three panels with a fine edge, no ground and no shadow.
    const PANELS = ["tier", "tierFullest"];
    // A code host's devices (2026-12-03): a panel and its parts, a status as a pill, a tag, a
    // chip, a counter, and the box of before and after. Each by name, and no shadow.
    const HOST = [
      "panel",
      "panelHead",
      "panelInset",
      "panelRow",
      "pill",
      "tagPill",
      "chip",
      "counter",
      "diffBox",
      "diffBefore",
      "diffAfter",
      "commitList",
      "rowOpen",
      "fact",
      "holdsHead",
      "auditRow",
      "rowHash",
      "rowTag",
      "panelList",
    ];
    const allowed = new Set([
      ...BAR,
      ...PRESSED,
      ...MARKS,
      ...WASH,
      ...LINES,
      ...SHOTS,
      ...RULED,
      ...PANELS,
      ...HOST,
    ]);
    const strangers = names
      .filter((name) => boxes(name).length > 0 && !allowed.has(name))
      .map((name) => `${name}: ${boxes(name).join(" ")}`);
    expect(strangers).toEqual([]);
    // Nothing has a shadow.
    expect(everyClass.filter((each) => /^shadow/.test(split(each).utility))).toEqual([]);
    // And the stylesheet's own rules: only the marks, the progress line and the underline.
    const OWN_CSS = /^(body|\.i|\.bar|\.bar > \*|\.strip|\.indicator)$/;
    const stranger = ownStylesheet
      .filter(
        (each) =>
          /^(background|background-color|box-shadow|border|outline)$/.test(each.property) &&
          !/^(none|0|transparent)$/.test(each.value),
      )
      .flatMap((each) =>
        each.selector
          .split(/, (?![^(]*\))/)
          .filter(
            (one) =>
              !OWN_CSS.test(one) &&
              !/^(\.row \+ \.row|\.group > \.rest > \.row:first-child|:focus-visible|::selection|button|\.bar,? ?\.indicator)$/.test(
                one,
              ),
          )
          .map((one) => `${one} { ${each.property}: ${each.value} }`),
      );
    expect(stranger).toEqual([]);
  });

  it("answers the pointer and the press on everything that can be clicked", () => {
    const answers: [string, string[]][] = [
      ["btnBlue", ["hover:box-over", "active:box-press"]],
      ["btnPlain", ["hover:box-edge-strong", "active:bg-wash"]],
      ["btnPlainSmall", ["hover:box-edge-strong", "active:bg-wash"]],
      // The tabs and the list answer in ink, never blue: moving around answers nothing.
      ["tab", ["hover:text-ink", "active:text-ink"]],
      ["repo", ["hover:text-ink", "active:text-ink"]],
      ["rowGo", ["hover:before:bg-wash", "active:before:bg-line"]],
      ["check", ["hover:bg-wash", "active:bg-line"]],
      ["foldOnPage", ["hover:text-ink", "active:underline"]],
      ["foldInHistory", ["hover:text-ink", "active:underline"]],
      ["way", ["hover:underline"]],
    ];
    for (const [name, wanted] of answers) {
      for (const token of wanted) expect(has(name, token), `${name}: ${token}`).toBe(true);
    }
    expect(
      ownStylesheet.some(
        (each) => each.selector === "a:hover" && each.property === "text-decoration",
      ),
    ).toBe(true);
    expect(
      ownStylesheet.some(
        (each) => each.selector === ":focus-visible" && each.property === "outline",
      ),
    ).toBe(true);
  });

  it("never fades words under the pointer or the press", () => {
    const fading = everyClass.filter((each) => {
      const { variants, utility } = split(each);
      return (
        variants.some((variant) => /^(hover|active)$/.test(variant)) && /^opacity-/.test(utility)
      );
    });
    expect(fading).toEqual([]);
    expect(
      ownStylesheet.filter(
        (each) => /:(hover|active)/.test(each.selector) && each.property === "opacity",
      ),
    ).toEqual([]);
  });

  it("moves quietly, only to answer what the person did, and not at all for whoever asked for less", () => {
    // What is pressed answers in 120, the tab's underline slides to the tab and what opens in
    // place grows in 200, a page comes in with a fade of 300, all on one easing. Nothing else moves but the dot of what waits, the dot
    // of a GPU at work and the loading screen's eyes and line.
    const said = (selector: string, property: string) =>
      ownStylesheet.find((each) => each.selector === selector && each.property === property)?.value;
    expect(theme["--ease-out"]).toBe("cubic-bezier(0.2, 0, 0, 1)");
    expect(theme["--default-transition-duration"]).toBe("120ms");
    expect(said(".indicator", "transition-duration")).toBe("200ms");
    expect(said('[data-slot="collapsible-panel"]', "transition")).toBe(
      "height 200ms var(--ease-out)",
    );
    expect(
      said("::view-transition-old(page), ::view-transition-new(page)", "animation-duration"),
    ).toBe("300ms");
    // Never a transition of everything.
    expect(css).not.toMatch(/transition:\s*all/);
    expect(everyClass.filter((each) => split(each).utility === "transition-all")).toEqual([]);
    expect([...css.matchAll(/@keyframes ([a-z-]+)/g)].map((each) => each[1]).sort()).toEqual([
      "along",
      "blink",
      "breathe",
    ]);
    expect(everyClass.filter((each) => /^animate-/.test(split(each).utility))).toEqual([]);
    const reduced = block(css, "@media (prefers-reduced-motion: reduce) {");
    expect(reduced).toMatch(
      /\*,\s*\*::before,\s*\*::after \{\s*animation: none;\s*transition: none;/,
    );
    expect(reduced).toContain("::view-transition-group(*)");
    // The page comes in by the view transition React and Next.js make of a navigation.
    expect(readFileSync(`${root}components/shell.tsx`, "utf8")).toContain(
      '<ViewTransition name="page">',
    );
  });
});

describe("the classes of the window", () => {
  it("are Tailwind's, made from the theme, or hooks that carry no rule", () => {
    const unknown = everyClass.filter((token) => !known.get(token) && !HOOKS.includes(token));
    expect(unknown).toEqual([]);
    expect(
      classesOfStylesheet.filter((each) => HOOKS.includes(each) && !COMPONENT_CSS.includes(each)),
    ).toEqual([]);
    expect(classesOfStylesheet.sort()).toEqual([...COMPONENT_CSS].sort());
  });

  it("have no bracketed value that the theme has no word for", () => {
    // A bracket in a variant is a selector (`[.moment_&]:`, `data-[tone=ok]:`). A bracket in a
    // utility is a value, and the few there are say what the theme cannot: the grids of a
    // few columns, and the system's own colours.
    const ALLOWED = [
      // A diff's rows: its word, then what it says.
      "grid-cols-[4rem_minmax(0,1fr)]",
      // The pairs of a question, a report's verdicts, and the guide's types of AI.
      "grid-cols-[6rem_minmax(0,1fr)]",
      // An image model's pictures before and after, two squares of one size, and the caption.
      "grid-cols-[7rem_7rem_minmax(0,1fr)]",
      // A step's number, then its words.
      "grid-cols-[2.5rem_minmax(0,1fr)]",
      // A model in the list: its mark, then its name with what is said of it under the name.
      "bg-[CanvasText]",
      "bg-[GrayText]",
      "outline-[GrayText]",
      // The mark of a fold turns, and nothing else moves.
      "transition-[rotate]",
    ];
    const bracketed = everyClass
      .map((token) => split(token).utility)
      .filter((utility) => /[[(]/.test(utility) && !/^\[/.test(utility));
    expect([...new Set(bracketed)].sort()).toEqual([...ALLOWED].sort());
  });

  it("are made only in the shared strings and in the few hooks of a component", () => {
    const literal = sourcesOf().flatMap((file) =>
      [...readFileSync(`${root}${file}`, "utf8").matchAll(/className="([^"]*)"/g)].flatMap((each) =>
        (each[1] ?? "").split(/\s+/).filter(Boolean),
      ),
    );
    expect([...new Set(literal)].sort()).toEqual([
      "bar",
      "by",
      "gpu",
      "indicator",
      "sr-only",
      "strip",
    ]);
  });
});

// The window only shows (docs/design.md, "The window"). Whatever is asked or answered is done
// in the person's own agent, so the window has a button only for what is the person's alone
// (the owner's word, 2026-11-30): signing in and out, agreeing to the rules of use, letting an
// agent in and removing one, and the plan. A new `<Button` anywhere in the window fails this
// until it is named here, with its reason.

/** Every `<Button` of the window's own sources, by file, with the words inside it. */
/**
 * The window's links an agent may follow are drawn by the UI SDK's Button as links, in one place
 * (components/goes.tsx): they are no button, and are held apart below.
 */
const LINKS = "components/goes.tsx";

function buttons(): string[] {
  const found: string[] = [];
  for (const file of sourcesOf().filter((each) => each !== LINKS)) {
    const source = readFileSync(`${root}${file}`, "utf8");
    for (const at of source.matchAll(/<Button\b/g)) {
      let depth = 0;
      let end = at.index;
      for (; end < source.length; end++) {
        const char = source[end];
        if (char === "{") depth++;
        else if (char === "}") depth--;
        else if (char === ">" && depth === 0) break;
      }
      const close = source.indexOf("</Button>", end);
      const words = source
        .slice(end + 1, close)
        .replace(/\{" "\}/g, " ")
        .replace(/\s+/g, " ")
        .trim();
      found.push(`${file}: ${words}`);
    }
  }
  return found.sort();
}

describe("the window only shows", () => {
  it("has no toggle, no input and nothing that opens on top", () => {
    const using = sourcesOf().filter((file) =>
      /<(Toggle|Toolbar|Input|Textarea|Dialog|AlertDialog|Popover|Drawer|Tooltip|Toast|Menu|HoverCard)\b|@ui-sdk\/react\/(dialog|alert-dialog|popover|drawer|tooltip|toast|menu|hover-card|input)"/.test(
        readFileSync(`${root}${file}`, "utf8"),
      ),
    );
    expect(using).toEqual([]);
  });

  it("has a button only for what an agent cannot do, or must not", () => {
    expect(buttons()).toEqual(
      [
        "components/first.tsx: Sign in with Hugging Face",
        "components/agree.tsx: Agree and continue",
        "components/agree.tsx: Sign out",
        "components/connect.tsx: Allow",
        "components/connect.tsx: Do not allow",
        "components/pages.tsx: Remove",
        "components/pages.tsx: Sign out",
        "components/pages.tsx: Subscribe for {plan.price}",
      ].sort(),
    );
  });

  it("marks every press that is the person's alone for an agent in the browser, and hides what a model gave to a test that must refuse", () => {
    // Each of the window's buttons and its one checkbox carries the person's sentence, so the
    // UI SDK's bridge refuses an agent that tries it (lib/bridge.ts).
    for (const file of sourcesOf().filter((each) => each !== LINKS)) {
      const text = readFileSync(`${root}${file}`, "utf8");
      for (const found of text.matchAll(/<(Button|Checkbox)\b(?!Indicator)[^>]*>/gs)) {
        expect(found[0], `${file}: ${found[0].slice(0, 60)}`).toMatch(
          /data-agent-confirm=\{THE_PERSONS\.\w+\}/,
        );
      }
    }
    const sheets = readFileSync(`${root}components/sheets.tsx`, "utf8");
    const fold = sheets.slice(
      sheets.indexOf("function GaveToRefuse"),
      sheets.indexOf("function Refusals"),
    );
    expect(fold).toContain("<Collapsible className={L.lines} data-agent-hidden>");
    expect(fold).not.toContain("keepMounted");
  });

  it("draws a link an agent may follow by the UI SDK's Button only as a link, never as a button", () => {
    const goes = readFileSync(`${root}${LINKS}`, "utf8");
    expect([...goes.matchAll(/<Button\b/g)]).toHaveLength(1);
    expect(goes).toContain("render={inPage ? <a href={href} /> : <Link href={href} />}");
  });

  it("has one checkbox, for agreeing to the rules of use, with its words beside it", () => {
    const found = sourcesOf().flatMap((file) =>
      [...readFileSync(`${root}${file}`, "utf8").matchAll(/<Checkbox\b(?!Indicator)/g)].map(
        () => file,
      ),
    );
    expect(found).toEqual(["components/agree.tsx"]);
    const agree = readFileSync(`${root}components/agree.tsx`, "utf8");
    expect(agree).toContain(
      'export const AGREE_WORDS = "I have read the rules of use and agree to them.";',
    );
    // It waits for the box, reachable and saying why, and stays pending by the UI SDK's own
    // way while the records take it.
    expect(agree).toMatch(
      /disabled=\{!ticked\}\s+focusableWhenDisabled\s+aria-describedby=\{words\}/,
    );
    expect(agree).toContain("<Label className={L.agreeLine}>");
  });

  it("sets the guide as one ruled grid: fine lines on every side, drawn once, no gaps and no ground", () => {
    // The grid's own edge, with the medium corner, draws its outside; each cell its right and
    // bottom, the last ones falling under the edge.
    expect(L.guideBox.split(" ")).toEqual(
      expect.arrayContaining(["overflow-hidden", "rounded-md", "border", "border-line"]),
    );
    expect(L.guideBody.split(" ")).toEqual(
      expect.arrayContaining([
        "-mr-px",
        "-mb-px",
        "grid-cols-1",
        "snug:not-narrow:grid-cols-2",
        "not-snug:grid-cols-3",
      ]),
    );
    expect(L.guideBody).not.toMatch(/\bgap-/);
    expect(Object.keys(L.guideCell).sort()).toEqual(
      guide()
        .map((each) => each.name)
        .sort(),
    );
    expect([...GUIDE_ORDER].sort()).toEqual(Object.keys(L.guideCell).sort());
    for (const [name, cell] of [...Object.entries(L.guideCell), ["Which AI", L.guideWhich]]) {
      const classes = (cell ?? "").split(" ");
      // Its right and bottom line, the same room on every side, and nothing else of a box.
      for (const token of ["border-r", "border-b", "border-line", "p-8"]) {
        expect(classes, name).toContain(token);
      }
      expect(
        classes.some((each) => /(^|:)(border-[tl]\b|border$|bg-|shadow|rounded)/.test(each)),
        name,
      ).toBe(false);
    }
    // Every row complete: thirds (Prove, Work as a team, Change; Start, Undo, which AI), and
    // halves (Prove, Work as a team; Change, which AI; Start, Undo).
    const at = (name: string, prefix: string) =>
      ((name === "Which AI" ? L.guideWhich : L.guideCell[name]) ?? "")
        .split(" ")
        .find((each) => each.startsWith(prefix))
        ?.slice(prefix.length);
    const thirds = ["Prove", "Work as a team", "Change", "Start", "Undo", "Which AI"];
    expect(
      thirds.map((name) => at(name, "not-snug:order-") ?? at(name, "not-narrow:order-")),
    ).toEqual(["1", "2", "3", "4", "5", "6"]);
    const halves = ["Prove", "Work as a team", "Change", "Which AI", "Start", "Undo"];
    expect(
      halves.map((name) => at(name, "snug:not-narrow:order-") ?? at(name, "not-narrow:order-")),
    ).toEqual(["1", "2", "3", "4", "5", "6"]);
    // A team works in the order it goes: branch, merge, pull request, pull, push, tag.
    expect(
      guide()
        .find((each) => each.name === "Work as a team")
        ?.entries.map((each) => each.verb),
    ).toEqual(["branch", "merge", "pull request", "pull", "push", "tag"]);
  });

  it("waits in one way: the loading screen is the one mark that moves, and a part that waits holds its room, still", () => {
    const shell = readFileSync(`${root}components/shell.tsx`, "utf8");
    const loading = shell.slice(
      shell.indexOf("export function Loading"),
      shell.indexOf("export function Waiting"),
    );
    const waiting = shell.slice(shell.indexOf("export function Waiting"));
    // The lockup and the UI SDK's progress line, while the window finds out who is there.
    expect(loading).toContain("<Lockup large />");
    expect(loading).toContain(
      '<Progress value={null} aria-label="Loading" className={L.loadingLine}>',
    );
    // A part that waits: no progress, no motion; the heading's line and three fine rules.
    expect(waiting).not.toContain("Progress");
    expect(waiting).toContain('aria-busy="true"');
    expect(L.waiting).toContain("min-h-view");
    expect(L.waitingHead).toBe("block h-9");
    expect(L.waitingRow).toBe("block border-t border-t-line");
    for (const look of [L.waiting, L.waitingHead, L.waitingRows, L.waitingRow]) {
      expect(look).not.toMatch(/animate|transition|bg-|shadow|rounded/);
    }
    // An indeterminate progress line stands on the loading screen alone.
    for (const file of sourcesOf()) {
      const text = readFileSync(`${root}${file}`, "utf8");
      if (file !== "components/shell.tsx") expect(text, file).not.toContain("value={null}");
      // No other mark of waiting: no spinner, no skeleton, no pulse of a framework's own.
      expect(text, file).not.toMatch(/animate-(spin|pulse|ping|bounce)|[Ss]keleton|[Ss]pinner/);
    }
    // One timing and easing: what moves takes the theme's ease, and nothing moves for
    // whoever asked for less motion.
    const css = readFileSync(`${root}app/globals.css`, "utf8");
    for (const each of css.matchAll(/animation:\s*([^;]+);/g)) {
      const rule = each[1] ?? "";
      if (rule.trim() === "none") continue;
      expect(rule, rule).toMatch(/var\(--ease-out\)|ease-in-out/);
    }
    expect(css).toMatch(/@media \(prefers-reduced-motion: reduce\)[\s\S]*animation: none;/);
  });

  it("sets the three tiers as three panels, the page's one place with cards, built alike", () => {
    expect(L.pricing).toContain(L.grid12);
    expect(L.pricing).toContain("border-t");
    // Four columns each, a fine edge and the medium corner, the same room on every side, no
    // ground and no shadow; Team's edge in the ink, the others' in the rule's colour.
    for (const [look, edge] of [
      [L.tier, "border-line"],
      [L.tierFullest, "border-ink"],
    ] as const) {
      const classes = look.split(" ");
      for (const token of ["wide:col-span-4", "rounded-md", "border", "p-8", edge]) {
        expect(classes).toContain(token);
      }
      expect(look).not.toMatch(/\b(bg-|shadow|box-edge|rounded-(?!md))/);
    }
    expect(L.tier.replace("border-line", "")).toBe(L.tierFullest.replace("border-ink", ""));
    for (const look of [L.tierPrice, L.tierGives, L.tierLead, L.pricingHead, L.pricingAfter]) {
      expect(look).not.toMatch(/\b(bg-|shadow|rounded|border)/);
    }
  });

  it("ends the landing page in two halves sharing a top line, then the page's last line", () => {
    expect(L.closing).toContain(L.grid12);
    expect(L.closing).toContain("border-t");
    expect(L.closing).toContain("items-start");
    expect(L.closingCall).toContain("wide:col-span-6");
    expect(L.closingName.split(" ")).toEqual(
      expect.arrayContaining(["wide:col-span-6", "wide:col-start-7", "max-w-read"]),
    );
    expect(L.foot.split(" ")).toEqual(
      expect.arrayContaining(["border-t", "border-t-line", "justify-between", "py-8"]),
    );
    expect(L.footLinks).toContain("text-note");
    // Right under the first screen, the three steps and the three values: thirds of the one grid.
    expect(L.steps).toContain(L.grid12);
    expect(L.values).toContain(L.grid12);
    expect(L.landingStep).toContain("wide:col-span-4");
  });

  it("shows the real window on the landing page: one picture of a model's page, a fine edge", () => {
    expect(L.hero).toContain("wide:col-span-7");
    // Its own shape, the whole width it is given, and a fine edge: no corner, ground or shadow.
    expect(L.shot.split(" ").sort()).toEqual(
      ["shot", "block", "h-auto", "w-full", "rounded-lg", "border", "border-line"].sort(),
    );
  });

  it("lays every page on one content width, one grid of twelve columns and one scale of room", () => {
    // One content width, the bar's and every page's.
    expect(theme["--container-content"]).toBe("80rem");
    expect(theme["--spacing-edge"]).toBe(
      "max(var(--spacing-gutter), calc(50vw - var(--container-content) / 2))",
    );
    // One grid: twelve columns with a gap of 2 units, from 1,100 wide.
    expect(L.grid12).toBe("grid gap-x-8 wide:grid-cols-12");
    for (const name of ["landing", "set", "opened", "homeView", "signInPage", "todo"]) {
      expect(classesOf(name), name).toEqual(
        expect.arrayContaining(["gap-x-8", "wide:grid-cols-12"]),
      );
    }
    // Halves: the first six columns, and the last six.
    // The landing page: the north on five columns, the picture of a model's page on seven.
    expect(classesOf("landingSay")).toContain("wide:col-span-5");
    expect(classesOf("hero")).toContain("wide:col-span-7");
    for (const name of ["setHead", "signInHead"]) {
      expect(classesOf(name), name).toContain("wide:col-span-6");
    }
    // Home: what waits on five columns, the latest changes on the other seven.
    expect(classesOf("homeWaits")).toContain("wide:col-span-5");
    expect(classesOf("homeLatest")).toEqual(
      expect.arrayContaining(["wide:col-span-7", "wide:col-start-6"]),
    );
    for (const name of ["setBody", "signInWay"]) {
      expect(classesOf(name), name).toEqual(
        expect.arrayContaining(["wide:col-span-6", "wide:col-start-7"]),
      );
    }
    // The models as repositories: one ruled row a model, across the page, with no ground;
    // a model's page as a header over its tabs.
    expect(classesOf("repo")).toEqual(expect.arrayContaining(["border-b", "py-3"]));
    expect(classesOf("repo").some((each) => /bg-/.test(each))).toBe(false);
    expect(classesOf("repoList")).toContain("border-t");
    // Room between the parts of a page from the one scale (Carbon's): 8, 12, 16, 24, 32, 48,
    // 64 and 96, in quarters 2 to 24.
    const LAYOUT = [
      "main",
      "page",
      "readsBody",
      "head",
      "landing",
      "landingSay",
      "cta",
      "set",
      "setHead",
      "setBody",
      "guideWhich",
      "guideLines",
      "homeView",
      "homeWaits",
      "homeLatest",
      "homeAsked",
      "homeChanges",
      "panel",
      "opened",
      "story",
      "signIn",
      "signInPage",
      "signInWay",
      ...Object.keys(L.guideCell).map(() => "guideCellAny"),
    ];
    const STEP = /^(?:[a-z-]+:)*(gap|gap-x|gap-y|py|pt|pb)-(\d+)$/;
    const off = LAYOUT.flatMap((name) =>
      classesOf(name)
        .map((token) => STEP.exec(token))
        .filter(
          (found) =>
            found !== null &&
            found[1] !== "gap-x" &&
            !["2", "3", "4", "6", "8", "12", "16", "24"].includes(found[2] ?? ""),
        )
        .map((found) => `${name}: ${found?.[0]}`),
    );
    expect(off).toEqual([]);
    for (const cell of Object.values(L.guideCell)) {
      expect(
        cell.split(" ").filter((each) => STEP.test(each) && !/-(2|3|4|6|8|12|16|24)$/.test(each)),
      ).toEqual([]);
    }
  });

  it("names every tab of the browser '<what> · LobotoRoboto'", () => {
    for (const file of sourcesOf()) {
      const text = readFileSync(`${root}${file}`, "utf8");
      for (const title of text.matchAll(/<title>([^<{]+)<\/title>/g)) {
        expect(title[1], file).toMatch(/^(LobotoRoboto|.+ · LobotoRoboto)$/);
      }
    }
    for (const page of [
      "components/home.tsx",
      "components/pages.tsx",
      "components/guide.tsx",
      "components/rules.tsx",
      "components/models.tsx",
      "app/not-found.tsx",
    ]) {
      expect(readFileSync(`${root}${page}`, "utf8"), page).toMatch(/<Title where=/);
    }
  });
});
