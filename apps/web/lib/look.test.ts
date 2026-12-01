import { readdirSync, readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { compile } from "tailwindcss";
import { describe, expect, it } from "vitest";
import * as L from "../components/looks";
import { PANES } from "./room";

// The window's look is held to a few measures. app/globals.css says them at its top, as the
// theme of Tailwind CSS (the one place they are declared), and the components use them as
// classes: the shared ones in components/looks.ts, the rest in the components themselves.
// This reads the stylesheet, the classes and what Tailwind makes of them, and checks each
// measure, so that the next change keeps them.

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

const theme = tokens(block(css, "@theme static"));
const rootOf = (media: string) => tokens(block(block(css, media), ":root"));
// The dark stands under one name on the page, and is not the computer's to choose.
const DARK = ':root[data-theme="dark"]';
const dark = tokens(block(css, DARK));
const contrast = rootOf("@media (prefers-contrast: more) {");
const darkContrast = tokens(
  block(
    block(
      css,
      "@media (prefers-contrast: more) {",
      css.lastIndexOf("@media (prefers-contrast: more) {"),
    ),
    DARK,
  ),
);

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
  "acts",
  "agree",
  "ask",
  "begins",
  "brand",
  "brief",
  "btn",
  "check",
  "can",
  "cell",
  "code",
  "comes",
  "diff",
  "done",
  "edited",
  "ended",
  "entry",
  "event",
  "face",
  "fine",
  "foot",
  "found",
  "from",
  "gauge",
  "go",
  "goes",
  "good",
  "group",
  "group/fold",
  "group/moment",
  "head",
  "held",
  "history",
  "holds",
  "how",
  "inside",
  "label",
  "left",
  "line",
  "links",
  "lone",
  "look",
  "main",
  "matter",
  "model",
  "models",
  "moment",
  "more",
  "named",
  "name",
  "nay",
  "new",
  "none",
  "off",
  "ok",
  "page",
  "pair",
  "pane",
  "panes",
  "pin",
  "plain",
  "rail",
  "reach",
  "reads",
  "rest",
  "row",
  "rule",
  "say",
  "says",
  "section",
  "side",
  "signed",
  "split",
  "start",
  "status",
  "stop",
  "story",
  "stage",
  "tell",
  "tests",
  "thread",
  "thumb",
  "title",
  "todo",
  "trouble",
  "tuned",
  "val",
  "waits",
  "warn",
  "warnline",
  "way",
  "when",
  "which",
  "who",
  "whole",
  "win",
  "word",
  "wraps",
  "you",
  "blue",
  "back",
  "dot",
  "lines",
  "hint",
  "fold",
  // The proof (2026-11-30): a commit's short hash, its line of marks and its row of folds;
  // and the screens that stand without the list, their first line, and the sign-in.
  "hash",
  "proof",
  "folds",
  "bare",
  "first",
  "landing",
];
/** The classes the stylesheet itself has a rule for, because they depend on their neighbours. */
const COMPONENT_CSS = [
  "bar",
  "by",
  "ended",
  "event",
  "group",
  "i",
  "inside",
  "moment",
  "rest",
  "row",
  "section",
  "strip",
  "win",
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

// The four sizes of letters and the height of line of each, in pixels where a browser's
// own size of letters is 16. The stylesheet writes them in rem, so that they follow the
// size a person set: 16 to one.
const SIZES = [14, 16, 20, 24].map(rem);
const LINE_OF: Record<string, string> = {
  [rem(14)]: rem(20),
  [rem(16)]: rem(24),
  [rem(20)]: rem(24),
  [rem(24)]: rem(32),
};
// The unit all of them are measured in follows the window: a hundredth of its width,
// never under the size a person set in their browser, never over twice it.
const FOLLOWS = "clamp(100%, 1vw, 200%)";
const follows = (each: Said) => each.selector === "html" && each.value === FOLLOWS;

describe("the window's look", () => {
  it("has four sizes of letters and no more", () => {
    // Tailwind's own sizes are switched off: the theme has these four, each with its line.
    const sizes = Object.fromEntries(
      Object.entries(under("--text-")).filter(([name]) => !name.endsWith("-height")),
    );
    expect(Object.values(sizes).sort()).toEqual([...SIZES].sort());
    for (const size of Object.values(sizes)) {
      const name = Object.keys(sizes).find((each) => sizes[each] === size);
      expect(theme[`--text-${name}--line-height`], `${name}`).toBe(LINE_OF[size]);
    }
    // Every size that is written, in the stylesheet and in what the classes make, is one of them.
    const others = [
      ...ofBuilt(/^font-size$/),
      ...ownStylesheet.filter((e) => e.property === "font-size"),
    ]
      .map((each) => ({ ...each, value: resolved(each.value) }))
      .filter((each) => !SIZES.includes(each.value) && each.value !== "0" && !follows(each));
    expect(others.map(where)).toEqual([]);
    for (const each of [...ofBuilt(/^font$/)]) {
      const size = /([\d.]+rem) ?\/ ?([\d.]+rem)/.exec(each.value);
      if (!size) continue; // "inherit"
      expect(SIZES, where(each)).toContain(size[1]);
      expect(size[2], where(each)).toBe(LINE_OF[size[1] ?? ""]);
    }
  });

  it("gives each size of letters one height of line", () => {
    // Every height of line that a class makes is the height of one of the theme's sizes.
    const heights = ofBuilt(/^line-height$/).map((each) =>
      resolved(each.value.replace(/^var\(--tw-leading, (var\([^)]*\))\)$/, "$1")),
    );
    expect(heights.length).toBeGreaterThan(0);
    expect(heights.filter((value) => ![rem(20), rem(24), rem(32), "0"].includes(value))).toEqual(
      [],
    );
    // No class asks for a height of line of its own.
    expect(everyClass.filter((each) => /^leading-/.test(split(each).utility))).toEqual([]);
    // And the sizes come in pairs: a size is never said without its line, in the stylesheet.
    for (const size of ownStylesheet.filter((e) => e.property === "font-size")) {
      if (size.value === "0" || follows(size)) continue;
      const height = ownStylesheet.find(
        (each) => each.rule === size.rule && each.property === "line-height",
      );
      expect(height?.value, where(size)).toBe(LINE_OF[size.value]);
    }
  });

  it("lets the letters follow the window, and never go under a person's own size", () => {
    // The owner, 2026-11-26: "It doesnt fit my laptop well it looks realmy little", "It
    // needs to fit the users window dynamically". One rule sizes every letter of the
    // window, in units a person's own setting moves, and no other rule looks at the
    // window's width to size a letter.
    expect(stylesheet.find((e) => e.selector === "html" && e.property === "font-size")?.value).toBe(
      FOLLOWS,
    );
    expect(
      [...ofBuilt(/^font-size$/), ...ownStylesheet.filter((e) => e.property === "font-size")]
        .filter((each) => /v[wh]|px/.test(each.value) && !follows(each))
        .map(where),
    ).toEqual([]);
    // The transcript's own measures are in letters, so that they follow too.
    expect(theme["--spacing-moment"]).toBe("calc(var(--spacing-by) + 3ch)");
    expect(theme["--spacing-c2"]).toBe("2ch");
    expect(L.pin.plain.includes("w-c2")).toBe(true);
    expect(has("moment", "pl-moment")).toBe(true);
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
  });

  it("has three corners, and round for dots", () => {
    expect(under("--radius-")).toEqual({ sm: "0.25rem", md: "0.5rem", lg: "0.75rem", full: "50%" });
    expect(
      [
        ...ofBuilt(/^border-(top-|bottom-)?(left-|right-)?radius$/),
        ...ownStylesheet.filter((e) => /radius/.test(e.property)),
      ]
        .filter(
          (each) => !["0.25rem", "0.5rem", "0.75rem", "50%", "0"].includes(resolved(each.value)),
        )
        .map(where),
    ).toEqual([]);
  });

  it("keeps room in steps of 4, and sizes too", () => {
    // 1 is a fine line, and 2 seats a mark on its line.
    const fits = (n: number) => n % 4 === 0 || Math.abs(n) === 1 || Math.abs(n) === 2;
    const spacing = under("--spacing-");
    for (const [name, value] of Object.entries(spacing)) {
      expect(
        pixels(resolved(value.replace(/--spacing-/g, "--spacing-"))).every(fits),
        `${name}: ${value}`,
      ).toBe(true);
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
      "tell",
      "lone",
    ]);
    const room: string[] = [];
    for (const token of everyClass) {
      const { utility } = split(token);
      const found = ROOM.exec(utility) ?? SIZE.exec(utility);
      if (found && !KEYS.has(found[2] ?? "")) room.push(token);
    }
    expect(room).toEqual([]);
    expect(everyClass.filter((each) => ROOM.test(split(each).utility)).length).toBeGreaterThan(80);
    // Room is a step of 4 in the quarters that the stylesheet's own rules write, too.
    const ownRoom = ownStylesheet.filter((each) =>
      /^(padding|margin|gap|row-gap|column-gap|inset|top|right|bottom|left)(-(top|right|bottom|left|block|inline))?$/.test(
        each.property,
      ),
    );
    expect(ownRoom.filter((each) => !pixels(resolved(each.value)).every(fits)).map(where)).toEqual(
      [],
    );
  });

  it("writes no colour outside the theme", () => {
    // Every colour is a token of the theme, with the meaning its name says; a rule uses one
    // by its name. The few system colours of forced-colors mode are the only others.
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
    const COLOUR_NAMES = Object.keys(under("--color-")).sort();
    expect(COLOUR_NAMES).toEqual(
      [
        "cannot-undo",
        "edge",
        "fill",
        "ground",
        "hair",
        "ink",
        "line",
        // The mark's own four, which stay the light's in the dark.
        "logo-face",
        "logo-ink",
        "mark",
        "marked",
        "note",
        "ok",
        "pick",
        "side",
        "tap",
        "tap-ground",
        "tap-ink",
        "tap-over",
        "tap-press",
        "warn",
        "warn-mark",
      ].sort(),
    );
    // A colour of Tailwind's own palette is no class: none of its names is made.
    for (const token of [
      "bg-red-500",
      "text-blue-600",
      "border-gray-200",
      "bg-white",
      "text-black",
      "p-7",
      "text-xl",
      "rounded-xl",
      "font-bold",
    ]) {
      expect(real(token), token).toBe(false);
    }
  });

  it("makes a button 40 high and a small one 32", () => {
    expect(theme["--spacing-10"]).toBe("2.5rem");
    expect(theme["--spacing-8"]).toBe("2rem");
    expect(
      has("btn", "h-10") &&
        has("btnPlain", "h-10") &&
        has("btnBlue", "h-10") &&
        has("btnStop", "h-10"),
    ).toBe(true);
    expect(has("btnPlainSmall", "h-8")).toBe(true);
    // Under a finger, whatever can be pressed is at least 44 high.
    expect(theme["--spacing-11"]).toBe("2.75rem");
    for (const name of ["btn", "model", "who"])
      expect(has(name, "coarse:min-h-11"), name).toBe(true);
    expect(has("btnPlainSmall", "coarse:after:h-11")).toBe(true);
    expect(has("way", "coarse:after:h-11") && has("foldOnPage", "coarse:after:h-11")).toBe(true);
    // The list of your models, and beside it a page, whose parts are at most a hundred
    // letters wide.
    expect(theme["--spacing-60"]).toBe("15rem");
    expect(has("side", "w-60")).toBe(true);
    expect(classesOf("page").filter((each) => /max-w/.test(each))).toEqual([]);
    expect(has("pageReads", "max-w-read") && theme["--container-read"]).toBe("75ch");
    // Room follows the window: around the sheet, over a page's name, and at its sides.
    expect(theme["--spacing-gutter"]).toBe("2.5rem");
    expect(has("page", "px-gutter") && has("page", "pb-16") && theme["--spacing-16"]).toBe("4rem");
    // The window has a first line and a last line across both panes, as a terminal's
    // screen has: the names at the top, and at the foot what is the person's own and the
    // status line. They are of one height, which follows the letters, and each is parted
    // from what is between them by one fine rule.
    expect(theme["--spacing-bar"]).toBe("3rem");
    expect(
      has("brand", "h-bar") &&
        has("head", "h-bar") &&
        has("foot", "h-bar") &&
        has("status", "min-h-bar"),
    ).toBe(true);
    expect(has("brand", "border-b") && has("brand", "border-b-line")).toBe(true);
    expect(has("head", "border-b") && has("head", "border-b-line")).toBe(true);
    expect(has("foot", "border-t") && has("foot", "border-t-line")).toBe(true);
    expect(theme["--color-line"]).toBeDefined();
    // The window fills the browser's window: nothing holds it to a width of its own. It is
    // laid out in panes by the same measures as the stylesheet lays them out. Nothing is
    // enlarged.
    for (const name of ["win", "winPanes"])
      expect(
        classesOf(name).filter((each) => /max-w/.test(each)),
        name,
      ).toEqual([]);
    expect(css).toContain(`@custom-variant panes (@media ${PANES});`);
    expect(PANES).toBe("(min-width: 1100px)");
    // Nothing is laid over the sheet's corners: a page keeps its own sides, in panes too.
    expect(classesOf("page").filter((each) => /^panes:/.test(each))).toEqual([]);
    // An edge between two panes is wide enough to be caught with a pointer, and is the one
    // fine rule that parts them: grey, and blue while it is pointed at.
    expect(theme["--spacing-4"]).toBe("1rem");
    expect(has("split", "w-4") && has("split", "after:w-px") && has("split", "after:bg-line")).toBe(
      true,
    );
    expect(
      has("split", "data-hovering:after:bg-tap") && has("split", "data-dragging:after:bg-tap"),
    ).toBe(true);
    // Each pane moves by itself when it holds a lot, and shows it: a thin bar of the
    // UI SDK's scroll area, there whenever a pane holds more than fits.
    expect(has("rail", "opacity-0") && has("rail", "data-visible:opacity-100")).toBe(true);
    expect(theme["--spacing-1"]).toBe("0.25rem");
    expect(has("thumb", "w-1")).toBe(true);
    expect(ownBuilt.filter((each) => each.property === "zoom").map(where)).toEqual([]);
  });

  it("draws the line of the transcript and its marks in the colours that mean something", () => {
    // The mark of what waits is blue, of what a check found amber, of the agent a small dot.
    expect(classesOf("pin").includes("before:bg-tap")).toBe(true);
    expect(L.pin.waits.includes("before:bg-tap")).toBe(true);
    expect(L.pin.found.includes("before:bg-warn-mark")).toBe(true);
    expect(L.pin.plain.includes("before:bg-mark")).toBe(true);
    // The mark's column is two letters wide, and the line runs through it, one pixel wide,
    // in the colour of the fine rules. The elbow under a line that opens is of the same
    // colour.
    expect(L.pin.plain.includes("w-c2")).toBe(true);
    expect(has("thread", "w-px") && has("thread", "bg-line")).toBe(true);
    expect(has("inside", "before:border-l-line") && has("inside", "before:border-b-line")).toBe(
      true,
    );
    expect(has("inside", "before:border-l") && has("inside", "before:border-b")).toBe(true);
    // A time stands in the second ink, never the third: that is for marks.
    expect(has("when", "text-note") && !has("when", "text-mark")).toBe(true);
    // The fine rule between two groups, and over the status line, is one pixel high.
    expect(has("rule", "h-px") && theme["--spacing-px"]).toBe("1px");
  });

  it("colours a mark, a heading or a line, and never a whole event by the name of its kind", () => {
    // An event carries its kind as a class (`waits`, `ok`, `found`). A rule for that bare
    // class would colour everything in the event: twice a whole event came out blue, or
    // green. The colours are given to the mark, to a finished change's heading, to the
    // line that says where a question is answered, and to the tests' line. No kind has a
    // rule of its own in the stylesheet, and none is the class of a rule in what is made.
    for (const kind of ["waits", "ok", "found", "runs", "you", "plain"]) {
      expect(classesOfStylesheet, kind).not.toContain(kind);
    }
    expect(has("waits", "text-tap")).toBe(true);
    expect(has("eventMark", "text-ok") && has("endedMark", "text-ok")).toBe(true);
    expect(has("heading", "[.moment.ok>.matter_&]:text-ok")).toBe(true);
    expect(has("tests", "text-ok") && has("testsWarn", "text-warn")).toBe(true);
    // Green stands on a mark, on a finished change's heading, on the tests, and on a verdict
    // that is as it should be: never on a whole line or on an event.
    const GREEN = names.filter((name) =>
      classesOf(name).some((each) => /(^|:)text-ok$/.test(each)),
    );
    expect(GREEN.sort()).toEqual(
      // The proof's ✓ (2026-11-30) is green too: a mark of what is as it should be.
      [
        "endedMark",
        "eventMark",
        "foldInk",
        "heading",
        "pin",
        "proofMark",
        "tests",
        "valGood",
      ].sort(),
    );
    expect(L.foldInk.good).toBe("text-ok");
    // Amber is the colour of what a check found, as words or as a fine line, and nothing else.
    const AMBER = names.filter((name) =>
      classesOf(name).some((each) => /(^|:)(text|bg|border-l|before:bg)-warn(-mark)?$/.test(each)),
    );
    expect(AMBER.sort()).toEqual(
      [
        "dotLook",
        "endedFound",
        "foldInk",
        "modelSaysLook",
        "pin",
        // The proof's ! (2026-11-30): what a check found, as a mark.
        "proofMark",
        "testsWarn",
        "valOff",
        "warnline",
      ].sort(),
    );
    // Red is the yes to what cannot be taken back, and nothing else.
    const RED = names.filter((name) =>
      classesOf(name).some((each) => /(^|:)text-cannot-undo$/.test(each)),
    );
    // And the words of Settings' last row (2026-11-30): deleting the account cannot be taken
    // back. It is no button: it is asked by the agent and answered in the app's form.
    expect(RED.sort()).toEqual(["btnStop", "cannotUndo"]);
  });

  it("is blue at rest only where it waits for the person or is theirs to press", () => {
    // The owner's word, 2026-11-30: blue is yours to press, or it waits for you. At rest it
    // is a link, the ground of a page's one main button, a fold's mark, what waits, and the
    // rule of the model that is chosen; every other pressable thing turns blue only while it
    // is pointed at or has the keyboard. A new name here is a new blue thing at rest.
    const AT_REST =
      /^(before:)?(aria-\[current=page\]:(before:)?)?(text-tap|bg-tap|bg-tap-ground)$/;
    const blue = names.filter((name) => classesOf(name).some((each) => AT_REST.test(each)));
    expect(blue.sort()).toEqual(
      [
        // A page's one main button: Sign in, Allow, Agree and continue.
        "btnBlue",
        // What waits for the person: its dot, its mark on the thread, its words.
        "dot",
        "dotNone",
        "pin",
        "proofDot",
        "waits",
        "modelSaysYou",
        // The chosen model's rule, its words staying in the ink.
        "model",
        // The mark of a fold, and a way that leads somewhere.
        "foldInk",
        "turnsInHistory",
        "turnsAfter",
        "treeTurns",
        "way",
        "wayBack",
      ].sort(),
    );
    // And a link in running words.
    expect(
      ownStylesheet.find((each) => each.selector === "a" && each.property === "color")?.value,
    ).toBe("var(--color-tap)");
  });

  it("keeps a first column for whom a line is from: of the system, bare, and two words", () => {
    // Its width is one measure of the theme, in letters like the column of marks, wide enough
    // for "Agent" and the room before the mark; the marks and the thread stand after it.
    expect(theme["--spacing-by"]).toBe("8ch");
    const by = (selector: RegExp) => ownStylesheet.filter((each) => selector.test(each.selector));
    const said = (selector: string, property: string) =>
      ownStylesheet.find((each) => each.selector === selector && each.property === property)?.value;
    expect(said(".by", "width")).toBe("var(--spacing-by)");
    expect(has("pin", "left-by") || L.pin.plain.includes("left-by")).toBe(true);
    expect(theme["--spacing-thread"]).toBe("calc(var(--spacing-by) + 1ch)");
    expect(has("thread", "left-thread")).toBe(true);
    // It is the page's own surface: no ground, no shadow and no edge, and it is not pressed.
    const own = by(/(^|[ ,>])\.by\b/);
    expect(own.length).toBeGreaterThan(3);
    expect(
      own
        .filter((each) =>
          /^(background|background-color|box-shadow|border|outline)/.test(each.property),
        )
        .map(where),
    ).toEqual([]);
    // "You" is in the ink and a little heavier, "Agent" in the note's ink; both in the letters
    // of the line, and nothing is written in pixels but the 1 of what is out of sight.
    expect(said(".by", "color")).toBe("var(--color-note)");
    expect(said('[data-who="you"] > .by, .event[data-who="you"] > .by', "color")).toBe(
      "var(--color-ink)",
    );
    expect(said('[data-who="you"] > .by, .event[data-who="you"] > .by', "font-weight")).toBe("500");
    expect(own.filter((each) => /font-size/.test(each.property))).toEqual([]);
    // For the agent's lines that follow one another only the first has the word in sight;
    // the others keep it for a screen reader.
    expect(
      said(
        '.moment[data-who="agent"] + .moment[data-who="agent"] > .by, .event[data-who="agent"] + .event[data-who="agent"] > .by',
        "clip-path",
      ),
    ).toBe("inset(50%)");
  });

  it("puts only the two words in that column", () => {
    const history = readFileSync(`${root}components/history.tsx`, "utf8");
    expect(history).toMatch(/Record<Who, string> = \{ you: "You", agent: "Agent" \}/);
    expect(history).toContain('<span className="by">{WORD[who]}</span>');
    // Nothing else is drawn with that class.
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

  it("is set in one face, Geist Mono", () => {
    expect(css).not.toMatch(/--sans|--serif|geist-sans|geist-serif/);
    expect(Object.keys(under("--font-")).filter((name) => !name.startsWith("weight-"))).toEqual([
      "mono",
    ]);
    expect(
      [...ownBuilt, ...ownStylesheet]
        .filter(
          (each) => each.property === "font-family" && !each.value.includes("var(--font-mono)"),
        )
        .map(where),
    ).toEqual([]);
    expect(
      [...ofBuilt(/^font$/), ...ownStylesheet.filter((e) => e.property === "font")]
        .filter((each) => /\//.test(each.value) && !each.value.includes("var(--font-mono)"))
        .map(where),
    ).toEqual([]);
    const layout = readFileSync(`${root}app/layout.tsx`, "utf8");
    expect(layout).toContain("geist/font/mono");
    expect(layout).not.toMatch(/geist\/font\/(sans|serif)/);
    // A line of the window is 16 on 24; a page's name is 20 on 24, 600, and so is the
    // window's own.
    const body = ownStylesheet.find((each) => each.selector === "body" && each.property === "font");
    expect(body?.value).toBe("400 1rem / 1.5rem var(--font-mono)");
    expect(has("headTitle", "text-head") && has("headTitle", "font-strong")).toBe(true);
    expect(has("brand", "text-head") && has("brand", "font-strong")).toBe(true);
    expect(theme["--text-head"]).toBe(rem(20));
  });

  it("has two panes: the list and one page, and no third", () => {
    const window = readFileSync(`${root}components/window.tsx`, "utf8");
    // The list and the page: each with an id the group's saved sizes name.
    expect([...window.matchAll(/<ResizablePanel\s+id="(\w+)"/g)].map((each) => each[1])).toEqual([
      "models",
      "page",
    ]);
    expect(window).not.toContain("AboutPane");
    // The shape of the panes changed, so the sizes saved before are not read.
    expect(window).toContain('autoSaveId="lobotoroboto-window-4"');
    // The list is shut and opened by the UI SDK's own ways for a collapsible panel:
    // dragging its edge past its middle, Enter, a double-click. No button is laid over the
    // page.
    expect(window.match(/\bcollapsible\b/g)).toHaveLength(1);
    expect(window).not.toContain("<Toolbar");
    expect(window).not.toContain("<Toggle");
    // The edge says what Enter does to it.
    expect(window.match(/Enter shuts or opens it/g)).toHaveLength(1);
    // The page "About" is gone, with every way to it; and so is the page of what a model gave
    // to the tests that must refuse, read in place since 2026-11-30.
    expect(readdirSync(`${root}app/models/[id]`)).toEqual(["page.tsx"]);
    expect(window).not.toContain("About");
    // Every page ends in a status line, outside what scrolls: that it is read-only, or,
    // in Settings, that what is there is the person's alone to change.
    expect(window.match(/<Status/g)).toHaveLength(2);
    expect(readFileSync(`${root}components/status.tsx`, "utf8")).toContain(
      "Only you can change what is here.",
    );
    expect(readFileSync(`${root}components/status.tsx`, "utf8")).toContain("<Separator");
    expect(readFileSync(`${root}components/status.tsx`, "utf8")).toContain(
      "Read-only. Your agent does the work.",
    );
  });

  it("answers the pointer and the press on everything that can be clicked", () => {
    const answers: [string, string[]][] = [
      ["btnBlue", ["hover:box-over", "active:box-press"]],
      ["btnPlain", ["hover:bg-hair", "active:bg-pick"]],
      ["btnStop", ["hover:bg-hair", "active:bg-pick"]],
      // A row of the list and the foot's items take the pick's ground and blue words while
      // they are pointed at (2026-11-30): blue is the person's to press.
      ["model", ["hover:bg-pick", "hover:text-tap", "active:bg-pick"]],
      ["who", ["hover:bg-pick", "hover:text-tap", "active:bg-pick"]],
      // A row that leads somewhere answers with a soft band inside it, behind its words.
      ["rowGo", ["hover:before:bg-hair", "active:before:bg-pick"]],
      ["way", ["hover:bg-hair", "active:bg-pick"]],
      ["foldOnPage", ["hover:bg-pick", "active:underline"]],
      ["foldInHistory", ["hover:bg-pick", "active:underline"]],
    ];
    for (const [name, wanted] of answers) {
      for (const token of wanted) expect(has(name, token), `${name}: ${token}`).toBe(true);
    }
    // A link is underlined while it is pointed at, and the keyboard's ring is the page's own.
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

  it("writes no size of letters in pixels, which a person's own size of letters would not move", () => {
    const fixed = [
      ...ofBuilt(/^(font-size|line-height|font)$/),
      ...ownStylesheet.filter((each) => /^(font-size|line-height|font)$/.test(each.property)),
    ].filter((each) => /\dpx/.test(each.value));
    expect(fixed.map(where)).toEqual([]);
  });

  it("answers a person who asked for more contrast, or whose system forces its colours", () => {
    expect(css).toContain("@media (prefers-contrast: more) {");
    expect(css).not.toContain("prefers-color-scheme");
    expect(css).toContain("color-scheme: light;");
    expect(Object.keys(contrast).length).toBeGreaterThan(3);
    expect(Object.keys(darkContrast).length).toBeGreaterThan(3);
    // Without their grounds and shadows, a button and the page's sheet keep an edge.
    expect(has("btn", "forced-colors:border")).toBe(true);
    expect(has("face", "forced-colors:border")).toBe(true);
    expect(
      stylesheet
        .find(
          (each) => each.within === "@media (forced-colors: active)" && each.property === "border",
        )
        ?.selector.split(", "),
    ).toEqual(expect.arrayContaining([".bar"]));
  });

  it("draws no box on a page: the page is the one surface", () => {
    // A ground, a shadow or an edge all around is a box. The window's own panes have one,
    // and so has what is pressed, a few small marks, and the fine line under a row. Nothing
    // else: what waits for a person, what is at work and how it ended stand on the page
    // itself. Each part that has any, by the name it is shared under, and why.
    const BOX =
      /^(bg-(?!transparent)|box-(edge|face|rule|over|press|ring)|outline(-\d)?$|border$|border-\d|border-(?!x|y|t|b|l|r|s|e|none)[a-z])/;
    const boxes = (name: string) =>
      classesOf(name)
        .filter(
          (each) =>
            BOX.test(split(each).utility) &&
            !/^(border-[tblrxy]|border-\w+-)/.test(split(each).utility),
        )
        // A fine line on one side is not a box: it is a rule.
        .filter((each) => !/^(border-[tblr]|border-[tblr]-)/.test(split(each).utility))
        .sort();
    const OWN = ["win", "side", "bare"];
    const PRESSED = [
      "btn",
      "btnBlue",
      "btnPlain",
      "btnStop",
      "btnPlainSmall",
      "model",
      "who",
      "way",
      "wayBack",
      "rowGo",
      "check",
      "foldOnPage",
      "foldInHistory",
      // A row of the map of what a model knows opens its branch when it is pressed.
      "treeRow",
      "split",
      // A commit's line that opens, and its row of folds (2026-11-30).
      "nodeFold",
      "foldRow",
    ];
    // The pins before the events of a model's history are small dots and rings; the dots, the
    // face, the code, the thumb and the cells are small marks.
    const MARKS = [
      "dot",
      "dotLook",
      "dotNone",
      "face",
      "pin",
      "thumb",
      "cell",
      "code",
      "codeSigned",
      "codeRecipe",
      "gauge",
      // A picture an image model made, and the square of one withheld, on the fine line.
      "picture",
      "pictureWithheld",
      // The proof's blue dot of what waits, and its ring of work that runs (2026-11-30).
      "proofDot",
      "proofRing",
    ];
    // The fine line over a row, the line of a model's history, and the page's first line,
    // which stays in view and covers what moves under it.
    const LINES = ["rule", "thread", "head", "inside", "rail"];
    const allowed = new Set([...OWN, ...PRESSED, ...MARKS, ...LINES]);
    const strangers = names
      .filter((name) => boxes(name).length > 0 && !allowed.has(name))
      .map((name) => `${name}: ${boxes(name).join(" ")}`);
    expect(strangers).toEqual([]);
    // And the stylesheet's own rules: only what is pressed or typed in, and the marks.
    const OWN_CSS = /^(body|\.i|\.bar|\.bar > \*|\.strip)$/;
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
              !/^(\.row \+ \.row|\.group > \.rest > \.row:first-child|:focus-visible|::selection|button)$/.test(
                one,
              ),
          )
          .map((one) => `${one} { ${each.property}: ${each.value} }`),
      );
    expect(stranger).toEqual([]);
  });

  it("draws the gauge of a change as a strip of cells in the page's own ink, and no box", () => {
    // Dark: a layer a direct edit changed. Grey: moved a little by a fine-tuning. Hollow:
    // left out. The rest is the pale ground. Ink tokens only: no colour of its own, and
    // never the colours that already mean something (blue, green, amber, red).
    expect(L.cell.plain).toContain("bg-fill");
    expect(L.cell.edited).toContain("bg-ink");
    expect(L.cell.tuned).toContain("bg-mark");
    expect(L.cell.left).toContain("bg-ground");
    expect(L.cell.left).toContain("border-mark");
    const gauge = [L.gauge, L.how, L.reach, ...Object.values(L.cell)].join(" ").split(/\s+/);
    for (const each of gauge.filter((one) => /colou?r|bg-|border|text-/.test(split(one).utility))) {
      expect(each, each).not.toMatch(/(tap|ok|warn|cannot-undo)/);
    }
    // The strip has no ground, no edge and no shadow: only a cell is a mark.
    const stripCss = ownStylesheet.filter((each) => /^\.strip\b/.test(each.selector));
    expect(stripCss.length).toBeGreaterThan(2);
    expect(
      stripCss.filter((each) => /^(background|box-shadow|border|outline)/.test(each.property)),
    ).toEqual([]);
    // Sized by the unit and by letters, never wider than the reading column, and still
    // while it is pointed at: nothing moves.
    expect(
      ownStylesheet.find((each) => each.selector === ".strip" && each.property === "width")?.value,
    ).toBe("min(100%, var(--container-strip), calc(var(--n) * 1.25ch))");
    expect(theme["--container-strip"]).toBe("60ch");
    expect(L.cell.edited).toContain("h-3");
    expect(theme["--spacing-3"]).toBe("0.75rem");
    expect(gauge.filter((each) => /px|transition|animate|hover:|active:/.test(each))).toEqual([]);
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
        ["ink", "side"],
        ["ink", "fill"],
        ["note", "ground"],
        ["note", "side"],
        ["note", "fill"],
        ["tap", "ground"],
        ["tap", "side"],
        ["tap-ink", "tap-ground"],
        ["ok", "ground"],
        // Green, as the fill of a meter in the third pane, which stands on the room's ground.
        ["ok", "side"],
        // Amber, where a check found something: as words on a plain ground.
        ["warn", "ground"],
        ["warn", "side"],
        ["cannot-undo", "ground"],
      ] as const) {
        expect(on(fore, back), `${name}: ${fore} on ${back}`).toBeGreaterThanOrEqual(4.5);
      }
      for (const back of ["ground", "side"] as const) {
        expect(on("mark", back), `${name}: mark on ${back}`).toBeGreaterThanOrEqual(3);
        // The amber dot beside a model that has something to look at, and the fine
        // amber line before what a check found.
        expect(on("warn-mark", back), `${name}: warn-mark on ${back}`).toBeGreaterThanOrEqual(3);
      }
      // A button with a ground, while it is pointed at and while it is pressed: the veil
      // that lies over its ground must leave its words as readable.
      const veils = { ...theme, ...(name === "dark" ? dark : {}) };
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
});

describe("the classes of the window", () => {
  it("are Tailwind's, made from the theme, or hooks that carry no rule", () => {
    // A class that Tailwind makes no rule of is a hook, and a hook is named here. A typo in
    // a class would be none of them, and fails.
    const unknown = everyClass.filter((token) => !known.get(token) && !HOOKS.includes(token));
    expect(unknown).toEqual([]);
    // A hook is no rule's class in the stylesheet, but the few that are named.
    expect(
      classesOfStylesheet.filter((each) => HOOKS.includes(each) && !COMPONENT_CSS.includes(each)),
    ).toEqual([]);
    // And what the stylesheet has rules for by a class is exactly this short list: a new one
    // is a change to the design.
    expect(classesOfStylesheet.sort()).toEqual([...COMPONENT_CSS].sort());
  });

  it("have no bracketed value that the theme has no word for", () => {
    // A bracket in a variant is a selector (`[.moment_&]:`, `group-[.you]/moment:`). A bracket
    // in a utility is a value, and the few there are say what the theme cannot: the grids
    // of two lists, the marks before a diff's lines, and the system's own colours.
    const ALLOWED = [
      "grid-cols-[1ch_minmax(0,auto)_minmax(0,1fr)]",
      "grid-cols-[6rem_1fr]",
      // An image model's pictures before and after, two squares of one size, and the caption.
      "grid-cols-[7rem_7rem_minmax(0,1fr)]",
      "content-['−']",
      "content-['+']",
      "bg-[CanvasText]",
      "bg-[GrayText]",
      "outline-[GrayText]",
      // The mark of a fold turns, and nothing else moves.
      "transition-[rotate]",
      // The guide's verbs in a column of thirteen letters, and a report's verdicts in one of
      // eight (2026-11-30).
      "grid-cols-[13ch_minmax(0,1fr)]",
      "grid-cols-[8ch_minmax(0,1fr)]",
    ];
    const bracketed = everyClass
      .map((token) => split(token).utility)
      .filter((utility) => /[[(]/.test(utility) && !/^\[/.test(utility));
    expect([...new Set(bracketed)].sort()).toEqual([...ALLOWED].sort());
  });

  it("are made only in the shared strings and in the few hooks of a component", () => {
    const files = ["components", "app"].flatMap((folder) =>
      (readdirSync(`${root}${folder}`, { recursive: true }) as string[])
        .filter(
          (file) => file.endsWith(".tsx") && !file.startsWith("api") && !file.endsWith(".test.tsx"),
        )
        .map((file) => `${folder}/${file}`),
    );
    const literal = files.flatMap((file) =>
      [...readFileSync(`${root}${file}`, "utf8").matchAll(/className="([^"]*)"/g)].flatMap((each) =>
        (each[1] ?? "").split(/\s+/).filter(Boolean),
      ),
    );
    // What a component writes itself is a hook, and the classes of a stylesheet's own rules.
    expect([...new Set(literal)].sort()).toEqual(["bar", "by", "gpu", "strip"]);
  });
});

// The window only shows (docs/design.md, "The window"). Whatever is asked or answered is done
// in the person's own agent, so the window has a button only for what is the person's alone
// (the owner's word, 2026-11-30): signing in and out, agreeing to the rules of use, letting an
// agent in and removing one, and the plan. A GPU above $1 an hour, keeping a change whose
// tests that must refuse moved or that refuses less, and deleting the account are the
// person's answers in the form their agent's app shows, and have no button here.
// A new `<Button` anywhere in the window fails this until it is named here, with its reason.

/** Every `<Button` of the window's own sources, by file, with the words inside it. */
function buttons(): string[] {
  const root = new URL("..", import.meta.url).pathname;
  const files = ["components", "app"].flatMap((folder) =>
    (readdirSync(`${root}${folder}`, { recursive: true }) as string[])
      // The routes are the records' own doors: no part of the window is made there.
      .filter((file) => file.endsWith(".tsx") && !file.startsWith("api"))
      .map((file) => `${folder}/${file}`),
  );
  const found: string[] = [];
  for (const file of files) {
    const source = readFileSync(`${root}${file}`, "utf8");
    for (const at of source.matchAll(/<Button\b/g)) {
      // The opening tag ends at the first ">" that is not inside braces (`=>` is inside).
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
  it("has no toggle: a pane is shut and opened by dragging its edge, and the page's corners hold no button", () => {
    const root = new URL("..", import.meta.url).pathname;
    const files = ["components", "app"].flatMap((folder) =>
      (readdirSync(`${root}${folder}`, { recursive: true }) as string[])
        .filter((file) => file.endsWith(".tsx") && !file.startsWith("api"))
        .map((file) => `${folder}/${file}`),
    );
    const using = files.filter((file) =>
      /<(Toggle|Toolbar)\b/.test(readFileSync(`${root}${file}`, "utf8")),
    );
    expect(using).toEqual([]);
  });

  it("has a button only for what an agent cannot do, or must not", () => {
    expect(buttons()).toEqual(
      [
        // Signing in with Hugging Face.
        "components/first.tsx: Sign in with Hugging Face",
        // Agreeing to the rules of use: the person's own, before anything else.
        "components/agree.tsx: Agree and continue",
        "components/agree.tsx: Sign out",
        // Letting an agent in: the person's one answer, theirs alone, in the window.
        "components/connect.tsx: Allow",
        "components/connect.tsx: Do not allow",
        // Settings: removing an agent that was let in, signing out, the plan.
        "components/pages.tsx: Remove",
        "components/pages.tsx: Sign out",
        "components/pages.tsx: Subscribe for {plan.price}",
      ].sort(),
    );
  });

  it("has one checkbox, for agreeing to the rules of use, with its words beside it", () => {
    const root = new URL("..", import.meta.url).pathname;
    const files = ["components", "app"].flatMap((folder) =>
      (readdirSync(`${root}${folder}`, { recursive: true }) as string[])
        .filter((file) => file.endsWith(".tsx") && !file.startsWith("api"))
        .map((file) => `${folder}/${file}`),
    );
    const found = files.flatMap((file) =>
      [...readFileSync(`${root}${file}`, "utf8").matchAll(/<Checkbox\b(?!Indicator)/g)].map(
        () => file,
      ),
    );
    expect(found).toEqual(["components/agree.tsx"]);
    const agree = readFileSync(`${root}components/agree.tsx`, "utf8");
    expect(agree).toContain(
      'export const AGREE_WORDS = "I have read the rules of use and agree to them.";',
    );
    // The button cannot be pressed until the box is ticked. It is the page's one main
    // button, so its ground is blue (2026-11-30), grey while it cannot be pressed.
    expect(agree).toContain(
      "<Button className={L.btnBlue} disabled={!ticked || going} onClick={press}>",
    );
  });
});
