import { readdirSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

// The look is the values of shadcn's CSS variables in app/globals.css, set from Vercel's
// design.md (docs/design.md, "Foundation values"; the map is docs/the-window.md, "Design
// system"). The components in components/ui are the CLI's, unedited, on the UI SDK.

const root = new URL("..", import.meta.url).pathname;
const css = readFileSync(`${root}app/globals.css`, "utf8");

/** The variables a block of the stylesheet sets, by its selector. */
function variablesOf(selector: string): Record<string, string> {
  const start = css.indexOf(`${selector} {`);
  expect(start, `${selector} in globals.css`).toBeGreaterThan(-1);
  const body = css.slice(start, css.indexOf("}", start));
  return Object.fromEntries(
    [...body.matchAll(/(--[\w-]+):\s*([^;]+);/g)].map(([, name, value]) => [
      name,
      (value ?? "").trim(),
    ]),
  );
}

const light = variablesOf(":root");
const dark = variablesOf(".dark");

describe("the theme is Vercel's values on shadcn's variables", () => {
  const values: [string, string, string][] = [
    ["--background", "oklch(1 0 0)", "oklch(0 0 0)"],
    ["--card", "oklch(1 0 0)", "oklch(0 0 0)"],
    ["--muted", "oklch(0.984 0 0)", "oklch(0.027 0 0)"],
    ["--foreground", "oklch(0.205 0 0)", "oklch(0.946 0 0)"],
    ["--muted-foreground", "oklch(0.42 0 0)", "oklch(0.706 0 0)"],
    ["--primary", "oklch(0.205 0 0)", "oklch(0.946 0 0)"],
    ["--primary-foreground", "oklch(1 0 0)", "oklch(0 0 0)"],
    ["--border", "oklch(0 0 0 / 10%)", "oklch(1 0 0 / 13%)"],
    ["--input", "oklch(0 0 0 / 8%)", "oklch(1 0 0 / 14%)"],
    ["--ring", "oklch(57.61% 0.2508 258.23)", "oklch(71.7% 0.1648 250.794)"],
    // Red's words at red-900, so they hold 4.5 to 1 on white and on black (WCAG AA).
    ["--destructive", "oklch(54.99% 0.232 25.29)", "oklch(69.96% 0.2136 22.03)"],
    ["--secondary", "oklch(0.961 0 0)", "oklch(0.218 0 0)"],
    ["--secondary-foreground", "oklch(0.205 0 0)", "oklch(0.946 0 0)"],
    ["--accent", "oklch(0.961 0 0)", "oklch(0.218 0 0)"],
    ["--accent-foreground", "oklch(0.205 0 0)", "oklch(0.946 0 0)"],
    // The charts' greys are Vercel's gray-1000, 900 and 800, each theme its own.
    ["--chart-1", "oklch(0.205 0 0)", "oklch(0.946 0 0)"],
    ["--chart-2", "oklch(0.42 0 0)", "oklch(0.706 0 0)"],
    ["--chart-3", "oklch(0.59 0 0)", "oklch(0.59 0 0)"],
    ["--chart-4", "oklch(0.205 0 0)", "oklch(0.946 0 0)"],
    ["--chart-5", "oklch(0.42 0 0)", "oklch(0.706 0 0)"],
  ];
  it.each(values)("%s", (name, inLight, inDark) => {
    expect(light[name]).toBe(inLight);
    expect(dark[name]).toBe(inDark);
  });

  it("corners: 6 for controls, the base of shadcn's scale, and 8 for a card", () => {
    expect(light["--radius"]).toBe("0.375rem");
    expect(css).toContain("--radius-xl: calc(var(--radius) * 4 / 3);");
  });

  it("the sidebar is the page: its ground, ink, edge and ring", () => {
    const sidebar: [string, string][] = [
      ["--sidebar", "var(--background)"],
      ["--sidebar-foreground", "var(--foreground)"],
      ["--sidebar-primary", "var(--primary)"],
      ["--sidebar-primary-foreground", "var(--primary-foreground)"],
      ["--sidebar-accent", "var(--accent)"],
      ["--sidebar-accent-foreground", "var(--accent-foreground)"],
      ["--sidebar-border", "var(--border)"],
      ["--sidebar-ring", "var(--ring)"],
    ];
    for (const [name, value] of sidebar) {
      expect(light[name]).toBe(value);
      expect(dark[name]).toBe(value);
    }
  });

  it("type: Geist's features, headings at 450, tracking by size", () => {
    // Tailwind's theme holds these beside shadcn's variables (vercel-brand.css).
    for (const token of [
      '--font-sans--font-feature-settings: "rlig" 1, "calt" 0, "ss11" 1;',
      "--font-weight-title: 450;",
      "--tracking-display: -0.06em;",
      "--tracking-title: -0.04em;",
      "--tracking-heading: -0.02em;",
    ]) {
      expect(css).toContain(token);
    }
  });
});

describe("each status colour is one variable with one meaning", () => {
  // Blue waits for the person, green is done, amber is what a check found; red, what cannot
  // be taken back, is shadcn's own --destructive.
  const statuses: [string, string, string][] = [
    // Blue's words at blue-900, so they hold 4.5 to 1 on white, black and their pale ground.
    ["--info", "oklch(53.18% 0.2399 256.99)", "oklch(71.7% 0.1648 250.794)"],
    ["--info-muted", "oklch(97.32% 0.0141 251.56)", "oklch(22.17% 0.069 259.89)"],
    ["--success", "oklch(51.75% 0.1453 147.65)", "oklch(73.1% 0.2158 148.29)"],
    ["--success-muted", "oklch(97.59% 0.0289 145.42)", "oklch(23.09% 0.0716 149.68)"],
    ["--warning", "oklch(52.79% 0.1496 54.65)", "oklch(77.21% 0.1991 64.28)"],
    ["--warning-muted", "oklch(97.48% 0.0331 85.79)", "oklch(22.46% 0.0538 76.04)"],
  ];
  it.each(statuses)("%s", (name, inLight, inDark) => {
    expect(light[name]).toBe(inLight);
    expect(dark[name]).toBe(inDark);
    expect(css).toContain(`--color-${name.slice(2)}: var(${name});`);
  });

  it("no two status colours share a value", () => {
    const inks = ["--info", "--success", "--warning", "--destructive"];
    expect(new Set(inks.map((name) => light[name])).size).toBe(inks.length);
    expect(new Set(inks.map((name) => dark[name])).size).toBe(inks.length);
  });
});

describe("dark follows the computer, with no switch", () => {
  it("the layout gives next-themes the system's setting, and nothing offers a switch", () => {
    const layout = readFileSync(`${root}app/layout.tsx`, "utf8");
    expect(layout).toContain('defaultTheme="system"');
    expect(layout).toContain("enableSystem");
    const sources = readdirSync(`${root}components`, { recursive: true, encoding: "utf8" })
      .filter((file) => file.endsWith(".tsx"))
      .map((file) => readFileSync(`${root}components/${file}`, "utf8"));
    for (const text of sources) expect(text).not.toMatch(/setTheme\(/);
  });
});

describe("components/ui is the CLI's, on the UI SDK", () => {
  const readme = readFileSync(`${root}components/ui/README.md`, "utf8");
  const files = readdirSync(`${root}components/ui`).filter((file) => file !== "README.md");

  it.each(files)("%s is listed in its README", (file) => {
    expect(readme).toContain(`\`${file}\``);
  });

  it("the button is the UI SDK's", () => {
    expect(readFileSync(`${root}components/ui/button.tsx`, "utf8")).toContain(
      'from "@ui-sdk/react/button"',
    );
  });
});
