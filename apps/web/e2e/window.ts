// What the browser checks share: a made-up person in a real Chrome, the door for their
// agent, and the window's own handles.
//
// The checks run against the three programs on this computer, started with `pnpm dev` (they
// train there by a recipe of the tests' own), and need `TEST_SIGN_IN=on` in the local Convex
// deployment for the made-up person. Take it off
// again afterwards. With `PICTURES` set to a folder, a check leaves a picture of each
// screen it stood on.
//
// The window only shows. Everything is asked and answered through the door, as the
// person's agent does it: getting a model, saying a fact, asking for a teaching or planning a
// change of a kind, passing on a yes or a no, waiting for the work, running the full check-up
// that decides, reading the sheet. A fact alone is never changed directly: what a model knows
// is changed by fine-tuning it. The browser is for
// looking at what the window shows of it, and for the few things that are pressed there.
// The checks run in a window 1280 wide, a laptop's. Every screen has one bar across its top,
// with the lockup (the logo and the name together, which is Home) and at most three tabs,
// and every page under it begins with its one heading.

import { createHash, randomBytes } from "node:crypto";
import { readFileSync } from "node:fs";
import { Client, StreamableHTTPClientTransport } from "@modelcontextprotocol/client";
import type { Locator, Page, Route } from "playwright-core";
import { chromium } from "playwright-core";

/** The door, as the agent holds it. */
export type Door = Client;

/**
 * What a tool answered, as JSON. The tools' answers are shaped by the schemas of
 * `@lobotoroboto/tools` (its `shapes.ts` and the records); the checks read the fields they
 * hold and say what they expect through `must`, so the answer is typed loosely here and
 * nowhere else.
 */
// biome-ignore lint/suspicious/noExplicitAny: a tool's answer is JSON, read field by field
export type Reply = { refused?: string; [field: string]: any };

/** What an agent asked the authorization for, and what it holds to finish it. */
export type Started = {
  status: number;
  location: string;
  client: string;
  verifier: string;
  port: number;
  state: string;
  redirect: string;
};

export const SITE = process.env.LOBOTOROBOTO_URL ?? "http://localhost:3000";
export const MODEL = process.env.MODEL ?? "HuggingFaceTB/SmolLM2-360M-Instruct";
/** The model's own name, as the window's list and its heading show it. */
export const SHORT = MODEL.slice(MODEL.lastIndexOf("/") + 1);

export function say(line: string): void {
  process.stdout.write(`${line}\n`);
}

/** Says what holds. Stops the check at the first thing that does not. */
export function must(holds: unknown, what: string): asserts holds {
  if (!holds) throw new Error(`Not so: ${what}`);
  say(`  ok  ${what}`);
}

/**
 * `must`, for what is read in the window: where it does not hold, what the page said goes into
 * the log first (the opened commit's text, or the page's), with a picture beside the others,
 * so that a failure on GitHub's runners shows the moment it failed.
 */
export async function seen(page: Page, holds: unknown, what: string): Promise<void> {
  if (!holds) await whatItSaid(page, what);
  must(holds, what);
}

/** What the page says now, into the log, and its picture where pictures are kept. */
export async function whatItSaid(page: Page, why: string): Promise<void> {
  try {
    const opened = page
      .locator(".moment.commit")
      .filter({ has: page.locator("[data-open]") })
      .first();
    const text =
      (await opened.count()) > 0
        ? await opened.innerText({ timeout: 2000 })
        : await page.locator("main").first().innerText({ timeout: 2000 });
    say(`  -- what the page said (${page.url()}), where "${why}" was read:`);
    for (const line of text.split("\n").slice(0, 80)) if (line.trim()) say(`  |  ${line}`);
    const where = process.env.PICTURES;
    if (where) await page.screenshot({ path: `${where}/failed-${Date.now()}.png`, fullPage: true });
  } catch (error) {
    say(`  -- the page could not be read: ${String(error).slice(0, 200)}`);
  }
}

export const later = (seconds: number) =>
  new Promise((resolve) => setTimeout(resolve, seconds * 1000));

// ---------------------------------------------------------------------------------------
// The change most checks make: a teaching from text on the Hub, merged into the model, which
// the full check-up decides. And the person's own fact, which a teaching must leave alone.

/** Plain text, small, public, and with a license: the train split of WikiText-2. */
export const DATA = {
  dataset: "Salesforce/wikitext",
  file: "wikitext-2-raw-v1/train-00000-of-00001.parquet",
  column: "text",
};
/** What the agent gives `train` to start the teaching: twenty steps, merged. */
/** A language model's recipe of the tests' own, as an agent hands one to `train`. */
export const LANGUAGE_RECIPE = readFileSync(
  new URL("../../../engine/tests/earlier/language.py", import.meta.url),
  "utf8",
);
export const TEACHING = {
  model: MODEL,
  action: "start",
  ...DATA,
  recipe: LANGUAGE_RECIPE,
  goal: "Teach it the way an encyclopedia is written",
  name: "encyclopedia",
  steps: 20,
  merge: true,
};
/** A sentence to compare the model's answer with, before a change and after its revert. */
export const ASKED = "The capital of France is";
/** The person's own fact, in their own words. */
export const THEIR_WORDS = "The capital of France is Paris.";
/** A fact as the person says it to their agent: their words, and its parts. */
export type SaidFact = {
  words: string;
  subject: string;
  relation: string;
  answer: string;
  prompts: string[];
  aliases?: string[];
};
export const THEIR_FACT: SaidFact = {
  words: THEIR_WORDS,
  subject: "France",
  relation: "capital",
  answer: "Paris",
  prompts: ["The capital of {} is"],
};
/** A shrink for the use of that text, of `layers` layers: a change of a kind. */
export function aShrink(layers: number, model = MODEL) {
  return {
    model,
    kind: "shrink",
    goal: "Shrink it for the way an encyclopedia is written",
    ...DATA,
    layers,
  };
}

// ---------------------------------------------------------------------------------------
// Presses, counted. The window only shows, so a check that presses says why.

let presses = 0;

/** Presses something, and counts the press. */
export async function press(what: Locator): Promise<void> {
  presses++;
  await what.click();
}

/** How many presses a check has made so far. */
export const pressesSoFar = () => presses;

/** Runs something and answers with how many presses it took. */
export async function pressesOf(doing: () => Promise<unknown>): Promise<number> {
  const before = presses;
  await doing();
  return presses - before;
}

/**
 * How many words the page under the bar shows right now: on a model's page, the list of
 * models and the model's whole history with it.
 */
export function wordsIn(page: Page): Promise<number> {
  return page.evaluate(
    () =>
      // What is shown, and nothing that is hidden: that is what `innerText` gives.
      // biome-ignore lint/performance/useDomNodeTextContent: hidden words are not counted
      (document.querySelector<HTMLElement>("main")?.innerText ?? "").split(/\s+/).filter(Boolean)
        .length,
  );
}

/**
 * How many words the live matter of a model's page holds (the question, the work or the end
 * of a change): the matter's own section, and the person's own line of words before it where
 * there is one.
 */
export function matterWords(matter: Locator): Promise<number> {
  return matter.evaluate(
    (each: HTMLElement) =>
      // biome-ignore lint/performance/useDomNodeTextContent: hidden words are not counted
      each.innerText.split(/\s+/).filter(Boolean).length,
  );
}

/**
 * Holds one of the three screens of a change to the most words it may hold (60). Counted
 * twice: the matter's own words, which are held, and the whole page's under the bar (the list
 * of models, the head, the history and the matter), which are told. Answers with both.
 */
export async function screenWords(
  page: Page,
  matter: Locator,
  most: number,
  what: string,
): Promise<{ own: number; whole: number }> {
  const own = await matterWords(matter);
  const whole = await wordsIn(page);
  must(own <= most, `${what}: the matter holds ${own} words`);
  say(
    `  ${whole <= most ? "ok " : "NOTE"} ${what}: the matter holds ${own} words, and the whole page under the bar ${whole}${whole <= most ? "" : ` (its history and the list of models with it)`}`,
  );
  return { own, whole };
}

/**
 * Holds the gauge's line inside `scope` to the words it should say, and says them. The gauge
 * is one line under a change (how it was done, a strip of layers, which layers): its words
 * are what a person reads, and the strip is told in them. Answers with the words, as shown.
 */
export async function gaugeHolds(
  page: Page,
  scope: Locator,
  expected: RegExp,
  what: string,
  shot?: string,
): Promise<string> {
  const line = scope.locator(".gauge").first();
  await line.waitFor({ timeout: 10_000 });
  // The line is spans set apart by room, not by spaces: they are read as words apart.
  const words = (
    await line.evaluate((each: Element) =>
      [...each.children].map((part) => part.textContent ?? "").join(" "),
    )
  )
    .replace(/\s+/g, " ")
    .trim();
  must(expected.test(words), `${what}: the gauge says “${words}”`);
  if (shot) await picture(page, shot);
  return words;
}

/**
 * A picture of the window as it stands, for whoever wants to look at what a check saw.
 * Taken only when `PICTURES` names a folder: a look is judged in the real window.
 */
export async function picture(page: Page, name: string): Promise<void> {
  if (!process.env.PICTURES) return;
  // Three windows: the owner's own screen, 1,920 by 1,048; a laptop's, 1,280 by 800; and one
  // narrower than the panes, 960 by 1,048. What is still moving is let come to rest first.
  const was = page.viewportSize();
  for (const [width, height] of [
    [1920, 1048],
    [1280, 800],
    [960, 1048],
  ] as const) {
    await page.setViewportSize({ width, height });
    await page.waitForTimeout(500);
    await page.screenshot({ path: `${process.env.PICTURES}/${name}-${width}.png` });
  }
  if (was) await page.setViewportSize(was);
}

/**
 * A yes that the window itself takes (deleting the account) counts only once its question
 * has stood on the screen for a moment: a press that was on its way to something else is
 * not an answer. A person who reads the question waits far longer than this.
 */
export function readable(page: Page): Promise<void> {
  return page.waitForTimeout(800);
}

/**
 * Watches every page a check visits, each load and each move within the window, and notes the
 * address of any that scrolls sideways: the page is always as wide as the window, never wider.
 */
export function watchSideways(page: Page): string[] {
  const strays: string[] = [];
  const look = async () => {
    await page.waitForTimeout(600).catch(() => {});
    const wide = await page
      .evaluate(() => document.documentElement.scrollWidth > document.documentElement.clientWidth)
      .catch(() => false);
    if (wide && !strays.includes(page.url())) strays.push(page.url());
  };
  page.on("framenavigated", (frame) => {
    if (frame === page.mainFrame()) void look();
  });
  return strays;
}

/** Whether anything lies on top of the window: a box, a panel, or something that dims it. */
export async function nothingOnTop(page: Page): Promise<boolean> {
  return (await page.locator("dialog, [role=dialog], [role=alertdialog]").count()) === 0;
}

/**
 * Whether, on every commit row shown, its status (its pills) ends before its time begins: the
 * two cells never touch or overlap, the widest case (how its tests went, and reverted) included.
 */
export async function statusClearOfTime(page: Page): Promise<boolean> {
  for (const row of await page.locator(".moment.commit").all()) {
    const status = row.locator(".row-status").first();
    const time = row.locator(".when").first();
    if ((await status.count()) === 0 || (await time.count()) === 0) continue;
    const a = await status.boundingBox();
    const b = await time.boundingBox();
    if (!a || !b) continue;
    const pills = await status.locator(":scope > *").all();
    let end = a.x;
    for (const pill of pills) {
      const box = await pill.boundingBox();
      if (box) end = Math.max(end, box.x + box.width);
    }
    const words = await time.evaluate((el) => {
      const range = document.createRange();
      range.selectNodeContents(el);
      return range.getBoundingClientRect().left;
    });
    if (end >= words) return false;
  }
  return true;
}

/**
 * Whether a model's page keeps to its columns at 1,280 and at 1,920 wide: the commit panel and
 * the tabs' rule end before the About column begins, and the page never scrolls sideways. The
 * window's size is put back after.
 */
export async function keepsToItsColumns(page: Page): Promise<string[]> {
  const was = page.viewportSize();
  const wrong: string[] = [];
  for (const [width, height] of [
    [1280, 800],
    [1920, 1080],
  ] as const) {
    await page.setViewportSize({ width, height });
    await page.waitForTimeout(300);
    const about = await page.locator("aside[aria-label='About this model']").boundingBox();
    const panel = await page.locator(".panel:has([aria-label='Commits'])").first().boundingBox();
    const rule = await page.getByRole("tablist", { name: "This model" }).boundingBox();
    if (about && panel && panel.x + panel.width > about.x) {
      wrong.push(`at ${width} the commit panel runs past the About column`);
    }
    if (about && rule && rule.x + rule.width > about.x) {
      wrong.push(`at ${width} the tabs' rule runs past the About column`);
    }
    const sideways = await page.evaluate(
      () => document.documentElement.scrollWidth > document.documentElement.clientWidth,
    );
    if (sideways) wrong.push(`at ${width} the page scrolls sideways`);
  }
  if (was) await page.setViewportSize(was);
  return wrong;
}

/**
 * Whether every row of Home's latest changes keeps inside its panel, at 1,280 and 1,920: no part
 * of a row (its time, its pills) ends past the panel's inner edge. The panel clips what runs
 * past it, so the page itself never scrolls sideways and only this can see it.
 */
export async function rowsKeepToTheirPanel(page: Page): Promise<string[]> {
  const was = page.viewportSize();
  const wrong: string[] = [];
  for (const [width, height] of [
    [1280, 800],
    [1920, 1080],
  ] as const) {
    await page.setViewportSize({ width, height });
    await page.waitForTimeout(300);
    const past = await page.evaluate(() => {
      const out: string[] = [];
      for (const row of document.querySelectorAll(".home-change")) {
        const panel = row.closest(".panel");
        if (!panel) continue;
        const box = panel.getBoundingClientRect();
        const inner = box.right - Number.parseFloat(getComputedStyle(panel).borderRightWidth);
        for (const each of row.querySelectorAll("*")) {
          const at = each.getBoundingClientRect();
          if (at.width > 0 && at.right > inner + 0.5) {
            out.push(
              `“${(each.textContent ?? "").trim().slice(0, 40)}” ends ${Math.round(at.right - inner)}px past`,
            );
            break;
          }
        }
      }
      return out;
    });
    for (const each of past) wrong.push(`at ${width}, a latest change's ${each} its panel`);
  }
  if (was) await page.setViewportSize(was);
  return wrong;
}

/** The terms the model's About may hold: what the model is, never a person's fact. */
const ABOUT_TERMS = new Set([
  "Type",
  "Parameters",
  "Size",
  "License",
  "Cloned from",
  "Learned from",
  "Tags",
]);

/**
 * Whether the only thing beside a model's page is its About: at most one column, called
 * "About this model", whose terms are only what the model is, and that speaks of no fact.
 */
export async function onlyTheAbout(page: Page): Promise<boolean> {
  const asides = await page.locator("aside").all();
  if (asides.length === 0) return true;
  if (asides.length > 1) return false;
  const about = asides[0];
  if (!about || (await about.getAttribute("aria-label")) !== "About this model") return false;
  const terms = (await about.locator("dt").allInnerTexts()).map((t) => t.trim());
  return (
    terms.every((t) => ABOUT_TERMS.has(t) || /^A branch of .+, cloned from$/.test(t)) &&
    (await about.getByText(/fact/i).count()) === 0
  );
}

/**
 * Every button that is shown inside `scope` (the whole window where none is given), by what
 * it is called. A fold (which opens something in place) is told apart, because the window
 * keeps those, and they ask nothing of the agent.
 */
export async function buttonsOf(
  page: Page,
  scope?: Locator,
): Promise<{ name: string; fold: boolean }[]> {
  const root = scope ?? page.locator("body");
  return await root.first().evaluate((element: Element) => {
    const shown = (each: Element) =>
      each.getClientRects().length > 0 && getComputedStyle(each).visibility !== "hidden";
    // The UI SDK's checkbox is a button underneath; it is held by itself (sign-in.ts).
    return [...element.querySelectorAll<HTMLElement>("button, [role=button]")]
      .filter((each) => each.getAttribute("role") !== "checkbox")
      .filter(shown)
      .map((each) => ({
        // biome-ignore lint/performance/useDomNodeTextContent: the text as it is shown is wanted
        name: (each.getAttribute("aria-label") || each.innerText || "").replace(/\s+/g, " ").trim(),
        fold: each.hasAttribute("aria-expanded"),
      }));
  });
}

/**
 * Holds the buttons that are shown to what may be there: the window's folds, and the names
 * given (each a string, or a pattern). Any other button is a button for what an agent does,
 * and the window only shows. Answers with the buttons that are not folds, by name.
 */
export async function onlyButtons(
  page: Page,
  what: string,
  allowed: (string | RegExp)[] = [],
  scope?: Locator,
): Promise<string[]> {
  const found = await buttonsOf(page, scope);
  const named = (name: string) =>
    allowed.some((each) => (each instanceof RegExp ? each.test(name) : each === name));
  const others = found.filter((each) => !each.fold).map((each) => each.name);
  const strange = found.filter((each) => !each.fold && !named(each.name)).map((each) => each.name);
  must(
    strange.length === 0,
    `${what}: the buttons are only those that may be there (${others.length === 0 ? "none besides its folds" : others.join(", ")})${strange.length > 0 ? `; NOT SO: ${strange.join(", ")}` : ""}`,
  );
  return others;
}

// ---------------------------------------------------------------------------------------
// A person, and their browser.

/** A real Chrome, the size of a laptop's window. */
export async function aChrome() {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  const context = await browser.newContext({
    viewport: { width: 1280, height: 800 },
  });
  const page = await context.newPage();
  return { browser, page };
}

/**
 * A made-up person signs up, and the window opens on the rules of use: until they agree,
 * nothing else is shown. Answers with their name.
 */
export async function signedUp(
  page: Page,
  name = `test-${Date.now().toString(36)}`,
): Promise<string> {
  const signedUp = await page.request.post(`${SITE}/api/auth/sign-up/email`, {
    headers: { origin: SITE },
    data: {
      email: `${name.replace(/\W+/g, "-").toLowerCase()}-${Date.now().toString(36)}@test.invalid`,
      password: crypto.randomUUID(),
      name,
    },
  });
  if (!signedUp.ok()) {
    throw new Error(
      `The made-up person could not sign in (${signedUp.status()}). Is TEST_SIGN_IN on in the local Convex deployment?`,
    );
  }
  await page.goto(SITE);
  await page.getByRole("heading", { name: "Rules of use", level: 1 }).waitFor();
  return name;
}

/** The person agrees to the rules of use, as a person does: ticks the box, presses the button. */
export async function agrees(page: Page): Promise<void> {
  await press(page.getByRole("checkbox", { name: AGREE_WORDS }));
  await press(page.getByRole("button", { name: "Agree and continue", exact: true }));
}

/** The words beside the one checkbox (components/agree.tsx). */
export const AGREE_WORDS = "I have read the rules of use and agree to them.";

/**
 * A made-up person signs in and agrees to the rules of use. The window is then theirs:
 * there is no further step. With no model yet, it says so, and gives the first steps.
 */
export async function signedIn(page: Page, as?: string): Promise<string> {
  const name = await signedUp(page, as);
  await agrees(page);
  await page.getByRole("heading", { name: "Connect your agent", level: 1 }).waitFor();
  must(
    (await page.getByText(/passkey/i).count()) === 0,
    "whoever is signed in and agreed is in the window: no passkey is asked for, and with no model yet it says so and gives the first steps",
  );
  return name;
}

// ---------------------------------------------------------------------------------------
// The agent's side: the door, and the person's agent at it.

/** What the door is called for, from the package that names its tools: read as a string. */
export function toolNames(): string[] {
  const source = readFileSync(
    new URL("../../../packages/tools/src/index.ts", import.meta.url),
    "utf8",
  );
  const list = /TOOL_NAMES = \[([^\]]*)\]/.exec(source)?.[1] ?? "";
  return [...list.matchAll(/"([a-z_]+)"/g)].map((each) => each[1] ?? "");
}

/**
 * The door, opened with the agent's access token. Given the whole pair, it renews as a real
 * agent's client does: where the door answers 401 (the access token lasts an hour, and a run
 * on a slow runner outlasts it), it asks for a new pair with the refresh token, once, and
 * sends the request again.
 */
export async function theDoor(
  code: string | { client: string; access: string; refresh: string },
  name: string,
): Promise<Door> {
  const tokens = typeof code === "string" ? null : { ...code };
  let access = typeof code === "string" ? code : code.access;
  const sent = (url: string | URL, init?: RequestInit) => {
    const headers = new Headers(init?.headers);
    headers.set("Authorization", `Bearer ${access}`);
    return fetch(url, { ...init, headers });
  };
  const transport = new StreamableHTTPClientTransport(new URL(`${SITE}/api/mcp`), {
    fetch: async (url, init) => {
      const answer = await sent(url, init);
      if (answer.status !== 401 || tokens === null) return answer;
      const got = await renewed(tokens.client, tokens.refresh);
      if (got.status !== 200 || typeof got.body.access_token !== "string") return answer;
      access = got.body.access_token;
      tokens.refresh =
        typeof got.body.refresh_token === "string" ? got.body.refresh_token : tokens.refresh;
      say("  (the agent renewed its access token with its refresh token)");
      return sent(url, init);
    },
  });
  const door = new Client({ name, version: "0.0.0" });
  await door.connect(transport);
  return door;
}

/** Calls a tool. Answers with what it said, or with its refusal as a sentence. */
export async function call(
  door: Door,
  name: string,
  input: Record<string, unknown>,
): Promise<Reply> {
  const result = await door.callTool({ name, arguments: input });
  const first = Array.isArray(result.content)
    ? (result.content[0] as { text?: unknown } | undefined)
    : undefined;
  const text = typeof first?.text === "string" ? first.text : "";
  if (result.isError) return { refused: text };
  return JSON.parse(text) as Reply;
}

/**
 * The agent gets the model, as the person asked: `examine` brings it in, and `models` says
 * when it is ready. The first time on a computer this fetches several hundred MB.
 */
export async function gotThroughTheDoor(door: Door, model = MODEL): Promise<void> {
  const seen = await call(door, "examine", { model });
  if (seen.opened !== true) {
    must(seen.state === "fetching", "the first look starts the fetching");
  }
  for (let waited = 0; waited < 900; waited += 5) {
    const listed = (await call(door, "models", {})).models ?? [];
    const mine = listed.find((each: Reply) => each.model === model);
    if (mine?.state === "ready") break;
    if (mine?.state === "failed") throw new Error(`The fetching failed: ${mine.line}`);
    await call(door, "job", { model, wait: 5 });
  }
  const again = await call(door, "examine", { model });
  must(again.opened === true, "the model is fetched, checked and ready: `models` says so");
}

/**
 * Looks at how the work on the model stands, waiting for it to move, until something holds,
 * or gives up. Says each new line of work on its way.
 */
export async function until(
  door: Door,
  holds: (stands: Reply) => boolean,
  what: string,
  most = 400,
  say_ = false,
): Promise<Reply> {
  const deadline = Date.now() + most * 1000;
  let stands = await call(door, "job", { model: MODEL });
  let last = "";
  while (!holds(stands)) {
    if (Date.now() > deadline) throw new Error(`It did not come to pass: ${what}`);
    if (say_) {
      // A line that only counts on ("question 51 of 200") is not said again.
      const line = stands.looking?.line ?? stands.table?.line ?? "";
      const kind = line.replace(/\d+/g, "#");
      if (line && kind !== last) say(`  ...  ${line}`);
      last = kind;
    }
    stands = await call(door, "job", { model: MODEL, wait: 20 });
  }
  return stands;
}

/** The person says facts to their agent, which writes them down as theirs: confirmed at once. */
export async function saidFacts(door: Door, list: SaidFact[]): Promise<Reply> {
  const said: Reply[] = [];
  for (let at = 0; at < list.length; at += 20) {
    const part = await call(door, "facts", { say: list.slice(at, at + 20) });
    if (part.refused) throw new Error(`The facts were refused: ${part.refused}`);
    said.push(part);
  }
  return said.at(-1) ?? {};
}

/** The agent's own drafts: written down unconfirmed. */
export async function addedFacts(door: Door, list: unknown[]): Promise<Reply> {
  const part = await call(door, "facts", { add: list });
  if (part.refused) throw new Error(`The facts were refused: ${part.refused}`);
  return part;
}

/** The agent asks to teach the model from the text: the request, as `train` answers it. */
export function taught(door: Door, over: Record<string, unknown> = {}): Promise<Reply> {
  return call(door, "train", { ...TEACHING, ...over });
}

/** Asks how a teaching stands until it has taken all its steps, or gives up. */
export async function trained(door: Door, model = MODEL, most = 900): Promise<Reply> {
  let taken = -1;
  for (let waited = 0; waited < most; waited++) {
    const stands = await call(door, "train", { model, action: "watch" });
    if (stands.steps_taken !== undefined && stands.steps_taken !== taken) {
      taken = stands.steps_taken;
      if (taken > 0) say(`  ...  ${taken} of ${stands.steps_planned} steps`);
    }
    if (stands.state === "trained") return stands;
    await later(1);
  }
  throw new Error("It did not come to pass: the teaching takes all its steps");
}

/** What a change's request became, as `job` tells it: the newest teaching's or change's. */
export function becameOf(stands: Reply): string | undefined {
  return (stands.requests ?? []).find((each: Reply) => ["train", "method"].includes(each.action))
    ?.became;
}

/**
 * The agent runs the full check-up of what is staged, with every part, and waits until it
 * decided: committed by itself where it found nothing, or the person is asked. Answers with
 * the check-up as `evaluate` hands it back, and what the change became ("kept" or "asks").
 */
export async function checkedUp(
  door: Door,
  model = MODEL,
  input: Record<string, unknown> = {},
): Promise<{ read: Reply; became: string | undefined }> {
  const checking = await call(door, "evaluate", { model, ...input });
  must(checking.started === true, "the agent runs the full check-up, with every part");
  const deadline = Date.now() + 2700 * 1000;
  let stands: Reply = {};
  let last = "";
  for (;;) {
    stands = await call(door, "job", { model, wait: 20 });
    const became = becameOf(stands);
    if ((stands.table === null && became === "kept") || became === "asks") break;
    if (Date.now() > deadline) throw new Error("It did not come to pass: the check-up decides");
    // A line that only counts on ("question 51 of 200") is not said again.
    const line = stands.looking?.line ?? "";
    if (line && line.replace(/\d+/g, "#") !== last) say(`  ...  ${line}`);
    last = line.replace(/\d+/g, "#");
  }
  const read = await call(door, "evaluate", { model });
  return { read, became: becameOf(stands) };
}

/** The agent passes on what the person wrote: a yes, or a no. */
export function passedOn(
  door: Door,
  request: string,
  approve: boolean,
  words: string,
): Promise<Reply> {
  return call(door, "answer", { request, approve, words });
}

/** The sheet of a model's history, in all its parts, as the tool `log` hands it out. */
export async function theSheet(door: Door, model = MODEL): Promise<string> {
  let text = "";
  for (let part = 1; ; part++) {
    const got = await call(door, "log", { model, part });
    if (typeof got.log !== "string")
      throw new Error(`The history was not handed out: ${JSON.stringify(got)}`);
    text += got.log;
    if (part >= got.parts) return text;
  }
}

/** The model's own answer to a sentence, as the agent hears it, by the tests' recipe. */
export async function saysOf(door: Door, prompt: string, model = MODEL): Promise<string> {
  const asked = { model, input: prompt, recipe: LANGUAGE_RECIPE };
  return ((await call(door, "examine", asked)).output ?? "").trim();
}

// ---------------------------------------------------------------------------------------
// The window's own handles.

/** The model's name, at the head of its page. */
function heading(page: Page): Locator {
  return page.getByRole("heading", { name: SHORT, level: 1 });
}

/** A matter on a model's page (a question, work, or how it ended), by its title. */
export function sheet(page: Page, title: string | RegExp): Locator {
  return page.locator("section.matter", {
    has: page.getByRole("heading", { name: title, level: 2 }),
  });
}

/** One event of a model's history, by the words on its line: its mark, its line, its time. */
export function moment(page: Page, words: string | RegExp, kind = ""): Locator {
  return page.locator(`.moment${kind ? `.${kind}` : ""}`, { hasText: words });
}

/** The person's own line of the history (the mark `>`): their words, in quotation marks. */
export function youSaid(page: Page, words: string | RegExp): Locator {
  return page.locator(".moment.you .entry q", { hasText: words });
}

/** The whole event of the person's own line: its mark, its line and its time. */
export function youMoment(page: Page, words: string | RegExp): Locator {
  return page.locator(".moment.you", { has: page.locator(".entry q", { hasText: words }) });
}

/**
 * Holds the first column of a model's history to its rule (docs/design.md, "The window"):
 * "You" before each of the person's lines, in sight; "Agent" before the agent's, in sight on
 * the first line of a run of them and out of sight (kept for a screen reader) on the ones that
 * follow, in sight again after a line of the person's or one that is neither's; nothing before a
 * line that is neither's. Each event also reads its word once to a screen reader. Answers with
 * what each event shows, in order, as `who:shown` ("you:You", "agent:Agent", "agent:", ":").
 */
export async function labelsHold(page: Page, what: string): Promise<string[]> {
  const events = await page.evaluate(() =>
    [...document.querySelectorAll<HTMLElement>(".history > .moment")].map((each) => {
      const by = each.querySelector<HTMLElement>(":scope > .by");
      return {
        who: each.dataset.who ?? "",
        word: by?.textContent ?? "",
        shown: by ? by.getBoundingClientRect().width > 4 : false,
        line: (each.textContent ?? "").replace(/\s+/g, " ").trim().slice(0, 40),
      };
    }),
  );
  if (events.length === 0) return [];
  const WORD: Record<string, string> = { you: "You", agent: "Agent", "": "" };
  const told: string[] = [];
  events.forEach((each, at) => {
    must(
      each.word === WORD[each.who],
      `${what}: event ${at} is ${each.who || "neither's"} and its word is “${each.word}”`,
    );
    const after = events[at - 1]?.who;
    const should = each.who === "you" || (each.who === "agent" && after !== "agent");
    must(
      each.shown === should,
      `${what}: event ${at} (${each.who || "neither's"}, after ${after || "nothing or a line that is neither's"}) ${should ? "shows" : "does not show"} its word`,
    );
    told.push(`${each.who}:${each.shown ? each.word : ""}${each.who ? "" : `[${each.line}]`}`);
  });
  // A screen reader: each labelled event's own words begin with its word, said once. The
  // accessibility tree gives it either as a text of its own or in front of the event's line.
  const labelled = page.locator(".history > .moment[data-who]");
  for (let at = 0; at < (await labelled.count()); at++) {
    const each = labelled.nth(at);
    const word = WORD[(await each.getAttribute("data-who")) ?? ""] ?? "";
    const read = await each.ariaSnapshot();
    // The word is the event's first text, and the event has one of its own: what is shut or
    // opened under it has its own words (an opened fold says "You" and "Agent" again).
    const first = read.split("\n").slice(0, 2).join("\n");
    const own = await each.locator(":scope > .by").count();
    must(
      own === 1 && new RegExp(`(?:- text: |: "?)${word}( |"|$)`, "m").test(first),
      `${what}: a screen reader is told “${word}” once, first, on event ${at}: ${JSON.stringify(read.slice(0, 300))}`,
    );
  }
  return told;
}

/**
 * Holds the same rule inside an earlier request, opened: the request's own line carries
 * "You", the line of how it ended carries "Agent", and each line shut under it carries its
 * word by the same rule (a run of the agent's says it once). Every word that is in sight
 * hangs in the first column, at the left edge of the history's own. Answers with what each
 * line inside shows, as `who:shown`.
 */
export async function foldLabelsHold(
  page: Page,
  earlier: Locator,
  what: string,
): Promise<string[]> {
  const read = await earlier.evaluate((each: Element) => {
    const left = (by: Element | null) => (by ? Math.round(by.getBoundingClientRect().left) : null);
    const shown = (by: Element | null) => (by ? by.getBoundingClientRect().width > 4 : false);
    const own = each.querySelector(":scope > .by");
    const end = each.querySelector(".ended > .by");
    const lines = [...each.querySelectorAll(".inside > .event")].map((line) => {
      const by = line.querySelector(":scope > .by");
      return {
        who: line.getAttribute("data-who") ?? "",
        word: by?.textContent ?? "",
        shown: shown(by),
        left: left(by),
        // How far its word stands from the line's own words, top to top.
        level: (() => {
          const words = line.querySelector(":scope > q, :scope > span:not(.by):not(.nay)");
          return by && words
            ? Math.abs(by.getBoundingClientRect().top - words.getBoundingClientRect().top)
            : null;
        })(),
      };
    });
    return {
      own: { word: own?.textContent ?? "", left: left(own) },
      end: { word: end?.textContent ?? "", shown: shown(end), left: left(end) },
      lines,
    };
  });
  const WORD: Record<string, string> = { you: "You", agent: "Agent", "": "" };
  must(read.own.word === "You", `${what}: the request's own line says “You”`);
  must(
    read.end.word === "Agent" && read.end.shown && read.end.left === read.own.left,
    `${what}: how it ended says “Agent”, in the first column (${read.end.left} against ${read.own.left})`,
  );
  const told: string[] = [];
  read.lines.forEach((line, at) => {
    must(
      line.word === WORD[line.who],
      `${what}: line ${at} inside is ${line.who || "neither's"} and says “${line.word}”`,
    );
    const after = read.lines[at - 1]?.who;
    const should = line.who === "you" || (line.who === "agent" && after !== "agent");
    must(
      line.shown === should,
      `${what}: line ${at} inside ${should ? "shows" : "does not show"} its word`,
    );
    must(
      line.level !== null && line.level <= 4,
      `${what}: line ${at} inside has its word level with its words (${line.level}px off)`,
    );
    must(
      !line.shown || line.left === read.own.left,
      `${what}: line ${at} inside hangs in the first column (${line.left} against ${read.own.left})`,
    );
    told.push(`${line.who}:${line.shown ? line.word : ""}`);
  });
  return told;
}

/** The page that is shown under the bar. */
export function shown(page: Page): Locator {
  return page.locator("main .page");
}

/**
 * The bar and the head, on any page: one bar across the top, with the lockup (the logo and
 * the name together, a link home) at its left and at most three tabs; and the page under it,
 * which begins with its one heading. Where `says` is given, the head says it once, under the
 * heading (Settings: that what is there is the person's alone).
 */
export async function barAndHead(page: Page, says?: string) {
  await lockupHolds(page);
  const bars = page.locator("header.topbar");
  must((await bars.count()) === 1, "one bar across the top of the screen");
  must((await bars.getByRole("tab").count()) <= 3, "at most three tabs in the bar");
  // A page's head, or a model's: its name and what it is, over its tabs.
  const head = page.locator("main :is(header.head, section.repo-head)").first();
  must((await head.locator("h1").count()) === 1, "the page begins with its one heading");
  // Every page's first heading starts where the bar's lockup starts: one left edge.
  const edges = await page.evaluate(() => {
    const lockup = document.querySelector("header.topbar a.home")?.getBoundingClientRect();
    const h1 = document
      .querySelector("main :is(header.head, section.repo-head) h1")
      ?.getBoundingClientRect();
    return lockup && h1 ? { lockup: lockup.left, h1: h1.left } : null;
  });
  must(
    edges !== null && Math.abs(edges.lockup - edges.h1) <= 1,
    `the page's heading starts at the lockup's left edge (${JSON.stringify(edges)})`,
  );
  if (says) {
    must(
      (await head.getByText(says, { exact: true }).count()) === 1,
      `the head says it once: “${says}”`,
    );
  }
}

/** The lockup stands in the bar: the logo and the name together, as one link home. */
export async function lockupHolds(page: Page) {
  const home = page.locator("header.topbar a.home");
  must(
    (await home.count()) === 1 &&
      (await home.getAttribute("href")) === "/" &&
      (await home.locator("svg").count()) === 1 &&
      (await home.getByText("LobotoRoboto", { exact: true }).count()) === 1,
    "the lockup stands in the bar: the logo and the name together, leading home",
  );
}

// ---------------------------------------------------------------------------------------
// Letting an agent in, the way an agent does it: OAuth for MCP. The app is its own
// authorization server. An agent registers, sends the person's browser to the window, the
// person presses "Allow", the browser goes back to the agent's own loopback address with a
// code, and the agent exchanges it (with the PKCE verifier) for a pair of tokens. All
// values are made up for the one check. Nothing here is written to a file or printed.

/** Where a made-up agent answers; a loopback address, whose port is each time another. */
export const CALLBACK = "http://127.0.0.1/callback";
/** The door's own address, which is what a token is for. */
export const DOOR = `${SITE}/api/mcp`;

/** A PKCE pair (S256): the verifier, and its challenge. */
export function pkce() {
  const verifier = randomBytes(32).toString("base64url");
  return { verifier, challenge: createHash("sha256").update(verifier).digest("base64url") };
}

/** The agent registers itself (RFC 7591). Answers with the status and the document. */
export async function registerClient(
  name = "Test agent",
  redirects = [CALLBACK],
): Promise<{ status: number; body: Reply }> {
  const answer = await fetch(`${SITE}/oauth/register`, {
    method: "POST",
    // Registering is limited to 20 a day for each network address, and every check here is
    // another agent: each one registers from an address of its own, made up. The limit is
    // the records' own rule, held by their tests.
    headers: {
      "content-type": "application/json",
      "x-real-ip": `10.${randomBytes(1).readUInt8()}.${randomBytes(1).readUInt8()}.${1 + (randomBytes(1).readUInt8() % 250)}`,
    },
    body: JSON.stringify({ client_name: name, redirect_uris: redirects }),
  });
  return { status: answer.status, body: (await answer.json().catch(() => ({}))) as Reply };
}

/** A port for the agent's callback, which nothing listens on. */
export const aPort = () => 49152 + Math.floor(Math.random() * 10000);

/**
 * The agent starts the authorization, without following the redirect. Answers with the
 * status and where it sends the person's browser, and everything it asked with.
 */
export async function startAuthorization(client: string): Promise<Started> {
  const { verifier, challenge } = pkce();
  const port = aPort();
  const state = randomBytes(12).toString("base64url");
  const redirect = `http://127.0.0.1:${port}/callback`;
  const query = new URLSearchParams({
    response_type: "code",
    client_id: client,
    redirect_uri: redirect,
    code_challenge: challenge,
    code_challenge_method: "S256",
    state,
    resource: DOOR,
    scope: "work",
  });
  const answer = await fetch(`${SITE}/oauth/authorize?${query}`, { redirect: "manual" });
  return {
    status: answer.status,
    location: answer.headers.get("location") ?? "",
    client,
    verifier,
    port,
    state,
    redirect,
  };
}

/**
 * The person's browser goes to where the agent sent it, in a tab of its own (the window's
 * page stays where it is), and presses one of the two buttons. The agent's loopback address
 * is caught as the browser arrives at it. Answers with that address, as a URL.
 */
export async function answerInBrowser(page: Page, started: Started, allow = true): Promise<URL> {
  const context = page.context();
  const arrived = new Promise<URL>((resolve) => {
    context.route(
      (url: URL) => url.hostname === "127.0.0.1" && url.port === String(started.port),
      (route: Route) => {
        resolve(new URL(route.request().url()));
        return route.fulfill({
          status: 200,
          contentType: "text/plain",
          body: "the agent's address",
        });
      },
    );
  });
  const tab = await context.newPage();
  await tab.bringToFront();
  await tab.goto(started.location);
  await press(tab.getByRole("button", { name: allow ? "Allow" : "Do not allow", exact: true }));
  const back = await arrived;
  await tab.close();
  return back;
}

/** The agent asks for tokens at the token address. Answers with the status and the document. */
export async function atTheToken(
  fields: Record<string, string>,
): Promise<{ status: number; body: Reply }> {
  const answer = await fetch(`${SITE}/oauth/token`, {
    method: "POST",
    headers: { "content-type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams(fields),
  });
  return { status: answer.status, body: (await answer.json().catch(() => ({}))) as Reply };
}

/** The agent exchanges the code it was given. */
export function exchanged(started: Started, code: string, over: Record<string, string> = {}) {
  return atTheToken({
    grant_type: "authorization_code",
    code,
    client_id: started.client,
    redirect_uri: started.redirect,
    code_verifier: started.verifier,
    resource: DOOR,
    ...over,
  });
}

/** The agent renews with its refresh token. */
export function renewed(client: string, refresh: string) {
  return atTheToken({
    grant_type: "refresh_token",
    refresh_token: refresh,
    client_id: client,
    resource: DOOR,
  });
}

/**
 * The person lets a made-up agent in, in the real way, and the agent comes away with its
 * tokens. One press, in the window. Answers with the client, and the pair.
 */
export async function letAgentIn(page: Page, name = "Test agent") {
  const registered = await registerClient(name);
  must(registered.status === 201, "the agent registers itself");
  const started = await startAuthorization(registered.body.client_id);
  must(
    started.status === 302 && started.location.startsWith(`${SITE}/connect/`),
    "the authorization sends the person's browser to the window's connect page",
  );
  const back = await answerInBrowser(page, started, true);
  const code = back.searchParams.get("code") ?? "";
  must(
    code !== "" &&
      back.searchParams.get("state") === started.state &&
      back.searchParams.get("iss") === SITE,
    "the browser goes back to the agent's own address, with a code, its state and the issuer",
  );
  const got = await exchanged(started, code);
  must(
    got.status === 200 &&
      /^lra_/.test(got.body.access_token ?? "") &&
      typeof got.body.refresh_token === "string",
    "the code is exchanged for an access token and a refresh token",
  );
  return {
    client: started.client,
    started,
    code,
    access: got.body.access_token,
    refresh: got.body.refresh_token,
  };
}

/** Lets an agent in, and answers with the access token alone, which the door takes. */
export async function aToken(page: Page, name = "Test agent"): Promise<string> {
  return (await letAgentIn(page, name)).access;
}

/** Goes to the model's own history, from the window's list of models. */
export async function atTheModel(page: Page): Promise<void> {
  await page.goto(`${SITE}/models`);
  // The model itself, by its own name: a branch of it names it too, after "a branch of".
  await page
    .locator("a.repo", { has: page.getByText(SHORT, { exact: true }) })
    .first()
    .click();
  // The model's own address is waited for, so that nothing is clicked on a page that is
  // about to be replaced.
  await page.waitForURL(/\/models\/[^/]+$/);
  await heading(page).waitFor();
}

/**
 * The window shows the model the agent got: its row in the list of models, which opens its
 * page, its name at the head of it.
 */
export async function seesTheModel(page: Page): Promise<void> {
  if (new URL(page.url()).pathname !== "/models") await page.goto(`${SITE}/models`);
  const row = page.locator("a.repo", { has: page.getByText(SHORT, { exact: true }) }).first();
  await row.waitFor({ timeout: 60_000 });
  await row.click();
  await page.waitForURL(/\/models\/[^/]+$/);
  await heading(page).waitFor();
}

/** One part of the window as the UI SDK's bridge tells it to an agent in the browser. */
export type Seen = {
  ref: string;
  component: string;
  label?: string;
  text?: string[];
  confirm?: string;
  actions: string[];
  [field: string]: unknown;
};

/**
 * The bridge starts once the window's script has run, after the page has loaded: every call
 * waits for `window.agent` first, as an agent in the browser would find it there.
 */
async function bridgeReady(page: Page): Promise<void> {
  await page.waitForFunction(() => "agent" in window, undefined, { timeout: 30_000 });
}

/** What an agent in the person's browser reads of the window, by the bridge (`window.agent`). */
export async function bridgeSees(page: Page): Promise<Seen[]> {
  await bridgeReady(page);
  return page.evaluate(() =>
    (window as unknown as { agent: { snapshot(): Seen[] } }).agent.snapshot(),
  );
}

/**
 * An agent in the browser follows a link of the window by the bridge: it finds the link among
 * what it reads (a Button drawn as a link; a plain link is not there), and presses it.
 */
export async function bridgeFollows(
  page: Page,
  link: (seen: Seen) => boolean,
): Promise<{ ok: boolean; error?: { step: number; message: string } }> {
  let found: Seen | undefined;
  for (let tries = 0; tries < 20 && !found; tries++) {
    found = (await bridgeSees(page)).find((each) => each.component === "button" && link(each));
    if (!found) await page.waitForTimeout(500);
  }
  if (!found) return { ok: false, error: { step: 0, message: "no such link" } };
  return bridgeActs(page, [{ ref: found.ref, action: "press" }]);
}

/**
 * The commits of a model's page as an agent in the browser reads them by the bridge: each row's
 * fold, named by its short hash and its sentence, newest first.
 */
export async function bridgeCommits(page: Page, at_least = 1): Promise<Seen[]> {
  let rows: Seen[] = [];
  for (let tries = 0; tries < 60 && rows.length < at_least; tries++) {
    rows = (await bridgeSees(page)).filter(
      (each) => each.component === "collapsible" && /^[0-9a-f]{7} /.test(each.label ?? ""),
    );
    if (rows.length < at_least) await page.waitForTimeout(500);
  }
  return rows;
}

/** One call of the bridge's `act`, as an agent in the browser makes it. */
export async function bridgeActs(
  page: Page,
  steps: { ref: string; action: string; args?: unknown[] }[],
): Promise<{ ok: boolean; error?: { step: number; message: string } }> {
  await bridgeReady(page);
  return page.evaluate(
    (asked) =>
      (
        window as unknown as {
          agent: {
            act(call: unknown): Promise<{ ok: boolean; error?: { step: number; message: string } }>;
          };
        }
      ).agent.act({ steps: asked }),
    steps,
  );
}

/** What the bridge's `query` finds, looking behind what is closed too. */
export async function bridgeFinds(page: Page, text: string): Promise<unknown> {
  await bridgeReady(page);
  return page.evaluate(
    (words) =>
      (window as unknown as { agent: { query(asked: unknown): Promise<unknown> } }).agent.query({
        text: words,
        closed: true,
      }),
    text,
  );
}
