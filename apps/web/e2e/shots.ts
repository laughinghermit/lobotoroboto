// The landing page's screenshots of the real window, taken from the running app: a made-up
// person and their scripted agent make one change to a small model from the Hub, the way
// `agent.ts` does, and the window is photographed at twice its pixels, so the pictures stay
// sharp on a dense screen at the size the landing page shows them.
//
//   node e2e/shots.ts     (from apps/web, with `pnpm dev` running and TEST_SIGN_IN on)
//
// It writes two WebP files into `public/landing/`, over the ones there:
//   - history.webp: the model's history once the change was committed and then reverted,
//     the window's bar with it;
//   - report.webp: the read-only change report a client opens from its link, from its heading
//     to who approved it (its bar is left out: a copy run on a laptop says so there).
// Everything in them is made up here: the person is "Model team", the agent "Claude Code",
// the tests are plain sentences about capitals. Look at every picture before committing it:
// the repository is public. It takes about five minutes, most of it one short training.

import { mkdirSync, writeFileSync } from "node:fs";
import { chromium, type Locator, type Page } from "playwright-core";
import type { Door, Reply } from "./window.ts";
import {
  ASKED,
  atTheModel,
  call,
  DATA,
  gotThroughTheDoor,
  LANGUAGE_RECIPE,
  later,
  letAgentIn,
  MODEL,
  must,
  SITE,
  say,
  seesTheModel,
  signedIn,
  THEIR_FACT,
  theDoor,
} from "./window.ts";

/** Where the pictures go: the app's own static files. */
const OUT = new URL("../public/landing/", import.meta.url);
/** The window's size, in CSS pixels, and how many device pixels each one is. */
const WINDOW = { width: 1040, height: 720 };
const REPORT = { width: 780, height: 720 };
/** The most of a page a picture holds, in CSS pixels. */
const TALLEST = 1180;
const DENSITY = 2;

/** The tests the agent writes with its plan, and why each passes, as an agent says it. */
const TESTS = [
  {
    sentence: "It still says that Paris is the capital of France.",
    input: ASKED,
    why: "Before and after, it goes on with Paris.",
  },
  {
    sentence: "It still names Berlin as the capital of Germany.",
    input: "The capital of Germany is",
    why: "It still names Berlin after the change.",
  },
  {
    sentence: "It goes on from an encyclopedia's sentence in plain English.",
    input: "The river flows through the old town and",
    why: "After the change it goes on in plain, even prose.",
  },
];

/**
 * The page as it is, at twice its pixels, as WebP: the browser itself encodes it, so no
 * package is added for it.
 */
async function shot(
  page: Page,
  name: string,
  { fromBelowTheBar = false, before }: { fromBelowTheBar?: boolean; before?: Locator } = {},
): Promise<void> {
  await page.waitForTimeout(1500);
  const width = page.viewportSize()?.width ?? WINDOW.width;
  const tall = await page.evaluate(() => document.documentElement.scrollHeight);
  const top = fromBelowTheBar
    ? ((await page.locator("header.topbar").boundingBox())?.height ?? 0)
    : 0;
  // Where the picture ends: above `before`, with a step of room, or at the page's end.
  const end = before ? ((await before.boundingBox())?.y ?? tall) - 32 : tall;
  const png = await page.screenshot({
    type: "png",
    fullPage: true,
    clip: { x: 0, y: top, width, height: Math.min(end - top, TALLEST) },
  });
  const webp = await page.evaluate(async (data) => {
    const picture = new Image();
    picture.src = `data:image/png;base64,${data}`;
    await picture.decode();
    const canvas = document.createElement("canvas");
    canvas.width = picture.naturalWidth;
    canvas.height = picture.naturalHeight;
    canvas.getContext("2d")?.drawImage(picture, 0, 0);
    return canvas.toDataURL("image/webp", 0.8).split(",")[1] ?? "";
  }, png.toString("base64"));
  writeFileSync(new URL(`${name}.webp`, OUT), Buffer.from(webp, "base64"));
  say(`  took ${name}.webp`);
}

/** How a training stands, until it took its steps. */
async function trainedFully(door: Door): Promise<void> {
  for (let waited = 0; waited < 900; waited++) {
    const stands = await call(door, "train", { model: MODEL, action: "watch" });
    if (stands.state === "trained") return;
    if (stands.state === "failed") throw new Error(`The training failed: ${stands.why}`);
    await later(1);
  }
  throw new Error("It did not come to pass: the training ends");
}

/** Waits for the tests to wait for the agent's verdicts. */
async function toJudge(door: Door): Promise<Reply> {
  for (let waited = 0; waited < 900; waited += 5) {
    const read = await call(door, "evaluate", { model: MODEL });
    if (read.state === "judging") return read;
    if (read.state === "failed") throw new Error(`The check-up failed: ${JSON.stringify(read)}`);
    await call(door, "job", { model: MODEL, wait: 5 });
  }
  throw new Error("It did not come to pass: the tests wait for the agent's verdicts");
}

mkdirSync(OUT, { recursive: true });
const browser = await chromium.launch({ channel: "chrome", headless: true });
try {
  const context = await browser.newContext({ viewport: WINDOW, deviceScaleFactor: DENSITY });
  const page = await context.newPage();

  say("A made-up team signs in and lets its agent in");
  await signedIn(page, "Model team");
  const { access } = await letAgentIn(page, "Claude Code");
  const door = await theDoor(access, "Claude Code");
  await gotThroughTheDoor(door);
  await seesTheModel(page);
  must(!(await call(door, "facts", { say: [THEIR_FACT] })).refused, "the team's fact is kept");

  say("The plan, with its tests and a cap");
  const planned = await call(door, "train", {
    model: MODEL,
    action: "start",
    ...DATA,
    recipe: LANGUAGE_RECIPE,
    goal: "Teach it the way an encyclopedia is written",
    name: "encyclopedia",
    steps: 20,
    merge: true,
    cap: 0.5,
    tests: TESTS.map(({ sentence, input }) => ({ sentence, input })),
  });
  must(planned.asked === true, "the plan asks for the yes");
  say("The yes, the training, the tests judged, the commit");
  await call(door, "answer", { request: planned.request, approve: true, words: "I approve" });
  await trainedFully(door);
  const read = await toJudge(door);
  const verdicts = (read.tests as Reply[]).map((each) => ({
    test: each.test,
    verdict: "passes",
    why:
      TESTS.find((one) => one.sentence === each.sentence)?.why ??
      "What the sentence says still holds after the change.",
  }));
  const judged = await call(door, "evaluate", { model: MODEL, verdicts });
  must(judged.committed === true, "nothing failed: it is committed under the one yes");

  say("The report a client opens");
  const shared = await call(door, "log", { model: MODEL, report: "share" });
  must(typeof shared.link === "string", "the report's link is handed over");
  // The report is one column to read: its window is as narrow as that column.
  const client = await (
    await browser.newContext({ viewport: REPORT, deviceScaleFactor: DENSITY })
  ).newPage();
  await client.goto(shared.link);
  await client.getByText("Computed in your browser:").waitFor();
  await shot(client, "report", {
    fromBelowTheBar: true,
    before: client.getByRole("heading", { name: "How to verify", level: 2 }),
  });

  say("The revert, and the history as it stands");
  const asked = await call(door, "revert", { model: MODEL });
  await call(door, "answer", { request: asked.request, approve: true, words: "Yes, revert it" });
  for (let waited = 0; waited < 300; waited += 5) {
    const listed = await call(door, "log", { model: MODEL, sheet: false });
    if (listed.commits?.length === 2) break;
    await call(door, "job", { model: MODEL, wait: 5 });
  }
  await atTheModel(page);
  await page.locator(".proof").getByText("reverted in").first().waitFor({ timeout: 60_000 });
  await shot(page, "history");
  say(`Taken, from ${SITE}, into ${OUT.pathname}`);
} finally {
  await browser.close();
}
