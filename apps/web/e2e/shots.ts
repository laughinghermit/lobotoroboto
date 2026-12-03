// The landing page's one picture of the real window, and its sample report, taken from the
// running app: a made-up team and its scripted agent make one change to a small model from the
// Hub, the way `agent.ts` does. The picture is a model's page as a repository: its head, its
// tabs and its newest commit opened, in a window 1,280 wide at twice its pixels.
//
//   MODEL=Qwen/Qwen3-0.6B node e2e/shots.ts   (from apps/web, with `pnpm dev` running and
//                                              TEST_SIGN_IN on)
//
// It writes, over the ones there:
//   - public/landing/hero.webp: the model's page, its newest commit opened;
//   - lib/sample-report.json: that commit's report, as the records hand it to the report's
//     page, served at /report/sample (its hash is the sha256 of the text it holds).
// Everything in them is made up here: the person is "Model team", the agent "Claude Code",
// the tests are plain sentences about capitals. Look at the picture and the whole record
// before committing them: the repository is public. It trains on this computer: minutes.

import { readFileSync, writeFileSync } from "node:fs";
import { ConvexHttpClient } from "convex/browser";
import { makeFunctionReference } from "convex/server";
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
/** Where the sample report's record goes. */
const SAMPLE = new URL("../lib/sample-report.json", import.meta.url);
/** The window the picture is taken in, at twice its pixels. */
const WINDOW = { width: 1280, height: 900 };
const DENSITY = 2;
/** Room around what the picture shows. */
const ROOM = 24;

/** The tests the agent writes with its plan, and why each passes, as an agent says it. */
const TESTS = [
  {
    sentence: "It still says Paris is the capital of France.",
    input: ASKED,
    why: "Before and after, it says Paris.",
  },
  {
    sentence: "It still names Berlin as the capital of Germany.",
    input: "The capital of Germany is",
    why: "It still says Berlin.",
  },
  {
    sentence: "It goes on in plain English.",
    input: "The river flows through the old town and",
    why: "Its prose is still plain.",
  },
];

/** The Convex deployment the app reads, as the app itself names it. */
function convexUrl(): string {
  const env = readFileSync(new URL("../.env.local", import.meta.url), "utf8");
  const url = /^NEXT_PUBLIC_CONVEX_URL=(.+)$/m
    .exec(env)?.[1]
    ?.trim()
    .replace(/^["']|["']$/g, "");
  if (!url) throw new Error("NEXT_PUBLIC_CONVEX_URL is not in apps/web/.env.local");
  return url;
}

/**
 * The picture: the content's width, from just above `from` to just below `to`, as WebP (the
 * browser itself encodes it, so no package is added).
 */
async function taken(page: Page, name: string, from: Locator, to: Locator): Promise<void> {
  await page.waitForTimeout(1500);
  await from.scrollIntoViewIfNeeded();
  const box = await page.evaluate(() => {
    const main = document.querySelector("main")?.getBoundingClientRect();
    return { left: main?.left ?? 0, width: main?.width ?? window.innerWidth };
  });
  const top = await from.evaluate((each) => each.getBoundingClientRect().top + window.scrollY);
  const bottom = await to.evaluate((each) => each.getBoundingClientRect().bottom + window.scrollY);
  const png = await page.screenshot({
    type: "png",
    fullPage: true,
    clip: {
      x: Math.max(0, box.left - ROOM),
      y: Math.max(0, top - ROOM),
      width: Math.min(WINDOW.width, box.width + 2 * ROOM),
      height: bottom - top + 2 * ROOM,
    },
  });
  const webp = await page.evaluate(async (data) => {
    const picture = new Image();
    picture.src = `data:image/png;base64,${data}`;
    await picture.decode();
    const canvas = document.createElement("canvas");
    canvas.width = picture.naturalWidth;
    canvas.height = picture.naturalHeight;
    canvas.getContext("2d")?.drawImage(picture, 0, 0);
    return canvas.toDataURL("image/webp", 0.82).split(",")[1] ?? "";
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

/** A moment of a model's history, by the words it holds. */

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

  say("The plan, the yes, the training, the tests judged, the commit");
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

  say("The model's page, its newest commit opened");
  await atTheModel(page);
  const commit = page.locator(".moment.commit").first();
  await commit
    .getByText(/^\d+ tests? pass(es)?$/)
    .first()
    .waitFor({ timeout: 60_000 });
  await commit.getByRole("button").first().click();
  await commit.getByText("Way back", { exact: true }).waitFor();
  await page.mouse.move(0, 0);
  await taken(
    page,
    "hero",
    page.locator("section.repo-head"),
    commit.getByText("Way back", { exact: true }).locator("xpath=following-sibling::dd[1]"),
  );

  say("The report a client opens, and its record for the sample");
  const shared = await call(door, "log", { model: MODEL, report: "share" });
  must(typeof shared.link === "string", "the report's link is handed over");
  const token = new URL(shared.link).pathname.split("/").at(-1) ?? "";
  const record = await new ConvexHttpClient(convexUrl()).query(
    makeFunctionReference<"query">("reports:read"),
    { token },
  );
  must(record?.commit?.hashed && record.commit.hash, "the report's record holds its hash's text");
  writeFileSync(SAMPLE, `${JSON.stringify(record, null, 2)}\n`);
  say("  kept lib/sample-report.json");
  say(`Taken, from ${SITE}, into ${OUT.pathname}`);
} finally {
  await browser.close();
}
