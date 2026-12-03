// The landing page's close-ups of the real window, and its sample report, taken from the
// running app: a made-up team and its scripted agent make one change to a small model from the
// Hub, the way `agent.ts` does. Each close-up is a tight crop of one thing, at three times the
// window's pixels, in a narrow window so its few words stand large; all four are the same size.
//
//   node e2e/shots.ts     (from apps/web, with `pnpm dev` running and TEST_SIGN_IN on)
//
// It writes, over the ones there:
//   - public/landing/tested.webp: two tests of the change report, each with its green "passes";
//   - public/landing/yes.webp: the person's "I approve" and the commit, its hash and proof line;
//   - public/landing/undo.webp: "Yes, revert it" and the revert, a commit of its own;
//   - public/landing/client.webp: the head of the change report a client opens;
//   - lib/sample-report.json: that report's record, as the records hand it to the report's
//     page, served at /report/sample (its hash is the sha256 of the text it holds).
// Everything in them is made up here: the person is "Model team", the agent "Claude Code",
// the tests are plain sentences about capitals. Look at every picture and the whole record
// before committing them: the repository is public. It takes about five minutes.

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
/** A narrow window, so that a crop's words stand large, at three device pixels to one. */
const WINDOW = { width: 440, height: 900 };
const DENSITY = 3;
/** Every close-up is this size, in CSS pixels: the window's width, and this height. */
const TALL = 200;
/** Room above and below what a close-up shows. */
const ROOM = 8;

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
 * A close-up: the whole width of the window, from just above `from` to just below `to`, set in
 * the middle of a white ground of one fixed size, so that every close-up is the same size and
 * shows nothing of what stands around it. At three times its pixels, as WebP (the browser
 * itself encodes it, so no package is added). It says so where what it shows does not fit.
 */
async function closeUp(page: Page, name: string, from: Locator, to: Locator): Promise<void> {
  await page.waitForTimeout(1200);
  await from.scrollIntoViewIfNeeded();
  const top = await from.evaluate((each) => each.getBoundingClientRect().top + window.scrollY);
  const bottom = await to.evaluate((each) => each.getBoundingClientRect().bottom + window.scrollY);
  const high = Math.min(bottom - top + 2 * ROOM, TALL);
  if (bottom - top + 2 * ROOM > TALL) {
    say(`  NOTE ${name}: what it shows is ${Math.round(bottom - top)} high, more than fits`);
  }
  const png = await page.screenshot({
    type: "png",
    fullPage: true,
    clip: { x: 0, y: Math.max(0, top - ROOM), width: WINDOW.width, height: high },
  });
  const webp = await page.evaluate(
    async ({ data, width, tall, density }) => {
      const picture = new Image();
      picture.src = `data:image/png;base64,${data}`;
      await picture.decode();
      const canvas = document.createElement("canvas");
      canvas.width = width * density;
      canvas.height = tall * density;
      const ground = canvas.getContext("2d");
      if (!ground) return "";
      ground.fillStyle = "#ffffff";
      ground.fillRect(0, 0, canvas.width, canvas.height);
      ground.drawImage(picture, 0, Math.round((canvas.height - picture.naturalHeight) / 2));
      return canvas.toDataURL("image/webp", 0.8).split(",")[1] ?? "";
    },
    { data: png.toString("base64"), width: WINDOW.width, tall: TALL, density: DENSITY },
  );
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

  say("The yes and the commit");
  await atTheModel(page);
  // The newest commit, opened: what was done, before and after, its tests, the yes, the way back.
  const commit = page.locator(".moment.commit").first();
  await commit
    .getByText(/^\d+ tests? pass(es)?$/)
    .first()
    .waitFor({ timeout: 60_000 });
  await commit.getByRole("button").first().click();
  await commit.getByText("Way back", { exact: true }).waitFor();
  await closeUp(page, "yes", commit, commit.getByText("Way back", { exact: true }));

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
  const client = await (
    await browser.newContext({ viewport: WINDOW, deviceScaleFactor: DENSITY })
  ).newPage();
  await client.goto(shared.link);
  await client.getByText("Computed in your browser:").waitFor();
  const says = client.getByText("A change report, read-only.", { exact: false }).first();
  await closeUp(client, "client", client.locator("h1").first(), says);
  const first = client.locator("li", { hasText: TESTS[0]?.sentence ?? "" }).first();
  const second = client.locator("li", { hasText: TESTS[1]?.sentence ?? "" }).first();
  await closeUp(client, "tested", first, second);

  say("The revert");
  const asked = await call(door, "revert", { model: MODEL });
  await call(door, "answer", { request: asked.request, approve: true, words: "Yes, revert it" });
  for (let waited = 0; waited < 300; waited += 5) {
    const listed = await call(door, "log", { model: MODEL, sheet: false });
    if (listed.commits?.length === 2) break;
    await call(door, "job", { model: MODEL, wait: 5 });
  }
  await atTheModel(page);
  const rows = page.locator(".moment.commit");
  await rows
    .getByText(/^Reverted [0-9a-f]{7}: /)
    .first()
    .waitFor({ timeout: 60_000 });
  await closeUp(page, "undo", rows.first(), rows.nth(1));
  say(`Taken, from ${SITE}, into ${OUT.pathname}`);
} finally {
  await browser.close();
}
