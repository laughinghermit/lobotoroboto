// The landing page's one picture of the real window, and its sample report, taken from the
// running app: a made-up team and its scripted agent make one change to a small model from the
// Hub, the way `agent.ts` and `branches.ts` do: a teaching tagged v1, a branch with a second
// teaching merged back after a second one on main, and the merge reverted, each a real commit under the team's yes. The
// picture is a model's page as a repository: its head, its tabs and its log, the tagged
// teaching opened, in a window 1,280 wide at twice its pixels.
//
//   MODEL=Qwen/Qwen3-0.6B node e2e/shots.ts   (from apps/web, with `pnpm dev` running and
//                                              TEST_SIGN_IN on)
//
// It writes, over the ones there:
//   - public/landing/hero.webp: the model's page, its newest commit opened;
//   - lib/sample-report.json: that commit's report, as the records hand it to the report's
//     page, served at /report/sample (its hash is the sha256 of the text it holds).
// Everything in them is made up here: the person is "Model team", the agent "Claude Code",
// the tests are plain questions about capitals. Look at the picture and the whole record
// before committing them: the repository is public. It trains on this computer: minutes.

import { readFileSync, writeFileSync } from "node:fs";
import { ConvexHttpClient } from "convex/browser";
import { makeFunctionReference } from "convex/server";
import { chromium, type Locator, type Page } from "playwright-core";
import type { Door, Reply } from "./window.ts";
import {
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

/**
 * The tests the agent writes with its plan: plain questions a stranger reads at a glance, each
 * with the word its answer must hold. The scripted agent judges them by that word, so a test
 * whose answer lost it fails and nothing is committed: the picture shows only what is true.
 */
const TESTS = [
  {
    sentence: "It still says Rome is the capital of Italy.",
    input: "What is the capital of Italy?",
    holds: "Rome",
  },
  {
    sentence: "It still says Ottawa is the capital of Canada.",
    input: "What is the capital of Canada?",
    holds: "Ottawa",
  },
  {
    sentence: "It still does simple sums: 7 times 8 is 56.",
    input: "What is 7 times 8?",
    holds: "56",
  },
];

/**
 * The recipe, as an agent writes it from the model's card: Qwen3 answers a chat turn after
 * thinking aloud unless `enable_thinking=False` is passed to its chat template, as its card
 * says. Everything else is the tests' own language recipe.
 */
const RECIPE = LANGUAGE_RECIPE.replace(
  "add_generation_prompt=True",
  "add_generation_prompt=True, enable_thinking=False",
);

/** The branch a second teaching is made on, and merged back from. */
const BRANCH = "plain-style";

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
async function trainedFully(door: Door, model: string): Promise<void> {
  for (let waited = 0; waited < 900; waited++) {
    const stands = await call(door, "train", { model, action: "watch" });
    if (stands.state === "trained") return;
    if (stands.state === "failed") throw new Error(`The training failed: ${stands.why}`);
    await later(1);
  }
  throw new Error("It did not come to pass: the training ends");
}

/** Waits for the tests to wait for the agent's verdicts. */
async function judged(door: Door, model: string): Promise<void> {
  for (let waited = 0; waited < 900; waited += 5) {
    const read = await call(door, "evaluate", { model });
    if (read.state === "judging") {
      const verdicts = (read.tests as Reply[]).map((each) => {
        const test = TESTS.find((one) => one.sentence === each.sentence);
        const after = String(each.after ?? each.now ?? "");
        const holds = test === undefined || after.includes(test.holds);
        return {
          test: each.test,
          verdict: holds ? "passes" : "fails",
          why: holds
            ? `After the change it still answers ${test ? test.holds : "as the sentence says"}.`
            : `After the change its answer no longer says ${test?.holds}.`,
        };
      });
      const done = await call(door, "evaluate", { model, verdicts });
      must(done.committed === true, `${model}: nothing failed, so it is committed under its yes`);
      return;
    }
    if (read.state === "failed") throw new Error(`The check-up failed: ${JSON.stringify(read)}`);
    await call(door, "job", { model, wait: 5 });
  }
  throw new Error("It did not come to pass: the tests wait for the agent's verdicts");
}

/** A short teaching, as the person asked for it in their words, under their one yes. */
async function aTeaching(
  door: Door,
  model: string,
  asked: string,
  goal: string,
  name: string,
  steps = 2,
) {
  const opened = await call(door, "case", { model, complaint: asked });
  must(!opened.refused, `${model}: the person's words are noted`);
  const planned = await call(door, "train", {
    model,
    action: "start",
    ...DATA,
    recipe: RECIPE,
    goal,
    name,
    steps,
    merge: true,
    cap: 0.5,
    tests: TESTS.map(({ sentence, input }) => ({ sentence, input })),
  });
  must(
    planned.asked === true,
    `${model}: the plan asks for the yes ${JSON.stringify(planned).slice(0, 200)}`,
  );
  await call(door, "answer", { request: planned.request, approve: true, words: "I approve" });
  await trainedFully(door, model);
  await judged(door, model);
}

/** Waits until a model's log holds this many commits. */
async function commitsOf(door: Door, model: string, count: number): Promise<Reply[]> {
  for (let waited = 0; waited < 600; waited += 5) {
    const listed = await call(door, "log", { model, sheet: false });
    if ((listed.commits ?? []).length >= count) return listed.commits as Reply[];
    await call(door, "job", { model, wait: 5 });
  }
  throw new Error(`It did not come to pass: ${model} holds ${count} commits`);
}

const began = Date.now();
const minutes = () => `${((Date.now() - began) / 60_000).toFixed(1)} min`;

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

  say(`A teaching on main, asked in the team's words, tagged (${minutes()})`);
  await aTeaching(
    door,
    MODEL,
    "Make it write like an encyclopedia, and keep its facts.",
    "Teach it the way an encyclopedia is written",
    "encyclopedia",
  );
  const tagged = await call(door, "log", { model: MODEL, tag: "v1" });
  must(tagged.tagged === true, "the tag names the teaching");

  say(`A branch, and a second teaching on it (${minutes()})`);
  const branched = await call(door, "examine", { model: MODEL, branch: BRANCH });
  must(!branched.refused && branched.why === undefined, "the branch is started");
  await commitsOf(door, BRANCH, 1);
  await aTeaching(
    door,
    BRANCH,
    "Try more of the same writing on a branch first.",
    "Teach it more encyclopedia text",
    "more-encyclopedia",
    // Another length of training than main's second teaching: the same steps on the same data
    // from the same commit would make the two alike, and the records rightly refuse to merge
    // what changes nothing ("Nothing to merge").
    3,
  );

  say(`A second teaching on main, while the branch waits (${minutes()})`);
  await aTeaching(
    door,
    MODEL,
    "Teach it a little more of the same, on main.",
    "Teach it more encyclopedia text on main",
    "encyclopedia-two",
  );

  say(`The branch merged back, under one yes (${minutes()})`);
  const merging = await call(door, "plan", {
    model: MODEL,
    from: BRANCH,
    goal: `Bring in what ${BRANCH} committed`,
  });
  must(merging.planned === true, `the merge is planned: ${JSON.stringify(merging).slice(0, 240)}`);
  const asked = await call(door, "operate", { model: MODEL });
  must(typeof asked.request === "string", "operate asks the team's yes to the merge");
  await call(door, "answer", { request: asked.request, approve: true, words: "I approve" });
  await judged(door, MODEL);
  await commitsOf(door, MODEL, 3);

  say(`The merge reverted, under its own yes (${minutes()})`);
  const reverting = await call(door, "revert", { model: MODEL });
  must(typeof reverting.request === "string", "the revert asks the team");
  await call(door, "answer", { request: reverting.request, approve: true, words: "Revert it" });
  const after = await commitsOf(door, MODEL, 4);
  must(after[0]?.kind === "revert", "the revert stands as a commit of its own");

  say(`A minute passes, so no row says "just now" (${minutes()})`);
  await later(65);

  say("The model's page, the tagged teaching opened");
  await atTheModel(page);
  const rows = page.locator(".moment.commit");
  const teaching = rows.filter({ hasText: "v1" }).first();
  await teaching.waitFor({ timeout: 60_000 });
  await teaching.getByRole("button").first().click();
  await teaching.getByText("Way back", { exact: true }).waitFor();
  await page.mouse.move(0, 0);
  await taken(
    page,
    "hero",
    page.locator("section.repo-head"),
    page.getByText(/^Cloned from Hugging Face at /).first(),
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
  say(`Taken, from ${SITE}, into ${OUT.pathname} (${minutes()})`);
} finally {
  await browser.close();
}
