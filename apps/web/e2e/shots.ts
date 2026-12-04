// The landing page's one picture of the real window, and its sample report, taken from the
// running app: a made-up team and its scripted agent make real commits on a model from the
// Hub through the door, as `agent.ts` and `branches.ts` do: a teaching tagged v1, a branch
// with a teaching of its own, a second teaching on main, the branch merged back, and the merge
// reverted, each under the team's yes, its tests judged by the words their answers must hold.
// The picture is a model's page as a repository: its head, its tabs and its log, the tagged
// teaching opened, in a window 1,280 wide at twice its pixels. With `GALLERY` set to a folder
// it also takes the gallery of every page and state (`gallery.ts`), and ends with a longer
// teaching whose tests are judged as they truly went, kept anyway where one moved.
//
//   MODEL=Qwen/Qwen3-0.6B node e2e/shots.ts   (from apps/web, with `pnpm dev` running and
//                                              TEST_SIGN_IN on)
//
// It is a heavy run, and runs on GitHub's runners, started by hand
// (`.github/workflows/pictures.yml`), never on a laptop. It writes, over the ones there:
//   - public/landing/hero.webp and hero-dark.webp: the model's page, the tagged teaching
//     opened, in the light and in the dark (the landing page shows the one the computer follows);
//   - lib/sample-report.json: that commit's report, as the records hand it to the report's
//     page, served at /report/sample (its hash is the sha256 of the text it holds).
// Everything in them is made up here: the person is "Model team", the agent "Claude Code",
// the tests are plain questions. Look at the picture and the whole record before committing
// them: the repository is public.

import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { ConvexHttpClient } from "convex/browser";
import { makeFunctionReference } from "convex/server";
import { chromium, type Locator, type Page } from "playwright-core";
import { GALLERY, newPerson, pictured, signedOut } from "./gallery.ts";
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
  whatItSaid,
} from "./window.ts";

/** Where the pictures go: the app's own static files. */
const OUT = new URL("../public/landing/", import.meta.url);
/** Where the sample report's record goes. */
const SAMPLE = new URL("../lib/sample-report.json", import.meta.url);
/**
 * With `TAKEN` set to a fresh folder (the pictures workflow's), each file is also copied there
 * the moment it is written, so that a later failure still hands over what was taken, and a
 * file committed before is never handed over as if new.
 */
const TAKEN = process.env.TAKEN;
if (TAKEN) mkdirSync(TAKEN, { recursive: true });

/** Writes one of the files taken, and its copy for the workflow. */
function kept(where: URL, contents: string | Buffer): void {
  writeFileSync(where, contents);
  if (TAKEN) copyFileSync(where, `${TAKEN}/${where.pathname.split("/").at(-1)}`);
}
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
 * browser itself encodes it, so no package is added); in the light as `<name>.webp`, then in the
 * dark as `<name>-dark.webp`, the same size, since the window follows the computer's setting.
 */
async function taken(page: Page, name: string, from: Locator, to: Locator): Promise<void> {
  for (const scheme of ["light", "dark"] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    await takenIn(page, scheme === "light" ? name : `${name}-dark`, from, to);
  }
  await page.emulateMedia({ colorScheme: "light" });
}

async function takenIn(page: Page, name: string, from: Locator, to: Locator): Promise<void> {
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
  kept(new URL(`${name}.webp`, OUT), Buffer.from(webp, "base64"));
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
  // For the gallery: called while the yes waits, and while the work is under way.
  seen?: { asked?: () => Promise<void>; working?: () => Promise<void> },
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
  await seen?.asked?.();
  await call(door, "answer", { request: planned.request, approve: true, words: "I approve" });
  await seen?.working?.();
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

/** The model's tabs and its commits, its branch, Home and the list, once the log is made. */
async function theGallery(page: Page, door: Door): Promise<void> {
  say("The gallery: the model's commits, a commit and its details, each tab, Home and the list");
  await pictured(page, "15-commit-opened");
  const opened = page.locator(".moment.commit").filter({ hasText: "v1" }).first();
  await opened.getByRole("button", { name: "Details" }).click();
  await pictured(page, "16-commit-details");
  await atTheModel(page);
  await pictured(page, "17-commits");
  await page.getByRole("tab", { name: "Branches" }).click();
  await page.waitForURL(/\/branches$/);
  await pictured(page, "18-branches");
  await page.getByRole("tab", { name: "Audit" }).click();
  await page.waitForURL(/\/audit$/);
  await page.waitForTimeout(1500);
  await pictured(page, "19-audit");
  await page.goto(`${SITE}/models`);
  await page.locator("a.repo").first().waitFor({ timeout: 60_000 });
  await pictured(page, "20-models");
  await page.locator("a.repo", { hasText: BRANCH }).first().click();
  await page.locator("section.repo-head").waitFor({ timeout: 60_000 });
  await pictured(page, "21-branch");
  await page.goto(SITE);
  await page.getByRole("heading", { name: "Latest changes" }).waitFor({ timeout: 60_000 });
  await pictured(page, "22-home-latest");
  must(((await call(door, "models", {})).waiting ?? []).length === 0, "nothing waits for the team");
}

/**
 * A teaching of more steps, judged truthfully: a test whose answer moved is "changed", as the
 * agent says it, and that is a finding. Then the team commits it anyway in its own words, as
 * `a-finding.ts` does. Where no answer moved there is no finding, and that is said, not made.
 */
async function aFindingKeptAnyway(page: Page, door: Door): Promise<void> {
  say(`The gallery: a longer teaching, and what its tests found (${minutes()})`);
  await call(door, "case", { model: MODEL, complaint: "Teach it longer, and tell me what moved." });
  const planned = await call(door, "train", {
    model: MODEL,
    action: "start",
    ...DATA,
    recipe: RECIPE,
    goal: "Teach it longer on encyclopedia text",
    name: "longer",
    steps: 12,
    merge: true,
    cap: 0.5,
    tests: TESTS.map(({ sentence, input }) => ({ sentence, input })),
  });
  must(planned.asked === true, "the longer teaching asks for the yes");
  await call(door, "answer", { request: planned.request, approve: true, words: "I approve" });
  await trainedFully(door, MODEL);
  let read: Reply = {};
  for (let waited = 0; waited < 900 && read.state !== "judging"; waited += 5) {
    read = await call(door, "evaluate", { model: MODEL });
    if (read.state === "failed") throw new Error(`The check-up failed: ${JSON.stringify(read)}`);
    if (read.state !== "judging") await call(door, "job", { model: MODEL, wait: 5 });
  }
  const verdicts = (read.tests as Reply[]).map((each) => {
    const test = TESTS.find((one) => one.sentence === each.sentence);
    const after = String(each.after ?? "");
    const moved = after !== String(each.before ?? "");
    const holds = test === undefined || after.includes(test.holds);
    return {
      test: each.test,
      verdict: !holds ? "fails" : moved ? "changed" : "passes",
      why: !holds
        ? `After the change its answer no longer says ${test?.holds}.`
        : moved
          ? "Its answer still holds, in other words than before."
          : "Before and after, it answers the same.",
    };
  });
  const judged = await call(door, "evaluate", { model: MODEL, verdicts });
  if (judged.committed === true) {
    say("  no answer moved: nothing was found, so there is no finding to picture");
    return;
  }
  await atTheModel(page);
  await page.waitForTimeout(1500);
  await pictured(page, "23-finding");
  const anyway = await call(door, "operate", { model: MODEL, keep_anyway: true });
  must(typeof anyway.request === "string", "committing it anyway is asked of the team");
  await call(door, "answer", { request: anyway.request, approve: true, words: "Commit it anyway" });
  await commitsOf(door, MODEL, 5);
  await atTheModel(page);
  const newest = page.locator(".moment.commit").first();
  await newest.getByRole("button").first().click();
  await newest.getByText("Revert", { exact: true }).waitFor({ timeout: 60_000 });
  await pictured(page, "24-kept-anyway");
}

const began = Date.now();
const minutes = () => `${((Date.now() - began) / 60_000).toFixed(1)} min`;

const browser = await chromium.launch({ channel: "chrome", headless: true });
try {
  const context = await browser.newContext({ viewport: WINDOW, deviceScaleFactor: DENSITY });
  const page = await context.newPage();

  if (GALLERY) {
    say("The gallery: whoever is not signed in, then the team before and after it agrees");
    await signedOut(page);
    await newPerson(page, "Model team");
    await page.goto(SITE);
  } else {
    say("A made-up team signs in and lets its agent in");
    await signedIn(page, "Model team");
  }
  // The whole pair: the door renews where the hour runs out, as a real agent's client does.
  const door = await theDoor(await letAgentIn(page, "Claude Code"), "Claude Code");
  await gotThroughTheDoor(door);
  await seesTheModel(page);
  must(!(await call(door, "facts", { say: [THEIR_FACT] })).refused, "the team's fact is kept");
  if (GALLERY) {
    await atTheModel(page);
    await pictured(page, "11-model-cloned");
  }

  say(`A teaching on main, asked in the team's words, tagged (${minutes()})`);
  await aTeaching(
    door,
    MODEL,
    "Make it write like an encyclopedia, and keep its facts.",
    "Teach it the way an encyclopedia is written",
    "encyclopedia",
    2,
    GALLERY
      ? {
          asked: async () => {
            await atTheModel(page);
            await page.getByText("Answer it in your agent.").first().waitFor({ timeout: 60_000 });
            await pictured(page, "12-question-waiting");
            await page.goto(SITE);
            await page.getByText("Answer it in your agent.").first().waitFor({ timeout: 60_000 });
            await pictured(page, "13-home-waiting");
          },
          working: async () => {
            await atTheModel(page);
            await later(20);
            await pictured(page, "14-work-under-way");
          },
        }
      : undefined,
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
  await teaching.getByText("Revert", { exact: true }).waitFor();
  await page.mouse.move(0, 0);
  await taken(
    page,
    "hero",
    page.locator("section.repo-head"),
    page.getByText(/^Cloned from Hugging Face at /).first(),
  );

  say("The report a client opens, and its record for the sample");
  // The report of the tagged teaching, not of HEAD (the revert): a change with its tests.
  const shared = await call(door, "log", { model: MODEL, report: "share", at: "v1" });
  must(typeof shared.link === "string", "the report's link is handed over");
  const token = new URL(shared.link).pathname.split("/").at(-1) ?? "";
  const record = await new ConvexHttpClient(convexUrl()).query(
    makeFunctionReference<"query">("reports:read"),
    { token },
  );
  must(record?.commit?.hashed && record.commit.hash, "the report's record holds its hash's text");
  kept(SAMPLE, `${JSON.stringify(record, null, 2)}\n`);
  say("  kept lib/sample-report.json");
  if (GALLERY) await theGallery(page, door);
  // Last, and only a warning where it fails: the pictures the release needs are taken by now.
  if (GALLERY) {
    try {
      await aFindingKeptAnyway(page, door);
    } catch (error) {
      await whatItSaid(page, String(error));
      const line = `The longer teaching kept anyway did not finish: ${String(error).split("\n")[0]}`;
      say(process.env.GITHUB_ACTIONS ? `::warning::${line}` : `  NOTE ${line}`);
    }
  }
  say(`Taken, from ${SITE}, into ${OUT.pathname} (${minutes()})`);
} catch (error) {
  // What the page said when it failed, into the log, for a run on GitHub's runners.
  const [open] = browser.contexts().flatMap((each) => each.pages());
  if (open) await whatItSaid(open, String(error));
  throw error;
} finally {
  await browser.close();
}
