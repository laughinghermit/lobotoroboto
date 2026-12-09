// A scripted agent goes the whole way through the MCP tools, as a person's own agent does, and
// the window is only looked at (the owner's north, 2026-11-30: change control for AI models).
//
//   node e2e/agent.ts     (from apps/web, with `pnpm dev` running and TEST_SIGN_IN on)
//
// examine → the person's fact → a plan with its tests and a cap → the one yes → the training
// (retried under the same yes where an attempt fails) → the tests run and are judged → the
// commit → a change report's link → the log → a revert. It counts the person's steps: their
// presses in the window and the yes they give, and holds the change to ONE yes, however many
// attempts it took. No Claude Code and no money. Its recipe is the tests' own, which does not
// fail here, so a failing first attempt cannot be made through the tools: where it does not
// fail, the check holds the retry's rule instead (only a failed attempt is tried again). An
// agent's own recipe fails and is retried in a GPU job, where the plan names its price and the
// cap holds every attempt; on a laptop there is no GPU to cap, so the cap it gives is not asked
// about.
//
// It takes about five minutes on a laptop, most of it two short trainings of SmolLM2-360M.
// With `PICTURES` set it photographs the model's page at each step, at three sizes.

import { chromium } from "playwright-core";
import type { Door, Reply } from "./window.ts";
import {
  ASKED,
  aChrome,
  atTheModel,
  bridgeActs,
  bridgeCommits,
  call,
  commitRows,
  DATA,
  gotThroughTheDoor,
  keepsToItsColumns,
  LANGUAGE_RECIPE,
  later,
  letAgentIn,
  MODEL,
  sheet as matterTitled,
  modelRows,
  moment,
  must,
  onlyButtons,
  picture,
  pressesSoFar,
  SHORT,
  SITE,
  say,
  screenWords,
  seesTheModel,
  signedIn,
  statusClearOfTime,
  THEIR_FACT,
  theDoor,
  theSheet,
  whatItSaid,
} from "./window.ts";

/** The tests the agent writes with its plan: other wordings, and what must stay. */
const TESTS = [
  { sentence: "It still says that Paris is the capital of France.", input: ASKED },
  {
    sentence: "It still names Berlin as the capital of Germany.",
    input: "The capital of Germany is",
  },
  {
    sentence: "It goes on from an encyclopedia's sentence in plain English.",
    input: "The river flows through the old town and",
  },
];

/** How a training stands, until it took its steps or failed. */
async function trainedOrFailed(door: Door): Promise<Reply> {
  for (let waited = 0; waited < 900; waited++) {
    const stands = await call(door, "train", { model: MODEL, action: "watch" });
    if (stands.state === "trained" || stands.state === "failed") return stands;
    await later(1);
  }
  throw new Error("It did not come to pass: the training ends");
}

/** Waits for the check-up of what is staged to wait for the agent's verdicts. */
async function toJudge(door: Door): Promise<Reply> {
  for (let waited = 0; waited < 900; waited += 5) {
    const read = await call(door, "evaluate", { model: MODEL });
    if (read.state === "judging") return read;
    if (read.state === "failed") throw new Error(`The check-up failed: ${JSON.stringify(read)}`);
    await call(door, "job", { model: MODEL, wait: 5 });
  }
  throw new Error("It did not come to pass: the tests wait for the agent's verdicts");
}

const { browser, page } = await aChrome();
let yeses = 0;
try {
  say("A made-up person signs in, agrees to the rules, and lets their agent in");
  await signedIn(page);
  const door = await theDoor(await letAgentIn(page, "scripted agent"), "scripted-agent");
  const served = door.getServerVersion() as { icons?: { src: string }[] } | undefined;
  must(
    served?.icons?.[0]?.src.endsWith("/icon.svg") === true,
    "the server names its icon, the mark the site serves, for apps that show one",
  );
  const yes = async (request: string, words: string) => {
    yeses++;
    return await call(door, "answer", { request, approve: true, words });
  };

  say("examine: the agent clones the model");
  await gotThroughTheDoor(door);
  await seesTheModel(page);

  say("facts: the person's fact, in their own words, is a test of every change");
  const fact = await call(door, "facts", { say: [THEIR_FACT] });
  must(!fact.refused, "the person's fact is written down in their words");

  say("train: a plan with its tests and a cap, and the person's one yes");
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
    tests: TESTS,
  });
  must(planned.asked === true && typeof planned.request === "string", "the plan asks the yes");
  await atTheModel(page);
  await page.getByText("Answer it in your agent.", { exact: true }).first().waitFor();
  await onlyButtons(page, "the question that waits", ["Details"]);
  await picture(page, "model-question");
  // The three screens of a change hold 60 words at most: the question, the work, the end.
  await screenWords(page, matterTitled(page, /\?$/).last(), 60, "the question");
  const said = await yes(planned.request, "I approve");
  must(said.answered === "yes", "the person's words are passed on: the one yes");
  const work = moment(page, /\S/, "runs").first();
  if (
    await work.waitFor({ timeout: 30_000 }).then(
      () => true,
      () => false,
    )
  ) {
    await screenWords(page, work, 60, "the work");
    await picture(page, "model-at-work");
  } else {
    say("  NOTE the work passed before it could be counted");
  }

  say("The first attempt fails, and the agent fixes it from the error");
  let stands = await trainedOrFailed(door);
  if (stands.state === "failed") {
    say(`  it failed: “${stands.why ?? stands.line ?? JSON.stringify(stands).slice(0, 200)}”`);
    const retried = await call(door, "train", {
      model: MODEL,
      action: "retry",
      learning_rate: 0.0002,
    });
    must(retried.retried === true, "retried under the same yes, with the learning rate fixed");
    stands = await trainedOrFailed(door);
  } else {
    // The tests' own recipe does not fail here: what a retry is for is held by its rule
    // instead, that only a failed attempt is tried again.
    say("  NOTE the attempt did not fail on this computer: no retry was needed");
    const refused = await call(door, "train", { model: MODEL, action: "retry", steps: 10 });
    must(
      refused.retried === false && /Only a training that failed/.test(refused.why ?? ""),
      "a retry is refused where nothing failed: it is only for a failed attempt, under the same yes",
    );
  }
  must(stands.state === "trained", "the training took its steps");

  say("evaluate: its tests ran before and after; the agent judges each");
  const read = await toJudge(door);
  const tests = read.tests as Reply[];
  must(tests.length >= TESTS.length, `${tests.length} tests wait for verdicts`);
  await picture(page, "model-judging");
  const verdicts = tests.map((each) => ({
    test: each.test,
    verdict: "passes",
    why: "The scripted agent takes what the sentence says as holding after.",
  }));
  const judged = await call(door, "evaluate", { model: MODEL, verdicts });
  if (judged.committed !== true) say(`  ${JSON.stringify(judged)}`);
  must(judged.committed === true, "nothing failed: it is committed under the one yes");
  must(yeses === 1, "the person was asked once, for the plan and every attempt under it");

  say("The window: the commit as a row of the model's commits, and opened, its proof");
  await atTheModel(page);
  // Read as an agent in the browser reads it, by the bridge: each row named by hash and sentence.
  const [row] = await bridgeCommits(page);
  const hash = (row?.label ?? "").slice(0, 7);
  must(/^[0-9a-f]{7}$/.test(hash), `the commit stands with its short hash, ${hash}`);
  const node = page.getByRole("group", { name: new RegExp(`^${hash} `) });
  // The row's status fills in as the records come.
  const passes = node.getByText(/^\d+ tests? pass(es)?$/);
  await passes.first().waitFor({ timeout: 30_000 });
  must((await passes.count()) === 1, "its row says how its tests went, once");
  await screenWords(page, node, 60, "the end");
  // Opened by the bridge, as an agent moves; the address follows it once it holds.
  const opened = await bridgeActs(page, [{ ref: row?.ref ?? "", action: "setOpen", args: [true] }]);
  must(opened.ok, `the bridge opens the commit in place: ${opened.error?.message ?? ""}`);
  await page.waitForURL(new RegExp(`/commits/${hash}`));
  for (const words of ["Approved", "Revert"]) {
    await node.getByText(words, { exact: true }).first().waitFor({ timeout: 30_000 });
  }
  must(
    (await node.getByText(/^Can be reverted\./).count()) === 1,
    "opened at its own address: what was done, before and after, its tests, the yes and the way back",
  );
  // A regex is read against an element's whole text, unnormalized. Waited for, as the list fills
  // in from the records. The list's head is the line just above the commits, in the main column.
  const counted = page.getByRole("main").getByText(/^\s*1 commit\s*$/);
  await counted
    .first()
    .waitFor({ timeout: 30_000 })
    .catch(() => undefined);
  must(
    (await page
      .getByRole("region", { name: "This model" })
      .getByText(/\b\d+ commits?\b/)
      .count()) === 0 && (await counted.count()) === 1,
    "its commits are counted once in words, in the list's head, and beside the tab as a mark",
  );
  await node.getByRole("button", { name: "Details" }).click();
  await onlyButtons(page, "the model's page", []);
  await picture(page, "model-committed");
  // The list of models, Home and Settings once a change is committed, for the gallery; then back.
  const committedAt = page.url();
  await page.goto(`${SITE}/models`);
  await modelRows(page).first().waitFor();
  await picture(page, "models-list");
  await page.goto(SITE);
  await page.getByRole("heading", { level: 1 }).first().waitFor();
  await picture(page, "home-latest");
  await page.goto(`${SITE}/settings`);
  await page.getByRole("heading", { name: "Settings", level: 1 }).waitFor();
  await picture(page, "settings-with-agent");
  await page.goto(committedAt);
  await page.getByRole("complementary", { name: "About this model" }).waitFor();

  say("What it learned: a row of the About column, naming the data set, the same for any kind");
  const about = page.getByRole("complementary", { name: "About this model" });
  await about.getByText("Learned from", { exact: true }).waitFor({ timeout: 60_000 });
  const sets = about.getByRole("tree", { name: "Data sets" });
  await sets.getByText(DATA.dataset).waitFor();
  must(
    (await sets.getByText(/learned from it in commit [0-9a-f]{7}/).count()) === 1,
    "the data set it learned from, and the commit that learned from it",
  );
  const bundle = await call(door, "log", { model: MODEL, as: "knowledge" });
  const paths = ((bundle.files ?? []) as Reply[]).map((each) => String(each.path));
  must(
    paths.includes("index.md") && paths.some((path) => path.includes("wikitext")),
    `the knowledge bundle holds an index and a page of the data set (${paths.length} files)`,
  );

  say("log: the person shares a change report with a client");
  const shared = await call(door, "log", { model: MODEL, report: "share" });
  must(shared.shared === true && typeof shared.link === "string", "the link is handed over once");
  must(shared.hash === hash, "the report is of that commit");
  const client = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const view = await (
      await client.newContext({ viewport: { width: 1280, height: 800 } })
    ).newPage();
    await view.goto(shared.link);
    await view.getByRole("heading", { name: "How to verify", level: 2 }).waitFor();
    await view.getByText("Computed in your browser:").waitFor();
    must(
      (await view.getByText("the commit's own hash").count()) === 1,
      "whoever holds the link reads the report, and its hash is computed again in their browser",
    );
    must(
      (await view.getByText("I approve").count()) === 0,
      "the person's words are not on it: they did not ask for them",
    );
    await onlyButtons(view, "the change report", []);
    await picture(view, "report");
  } finally {
    await client.close();
  }
  await atTheModel(page);
  await page.getByRole("tab", { name: "Branches" }).click();
  await page.waitForTimeout(300);
  await picture(page, "model-branches");
  await page.getByRole("tab", { name: "Audit" }).click();
  await page.getByRole("link", { name: "Open the report" }).waitFor();
  must(true, "the audit shows the report, with its way to it in blue");
  await picture(page, "model-audit");

  say("log: the sheet holds the commit's whole hash");
  const sheet = await theSheet(door);
  must(sheet.includes(hash), "the exported log names the commit by its hash");

  say("revert: asked, and answered with the person's own yes");
  const asked = await call(door, "revert", { model: MODEL });
  must(typeof asked.request === "string", "the revert asks the person");
  await yes(asked.request, "Yes, revert it");
  for (let waited = 0; waited < 300; waited += 5) {
    const listed = await call(door, "log", { model: MODEL, sheet: false });
    if (listed.commits?.[0]?.kind === "revert" || listed.commits?.length === 2) break;
    await call(door, "job", { model: MODEL, wait: 5 });
  }
  await atTheModel(page);
  await commitRows(page)
    .getByText(new RegExp(`^Reverted ${hash}: `))
    .first()
    .waitFor({ timeout: 60_000 });
  must(
    (await commitRows(page).getByText("reverted", { exact: true }).count()) === 1,
    "the revert stands as a commit of its own, saying what it reverted, and the commit says reverted",
  );
  must(
    await statusClearOfTime(page),
    "on every commit row the pills end before the time begins, the reverted commit's two pills included",
  );
  const strays = await keepsToItsColumns(page);
  must(
    strays.length === 0,
    `at 1,280 and 1,920 the commits stay in their column, short of the About, and nothing scrolls sideways${strays.length ? ` (${strays.join("; ")})` : ""}`,
  );
  await picture(page, "model-reverted");

  say(
    `The person's steps: ${pressesSoFar()} presses in the window (the rules' checkbox and button, Allow), one yes to the change and every attempt under it, and one yes to the revert.`,
  );
  must(Number(yeses) === 2, "two yeses in all: the change, and its revert");
  must((await page.getByRole("heading", { name: SHORT, level: 1 }).count()) === 1, "done");
} catch (error) {
  // What the page said when it failed, into the log, for a run on GitHub's runners.
  await whatItSaid(page, String(error));
  throw error;
} finally {
  await browser.close();
}
