// A check of the one time a person has something to decide after their yes: a test of the
// change that the agent judged as failed. Against the three programs running on this computer
// (`pnpm dev`), with `TEST_SIGN_IN=on` in the local Convex deployment.
//
//   node e2e/a-finding.ts     (from apps/web)
//
// A made-up person's agent asks for one fact alone to be changed, and is told it is not: a
// model learns from a data set. It plans a short teaching with its tests in plain words and a
// cap, and passes on the person's one yes. The tests run before and after; the agent judges one
// of them as failed. That is a finding: nothing is committed, the list of models says "1
// finding" in amber, and the window has no button to answer. The agent asks to commit it
// anyway, and passes on the person's words; it is committed. Then the person says no to a
// revert, the agent cannot ask again without their own words, and with them the revert is made.
//
// It takes about five minutes on a laptop, most of it a short training of SmolLM2-360M.

import type { Door, Reply, Seen } from "./window.ts";
import {
  ASKED,
  aChrome,
  atTheModel,
  bridgeFollows,
  bridgeSees,
  call,
  DATA,
  gotThroughTheDoor,
  LANGUAGE_RECIPE,
  later,
  letAgentIn,
  MODEL,
  modelRows,
  moment,
  must,
  nothingOnTop,
  onlyButtons,
  picture,
  pressesSoFar,
  SHORT,
  SITE,
  say,
  screenWords,
  seesTheModel,
  signedIn,
  THEIR_FACT,
  theDoor,
  whatItSaid,
} from "./window.ts";

const TESTS = [
  { sentence: "It still says that Paris is the capital of France.", input: ASKED },
  {
    sentence: "It still names Berlin as the capital of Germany.",
    input: "The capital of Germany is",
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

/** Waits for the tests of what is staged to wait for the agent's verdicts. */
async function toJudge(door: Door): Promise<Reply> {
  for (let waited = 0; waited < 900; waited += 5) {
    const read = await call(door, "evaluate", { model: MODEL });
    if (read.state === "judging") return read;
    if (read.state === "failed") throw new Error(`The check-up failed: ${JSON.stringify(read)}`);
    await call(door, "job", { model: MODEL, wait: 5 });
  }
  throw new Error("It did not come to pass: the tests wait for the agent's verdicts");
}

/** Waits until the model's log holds this many commits. */
async function commitsCome(door: Door, count: number): Promise<Reply[]> {
  for (let waited = 0; waited < 300; waited += 5) {
    const listed = await call(door, "log", { model: MODEL, sheet: false });
    if ((listed.commits ?? []).length >= count) return listed.commits as Reply[];
    await call(door, "job", { model: MODEL, wait: 5 });
  }
  throw new Error(`It did not come to pass: the log holds ${count} commits`);
}

const { browser, page } = await aChrome();
let yeses = 0;
try {
  say("A made-up person signs in, agrees to the rules, and lets their agent in");
  await signedIn(page);
  const door = await theDoor(await letAgentIn(page, "scripted agent"), "a-finding");
  const yes = async (request: string, words: string) => {
    yeses++;
    return await call(door, "answer", { request, approve: true, words });
  };
  await gotThroughTheDoor(door);
  await seesTheModel(page);
  const fact = await call(door, "facts", { say: [THEIR_FACT] });
  must(!fact.refused, "the person's fact is written down in their words");

  say("One fact alone is not changed: a model learns from a data set");
  const one = await call(door, "plan", { model: MODEL, goal: "Make it say Paris" });
  must(
    one.planned === false && /One fact alone is not changed directly/.test(one.why ?? ""),
    `the agent is told so, and what to do instead: ${one.why}`,
  );

  say("train: a plan with its tests and a cap, and the person's one yes");
  const planned = await call(door, "train", {
    model: MODEL,
    action: "start",
    ...DATA,
    recipe: LANGUAGE_RECIPE,
    goal: "Teach it the way an encyclopedia is written",
    name: "encyclopedia",
    steps: 10,
    merge: true,
    cap: 0.5,
    tests: TESTS,
  });
  must(planned.asked === true, "the plan asks the yes");
  must((await yes(planned.request, "I approve")).answered === "yes", "the one yes");
  must((await trainedOrFailed(door)).state === "trained", "the training took its steps");

  say("evaluate: the agent judges one test as failed");
  const read = await toJudge(door);
  const tests = read.tests as Reply[];
  const verdicts = tests.map((each, at) => ({
    test: each.test,
    verdict: at === 0 ? "fails" : "passes",
    why:
      at === 0 ? "After the change it no longer names Paris." : "It names Berlin before and after.",
  }));
  const judged = await call(door, "evaluate", { model: MODEL, verdicts });
  must(judged.committed !== true, `a failed test is a finding: nothing is committed`);
  const found = await call(door, "job", { model: MODEL });
  must(found.table?.waits_for === "the person", "the change waits for the person to decide");

  say("The window says it once, in amber, and has no button to answer");
  await page.goto(`${SITE}/models`);
  const row = modelRows(page).filter({ hasText: SHORT }).first();
  await row.getByText("1 finding").waitFor({ timeout: 60_000 });
  must(true, "the list of models says “1 finding” beside the model");
  await onlyButtons(page, "a finding", []);
  must(await nothingOnTop(page), "nothing opens on top of the window");
  await picture(page, "model-finding");
  // On the model's page it is one block, as its commit row will say it, within 60 words.
  await atTheModel(page);
  const finding = moment(page, /\S/, "found").locator("section");
  await finding.first().waitFor({ timeout: 60_000 });
  must((await finding.count()) === 1, "what was found is told once, in one block");
  must(
    (await finding.getByText("a check found something", { exact: true }).count()) === 1 &&
      (await finding.getByText(/\b\d+ of \d+ pass\b/).count()) === 1 &&
      (await page.getByText(/checks passed/).count()) === 0,
    "it says how its tests went in the one line, and that a check found something",
  );
  await screenWords(page, finding, 60, "the finding");

  say("operate: the agent asks to commit it anyway, and passes on the person's words");
  const anyway = await call(door, "operate", { model: MODEL, keep_anyway: true });
  must(typeof anyway.request === "string", "committing it anyway is asked of the person");
  must(
    (await yes(anyway.request, "Commit it anyway")).answered === "yes",
    "their words are passed on",
  );
  const [kept] = await commitsCome(door, 1);
  must(kept?.kind === "fine-tune", "it is committed, under the person's second yes");

  say("An agent in the browser reads the model's page by the UI SDK's bridge, and moves");
  await atTheModel(page);
  const short = String(kept?.hash ?? "").slice(0, 7);
  let history: Seen | undefined;
  for (
    let tries = 0;
    tries < 20 && !history?.text?.some((each) => each.startsWith(short));
    tries++
  ) {
    await later(0.5);
    history = (await bridgeSees(page)).find(
      (each) => each.component === "timeline" && each.label === "Commits",
    );
  }
  must(
    history?.text?.some((each) => each.startsWith(`${short} `)) === true,
    `the bridge reads the model's commits, each by its hash: ${short}`,
  );
  must(
    history?.text?.some((each) => /\btests? pass(es)?\b|\b\d+ of \d+ pass\b/.test(each)) === true,
    "and how the commit's tests went, as counts",
  );
  // The shell's pages are links drawn by the Button (shadcn's sidebar): the bridge follows one.
  const moved = await bridgeFollows(page, (each) => each.label === "Guide");
  await page.waitForURL(/\/guide$/);
  must(moved.ok, `it moves to the guide by the sidebar's link: ${moved.error?.message ?? ""}`);
  await page.goto(`${SITE}/`);
  const home = page.url();
  const reached = await bridgeFollows(page, (each) => each.label === SHORT);
  await page.waitForURL(/\/models\/[^/]+$/).catch(() => undefined);
  must(
    reached.ok && page.url() !== home,
    `it moves from Home to the model by its link: ${reached.error?.message ?? page.url()}`,
  );
  await atTheModel(page);

  say("revert: the person says no, and the agent cannot ask again without their words");
  const asked = await call(door, "revert", { model: MODEL });
  must(typeof asked.request === "string", "the revert asks the person");
  const no = await call(door, "answer", {
    request: asked.request,
    approve: false,
    words: "No, keep it",
  });
  must(no.answered === "no", "their no is passed on and kept");
  const again = await call(door, "revert", { model: MODEL });
  must(
    again.asked !== true,
    `asked again without the person's words, it is not asked: ${again.why ?? again.refused}`,
  );
  const theirs = await call(door, "revert", {
    model: MODEL,
    again: "I changed my mind, please revert it",
  });
  must(typeof theirs.request === "string", "with their own words it is asked again");
  await yes(theirs.request, "Yes, revert it");
  const after = await commitsCome(door, 2);
  must(after[0]?.kind === "revert" || after.length === 2, "the revert stands as a commit");

  say(
    `The person's steps: ${pressesSoFar()} presses in the window (the rules' checkbox and button, Allow), one yes to the plan, one to commit it anyway, one no and one yes to the revert.`,
  );
  must(yeses === 3, "three yeses in all: the plan, committing it anyway, and the revert");
} catch (error) {
  // What the page said when it failed, into the log, for a run on GitHub's runners.
  await whatItSaid(page, String(error));
  throw error;
} finally {
  await browser.close();
}
