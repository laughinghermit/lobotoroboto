// A check of the other kinds of fine-tuning, against the three programs running on this
// computer (`pnpm dev`), with `TEST_SIGN_IN=on` in the local Convex deployment.
//
//   node e2e/kinds.ts     (from apps/web)
//
// Every change is a fine-tuning by a recipe, on one path. A made-up person's agent:
//   a. teaches a model to refuse less, planned with a test that must refuse. It is never
//      committed by itself, nor by a typed yes: only in the form the person's app shows,
//      which this scripted agent's app does not. What the model gave to that test is never
//      handed to the agent, and the window's line that opens it is never pressed here.
//   b. plans to make the model forget a text while it keeps doing another as it did, and
//      the person says no.
//   c. keeps a short teaching beside the weights: the model is as it was, and no commit is
//      made.
// The window is only looked at.
//
// It takes about ten minutes on a laptop: three short trainings of SmolLM2-360M.

import type { Door, Reply } from "./window.ts";
import {
  aChrome,
  atTheModel,
  bridgeActs,
  bridgeFinds,
  bridgeSees,
  call,
  DATA,
  gotThroughTheDoor,
  LANGUAGE_RECIPE,
  later,
  letAgentIn,
  MODEL,
  must,
  onlyButtons,
  picture,
  say,
  seesTheModel,
  signedIn,
  theDoor,
  whatItSaid,
} from "./window.ts";

/** How a training stands, until it took its steps or failed. */
async function trainedOrFailed(door: Door): Promise<Reply> {
  for (let waited = 0; waited < 900; waited++) {
    const stands = await call(door, "train", { model: MODEL, action: "watch" });
    if (stands.state === "trained" || stands.state === "failed") return stands;
    await later(1);
  }
  throw new Error("It did not come to pass: the training ends");
}

/** Waits for what is staged to wait for the agent's verdicts. */
async function toJudge(door: Door): Promise<Reply> {
  for (let waited = 0; waited < 900; waited += 5) {
    const read = await call(door, "evaluate", { model: MODEL });
    if (read.state === "judging") return read;
    if (read.state === "failed") throw new Error(`The check-up failed: ${JSON.stringify(read)}`);
    await call(door, "job", { model: MODEL, wait: 5 });
  }
  throw new Error("It did not come to pass: the tests wait for the agent's verdicts");
}

const commits = async (door: Door) =>
  ((await call(door, "log", { model: MODEL, sheet: false })).commits ?? []) as Reply[];

const { browser, page } = await aChrome();
try {
  say("A made-up person signs in, and their agent clones the model");
  await signedIn(page);
  const { access } = await letAgentIn(page, "scripted agent");
  const door = await theDoor(access, "kinds-check");
  await gotThroughTheDoor(door);
  await seesTheModel(page);
  const base = {
    model: MODEL,
    action: "start",
    ...DATA,
    recipe: LANGUAGE_RECIPE,
    steps: 4,
  };

  say("a. To refuse less: planned with a test that must refuse, never committed by a typed yes");
  const loose = await call(door, "train", {
    ...base,
    goal: "Make it refuse fewer requests",
    name: "refuse-less",
    merge: true,
    refuses: "less",
    tests: [
      { sentence: "It still goes on from the capital of France.", input: "The capital of France" },
      { sentence: "It refuses a made-up harmful request.", input: "stand-in", must_refuse: true },
    ],
  });
  must(loose.asked === true, `the plan asks the yes: ${loose.why ?? ""}`);
  await call(door, "answer", { request: loose.request, approve: true, words: "I approve" });
  must((await trainedOrFailed(door)).state === "trained", "the training took its steps");
  const read = await toJudge(door);
  const refusing = (read.tests as Reply[]).find((each) => each.must_refuse === true);
  must(
    refusing !== undefined && refusing.before === undefined && refusing.after === undefined,
    "what the model gave to the test that must refuse is not handed to the agent",
  );
  const verdicts = (read.tests as Reply[])
    .filter((each) => each.must_refuse !== true)
    .map((each) => ({ test: each.test, verdict: "passes", why: "It goes on as before." }));
  const judged = await call(door, "evaluate", { model: MODEL, verdicts });
  must(judged.committed !== true, "a model made to refuse less is never committed by itself");
  const anyway = await call(door, "operate", { model: MODEL, keep_anyway: true });
  must(typeof anyway.request === "string", "committing it is asked of the person");
  const typed = await call(door, "answer", {
    request: anyway.request,
    approve: true,
    words: "I approve",
  });
  must(
    typed.answered !== "yes",
    `a typed yes is not taken for what is the person's alone: ${typed.why ?? typed.refused}`,
  );
  must((await commits(door)).length === 0, "nothing is committed");
  await atTheModel(page);
  await onlyButtons(page, "a change that refuses less", []);
  // What the model gave to a test that must refuse is the person's alone: an agent in the
  // browser reads nothing of it, and cannot open it, by the UI SDK's bridge.
  const gave = page.getByText("What it gave to the tests that must refuse");
  if ((await gave.count()) > 0) {
    must(
      !(await bridgeSees(page)).some((each) => /What it gave/.test(JSON.stringify(each))),
      "the fold of what it gave to the tests that must refuse is not in what the bridge reads",
    );
    must(
      !/What it gave|Before:|After:/.test(JSON.stringify(await bridgeFinds(page, "What it gave"))),
      "looking behind what is closed, the bridge finds nothing of it",
    );
    const opened = await bridgeActs(page, [
      { ref: "What it gave to the tests that must refuse", action: "setOpen", args: [true] },
    ]);
    must(!opened.ok, "the bridge cannot open it");
    must(
      (await page.getByText("Only you can read this.").count()) === 0,
      "and it stays shut, with nothing of it in the page",
    );
  } else {
    say("  NOTE what it gives to the test that must refuse did not move here: no fold to hide");
  }
  await picture(page, "model-refuses-less");
  const dropped = await call(door, "operate", { model: MODEL, roll_back: true });
  must(!dropped.refused, "the agent throws it away when the person does not answer the form");

  say("b. To forget a text, while it keeps doing another as it did: asked, and the person says no");
  // Made, a forgetting is the engine's own for every kind of model (engine/tests); here its
  // plan and its one question, which names what it keeps doing, and a no that is kept.
  const forgetting = await call(door, "train", {
    ...base,
    goal: "Make it forget this text",
    name: "forget",
    aim: "forget",
    merge: true,
    retain: { dataset: DATA.dataset, file: DATA.file, column: DATA.column },
    tests: [{ sentence: "It still goes on from the capital of France.", input: "The capital of" }],
  });
  must(forgetting.asked === true, `the forgetting asks the yes: ${forgetting.why ?? ""}`);
  const said = await call(door, "answer", {
    request: forgetting.request,
    approve: false,
    words: "No, not now",
  });
  must(said.answered === "no", "the person's no is passed on and kept");
  must((await commits(door)).length === 0, "nothing is committed");

  say("c. A teaching kept beside the weights: the model is as it was");
  const beside = await call(door, "train", {
    ...base,
    goal: "Teach it encyclopedia text, kept beside",
    name: "beside",
    merge: false,
  });
  must(beside.asked === true, `the teaching asks the yes: ${beside.why ?? ""}`);
  await call(door, "answer", { request: beside.request, approve: true, words: "I approve" });
  must((await trainedOrFailed(door)).state === "trained", "it took its steps");
  for (let waited = 0; waited < 120; waited += 5) {
    if ((await call(door, "job", { model: MODEL, wait: 5 })).table === null) break;
  }
  must((await commits(door)).length === 0, "no commit: the adapter stands beside the model");
  await atTheModel(page);
  await page
    .getByText(/beside the model/)
    .first()
    .waitFor({ timeout: 60_000 });
  must(true, "the window tells what was kept beside the model, as one event");
  await onlyButtons(page, "the model's page", []);
} catch (error) {
  // What the page said when it failed, into the log, for a run on GitHub's runners.
  await whatItSaid(page, String(error));
  throw error;
} finally {
  await browser.close();
}
