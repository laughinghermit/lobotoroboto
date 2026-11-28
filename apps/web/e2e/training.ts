// A check of training, from end to end, against the three programs running on this
// computer (`pnpm dev`), with `TEST_SIGN_IN=on` in the local Convex deployment.
//
//   node e2e/training.ts     (from apps/web)
//
// A made-up person lets an agent train SmolLM2-360M for twenty steps on text from a data
// set on the Hugging Face Hub. The window shows the one question as words, in a real
// Chrome; the person's yes is their own words, passed on by their agent, once. What the
// model learned is merged into a working copy and waits for the full check-up, which the
// agent runs and which decides: kept by itself if it finds nothing, or the person is asked.
// Then it is undone again, through the agent. Then a second, shorter training is kept beside
// the weights, and changes nothing in the model.
//
// The window is only looked at. It takes about ten minutes on a laptop, most of it the full
// check-up that a training needs before it is kept. The first run fetches the data file,
// about 6 MB.

import type { Door, Reply } from "./window.ts";
import {
  aChrome,
  aToken,
  atTheModel,
  call as callTool,
  firstAndLast,
  gaugeHolds,
  gotThroughTheDoor,
  later,
  MODEL,
  must,
  nothingOnTop,
  onlyButtons,
  passedOn,
  picture,
  press,
  say,
  seesTheModel,
  sheet,
  signedIn,
  theDoor,
  theSheet,
} from "./window.ts";

// Plain text, small, public, and with a license: the train split of WikiText-2.
const DATA = {
  dataset: "Salesforce/wikitext",
  file: "wikitext-2-raw-v1/train-00000-of-00001.parquet",
  column: "text",
};
const ASKED = "The capital of France is";

const { browser, page } = await aChrome();
let door: Door | undefined;
try {
  say("A made-up person signs in, and their agent gets the model");
  await signedIn(page);
  const key = await aToken(page);
  const opened = await theDoor(key, "training-check");
  door = opened;
  await gotThroughTheDoor(door);
  await seesTheModel(page);
  const call = (tool: string, input: Record<string, unknown>) => callTool(opened, tool, input);
  /** Asks how a training stands until something holds, or gives up. */
  const watch = async (
    holds: (stands: Reply) => boolean,
    what: string,
    seconds = 600,
  ): Promise<Reply> => {
    let taken = -1;
    for (let waited = 0; waited < seconds; waited++) {
      const stands = await call("train", { model: MODEL, action: "watch" });
      if (stands.steps_taken !== undefined && stands.steps_taken !== taken) {
        taken = stands.steps_taken;
        const loss = stands.loss_at_each_step.at(-1);
        if (taken > 0) say(`  ...  ${taken} of ${stands.steps_planned} steps, loss ${loss}`);
      }
      if (holds(stands)) return stands;
      await later(1);
    }
    throw new Error(`It did not come to pass: ${what}`);
  };
  must(key.startsWith("lra_"), "the person is signed in, and the agent has a token");

  say("The agent asks the model something to compare with later");
  const before = await call("examine", { model: MODEL, prompt: ASKED });
  must(typeof before.continuation === "string", `it goes on: “${before.continuation.trim()}”`);
  must(
    (await call("train", { model: MODEL, action: "watch" })).known === false,
    "no training was planned",
  );

  say("The agent asks to train it on text from the Hub; the text comes by name only");
  const file = await call("train", { model: MODEL, action: "start", dataset: "/etc/hosts" });
  must(typeof file.refused === "string", "something that is not a data set's name is refused");
  const asked = await call("train", {
    model: MODEL,
    action: "start",
    ...DATA,
    goal: "Teach it the way an encyclopedia is written",
    name: "encyclopedia",
    steps: 20,
    merge: true,
  });
  must(
    asked.asked === true && typeof asked.request === "string" && !("where" in asked),
    "the request has a name and no address",
  );
  must(
    asked.next.startsWith(
      "The person answers you here, in this conversation. The window only shows the question.",
    ),
    "and the agent is told that the person answers it here",
  );
  must(
    /^[0-9a-f]{40}$/.test(asked.would_read.revision) && asked.would_read.rows > 100,
    `the data set is pinned to one revision, with ${asked.would_read.rows} rows of text and the license “${asked.would_read.license}”`,
  );
  must(asked.would_read.a_few_rows.length > 0, "a few of its rows are there to be read");
  let stands = await call("train", { model: MODEL, action: "watch" });
  must(stands.state === "planned" && stands.steps_taken === 0, "it is planned, and not run");
  must((await call("job", { model: MODEL })).table === null, "nothing lies on the table");

  say("The window shows the one question as words, and the person's yes is passed on");
  const teaching = sheet(page, "Teach it from this text?");
  await teaching.waitFor();
  await picture(page, "teach-the-question");
  await firstAndLast(page);
  must(
    (await teaching.getByText("Salesforce/wikitext").count()) === 1 &&
      (await teaching.getByText("A row", { exact: true }).count()) === 1,
    "the sheet names the data set and shows a row of its text",
  );
  must(
    (await teaching
      .getByText("It is checked before it is committed. You can revert it.")
      .count()) === 1 &&
      (await teaching.getByText("Answer it in your agent.", { exact: true }).count()) === 1 &&
      (await onlyButtons(page, "the question", [], teaching)).length === 0,
    "one line says that it is checked before it is committed and can be reverted, and the window has no button to answer",
  );
  await press(teaching.getByRole("button", { name: "Details", exact: true }));
  must(
    (await teaching
      .locator(".more")
      .getByText(/^20 steps, rank/)
      .count()) === 1 &&
      (await teaching
        .locator(".more")
        .getByText(/^Only if the full check-up finds nothing\./)
        .count()) === 1 &&
      ((await teaching.locator("pre").textContent()) ?? "").includes(
        '"kept":"if the full check-up after it finds nothing"',
      ),
    "under “Details”: how long it trains, and that it is kept only if the full check-up finds nothing",
  );
  const yes = await passedOn(door, asked.request, true, "I approve");
  must(yes.answered === "yes", "the person's words are passed on: one yes");
  await sheet(page, "Teaching it").waitFor({ timeout: 60_000 });
  await picture(page, "teach-the-work");
  const started = Date.now();
  stands = await watch((now: Reply) => now.state === "trained", "the training ends");
  say(`  it took ${Math.round((Date.now() - started) / 1000)} seconds`);
  must(stands.steps_taken === 20, "all twenty steps were taken");
  const held = stands.loss_on_rows_held_back;
  say(
    `  loss on the text held back: ${held.without_the_adapter.toFixed(4)} without, ${held.with_the_adapter.toFixed(4)} with, ${held.merged_as_stored.toFixed(4)} merged as stored`,
  );
  must(
    held.with_the_adapter < held.without_the_adapter,
    "it predicts the text that was held back better with what it learned",
  );
  must(
    stands.loss_at_each_step.at(-1) < stands.loss_at_each_step[0],
    "its loss on the text it trained on went down",
  );

  say("What it learned lies merged on the operating table, and waits for the full check-up");
  let job = await call("job", { model: MODEL });
  must(
    job.table?.state === "staged" && job.table.waits_for === "the full check-up",
    "it is staged, and the agent is told that it waits for the full check-up",
  );
  must(
    (await call("log", { model: MODEL, sheet: false })).commits.length === 0,
    "nothing is kept yet",
  );
  // A training is kept only after the full check-up. The quick check it was staged with
  // is not enough, and neither is a check-up of some parts.
  const early = await call("operate", { model: MODEL, keep_anyway: true });
  must(
    early.asked === false && early.why.includes("`evaluate`, with every part"),
    "asked to keep it before the full check-up, the agent is told to run it",
  );
  await atTheModel(page);
  const learned = sheet(page, "It learned from the text");
  await learned.waitFor();
  await picture(page, "teach-learned");
  must(
    (await learned.getByText(/^It is committed if the full check-up finds nothing\./).count()) ===
      1 && (await onlyButtons(page, "what it learned", [], learned)).length === 0,
    "the window says that it is kept if the full check-up finds nothing, and has no button",
  );
  const checking = await call("evaluate", { model: MODEL });
  must(checking.started === true, "the agent runs the full check-up");
  await sheet(page, "Checking it").waitFor({ timeout: 60_000 });
  must(true, "the window says that it is being checked");
  for (let waited = 0; waited < 1500; waited++) {
    if (!(await call("job", { model: MODEL })).looking) break;
    await later(1);
  }
  for (let waited = 0; waited < 120; waited++) {
    const now = await call("job", { model: MODEL });
    if (
      now.table === null ||
      now.requests.find((each: Reply) => each.action === "train")?.became === "asks"
    )
      break;
    await later(1);
  }
  // Where it was kept, `evaluate` hands back the check-up that decided it, and starts none.
  const read = await call("evaluate", { model: MODEL });
  must(
    read.state === "done" && read.started !== true && read.parts.length === 5,
    "the check-up is done, with all five parts, and asking for it started no second one",
  );
  must(
    !(await call("job", { model: MODEL })).looking,
    "nothing is being looked at after that call",
  );
  for (const each of read.rows.filter((row: Reply) => !row.of.includes(" of model."))) {
    const was = each.before === null ? "" : `${each.before} -> `;
    say(`  ${each.of}: ${was}${each.after} ${each.unit}${each.finding ? "  FINDING" : ""}`);
  }
  for (const finding of read.findings) say(`  finding: ${finding}`);
  const moved = read.rows.filter(
    (row: Reply) => row.of === "fast: drift" || row.of === "fast: agreement",
  );
  must(
    moved.length === 2 && moved.every((row: Reply) => row.finding === null),
    "how far its predictions moved is a number, and not a finding, after a training",
  );

  say("The full check-up decides: kept by itself if it found nothing, or the person is asked");
  job = await call("job", { model: MODEL });
  const became = job.requests.find((each: Reply) => each.action === "train")?.became;
  if (read.findings.length === 0) {
    must(
      became === "kept" && job.table === null,
      "it found nothing, so it is kept under the one yes",
    );
    must(
      job.requests.every((each: Reply) => each.action !== "keep"),
      "nobody was asked to keep it",
    );
  } else {
    must(became === "asks", "it found something, so nothing is kept and the person is asked");
    const found = page.locator("section.matter", {
      has: page.getByRole("heading", {
        name: /^The check-up found something$|^This teaching/,
        level: 2,
      }),
    });
    await found.waitFor();
    must(
      (await found.getByText("20 steps").count()) === 1 &&
        (await found.getByText("Salesforce/wikitext").count()) === 1,
      "the sheet says what would be kept: twenty steps of training on that data set",
    );
    say(
      "  the check-up has a finding: the agent asks to keep it anyway, and passes on the person's words",
    );
    const keeping = await call("operate", { model: MODEL, keep_anyway: true });
    must(keeping.asked === true, "the agent asks to keep it");
    must(
      (await passedOn(door, keeping.request, true, "Yes, keep it anyway.")).answered === "yes",
      "the person's words are passed on",
    );
  }
  // The end of a training is told in full, as the end of a change is: "Taught", or "Kept" where a
  // check found something, with the text it learned from.
  const taught = page.locator("section.matter.done", {
    has: page.getByRole("heading", {
      name: /^Committed( [0-9a-f]{7})?( after a finding)? · fine-tune$/,
      level: 2,
    }),
  });
  await taught.waitFor({ timeout: 60_000 });
  await picture(page, "teach-the-end");
  must(
    (await taught.getByText("It learned from").count()) === 1 &&
      (await taught.getByText("Salesforce/wikitext").count()) === 1 &&
      (await taught.getByText("in 20 steps").count()) === 1,
    "the window says so in full, with the text it learned from, in 20 steps",
  );
  const diff = taught.locator(".diff");
  const beforeNumber = (await diff.locator(".goes").textContent()) ?? "";
  const nowNumber = (await diff.locator(".comes").textContent()) ?? "";
  must(
    (await diff.locator(".ask").textContent()) ===
      "Its error on text held back from the teaching (lower is better)" &&
      beforeNumber === `${held.without_the_adapter.toFixed(2)}before` &&
      [held.with_the_adapter, held.merged_as_stored].some(
        (each: Reply) => nowNumber === `${each.toFixed(2)}now`,
      ) &&
      (await diff.locator("q").count()) === 0 &&
      Number.parseFloat(nowNumber) < Number.parseFloat(beforeNumber),
    `a teaching is read as before and after, like a changed answer: its error on text held back from it, ${beforeNumber} and ${nowNumber}, with no quotation marks, and lower`,
  );
  await gaugeHolds(
    page,
    taught,
    /^Fine-tuned with LoRA all \d+ layers, lightly$/,
    "after a merged teaching",
    "gauge-teaching-merged",
  );
  await picture(page, "teach-taught");
  let log = await call("log", { model: MODEL, sheet: false });
  must(
    log.commits.length === 1 && log.commits[0].kind === "fine-tune",
    "the model's history has one kept change: a training",
  );
  const after = await call("examine", { model: MODEL, prompt: ASKED });
  say(`  it now goes on: “${after.continuation.trim()}”`);

  say("The agent asks to undo it, and the person's yes is passed on");
  const undo = await call("revert", { model: MODEL });
  must(
    undo.asked === true && undo.commit === log.commits[0].commit && !("where" in undo),
    "with no commit named, the newest commit is asked to be reverted, and the request has no address",
  );
  const undoing = sheet(page, "Revert this commit?");
  await undoing.waitFor();
  must(
    (await onlyButtons(page, "the undo's question", [], undoing)).length === 0,
    "the window shows it as words, with no button",
  );
  must(
    (await passedOn(door, undo.request, true, "Yes, undo it.")).answered === "yes",
    "the person's words are passed on",
  );
  await page
    .getByText(/^Reverted/)
    .first()
    .waitFor({ timeout: 60_000 });
  log = await call("log", { model: MODEL, sheet: false });
  must(log.commits.length === 2 && log.commits[0].kind === "revert", "the undo is in the history");
  const back = await call("examine", { model: MODEL, prompt: ASKED });
  must(
    back.continuation === before.continuation,
    "the model answers exactly as it did before the training",
  );

  say("A second training is kept beside the weights, and changes nothing in the model");
  const beside = await call("train", {
    model: MODEL,
    action: "start",
    ...DATA,
    goal: "The same, kept apart",
    name: "encyclopedia-apart",
    steps: 5,
  });
  must(beside.asked === true && !("where" in beside), "the request has no address");
  await teaching.waitFor();
  must(
    (await teaching
      .getByText("What it learns is kept beside the model. The model itself stays as it is.")
      .count()) === 1,
    "the question says that it is kept beside the model, which stays as it is",
  );
  must(
    (await passedOn(door, beside.request, true, "I approve")).answered === "yes",
    "the person's words are passed on",
  );
  stands = await watch((now: Reply) => now.state === "trained", "the second training ends");
  must(stands.steps_taken === 5, "five steps were taken");
  job = await call("job", { model: MODEL });
  must(job.table === null, "nothing lies on the operating table");
  must(
    (await call("log", { model: MODEL, sheet: false })).commits.length === 2,
    "the history did not move",
  );
  const still = await call("examine", { model: MODEL, prompt: ASKED });
  must(still.continuation === before.continuation, "the model is as it was");
  await atTheModel(page);
  const record = page.locator(".moment", { hasText: "encyclopedia-apart" });
  await record.first().waitFor();
  say(
    `  the event(s) named encyclopedia-apart: ${await record.count()}; the first reads: ${(await record.first().innerText()).replace(/\s+/g, " ")}`,
  );
  must(
    (await record.first().innerText()).includes("stands beside the model") &&
      (await record.count()) === 1,
    "the model's page tells, as one event, what was kept beside the model, under its name: it stands beside the model, with no strip of layers",
  );
  await gaugeHolds(
    page,
    record.first(),
    /^Fine-tuned with LoRA stands beside the model$/,
    "for a teaching kept beside",
    "gauge-teaching-beside",
  );
  await firstAndLast(page);
  const sheetText = await theSheet(door);
  must(
    new RegExp(
      `- Its error on rows held back from the teaching: ${held.without_the_adapter.toFixed(2)} before, ` +
        `(${held.with_the_adapter.toFixed(2)}|${held.merged_as_stored.toFixed(2)}) after, in 20 steps\\. Lower is better\\.`,
    ).test(sheetText),
    "the sheet says it too: “Its error on rows held back from the teaching: … before, … after, in 20 steps. Lower is better.”",
  );
  must(await nothingOnTop(page), "and nothing ever opened on top of the window");
  say("All of it holds.");
} finally {
  await door?.close();
  await browser.close();
}
