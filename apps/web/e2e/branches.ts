// A check of a copy of a model, and of an earlier edit asked again after a fine-tuning,
// against the three programs running on this computer (`pnpm dev`), with `TEST_SIGN_IN=on`
// in the local Convex deployment.
//
//   node e2e/branches.ts          (from apps/web; PART=a, PART=b or PART=c runs one part)
//
// Part A: a made-up person's agent gets the model, makes one edit of a fact and has it kept,
// then starts a copy with `examine` and `copy_as`. The copy begins where the model stood, has
// a history of its own, takes another edit that the model does not take, undoes it (but not
// its beginning), and outlives the model it was made on. Part B: another made-up person keeps
// one edit, fine-tunes the model with the data of `training.ts` (merged), and the full
// check-up asks the earlier edit again, before and after.
//
// Part C: what git's words brought, in one visit on one model: a tag that names a commit, a
// branch begun at an older commit (it answers as the model did then), a merge of a branch into
// its source that is committed (its question, the yes, the full check-up, the commit with two
// parents, its revert), a merge refused for a collision before anything is asked, every
// commit's hash (seven letters in the window, whole in the sheet), and the sheet's chain made
// again by this check from the sheet's own "Hashed from" texts.
//
// The window is only looked at. Everything else goes through the door. It takes about
// fifteen minutes on a laptop's processor.
//
// A hold that fails is said and counted, and the check goes on, so that one thing wrong
// does not hide what comes after it; the check ends with an error if any failed.

import { createHash } from "node:crypto";
import type { Page } from "playwright-core";
import type { Door, Reply } from "./window.ts";
import {
  aChrome,
  aToken,
  atTheModel,
  call,
  firstAndLast,
  gaugeHolds,
  gotThroughTheDoor,
  later,
  MODEL,
  moment,
  must,
  nothingOnTop,
  onlyButtons,
  PLAN,
  passedOn,
  picture,
  planned,
  press,
  SHORT,
  SITE,
  saidFacts,
  say,
  saysOf,
  seesTheModel,
  sheet,
  signedIn,
  THEIR_FACT,
  theDoor,
  theSheet,
} from "./window.ts";

const PART = process.env.PART ?? "abc";
const COPY = "side-copy";
const ASKED = "The capital of Tanzania is";
const ASKED_UGANDA = "The capital of Uganda is";
const DATA = {
  dataset: "Salesforce/wikitext",
  file: "wikitext-2-raw-v1/train-00000-of-00001.parquet",
  column: "text",
};
const SAID_YES = "I approve";

let holds = 0;
const failed: string[] = [];
/** Says what holds, and goes on if it does not; the check ends with an error then. */
function hold(holds_: unknown, what: string): void {
  if (holds_) {
    holds++;
    say(`  ok  ${what}`);
  } else {
    failed.push(what);
    say(`  NOT SO  ${what}`);
  }
}

/** Tells what held or did not, and goes on: for what the app decides by what a check finds. */
function soft(holds_: unknown, what: string): void {
  say(`  ${holds_ ? "ok " : "NOTE"} ${what}`);
}

const said = (answer: unknown) => JSON.stringify(answer);

/** Looks at the work on one model, waiting for it to move, until something holds. */
async function untilFor(
  door: Door,
  model: string,
  test: (stands: Reply) => boolean,
  what: string,
  most = 400,
): Promise<Reply> {
  const deadline = Date.now() + most * 1000;
  let stands = await call(door, "job", { model });
  let last = "";
  while (!test(stands)) {
    if (Date.now() > deadline) {
      throw new Error(
        `It did not come to pass: ${what}. It stood: ${JSON.stringify(stands).slice(0, 1500)}`,
      );
    }
    const line = stands.looking?.line ?? stands.table?.line ?? "";
    if (line !== last) say(`  ...  ${line}`);
    last = line;
    stands = await call(door, "job", { model, wait: 20 });
  }
  return stands;
}

/** Plans an edit of a fact on a model, asks, passes on the yes and waits until it is kept. */
async function keepEdit(
  door: Door,
  model: string,
  over: Record<string, unknown>,
  what: string,
): Promise<Reply> {
  const plan = await planned(door, { ...over, model });
  must(
    plan.planned === true,
    `${what}: the plan is written down (${plan.refused ?? plan.why ?? ""})`,
  );
  const asked = await call(door, "operate", { model });
  must(asked.asked === true, `${what}: the agent asks`);
  const yes = await passedOn(door, asked.request, true, SAID_YES);
  must(yes.answered === "yes", `${what}: the person's words are passed on`);
  let stands = await untilFor(
    door,
    model,
    (now: Reply) =>
      (now.table === null && now.requests[0]?.became === "kept") ||
      now.requests[0]?.became === "asks",
    `${what}: the change is made and kept, or its check finds something`,
    600,
  );
  if (stands.requests[0]?.became === "asks") {
    say(
      `  the check found something (${JSON.stringify(stands.table?.check?.findings)}): the person keeps it anyway`,
    );
    const keeping = await call(door, "operate", { model, keep_anyway: true });
    must(keeping.asked === true, `${what}: the agent asks to keep it`);
    must(
      (await passedOn(door, keeping.request, true, "Yes, keep it anyway.")).answered === "yes",
      `${what}: the person's words are passed on`,
    );
    stands = await untilFor(
      door,
      model,
      (now: Reply) =>
        now.table === null && now.requests.some((each: Reply) => each.became === "kept"),
      `${what}: it is kept`,
      300,
    );
    return keeping;
  }
  must(stands.requests[0].state === "used", `${what}: kept under that one yes`);
  return asked;
}

const UGANDA = {
  goal: "Make it say that the capital of Uganda is Entebbe",
  subject: "Uganda",
  relation: "capital",
  answer: "Entebbe",
  prompts: ["The capital of {} is"],
  other_ways: ["The capital city of Uganda is", "Uganda's seat of government is in the city of"],
  must_keep: [
    "The capital of Tanzania is",
    "The official language of Uganda is",
    "The official language of Kenya is",
  ],
};
const KENYA = {
  goal: "Make it say that the capital of Kenya is Mombasa",
  subject: "Kenya",
  relation: "capital",
  answer: "Mombasa",
  prompts: ["The capital of {} is"],
  other_ways: ["The capital city of Kenya is", "Kenya's seat of government is in the city of"],
  must_keep: [
    "The capital of Tanzania is",
    "The largest city in Kenya is",
    "The official language of Uganda is",
  ],
};
const TANZANIA = {
  ...PLAN,
  answer: "Dodoma",
  prompts: ["The capital of {} is"],
};

// ---------------------------------------------------------------------------------------
async function partA() {
  const { browser, page } = await aChrome();
  let door: Door | undefined;
  try {
    say("A. A made-up person signs in; their agent gets the model and has one edit kept");
    await signedIn(page);
    door = await theDoor(await aToken(page, "copies-check"), "copies-check");
    await gotThroughTheDoor(door);
    await seesTheModel(page);
    await saidFacts(door, [THEIR_FACT]);
    must(
      (
        await call(door, "case", {
          model: MODEL,
          complaint: "Make it say the capital of Tanzania is Dodoma.",
        })
      ).opened === true,
      "a case is open",
    );
    await keepEdit(door, MODEL, TANZANIA, "the first edit");
    must((await saysOf(door, ASKED)).startsWith("Dodoma"), "the model now says Dodoma");
    const before = (await call(door, "log", { model: MODEL, sheet: false })).commits;
    must(before.length === 1 && before[0].kind === "fact", "its history is one edit");

    say("A copy is refused: a name that is taken, a name of the wrong form, a question that waits");
    const taken = await call(door, "examine", { model: MODEL, branch: SHORT });
    hold(
      !!taken.refused &&
        taken.refused.includes(
          "Another of your models is called that already. Give the branch another name.",
        ),
      `a taken name is refused: ${said(taken)}`,
    );
    const lowered = await call(door, "examine", { model: MODEL, branch: SHORT.toLowerCase() });
    hold(!!lowered.refused, `so is the same name in other letters: ${said(lowered)}`);
    const form = await call(door, "examine", { model: MODEL, branch: "two words" });
    hold(
      !!form.refused &&
        form.refused.includes("A branch's name is one word of letters, digits, '-', '_' and '.'"),
      `a name of the wrong form is refused: ${said(form)}`,
    );
    const both = await call(door, "examine", { model: MODEL, branch: COPY, prompt: ASKED });
    hold(
      both.branched === false && typeof both.why === "string",
      `a copy with a prompt is refused by the tool: ${said(both)}`,
    );
    const waitingPlan = await planned(door, { ...KENYA, model: MODEL });
    must(
      waitingPlan.planned === true,
      "a plan for another edit is written (to leave a question waiting)",
    );
    const waitingAsk = await call(door, "operate", { model: MODEL });
    must(waitingAsk.asked === true, "the agent asks, and the question waits on the model");
    const whileWaiting = await call(door, "examine", { model: MODEL, branch: COPY });
    hold(
      !!whileWaiting.refused &&
        whileWaiting.refused.includes("A question about this model waits for the person's answer."),
      `a copy asked while a question waits is refused: ${said(whileWaiting)}`,
    );
    must(
      (await passedOn(door, waitingAsk.request, false, "No, leave it as it is.")).answered === "no",
      "the person's no is passed on, and the question is gone",
    );
    await untilFor(
      door,
      MODEL,
      (now: Reply) => now.requests?.[0]?.state === "denied",
      "the no is taken",
      60,
    );

    say("The copy is made");
    const copied = await call(door, "examine", { model: MODEL, branch: COPY });
    say(`  the answer: ${said(copied)}`);
    hold(
      copied.branched === true &&
        copied.model === COPY &&
        copied.branch_of === MODEL &&
        new RegExp(
          `^A branch of ${MODEL} from its HEAD, [0-9a-f]{7}, with 1 commit, called ${COPY}\\.`,
        ).test(copied.line) &&
        copied.next.startsWith(`Call it ${COPY} in every tool from now on.`),
      "`examine` with `branch` answers branched: true, the branch's name, what it is a copy of, and what to do next",
    );
    const listed = (await call(door, "models", {})).models;
    const mine = listed.find((each: Reply) => each.model === COPY);
    hold(
      listed.length === 2 && mine?.branch_of === MODEL && mine.state === "ready",
      `\`models\` lists two: the copy says what it is a copy of (${said(mine)})`,
    );

    say("The window lists two models, and the copy's page begins by saying what it is");
    await page.goto(SITE);
    await page.locator("nav.side a.model").nth(1).waitFor();
    hold(
      (await page.locator("nav.side a.model").count()) === 2,
      "the window's list holds two models",
    );
    hold(
      (await page.locator("nav.side a.model", { hasText: COPY }).count()) === 1 &&
        (await page.locator("nav.side a.model", { hasText: SHORT }).count()) === 1,
      "one is called by its own name, the other by the copy's name",
    );
    await picture(page, "a-list");
    await page.locator("nav.side a.model", { hasText: COPY }).click();
    await page.waitForURL(/\/models\/[^/]+$/);
    await page.getByRole("heading", { name: COPY, level: 1 }).waitFor();
    const lines = page.locator(".history .moment");
    await lines.first().waitFor();
    const first = ((await lines.first().innerText()) ?? "").replace(/\s+/g, " ");
    say(`  the page's first line: ${first}`);
    hold(
      new RegExp(`A branch of ${SHORT} at [0-9a-f]{7}, as it stood then, with 1 commit\\.`).test(
        first,
      ) && !first.includes("refuses less"),
      "the copy's page begins with one line: what it is a copy of, and with how many kept changes",
    );
    hold(
      (await moment(page, "A branch of").count()) === 1 &&
        (await onlyButtons(page, "the copy's page", [], page.locator(".main .page"))).length === 0,
      "that line is one event, with no button of its own",
    );
    await firstAndLast(page);
    hold(await nothingOnTop(page), "nothing lies on top of the window");
    await picture(page, "a-copy-page");

    say("The copy answers the edited fact the new way: it began where the model stood");
    hold((await saysOf(door, ASKED, COPY)).startsWith("Dodoma"), "the copy says Dodoma");
    hold(
      (await saysOf(door, "The capital of France is", COPY)).startsWith("Paris"),
      "and France's capital is still Paris",
    );

    say("A second, different edit on the copy, kept");
    const sourceHistory = (await call(door, "log", { model: MODEL, sheet: false })).commits;
    hold(
      (
        await call(door, "case", {
          model: COPY,
          complaint: "Make it say the capital of Uganda is Entebbe.",
        })
      ).opened === true,
      "a case is open on the copy",
    );
    await keepEdit(door, COPY, UGANDA, "the copy's edit");
    hold(
      (await saysOf(door, ASKED_UGANDA, COPY)).startsWith("Entebbe"),
      "the copy answers the new way: Entebbe",
    );
    const sourceSays = await saysOf(door, ASKED_UGANDA);
    hold(
      !sourceSays.startsWith("Entebbe"),
      `the model it was copied from does not (“${sourceSays.slice(0, 30)}”)`,
    );
    hold((await saysOf(door, ASKED)).startsWith("Dodoma"), "the model still says Dodoma");
    const sourceAfter = (await call(door, "log", { model: MODEL, sheet: false })).commits;
    hold(
      sourceAfter.length === sourceHistory.length &&
        sourceAfter[0].commit === sourceHistory[0].commit,
      "the model's history is unchanged",
    );
    const copyHistory = (await call(door, "log", { model: COPY, sheet: false })).commits;
    say(
      `  the copy's history: ${copyHistory.map((each: Reply) => each.kind).join(", ")} (newest first)`,
    );
    hold(
      copyHistory.length === 2 &&
        copyHistory[0].kind === "fact" &&
        copyHistory[1].kind === "branch" &&
        copyHistory[1].branch_of === MODEL &&
        copyHistory[1].can_undo === false,
      "the copy's history begins with kind “copy”, which cannot be undone, then its own edit",
    );
    await atTheModelNamed(page, COPY);
    await page
      .getByText(/tests passed/)
      .first()
      .waitFor({ timeout: 60_000 });
    await page.waitForTimeout(1500);
    const events = (await page.locator(".history .moment").allInnerTexts()).map((each: string) =>
      each.replace(/\s+/g, " ").slice(0, 110),
    );
    say(`  the page's events: ${JSON.stringify(events)}`);
    await picture(page, "a-copy-page-with-its-edit");
    hold(
      (await moment(page, "A branch of").count()) === 1 && /A branch of/.test(events[0] ?? ""),
      "the copy's page still begins with its one line, and tells its own change after it",
    );

    say("The copy's own edit is undone; its beginning is not");
    const undoing = await call(door, "revert", { model: COPY });
    hold(
      undoing.asked === true && undoing.commit === copyHistory[0].commit,
      "without a commit named, the agent asks to undo the copy's newest change: its own edit",
    );
    const undone = await passedOn(door, undoing.request, true, "Yes, undo it.");
    hold(undone.answered === "yes", "the person's words are passed on, and the yes is taken");
    let afterUndo: Reply[] = [];
    for (let waited = 0; waited < 120; waited += 2) {
      afterUndo = (await call(door, "log", { model: COPY, sheet: false })).commits;
      if (afterUndo[0]?.kind === "revert") break;
      await later(2);
    }
    hold(
      afterUndo[0]?.kind === "revert" && afterUndo.length === 3,
      "the undo is a new change on the copy",
    );
    hold(
      !(await saysOf(door, ASKED_UGANDA, COPY)).startsWith("Entebbe") &&
        (await saysOf(door, ASKED, COPY)).startsWith("Dodoma"),
      "the copy no longer says Entebbe, and still says Dodoma",
    );
    const beginning = await call(door, "revert", { model: COPY, commit: copyHistory[1].commit });
    say(`  asked to undo the copy's beginning: ${said(beginning)}`);
    hold(
      said(beginning).includes(
        "This is where the branch's log begins, not a commit: it cannot be reverted.",
      ),
      "undoing the copy's beginning is refused, with the sentence that says so",
    );

    say("The model it was made on is removed; the copy goes on");
    const removing = await call(door, "remove", { model: MODEL });
    hold(removing.asked === true, "the agent asks to remove the model");
    const waiting = (await call(door, "models", {})).waiting.find(
      (each: Reply) => each.request === removing.request,
    );
    say(`  what the yes says: ${waiting?.asks ?? "(nothing found)"}`);
    const gone = await passedOn(door, removing.request, true, "Yes, remove it.");
    hold(gone.answered === "yes", "the person's yes is passed on");
    await page
      .locator("nav.side a.model", { hasText: SHORT })
      .waitFor({ state: "detached", timeout: 120_000 });
    const left = (await call(door, "models", {})).models;
    hold(
      left.length === 1 && left[0].model === COPY && left[0].state === "ready",
      `the model is gone from the list, the copy stays and is ready (${left.map((each: Reply) => each.model).join(", ")})`,
    );
    hold(
      (await saysOf(door, ASKED, COPY)).startsWith("Dodoma") &&
        !(await saysOf(door, ASKED_UGANDA, COPY)).startsWith("Entebbe"),
      "the copy still opens and answers as it should: Dodoma for Tanzania, and Uganda as the undo left it",
    );
    const orphan = await call(door, "log", { model: COPY, sheet: false });
    hold(
      orphan.commits?.at(-1)?.kind === "branch" && orphan.commits.length === 3,
      "its history is whole: it begins with the copy line, then its edit and its undo",
    );
    const sheetText = await theSheet(door, COPY);
    hold(
      sheetText.startsWith(`# The log of ${COPY}`) && sheetText.includes("is a branch of"),
      "its sheet is whole and says it is a copy",
    );
    await atTheModelNamed(page, COPY);
    hold(
      (await moment(page, "A branch of").count()) === 1,
      "the window's page of the copy still opens, with its first line",
    );
    await picture(page, "a-after-source-removed");

    say("The copy is removed: nothing of either is left");
    const removingCopy = await call(door, "remove", { model: COPY });
    hold(removingCopy.asked === true, "the agent asks to remove the copy");
    hold(
      (await passedOn(door, removingCopy.request, true, "Yes, remove it.")).answered === "yes",
      "the person's yes is passed on",
    );
    await page
      .locator("nav.side a.model", { hasText: COPY })
      .waitFor({ state: "detached", timeout: 120_000 });
    const none = await call(door, "models", {});
    hold(none.models.length === 0, "the agent's list is empty");
    hold((await page.locator("nav.side a.model").count()) === 0, "so is the window's");
    const nothing = await call(door, "examine", { model: COPY, prompt: ASKED });
    hold(
      nothing.opened !== true && nothing.continuation === undefined,
      `the copy cannot be looked at: ${said(nothing).slice(0, 160)}`,
    );
  } finally {
    await door?.close();
    await browser.close();
  }
}

async function atTheModelNamed(page: Page, name: string): Promise<void> {
  await page.goto(SITE);
  await page.locator("nav.side a.model", { hasText: name }).first().click();
  await page.waitForURL(/\/models\/[^/]+$/);
  await page.getByRole("heading", { name, level: 1 }).waitFor();
  // The page's events come in after its heading: they are waited for, then counted.
  await page.locator(".history .moment").first().waitFor();
  await page.waitForTimeout(1000);
}

// ---------------------------------------------------------------------------------------
async function partB() {
  const { browser, page } = await aChrome();
  let door: Door | undefined;
  try {
    say("B. Another made-up person: one edit kept, then a fine-tuning that asks it again");
    await signedIn(page);
    door = await theDoor(await aToken(page, "copies-check-b"), "copies-check-b");
    await gotThroughTheDoor(door);
    await seesTheModel(page);
    await saidFacts(door, [THEIR_FACT]);
    await call(door, "case", {
      model: MODEL,
      complaint: "Make it say the capital of Tanzania is Dodoma.",
    });
    await keepEdit(door, MODEL, TANZANIA, "the earlier edit");
    must((await saysOf(door, ASKED)).startsWith("Dodoma"), "the model says Dodoma");

    say("The agent asks to train, merged; what the yes says names the earlier edits");
    const asked = await call(door, "train", {
      model: MODEL,
      action: "start",
      ...DATA,
      goal: "Teach it the way an encyclopedia is written",
      name: "encyclopedia",
      steps: 20,
      merge: true,
    });
    must(asked.asked === true && typeof asked.request === "string", "the request is raised");
    const waiting = (await call(door, "models", {})).waiting.find(
      (each: Reply) => each.request === asked.request,
    );
    say(`  what the yes says: ${waiting?.asks}`);
    hold(
      /edits of facts committed in this model before it are asked again/.test(waiting?.asks ?? ""),
      "the agent's `asks` says that the earlier edits are asked again",
    );
    const teaching = sheet(page, "Teach it from this text?");
    await teaching.waitFor();
    await press(teaching.getByRole("button", { name: "Details", exact: true }));
    hold(
      (await teaching.locator(".more").getByText("Asked again").count()) >= 1 &&
        ((await teaching.locator(".more").innerText()) ?? "").includes(
          "asked again with what it learned laid over",
        ),
      "the window shows it under Details: “Asked again”, and the sentence",
    );
    hold(
      (await onlyButtons(page, "the question", [], teaching)).length === 0,
      "and the question has no button to answer it",
    );
    await picture(page, "b-the-question");
    hold(
      (await passedOn(door, asked.request, true, SAID_YES)).answered === "yes",
      "the person's words are passed on",
    );
    const started = Date.now();
    let stands: Reply = {};
    for (let waited = 0; waited < 900; waited++) {
      stands = await call(door, "train", { model: MODEL, action: "watch" });
      if (stands.state === "trained") break;
      await later(1);
    }
    say(`  the training took ${Math.round((Date.now() - started) / 1000)} seconds`);
    must(stands.state === "trained" && stands.steps_taken === 20, "twenty steps were taken");
    const job = await call(door, "job", { model: MODEL });
    hold(
      job.table?.state === "staged" && job.table.waits_for === "the full check-up",
      "it is staged, and waits for the full check-up",
    );

    say("The full check-up (evaluate) asks the earlier edit again");
    const checking = await call(door, "evaluate", { model: MODEL });
    hold(checking.started === true, "the check-up is started");
    for (let waited = 0; waited < 1800; waited++) {
      if (!(await call(door, "job", { model: MODEL })).looking) break;
      await later(1);
    }
    let now: Reply = {};
    for (let waited = 0; waited < 180; waited++) {
      now = await call(door, "job", { model: MODEL });
      if (
        now.table === null ||
        now.requests.find((each: Reply) => each.action === "train")?.became === "asks"
      )
        break;
      await later(1);
    }
    const read = await call(door, "evaluate", { model: MODEL });
    hold(read.state === "done" && read.started !== true, "the check-up is done");
    for (const each of read.rows.filter((row: Reply) => !row.of.includes(" of model."))) {
      const was = each.before === null ? "" : `${each.before} -> `;
      say(`  ${each.of}: ${was}${each.after} ${each.unit}${each.finding ? "  FINDING" : ""}`);
    }
    for (const finding of read.findings) say(`  finding: ${finding}`);
    const rows = read.rows.filter((row: Reply) =>
      /earlier change/i.test(`${row.of} ${row.what ?? ""}`),
    );
    hold(rows.length === 1, `its fast part carries one row for the earlier edit (${rows.length})`);
    const row = rows[0];
    say(`  the row: ${said(row)}`);
    hold(
      !!row && row.before !== null && row.after !== null,
      "the row has an answer before and after: the edit was asked on both sides",
    );
    const holdsStill = !!row && row.finding === null;
    say(
      `  the earlier edit ${holdsStill ? "STILL HOLDS" : "NO LONGER HOLDS"}: ${row?.before} before, ${row?.after} after (${row?.unit ?? ""})`,
    );
    const became = now.requests.find((each: Reply) => each.action === "train")?.became;
    if (holdsStill && read.findings.length === 0) {
      hold(
        became === "kept" && now.table === null,
        "it holds and nothing else was found: the training is kept by itself",
      );
      const taught = page.locator("section.matter.done", {
        has: page.getByRole("heading", {
          name: /^Committed( [0-9a-f]{7})?( after a finding)? · (fact|fine-tune)$/,
          level: 2,
        }),
      });
      await taught.waitFor({ timeout: 60_000 });
      const line = await taught
        .getByRole("button", { name: /^\d+ of \d+ tests passed$/ })
        .allTextContents();
      say(`  the window's line of tests: ${line.join(" | ")}`);
      const counted = Number(/^(\d+) of/.exec(line[0] ?? "")?.[1] ?? "-1");
      hold(
        counted >= 1 && /^(\d+) of \1 tests passed$/.test(line[0] ?? ""),
        `the window's line of tests counts the earlier edit's questions: ${line[0]}`,
      );
      await picture(page, "b-the-end");
    } else {
      const named = read.findings.filter((each: string) => /earlier change/i.test(each));
      hold(
        became === "asks" && now.table !== null,
        "something was found: the training waits for the person",
      );
      hold(
        holdsStill || named.length >= 1,
        `a finding's sentence names the earlier change (${named.join(" / ")})`,
      );
      const waitingSheet = page.locator("section.matter", {
        has: page.getByRole("heading", {
          name: /^The check-up found something$|^This teaching/,
          level: 2,
        }),
      });
      await waitingSheet.waitFor({ timeout: 60_000 });
      const text = ((await waitingSheet.innerText()) ?? "").replace(/\s+/g, " ");
      say(`  the window says: ${text.slice(0, 400)}`);
      hold(
        /earlier change/i.test(text) || /\d+ of \d+ tests/.test(text),
        "the window's matter names the earlier change, or counts its tests",
      );
      await picture(page, "b-waiting");
    }

    say("What is left is thrown away or undone: the model as it was fetched");
    const table = await call(door, "job", { model: MODEL });
    if (table.table !== null) {
      const off = await call(door, "operate", { model: MODEL, roll_back: true });
      hold(off.rolled_back === true, "the staged training is thrown away");
      await untilFor(door, MODEL, (it: Reply) => it.table === null, "the table is empty", 120);
    }
    for (let round = 0; round < 3; round++) {
      const commits = (await call(door, "log", { model: MODEL, sheet: false })).commits;
      const undoable = commits.find(
        (each: Reply) =>
          each.can_undo &&
          each.kind !== "revert" &&
          !commits.some((other: Reply) => other.undoes === each.commit),
      );
      if (!undoable) break;
      const asking = await call(door, "revert", { model: MODEL, commit: undoable.commit });
      if (asking.asked !== true) {
        say(`  could not ask to undo ${undoable.kind}: ${said(asking)}`);
        break;
      }
      await passedOn(door, asking.request, true, "Yes, undo it.");
      for (let waited = 0; waited < 120; waited += 2) {
        const again = (await call(door, "log", { model: MODEL, sheet: false })).commits;
        if (again.length > commits.length) break;
        await later(2);
      }
    }
    const apart = await call(door, "diff", { model: MODEL });
    hold(apart.tensors.length === 0, "nothing differs from the model as it was fetched");
    hold(
      (await saysOf(door, ASKED)).startsWith("Dar es Salaam"),
      "and it says Dar es Salaam again",
    );
    await atTheModel(page);
    hold(await nothingOnTop(page), "nothing ever opened on top of the window");
    await picture(page, "b-final");
    const leaving = await call(door, "remove", { model: MODEL });
    if (leaving.asked === true) {
      await passedOn(door, leaving.request, true, "Yes, remove it.");
      await page
        .locator("nav.side a.model", { hasText: SHORT })
        .waitFor({ state: "detached", timeout: 120_000 });
    }
    hold(
      ((await call(door, "models", {})).models ?? []).length === 0,
      "the model is removed at the end: nothing is left of this made-up person's",
    );
  } finally {
    await door?.close();
    await browser.close();
  }
}

// ---------------------------------------------------------------------------------------
const FOUR_SEVEN = /^[0-9a-f]{7}$/;

/** A case, a plan, a yes and the wait, for one fact edit on one model. */
async function editOn(
  door: Door,
  model: string,
  complaint: string,
  over: Record<string, unknown>,
  what: string,
): Promise<void> {
  await call(door, "case", { model, complaint });
  await keepEdit(door, model, over, what);
}

/**
 * After a yes for a change that waits for the full check-up (a merge): the agent runs the
 * check-up, and the change is committed by itself, or, where it found something, the person's
 * second yes keeps it. Answers whether it took that second yes.
 */
async function checkedAndCommitted(door: Door, model: string, what: string): Promise<boolean> {
  await untilFor(
    door,
    model,
    (now: Reply) => now.table?.state === "staged" || now.requests?.[0]?.became === "asks",
    `${what}: the change is made and staged`,
    900,
  );
  const checking = await call(door, "evaluate", { model });
  must(
    checking.started === true,
    `${what}: the full check-up is started (${said(checking).slice(0, 200)})`,
  );
  await untilFor(door, model, (now: Reply) => !now.looking, `${what}: the check-up is done`, 2400);
  const stands = await untilFor(
    door,
    model,
    (now: Reply) =>
      (now.table === null && now.requests?.[0]?.became === "kept") ||
      now.requests?.[0]?.became === "asks",
    `${what}: it is committed, or the check found something`,
    300,
  );
  if (stands.requests?.[0]?.became !== "asks") return false;
  say(
    `  the check found something: ${said(stands.table?.check?.findings ?? stands.table).slice(0, 400)}`,
  );
  const keeping = await call(door, "operate", { model, keep_anyway: true });
  must(keeping.asked === true, `${what}: the agent asks to keep it`);
  await passedOn(door, keeping.request, true, "Yes, keep it anyway.");
  await untilFor(
    door,
    model,
    (now: Reply) =>
      now.table === null && now.requests.some((each: Reply) => each.became === "kept"),
    `${what}: it is kept`,
    300,
  );
  return true;
}

/** One commit of a sheet, as the sheet tells it. */
type SheetCommit = { hash: string; parents: string; hashed: string };

/** The commits of a sheet, in the order it lists them, from its own lines. */
function commitsOfSheet(text: string): SheetCommit[] {
  const found: SheetCommit[] = [];
  const lines = text.split("\n");
  for (let at = 0; at < lines.length; at++) {
    const head = /^- Commit: ([0-9a-f]{64}) \(/.exec(lines[at] ?? "");
    if (!head) continue;
    const parents = /^- Parents?: (.*)$/.exec(lines[at + 1] ?? "");
    const hashed = /^- Hashed from: `(.*)`$/.exec(lines[at + 2] ?? "");
    found.push({ hash: head[1] ?? "", parents: parents?.[1] ?? "", hashed: hashed?.[1] ?? "" });
  }
  return found;
}

async function partC() {
  const { browser, page } = await aChrome();
  let door: Door | undefined;
  const SRC = MODEL;
  const BASE = process.env.BRANCH_NAMES ?? "";
  const THEN = `then${BASE}`;
  const SIDE = `side${BASE}`;
  const CLASH = `clash${BASE}`;
  const KENYA_NAIROBI = { ...KENYA, goal: "Make it say that the capital of Kenya is Mombasa" };
  const KENYA_OTHER = {
    ...KENYA,
    goal: "Make it say that the capital of Kenya is Kisumu",
    answer: "Kisumu",
  };
  try {
    say("C. Git's words: a tag, an older commit, a merge, a collision, the hashes and the chain");
    await signedIn(page);
    door = await theDoor(await aToken(page, "branches-check-c"), "branches-check-c");
    await gotThroughTheDoor(door);
    await seesTheModel(page);
    await saidFacts(door, [THEIR_FACT]);
    await editOn(
      door,
      SRC,
      "Make it say the capital of Tanzania is Dodoma.",
      TANZANIA,
      "the first commit",
    );

    say("A tag names a commit");
    const tagged = await call(door, "log", { model: SRC, tag: "first-dodoma" });
    hold(
      tagged.tagged === true &&
        tagged.tag === "first-dodoma" &&
        FOUR_SEVEN.test(tagged.hash ?? "") &&
        typeof tagged.commit === "string",
      `\`log\` with \`tag\` gives HEAD a name, and answers with its seven-letter hash: ${said(tagged)}`,
    );
    const taken = await call(door, "log", { model: SRC, tag: "first-dodoma" });
    hold(
      !!taken.refused || taken.tagged === false,
      `a name that is taken is refused, a tag is never moved: ${said(taken).slice(0, 240)}`,
    );
    const listedTag = (await call(door, "log", { model: SRC, sheet: false })).commits;
    hold(
      listedTag.length === 1 &&
        Array.isArray(listedTag[0].tags) &&
        listedTag[0].tags.includes("first-dodoma"),
      `the log lists the tag with its commit: ${said(listedTag[0]?.tags)}`,
    );
    await editOn(
      door,
      SRC,
      "Make it say the capital of Uganda is Entebbe.",
      UGANDA,
      "the second commit",
    );

    say("A branch begins at the tagged, older commit: it answers as the model did then");
    const then = await call(door, "examine", { model: SRC, branch: THEN, at: "first-dodoma" });
    hold(
      then.branched === true &&
        then.model === THEN &&
        new RegExp(
          `^A branch of ${SRC} from an earlier commit, [0-9a-f]{7}, with 1 commit, called ${THEN}\\.`,
        ).test(then.line ?? "") &&
        then.at === tagged.hash,
      `\`examine\` with \`branch\` and \`at\` set to the tag begins it at that commit: ${said(then).slice(0, 300)}`,
    );
    hold(
      (await saysOf(door, ASKED, THEN)).startsWith("Dodoma") &&
        !(await saysOf(door, ASKED_UGANDA, THEN)).startsWith("Entebbe") &&
        (await saysOf(door, ASKED_UGANDA)).startsWith("Entebbe"),
      "the older branch says Dodoma but not Entebbe, as the model did then; the model says Entebbe",
    );
    const thenLog = (await call(door, "log", { model: THEN, sheet: false })).commits;
    hold(
      thenLog.length === 1 && thenLog[0].kind === "branch" && thenLog[0].branch_of === SRC,
      `its own log is its beginning alone, the commits it began with being its source's: ${thenLog.map((each: Reply) => each.kind).join(", ")}`,
    );
    await atTheModelNamed(page, THEN);
    hold(
      (await moment(
        page,
        /A branch of .* at [0-9a-f]{7}, as it stood then, with 1 commit\./,
      ).count()) === 1,
      "the older branch's page begins with the one line that says where it began",
    );
    await picture(page, "c-1-older-branch");

    say("Two branches of the model, from where it stands");
    for (const name of [SIDE, CLASH]) {
      const made = await call(door, "examine", { model: SRC, branch: name });
      must(made.branched === true, `the branch ${name} is made: ${said(made).slice(0, 200)}`);
    }
    await editOn(
      door,
      SIDE,
      "Make it say the capital of Kenya is Mombasa.",
      KENYA_NAIROBI,
      "the side branch's commit",
    );
    await editOn(
      door,
      CLASH,
      "Make it say the capital of Kenya is Kisumu.",
      KENYA_OTHER,
      "the clash branch's commit",
    );

    say("A merge that collides is refused before anything is asked, with the two changes named");
    const colliding = await call(door, "plan", {
      model: CLASH,
      kind: "merge",
      from: SIDE,
      goal: "Bring in what side says of Kenya",
    });
    say(`  the answer: ${said(colliding)}`);
    const refusal = colliding.refused ?? colliding.why ?? "";
    hold(
      colliding.planned !== true &&
        new RegExp(
          `^Not merged: "[^"]+" on ${CLASH} and "[^"]+" on ${SIDE} both changed the same part of the model since the two last shared a commit \\(.+\\)\\. Revert one of them first, or keep the two apart\\.$`,
        ).test(refusal) &&
        refusal.includes("Kisumu") &&
        refusal.includes("Mombasa"),
      `the plan is refused, in a sentence that names the two changes: ${refusal}`,
    );
    const nothingAsked = await call(door, "models", {});
    hold(
      (nothingAsked.waiting ?? []).length === 0,
      "and nothing was asked of the person: no question waits",
    );
    await atTheModelNamed(page, CLASH);
    hold(
      (await page.getByRole("heading", { name: /^Bring in the changes of/, level: 2 }).count()) ===
        0 && (await page.getByText("Answer it in your agent.", { exact: true }).count()) === 0,
      "the window shows no question for it",
    );
    await picture(page, "c-2-merge-refused");

    say("A merge of a branch into its source: the question, the yes, the check-up, the commit");
    const before = (await call(door, "log", { model: SRC, sheet: false })).commits;
    const plan = await call(door, "plan", {
      model: SRC,
      kind: "merge",
      from: SIDE,
      goal: "Bring in what side says of Kenya",
    });
    say(`  the plan: ${said(plan).slice(0, 700)}`);
    hold(
      plan.planned === true &&
        plan.kind === "merge" &&
        plan.from === SIDE &&
        plan.came?.length === 1,
      "the merge is planned: one commit of the side branch would come in",
    );
    const asked = await call(door, "operate", { model: SRC });
    hold(asked.asked === true && !("where" in asked), "the agent asks, and gives no address");
    await atTheModelNamed(page, SHORT);
    const question = sheet(page, `Bring in the changes of ${SIDE}?`);
    await question.waitFor({ timeout: 30_000 });
    const questionWords = ((await question.innerText()) ?? "").replace(/\s+/g, " ");
    say(`  the window says: ${questionWords.slice(0, 500)}`);
    hold(
      /1 commit would come in: \d+ tensors? laid over, each whole\./.test(questionWords) &&
        questionWords.includes(
          "It is committed only if the full check-up finds nothing and every edit still holds. You can revert it.",
        ) &&
        questionWords.includes("Answer it in your agent.") &&
        (await onlyButtons(page, "the merge's question", [], question)).length === 0,
      "the window asks “Bring in the changes of side?”, says how many commits come and how many tensors are laid over, when it is committed, and has no button",
    );
    await press(question.getByRole("button", { name: "Details", exact: true }));
    hold(
      (await question
        .locator(".more")
        .getByText("Make it say that the capital of Kenya is Mombasa")
        .count()) >= 1 &&
        ((await question.locator(".more").innerText()) ?? "").includes(
          `since ${shortOf(before[0]?.hash)}`,
        ),
      "under Details it names what comes (its goal) and the commit the two last shared",
    );
    await picture(page, "c-3-merge-question");
    const yes = await passedOn(door, asked.request, true, "I approve");
    hold(yes.answered === "yes", "the person's yes is passed on");
    const tookSecond = await checkedAndCommitted(door, SRC, "the merge");
    say(
      `  the check-up ${tookSecond ? "found something, and the person's second yes kept it" : "found nothing"}`,
    );
    soft(!tookSecond, "the full check-up found nothing: the merge is committed by itself");
    const merged = (await call(door, "log", { model: SRC, sheet: false })).commits;
    hold(
      merged.length === before.length + 1 &&
        merged[0].kind === "merge" &&
        FOUR_SEVEN.test(merged[0].hash ?? ""),
      `\`log\` lists the merge as a new commit with a seven-letter hash: ${said(merged[0]).slice(0, 300)}`,
    );
    hold(
      (await saysOf(door, "The capital of Kenya is")).startsWith("Mombasa"),
      "the model now says Mombasa for Kenya, as the side branch did",
    );
    const mergedSheet = await theSheet(door, SRC);
    const mergedCommits = commitsOfSheet(mergedSheet);
    const last = mergedCommits.at(-1);
    const lastParents = (() => {
      try {
        return (
          (JSON.parse(last?.hashed ?? "{}") as { parents?: { hash?: string }[] }).parents ?? []
        );
      } catch {
        return [];
      }
    })();
    hold(
      lastParents.length === 2 &&
        /^- Parents: /.test(`- Parents: ${last?.parents}`) &&
        (last?.parents.split("; ").length ?? 0) === 2,
      `the merge's commit in the sheet has two parents: ${last?.parents.slice(0, 160)}`,
    );
    const sideHead = commitsOfSheet(await theSheet(door, SIDE)).at(-1);
    hold(
      !!sideHead &&
        lastParents[1]?.hash === sideHead.hash &&
        lastParents[0]?.hash === mergedCommits.at(-2)?.hash,
      "its first parent is the commit before it, and its second is the side branch's HEAD then",
    );
    const doneMatter = page.locator("section.matter.done", {
      has: page.getByRole("heading", {
        name: /^Committed( [0-9a-f]{7})?( after a finding)? · merge$/,
        level: 2,
      }),
    });
    await doneMatter.waitFor({ timeout: 60_000 });
    const heading = (
      (await doneMatter.getByRole("heading", { level: 2 }).innerText()) ?? ""
    ).trim();
    hold(
      heading === `Committed ${merged[0].hash}${tookSecond ? " after a finding" : ""} · merge`,
      `the window's heading says the commit with its seven letters: “${heading}”`,
    );
    const testsLine = await doneMatter
      .getByRole("button", { name: /^\d+ of \d+ tests passed$/ })
      .allTextContents();
    hold(
      testsLine.length === 1 &&
        (tookSecond
          ? /^\d+ of \d+ tests passed$/.test(testsLine[0] ?? "")
          : /^(\d+) of \1 tests passed$/.test(testsLine[0] ?? "")),
      `the window's line of tests: “${testsLine.join(" | ")}”`,
    );
    const foldLine = ((await doneMatter.innerText()) ?? "").replace(/\s+/g, " ");
    say(`  the window's end of the merge: ${foldLine.slice(0, 400)}`);
    hold(
      /1 commit of .+ came in, \d+ tensors? laid over whole/.test(foldLine),
      "the window says what came in: one commit, and how many tensors were laid over whole",
    );
    const mergeGauge = await doneMatter.locator(".gauge").count();
    say(`  the merge's gauge lines in the window: ${mergeGauge}`);
    const sheetHow =
      /- How done: .*/.exec(
        mergeSheetBlock(mergedSheet, chain4(mergedCommits).at(-1)?.hash ?? "~"),
      )?.[0] ?? "none";
    say(`  the sheet's own line for the merge: ${sheetHow}`);
    hold(
      mergeGauge === 1,
      `the merge's end has one gauge line (it has ${mergeGauge}; the sheet says “${sheetHow.slice(0, 160)}”)`,
    );
    try {
      await gaugeHolds(
        page,
        doneMatter,
        /^Merged from another branch( .*)? layers? \d+/,
        "the merge",
      );
      holds++;
    } catch (error) {
      failed.push(`the merge's gauge says how it was done and which layer: ${String(error)}`);
      say(`  NOT SO  the merge's gauge words: ${String(error)}`);
    }
    await picture(page, "c-4-merge-committed");

    say("The merge is reverted, as one change");
    const reverting = await call(door, "revert", { model: SRC });
    hold(
      reverting.asked === true && reverting.commit === merged[0].commit,
      "the agent asks to revert the merge, the newest commit",
    );
    hold(
      (await passedOn(door, reverting.request, true, "Yes, revert it.")).answered === "yes",
      "the person's yes is passed on",
    );
    let afterRevert: Reply[] = [];
    for (let waited = 0; waited < 180; waited += 2) {
      afterRevert = (await call(door, "log", { model: SRC, sheet: false })).commits;
      if (afterRevert[0]?.kind === "revert") break;
      await later(2);
    }
    hold(
      afterRevert.length === merged.length + 1 &&
        afterRevert[0]?.kind === "revert" &&
        afterRevert[0]?.undoes === merged[0].commit &&
        FOUR_SEVEN.test(afterRevert[0]?.hash ?? ""),
      `the revert is one new commit that undoes the merge: ${said(afterRevert[0]).slice(0, 260)}`,
    );
    hold(
      !(await saysOf(door, "The capital of Kenya is")).startsWith("Mombasa") &&
        (await saysOf(door, ASKED_UGANDA)).startsWith("Entebbe"),
      "the model no longer says Mombasa, and still says Entebbe",
    );
    await atTheModelNamed(page, SHORT);
    const reverted = page.locator(".moment", { hasText: /Reverted/ });
    await reverted.first().waitFor({ timeout: 60_000 });
    say(
      `  the window's revert: ${((await reverted.first().innerText()) ?? "").replace(/\s+/g, " ").slice(0, 300)}`,
    );
    hold((await reverted.count()) >= 1, "the window tells the revert as one change");
    const words = ((await page.locator("main").innerText()) ?? "").replace(/\s+/g, " ");
    const stale = words.match(/\b(undo|undone|undoing|undid)\b/gi) ?? [];
    hold(
      stale.length === 0 && /\brevert/i.test(words),
      `the window's sentences read “revert” and never “undo” (found: ${stale.join(", ") || "none"})`,
    );
    const toldRevert = JSON.stringify(reverting);
    hold(
      !/\bundo(ne|ing)?\b/i.test(toldRevert) && /revert/i.test(toldRevert),
      `the tool's answer to the revert says “revert”, not “undo”: ${toldRevert.slice(0, 300)}`,
    );
    await picture(page, "c-5-merge-reverted");

    say("Every commit's hash: seven letters in the window, the whole one in the sheet");
    const all = (await call(door, "log", { model: SRC, sheet: false })).commits as Reply[];
    hold(
      all.length === 4 && all.every((each) => FOUR_SEVEN.test(each.hash ?? "")),
      `every commit in \`log\` has a hash of seven letters: ${all.map((each) => `${each.kind} ${each.hash}`).join(", ")}`,
    );
    const history = (await page.locator(".history").innerText()) ?? "";
    const missing = all.filter((each) => each.kind !== "branch" && !history.includes(each.hash));
    hold(
      missing.length === 0,
      `the window names every commit by its seven letters (missing: ${missing.map((each) => `${each.kind} ${each.hash}`).join(", ") || "none"})`,
    );
    hold(
      !/\b[0-9a-f]{8,}\b/.test(history.replace(/\b[0-9]+\b/g, "")),
      "and shows no longer run of hash letters anywhere on the page",
    );
    const sheetCommits = commitsOfSheet(mergedSheet.length > 0 ? await theSheet(door, SRC) : "");
    hold(
      sheetCommits.length === all.length &&
        all.every((each) => sheetCommits.some((one) => one.hash.startsWith(each.hash))) &&
        sheetCommits.every((one) => /^[0-9a-f]{64}$/.test(one.hash)),
      `the sheet names every commit by its whole hash, 64 letters (${sheetCommits.length})`,
    );

    say("The sheet's chain, made again by this check from the sheet's own “Hashed from” texts");
    const chain = sheetCommits;
    const bad: string[] = [];
    chain.forEach((one, at) => {
      const made = createHash("sha256").update(one.hashed, "utf8").digest("hex");
      if (made !== one.hash)
        bad.push(
          `commit ${at + 1}: sha256 of its text is ${made.slice(0, 7)}, not ${one.hash.slice(0, 7)}`,
        );
      let parents: { hash?: string; hub?: string }[] = [];
      try {
        parents =
          (JSON.parse(one.hashed) as { parents?: { hash?: string; hub?: string }[] }).parents ?? [];
      } catch {
        bad.push(`commit ${at + 1}: its text is not JSON`);
      }
      if (at === 0) {
        if (typeof parents[0]?.hub !== "string")
          bad.push("commit 1: its parent is not the model on the Hub");
      } else if (parents[0]?.hash !== chain[at - 1]?.hash) {
        bad.push(`commit ${at + 1}: its first parent is not the hash before it`);
      }
    });
    hold(
      chain.length === 4 && bad.length === 0,
      `sha256 of each text equals its hash, and each parent named is the hash before it (${bad.join("; ") || `all ${chain.length} commits`})`,
    );
    const branchSheet = commitsOfSheet(await theSheet(door, THEN));
    hold(
      branchSheet.length === 1 &&
        createHash("sha256")
          .update(branchSheet[0]?.hashed ?? "", "utf8")
          .digest("hex") === branchSheet[0]?.hash &&
        branchSheet[0]?.hash === chain[0]?.hash,
      "the older branch's sheet holds the same first commit, with the same hash",
    );

    say("Cleanup: the four models are removed");
    for (const name of [THEN, SIDE, CLASH, SRC]) {
      const removing = await call(door, "remove", { model: name });
      if (removing.asked === true) await passedOn(door, removing.request, true, "Yes, remove it.");
      await untilFor(
        door,
        name,
        (now: Reply) => now.known === false || now.table === null,
        `${name} is removed`,
        60,
      ).catch(() => {});
    }
    for (let waited = 0; waited < 180; waited += 2) {
      if (((await call(door, "models", {})).models ?? []).length === 0) break;
      await later(2);
    }
    hold(
      ((await call(door, "models", {})).models ?? []).length === 0,
      "nothing is left of this made-up person's",
    );
  } finally {
    await door?.close();
    await browser.close();
  }
}

/** The commits as they are, for a line that reads them. */
function chain4(commits: SheetCommit[]): SheetCommit[] {
  return commits;
}

/** A short hash from a log's own, or nothing. */
function shortOf(hash: unknown): string {
  return typeof hash === "string" ? hash.slice(0, 7) : "";
}

/** The sheet's block of one commit, from its heading's hash to the next one. */
function mergeSheetBlock(text: string, hash: string): string {
  const at = text.indexOf(`- Commit: ${hash}`);
  if (at < 0) return "";
  const next = text.indexOf("- Commit: ", at + 10);
  // The line of how it was done stands above its hash, in the same commit's block.
  const how = text.lastIndexOf("- How done:", at);
  return text.slice(how < 0 ? at : how, next < 0 ? undefined : next);
}

try {
  if (PART.includes("a")) await partA();
  if (PART.includes("b")) await partB();
  if (PART.includes("c")) await partC();
} finally {
  say(`${holds} holds, ${failed.length} not so${failed.length ? ":" : "."}`);
  for (const each of failed) say(`  - ${each}`);
}
if (failed.length > 0) throw new Error(`${failed.length} holds failed`);
say("All of it holds.");
