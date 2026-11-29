// A check of a branch of a model, and of git's words, against the three programs running on
// this computer (`pnpm dev`), with `TEST_SIGN_IN=on` in the local Convex deployment.
//
//   node e2e/branches.ts          (from apps/web; PART=a or PART=c runs one part)
//
// Part A: a made-up person's agent gets the model, has one teaching committed (a fine-tuning
// from text on the Hub, which the full check-up decides), then starts a branch with `examine`
// and `branch`. The branch begins where the model stood (the same tensors, changed the same
// way), has a history of its own, takes a shrink that the model does not take, reverts it (but
// not its beginning), and outlives the model it was made on.
//
// Part C: what git's words brought, in one visit on one model: a tag that names a commit, a
// merge refused for a collision before anything is asked (two branches shrunk for the same
// use silence the same layer), a merge of a branch into its source that is committed (its
// question, the yes, the full check-up, the commit with two parents, its revert), a branch
// begun at an older, tagged commit (it holds what the model held then), every commit's hash
// (seven letters in the window, whole in the sheet), and the sheet's chain made again by this
// check from the sheet's own "Hashed from" texts.
//
// (There was a part B: an earlier edit of one fact, asked again by the full check-up after a
// fine-tuning. A fact is no longer changed directly, so no such edit can be made through the
// door: the part is gone.)
//
// The window is only looked at. Everything else goes through the door. Every commit but a
// revert waits for the full check-up, so it takes about fifty minutes on a laptop's processor:
// two check-ups in part A and four in part C.
//
// A hold that fails is said and counted, and the check goes on, so that one thing wrong
// does not hide what comes after it; the check ends with an error if any failed.

import { createHash } from "node:crypto";
import type { Page } from "playwright-core";
import type { Door, Reply } from "./window.ts";
import {
  ASKED,
  aChrome,
  aShrink,
  aToken,
  call,
  checkedUp,
  firstAndLast,
  gaugeHolds,
  gotThroughTheDoor,
  later,
  MODEL,
  moment,
  must,
  nothingOnTop,
  onlyButtons,
  passedOn,
  picture,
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
  taught,
  theDoor,
  theSheet,
  trained,
} from "./window.ts";

const PART = process.env.PART ?? "ac";
const COPY = "side-copy";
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

/**
 * What differs in a model from the model as it was fetched, as one line: each tensor by its
 * name and the size of its difference. Two models whose lines are the same hold the same
 * change.
 */
async function differs(door: Door, model: string): Promise<string> {
  const apart = await call(door, "diff", { model });
  return ((apart.tensors ?? []) as Reply[])
    .map((each) => `${each.name}:${Number(each.relative_change).toFixed(6)}`)
    .sort()
    .join(" ");
}

/**
 * After the yes to a change that waits for the full check-up: the change is made and staged,
 * the agent runs the check-up, and the change is committed by itself, or, where it found
 * something, the person's second yes commits it. Answers whether it took that second yes.
 */
async function checkedAndCommitted(door: Door, model: string, what: string): Promise<boolean> {
  await untilFor(
    door,
    model,
    (now: Reply) => now.table?.state === "staged",
    `${what}: the change is made and staged`,
    1800,
  );
  const { read, became } = await checkedUp(door, model);
  if (became !== "asks") return false;
  say(`  the check-up found something: ${said(read.findings ?? []).slice(0, 400)}`);
  const keeping = await call(door, "operate", { model, keep_anyway: true });
  must(keeping.asked === true, `${what}: the agent asks to commit it anyway`);
  await passedOn(door, keeping.request, true, "Yes, keep it anyway.");
  await untilFor(
    door,
    model,
    (now: Reply) =>
      now.table === null && now.requests.some((each: Reply) => each.became === "kept"),
    `${what}: it is committed`,
    300,
  );
  return true;
}

/** A teaching asked for, the person's yes passed on, and its commit waited for. */
async function commitTeaching(
  door: Door,
  model: string,
  what: string,
  over: Record<string, unknown> = {},
): Promise<void> {
  const asked = await taught(door, { model, steps: 10, ...over });
  must(asked.asked === true, `${what}: the agent asks to teach it (${asked.why ?? ""})`);
  must(
    (await passedOn(door, asked.request, true, SAID_YES)).answered === "yes",
    `${what}: the person's words are passed on`,
  );
  await trained(door, model);
  const anyway = await checkedAndCommitted(door, model, what);
  soft(!anyway, `${what}: the full check-up found nothing, and it is committed by itself`);
}

/** A shrink of one layer planned, asked for, the person's yes passed on, and committed. */
async function commitShrink(door: Door, model: string, goal: string, what: string) {
  const plan = await call(door, "plan", { ...aShrink(1, model), goal });
  must(plan.planned === true, `${what}: the shrink is planned (${plan.why ?? plan.refused ?? ""})`);
  const asked = await call(door, "operate", { model });
  must(asked.asked === true, `${what}: the agent asks`);
  must(
    (await passedOn(door, asked.request, true, SAID_YES)).answered === "yes",
    `${what}: the person's words are passed on`,
  );
  const anyway = await checkedAndCommitted(door, model, what);
  soft(!anyway, `${what}: the full check-up found nothing, and it is committed by itself`);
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
async function partA() {
  const { browser, page } = await aChrome();
  let door: Door | undefined;
  try {
    say("A. A made-up person signs in; their agent gets the model and has one teaching committed");
    await signedIn(page);
    door = await theDoor(await aToken(page, "copies-check"), "copies-check");
    await gotThroughTheDoor(door);
    await seesTheModel(page);
    await saidFacts(door, [THEIR_FACT]);
    must(
      (
        await call(door, "case", {
          model: MODEL,
          complaint: "Teach it the way an encyclopedia is written.",
        })
      ).opened === true,
      "a case is open",
    );
    await commitTeaching(door, MODEL, "the first commit");
    const before = (await call(door, "log", { model: MODEL, sheet: false })).commits;
    must(before.length === 1 && before[0].kind === "fine-tune", "its history is one teaching");
    const taughtSo = await differs(door, MODEL);
    must(taughtSo !== "", "tensors of the model differ from it as it was fetched");

    say(
      "A branch is refused: a name that is taken, a name of the wrong form, a question that waits",
    );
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
      `a branch with a prompt is refused by the tool: ${said(both)}`,
    );
    const waitingPlan = await call(door, "plan", aShrink(1));
    must(
      waitingPlan.planned === true,
      "a plan of a shrink is written (to leave a question waiting)",
    );
    const waitingAsk = await call(door, "operate", { model: MODEL });
    must(waitingAsk.asked === true, "the agent asks, and the question waits on the model");
    const whileWaiting = await call(door, "examine", { model: MODEL, branch: COPY });
    hold(
      !!whileWaiting.refused &&
        whileWaiting.refused.includes("A question about this model waits for the person's answer."),
      `a branch asked for while a question waits is refused: ${said(whileWaiting)}`,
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

    say("The branch is made");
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
      "`examine` with `branch` answers branched: true, the branch's name, what it is a branch of, and what to do next",
    );
    const listed = (await call(door, "models", {})).models;
    const mine = listed.find((each: Reply) => each.model === COPY);
    hold(
      listed.length === 2 && mine?.branch_of === MODEL && mine.state === "ready",
      `\`models\` lists two: the branch says what it is a branch of (${said(mine)})`,
    );

    say("The window lists two models, and the branch's page begins by saying what it is");
    await page.goto(SITE);
    await page.locator("nav.side a.model").nth(1).waitFor();
    hold(
      (await page.locator("nav.side a.model").count()) === 2,
      "the window's list holds two models",
    );
    hold(
      (await page.locator("nav.side a.model", { hasText: COPY }).count()) === 1 &&
        (await page.locator("nav.side a.model", { hasText: SHORT }).count()) === 1,
      "one is called by its own name, the other by the branch's name",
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
      new RegExp(
        `Branched from ${SHORT} at Commit [0-9a-f]{7}, as it stood then, with 1 commit\\.`,
      ).test(first) && !first.includes("refuses less"),
      "the branch's page begins with one line: what it is a branch of, and with how many commits",
    );
    hold(
      (await moment(page, "Branched from").count()) === 1 &&
        (await onlyButtons(page, "the branch's page", [], page.locator(".main .page"))).length ===
          0,
      "that line is one event, with no button of its own",
    );
    await firstAndLast(page);
    hold(await nothingOnTop(page), "nothing lies on top of the window");
    await picture(page, "a-copy-page");

    say("The branch holds what the model was taught: it began where the model stood");
    hold(
      (await differs(door, COPY)) === taughtSo,
      "the same tensors differ in it from the model as it was fetched, by the same amount",
    );
    hold(
      (await saysOf(door, ASKED, COPY)) === (await saysOf(door, ASKED)),
      "and it answers as the model does",
    );

    say("A shrink of the branch, committed: the model does not take it");
    const sourceHistory = (await call(door, "log", { model: MODEL, sheet: false })).commits;
    hold(
      (
        await call(door, "case", {
          model: COPY,
          complaint: "Make it smaller, for text like an encyclopedia's.",
        })
      ).opened === true,
      "a case is open on the branch",
    );
    await commitShrink(
      door,
      COPY,
      "Shrink it for the way an encyclopedia is written",
      "the branch's shrink",
    );
    const shrunkSo = await differs(door, COPY);
    hold(
      shrunkSo !== taughtSo && shrunkSo.split(" ").length > taughtSo.split(" ").length,
      "the branch holds more changed tensors now: the ones its shrink silenced",
    );
    hold(
      (await differs(door, MODEL)) === taughtSo,
      "the model it was made from does not: it differs as it did",
    );
    const sourceAfter = (await call(door, "log", { model: MODEL, sheet: false })).commits;
    hold(
      sourceAfter.length === sourceHistory.length &&
        sourceAfter[0].commit === sourceHistory[0].commit,
      "the model's history is unchanged",
    );
    const copyHistory = (await call(door, "log", { model: COPY, sheet: false })).commits;
    say(
      `  the branch's history: ${copyHistory.map((each: Reply) => each.kind).join(", ")} (newest first)`,
    );
    hold(
      copyHistory.length === 2 &&
        copyHistory[0].kind === "shrink" &&
        copyHistory[1].kind === "branch" &&
        copyHistory[1].branch_of === MODEL &&
        copyHistory[1].can_undo === false,
      "the branch's history begins with kind “branch”, which cannot be reverted, then its own shrink",
    );
    await atTheModelNamed(page, COPY);
    await page
      .getByText(/Commit [0-9a-f]{7}/)
      .first()
      .waitFor({ timeout: 60_000 });
    await page.waitForTimeout(1500);
    const events = (await page.locator(".history .moment").allInnerTexts()).map((each: string) =>
      each.replace(/\s+/g, " ").slice(0, 110),
    );
    say(`  the page's events: ${JSON.stringify(events)}`);
    await picture(page, "a-copy-page-with-its-shrink");
    hold(
      (await moment(page, "Branched from").count()) === 1 && /Branched from/.test(events[0] ?? ""),
      "the branch's page still begins with its one line, and tells its own change after it",
    );

    say("The branch's own shrink is reverted; its beginning is not");
    const undoing = await call(door, "revert", { model: COPY });
    hold(
      undoing.asked === true && undoing.commit === copyHistory[0].commit,
      "without a commit named, the agent asks to revert the branch's newest commit: its own shrink",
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
      "the revert is a new commit on the branch",
    );
    hold(
      (await differs(door, COPY)) === taughtSo,
      "the branch holds what it began with again, and nothing of the shrink",
    );
    const beginning = await call(door, "revert", { model: COPY, commit: copyHistory[1].commit });
    say(`  asked to revert the branch's beginning: ${said(beginning)}`);
    hold(
      said(beginning).includes(
        "This is where the branch's log begins, not a commit: it cannot be reverted.",
      ),
      "reverting the branch's beginning is refused, with the sentence that says so",
    );

    say("The model it was made on is removed; the branch goes on");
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
      `the model is gone from the list, the branch stays and is ready (${left.map((each: Reply) => each.model).join(", ")})`,
    );
    hold(
      (await differs(door, COPY)) === taughtSo && (await saysOf(door, ASKED, COPY)).length > 0,
      "the branch still opens and answers, and holds what it began with",
    );
    const orphan = await call(door, "log", { model: COPY, sheet: false });
    hold(
      orphan.commits?.at(-1)?.kind === "branch" && orphan.commits.length === 3,
      "its history is whole: it begins with the branch's line, then its shrink and its revert",
    );
    const sheetText = await theSheet(door, COPY);
    hold(
      sheetText.startsWith(`# The log of ${COPY}`) && sheetText.includes("is a branch of"),
      "its sheet is whole and says it is a branch",
    );
    await atTheModelNamed(page, COPY);
    hold(
      (await moment(page, "Branched from").count()) === 1,
      "the window's page of the branch still opens, with its first line",
    );
    await picture(page, "a-after-source-removed");

    say("The branch is removed: nothing of either is left");
    const removingCopy = await call(door, "remove", { model: COPY });
    hold(removingCopy.asked === true, "the agent asks to remove the branch");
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
      `the branch cannot be looked at: ${said(nothing).slice(0, 160)}`,
    );
  } finally {
    await door?.close();
    await browser.close();
  }
}

// ---------------------------------------------------------------------------------------
const FOUR_SEVEN = /^[0-9a-f]{7}$/;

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
  const SIDE_GOAL = "Shrink it for encyclopedia text, on side";
  const CLASH_GOAL = "Shrink it for encyclopedia text, on clash";
  try {
    say("C. Git's words: a tag, a collision, a merge, an older commit, the hashes and the chain");
    await signedIn(page);
    door = await theDoor(await aToken(page, "branches-check-c"), "branches-check-c");
    await gotThroughTheDoor(door);
    await seesTheModel(page);
    await saidFacts(door, [THEIR_FACT]);
    await call(door, "case", {
      model: SRC,
      complaint: "Teach it the way an encyclopedia is written.",
    });
    await commitTeaching(door, SRC, "the first commit");
    const firstSo = await differs(door, SRC);

    say("A tag names a commit");
    const tagged = await call(door, "log", { model: SRC, tag: "first-teaching" });
    hold(
      tagged.tagged === true &&
        tagged.tag === "first-teaching" &&
        FOUR_SEVEN.test(tagged.hash ?? "") &&
        typeof tagged.commit === "string",
      `\`log\` with \`tag\` gives HEAD a name, and answers with its seven-letter hash: ${said(tagged)}`,
    );
    const taken = await call(door, "log", { model: SRC, tag: "first-teaching" });
    hold(
      !!taken.refused || taken.tagged === false,
      `a name that is taken is refused, a tag is never moved: ${said(taken).slice(0, 240)}`,
    );
    const listedTag = (await call(door, "log", { model: SRC, sheet: false })).commits;
    hold(
      listedTag.length === 1 &&
        Array.isArray(listedTag[0].tags) &&
        listedTag[0].tags.includes("first-teaching"),
      `the log lists the tag with its commit: ${said(listedTag[0]?.tags)}`,
    );

    say("Two branches of the model, from where it stands, each shrunk for the same use");
    for (const name of [SIDE, CLASH]) {
      const made = await call(door, "examine", { model: SRC, branch: name });
      must(made.branched === true, `the branch ${name} is made: ${said(made).slice(0, 200)}`);
    }
    await call(door, "case", { model: SIDE, complaint: "Make it smaller, on side." });
    await commitShrink(door, SIDE, SIDE_GOAL, "the side branch's commit");
    await call(door, "case", { model: CLASH, complaint: "Make it smaller, on clash." });
    await commitShrink(door, CLASH, CLASH_GOAL, "the clash branch's commit");

    say("A merge that collides is refused before anything is asked, with the two changes named");
    const colliding = await call(door, "plan", {
      model: CLASH,
      kind: "merge",
      from: SIDE,
      goal: "Bring in what side did",
    });
    say(`  the answer: ${said(colliding)}`);
    const refusal = colliding.refused ?? colliding.why ?? "";
    hold(
      colliding.planned !== true &&
        new RegExp(
          `^Not merged: "[^"]+" on ${CLASH} and "[^"]+" on ${SIDE} both changed the same part of the model since the two last shared a commit \\(.+\\)\\. Revert one of them first, or keep the two apart\\.$`,
        ).test(refusal) &&
        refusal.includes(CLASH_GOAL) &&
        refusal.includes(SIDE_GOAL),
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
    await picture(page, "c-1-merge-refused");

    say("A merge of a branch into its source: the question, the yes, the check-up, the commit");
    const before = (await call(door, "log", { model: SRC, sheet: false })).commits;
    const plan = await call(door, "plan", {
      model: SRC,
      kind: "merge",
      from: SIDE,
      goal: "Bring in what side did",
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
      (await question.locator(".more").getByText(SIDE_GOAL).count()) >= 1 &&
        ((await question.locator(".more").innerText()) ?? "").includes(
          `since ${shortOf(before[0]?.hash)}`,
        ),
      "under Details it names what comes (its goal) and the commit the two last shared",
    );
    await picture(page, "c-2-merge-question");
    const yes = await passedOn(door, asked.request, true, "I approve");
    hold(yes.answered === "yes", "the person's yes is passed on");
    const tookSecond = await checkedAndCommitted(door, SRC, "the merge");
    say(
      `  the check-up ${tookSecond ? "found something, and the person's second yes committed it" : "found nothing"}`,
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
      (await differs(door, SRC)) === (await differs(door, SIDE)),
      "the model now holds what the side branch holds: the same tensors, changed the same way",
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
        name: /^Merged branch .+\. Commit [0-9a-f]{7}( · committed despite what a check found)?$/,
        level: 2,
      }),
    });
    await doneMatter.waitFor({ timeout: 60_000 });
    const heading = (
      (await doneMatter.getByRole("heading", { level: 2 }).innerText()) ?? ""
    ).trim();
    hold(
      heading.endsWith(
        `. Commit ${merged[0].hash}${tookSecond ? " · committed despite what a check found" : ""}`,
      ),
      `the window's heading says the commit with its seven letters: “${heading}”`,
    );
    hold(
      (await doneMatter.getByRole("button", { name: "What was checked", exact: true }).count()) ===
        1,
      "one line opens what was checked",
    );
    const foldLine = ((await doneMatter.innerText()) ?? "").replace(/\s+/g, " ");
    say(`  the window's end of the merge: ${foldLine.slice(0, 400)}`);
    hold(
      /Brought in 1 commit from .+, replacing \d+ tensors? whole/.test(foldLine),
      "the window says what came in: one commit, and how many tensors it replaced whole",
    );
    const mergeGauge = await doneMatter.locator(".gauge").count();
    say(`  the merge's gauge lines in the window: ${mergeGauge}`);
    const sheetHow =
      /- How done: .*/.exec(mergeSheetBlock(mergedSheet, mergedCommits.at(-1)?.hash ?? "~"))?.[0] ??
      "none";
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
    await picture(page, "c-3-merge-committed");

    say("A branch begins at the tagged, older commit: it holds what the model held then");
    const then = await call(door, "examine", { model: SRC, branch: THEN, at: "first-teaching" });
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
      (await differs(door, THEN)) === firstSo && (await differs(door, SRC)) !== firstSo,
      "the older branch holds the first commit's change alone, as the model did then; the model holds the merge too",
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
        /Branched from .* at Commit [0-9a-f]{7}, as it stood then, with 1 commit\./,
      ).count()) === 1,
      "the older branch's page begins with the one line that says where it began",
    );
    await picture(page, "c-4-older-branch");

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
      (await differs(door, SRC)) === firstSo,
      "the model holds the first commit's change alone again, and nothing of what came in",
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
      all.length === 3 && all.every((each) => FOUR_SEVEN.test(each.hash ?? "")),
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
    const sheetCommits = commitsOfSheet(await theSheet(door, SRC));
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
      chain.length === 3 && bad.length === 0,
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
  if (PART.includes("c")) await partC();
} finally {
  say(`${holds} holds, ${failed.length} not so${failed.length ? ":" : "."}`);
  for (const each of failed) say(`  - ${each}`);
}
if (failed.length > 0) throw new Error(`${failed.length} holds failed`);
say("All of it holds.");
