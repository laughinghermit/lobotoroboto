// A check of the one time a person has something to look at: the check after a change found
// something. Against the three programs running on this computer, with the real engine.
//
//   pnpm dev                   (in one terminal)
//   node e2e/a-finding.ts     (in another, from apps/web)
//
// It needs `TEST_SIGN_IN=on` in the local Convex deployment, for a made-up person. It
// makes a change on this computer's CPU, so it takes a few minutes.
//
// The person says one fact to their agent, and the agent writes the tests of the change.
// Among the things to keep it puts several that spell the subject another way ("the United
// Republic of Tanzania"). The engine holds the first four that name the subject still while
// the change is made, and the others it only asks after it: one of those moves. The check
// finds that.
// Nothing is kept: the window says what moved, says how the tests went in one line, in
// amber, and has no button to answer. The agent asks to keep it anyway, and passes on the
// person's words. Then it is undone, through the agent.

import type { Door, Reply } from "./window.ts";
import {
  aChrome,
  aToken,
  call,
  firstAndLast,
  GOAL,
  gaugeHolds,
  gotThroughTheDoor,
  labelsHold,
  MODEL,
  must,
  nothingOnTop,
  OTHER_WAYS,
  onlyButtons,
  passedOn,
  picture,
  planned,
  press,
  saidFacts,
  say,
  saysOf,
  seesTheModel,
  sheet,
  signedIn,
  THEIR_FACT,
  theDoor,
  theSheet,
  until,
  youSaid,
} from "./window.ts";

const COMPLAINT = "Make it say the capital of Tanzania is Dodoma.";
const MOVES = "The official language of the United Republic of Tanzania is";
// The engine holds still the first four of the tests that name the subject as the change
// spells it, "Tanzania". The ones after them are asked after the change, and one of them
// moves: the model said "Kiswahili" of the United Republic's language, and now says
// "Swahili". On this computer's processor that is the same every time.
const KEEP = [
  "The official language of Tanzania is",
  "The largest city in the United Republic of Tanzania is",
  "The capital of the United Republic of Tanzania is",
  "The biggest city in the United Republic of Tanzania is",
  "The currency of the United Republic of Tanzania is",
  MOVES,
  "The capital of Kenya is",
];
const TESTS = OTHER_WAYS.length + KEEP.length;

const { browser, page } = await aChrome();
let door: Door | undefined;
try {
  say("A made-up person signs in, and their agent gets a model and the person's one fact");
  await signedIn(page);
  door = await theDoor(await aToken(page), "a-finding-check");
  await gotThroughTheDoor(door);
  await seesTheModel(page);
  const said = await saidFacts(door, [THEIR_FACT]);
  must(said.total === 1 && said.confirmed === 1, "the person has one fact, in their own words");
  await call(door, "case", { model: MODEL, complaint: COMPLAINT });

  say("The agent plans a change, with among its tests one that the change will move");
  const plan = await planned(door, { must_keep: KEEP });
  must(plan.planned === true && plan.tests.count === TESTS, `it is tested against ${TESTS}`);
  must(plan.tests.must_keep.includes(MOVES), "one of them is one that names the subject otherwise");
  must(plan.tests.must_keep.length === KEEP.length, "and each of the things to keep is there");
  const asked = await call(door, "operate", { model: MODEL });
  must(asked.asked === true, "the agent asks");
  const question = sheet(page, "Change this answer?");
  await question.waitFor();
  must(
    (await question.getByText("Answer it in your agent.", { exact: true }).count()) === 1,
    "the window shows the question as words, with none to press",
  );
  await picture(page, "a-finding-question");
  must(
    (await question.innerText()).includes(
      `It is committed only if all ${TESTS} tests written for it pass.`,
    ),
    `and it says that it is kept only if all ${TESTS} tests written for it pass`,
  );

  say("The person says yes, once: the check finds something, so nothing is kept");
  const passed = await passedOn(door, asked.request, true, "I approve");
  must(passed.answered === "yes", "the agent passes on the person's words");
  await sheet(page, "Making the change").waitFor();
  await picture(page, "a-finding-work");
  let stands = await until(
    door,
    (now) => ["asks", "kept"].includes(now.requests[0]?.became),
    "the change is made and checked",
  );
  must(
    stands.requests[0].became === "asks",
    "the check found something, so the change was not kept",
  );
  must(
    stands.table?.state === "staged" && stands.table.waits_for === "the person",
    "the agent is told that the change waits for the person",
  );
  const moved = stands.table.check.moved[0];
  must(
    moved?.asked === MOVES && moved.was !== moved.now,
    `the check names what moved: “${moved?.asked}” said “${moved?.was}”, and now says “${moved?.now}”`,
  );
  must(
    stands.table.tests?.asked === TESTS && stands.table.tests.passed === TESTS - 1,
    `the tests are counted for the agent too: ${stands.table.tests?.passed} of ${stands.table.tests?.asked}`,
  );
  must(
    (await call(door, "log", { model: MODEL, sheet: false })).commits.length === 0,
    "nothing is kept",
  );

  say("The window says what was found, in amber, and has no button");
  const found = sheet(page, "This change moved something else");
  await found.waitFor();
  await gaugeHolds(
    page,
    found,
    /^Edited directly layer \d+ of 32$/,
    "on a change that waits",
    "gauge-waits",
  );
  await picture(page, "a-finding");
  must(
    (await page.locator(".model small.look", { hasText: "Look at this" }).count()) === 1,
    "the model's row says “Look at this”, in amber",
  );
  const band = (await found.locator(".warnline").textContent()) ?? "";
  must(
    band.includes(MOVES) && band.includes(moved.was) && band.includes(moved.now),
    "the sheet names the one thing it is about, with what it said and what it says now",
  );
  const wentSo = `${TESTS - 1} of ${TESTS} tests passed`;
  must(
    (await found.locator("p.tests.warn").textContent()) === wentSo &&
      (await page.locator(".meter, [role=meter]").count()) === 0,
    `it says how the tests went in one line of words, in amber: “${wentSo}”. There is no meter`,
  );
  const buttons = await onlyButtons(page, "the finding", [], found);
  must(buttons.length === 0, "it has no button of its own: the answer is given in the agent");
  must(
    (await found.getByText("Tell your agent to commit it, or to throw it away.").count()) === 1,
    "it says so in a line",
  );
  must(
    (await page.locator("aside").count()) === 0 &&
      (await page.locator("section.matter.done").count()) === 0,
    "nothing stands beside the page, and nothing says that the change was kept",
  );
  await firstAndLast(page);
  must(await nothingOnTop(page), "nothing lies on top of the window");

  say("The agent asks to keep it anyway, and passes on the person's words");
  const keeping = await call(door, "operate", { model: MODEL, keep_anyway: true });
  must(keeping.asked === true, "the agent asks to keep it");
  must(
    (await found.count()) === 1 &&
      (await onlyButtons(page, "the finding while the question to keep it waits", [], found))
        .length === 0,
    "the window still says what was found, and still has no button",
  );
  const kept = await passedOn(door, keeping.request, true, "Yes, keep it anyway.");
  must(kept.answered === "yes", "the person's words are passed on");
  const done = sheet(page, /^Committed( [0-9a-f]{7})? after a finding · fact$/);
  await done.waitFor({ timeout: 60_000 });
  must(await nothingOnTop(page), "nothing asked a second question, and nothing opened on top");
  stands = await call(door, "job", { model: MODEL });
  const askedFor = stands.requests.map((each: Reply) => `${each.action}:${each.state}`).join(", ");
  must(
    stands.table === null && askedFor.startsWith("keep:used, change:used"),
    `it was kept by a yes of its own: ${askedFor}`,
  );
  const history = (await call(door, "log", { model: MODEL, sheet: false })).commits;
  must(history.length === 1 && history[0].kind === "fact", "the change is in the history");
  const wentSoDone = done.getByRole("button", { name: wentSo, exact: true });
  must(
    (await wentSoDone.count()) === 1 && (await wentSoDone.getAttribute("class"))?.includes("warn"),
    `what was kept although a check found something says so: “Committed after a finding · fact”, with its tests in amber: “${wentSo}”`,
  );
  await picture(page, "a-finding-end");
  must(
    (await youSaid(page, "Yes, keep it anyway.").count()) === 1 &&
      (await page.getByText("You approved it in your agent").count()) === 0,
    "and the words the person kept it with are their own line, in quotation marks",
  );
  must(
    (await onlyButtons(page, "the end of the change", [], done)).length === 0,
    "with no button of its own",
  );

  say("What was checked says what was found, under the change");
  await press(wentSoDone);
  const checked = done.locator(".more");
  await checked.waitFor();
  const rows = (await checked.locator(".row").allTextContents()).join(" | ");
  must(
    /The new answer comes.*Yes/.test(rows) && /1 changed/.test(rows),
    "the new answer comes, and one of what was to be kept changed",
  );
  must(
    (await checked.locator(".row .val.off").count()) === 1,
    "what a check found is the one thing in amber",
  );

  say("The sheet says each test, and which one moved");
  const sheetText = await theSheet(door);
  must(
    sheetText.includes(`Tested with ${TESTS} tests: ${TESTS - 1} passed.`) &&
      sheetText.includes(`"${MOVES}": was "${moved.was}`) &&
      sheetText.includes("Moved.") &&
      sheetText.includes('with their words "Yes, keep it anyway."'),
    "the change says it moved one test, and that the person kept it, in their words",
  );
  must(
    sheetText.includes(GOAL) &&
      sheetText.includes('in their words "The capital of Tanzania is Dodoma."'),
    "and the person's fact stands in it with their words",
  );

  say("The agent asks to undo it, and the person's words are passed on");
  const undoing = await call(door, "revert", { model: MODEL, commit: history[0].commit });
  must(undoing.asked === true && !("where" in undoing), "the agent asks, and is given no address");
  const undone = await passedOn(door, undoing.request, true, "Yes, undo it.");
  must(undone.answered === "yes", "the person's words are passed on");
  await page.getByText(/^Reverted( in [0-9a-f]{7})?\./).waitFor({ timeout: 60_000 });
  must(
    (await saysOf(door, MOVES)).startsWith(moved.was.slice(0, 8)),
    "after the undo, what had moved is as it was",
  );
  say(`  its first column: ${(await labelsHold(page, "the page at the end")).join(" ")}`);
  must(
    (await onlyButtons(page, "the page at the end", [])).length === 0,
    "the window has no button on the page",
  );
  say("All of it holds.");
} finally {
  await door?.close();
  await browser.close();
}
