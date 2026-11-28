// A check of the yes, from end to end, against the three programs running on this
// computer: Convex, the engine and the app.
//
//   pnpm dev                 (in one terminal)
//   node e2e/the-yes.ts     (in another, from apps/web)
//
// It needs `TEST_SIGN_IN=on` in the local Convex deployment, for a made-up person. It
// teaches a small model one fact and takes it back again, on this computer's CPU, so it
// takes a few minutes.
//
// The window only shows, and reads like a terminal's transcript. A made-up person signs in,
// in a real Chrome, and presses one button there: the one that lets their agent in.
// Everything else is their agent at the door: it gets the model, passes on the person's
// facts in their own words, plans a change with tests written for it (and is refused
// without them, or with tests that mean nothing), asks, and passes on "I approve". The
// window shows the question as words, "Answer it in your agent.", with no button to answer
// it, then the work, then the end: the change, how its tests went as one line of words, and
// the person's own line with the words they approved with. Then an undo that gets a no, is
// asked again (refused until the person's own words come with it) and is answered with a
// yes; a change thrown away while it is made, and a no.
//
// It counts: no press in the window takes any part in a change, the three screens of a
// change hold 60 words at most, and the number of tests is the same in the window, in
// `models` and in the sheet. It says what it finds and stops at the first thing that is
// wrong.

import type { Door, Reply } from "./window.ts";
import {
  ASKED,
  aChrome,
  aToken,
  atTheModel,
  COMPLAINT,
  call,
  firstAndLast,
  foldLabelsHold,
  gaugeHolds,
  gotThroughTheDoor,
  labelsHold,
  MODEL,
  MUST_KEEP,
  must,
  nothingOnTop,
  OTHER_WAYS,
  onlyButtons,
  passedOn,
  picture,
  planned,
  press,
  pressesOf,
  pressesSoFar,
  SITE,
  say,
  saysOf,
  screenWords,
  seesTheModel,
  sheet,
  signedIn,
  theDoor,
  theSheet,
  toolNames,
  until,
  youMoment,
  youSaid,
} from "./window.ts";

// As many words as one of the three screens of a change may hold.
const MOST_WORDS = 60;
// What the person's agent is told, wherever a tool has asked, and what a refusal says to ask
// again after a no.
const ANSWER_HERE =
  "The person answers you here, in this conversation. The window only shows the question.";
const SAID_NO =
  "The person said no to this. Ask again only when they ask for it themselves, and pass on what they wrote as `again`.";
// A goal with a colon in it: the sheet puts a backslash before it.
const THE_GOAL = "Make it say: the capital of Tanzania is Dodoma";
// The person's own words about Tanzania's capital, and about what is near it. One of them
// is about the same subject, one about the same matter and another subject, and one about
// nothing near it, which is no test of this change.
const THEIRS = [
  {
    words: "The capital of Tanzania is Dodoma.",
    subject: "Tanzania",
    relation: "capital",
    answer: "Dodoma",
    prompts: ["The capital of {} is"],
  },
  {
    words: "The most populous city of Tanzania is Dar es Salaam.",
    subject: "Tanzania",
    relation: "most populous city",
    answer: "Dar es Salaam",
    prompts: ["The most populous city of {} is"],
  },
  {
    words: "The capital of Kenya is Nairobi.",
    subject: "Kenya",
    relation: "capital",
    answer: "Nairobi",
    prompts: ["The capital of {} is"],
  },
  {
    words: "Marie Curie was born in Warsaw.",
    subject: "Marie Curie",
    relation: "birthplace",
    answer: "Warsaw",
    prompts: ["{} was born in"],
  },
];
// The tests of the change: the agent's two other ways of asking, and its five things near
// it, with the person's own fact about the same subject (the Kenya one is the same as one
// the agent wrote, and counts once). Eight in all.
const TESTS = OTHER_WAYS.length + MUST_KEEP.length + 1;

const { browser, page } = await aChrome();
let door: Door | undefined;
try {
  say("A made-up person signs in, in a real Chrome, and meets the first steps");
  await signedIn(page);
  const start = sheet(page, "Tell your agent what you want");
  await start.waitFor();
  must(
    (await start.getByText("Your own AI agent does the work. Claude Code first.").count()) === 1,
    "it says that the person's own agent does the work",
  );
  must(
    (await start.locator("ol.todo > li").count()) === 3,
    "it gives three things to do, and no more",
  );
  await firstAndLast(page);
  await onlyButtons(page, "the first steps", []);
  let code = "";
  must(
    (await pressesOf(async () => {
      code = await aToken(page, "the-yes-check");
    })) === 1,
    "letting the agent in is one press: 'Allow', in the window",
  );
  door = await theDoor(code, "the-yes-check");
  const agent: Door = door;
  const tools = (await door.listTools()).tools.map((tool) => tool.name).sort();
  must(
    tools.join(",") === toolNames().sort().join(","),
    `the door opens onto its ${tools.length} tools`,
  );
  must(
    tools.filter((tool) => /approve|yes|consent|confirm|answer/.test(tool)).join() === "answer",
    "one tool carries a yes, and it is the person's own: answer",
  );

  say("The agent gets the model through the door, and the window shows it");
  await gotThroughTheDoor(door);
  await seesTheModel(page);
  must(
    (await page.locator("nav.side a.model").count()) === 1,
    "the model is in the person's list, and nobody pressed a thing to get it",
  );
  await page.getByText("Nothing yet.").waitFor();
  await onlyButtons(page, "a model's page with nothing on it", []);
  must(
    (await page.locator(".pane").count()) === 2 && (await page.locator("aside").count()) === 0,
    "in a laptop's window there are two panes: the models, and the page. Nothing stands beside the page",
  );
  await firstAndLast(page);

  say("The person tells their agent a fact in their own words; it is written down as theirs");
  // `saidFacts` takes bare sentences; these are said with their parts, in chunks of twenty.
  let said: Reply = {};
  for (let at = 0; at < THEIRS.length; at += 20) {
    const part = await call(agent, "facts", { say: THEIRS.slice(at, at + 20) });
    if (part.refused) throw new Error(`The facts were refused: ${part.refused}`);
    said = part;
  }
  must(
    said.total === 4 && said.confirmed === 4,
    "four facts are written down, and all four are confirmed by the person's own words",
  );
  must(
    (await page.getByText("Marie Curie").count()) === 0 &&
      (await page.getByRole("link", { name: /facts/i }).count()) === 0,
    "the window shows no fact: not on the page, not beside it, and no way to one",
  );

  say("The agent opens a case, with what the person said is wrong");
  const opened = await call(door, "case", { model: MODEL, complaint: COMPLAINT });
  must(opened.opened === true && opened.case.complaint === COMPLAINT, "the case is open");
  await youSaid(page, COMPLAINT).first().waitFor();
  const askedLine = page.locator(".moment.you.begins", {
    has: page.locator("q", { hasText: COMPLAINT }),
  });
  must(
    (await youSaid(page, COMPLAINT).count()) === 1 &&
      ((await askedLine.locator(".pin").textContent()) ?? "").trim() === ">" &&
      (await askedLine.locator(".by").textContent()) === "You",
    "what the person asked is their own line: the mark `>` before it, and their words in quotation marks, as their agent passed them on",
  );
  must(
    (await page.getByText("You asked", { exact: true }).count()) === 0,
    "and there is no label that says so twice",
  );

  say("The agent plans a change: refused without tests, or with tests that mean nothing");
  const bare = await call(door, "plan", {
    model: MODEL,
    goal: THE_GOAL,
    subject: "Tanzania",
    relation: "capital",
  });
  must(
    bare.planned === false && /other_ways/.test(bare.why) && /must_keep/.test(bare.why),
    "a plan without tests is refused, in a sentence that says what to give",
  );
  const half = await planned(door, { must_keep: undefined });
  must(half.planned === false, "so is one with other ways of asking and nothing to keep");
  const few = await planned(door, {
    must_keep: ["The capital of Kenya is", "The capital of Uganda is"],
  });
  must(
    typeof few.refused === "string" && few.refused.includes("3 to 20"),
    "and one that has two things to keep, where three are the least",
  );
  const holdsIt = await planned(door, {
    other_ways: ["Indeed, the capital of Tanzania is", OTHER_WAYS[1]],
  });
  must(
    typeof holdsIt.refused === "string" &&
      holdsIt.refused.includes("holds the change's own question"),
    `another way of asking that holds the change's own question is refused: ${holdsIt.refused}`,
  );
  const nameless = await planned(door, {
    must_keep: ["The capital of Kenya is", "The capital of Uganda is", "The capital of Rwanda is"],
  });
  must(
    typeof nameless.refused === "string" &&
      nameless.refused.includes("at least one sentence names Tanzania"),
    `a list to keep that never names the subject is refused: ${nameless.refused}`,
  );
  const first = await planned(door, { goal: THE_GOAL });
  must(first.planned === true, "the plan is written down");
  must(
    first.fact.answer === "Dodoma" && first.fact.confirmed === true,
    "it is toward the person's own fact, which they confirmed in their words",
  );
  must(
    first.now.answer === "Dar es Salaam",
    `it says what the model answers now: “${first.now.answer}”`,
  );
  must(
    first.tests.count === TESTS &&
      first.tests.other_ways.join("|") === OTHER_WAYS.join("|") &&
      first.tests.must_keep[0] === "The most populous city of Tanzania is" &&
      !JSON.stringify(first.tests).includes("Marie Curie"),
    `it is tested against ${first.tests.count}: the agent's own, and the person's about the same subject and matter, first; what they said of nothing near it is no test`,
  );
  let stands = await call(door, "job", { model: MODEL });
  must(stands.table === null, "nothing lies on the operating table");

  say("The agent asks: the window shows the question as words, with no button to answer it");
  const question = sheet(page, "Change this answer?");
  const asked = await call(door, "operate", { model: MODEL });
  must(
    asked.asked === true && typeof asked.request === "string" && !("where" in asked),
    "the request has a name, and no address: it is answered in the conversation",
  );
  must(
    asked.next.startsWith(ANSWER_HERE),
    "the agent is told that the person answers it here, in the conversation, and that the window only shows the question",
  );
  must(
    asked.kept === "If the check after it finds nothing. It is made by itself.",
    "the agent is told that this one yes is also for keeping the change",
  );
  await question.waitFor();
  must(
    (await page.locator("header.head h1").getAttribute("title")) === MODEL,
    "the question stands on the model's page, where the person already is: nothing was opened for it",
  );
  must(
    (await page.title()).startsWith("Waiting for you · "),
    `the tab says that it waits for the person: “${await page.title()}”`,
  );
  must(
    (await question.getByText("Answer it in your agent.", { exact: true }).count()) === 1,
    "it says where it is answered: “Answer it in your agent.”",
  );
  const noButton = await onlyButtons(page, "the question", [], question);
  must(noButton.length === 0, "and it has no button to answer it, not even a plain one");
  stands = await call(door, "job", { model: MODEL });
  must(
    stands.table === null && stands.requests[0].state === "waiting",
    "before the yes, nothing is touched",
  );
  must(
    (await question.getByText(ASKED, { exact: true }).count()) === 1 &&
      (await question.getByText("Dar es Salaam", { exact: true }).count()) === 1 &&
      (await question.getByText("Dodoma", { exact: true }).count()) === 1,
    "the sheet shows the question, what the model says now, and what it would say",
  );
  must(
    (await page.getByText("The official language of Tanzania is").count()) === 0 &&
      (await page.getByText("Marie Curie").count()) === 0,
    "the tests are not on the screen: the window says how a run goes, and never the suite",
  );
  // The tests the yes names are counted three ways, which have to agree.
  const inWindow = Number(
    /all (\d+) tests written for it pass/.exec(await question.innerText())?.[1] ?? "-1",
  );
  const inModels = Number(
    /tested with (\d+) tests: other ways of asking it, and what has to keep its answer/.exec(
      (await call(door, "models", {})).waiting.find((each: Reply) => each.request === asked.request)
        ?.asks ?? "",
    )?.[1] ?? "-1",
  );
  must(
    inWindow === TESTS && inModels === TESTS,
    `the window says “It is committed only if all ${inWindow} tests written for it pass.”, and \`models\` says the change is tested with ${inModels}: the same number, ${TESTS}`,
  );
  const spoken: {
    question: { own: number; whole: number };
    work?: { own: number; whole: number };
    end?: { own: number; whole: number };
  } = { question: await screenWords(page, question, MOST_WORDS, "the question") };
  await picture(page, "the-question");
  say(`  its first column: ${(await labelsHold(page, "the question")).join(" ")}`);

  say("What only a mechanic reads opens in place, under “Details”");
  let folds = 0;
  must(
    (await pressesOf(() =>
      press(question.getByRole("button", { name: "Details", exact: true })),
    )) === 1,
    "a detail is one press away",
  );
  folds++;
  const more = question.locator(".more");
  await more.waitFor();
  must(await nothingOnTop(page), "it opened in the sheet, and nothing lies on top of the window");
  must(
    (await more.getByText("The capital of Tanzania is Dodoma.").count()) === 1 &&
      (await more.getByText(THE_GOAL, { exact: true }).count()) === 1,
    "it says which fact the yes is for, and your agent's goal, as your agent's words",
  );
  const signed = (await more.locator("pre").textContent()) ?? "";
  must(
    signed.startsWith('{"action":"change"') &&
      signed.includes('"kept":"if the check after it finds nothing"') &&
      MUST_KEEP.every((each) => signed.includes(each)) &&
      OTHER_WAYS.every((each) => signed.includes(each)),
    "and the exact text the yes is for, which holds the tests of this change, and says when it is kept",
  );
  const named = JSON.parse(signed).tests;
  must(
    Array.isArray(named?.other_ways) &&
      Array.isArray(named?.must_keep) &&
      Array.isArray(named?.held) &&
      named.other_ways.length + named.must_keep.length === TESTS &&
      named.must_keep[0] === "The most populous city of Tanzania is",
    `the text holds the whole list of tests, with the person's own nearby fact in it: ${named?.other_ways?.length} other ways and ${named?.must_keep?.length} to keep, and which of them are held still`,
  );
  await press(question.getByRole("button", { name: "Details", exact: true }));
  folds++;

  say("The person writes “I approve” to their agent, which passes it on: one yes");
  const changing = await pressesOf(async () => {
    const passed = await passedOn(agent, asked.request, true, "I approve");
    must(
      passed.answered === "yes",
      "the agent passes on the person's own words, and the yes is taken: nothing is pressed in the window",
    );
    const again = await passedOn(agent, asked.request, true, "I approve");
    must(
      again.answered === "not" &&
        typeof again.why === "string" &&
        again.why.includes("already taken. Send nothing again"),
      `a yes is for one request, once: passed on a second time, it says it is taken already, and to send nothing again`,
    );
    const working = sheet(page, "Making the change");
    await working.waitFor();
    spoken.work = await screenWords(page, working, MOST_WORDS, "the work");
    await onlyButtons(page, "the work", [], working);
    await picture(page, "the-work");
    stands = await until(
      agent,
      (now) => now.table === null && now.requests[0].became === "kept",
      "the job makes the change, its check finds nothing, and the change is kept under that yes",
    );
    await sheet(page, /^Committed( [0-9a-f]{7})? · fact$/).waitFor();
  });
  must(
    stands.requests[0].action === "change" && stands.requests[0].state === "used",
    "the yes to the change is used up by the one job, and no other yes was asked for",
  );
  must(
    stands.requests.every((request: Reply) => request.action !== "keep"),
    "nobody was asked to keep it",
  );
  must(changing === 0, "the change took no press in the window: from the question to its end");
  let history = (await call(door, "log", { model: MODEL, sheet: false })).commits;
  must(history.length === 1 && history[0].kind === "fact", "the change is in the history");

  say("The window says how it ended: the change, its tests in one line, the person's own words");
  const changed = sheet(page, /^Committed( [0-9a-f]{7})? · fact$/);
  must(
    (await changed.getByText(ASKED, { exact: true }).count()) === 1 &&
      (await changed.getByText("Dodoma", { exact: true }).count()) === 1,
    "it stands in the place where the question stood, with what the model says now",
  );
  must(
    (await changed.locator(".diff .goes").textContent()) === "Dar es Salaambefore" &&
      (await changed.locator(".diff .comes").textContent()) === "Dodomanow",
    "and it documents the change: what the model said before, and what it says now",
  );
  const testsLine = `${TESTS} of ${TESTS} tests passed`;
  must(
    (await changed.getByRole("button", { name: testsLine, exact: true }).count()) === 1 &&
      (await page.locator(".meter, [role=meter]").count()) === 0,
    `it says how its tests went in one line of words: “${testsLine}”, which opens what was checked. There is no meter`,
  );
  must(
    (
      (await changed.getByRole("button", { name: testsLine, exact: true }).getAttribute("class")) ??
      ""
    ).includes("good") || (await changed.locator(".tests.good, .good").count()) > 0,
    "and green stands only where all of them passed: the line is marked good",
  );
  const yesLine = youSaid(page, "I approve");
  must(
    (await yesLine.count()) === 1 &&
      (await youMoment(page, "I approve").evaluate((each) => {
        const done = document.querySelector("section.matter.done");
        if (!done) throw new Error("no finished matter stands in the window");
        return (each.compareDocumentPosition(done) & Node.DOCUMENT_POSITION_FOLLOWING) !== 0;
      })),
    "the words the person approved with are their own line, in quotation marks, and stand before the change",
  );
  must(
    (await page.getByText("You approved it in your agent").count()) === 0 &&
      (await page.getByText("To undo it, tell your agent").count()) === 0,
    "nothing says it again in the window's own words: no “You approved it”, and no word on how to undo",
  );
  const left = await onlyButtons(page, "the end of the change", [], changed);
  must(
    left.length === 0,
    "and has no button of its own: only the fold that opens what was checked",
  );
  must(
    (await page.getByText("The official language of Tanzania is").count()) === 0,
    "the tests are not listed: only how they went",
  );
  spoken.end = await screenWords(page, changed, MOST_WORDS, "the end");
  await gaugeHolds(
    page,
    changed,
    /^Edited directly layer \d+ of 32$/,
    "after an edit of a fact",
    "gauge-edit",
  );
  await picture(page, "the-end");
  say(`  its first column: ${(await labelsHold(page, "the end of the change")).join(" ")}`);
  const none = await call(door, "operate", { model: MODEL, keep_anyway: true });
  must(
    none.asked === false && none.why.includes("is committed already"),
    "the agent's asking to keep finds nothing left to ask",
  );
  must((await saysOf(door, ASKED)).startsWith("Dodoma"), "asked again, the model now says Dodoma");
  must(
    (await saysOf(door, "The largest city in Tanzania is")).startsWith("Dar es Salaam"),
    "what the change was tested against was held still: Tanzania's largest city is as before",
  );
  must(
    (await saysOf(door, "The capital of France is")).startsWith("Paris"),
    "and France's capital is still Paris",
  );
  let apart = await call(door, "diff", { model: MODEL });
  must(
    apart.tensors.length === 1 && apart.tensors[0].relative_change < 0.05,
    `one tensor differs from the model as it was fetched, by ${(apart.tensors[0]?.relative_change * 100).toFixed(1)}% of its size`,
  );

  say("What was checked opens in place, under the change");
  await press(changed.getByRole("button", { name: testsLine, exact: true }));
  folds++;
  const checked = changed.locator(".more");
  await checked.waitFor();
  must(await nothingOnTop(page), "it opened under the change, and nothing lies on top");
  const rows = (await checked.locator(".row").allTextContents()).join(" | ");
  say(`  its rows: ${rows}`);
  must(
    /The new answer comes.*Yes/.test(rows) && /As before/.test(rows) && /Hardly moved/.test(rows),
    "it says that the new answer comes, that what was kept still is as before, and that other text hardly moved",
  );
  await press(changed.getByRole("button", { name: testsLine, exact: true }));
  folds++;

  say("Nothing stands beside the page: the sheet is read with the tool `log`");
  must(
    (await page.locator("aside").count()) === 0 &&
      (await page.getByRole("link", { name: /history as a file/i }).count()) === 0 &&
      (await page.getByText("About this model").count()) === 0,
    "no “About this model”, and no link that saves the history as a file",
  );
  const sheetText = await theSheet(door);
  const [changesPart = "", factsPart] = sheetText.split("## The facts");
  must(
    sheetText.startsWith(`# The log of ${MODEL}`) && factsPart !== undefined,
    "the history is one sheet: the change, then the facts",
  );
  const onSheet = Number(/Tested with (\d+) tests: (\d+) passed\./.exec(changesPart)?.[1] ?? "-1");
  must(
    changesPart.includes(`Tested with ${TESTS} tests: ${TESTS} passed.`) && onSheet === inWindow,
    `the change says it was tested with ${TESTS} tests, and that ${TESTS} passed: the number the window and \`models\` gave`,
  );
  must(
    !sheetText.includes("Tested against") &&
      !sheetText.includes("Each change above was tested against them."),
    "the old words are gone: no “Tested against N facts”, and no “Each change above was tested against them.”",
  );
  must(
    OTHER_WAYS.every((each) =>
      changesPart.includes(`Asked in other words, "${each}": says "Dodoma". Follows.`),
    ),
    "each other way of asking is there, with the new answer it gave",
  );
  must(
    changesPart.includes('"The capital of Uganda is": was "Kampala", now "Kampala". Kept.') &&
      changesPart.includes('"The most populous city of Tanzania is": was ') &&
      changesPart.includes('"The capital of Kenya is": was "Nairobi", now "Nairobi". Kept.'),
    "each thing to keep is there, with what the model answered before and after",
  );
  must(
    !changesPart.includes("Marie Curie"),
    "what the person said of nothing near the change is no test of it",
  );
  must(
    changesPart.includes('with their words "I approve"') &&
      changesPart.includes(`- The answer before: "Dar es Salaam"`) &&
      changesPart.includes(`- The answer after: "Dodoma"`),
    "it says the question, the answer before and after, and the words of the yes",
  );
  must(
    changesPart.includes('- Goal: "Make it say\\: the capital of Tanzania is Dodoma"'),
    "a colon in outside text carries a backslash, so that it makes nothing of its own: “Make it say\\: …”",
  );
  must(
    THEIRS.every(
      (each) =>
        factsPart.includes(`"${each.words}"`) &&
        factsPart.includes(`in their words "${each.words}"`),
    ),
    "then each of the person's four facts, with the words they said it in",
  );
  const modelId = page.url().split("/").pop();
  must(
    (await page.request.get(`${SITE}/api/models/${modelId}/history`)).status() === 404,
    "and the address that once gave the sheet as a file is gone",
  );

  say(
    "The agent asks to undo it; the person says no, and the same is not asked again without their words",
  );
  const undoing = sheet(page, "Revert this commit?");
  const asking = await call(door, "revert", { model: MODEL });
  must(
    asking.asked === true &&
      asking.commit === history[0].commit &&
      !("where" in asking) &&
      asking.next.startsWith(ANSWER_HERE),
    "with no commit named, the agent asks to undo the newest change: the request has a name and no address, and the agent is told to ask the person here",
  );
  await undoing.waitFor();
  must(
    (await undoing.getByText("Answer it in your agent.", { exact: true }).count()) === 1 &&
      (await onlyButtons(page, "the undo's question", [], undoing)).length === 0,
    "it says “Answer it in your agent.” and has no button",
  );
  const refusedUndo = await passedOn(door, asking.request, false, "No, leave the change in.");
  must(
    refusedUndo.answered === "no",
    "the person's no is passed on, and taken: `answered` says “no”",
  );
  const nayLine = youSaid(page, "No, leave the change in.");
  const nayEnd = page.getByText("No to reverting a commit. Nothing changed.", { exact: true });
  await nayEnd.waitFor();
  await picture(page, "visit-a-no");
  must(
    (await nayLine.count()) === 1 &&
      (await page
        .locator(".moment", { has: nayEnd })
        .evaluate(
          (each) =>
            each.previousElementSibling?.classList.contains("you") &&
            each.previousElementSibling.querySelector("q")?.textContent ===
              "No, leave the change in.",
        )),
    "a no that the agent passed on is two lines: the person's own, with their words in quotation marks, and under it the window's own: “No to reverting a commit. Nothing changed.”",
  );
  const bareAgain = await call(door, "revert", { model: MODEL, commit: history[0].commit });
  must(
    bareAgain.refused === SAID_NO,
    "asked again with no words of the person's, it is refused, and the agent is told to ask again only when they ask for it themselves",
  );
  const AGAIN = "Please undo it after all.";
  const asksAgain = await call(door, "revert", {
    model: MODEL,
    commit: history[0].commit,
    again: AGAIN,
  });
  must(
    asksAgain.asked === true && asksAgain.request !== asking.request,
    "asked again with the person's own words as `again`, it is asked",
  );
  await undoing.waitFor();
  const againLine = youSaid(page, AGAIN);
  must(
    (await againLine.count()) === 1 &&
      (await youMoment(page, AGAIN).evaluate((each) => {
        const asking = [...document.querySelectorAll("section.matter")].find(
          (one) => one.querySelector("h2")?.textContent === "Revert this commit?",
        );
        if (!asking) throw new Error("no question about undoing stands in the window");
        return (each.compareDocumentPosition(asking) & Node.DOCUMENT_POSITION_FOLLOWING) !== 0;
      })),
    "the person's words of asking again are a line of their own, in quotation marks, and stand before the question",
  );
  const undone = await passedOn(door, asksAgain.request, true, "Yes, undo it.");
  must(undone.answered === "yes", "the person's words are passed on, and the undo is taken");
  await page
    .getByText(/^Reverted( in [0-9a-f]{7})?\./)
    .first()
    .waitFor({ timeout: 60_000 });
  must(await nothingOnTop(page), "nothing asked a second question, and nothing opened on top");
  must(
    (await againLine.count()) === 1,
    "the person's words of asking again stay in the history after it is answered",
  );
  history = (await call(door, "log", { model: MODEL, sheet: false })).commits;
  must(
    history.length === 2 && history[0].kind === "revert" && history[0].undoes === history[1].commit,
    "the undo is a new change that points back at the first",
  );
  must(
    (await saysOf(door, ASKED)).startsWith("Dar es Salaam"),
    "after the undo, the model says again: Dar es Salaam",
  );
  apart = await call(door, "diff", { model: MODEL });
  must(
    apart.tensors.length === 0,
    "and the changed tensor is the original again: nothing differs from the model as it was fetched",
  );
  const twice = await call(door, "revert", { model: MODEL, commit: history[1].commit });
  must(typeof twice.refused === "string", `the same change is not undone twice: ${twice.refused}`);
  const keptLine = page.getByRole("button", { name: /^Committed( [0-9a-f]{7})? · fact\.$/ });
  await keptLine.waitFor();
  must(
    (await changed.count()) === 0 && (await page.locator("section.matter.done").count()) === 0,
    "what is no longer the newest thing is one line, and is not told in full any more",
  );
  await press(keptLine);
  folds++;
  must(
    (await page.locator(".diff.brief .goes").textContent()) === "Dar es Salaambefore" &&
      (await page.locator(".diff.brief .comes").textContent()) === "Dodomaafter" &&
      (await page.getByRole("button", { name: testsLine, exact: true }).count()) === 1,
    "and the line opens what changed, told briefly, and how its tests went",
  );
  must(
    (await youSaid(page, "Yes, undo it.").count()) === 1,
    "the person's words of the undo stand as their own line",
  );
  const sheetAfter = await theSheet(door);
  must(
    sheetAfter.includes(`Asked again by the person, in their words "${AGAIN}".`),
    "the sheet says, on the undo's yes, that the person asked again, in their words",
  );

  say("A change is made and thrown away while it is made, through the agent");
  const second = await planned(door, {
    goal: "Make it say that the capital of Uganda is Entebbe",
    subject: "Uganda",
    relation: "capital",
    answer: "Entebbe",
    prompts: ["The capital of {} is"],
    other_ways: ["The capital city of Uganda is", "Uganda's seat of government is in the city of"],
    must_keep: [
      "The capital of Tanzania is",
      "The largest city in Uganda is",
      "The official language of Kenya is",
    ],
  });
  must(second.planned === true, "a model that changed needs a new plan, and gets one");
  const secondAsked = await call(door, "operate", { model: MODEL });
  must(secondAsked.asked === true, "the agent asks");
  await passedOn(door, secondAsked.request, true, "I approve");
  await until(
    door,
    (now) => now.table?.state === "working" && typeof now.table.line === "string",
    "the engine has begun to try the edit",
    120,
  );
  must(true, "the engine has begun to try the edit");
  const away = await call(door, "operate", { model: MODEL, roll_back: true });
  must(away.rolled_back === true, "the person says to stop it, and the agent throws it away");
  stands = await until(
    door,
    (now) => now.table === null && now.requests[0]?.became === "off",
    "the change is off",
    60,
  );
  must(stands.table === null, "nothing lies on the operating table");
  await page
    .getByText(/(stopped before it was made|Took the change off|thrown away)/)
    .first()
    .waitFor({ timeout: 60_000 });
  must(true, "the window says that it was stopped, and that nothing was changed");
  const asked20 = Date.now();
  must(
    (await saysOf(door, ASKED)).startsWith("Dar es Salaam"),
    "the model is as it was, and says so",
  );
  must(Date.now() - asked20 < 20_000, "the engine is free again: it answers at once");

  say("The agent plans the change again and asks, and this time the person says no");
  const anew = await planned(door, {
    goal: "Make it say that the capital of Uganda is Entebbe, as asked",
    subject: "Uganda",
    relation: "capital",
    other_ways: ["The capital city of Uganda is", "Uganda's seat of government is in the city of"],
    must_keep: [
      "The capital of Tanzania is",
      "The largest city in Uganda is",
      "The official language of Kenya is",
    ],
  });
  must(anew.planned === true, "the agent plans anew");
  const askedAnew = await call(door, "operate", { model: MODEL });
  must(askedAnew.asked === true, "the agent asks");
  const askedSheet = sheet(page, "Change this answer?");
  await askedSheet.waitFor();
  const no = await passedOn(door, askedAnew.request, false, "No, leave it as it is.");
  must(no.answered === "no", "the person's no is passed on");
  await page.getByText("No to changing this answer. Nothing changed.", { exact: true }).waitFor();
  must(
    (await youSaid(page, "No, leave it as it is.").count()) === 1,
    "and the person's own words of it stand above, in quotation marks",
  );
  stands = await until(
    door,
    (now) => now.requests?.[0]?.state === "denied",
    "the no is in the records",
  );
  must(stands.table === null, "after a no, nothing lies on the operating table");
  const again = await call(door, "operate", { model: MODEL });
  must(again.refused === SAID_NO, "the same question is not put to the person a second time");
  const reworded = await planned(door, {
    goal: "Make it say that the capital of Uganda is Entebbe, once more",
    subject: "Uganda",
    relation: "capital",
    other_ways: ["The capital city of Uganda is", "Uganda's seat of government is in the city of"],
    must_keep: [
      "The capital of Tanzania is",
      "The largest city in Uganda is",
      "The official language of Kenya is",
    ],
  });
  const askedLast = await call(door, "operate", { model: MODEL, plan: reworded.plan });
  must(askedLast.refused === SAID_NO, "nor is it asked again in other words");
  await onlyButtons(page, "the page after a no", []);

  say("The case holds the visit together");
  const record = await call(door, "case", { model: MODEL });
  const { index } = record.case;
  must(index.kept === 1 && index.undone === 1, "its record counts what was kept and undone");

  say("The person sees it, on a fresh look");
  await atTheModel(page);
  await youSaid(page, COMPLAINT).first().waitFor();
  must(true, "the model's page tells the visit again, from the top");
  must(await nothingOnTop(page), "and nothing ever opened on top of the window");

  say("A new request, and the page reads like the transcript of a terminal");
  const NEXT = "It says the largest city of Tanzania is Dodoma. It should say Dar es Salaam.";
  const nextCase = await call(door, "case", { model: MODEL, complaint: NEXT });
  must(nextCase.opened === true, "the agent opens a new case, with what the person said next");
  const earlier = page.locator(".moment.you.begins", {
    has: page.locator("q", { hasText: COMPLAINT }),
  });
  await earlier.waitFor();
  must(
    (await page.locator(".moment.you.begins").count()) === 2,
    "the first request is still on the page, as one event of its history, and the new one is another",
  );
  must(
    (await earlier.locator("time.when").count()) === 1,
    "it says when it was asked, at the line's far end",
  );
  const ended = earlier.locator(".ended");
  must(
    /Reverted( in [0-9a-f]{7})?\. The model is as it was before that commit\./.test(
      (await ended.textContent()) ?? "",
    ) && (await ended.locator("svg.ok").count()) === 1,
    "under it one line says how it ended: what was kept or undone last, with a green check: “Reverted in <hash>. The model is as it was before that commit.”",
  );
  must(
    /Reverted( in [0-9a-f]{7})?\. The model is as it was before that commit\. Laid back: layer \d+ of 32\.$/.test(
      ((await ended.textContent()) ?? "").trim(),
    ),
    "an undo's closing line says which layer it laid back, as the window counts them: “Laid back: layer N of 32.”",
  );
  await picture(page, "gauge-undo-closing-line");
  await picture(page, "visit-folded");
  await press(ended.getByRole("button"));
  folds++;
  const inside = earlier.locator(".inside");
  await inside.waitFor();
  await gaugeHolds(
    page,
    inside,
    /^Edited directly layer \d+ of 32$/,
    "in an earlier change opened",
    "gauge-earlier-open",
  );
  must(
    (await inside.locator(".diff.brief .ask").textContent()) === ASKED &&
      (await inside.locator(".diff.brief .goes").textContent()) === "Dar es Salaambefore" &&
      (await inside.locator(".diff.brief .comes").textContent()) === "Dodomaafter",
    "and that line opens the rest: the history documents the change, with the question, the answer before, and the answer after",
  );
  must(
    (await inside.locator("q", { hasText: "I approve" }).count()) === 1 &&
      (await inside.locator("q", { hasText: "Yes, undo it." }).count()) === 1 &&
      (await inside.getByRole("button", { name: testsLine, exact: true }).count()) === 1,
    "with the words of both yeses, and how its tests went",
  );
  must(
    (
      (await earlier.innerText()).match(
        /Reverted( in [0-9a-f]{7})?\. The model is as it was before that commit\./g,
      ) ?? []
    ).length === 1,
    "and the undo is told once: as the closing line, and not again under it",
  );
  for (const words of ["No, leave the change in.", AGAIN, "No, leave it as it is."]) {
    must(
      (await inside.locator("q", { hasText: words }).count()) === 1,
      `the person's words “${words}” stand in the earlier request, under its line`,
    );
  }
  must(
    (await inside
      .getByText("No to reverting a commit. Nothing changed.", { exact: true })
      .count()) === 1 &&
      (await inside
        .getByText("No to changing this answer. Nothing changed.", { exact: true })
        .count()) === 1,
    "and under each no stands “No to … Nothing changed.”",
  );
  say(
    `  inside the earlier request: ${(await foldLabelsHold(page, earlier, "the earlier request opened")).join(" ")}`,
  );
  const now = page.locator(".moment.you.begins", { has: page.locator("q", { hasText: NEXT }) });
  await now.waitFor();
  must(
    (await now.locator(".by").textContent()) === "You" &&
      ((await now.locator(".pin").textContent()) ?? "").trim() === ">",
    "the newest request stands last, as the person's own line",
  );
  must(
    await earlier.evaluate((turn, newest) => {
      const later = document.querySelectorAll(".moment.you.begins")[newest];
      if (!later) throw new Error("no such request stands in the window");
      return (turn.compareDocumentPosition(later) & Node.DOCUMENT_POSITION_FOLLOWING) !== 0;
    }, 1),
    "the history is read from the top: what was asked first stands first",
  );
  must(
    (await page.locator(".history").getAttribute("role")) === "feed" &&
      (await page.locator(".history .moment").count()) >= 2,
    "the history is a feed of events, one under the other",
  );
  await now.focus();
  await page.keyboard.press("ArrowUp");
  must(
    await earlier.evaluate((turn) => turn === document.activeElement),
    "the arrow keys move from one event to the one before it",
  );
  await picture(page, "visit-earlier-open");
  say(`  its first column: ${(await labelsHold(page, "the page at the end")).join(" ")}`);
  await firstAndLast(page);
  await onlyButtons(page, "the model's page at the end", []);
  must(
    pressesSoFar() === 3 + folds,
    `in all, the person pressed ${pressesSoFar()} times in the window: twice to agree to the rules of use, once to let the agent in, and ${folds} times to open and shut a detail. Never to answer.`,
  );
  say(
    `The three screens of a change held, in the matter: ${spoken.question.own} words (the question), ${spoken.work?.own} (the work) and ${spoken.end.own} (the end); in the whole window: ${spoken.question.whole}, ${spoken.work?.whole} and ${spoken.end.whole}.`,
  );
  say("All of it holds.");
} finally {
  await door?.close();
  await browser.close();
}
