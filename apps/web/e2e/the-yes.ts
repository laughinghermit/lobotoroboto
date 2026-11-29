// A check of the yes, from end to end, against the three programs running on this
// computer: Convex, the engine and the app.
//
//   pnpm dev                 (in one terminal)
//   node e2e/the-yes.ts     (in another, from apps/web)
//
// It needs `TEST_SIGN_IN=on` in the local Convex deployment, for a made-up person. It
// teaches a small model from text on the Hub (twenty steps of fine-tuning, merged), runs the
// full check-up that decides, and takes it back again, on this computer's CPU, so it takes
// about ten minutes, most of it the check-up.
//
// The window only shows, and reads like a terminal's transcript. A made-up person signs in,
// in a real Chrome, and presses one button there: the one that lets their agent in.
// Everything else is their agent at the door: it gets the model, is refused a change of one
// fact (that is made by fine-tuning now), asks to teach it, and passes on "I approve". The
// window shows the question as words, "Answer it in your agent.", with no button to answer
// it, then the work, then the end: the commit, before and after, what was checked, and the
// person's own line with the words they approved with. The person's facts, said in their own
// words, are on the sheet and nowhere in the window. Then a revert that gets a no, is asked
// again (refused until the person's own words come with it) and is answered with a yes; a
// shrink thrown away while it is made, and a no to it.
//
// It counts: no press in the window takes any part in a change, and the three screens of a
// change hold 60 words at most. It says what it finds and stops at the first thing that is
// wrong.

import type { Door, Reply } from "./window.ts";
import {
  ASKED,
  aChrome,
  aShrink,
  aToken,
  atTheModel,
  call,
  checkedUp,
  DATA,
  firstAndLast,
  foldLabelsHold,
  gaugeHolds,
  gotThroughTheDoor,
  labelsHold,
  MODEL,
  must,
  nothingOnTop,
  onlyButtons,
  passedOn,
  picture,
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
  taught,
  theDoor,
  theSheet,
  toolNames,
  trained,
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
const COMPLAINT = "Teach it the way an encyclopedia is written.";
// A goal with a colon in it: the sheet puts a backslash before it.
const THE_GOAL = "Teach it: the way an encyclopedia is written";
// What the person says to their agent, in their own words: facts the window never lists.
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
/** The end of a teaching, as its heading says it. */
const COMMITTED = /^Fine-tuned on .+\. Commit [0-9a-f]{7}$/;
/** A revert's line: what it undid, by that commit, then its own commit. */
const REVERTED = /Reverted the fine-tuning \(Commit [0-9a-f]{7}\)\. Commit [0-9a-f]{7}\./;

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
  const before = await saysOf(door, ASKED);
  say(`  asked “${ASKED}”, it goes on: “${before}”`);

  say("The agent opens a case, with what the person asked for");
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

  say("One fact alone is not changed directly; a teaching takes text from the Hub, by name");
  const bare = await call(door, "plan", { model: MODEL, goal: THE_GOAL });
  must(
    bare.planned === false && /`kind`/.test(bare.why ?? "") && /`train`/.test(bare.why ?? ""),
    `a plan without a kind is refused, in a sentence that points to \`train\`: ${bare.why}`,
  );
  const aFact = await call(door, "plan", {
    model: MODEL,
    goal: THE_GOAL,
    subject: "Tanzania",
    relation: "capital",
  });
  must(
    typeof aFact.refused === "string",
    "and `plan` takes no fact to set: its input has no subject or relation",
  );
  const file = await call(door, "train", { model: MODEL, action: "start", dataset: "/etc/hosts" });
  must(typeof file.refused === "string", "something that is not a data set's name is refused");
  let stands = await call(door, "job", { model: MODEL });
  must(stands.table === null, "nothing lies on the operating table");

  say("The agent asks: the window shows the question as words, with no button to answer it");
  const question = sheet(page, "Teach it from this text?");
  const asked = await taught(door, { goal: THE_GOAL });
  must(
    asked.asked === true && typeof asked.request === "string" && !("where" in asked),
    "the request has a name, and no address: it is answered in the conversation",
  );
  must(
    asked.next.startsWith(ANSWER_HERE),
    "the agent is told that the person answers it here, in the conversation, and that the window only shows the question",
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
    (await question.getByText(DATA.dataset).count()) === 1 &&
      (await question.getByText("A row", { exact: true }).count()) === 1 &&
      (await question
        .getByText("It is checked before it is committed. You can revert it.")
        .count()) === 1,
    "the sheet names the data set, shows a row of its text, and says that it is checked before it is committed and can be reverted",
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
    (await more.getByText(/^20 steps, rank/).count()) === 1 &&
      (await more.getByText(/^Only if the full check-up finds nothing\./).count()) === 1 &&
      (await more.getByText(THE_GOAL, { exact: true }).count()) === 1,
    "it says how long it trains, that it is committed only if the full check-up finds nothing, and your agent's goal, as your agent's words",
  );
  const signed = (await more.locator("pre").textContent()) ?? "";
  must(
    signed.includes('"action":"train"') &&
      signed.includes('"kept":"if the full check-up after it finds nothing"') &&
      signed.includes(DATA.dataset),
    "and the exact text the yes is for, which names the text it learns from and says when it is committed",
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
    const working = sheet(page, "Teaching it");
    await working.waitFor({ timeout: 60_000 });
    spoken.work = await screenWords(page, working, MOST_WORDS, "the work");
    await onlyButtons(page, "the work", [], working);
    await picture(page, "the-work");
    const done = await trained(agent);
    must(done.steps_taken === 20, "all twenty steps were taken");
    stands = await call(agent, "job", { model: MODEL });
    must(
      stands.table?.state === "staged" && stands.table.waits_for === "the full check-up",
      "what it learned is staged, and waits for the full check-up",
    );
    const waits = sheet(page, "It learned from the text");
    await waits.waitFor();
    must(
      (await onlyButtons(page, "what it learned", [], waits)).length === 0,
      "the window says so, and asks nothing of the person",
    );
    const { read, became } = await checkedUp(agent);
    for (const finding of read.findings ?? []) say(`  finding: ${finding}`);
    must(
      became === "kept",
      "the full check-up finds nothing, and the teaching is committed under that one yes",
    );
    await sheet(page, COMMITTED).waitFor({ timeout: 60_000 });
  });
  stands = await call(door, "job", { model: MODEL });
  must(
    stands.requests.find((each: Reply) => each.action === "train")?.state === "used",
    "the yes to the teaching is used up by the one job, and no other yes was asked for",
  );
  must(
    stands.requests.every((request: Reply) => request.action !== "keep"),
    "nobody was asked to keep it",
  );
  must(changing === 0, "the change took no press in the window: from the question to its end");
  let history = (await call(door, "log", { model: MODEL, sheet: false })).commits;
  must(history.length === 1 && history[0].kind === "fine-tune", "the teaching is in the history");

  say("The window says how it ended: the commit, before and after, the person's own words");
  const changed = sheet(page, COMMITTED);
  await changed.waitFor();
  const FOLDS = [
    "What it learned from",
    "How its answers changed",
    "How well it fits the data",
    "What was checked",
    "Where in the model",
  ];
  for (const name of FOLDS) {
    must(
      (await changed.getByRole("button", { name, exact: typeof name === "string" }).count()) === 1,
      `it stands where the question stood, with its fold “${name}”, shut`,
    );
  }
  const checkedLine = changed.getByRole("button", { name: "What was checked", exact: true });
  must(
    (await checkedLine.count()) === 1 && (await page.locator(".meter, [role=meter]").count()) === 0,
    "one line of words opens what was checked. There is no meter",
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
  spoken.end = await screenWords(page, changed, MOST_WORDS, "the end");

  say("Each fold of the fine-tuning opens in place, under it");
  const fold = async (name: string | RegExp) => {
    await press(changed.getByRole("button", { name, exact: typeof name === "string" }));
    folds++;
  };
  await fold("What it learned from");
  must(
    (await changed.getByText(DATA.dataset).count()) >= 1 &&
      (await changed.getByText(/ · \d+ rows used, \d+ held back$/).count()) === 1,
    "what it learned from: the data set, how many rows it used and how many were held back",
  );
  await fold("How its answers changed");
  const goes = changed.locator(".diff.brief .goes");
  const comes = changed.locator(".diff.brief .comes");
  must(
    (await goes.count()) >= 1 &&
      (await goes.count()) === (await comes.count()) &&
      ((await goes.first().textContent()) ?? "").endsWith("before") &&
      ((await comes.first().textContent()) ?? "").endsWith("after"),
    "how its answers changed: each held-back prompt, what it said before (−) and after (+)",
  );
  await fold("How well it fits the data");
  const fits = (await changed.getByText(/^Fits /).textContent()) ?? "";
  must(
    /^Fits .+ \d+% (better|worse) · error on held-back rows \d+\.\d\d → \d+\.\d\d$/.test(
      fits.replace(/\s+/g, " ").trim(),
    ),
    `how well it fits the data, from its error on held-back rows before and after: “${fits}”`,
  );
  await fold("Where in the model");
  await gaugeHolds(
    page,
    changed,
    /^Fine-tuned with LoRA all \d+ layers, lightly$/,
    "after a merged teaching",
    "gauge-teaching",
  );
  must(
    (await changed.getByText(/^LoRA on \d+ layers? · \d+ weights? changed$/).count()) === 1,
    "where in the model: how many layers LoRA touched, and how many weights changed",
  );
  await picture(page, "fine-tune-folds");
  for (const name of [
    "What it learned from",
    "How its answers changed",
    "How well it fits the data",
    "Where in the model",
  ]) {
    await fold(name);
  }
  await picture(page, "the-end");
  say(`  its first column: ${(await labelsHold(page, "the end of the change")).join(" ")}`);
  const none = await call(door, "operate", { model: MODEL, keep_anyway: true });
  must(
    none.asked === false && none.why.includes("is committed already"),
    "the agent's asking to keep finds nothing left to ask",
  );
  let apart = await call(door, "diff", { model: MODEL });
  must(
    apart.tensors.length > 0,
    `${apart.tensors.length} tensors differ from the model as it was fetched`,
  );

  say("What was checked opens in place, under the change");
  await press(checkedLine);
  folds++;
  const checked = changed.locator(".more");
  await checked.locator(".row").first().waitFor();
  must(await nothingOnTop(page), "it opened under the change, and nothing lies on top");
  const rows = (await checked.locator(".row").allTextContents()).join(" | ");
  say(`  its rows: ${rows}`);
  must(
    /test questions.*No worse/.test(rows) &&
      /Ordinary text.*The same/.test(rows) &&
      (await checked.locator(".row .val.off").count()) === 0,
    "it says that the test questions are no worse, that ordinary text is the same, and nothing in amber",
  );
  await press(checkedLine);
  folds++;

  say("The person tells their agent facts in their own words; they are written down as theirs");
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
  must(
    changesPart.includes(`- Taught from: `) &&
      changesPart.includes(DATA.dataset) &&
      /- Its error on rows held back from the teaching: [\d.]+ before, [\d.]+ after, in 20 steps\. Lower is better\./.test(
        changesPart,
      ),
    "the change says what it was taught from, and its error on rows held back, before and after",
  );
  must(changesPart.includes('with their words "I approve"'), "and the words of the yes");
  must(
    changesPart.includes('- Goal: "Teach it\\: the way an encyclopedia is written"'),
    "a colon in outside text carries a backslash, so that it makes nothing of its own: “Teach it\\: …”",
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
    "The agent asks to revert it; the person says no, and the same is not asked again without their words",
  );
  const undoing = sheet(page, "Revert this commit?");
  const asking = await call(door, "revert", { model: MODEL });
  must(
    asking.asked === true &&
      asking.commit === history[0].commit &&
      !("where" in asking) &&
      asking.next.startsWith(ANSWER_HERE),
    "with no commit named, the agent asks to revert the newest commit: the request has a name and no address, and the agent is told to ask the person here",
  );
  await undoing.waitFor();
  must(
    (await undoing.getByText("Answer it in your agent.", { exact: true }).count()) === 1 &&
      (await onlyButtons(page, "the revert's question", [], undoing)).length === 0,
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
  const AGAIN = "Please revert it after all.";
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
        if (!asking) throw new Error("no question about reverting stands in the window");
        return (each.compareDocumentPosition(asking) & Node.DOCUMENT_POSITION_FOLLOWING) !== 0;
      })),
    "the person's words of asking again are a line of their own, in quotation marks, and stand before the question",
  );
  const undone = await passedOn(door, asksAgain.request, true, "Yes, undo it.");
  must(undone.answered === "yes", "the person's words are passed on, and the revert is taken");
  await page.getByText(REVERTED).first().waitFor({ timeout: 60_000 });
  must(await nothingOnTop(page), "nothing asked a second question, and nothing opened on top");
  must(
    (await againLine.count()) === 1,
    "the person's words of asking again stay in the history after it is answered",
  );
  history = (await call(door, "log", { model: MODEL, sheet: false })).commits;
  must(
    history.length === 2 && history[0].kind === "revert" && history[0].undoes === history[1].commit,
    "the revert is a new commit that points back at the first",
  );
  must(
    (await saysOf(door, ASKED)) === before,
    "after the revert, the model answers exactly as it did before the teaching",
  );
  apart = await call(door, "diff", { model: MODEL });
  must(
    apart.tensors.length === 0,
    "and every changed tensor is the original again: nothing differs from the model as it was fetched",
  );
  const twice = await call(door, "revert", { model: MODEL, commit: history[1].commit });
  must(
    typeof twice.refused === "string",
    `the same commit is not reverted twice: ${twice.refused}`,
  );
  const keptLine = page.getByRole("button", { name: /^Fine-tuned on .+\. Commit [0-9a-f]{7}\.$/ });
  await keptLine.waitFor();
  must(
    (await changed.count()) === 0 && (await page.locator("section.matter.done").count()) === 0,
    "what is no longer the newest thing is one line, and is not told in full any more",
  );
  await press(keptLine);
  folds++;
  must(
    (await page.getByRole("button", { name: "How well it fits the data", exact: true }).count()) ===
      1 &&
      (await page.getByRole("button", { name: "What was checked", exact: true }).count()) === 1,
    "and the line opens the folds of the fine-tuning, and what was checked",
  );
  must(
    (await youSaid(page, "Yes, undo it.").count()) === 1,
    "the person's words of the revert stand as their own line",
  );
  const sheetAfter = await theSheet(door);
  must(
    sheetAfter.includes(`Asked again by the person, in their words "${AGAIN}".`),
    "the sheet says, on the revert's yes, that the person asked again, in their words",
  );

  say("A shrink is planned, made and thrown away while it is made, through the agent");
  const second = await call(door, "plan", aShrink(2));
  must(
    second.planned === true && second.kind === "shrink",
    "a change of a kind is planned: a shrink",
  );
  const secondAsked = await call(door, "operate", { model: MODEL });
  must(secondAsked.asked === true, "the agent asks");
  await sheet(page, "Shrink it for one use?").waitFor();
  await passedOn(door, secondAsked.request, true, "I approve");
  await until(
    door,
    (now) => now.table?.state === "working" && typeof now.table.line === "string",
    "the engine has begun to shrink it",
    120,
  );
  must(true, "the engine has begun to shrink it");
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
    .getByText(/(stopped before it was made|Took the change off|thrown away|Threw away)/)
    .first()
    .waitFor({ timeout: 60_000 });
  must(true, "the window says that it was stopped, and that nothing was changed");
  const asked20 = Date.now();
  must((await saysOf(door, ASKED)) === before, "the model is as it was, and says so");
  must(Date.now() - asked20 < 20_000, "the engine is free again: it answers at once");

  say("The agent plans the shrink again and asks, and this time the person says no");
  const anew = await call(door, "plan", aShrink(2));
  must(anew.planned === true, "the agent plans anew");
  const askedAnew = await call(door, "operate", { model: MODEL });
  must(askedAnew.asked === true, "the agent asks");
  const askedSheet = sheet(page, "Shrink it for one use?");
  await askedSheet.waitFor();
  must(
    (await onlyButtons(page, "the shrink's question", [], askedSheet)).length === 0,
    "the window shows it as words, with no button",
  );
  const no = await passedOn(door, askedAnew.request, false, "No, leave it as it is.");
  must(no.answered === "no", "the person's no is passed on");
  await page.getByText("No to this change. Nothing changed.", { exact: true }).waitFor();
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
  must(
    again.refused === SAID_NO || again.why === SAID_NO,
    "the same question is not put to the person a second time",
  );
  const reworded = await call(door, "plan", {
    ...aShrink(3),
    goal: "Shrink it once more, a little further",
  });
  const askedLast = await call(door, "operate", { model: MODEL, plan: reworded.plan });
  must(
    askedLast.refused === SAID_NO || askedLast.why === SAID_NO,
    "nor is it asked again in other words: another shrink on the same text is the same matter",
  );
  await onlyButtons(page, "the page after a no", []);

  say("The case holds the visit together");
  const record = await call(door, "case", { model: MODEL });
  const { index } = record.case;
  must(index.kept === 1 && index.undone === 1, "its record counts what was kept and reverted");

  say("The person sees it, on a fresh look");
  await atTheModel(page);
  await youSaid(page, COMPLAINT).first().waitFor();
  must(true, "the model's page tells the visit again, from the top");
  must(await nothingOnTop(page), "and nothing ever opened on top of the window");

  say("A new request, and the page reads like the transcript of a terminal");
  const NEXT = "Now make it smaller, for the same text.";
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
  const closing = ((await ended.textContent()) ?? "").trim();
  must(
    REVERTED.test(closing) && (await ended.locator("svg.ok").count()) === 1,
    `under it one line says how it ended: what was kept or reverted last, with a green check: “${closing}”`,
  );
  await picture(page, "visit-folded");
  await press(ended.getByRole("button"));
  folds++;
  const inside = earlier.locator(".inside");
  await inside.waitFor();
  await press(inside.getByRole("button", { name: "Where in the model", exact: true }));
  folds++;
  await gaugeHolds(
    page,
    inside,
    /^Fine-tuned with LoRA all \d+ layers, lightly$/,
    "in an earlier change opened",
    "gauge-earlier-open",
  );
  await press(inside.getByRole("button", { name: "Where in the model", exact: true }));
  folds++;
  must(
    (await inside.locator("q", { hasText: "I approve" }).count()) >= 1 &&
      (await inside.locator("q", { hasText: "Yes, undo it." }).count()) === 1 &&
      (await inside.getByRole("button", { name: "What was checked", exact: true }).count()) === 1,
    "with the words of the yeses, and what was checked",
  );
  must(
    (
      (await earlier.innerText()).match(
        /Reverted the fine-tuning \(Commit [0-9a-f]{7}\)\. Commit [0-9a-f]{7}\./g,
      ) ?? []
    ).length === 1,
    "and the revert is told once: as the closing line, and not again under it",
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
      (await inside.getByText("No to this change. Nothing changed.", { exact: true }).count()) ===
        1,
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
    // While a request waits, what the model knows stands just before it (visit.tsx).
    await now.evaluate((each) => {
      let before = each.previousElementSibling;
      while (before && !before.classList.contains("moment")) before = before.previousElementSibling;
      return before !== null && before === document.activeElement;
    }),
    "the arrow keys move from one event to the one before it",
  );
  await picture(page, "visit-earlier-open");
  say(`  its first column: ${(await labelsHold(page, "the page at the end")).join(" ")}`);
  await firstAndLast(page);
  await onlyButtons(page, "the model's page at the end", []);

  say("What the model knows is one line at the newest end, and opens a map in place");
  const knows = page.locator(".moment", { hasText: "What the model knows" });
  const knowsLine = knows.getByRole("button", {
    name: /^What the model knows: not checked yet against your 4 facts$/,
  });
  must((await knowsLine.count()) === 1, "one line says what the model knows, against the 4 facts");
  await press(knowsLine);
  folds++;
  const subjects = knows.getByRole("tree", { name: "Subjects" });
  await subjects.waitFor();
  const curie = subjects.getByRole("treeitem", { name: /^Marie Curie/ });
  must(
    (await curie.getByText("1 fact", { exact: false }).count()) >= 1 &&
      (await curie.getByText("1 not checked yet").count()) === 1,
    "a subject with its counts: one fact, not checked yet",
  );
  const used = knows.getByRole("tree", { name: "Data sets" });
  must(
    (await used.getByText(/^used to fine-tune in Commit [0-9a-f]{7} \(reverted\)$/).count()) === 1,
    "beneath the data set, the commit that fine-tuned on it, and that it was reverted",
  );
  must(
    (await knows.getByText("Warsaw").count()) === 0 &&
      (await knows.getByText("Marie Curie was born in").count()) === 0 &&
      (await page.getByText("Marie Curie was born in").count()) === 0,
    "no fact's sentence and no answer stands in the window",
  );
  await picture(page, "what-it-knows");
  await press(knowsLine);
  folds++;
  must(
    pressesSoFar() === 3 + folds,
    `in all, the person pressed ${pressesSoFar()} times in the window: twice to agree to the rules of use, once to let the agent in, and ${folds} times to open and shut a detail. Never to answer.`,
  );
  say(
    `The three screens of a change held, in the matter: ${spoken.question.own} words (the question), ${spoken.work?.own} (the work) and ${spoken.end?.own} (the end); in the whole window: ${spoken.question.whole}, ${spoken.work?.whole} and ${spoken.end?.whole}.`,
  );
  say("All of it holds.");
} finally {
  await door?.close();
  await browser.close();
}
