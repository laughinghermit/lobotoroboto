// A check of the one time a person has something to look at: the check-up after a change found
// something. Against the three programs running on this computer, with the real engine.
//
//   pnpm dev                   (in one terminal)
//   node e2e/a-finding.ts     (in another, from apps/web)
//
// It needs `TEST_SIGN_IN=on` in the local Convex deployment, for a made-up person. It shrinks
// a model and runs the full check-up on this computer's CPU, so it takes about fifteen minutes.
//
// The person says a few facts to their agent, which a change must leave alone. The agent plans
// to shrink SmolLM2-360M as far as a shrink goes, a quarter of its layers (8 of 32), silenced
// for one use. That is sure to be found: with a quarter of it silent, the model predicts
// ordinary text far worse (more than the five percent from which perplexity is a finding), and
// what it answers to the person's facts no longer begins as it did. The full check-up finds it.
// Nothing is committed: the window says what was found, in amber, and has no button to answer.
// The agent asks to commit it anyway, and passes on the person's words. Then it is reverted,
// through the agent.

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
  labelsHold,
  MODEL,
  must,
  nothingOnTop,
  onlyButtons,
  passedOn,
  picture,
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

const COMPLAINT = "Make it smaller, for text like an encyclopedia's.";
/** As far as a shrink goes: a quarter of SmolLM2-360M's 32 layers. */
const LAYERS = 8;
// The person's facts, which every change is checked against: what the model answers to each
// must begin as before.
const THEIRS = [
  THEIR_FACT,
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
  {
    words: "The official language of Brazil is Portuguese.",
    subject: "Brazil",
    relation: "official language",
    answer: "Portuguese",
    prompts: ["The official language of {} is"],
  },
];

const { browser, page } = await aChrome();
let door: Door | undefined;
try {
  say("A made-up person signs in, and their agent gets a model and the person's facts");
  await signedIn(page);
  door = await theDoor(await aToken(page), "a-finding-check");
  await gotThroughTheDoor(door);
  await seesTheModel(page);
  const said = await saidFacts(door, THEIRS);
  must(
    said.total === THEIRS.length && said.confirmed === THEIRS.length,
    `the person has ${THEIRS.length} facts, in their own words`,
  );
  await call(door, "case", { model: MODEL, complaint: COMPLAINT });
  const before = await saysOf(door, ASKED);

  say(`The agent plans to shrink it by ${LAYERS} layers, as far as a shrink goes`);
  const plan = await call(door, "plan", aShrink(LAYERS));
  must(
    plan.planned === true && new RegExp(`^${LAYERS} of its 32 layers`).test(plan.would_change),
    `the plan is written down: ${plan.would_change}`,
  );
  const asked = await call(door, "operate", { model: MODEL });
  must(asked.asked === true, "the agent asks");
  const question = sheet(page, "Shrink it for one use?");
  await question.waitFor();
  must(
    (await question.getByText("Answer it in your agent.", { exact: true }).count()) === 1 &&
      (await onlyButtons(page, "the question", [], question)).length === 0,
    "the window shows the question as words, with none to press",
  );
  must(
    (await question.innerText()).includes(
      "It is committed only if the full check-up finds nothing. You can revert it.",
    ),
    "and it says that it is committed only if the full check-up finds nothing",
  );
  await picture(page, "a-finding-question");

  say("The person says yes, once: the full check-up finds something, so nothing is committed");
  const passed = await passedOn(door, asked.request, true, "I approve");
  must(passed.answered === "yes", "the agent passes on the person's words");
  await sheet(page, "Shrinking it").waitFor({ timeout: 90_000 });
  await picture(page, "a-finding-work");
  let stands = await until(
    door,
    (now) => now.table?.state === "staged",
    "the shrink is made and staged",
    1800,
    true,
  );
  must(
    stands.table.waits_for === "the full check-up",
    "it is made, and waits for the full check-up",
  );
  const { read, became } = await checkedUp(door);
  for (const each of read.rows.filter((row: Reply) => !row.of.includes(" of model."))) {
    const was = each.before === null ? "" : `${each.before} -> `;
    say(`  ${each.of}: ${was}${each.after} ${each.unit}${each.finding ? "  FINDING" : ""}`);
  }
  for (const finding of read.findings) say(`  finding: ${finding}`);
  must(
    became === "asks" && read.findings.length > 0,
    `the check-up found ${read.findings.length} things, so the change was not committed`,
  );
  const perplexity = read.rows.find((row: Reply) => row.of === "fast: perplexity");
  say(
    `  ${perplexity?.finding ? "ok " : "NOTE"} perplexity on ordinary text: ${perplexity?.before} became ${perplexity?.after}${perplexity?.finding ? ", a finding" : ", not a finding"}`,
  );
  stands = await call(door, "job", { model: MODEL });
  must(
    stands.table?.state === "staged" && stands.table.waits_for === "the person",
    "the agent is told that the change waits for the person",
  );
  must(
    (await call(door, "log", { model: MODEL, sheet: false })).commits.length === 0,
    "nothing is committed",
  );

  say("The window says what was found, in amber, and has no button");
  const found = page.locator("section.matter", {
    has: page.getByRole("heading", {
      name: /^(The check-up found something|This change)/,
      level: 2,
    }),
  });
  await found.waitFor({ timeout: 60_000 });
  await gaugeHolds(
    page,
    found,
    /^Edited directly (layers? .+|\d+ layers) left out$/,
    "on a change that waits",
    "gauge-waits",
  );
  await picture(page, "a-finding");
  must(
    (await page.locator(".model small.look", { hasText: "Look at this" }).count()) === 1,
    "the model's row says “Look at this”, in amber",
  );
  const band = ((await found.locator(".warnline").textContent()) ?? "").replace(/\s+/g, " ");
  say(`  the window says: ${band.trim()}`);
  must(
    read.findings.some((each: string) => band.includes(each.slice(0, 30))),
    "the sheet names one thing the check-up found, in its own sentence",
  );
  must(
    (await onlyButtons(page, "the finding", [], found)).length === 0,
    "it has no button of its own: the answer is given in the agent",
  );
  must(
    (await found.getByText("Tell your agent to commit it, or to throw it away.").count()) === 1,
    "it says so in a line",
  );
  must(
    (await page.locator("aside").count()) === 0 &&
      (await page.locator("section.matter.done").count()) === 0,
    "nothing stands beside the page, and nothing says that the change was committed",
  );
  await firstAndLast(page);
  must(await nothingOnTop(page), "nothing lies on top of the window");

  say("The agent asks to commit it anyway, and passes on the person's words");
  const keeping = await call(door, "operate", { model: MODEL, keep_anyway: true });
  must(keeping.asked === true, "the agent asks to commit it");
  must(
    (await found.count()) === 1 &&
      (await onlyButtons(page, "the finding while the question to commit it waits", [], found))
        .length === 0,
    "the window still says what was found, and still has no button",
  );
  const kept = await passedOn(door, keeping.request, true, "Yes, keep it anyway.");
  must(kept.answered === "yes", "the person's words are passed on");
  const done = sheet(
    page,
    /^Shrank the model by \d+ layers?\. Commit [0-9a-f]{7} · committed despite what a check found$/,
  );
  await done.waitFor({ timeout: 60_000 });
  must(await nothingOnTop(page), "nothing asked a second question, and nothing opened on top");
  stands = await call(door, "job", { model: MODEL });
  const askedFor = stands.requests.map((each: Reply) => `${each.action}:${each.state}`).join(", ");
  must(
    stands.table === null && askedFor.startsWith("keep:used, method:used"),
    `it was committed by a yes of its own: ${askedFor}`,
  );
  const history = (await call(door, "log", { model: MODEL, sheet: false })).commits;
  must(history.length === 1 && history[0].kind === "shrink", "the change is in the history");
  await picture(page, "a-finding-end");
  must(
    (await youSaid(page, "Yes, keep it anyway.").count()) === 1 &&
      (await page.getByText("You approved it in your agent").count()) === 0,
    "and the words the person committed it with are their own line, in quotation marks",
  );
  must(
    (await onlyButtons(page, "the end of the change", [], done)).length === 0,
    "with no button of its own",
  );

  say("What was checked says what was found, under the change");
  const checkedLine = done.getByRole("button", { name: "What was checked", exact: true });
  await press(checkedLine);
  const checked = done.locator(".more");
  await checked.locator(".row").first().waitFor();
  const rows = (await checked.locator(".row").allTextContents()).join(" | ");
  say(`  its rows: ${rows}`);
  must(
    (await checked.locator(".row .val.off").count()) >= 1,
    "what the check-up found is in amber (ordinary text, as the rows say, or the test questions)",
  );
  must(
    (await checked.getByText(read.findings[0] ?? "", { exact: true }).count()) >= 1,
    "and what it found is said in its own sentence, under the rows",
  );

  say("The sheet says what was found, and that the person committed it");
  const sheetText = await theSheet(door);
  must(
    sheetText.includes("- What the check found:") &&
      sheetText.includes(" It committed the change after a check found something.") &&
      sheetText.includes('with their words "Yes, keep it anyway."'),
    "the change says what the check-up found, and that the person committed it, in their words",
  );
  must(
    sheetText.includes(`in their words "${THEIR_FACT.words}"`),
    "and the person's fact stands in it with their words",
  );

  say("The agent asks to revert it, and the person's words are passed on");
  const undoing = await call(door, "revert", { model: MODEL, commit: history[0].commit });
  must(undoing.asked === true && !("where" in undoing), "the agent asks, and is given no address");
  const undone = await passedOn(door, undoing.request, true, "Yes, undo it.");
  must(undone.answered === "yes", "the person's words are passed on");
  await page.getByText(/^Reverted the shrink/).waitFor({ timeout: 60_000 });
  must(
    (await saysOf(door, ASKED)) === before &&
      (await call(door, "diff", { model: MODEL })).tensors.length === 0,
    "after the revert, the model answers as it did, and no tensor differs from the model as it was fetched",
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
