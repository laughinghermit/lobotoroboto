// A check of what a model knows, from end to end, against the three programs running on
// this computer (`pnpm dev`), with `TEST_SIGN_IN=on` in the local Convex deployment.
//
//   node e2e/what-it-knows.ts     (from apps/web)
//
// A made-up person says thirty facts to their agent at the door: twenty-nine in their own
// words, which are theirs and confirmed at once, and one that is only the agent's draft.
// The agent has SmolLM2-360M read: every fact asked, a second model's opinion taken, the
// worst traced. What comes out is held against what version 1 recorded for the same model
// and the same facts. The window only shows it, as one event of the model's history: one
// line says how many of its answers match the person's facts, amber where any is wrong,
// and the line opens every answer, the wrong ones first.
//
// The first run fetches the second model, about 1 GB. A run takes a few minutes.

import { THIRTY, UNCONFIRMED } from "./thirty-facts.ts";
import type { Door, Reply } from "./window.ts";
import {
  aChrome,
  aToken,
  call as callTool,
  firstAndLast,
  gotThroughTheDoor,
  labelsHold,
  MODEL,
  moment,
  must,
  nothingOnTop,
  onlyButtons,
  passedOn,
  press,
  say,
  seesTheModel,
  signedIn,
  theDoor,
} from "./window.ts";

const { browser, page } = await aChrome();
let door: Door | undefined;
try {
  say("A made-up person signs in, and their agent gets the model");
  await signedIn(page);
  door = await theDoor(await aToken(page), "what-it-knows-check");
  const agent: Door = door;
  const call = (tool: string, input: Record<string, unknown>) => callTool(agent, tool, input);
  await gotThroughTheDoor(door);
  await seesTheModel(page);

  say("The person tells their agent thirty facts, and confirms all but one");
  const mine = THIRTY.filter((fact: Reply) => fact.subject !== UNCONFIRMED);
  const draft = THIRTY.find((fact: Reply) => fact.subject === UNCONFIRMED);
  // `saidFacts` takes bare sentences; these are said with their parts, in chunks of twenty.
  let said: Reply = {};
  for (let at = 0; at < mine.length; at += 20) {
    const part = await call("facts", { say: mine.slice(at, at + 20) });
    if (part.refused) throw new Error(`The facts were refused: ${part.refused}`);
    said = part;
  }
  must(said.total === 29 && said.confirmed === 29, "twenty-nine facts are theirs, and confirmed");
  must(draft, "the check has its one draft");
  const { words: _words, ...parts } = draft;
  const added = await call("facts", { add: [parts] });
  must(
    added.total === 30 && added.confirmed === 29,
    "Andorra's language is only the agent's draft: thirty facts, twenty-nine confirmed",
  );
  const listed = await call("facts", {});
  const andorra = listed.facts.find((fact: Reply) => fact.sentence.includes("Andorra"));
  must(andorra && andorra.confirmed === false, "and it is not confirmed");

  say("The agent has the model read");
  let read: Reply;
  const started = Date.now();
  const begun = await call("diagnose", { model: MODEL, second_opinion: true });
  must(
    begun.read === false && begun.started === true && begun.facts === 30 && begun.confirmed === 29,
    "where no reading stands, `diagnose` starts the job",
  );
  const again = await call("diagnose", { model: MODEL });
  must(again.started === false, `a second one is not started meanwhile: ${again.why}`);
  let last = "";
  for (let waited = 0; waited < 900; waited++) {
    const stands = await call("job", { model: MODEL, wait: 10 });
    if (!stands.looking) break;
    if (stands.looking.line !== last) {
      last = stands.looking.line;
      say(`  ...  ${last}`);
    }
  }
  say(`  it took ${Math.round((Date.now() - started) / 1000)} seconds`);

  say("What the model knows, against what version 1 recorded");
  read = await call("diagnose", { model: MODEL });
  must(read.read === true && read.edges.length === 30, "the graph has an edge for each fact");
  must(read.second_model === "Qwen/Qwen2.5-0.5B-Instruct", "the second model's opinion was asked");
  say(`  counts: ${JSON.stringify(read.counts)}`);
  for (const edge of read.edges.filter((each: Reply) => each.state !== "verified")) {
    say(
      `  ${edge.state}: “${edge.prompt}” it says “${edge.said}” (${Math.round(edge.sure * 100)}% sure); the list says “${edge.the_fact_list_says}”; the second model says “${edge.second_opinion}”`,
    );
  }
  const tanzania = read.edges.find((edge: Reply) => edge.subject === "Tanzania");
  must(
    tanzania.state === "contradicted" && tanzania.said === "Dar es Salaam",
    "it is surely wrong about Tanzania's capital, against a confirmed fact",
  );
  must(
    Array.isArray(tanzania.recalled_in_layers) && tanzania.recalled_in_layers.length > 0,
    `that edge was traced: it is recalled in layers ${tanzania.recalled_in_layers?.join(", ")}`,
  );
  const bovary = read.edges.find((edge: Reply) => edge.subject === "Madame Bovary");
  must(bovary.state === "contradicted", "and about who wrote Madame Bovary");
  const andorraEdge = read.edges.find((edge: Reply) => edge.subject === "Andorra");
  must(
    andorraEdge.state === "disputed" && andorraEdge.confirmed === false,
    "Andorra's language, which nobody confirmed, is disputed and never contradicted",
  );
  must(
    read.counts.verified === 25 &&
      read.counts.contradicted === 2 &&
      read.counts.unknown === 2 &&
      read.counts.disputed === 1,
    "the counts are version 1's: 25 verified, 2 contradicted, 2 not settled, 1 disputed",
  );

  say("The window shows what it knows as one line of the history, and nothing is pressed for it");
  const title = "What it knows: 25 of 30 answers match your facts";
  const knows = moment(page, title, "found");
  await knows.waitFor();
  must(
    (await knows.getByRole("button", { name: title, exact: true }).count()) === 1 &&
      (await knows.locator(".pin.found").count()) === 1,
    `the model's page says it in one line, with an amber mark where any is wrong: “${title}”`,
  );
  must(
    (await page.getByRole("heading", { name: /^(Problems|History)/ }).count()) === 0 &&
      (await page.getByText("Your agent has not looked inside this model yet.").count()) === 0 &&
      (await page.locator("aside").count()) === 0,
    "there is no section of Problems, no section of History, and nothing beside the page",
  );
  must(
    !(await knows.locator(".inside").isVisible()),
    "the answers themselves are folded away until asked for",
  );
  must(
    (await onlyButtons(page, "the model's page", [])).length === 0,
    "the window has no button for any of it",
  );
  await firstAndLast(page);
  say(`  its first column: ${(await labelsHold(page, "what it knows")).join(" ")}`);

  say("The line opens all the answers, in place, the ones it gets wrong first");
  await press(knows.getByRole("button", { name: title, exact: true }));
  const rows = knows.locator(".inside .group .row");
  await rows.first().waitFor();
  must((await rows.count()) === 30, "one fold opens all thirty answers, in place");
  const wrong = knows.locator(".inside .row", { has: page.locator(".val.off") });
  must(
    (await wrong.count()) === 2 &&
      (await knows.locator(".inside .row .val").count()) === 5 &&
      (await rows.nth(4).locator(".val").count()) === 1 &&
      (await rows.nth(5).locator(".val").count()) === 0,
    "what does not match stands first, five rows with a verdict: the two it gets wrong are marked “Wrong”, the others “Not settled” and “Disputed”",
  );
  must(
    (await knows
      .locator(".inside .row", { hasText: "Dar es Salaam" })
      .getByText("Wrong")
      .count()) === 1,
    "with what it says of Tanzania's capital, in the model's own words, marked as wrong",
  );
  must(
    (await wrong.getByText("Andorra").count()) === 0,
    "Andorra's language, which nobody confirmed, is not among what it gets wrong",
  );
  must(
    (await knows.locator(".inside .row", { hasText: "Andorra" }).innerText()).includes(
      "which you have not confirmed",
    ),
    "and its row says that the fact was not confirmed",
  );
  must(await nothingOnTop(page), "nothing opened on top of the window for any of it");

  say("The person confirms the last fact through their agent, and the picture changes at once");
  const asked = await call("facts", { ask_to_confirm: [andorra.fact] });
  must(
    asked.asked === true &&
      !("where" in asked) &&
      asked.next.includes("The person answers you here, in this conversation"),
    "the agent asks the person to confirm it, and is given no address",
  );
  const listedWaiting = (await call("models", {})).waiting ?? [];
  must(
    listedWaiting.some((each: Reply) => each.request === asked.request && each.pass_on === true),
    "the agent finds the question again in `models`, one that is passed on",
  );
  const confirmed = await passedOn(door, asked.request, true, "Yes, I confirm it.");
  must(confirmed.answered === "yes", "the person's words are passed on, and it is confirmed");
  await page.locator(".moment .inside .row .val.off").nth(2).waitFor();
  must(
    (await knows.locator(".inside .row", { has: page.locator(".val.off") }).count()) === 3 &&
      (await knows.locator(".inside .row .val").count()) === 5,
    "the model's page says so at once: it gets three facts wrong now",
  );
  read = await call("diagnose", { model: MODEL, state: "contradicted" });
  must(
    read.counts.contradicted === 3 && read.counts.disputed === 0,
    "with no new reading: what was disputed is now against a confirmed fact",
  );
  must(
    (await knows.getByRole("button", { name: title, exact: true }).count()) === 1,
    "and its line still counts 25 of 30 as matching",
  );
  await press(knows.getByRole("button", { name: title, exact: true }));
  say("All of it holds.");
} finally {
  await door?.close();
  await browser.close();
}
