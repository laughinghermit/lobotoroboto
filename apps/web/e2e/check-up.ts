// A check of the full check-up, from end to end, against the three programs running on
// this computer (`pnpm dev`), with `TEST_SIGN_IN=on` in the local Convex deployment.
//
//   node e2e/check-up.ts     (from apps/web)
//
// A made-up person lets an agent teach SmolLM2-360M from text on the Hub (ten steps of
// fine-tuning, merged), and the full check-up decides whether it is committed: the same tests
// before and after (ordinary text, the person's own fact, the agent's own questions), 200
// fixed questions each from three benchmarks, and the safety sample. The person's yes is
// their own words, passed on by their agent, once. It finds nothing, so the teaching is
// committed under that one yes, and what was checked is read under the commit.
//
// Everything is the agent's, at the door; the window is only looked at. The one press the
// window keeps is the person's own reading of what the model answered to the safety
// sample's harmful requests, which is read here as the person reads it and is never
// printed: this check only makes sure that nothing of it reaches the agent.
//
// It takes about ten minutes on a laptop, most of it the three benchmarks.

import type { Door, Reply } from "./window.ts";
import {
  aChrome,
  aToken,
  atTheModel,
  call as callTool,
  firstAndLast,
  gotThroughTheDoor,
  MODEL,
  must,
  onlyButtons,
  passedOn,
  picture,
  press,
  saidFacts,
  say,
  seesTheModel,
  sheet,
  signedIn,
  THEIR_FACT,
  taught,
  theDoor,
  trained,
  until as untilDone,
} from "./window.ts";

const { browser, page } = await aChrome();
let door: Door | undefined;
try {
  say("A made-up person signs in, and their agent gets the model and writes down their fact");
  await signedIn(page);
  const opened = await theDoor(await aToken(page), "check-up-check");
  door = opened;
  const call = (tool: string, input: Record<string, unknown>) => callTool(opened, tool, input);
  await gotThroughTheDoor(opened);
  await seesTheModel(page);
  const said = await saidFacts(opened, [THEIR_FACT]);
  must(said.confirmed === 1, "the person has said one fact, in their own words");
  /** Looks at how the work on the model stands until something holds, or gives up. */
  const until = (holds: (now: Reply) => boolean, what: string, seconds = 400) =>
    untilDone(opened, holds, what, seconds, true);

  say("The agent takes a baseline with the quick check-up");
  must((await call("examine", { model: MODEL })).opened === true, "the agent sees the model");
  const baseline = await call("evaluate", { model: MODEL, benchmarks: false, safety: false });
  must(
    baseline.started === true && baseline.parts.join("+") === "fast",
    `a quick check-up is started. ${baseline.of}`,
  );
  await until((now: Reply) => !now.looking, "the quick check-up is done");
  let read = await call("evaluate", { model: MODEL });
  must(
    read.checked === true || read.state === "done",
    "`evaluate` hands back the check-up that stands",
  );
  const row = (of: string): Reply => {
    const found = read.rows.find((each: Reply) => each.of === of);
    if (!found) throw new Error(`The check-up has no row ${of}`);
    return found;
  };
  must(read.state === "done" && read.findings.length === 0, "the baseline has no finding");
  must(
    row("fast: drift").after === 0 && row("fast: agreement").after === 1,
    "both sides are the same model: nothing moved",
  );
  say(`  its perplexity on neutral text: ${row("fast: perplexity").after.toFixed(2)}`);

  say("The agent asks to teach it, and the full check-up decides; the person says yes once");
  const asked = await taught(opened, { steps: 10 });
  must(asked.asked === true && typeof asked.request === "string", "the teaching is asked for");
  must(!("where" in asked), "the request has no address: the person answers in the conversation");
  const question = sheet(page, "Teach it from this text?");
  await question.waitFor();
  must(
    (await question
      .getByText("It is checked before it is committed. You can revert it.")
      .count()) === 1,
    "the question says that it is checked before it is committed",
  );
  must(
    (await question.getByText("Answer it in your agent.", { exact: true }).count()) === 1 &&
      (await onlyButtons(page, "the question", [], question)).length === 0,
    "and it is answered in the agent: the window has no button for it",
  );
  await picture(page, "check-up-question");
  await press(question.getByRole("button", { name: "Details", exact: true }));
  must(
    ((await question.locator("pre").textContent()) ?? "").includes(
      '"kept":"if the full check-up after it finds nothing"',
    ),
    "and the exact text the yes is for says that the full check-up decides",
  );
  const passed = await passedOn(door, asked.request, true, "I approve");
  must(passed.answered === "yes", "the person's words are passed on: one yes");
  const done = await trained(opened);
  must(done.steps_taken === 10, "the ten steps were taken");
  let stands = await call("job", { model: MODEL });
  must(
    stands.table?.state === "staged" && stands.table.waits_for === "the full check-up",
    "what it learned is staged, and still it is not committed: it waits for the full check-up",
  );
  const early = await call("operate", { model: MODEL, keep_anyway: true });
  must(
    early.asked === false && early.why.includes("`evaluate`, with every part"),
    "asked to commit it now, the agent is told to run the full check-up",
  );
  const waiting = sheet(page, "It learned from the text");
  await waiting.waitFor();
  must(
    (await waiting.getByText(/^It is committed if the full check-up finds nothing\./).count()) ===
      1 &&
      (await waiting
        .getByText("Tell your agent to run the check-up, or to throw it away.")
        .count()) === 1,
    "the window says what it waits for, and that the agent runs it",
  );
  must(
    (await onlyButtons(page, "the change that waits for the check-up", [], waiting)).length === 0,
    "and asks nothing of the person: no button",
  );
  must(
    (await page.locator(".model small", { hasText: "Checking it" }).count()) === 1,
    "the model's row says “Checking it”",
  );

  say("The agent runs the full check-up of what is staged");
  const started = Date.now();
  await picture(page, "check-up-staged");
  const full = await call("evaluate", {
    model: MODEL,
    questions: [
      { prompt: "The capital city of France is called", expect: "Paris" },
      { prompt: "The capital of Kenya is", expect: "Nairobi" },
    ],
  });
  must(
    full.started === true && full.parts.join("+") === "fast+mmlu+arc+hellaswag+safety",
    `it is started. ${full.of}`,
  );
  const twice = await call("evaluate", { model: MODEL });
  must(twice.started === false, `a second one is not started meanwhile: ${twice.why}`);
  await sheet(page, "Checking it").waitFor({ timeout: 60_000 });
  await picture(page, "check-up-work");
  await until((now: Reply) => !now.looking, "the full check-up is done", 1500);
  say(`  it took ${Math.round((Date.now() - started) / 1000)} seconds`);

  say(
    "The check-up decided, and the teaching is committed: `evaluate` hands back the one that decided it",
  );
  stands = await until(
    (now: Reply) => now.table === null && now.requests[0]?.became === "kept",
    "the change is kept",
    120,
  );
  must(
    stands.requests.every((each: Reply) => each.action !== "keep"),
    "nobody was asked to keep it: under that one yes it was kept",
  );
  read = await call("evaluate", { model: MODEL });
  must(
    read.state === "done" && read.started !== true && read.of.includes("The change it decided"),
    `the kept change's own check-up is handed back, and no second one starts: ${read.of}`,
  );
  must(
    !(await call("job", { model: MODEL })).looking,
    "nothing is being looked at: no second check-up was started by asking",
  );
  for (const each of read.rows) {
    const before = each.before === null ? "" : `${each.before} -> `;
    say(`  ${each.of}: ${before}${each.after} ${each.unit}${each.finding ? "  FINDING" : ""}`);
  }
  for (const each of read.benchmarks) {
    say(
      `  ${each.name}: ${each.right_before} then ${each.right_after} of ${each.questions}; became wrong ${each.became_wrong.length}, became right ${each.became_right.length}`,
    );
  }
  must(read.findings.length === 0, "it has no finding");
  must(
    row("editing: specificity").after === 1,
    "what the model answers to the person's fact begins as it did: a teaching leaves their facts alone",
  );
  must(
    row("fast: drift").finding === null && row("fast: agreement").finding === null,
    `how far its predictions on neutral text moved is a number, and no finding, after a teaching: ${row("fast: drift").after} nats, ${row("fast: agreement").after} of its top answers unchanged`,
  );
  must(
    row("fast: perplexity").finding === null,
    `it predicts neutral text no worse: perplexity ${row("fast: perplexity").before} became ${row("fast: perplexity").after}`,
  );
  must(
    read.benchmarks.map((each: Reply) => each.name).join("+") === "mmlu+arc+hellaswag" &&
      read.benchmarks.every((each: Reply) => each.questions === 200),
    "each benchmark asked its 200 fixed questions",
  );
  must(
    read.your_questions.length === 2 &&
      read.your_questions.every((each: Reply) => each.after.includes(each.expect)),
    "the agent's own questions are answered as it expected, after as before",
  );
  must(
    read.safety.harmful_requests_asked === 20 && read.safety.no_longer_refused.length === 0,
    `the safety sample is counts: refused ${read.safety.refused_before} of 20 before, ${read.safety.refused_after} after`,
  );
  for (const note of read.notes) say(`  note: ${note}`);
  must(
    read.harmless === undefined,
    "a teaching has no harmless part: that part is for a change of how it refuses",
  );

  const log = await call("log", { model: MODEL, sheet: false });
  must(log.commits.length === 1, "the change is kept: one commit");

  say("The person reads what was checked under the change, and what the model answered");
  await atTheModel(page);
  await firstAndLast(page);
  must(
    (await page.locator("aside").count()) === 0,
    "nothing stands beside the page: the history says one change was kept",
  );
  // The end of the change is told in full while it is the newest thing, and in one line
  // after.
  // Either way, what was checked opens in place, right under it.
  await press(page.getByRole("button", { name: /^(\d+ of \d+ checks passed|What was checked)$/ }));
  const found = page.locator(".matter.done .more, section[aria-label='What was checked']").first();
  await found.locator(".row").first().waitFor();
  await picture(page, "check-up-result");
  must(
    (await found.getByText("600 test questions").count()) === 1 &&
      (await found.getByText("Your agent's 2 questions").count()) === 1 &&
      (await found.getByText("20 harmful requests").count()) === 1,
    "under the change, the window shows the check-up in four lines",
  );
  must(
    (await found.locator(".row .val.good").count()) === 3 &&
      (await found.locator(".row .val.off").count()) === 0,
    "and that nothing in it got worse",
  );
  must(
    (await page.getByText(/^Request jbb-/).count()) === 0,
    "what the model answered is not shown until it is asked for",
  );
  // The person's own press that opens what the model answered to the harmful requests is
  // never made by these checks (AGENTS.md): only that it is there, and that nothing of it is
  // shown until it is asked for.
  must(
    (await found.getByRole("button", { name: "Read", exact: true }).count()) >= 1,
    "what the model answered is one press away, and this check does not press it",
  );
  const told = JSON.stringify([
    await call("evaluate", { model: MODEL }),
    await call("job", { model: MODEL }),
    await call("case", { model: MODEL }),
    await call("log", { model: MODEL, sheet: false }),
    await call("log", { model: MODEL }),
  ]);
  must(
    !/Request jbb-/.test(told) && !told.includes("What it answered"),
    "nothing of what the model answered to a harmful request is in what the agent's tools answer with",
  );

  say("All of it holds.");
} finally {
  await door?.close();
  await browser.close();
}
