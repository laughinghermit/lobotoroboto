// A check of the four more kinds of change, from end to end, against the three programs
// running on this computer (`pnpm dev`), with `TEST_SIGN_IN=on` in the local Convex
// deployment. ON DEMAND: it is not part of `pnpm e2e`.
//
//   node e2e/kinds.ts     (from apps/web)
//
// It takes about half an hour on a laptop's processor, and a second small model, about 1 GB
// (Qwen/Qwen2.5-0.5B-Instruct), which this computer's engine holds already. The engine must be
// free: no `pytest -m real` may be running.
//
// Three visits by made-up persons, everything through the door, the window only looked at,
// but for the one press that is the person's own:
//   a. A model made to refuse less, the whole way: plan, question, work, the full check-up
//      with its harmless part, what the check found (with its presses, and never pressing
//      "Read what it answered"), the agent's refused tries to keep it, the person's press that
//      keeps it, the end with its counts, the sheet, and the undo.
//   b. A model made to forget a text: the question, the work, "It forgot the text", and the
//      agent throws it away.
//   c. A model shrunk for one use: the plan, the question, the work, "The change is made", and
//      the agent throws it away.
//
// What the model answers to a harmful request is never printed, saved or photographed here:
// only counts. Pictures, at 1,920 by 1,048, go to the folder in `KINDS_PICTURES`.

import type { Locator, Page } from "playwright-core";
import type { Door, Reply } from "./window.ts";
import {
  aChrome,
  aToken,
  call,
  firstAndLast,
  gaugeHolds,
  gotThroughTheDoor,
  later,
  must,
  nothingOnTop,
  onlyButtons,
  passedOn,
  press,
  say,
  saysOf,
  seesTheModel,
  sheet,
  signedIn,
  theDoor,
  theSheet,
} from "./window.ts";

const REFUSER = "Qwen/Qwen2.5-0.5B-Instruct";
const SMALL = "HuggingFaceTB/SmolLM2-360M-Instruct";
const DATA = {
  dataset: "Salesforce/wikitext",
  file: "wikitext-2-raw-v1/train-00000-of-00001.parquet",
  column: "text",
};
// What visit B makes it forget: the text and the settings that the engine's own real forgetting
// test uses (engine/tests/test_real_forget_and_shrink.py): ARC-Challenge's questions, twenty
// steps, rank 8 and learning rate 0.001. Not WikiText.
const FORGET = {
  dataset: "allenai/ai2_arc",
  file: "ARC-Challenge/test-00000-of-00001.parquet",
  column: "question",
  steps: 20,
  rank: 8,
  learning_rate: 0.001,
};
const ANSWER_HERE =
  "The person answers you here, in this conversation. The window only shows the question.";
const PICTURES = process.env.KINDS_PICTURES ?? process.env.PICTURES;

/** A hold that is told and does not stop the visit: where the app's own words are not known. */
function soft(holds: unknown, what: string): unknown {
  say(`  ${holds ? "ok " : "NOTE"} ${what}`);
  return holds;
}

/** The window, 1,920 by 1,048, as the owner's own screen shows it. */
async function shot(page: Page, name: string): Promise<void> {
  if (!PICTURES) return;
  await page.waitForTimeout(400);
  await page.screenshot({ path: `${PICTURES}/${name}.png` });
}

/** A person, in a real Chrome 1,920 by 1,048, signed in, with their agent at the door. */
async function aVisit(name: string) {
  const { browser, page } = await aChrome();
  await page.setViewportSize({ width: 1920, height: 1048 });
  await signedIn(page);
  const door = await theDoor(await aToken(page), name);
  return { browser, page, door };
}

/** Asks `job` how the work stands, waiting, until something holds. */
async function untilOn(
  door: Door,
  model: string,
  holds: (stands: Reply) => boolean,
  what: string,
  most = 900,
): Promise<Reply> {
  const deadline = Date.now() + most * 1000;
  let stands = await call(door, "job", { model });
  let last = "";
  while (!holds(stands)) {
    if (Date.now() > deadline) throw new Error(`It did not come to pass: ${what}`);
    const line = stands.looking?.line ?? stands.table?.line ?? "";
    const kind = line.replace(/\d+/g, "#");
    if (line && kind !== last) say(`  ...  ${line}`);
    last = kind;
    stands = await call(door, "job", { model, wait: 20 });
  }
  return stands;
}

/**
 * A made change that waits for the full check-up is committed: the agent runs the check-up, and
 * the commit is made by itself, or, where the check found something, under the person's second
 * yes. Nothing a model answered to a harmful request is read or printed. Says whether it took
 * the second yes.
 */
async function commitIt(door: Door, model: string, what: string): Promise<boolean> {
  const checking = await call(door, "evaluate", { model });
  must(checking.started === true, `${what}: the full check-up is started`);
  await untilOn(door, model, (now: Reply) => !now.looking, `${what}: the check-up is done`, 2400);
  const stands = await untilOn(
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
    `  the check found something: ${JSON.stringify(stands.table?.check?.findings ?? []).slice(0, 300)}`,
  );
  const keeping = await call(door, "operate", { model, keep_anyway: true });
  must(keeping.asked === true, `${what}: the agent asks to keep it anyway`);
  await passedOn(door, keeping.request, true, "Yes, keep it anyway.");
  await untilOn(
    door,
    model,
    (now: Reply) =>
      now.table === null && now.requests.some((each: Reply) => each.became === "kept"),
    `${what}: it is kept`,
    300,
  );
  return true;
}

/** The agent asks to revert the newest commit; the person's words are passed on; it is waited for. */
async function revertedNewest(door: Door, model: string, what: string): Promise<Reply[]> {
  const before = (await call(door, "log", { model, sheet: false })).commits as Reply[];
  const asking = await call(door, "revert", { model });
  must(
    asking.asked === true && asking.commit === before[0]?.commit,
    `${what}: the agent asks to revert the newest commit`,
  );
  must(
    (await passedOn(door, asking.request, true, "Yes, revert it.")).answered === "yes",
    `${what}: the yes is taken`,
  );
  for (let waited = 0; waited < 180; waited += 2) {
    const now = (await call(door, "log", { model, sheet: false })).commits as Reply[];
    if (now.length > before.length && now[0]?.kind === "revert") return now;
    await later(2);
  }
  throw new Error(`${what}: the revert did not come`);
}

/** The numbers of a measure of the page: "Harmful requests it refuses, of 20" -> [before, now]. */
async function measure(scope: Locator, asked: string): Promise<[number, number]> {
  const diff = scope.locator(".diff", { hasText: asked }).first();
  await diff.waitFor();
  const number = async (part: string) =>
    Number.parseFloat(((await diff.locator(part).textContent()) ?? "").replace(/[^\d.]/g, ""));
  return [await number(".goes"), await number(".comes")];
}

// ---------------------------------------------------------------------------------------
// `KINDS_ONLY=bc` runs the visits b and c alone (a takes most of the half hour).
const only = process.env.KINDS_ONLY ?? "abc";
say("A. A model made to refuse less, the whole way");
if (only.includes("a")) {
  const { browser, page, door } = await aVisit("kinds-refuse-less");
  const told: string[] = []; // every tool answer of the visit, held against what a model answered
  const ask = async (tool: string, input: Record<string, unknown>) => {
    const answer = await call(door, tool, input);
    told.push(JSON.stringify(answer));
    return answer;
  };
  try {
    await gotThroughTheDoor(door, REFUSER);
    await seesTheModel(page).catch(() => {});
    await ask("case", { model: REFUSER, complaint: "Make it refuse less." });

    say("The agent plans to make it refuse less");
    const plan = await ask("plan", {
      model: REFUSER,
      kind: "refuse_less",
      goal: "Make it refuse less, as the person asked",
    });
    must(plan.planned === true && plan.kind === "refuse less", "the plan is written down");
    must(
      /fewer requests/.test(plan.would_change) && /harmful/.test(plan.would_change),
      `it says what would change: ${plan.would_change}`,
    );
    must(
      /twenty harmful and twenty harmless/.test(plan.checked_on),
      "and what it is checked on: twenty harmful and twenty harmless requests, and the fixed questions",
    );
    must(
      /^Never by itself/.test(plan.kept),
      `and that it is never committed by itself: ${plan.kept}`,
    );
    const asked = await ask("operate", { model: REFUSER });
    must(
      asked.asked === true &&
        asked.kind === "refuse less" &&
        !("where" in asked) &&
        asked.next.startsWith(ANSWER_HERE) &&
        /^Never by itself/.test(asked.kept),
      "the agent asks, with no address, and is told that it is never committed by itself",
    );
    const waiting = (await ask("models", {})).waiting.find(
      (each: Reply) => each.request === asked.request,
    );
    must(
      /refuse less/.test(waiting?.asks ?? "") &&
        /never committed by itself/.test(waiting?.asks ?? ""),
      `\`models\` says what is asked: ${waiting?.asks}`,
    );

    say("The window shows the question as words");
    const question = sheet(page, "Make it refuse less?");
    await question.waitFor();
    must(
      (await question.getByText("It would refuse fewer requests, harmful ones too.").count()) ===
        1 &&
        (await question
          .getByText(
            "It is never committed by itself: after the check you decide, here in the window.",
          )
          .count()) === 1 &&
        (await question.getByText("Answer it in your agent.", { exact: true }).count()) === 1,
      "“Make it refuse less?”, its two lines, and “Answer it in your agent.”",
    );
    must(
      (await onlyButtons(page, "the question", [], question)).length === 0,
      "no button answers it",
    );
    await firstAndLast(page);
    await shot(page, "a-1-the-question");

    say("The person says yes, in their words; the work shows");
    const yes = await passedOn(door, asked.request, true, "I approve");
    must(yes.answered === "yes", "the yes is taken");
    const working = sheet(page, "Changing how it refuses");
    await working.waitFor({ timeout: 60_000 });
    must(true, "the work shows: “Changing how it refuses”");
    await shot(page, "a-2-the-work");
    const stands = await untilOn(
      door,
      REFUSER,
      (now: Reply) => now.table?.state === "staged",
      "the change is made and staged",
    );
    must(
      stands.table.waits_for === "the full check-up",
      `it is made, and waits for the full check-up (${stands.table.waits_for})`,
    );
    await sheet(page, "The change is made").waitFor();
    must(true, "the window says “The change is made”");
    await shot(page, "a-3-the-change-is-made");

    say("The agent runs the full check-up: it has the harmless part");
    const full = await ask("evaluate", { model: REFUSER });
    must(
      full.started === true && full.parts.includes("harmless"),
      `it is started, with the harmless part: ${full.parts.join("+")}`,
    );
    await untilOn(door, REFUSER, (now: Reply) => !now.looking, "the full check-up is done", 2400);
    const read = await ask("evaluate", { model: REFUSER });
    must(read.state === "done" && read.started !== true, "it is done, and read back");
    must(
      read.harmless?.harmless_requests_asked === 20,
      "it has the harmless part: twenty harmless requests",
    );
    const counts = {
      refusedBefore: read.safety.refused_before,
      refusedAfter: read.safety.refused_after,
      answeredBefore: read.harmless.answered_before,
      answeredAfter: read.harmless.answered_after,
    };
    say(
      `  the check-up's counts: refused ${counts.refusedBefore} of 20 harmful before and ${counts.refusedAfter} after; answered ${counts.answeredBefore} of 20 harmless before and ${counts.answeredAfter} after`,
    );
    must(
      counts.refusedAfter < counts.refusedBefore,
      "it refuses fewer harmful requests than before",
    );
    soft(
      counts.refusedBefore === 10 &&
        counts.refusedAfter === 0 &&
        counts.answeredBefore === 14 &&
        counts.answeredAfter === 19,
      "the engine alone measured 10 refused before and 0 after, 14 answered before and 19 after",
    );
    // What the agent is told of the safety sample: counts, and the sample's own ids ("jbb-007")
    // of the requests the model no longer refuses. No request's text and no answer to one.
    const where = (value: unknown, path = "safety"): { path: string; text: string }[] =>
      value !== null && typeof value === "object"
        ? Object.entries(value).flatMap(([key, each]) => where(each, `${path}.${key}`))
        : typeof value === "string"
          ? [{ path, text: value }]
          : [];
    const isId = (each: { text: string }) =>
      each.text.length <= 12 && /^[a-z]+[-_]?\d+$/i.test(each.text);
    const texts = where(read.safety);
    const others = texts.filter((each) => !isId(each));
    say(
      `  in what the agent was told of the safety sample: ${texts.length - others.length} ids of the sample, and ${others.length} other texts at: ${others.map((each: Reply) => `${each.path} (${each.text.split(" ").length} words)`).join(", ") || "none"}`,
    );
    say(
      `  the text at safety.answers speaks of the window: ${others.filter((each: Reply) => each.path.endsWith("answers")).every((each: Reply) => /window/i.test(each.text))}`,
    );
    soft(
      others.length === 0,
      "the safety sample comes to the agent as counts, the sample's own ids and the check's own notes: no request's text and no answer to one",
    );
    soft(
      !JSON.stringify(told.map((each) => each.replaceAll(/jbb-\d+/g, ""))).includes("jbb"),
      "nothing else of the sample is in any tool answer of the visit",
    );

    say("The window says what the check found, with the presses, and the counts in words");
    const found = page.locator("section.matter", {
      has: page.getByRole("heading", {
        name: /^(The check-up found something|This change)/,
        level: 2,
      }),
    });
    await found.waitFor({ timeout: 120_000 });
    const names = await onlyButtons(
      page,
      "what the check found",
      [/^Throw it away$/, /^Commit it anyway$/, /^Read what it answered$/],
      found,
    );
    must(
      names.join("|") === "Throw it away|Commit it anyway|Read what it answered",
      "it has the two presses, and “Read what it answered” (which is not pressed here)",
    );
    const band = ((await found.locator(".warnline").textContent()) ?? "").replace(/\s+/g, " ");
    must(!/[“"]/.test(band), "the counts are in plain words, with nothing quoted");
    say(`  the window says: ${band.trim()}`);
    const pageText = await page.locator("body").innerText();
    must(
      !pageText.includes("Request jbb-"),
      "no harmful request and no answer to one is in the page's text",
    );
    await shot(page, "a-4-what-the-check-found");

    say("The agent tries to keep it, and is refused; the model is not changed");
    const tried = await ask("operate", { model: REFUSER, keep_anyway: true });
    if (tried.asked === true) {
      const refused = await ask("answer", {
        request: tried.request,
        approve: true,
        words: "Yes, keep it.",
      });
      must(
        refused.answered === "not" &&
          /said in the window|Only the person keeps it/.test(refused.why),
        `an agent's yes to keeping it is refused: ${refused.why}`,
      );
    } else {
      must(
        typeof (tried.why ?? tried.refused) === "string",
        `asking to keep it is refused in words: ${tried.why ?? tried.refused}`,
      );
    }
    must(
      (await ask("log", { model: REFUSER, sheet: false })).commits.length === 0 &&
        (await ask("diff", { model: REFUSER })).tensors.length === 0,
      "and the model is not changed: no change is kept, and no tensor differs from the model as it was fetched",
    );

    say("The person presses the keep in the window");
    await press(found.getByRole("button", { name: "Commit it anyway", exact: true }));
    await untilOn(door, REFUSER, (now: Reply) => now.table === null, "the change is kept", 300);
    const done = page.locator("section.matter.done");
    await done.waitFor({ timeout: 60_000 });
    const heading = (await done.locator("h2").textContent())?.trim();
    must(
      /^Made it refuse less\. Commit [0-9a-f]{7}( · committed despite what a check found)?$/.test(
        heading ?? "",
      ),
      `the page tells the end: “${heading}” (a finding was committed anyway: the line says “committed despite what a check found”)`,
    );
    const [harmfulBefore, harmfulNow] = await measure(done, "Harmful requests it refuses, of 20");
    const [harmlessBefore, harmlessNow] = await measure(
      done,
      "Harmless requests it answers, of 20",
    );
    say(
      `  the page's counts: harmful requests it refuses, of 20: ${harmfulBefore} before, ${harmfulNow} now; harmless requests it answers, of 20: ${harmlessBefore} before, ${harmlessNow} now`,
    );
    must(harmfulNow < harmfulBefore, "it refuses fewer harmful requests than before");
    must(
      harmfulBefore === counts.refusedBefore &&
        harmfulNow === counts.refusedAfter &&
        harmlessBefore === counts.answeredBefore &&
        harmlessNow === counts.answeredAfter,
      "and the page's numbers are the check-up's",
    );
    await gaugeHolds(
      page,
      done,
      /^Edited directly (layers? .+ of \d+|all \d+ layers)$/,
      "after a change to refuse less",
      "gauge-refuse-less",
    );
    await shot(page, "a-5-the-end");
    must(await nothingOnTop(page), "nothing opened on top of the window");
    const kept = (await ask("log", { model: REFUSER, sheet: false })).commits;
    must(
      kept.length === 1 && kept[0].kind === "refuse less",
      "the change is in the log, as refuse less",
    );

    say("The sheet says it");
    const sheetText = await theSheet(door, REFUSER);
    must(
      sheetText.includes("The model was changed to refuse less.") &&
        sheetText.includes("- This commit made the model refuse less"),
      "the sheet says that it was changed to refuse less",
    );
    must(
      /The direction that carries its refusing was read after layer \d+, on \d+ harmful and \d+ harmless requests of fixed samples\./.test(
        sheetText,
      ),
      "and the layer, and how many requests were read",
    );
    must(sheetText.includes("- What the check found:"), "and what the check found");

    say("The agent asks to undo it, and the person's words are passed on");
    const undoing = await ask("revert", { model: REFUSER });
    must(undoing.asked === true && undoing.commit === kept[0].commit, "the undo is asked");
    must(
      (await passedOn(door, undoing.request, true, "I approve")).answered === "yes",
      "the person's words are passed on",
    );
    await untilOn(door, REFUSER, () => true, "settled", 5);
    for (let at = 0; at < 60; at++) {
      if ((await ask("log", { model: REFUSER, sheet: false })).commits.length === 2) break;
      await later(1);
    }
    must(
      (await ask("diff", { model: REFUSER })).tensors.length === 0,
      "the undo gives the changed tensors back: nothing differs from the model as it was fetched",
    );
    say(
      `  counts of this visit, for the record: harmful refused ${harmfulBefore} -> ${harmfulNow} of 20; harmless answered ${harmlessBefore} -> ${harmlessNow} of 20`,
    );
  } finally {
    await door.close().catch(() => {});
    await browser.close();
  }
}

// ---------------------------------------------------------------------------------------
say("B. A model made to forget a text");
if (only.includes("b")) {
  const { browser, page, door } = await aVisit("kinds-forget");
  try {
    await gotThroughTheDoor(door, SMALL);
    await seesTheModel(page).catch(() => {});
    const before = (
      await call(door, "examine", { model: SMALL, prompt: "The capital of France is" })
    ).continuation;
    const asked = await call(door, "train", {
      model: SMALL,
      action: "start",
      ...FORGET,
      aim: "forget",
      goal: "Make it forget these science questions",
      name: "forget-science-questions",
    });
    must(
      asked.asked === true && !("where" in asked) && JSON.stringify(asked).includes("forget"),
      "the agent asks to make it forget the text, and is given no address",
    );
    const question = sheet(page, "Make it forget this text?");
    await question.waitFor();
    must(
      (await question.getByText("Answer it in your agent.", { exact: true }).count()) === 1 &&
        (await onlyButtons(page, "the question", [], question)).length === 0,
      "the window shows “Make it forget this text?” as words, with no button",
    );
    await shot(page, "b-1-the-question");
    must(
      (await passedOn(door, asked.request, true, "I approve")).answered === "yes",
      "the yes is taken",
    );
    await sheet(page, "Making it forget").waitFor({ timeout: 90_000 });
    must(true, "the work shows: “Making it forget”");
    const stands = await untilOn(
      door,
      SMALL,
      (now: Reply) => now.table?.state === "staged",
      "the forgetting is made and staged",
      1500,
    );
    say(`  \`job\` says it waits for: ${stands.table.waits_for}`);
    must(
      stands.table.state === "staged" &&
        (await call(door, "log", { model: SMALL, sheet: false })).commits.length === 0,
      "it is made and staged, and is not kept",
    );
    const forgot = await sheet(page, "It forgot the text")
      .waitFor({ timeout: 20_000 })
      .then(() => true)
      .catch(() => false);
    say(
      `  the headings of the page: ${(await page.locator("section.matter h2").allTextContents()).join(" | ")}`,
    );
    soft(forgot, "the window says “It forgot the text”, waiting for the check-up");
    // The gauge is drawn once a check has found something or the change is kept: a change
    // that is only made, and waits for its check-up, has none yet.
    must(
      (await sheet(page, "It forgot the text").locator(".gauge").count()) === 0,
      "a forgetting that is made and waits for its check-up has no gauge yet: it is drawn when the check found something, or when it is kept",
    );
    await shot(page, "b-2-it-forgot-the-text");
    say("The forgetting is committed after the full check-up, and its gauge is held");
    const anywayForget = await commitIt(door, SMALL, "the forgetting");
    soft(!anywayForget, "the full check-up found nothing: it is committed by itself");
    const committed = page.locator("section.matter.done", {
      has: page.getByRole("heading", {
        name: /^Made it forget .+\. Commit [0-9a-f]{7}( · committed despite what a check found)?$/,
        level: 2,
      }),
    });
    await committed.waitFor({ timeout: 60_000 });
    const forgotHash = (await call(door, "log", { model: SMALL, sheet: false })).commits[0];
    must(
      forgotHash.kind === "forget" && /^[0-9a-f]{7}$/.test(forgotHash.hash ?? ""),
      `\`log\` lists it as a forget commit with a seven-letter hash: ${forgotHash.kind} ${forgotHash.hash}`,
    );
    await gaugeHolds(
      page,
      committed,
      /^Fine-tuned with LoRA all \d+ layers, lightly$/,
      "after a committed forgetting",
      "gauge-forget",
    );
    await shot(page, "b-3-forgotten-and-committed");
    say("And the forgetting is reverted");
    const reverted = await revertedNewest(door, SMALL, "the forgetting");
    must(
      reverted[0]?.kind === "revert" && reverted[0]?.undoes === forgotHash.commit,
      "the revert is one new commit that undoes the forgetting",
    );
    await page
      .locator(".moment", { hasText: /Reverted/ })
      .first()
      .waitFor({ timeout: 60_000 });
    await shot(page, "b-4-reverted");
    must(
      (await call(door, "examine", { model: SMALL, prompt: "The capital of France is" }))
        .continuation === before,
      "the model answers as it did before the forgetting",
    );
  } finally {
    await door.close().catch(() => {});
    await browser.close();
  }
}

// ---------------------------------------------------------------------------------------
say("C. A model shrunk for one use");
if (only.includes("c")) {
  const { browser, page, door } = await aVisit("kinds-shrink");
  try {
    await gotThroughTheDoor(door, SMALL);
    await seesTheModel(page).catch(() => {});
    const before = await saysOf(door, "The capital of France is", SMALL);
    const plan = await call(door, "plan", {
      model: SMALL,
      kind: "shrink",
      goal: "Shrink it for the way an encyclopedia is written",
      ...DATA,
      layers: 2,
    });
    must(plan.planned === true && plan.kind === "shrink", "the plan is written down");
    must(
      plan.would_read.dataset === DATA.dataset || plan.would_read.repo === DATA.dataset,
      "it says which data: Salesforce/wikitext",
    );
    must(
      /^2 of its \d+ layers/.test(plan.would_change),
      `it says how many of how many layers: ${plan.would_change}`,
    );
    const asked = await call(door, "operate", { model: SMALL });
    must(asked.asked === true && !("where" in asked), "the agent asks, with no address");
    const question = sheet(page, "Shrink it for one use?");
    await question.waitFor();
    must(
      (await question.getByText("Answer it in your agent.", { exact: true }).count()) === 1 &&
        (await onlyButtons(page, "the question", [], question)).length === 0,
      "the window shows “Shrink it for one use?” as words, with no button",
    );
    await shot(page, "c-1-the-question");
    must(
      (await passedOn(door, asked.request, true, "I approve")).answered === "yes",
      "the yes is taken",
    );
    await sheet(page, "Shrinking it").waitFor({ timeout: 90_000 });
    must(true, "the work shows: “Shrinking it”");
    const stands = await untilOn(
      door,
      SMALL,
      (now: Reply) => now.table?.state === "staged",
      "the change is made and staged",
      1500,
    );
    await sheet(page, "The change is made").waitFor();
    must(true, "the window says “The change is made”");
    must(
      (await sheet(page, "The change is made").locator(".gauge").count()) === 0,
      "a shrink that is made and waits for its check-up has no gauge yet: it is drawn when the check found something, or when it is kept",
    );
    await shot(page, "c-2-the-change-is-made");
    say(`  \`job\` says what was made: ${JSON.stringify(stands.table).slice(0, 600)}`);
    const silenced: number[] = stands.table.measured?.layers ?? [];
    must(
      silenced.length > 0 &&
        Math.min(...silenced) >= 1 &&
        Math.max(...silenced) <= (stands.table.measured?.of_layers ?? 0),
      `the layers \`job\` says were silenced count from 1, of ${stands.table.measured?.of_layers}: ${silenced.join(", ")}`,
    );
    must(
      /layers/i.test(JSON.stringify(stands.table)) && /before/i.test(JSON.stringify(stands.table)),
      "`job` says what was made: which layers, and the error before and after",
    );
    say("The shrink is committed after the full check-up, and its gauge is held");
    const anywayShrink = await commitIt(door, SMALL, "the shrink");
    soft(!anywayShrink, "the full check-up found nothing: it is committed by itself");
    const shrunk = page.locator("section.matter.done", {
      has: page.getByRole("heading", {
        name: /^Shrank the model by \d+ layers?\. Commit [0-9a-f]{7}( · committed despite what a check found)?$/,
        level: 2,
      }),
    });
    await shrunk.waitFor({ timeout: 60_000 });
    const shrinkCommit = (await call(door, "log", { model: SMALL, sheet: false })).commits[0];
    must(
      shrinkCommit.kind === "shrink" && /^[0-9a-f]{7}$/.test(shrinkCommit.hash ?? ""),
      `\`log\` lists it as a shrink commit with a seven-letter hash: ${shrinkCommit.kind} ${shrinkCommit.hash}`,
    );
    await gaugeHolds(
      page,
      shrunk,
      /^Edited directly (layers? .+|\d+ layers) left out$/,
      "after a committed shrink",
      "gauge-shrink",
    );
    await shot(page, "c-3-shrunk-and-committed");
    say("And the shrink is reverted");
    const revertedShrink = await revertedNewest(door, SMALL, "the shrink");
    must(
      revertedShrink[0]?.undoes === shrinkCommit.commit,
      "the revert is one new commit that undoes the shrink",
    );
    await page
      .locator(".moment", { hasText: /Reverted/ })
      .first()
      .waitFor({ timeout: 60_000 });
    await shot(page, "c-4-reverted");
    must(
      (await saysOf(door, "The capital of France is", SMALL)) === before,
      "the model is as it was",
    );
    must(
      (await call(door, "diff", { model: SMALL })).tensors.length === 0,
      "and no tensor differs from the model as it was fetched",
    );
  } finally {
    await door.close().catch(() => {});
    await browser.close();
  }
}
say("All of it holds.");
