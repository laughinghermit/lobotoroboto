// A check of git's words on a model, against the three programs running on this computer
// (`pnpm dev`), with `TEST_SIGN_IN=on` in the local Convex deployment.
//
//   node e2e/branches.ts     (from apps/web)
//
// A made-up person's agent commits a teaching, tags it, and starts two branches with
// `examine` and `branch`. Each branch commits a teaching of its own. The first branch is merged
// into the source: planned, asked once, its tests run and judged, committed with two parents.
// The second changed the same tensors: they are combined, each side's change added onto what
// the two last shared, its tests run and judged, and it is committed with two parents. A
// branch begun at the tag holds what the model held then. The sheet's hash chain is made again
// here from its own "Hashed from" texts, and the combined merge is reverted. The window is
// only looked at.
//
// It takes about ten minutes on a laptop: three short trainings of SmolLM2-360M and two merges.

import { createHash } from "node:crypto";
import type { Page } from "playwright-core";
import type { Door, Reply } from "./window.ts";
import {
  ASKED,
  aChrome,
  atTheModel,
  bridgeCommits,
  bridgeFollows,
  call,
  DATA,
  gotThroughTheDoor,
  LANGUAGE_RECIPE,
  later,
  letAgentIn,
  MODEL,
  must,
  onlyButtons,
  picture,
  rowsKeepToTheirPanel,
  SITE,
  say,
  seen,
  seesTheModel,
  signedIn,
  theDoor,
  theSheet,
  whatItSaid,
} from "./window.ts";

const BASE = process.env.BRANCH_NAMES ?? "";
const SIDE = `side${BASE}`;
const CLASH = `clash${BASE}`;
const THEN = `then${BASE}`;
const TESTS = [{ sentence: "It still goes on from the capital of France.", input: ASKED }];

let yeses = 0;

/** Waits until a model's log holds this many commits. */
async function commitsOf(door: Door, model: string, count: number): Promise<Reply[]> {
  for (let waited = 0; waited < 600; waited += 5) {
    const listed = await call(door, "log", { model, sheet: false });
    if ((listed.commits ?? []).length >= count) return listed.commits as Reply[];
    await call(door, "job", { model, wait: 5 });
  }
  throw new Error(`It did not come to pass: ${model} holds ${count} commits`);
}

/** Waits for what is staged on a model to wait for the agent's verdicts, and judges it. */
async function judged(door: Door, model: string): Promise<Reply> {
  for (let waited = 0; waited < 900; waited += 5) {
    const read = await call(door, "evaluate", { model });
    if (read.state === "judging") {
      const verdicts = (read.tests as Reply[]).map((each) => ({
        test: each.test,
        verdict: "passes",
        why: "The scripted agent takes the sentence as holding after.",
      }));
      return await call(door, "evaluate", { model, verdicts });
    }
    if (read.state === "failed") throw new Error(`The check-up failed: ${JSON.stringify(read)}`);
    await call(door, "job", { model, wait: 5 });
  }
  throw new Error("It did not come to pass: the tests wait for the agent's verdicts");
}

/** A short teaching of a model, under the person's one yes, judged and committed. */
async function aTeaching(door: Door, model: string, name: string, steps: number) {
  const before = ((await call(door, "log", { model, sheet: false })).commits ?? []).length;
  const planned = await call(door, "train", {
    model,
    action: "start",
    ...DATA,
    recipe: LANGUAGE_RECIPE,
    goal: `Teach it encyclopedia text, ${name}`,
    name: name.replaceAll(" ", "-"),
    steps,
    merge: true,
    tests: TESTS,
  });
  must(
    planned.asked === true,
    `${model}: the teaching asks the yes (${planned.why ?? planned.refused ?? ""})`,
  );
  yeses++;
  await call(door, "answer", { request: planned.request, approve: true, words: "I approve" });
  for (let waited = 0; waited < 900; waited++) {
    const stands = await call(door, "train", { model, action: "watch" });
    if (stands.state === "trained") break;
    if (stands.state === "failed") throw new Error(`It failed: ${JSON.stringify(stands)}`);
    await later(1);
  }
  must((await judged(door, model)).committed === true, `${model}: committed under its one yes`);
  const [newest] = await commitsOf(door, model, before + 1);
  return newest as Reply;
}

/**
 * Home, at the owner's width: its first words stand within a step of room under the page's
 * own header (the sidebar's trigger), and both its halves hold something.
 */
async function atHome(page: Page, title: string) {
  await page.goto(`${SITE}/`);
  await page.getByRole("heading", { name: title, level: 1 }).waitFor({ timeout: 60_000 });
  await page.getByRole("heading", { name: "Latest changes" }).waitFor();
  await page.setViewportSize({ width: 1920, height: 1048 });
  await page.waitForTimeout(400);
  const placed = await page.evaluate(() => {
    const bar = document.querySelector("main > header")?.getBoundingClientRect();
    const title = document.querySelector("main h1")?.getBoundingClientRect();
    const halves = [
      ...document.querySelectorAll(
        'main section[aria-labelledby="waits"], main section[aria-labelledby="latest"]',
      ),
    ].map((each) => each.getBoundingClientRect().height);
    return { gap: (title?.top ?? 0) - (bar?.bottom ?? 0), halves };
  });
  must(
    placed.gap <= 96 && placed.halves.length === 2 && placed.halves.every((each) => each > 40),
    `Home starts at the top (${Math.round(placed.gap)} under the page's header) and both halves hold something`,
  );
  await page.setViewportSize({ width: 1280, height: 800 });
}

/** One commit of a sheet, as the sheet tells it. */
type SheetCommit = { hash: string; hashed: string };

/** The commits of a sheet, in the order it lists them, from its own lines. */
function commitsOfSheet(text: string): SheetCommit[] {
  const found: SheetCommit[] = [];
  const lines = text.split("\n");
  for (let at = 0; at < lines.length; at++) {
    const head = /^- Commit: ([0-9a-f]{64}) \(/.exec(lines[at] ?? "");
    if (!head) continue;
    const hashed = /^- Hashed from: `(.*)`$/.exec(lines[at + 2] ?? "");
    found.push({ hash: head[1] ?? "", hashed: hashed?.[1] ?? "" });
  }
  return found;
}

const { browser, page } = await aChrome();
try {
  say("A made-up person signs in, and their agent clones the model and commits a teaching");
  await signedIn(page);
  // The whole pair: the door renews where the hour runs out, as a real agent's client does.
  const door = await theDoor(await letAgentIn(page, "scripted agent"), "branches-check");
  await gotThroughTheDoor(door);
  await seesTheModel(page);
  const first = await aTeaching(door, MODEL, "first", 4);

  say("log with tag: a word the person chose names the commit");
  const tagged = await call(door, "log", { model: MODEL, tag: "first-teaching" });
  must(!tagged.refused, `the tag is written: ${JSON.stringify(tagged).slice(0, 160)}`);

  say("examine with branch: two branches, each begins where the model stands");
  for (const name of [SIDE, CLASH]) {
    const made = await call(door, "examine", { model: MODEL, branch: name });
    must(!made.refused && made.why === undefined, `the branch ${name} is started`);
  }
  const sideStart = await commitsOf(door, SIDE, 1);
  must(sideStart[0]?.kind === "branch", "a branch's first commit is kind branch, of its source");
  await aTeaching(door, SIDE, "on side", 4);
  // A different length of training, so that the two branches change the same tensors to
  // different numbers: the same steps on the same data from the same point would make them
  // alike, and a merge of what is alike has nothing to combine.
  await aTeaching(door, CLASH, "on clash", 6);

  say("plan with from: the side branch comes in, under one yes, judged and committed");
  const merging = await call(door, "plan", {
    model: MODEL,
    from: SIDE,
    goal: "Bring in what side committed",
  });
  must(merging.planned === true, `the merge is planned: ${merging.why ?? ""}`);
  const asked = await call(door, "operate", { model: MODEL });
  must(typeof asked.request === "string", "operate asks the person's yes to the merge");
  yeses++;
  await call(door, "answer", { request: asked.request, approve: true, words: "I approve" });
  must((await judged(door, MODEL)).committed === true, "the merge is committed");
  const merged = await commitsOf(door, MODEL, 2);
  must(merged[0]?.kind === "merge", "the newest commit of the source is the merge");

  say("A second merge, of a branch that changed the same tensors: combined, tested, committed");
  const clash = await call(door, "plan", {
    model: MODEL,
    from: CLASH,
    goal: "Bring in what clash committed",
  });
  must(clash.planned === true, `the merge is planned: ${clash.why ?? clash.refused ?? ""}`);
  must(
    /[1-9]\d* tensors? both changed combined/.test(String(clash.would_change)) &&
      /the tests decide/.test(String(clash.would_change)),
    `the plan says at least one tensor is combined, and that the tests decide: ${clash.would_change}`,
  );
  const askedAgain = await call(door, "operate", { model: MODEL });
  must(typeof askedAgain.request === "string", "operate asks the person's yes to it");
  await atHome(page, "One question waits for you.");
  await picture(page, "home-waiting");
  yeses++;
  await call(door, "answer", { request: askedAgain.request, approve: true, words: "I approve" });
  must((await judged(door, MODEL)).committed === true, "the combined merge is committed");
  const combined = await commitsOf(door, MODEL, 3);
  must(combined[0]?.kind === "merge", "the newest commit of the source is the combined merge");
  const told = (await theSheet(door, MODEL)).split("\n").map((line) => line.trim());
  const from = told.indexOf("- Combined, each from three states (shared, ours, theirs):");
  const STATE = "(?:[0-9a-f]{64}|the model's own file)";
  must(
    from >= 0 && new RegExp(`^- \\S+: ${STATE}, ${STATE}, ${STATE}$`).test(told[from + 1] ?? ""),
    "the sheet keeps the three fingerprints each combined tensor is made from",
  );

  say(
    "Home: from the top, what waits at the left, the latest changes at the right with their tests",
  );
  await atHome(page, "Nothing waits for you.");
  const latest = page.getByRole("region", { name: "Latest changes" }).getByRole("listitem");
  must((await latest.count()) >= 3, `Home tells the latest changes (${await latest.count()})`);
  must(
    (await page
      .getByRole("main")
      .getByText(/^\d+ tests? pass(es)?$/)
      .count()) >= 1,
    "the latest changes say how their tests went, as counts",
  );
  const clipped = await rowsKeepToTheirPanel(page);
  must(
    clipped.length === 0,
    `each latest change keeps inside its panel, its time and pills whole${clipped.length ? ` (${clipped.join("; ")})` : ""}`,
  );
  await picture(page, "home-changes");

  say("examine with branch and at: a branch begun at the tag holds what the model held then");
  const then = await call(door, "examine", { model: MODEL, branch: THEN, at: "first-teaching" });
  must(!then.refused && then.why === undefined, "the branch at the tag is started");
  const thenLog = await commitsOf(door, THEN, 1);
  must(
    thenLog.length === 1 && thenLog[0]?.kind === "branch",
    "it begins with one commit, of the source at the tag",
  );

  say("The sheet's hash chain, made again here from its own texts");
  const chain = commitsOfSheet(await theSheet(door, MODEL));
  const bad = chain.flatMap((one, at) => {
    const made = createHash("sha256").update(one.hashed, "utf8").digest("hex");
    return made === one.hash ? [] : [`commit ${at + 1}`];
  });
  must(
    chain.length === 3 && bad.length === 0,
    `sha256 of each "Hashed from" text is its commit's hash (${chain.length} commits)`,
  );
  const parents = (JSON.parse(chain[1]?.hashed ?? "{}") as { parents?: unknown[] }).parents ?? [];
  must(parents.length === 2, "the merge's hash names both its parents");
  const combinedParents =
    (JSON.parse(chain[2]?.hashed ?? "{}") as { parents?: unknown[] }).parents ?? [];
  must(combinedParents.length === 2, "the combined merge's hash names both its parents too");
  must(chain[0]?.hash.startsWith(first.hash ?? "") === true, "the first commit is the teaching");

  say("The window: the merge as a commit of the list, and nothing to press");
  await atTheModel(page);
  must((await bridgeCommits(page, 2)).length >= 2, "the bridge reads the model's commits by hash");
  await onlyButtons(page, "the model's page", []);
  // The combined merge, by its own hash: opened, it says what came in. Its words come once the
  // opened commit's record is read, so they are waited for.
  const mergeRow = page.getByRole("group", {
    name: new RegExp(`^${String(combined[0]?.hash ?? "").slice(0, 7)} `),
  });
  await mergeRow.getByRole("button").first().click();
  // It says what came in, in plain words; how its parts came in opens under that line.
  const cameIn = mergeRow.getByRole("button", { name: /^Brought in \d+ commits? from .+$/ });
  await cameIn
    .first()
    .waitFor({ timeout: 30_000 })
    .catch(() => undefined);
  await cameIn
    .first()
    .click()
    .catch(() => undefined);
  const truthful = mergeRow.getByText(
    /^\d+ parts? replaced whole, \d+ parts? combined from both branches\.$/,
  );
  await truthful
    .first()
    .waitFor({ timeout: 30_000 })
    .catch(() => undefined);
  await seen(
    page,
    (await truthful.count()) === 1,
    "the history says the merge truthfully: what came in, and, opened, what was replaced whole and what was combined from both",
  );
  await picture(page, "model-merged");

  say("An agent in the browser moves to a branch from the Branches tab, by the UI SDK's bridge");
  await page.getByRole("tab", { name: "Branches" }).click();
  await page.waitForURL(/\/branches$/);
  const source = page.url();
  const followed = await bridgeFollows(page, (each) => (each.label ?? "").startsWith(SIDE));
  await page.waitForURL((url) => !url.href.endsWith("/branches")).catch(() => undefined);
  must(
    followed.ok && page.url() !== source,
    `it follows the branch's link to its page: ${followed.error?.message ?? page.url()}`,
  );

  say("revert: the combined merge is reverted as one commit, under the person's yes");
  const reverting = await call(door, "revert", { model: MODEL });
  must(typeof reverting.request === "string", "the revert asks the person");
  yeses++;
  await call(door, "answer", { request: reverting.request, approve: true, words: "Revert it" });
  const after = await commitsOf(door, MODEL, 4);
  must(after[0]?.kind === "revert", "the revert stands as a commit of its own");
  const restored = await call(door, "diff", { model: MODEL, from: merged[0]?.hash });
  must(
    restored.line === "Nothing differs between the two.",
    `the model is again as the first merge left it: ${JSON.stringify(restored).slice(0, 200)}`,
  );

  say(`${yeses} yeses: one for each teaching, each merge and the revert, and no more.`);
  must(yeses === 6, "one yes for each change");
} catch (error) {
  // What the page said when it failed, into the log, for a run on GitHub's runners.
  await whatItSaid(page, String(error));
  throw error;
} finally {
  await browser.close();
}
