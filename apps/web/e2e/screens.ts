// The window's screens that need no model, held to the window's rules and photographed at
// three sizes where `PICTURES` names a folder: the sign-in, the rules and the guide for whoever
// is not signed in, an address that leads nowhere, a report's link that opens nothing,
// agreeing to the rules, the first steps, the guide and Settings in the window, and letting an
// agent in, and signing out to the landing page. Every screen has the lockup in its shell,
// and moving between the pages never loads the page anew. Part of `pnpm e2e`: short, and it reads no model.
//
//   node e2e/screens.ts     (from apps/web, with `pnpm dev` running and TEST_SIGN_IN on)

import { randomBytes } from "node:crypto";
import type { Page } from "playwright-core";
import { THE_PERSONS } from "../lib/bridge.ts";
import {
  AGREE_WORDS,
  aChrome,
  agrees,
  barAndHead,
  bridgeActs,
  bridgeSees,
  homeLink,
  later,
  lockupHolds,
  must,
  nothingOnTop,
  onlyButtons,
  pageLink,
  pagesShown,
  picture,
  registerClient,
  SITE,
  say,
  signedUp,
  startAuthorization,
  watchSideways,
  whatItSaid,
} from "./window.ts";

/** The guarantee's promise, as lib/tiers.ts words it. */
const GUARANTEE_WORDS =
  "If the tests we agreed with you in the plan do not pass, you get the full price back.";

const { browser, page } = await aChrome();
const strays = watchSideways(page);
try {
  say("Whoever is not signed in: the sign-in, in the window's own frame");
  await page.goto(SITE);
  await page
    .getByRole("heading", {
      name: "Your AI model, changed as you asked. Proven, or you pay nothing.",
      level: 1,
    })
    .waitFor();
  await saysNoTensor(page, "the landing page");
  await lockupHolds(page);
  const header = page.getByRole("banner");
  must(
    (await header.getByRole("link", { name: "LobotoRoboto, home", exact: true }).count()) === 1 &&
      (await page.getByText("LobotoRoboto", { exact: true }).count()) === 1,
    "the header's mark is the way home, and the page's last line names the window",
  );
  must(
    ((await header.textContent()) ?? "").trim() === "Guide",
    "the header holds the mark and the guide's link, and nothing else",
  );
  must(
    (await pagesShown(page)).join() === "Guide",
    "whoever is not signed in has one page beside the lockup, the guide",
  );
  // Its questions open in place: every one is opened, so the page is read whole.
  for (const fold of await page
    .getByRole("region", { name: "Questions" })
    .getByRole("button")
    .all())
    await fold.click();
  must(
    (await page.getByText("Any AI LoRA can fine-tune:", { exact: false }).count()) === 1,
    "it names the kinds of model it fine-tunes, once",
  );
  await onlyButtons(page, "the sign-in", ["Sign in with Hugging Face"]);
  must(await nothingOnTop(page), "nothing lies on top of it");
  // The landing page beneath the first screen says nothing twice, as one offer: the three
  // pillars (the one GitHub comparison stands on the first screen), the changes a buyer can name, the proof (two parts, each a picture of the window on a sample model), how it works,
  // everything one price holds with the named guarantee leading the price, the questions, and
  // the close beside who is behind it.
  const main = page.getByRole("main");
  must(
    (await main.getByRole("heading", { level: 2 }).allTextContents()).join() ===
      "A repository for your AI model.,Name the change.,Every test, before and after.,See the proof before you pay.,How it works,Everything in one price.,Questions,Prove your next change.,Who is behind it",
    "beneath the first screen, the landing page's parts, in their order",
  );
  const pillars = page.getByRole("region", { name: "A repository for your AI model." });
  must(
    (await pillars.getByRole("heading", { level: 3 }).allTextContents()).join() ===
      "Work on it together, like a repo.,Change control.,Auditability.",
    "the three pillars, in the owner's order",
  );
  must(
    (await page.getByText("Think GitHub, but for your AI model.", { exact: true }).count()) === 1 &&
      (await page
        .getByRole("region", {
          name: "Your AI model, changed as you asked. Proven, or you pay nothing.",
        })
        .getByText("Think GitHub, but for your AI model.")
        .count()) === 1,
    "the one comparison, said once, on the first screen",
  );
  must(
    (await pillars.getByText("Coming soon", { exact: true }).count()) === 1,
    "working together says, by a small label, that it is coming soon",
  );
  const steps = page.getByRole("region", { name: "How it works" });
  must(
    (await steps.getByRole("heading", { level: 3 }).allTextContents()).join() ===
      "Say it.,Approve and pay.,Receive it.",
    "how it works, three steps",
  );
  must(
    (await page.getByRole("link", { name: "See a sample report" }).getAttribute("href")) ===
      "/report/sample",
    "the first screen leads to a sample report",
  );
  // Its pictures are of the window on a sample model, captioned so, one in the reader's theme
  // for each part.
  const pictures = await page.locator("main figure img").evaluateAll((all) =>
    all.map((each) => ({
      alt: each.getAttribute("alt") ?? "",
      src: each.getAttribute("src") ?? "",
      shown: each.getBoundingClientRect().width > 0,
    })),
  );
  must(
    (await page.locator("main figure").count()) === 2 &&
      (await page.locator("main img").count()) === 4 &&
      pictures.every((each) => each.alt.startsWith("A sample model") && /app-/.test(each.src)) &&
      pictures.filter((each) => each.shown).length === 2 &&
      (await page.locator("main figcaption", { hasText: /^A sample model\.$/ }).count()) === 2,
    "two framed pictures, both of the window on a sample model and captioned so, each in the reader's theme alone",
  );
  const words = (await page.locator("main").textContent()) ?? "";
  must(
    ["sha256", "LoRA", "MCP server"].every((term) => words.split(term).length - 1 <= 1) &&
      !/tensor/i.test(words),
    "a builder's word stands at most once, and no tensor is named",
  );
  must(
    !/\b(clone|commit|branch|merge|revert|rebase|push|pull)\w*\b/i.test(words),
    "it says no command and no word of git: it sells the result",
  );
  must(
    (await page.getByText("Laughing Hermit", { exact: false }).count()) === 1,
    "it says once who is behind it",
  );
  must(
    (await page.getByText("Pass-or-Refund Guarantee", { exact: false }).count()) === 1,
    "the guarantee is named once, over its promise",
  );
  must(
    (await page.getByText(GUARANTEE_WORDS, { exact: true }).count()) === 1,
    "its promise is the narrow one: the full price back if the agreed tests do not pass",
  );
  // The first screen: at most about 150 words, its one button in view at 1,920 and at 1,440.
  const first = page.getByRole("region", {
    name: "Your AI model, changed as you asked. Proven, or you pay nothing.",
  });
  must(
    (await first
      .getByText("The repository for your AI model's weights: every change tested, approved", {
        exact: false,
      })
      .count()) === 1,
    "the first screen says what it is: a repository for an AI model's weights",
  );
  const above = ((await first.textContent()) ?? "").split(/\s+/).filter(Boolean).length;
  must(above <= 150, `the first screen says it in at most 150 words (${above})`);
  for (const [width, height] of [
    [1920, 1080],
    [1440, 900],
  ] as const) {
    await page.setViewportSize({ width, height });
    await page.evaluate(() => window.scrollTo(0, 0));
    const button = await first
      .getByRole("button", { name: "Sign in with Hugging Face" })
      .boundingBox();
    must(
      button !== null && button.y + button.height <= height,
      `at ${width} by ${height}, the one button stands on the first screen`,
    );
  }
  // The guarantee and the price: no card and no button, and prices said nowhere else.
  const pricing = page.getByRole("region", {
    name: "Everything in one price.",
  });
  must(
    (await pricing.getByRole("button").count()) === 0 &&
      (await page.locator('[data-slot="card"]').count()) === 0,
    "the guarantee and the price hold no button and no card",
  );
  // The questions open in place, one fold each, and say the guide's own words.
  const questions = page.getByRole("region", { name: "Questions" });
  must(
    (await questions.getByRole("button").allTextContents()).join() ===
      "Where does my data stay?,Can I leave?,Can I run it myself?,Which AI?",
    "the questions a buyer asks, each opening in place",
  );
  must(
    (await pricing.getByText("$149, $499 or $1,499 a change", { exact: false }).count()) === 1 &&
      (await page.getByText(/\$149|\$1,499/).count()) ===
        (await pricing.getByText(/\$149|\$1,499/).count()),
    "the prices ($149, $499 or $1,499 a change) stand under the guarantee and nowhere else",
  );
  for (const [width, height] of [
    [1920, 1048],
    [1280, 800],
  ] as const) {
    // The end in two halves sharing a top line, neither empty; and the page's last line.
    await page.setViewportSize({ width, height });
    await page.waitForTimeout(300);
    const laid = await page.evaluate(() => {
      const box = (each: Element) => each.getBoundingClientRect();
      const closing = document.querySelector('[aria-label="Start"]');
      const halves = [...(closing?.children ?? [])]
        .map((each) => ({ top: box(each).top, words: (each.textContent ?? "").trim().length }))
        // The hairline over them holds no words.
        .filter((each) => each.words > 0);
      return { halves, foot: document.querySelectorAll('nav[aria-label="About"] a').length };
    });
    must(
      laid.halves.length === 2 &&
        Math.abs((laid.halves[0]?.top ?? 0) - (laid.halves[1]?.top ?? 0)) <= 1 &&
        laid.halves.every((each) => each.words > 30) &&
        laid.foot >= 2,
      `at ${width}, the page ends in two halves sharing a top line, then its last line`,
    );
  }
  await picture(page, "landing");

  say("A sample report, opened by anyone from the landing page");
  await page.goto(`${SITE}/report/sample`);
  await page.getByText("A sample report. Yours shows your own model's records.").waitFor();
  await saysNoTensor(page, "the sample report");
  must((await page.title()).startsWith("Sample change report: "), "its title says it is a sample");
  must(
    (await page
      .getByRole("region", { name: /^[0-9a-f]{7} / })
      .getByText("3 tests pass", { exact: true })
      .count()) === 1 &&
      (await page.getByRole("region", { name: "Tests" }).getByRole("row").count()) === 3,
    "it shows the commit's proof line and its three tests",
  );
  await page.getByText("the commit's own hash.", { exact: false }).waitFor();
  must(
    (await page.getByText("Computed in your browser:", { exact: false }).count()) === 1 &&
      (await page.getByText("not the commit's own hash", { exact: false }).count()) === 0,
    "its hash checks in the reader's browser",
  );
  // Its one fold (the text the hash was made from) opens in place, and is no button.
  await onlyButtons(page, "the sample report", [], page.getByRole("main"));
  must(
    (await page.locator('meta[name="robots"][content*="noindex"]').count()) === 1,
    "it has no button but its fold, and no page to be found",
  );
  await picture(page, "report-sample");

  say("The sign-in page, at its own address and wherever a page needs a person signed in");
  for (const where of ["/sign-in", "/models"]) {
    await page.goto(`${SITE}${where}`);
    await page.getByRole("heading", { name: "Sign in", level: 1 }).waitFor();
    await barAndHead(
      page,
      "Sign in with your Hugging Face account to work on AI models like a repo, every change tested, approved by you and undoable, with a record anyone can audit.",
    );
    await onlyButtons(page, `the sign-in at ${where}`, ["Sign in with Hugging Face"]);
    must(
      (await page.getByRole("link", { name: "rules of use" }).count()) === 1,
      `the sign-in at ${where} leads to the rules of use`,
    );
  }
  await page.goto(`${SITE}/sign-in`);
  await page.getByRole("heading", { name: "Sign in", level: 1 }).waitFor();
  await picture(page, "sign-in");

  say("The rules and the guide, readable by anyone, in the same frame");
  await page.goto(`${SITE}/rules`);
  await page.getByRole("heading", { name: "Rules of use", level: 1 }).waitFor();
  await barAndHead(page);
  {
    // A document on two columns at the owner's width: the sections as links at the left, the
    // rules on the reading measure at the right, beginning on a column of their own and parted
    // by shadcn's Separator.
    await page.setViewportSize({ width: 1920, height: 1048 });
    await page.waitForTimeout(300);
    const laid = await page.evaluate(() => {
      const parts = [...document.querySelectorAll('main section[id^="rule-"]')];
      const column = parts[0]?.parentElement;
      return {
        title: document.querySelector("main h1")?.getBoundingClientRect().left ?? 0,
        text: parts[0]?.getBoundingClientRect().left ?? 0,
        links: document.querySelectorAll('nav[aria-labelledby="on-this-page"] a').length,
        parts: parts.length,
        rules: column ? column.querySelectorAll(':scope > [role="separator"]').length : 0,
      };
    });
    must(
      laid.text - laid.title > 300 && laid.links === laid.parts && laid.rules === laid.parts - 1,
      `the rules stand on their own column (${Math.round(laid.text - laid.title)} right of the title), with ${laid.links} links to their ${laid.parts} sections and a rule between each`,
    );
    await page.setViewportSize({ width: 1280, height: 800 });
  }
  await picture(page, "rules");
  await page.goto(`${SITE}/guide`);
  await page.getByRole("heading", { name: "Guide", level: 1 }).waitFor();
  await saysNoTensor(page, "the guide");
  must(
    (await page.getByRole("main").getByRole("heading", { level: 2 }).allTextContents()).join() ===
      "How a change goes,A request, in plain words,What your business gets,Questions,Which AI",
    "the guide's parts, in their order: the steps, a request, what a business gets, questions, which AI",
  );
  // The three steps and the three gains each stand on one row of three at a wide screen, each
  // part starting at the page's own left edge.
  await page.setViewportSize({ width: 1920, height: 1048 });
  await page.waitForTimeout(300);
  const rows = await page.evaluate(() => {
    const head = document.querySelector("main h1")?.getBoundingClientRect();
    return ["how", "gets"].map((id) => {
      const lefts = [...document.querySelectorAll(`#${id} li`)].map((each) =>
        Math.round(each.getBoundingClientRect().left),
      );
      return { lefts, edge: Math.round(head?.left ?? 0) };
    });
  });
  must(
    rows.every(
      (row) => row.lefts.length === 3 && new Set(row.lefts).size === 3 && row.lefts[0] === row.edge,
    ),
    "at 1,920 the steps and the gains each stand on one row of three, from the page's own edge",
  );
  must(
    (await page.locator('a[href="/#questions"]').count()) === 1 &&
      (await page.getByText("Can I run it myself?", { exact: true }).count()) === 0,
    "signed out, the guide links the landing page's questions instead of saying them again",
  );
  await page.setViewportSize({ width: 1280, height: 800 });
  must(
    (await page.getByText(/\b(clone|cherry-pick|rebase)\b/i).count()) === 0,
    "the guide is no list of commands to say",
  );
  must(
    (await page.getByRole("heading", { name: "Which AI", level: 2 }).count()) === 1 &&
      (await page
        .locator("main dl dt")
        .filter({ hasText: /^Robots$/ })
        .count()) === 1,
    "the guide's last part says which AI it works for, one plain line each",
  );
  must((await page.getByText(/example/i).count()) === 0, "the guide names no example recipe");
  must(
    (await page.getByText("claude mcp add").count()) === 0,
    "the guide does not say again how to connect an agent: the first steps say it once",
  );
  await onlyButtons(page, "the guide");
  await picture(page, "guide-signed-out");

  say("An address that leads nowhere, and a report's link that opens nothing");
  await page.goto(`${SITE}/no/such/place`);
  await page.getByRole("heading", { name: "Nothing is here", level: 1 }).waitFor();
  await lockupHolds(page);
  await picture(page, "not-found");
  await page.goto(`${SITE}/report/${randomBytes(32).toString("base64url")}`);
  await page.getByRole("heading", { name: "This link opens no report", level: 1 }).waitFor();
  await lockupHolds(page);
  await onlyButtons(page, "a report that opens nothing");
  await picture(page, "report-none");

  say("A person signs up: the rules, and one checkbox and one blue button");
  await signedUp(page);
  must(
    await page.getByRole("button", { name: "Agree and continue", exact: true }).isDisabled(),
    "the button cannot be pressed until the box is ticked",
  );
  must((await page.getByRole("checkbox", { name: AGREE_WORDS }).count()) === 1, "one checkbox");
  await lockupHolds(page);
  must((await pagesShown(page)).length === 0, "before agreeing, the shell holds no page to open");
  {
    // At the owner's width the button is in the first screen, and stays in view to the end.
    await page.setViewportSize({ width: 1920, height: 1048 });
    await page.waitForTimeout(300);
    const button = page.getByRole("button", { name: "Agree and continue", exact: true });
    const first = await button.boundingBox();
    await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
    await page.waitForTimeout(300);
    const last = await button.boundingBox();
    must(
      first !== null &&
        first.y + first.height <= 1048 &&
        last !== null &&
        last.y >= 0 &&
        last.y + last.height <= 1048,
      "before agreeing, the button is in the first screen and stays in view while the rules scroll",
    );
    await page.evaluate(() => window.scrollTo(0, 0));
    await page.setViewportSize({ width: 1280, height: 800 });
  }
  await picture(page, "agreeing");
  // An agent in the person's browser reads the rules' checkbox and button with the person's
  // sentence, and ticks and presses nothing of theirs (the UI SDK's bridge).
  const rules = await bridgeSees(page);
  must(
    rules.find((each) => each.component === "checkbox")?.confirm === THE_PERSONS.tick &&
      rules.find((each) => each.label === "Agree and continue")?.confirm === THE_PERSONS.agree,
    "the bridge hands an agent the person's sentence for the checkbox and the button",
  );
  const ticked = await bridgeActs(page, [{ ref: "checkbox", action: "setChecked", args: [true] }]);
  must(
    !ticked.ok && !(await page.getByRole("checkbox", { name: AGREE_WORDS }).isChecked()),
    `ticking it through the bridge is refused: ${ticked.error?.message ?? ""}`,
  );
  await agrees(page);

  say("The first steps, said once");
  await page.getByRole("heading", { name: "Connect your agent", level: 1 }).waitFor();
  must(
    (await page.getByText(`${SITE}/api/mcp`, { exact: true }).count()) === 1 &&
      (await page.getByText("claude mcp add").count()) === 0,
    "the one next step in plain words: LobotoRoboto's address, once, and no line to type",
  );
  await page.getByRole("button", { name: "Details" }).click();
  must(
    (await page.getByText("claude mcp add").count()) === 1,
    "the line to type for Claude Code, once, under Details",
  );
  must(
    (await page.getByText(/moving off OpenAI fine-tuning/).count()) === 1,
    "three things to ask, one of them moving off OpenAI fine-tuning",
  );
  await onlyButtons(page, "the first steps");
  await barAndHead(page);
  await picture(page, "empty");

  say("The guide and Settings, in the window: one page, never loaded anew");
  must(
    (await pagesShown(page)).join() === "Models,Guide,Settings",
    "the sidebar holds three pages: Models, Guide and Settings",
  );
  // A mark left on the page's own window survives only where moving swaps the page in place.
  await page.evaluate(() => {
    (window as unknown as { stays: string }).stays = "still here";
  });
  const stays = () =>
    page.evaluate(() => (window as unknown as { stays?: string }).stays === "still here");
  await pageLink(page, "Guide").click();
  await page.getByRole("heading", { name: "Guide", level: 1 }).waitFor();
  await barAndHead(page);
  must(await stays(), "moving to the guide swaps the page in place: nothing is loaded anew");
  must(
    (await pageLink(page, "Guide").getAttribute("aria-current")) === "page",
    "the guide's link is the page shown",
  );
  await picture(page, "guide");
  // An agent in the browser that looks behind the other tabs moves nothing of the person's.
  const was = await page.evaluate(() => [location.href, history.length]);
  await page.evaluate(() =>
    (window as unknown as { agent: { query(asked: unknown): Promise<unknown> } }).agent.query({
      closed: true,
    }),
  );
  await page.waitForTimeout(1000);
  const now = await page.evaluate(() => [location.href, history.length]);
  must(
    now[0] === was[0] && now[1] === was[1],
    `a look behind the other tabs, by the bridge, leaves the address and the history as they were: ${now.join(", ")}`,
  );
  await pageLink(page, "Models").click();
  await page.getByRole("heading", { name: "No models yet", level: 2 }).waitFor();
  must(await stays(), "moving to Models swaps the page in place");
  await homeLink(page).click();
  await page.getByRole("heading", { name: "Connect your agent", level: 1 }).waitFor();
  must(await stays(), "the lockup leads home, in place");
  await pageLink(page, "Settings").click();
  await page.getByRole("heading", { name: "Settings", level: 1 }).waitFor();
  must(await stays(), "moving to Settings swaps the page in place");
  must((await page.title()) === "Settings · LobotoRoboto", "the tab of the browser names the page");
  must(
    (await page.getByRole("heading", { name: "Plan and team", level: 2 }).count()) === 1,
    "Settings says the plan and what a team is",
  );
  await onlyButtons(page, "Settings", ["Sign out"]);
  await barAndHead(page, "Only you can change what is here.");
  must(
    (await page
      .getByText("The hosted service is coming soon: $149, $499 or $1,499 a change.")
      .count()) === 1,
    "Settings says the hosted service is free for now, and its price coming soon",
  );
  const out = (await bridgeSees(page)).find((each) => each.label === "Sign out");
  must(
    out?.confirm === THE_PERSONS.signOut,
    `the bridge reads "Sign out" with the person's sentence: ${out?.confirm ?? "none"}`,
  );
  const pressed = await bridgeActs(page, [{ ref: "Sign out", action: "press" }]);
  await later(1);
  must(
    !pressed.ok && (await page.getByRole("heading", { name: "Settings", level: 1 }).count()) === 1,
    `pressing it through the bridge is refused, and the person stays signed in: ${pressed.error?.message ?? ""}`,
  );
  await picture(page, "settings");

  say("Signed in, a hard reload on a slow line: the same one mark, and the bar drawn once");
  for (const path of ["/", "/models", "/guide", "/settings"]) {
    const tab = await page.context().newPage();
    await slowReload(tab, path, "signed in");
    await tab.close();
  }

  say("An agent asks to be let in: the question, in the window's frame");
  const registered = await registerClient("Photo agent");
  const started = await startAuthorization(registered.body.client_id);
  await page.goto(started.location);
  await page.getByRole("heading", { name: "Let this agent work for you?", level: 1 }).waitFor();
  await lockupHolds(page);
  await onlyButtons(page, "letting an agent in", ["Allow", "Do not allow"]);
  await page.waitForTimeout(1200);
  const allow = (await bridgeSees(page)).find((each) => each.label === "Allow");
  must(allow?.confirm === THE_PERSONS.allow, "the bridge reads Allow with the person's sentence");
  const allowed = await bridgeActs(page, [{ ref: allow.ref, action: "press" }]);
  must(
    !allowed.ok &&
      allowed.error?.message.includes(THE_PERSONS.allow) === true &&
      (await page.getByRole("heading", { name: "Let this agent work for you?" }).count()) === 1,
    `an agent cannot let itself in through the bridge: ${allowed.error?.message ?? ""}`,
  );
  await picture(page, "connect");

  say("Signing out: the landing page at /, address and bar together");
  await page.goto(SITE);
  await pageLink(page, "Settings").click();
  await page.getByRole("heading", { name: "Settings", level: 1 }).waitFor();
  const before = await page.evaluate(() => performance.timeOrigin);
  await page.getByRole("button", { name: "Sign out", exact: true }).click();
  await page
    .getByRole("heading", {
      name: "Your AI model, changed as you asked. Proven, or you pay nothing.",
      level: 1,
    })
    .waitFor();
  const outTabs = async () =>
    (await pagesShown(page)).join() === "Guide" &&
    (await page
      .getByRole("banner")
      .getByRole("link")
      .evaluateAll((all) => all.map((each) => each.getAttribute("href")).join())) === "/,/guide";
  must(new URL(page.url()).pathname === "/", "signing out brings the address to /");
  must(await outTabs(), "the header then holds only the guide and the lockup");
  must(
    (await page.evaluate(() => performance.timeOrigin)) === before,
    "signing out does not load the page anew",
  );
  await page.goBack();
  await page
    .getByRole("heading", {
      name: "Your AI model, changed as you asked. Proven, or you pay nothing.",
      level: 1,
    })
    .waitFor();
  must(
    new URL(page.url()).pathname === "/" && (await outTabs()),
    "the browser's back button leads to no signed-in page, and the header stays as it is",
  );
  await page.goto(`${SITE}/settings`);
  await page.getByRole("heading", { name: "Sign in", level: 1 }).waitFor();
  must(
    new URL(page.url()).pathname === "/settings",
    "a signed-in page opened while signed out shows the sign-in in its place",
  );

  say("A hard reload on a slow line and a slow processor: one loading mark, and nothing moves");
  for (const path of ["/", "/sign-in", "/guide", "/settings", "/report/sample"]) {
    const slow = await browser.newContext({ viewport: { width: 1920, height: 1048 } });
    await slowReload(await slow.newPage(), path, "signed out");
    await slow.close();
  }
  {
    // For whoever asked for less motion, even the loading screen keeps still.
    const still = await browser.newContext({ reducedMotion: "reduce" });
    const tab = await still.newPage();
    const cdp = await still.newCDPSession(tab);
    await cdp.send("Emulation.setCPUThrottlingRate", { rate: 6 });
    await tab.goto(SITE, { waitUntil: "commit" });
    await tab
      .locator('main[aria-busy="true"]')
      .waitFor({ timeout: 60_000 })
      .catch(() => {});
    const moving = await tab.evaluate(
      () => document.getAnimations().filter((each) => each.playState === "running").length,
    );
    must(moving === 0, `under prefers-reduced-motion nothing moves while it loads (${moving})`);
    await still.close();
  }
  await page.waitForTimeout(700);
  must(
    strays.length === 0,
    `no page it visited scrolls sideways${strays.length ? ` (${strays.join(", ")})` : ""}`,
  );
  say("All screens hold.");
} catch (error) {
  // What the page said when it failed, into the log, for a run on GitHub's runners.
  await whatItSaid(page, String(error));
  throw error;
} finally {
  await browser.close();
}

/**
 * A hard reload of a page on a slow line and a slow processor, watched from the first byte:
 * never two marks of waiting at once, nothing shifted, the lockup drawn once where it stands,
 * and nothing that moves by itself but the loading screen, the waiting dot and the GPU's.
 */
async function slowReload(tab: Page, path: string, who: string) {
  const cdp = await tab.context().newCDPSession(tab);
  await cdp.send("Network.enable");
  await cdp.send("Network.setCacheDisabled", { cacheDisabled: true });
  await cdp.send("Network.emulateNetworkConditions", {
    offline: false,
    latency: 300,
    downloadThroughput: 200_000,
    uploadThroughput: 100_000,
  });
  await cdp.send("Emulation.setCPUThrottlingRate", { rate: 4 });
  await tab.addInitScript(() => {
    const seen = { shift: 0, most: 0, bar: new Set<string>(), moved: new Set<string>() };
    Object.assign(window, { __load: seen });
    new PerformanceObserver((list) => {
      for (const each of list.getEntries() as (PerformanceEntry & {
        value: number;
        hadRecentInput: boolean;
      })[])
        if (!each.hadRecentInput) seen.shift += each.value;
    }).observe({ type: "layout-shift", buffered: true });
    const look = () => {
      // A mark of waiting: a progress line, or a part that holds its room and says it loads.
      const marks = [
        ...document.querySelectorAll('[role="progressbar"], [aria-busy="true"] > [role="status"]'),
      ].filter((each) => each.getBoundingClientRect().width > 0).length;
      seen.most = Math.max(seen.most, marks);
      const bar = document
        .querySelector('a[aria-label="LobotoRoboto, home"]')
        ?.getBoundingClientRect();
      if (bar) seen.bar.add(`${Math.round(bar.top)}/${Math.round(bar.height)}`);
      for (const each of document.getAnimations()) {
        const target = (each.effect as KeyframeEffect | null)?.target;
        if (!(target instanceof Element) || each.playState !== "running") continue;
        // What may move by itself: the loading screen, and the dots that breathe (what waits
        // for the person, and a job at work).
        // And the landing page's beam, the one decorative exception (docs/design.md, "Motion").
        if (target.closest('main[aria-busy="true"], [class*="animate-pulse"], [data-beam]'))
          continue;
        if ((each.effect?.getTiming().iterations ?? 1) === Number.POSITIVE_INFINITY)
          seen.moved.add(target.className.toString().slice(0, 40));
      }
    };
    new MutationObserver(look).observe(document, {
      subtree: true,
      childList: true,
      attributes: true,
    });
  });
  await tab.goto(`${SITE}${path}`, { waitUntil: "networkidle", timeout: 180_000 });
  await tab.waitForTimeout(1000);
  const seen = await tab.evaluate(() => {
    const load = (
      window as unknown as {
        __load: { shift: number; most: number; bar: Set<string>; moved: Set<string> };
      }
    ).__load;
    return { shift: load.shift, most: load.most, bar: [...load.bar], moved: [...load.moved] };
  });
  must(
    seen.most <= 1 && seen.shift < 0.01 && seen.bar.length <= 1 && seen.moved.length === 0,
    `${path}, ${who}: at most one mark of waiting at once (${seen.most}), no shift (${seen.shift.toFixed(3)}), the lockup where it stands (${seen.bar.join(", ")}), nothing else moves by itself (${seen.moved.join(", ") || "none"})`,
  );
  await cdp.detach();
}

/**
 * The window never names a model's insides by the machine's word: a part of the model, never
 * a tensor (the rules of use, a text agreed to by its version, are read apart).
 */
async function saysNoTensor(page: Page, what: string): Promise<void> {
  // A record's own hashed text, shown to be checked, is the machine's and is read as it is.
  const text = await page.locator("main").evaluate((main) => {
    const copy = main.cloneNode(true) as HTMLElement;
    for (const each of copy.querySelectorAll("pre, code")) each.remove();
    return copy.textContent ?? "";
  });
  must(!/\btensors?\b/i.test(text), `${what} never says “tensor”`);
}
