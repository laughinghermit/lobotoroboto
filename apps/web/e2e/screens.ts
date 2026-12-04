// The window's screens that need no model, held to the window's rules and photographed at
// three sizes where `PICTURES` names a folder: the sign-in, the rules and the guide for whoever
// is not signed in, an address that leads nowhere, a report's link that opens nothing,
// agreeing to the rules, the first steps, the guide and Settings in the window, and letting an
// agent in, and signing out to the landing page. Every screen has the lockup in its one bar,
// and moving between the tabs never loads the page anew. Part of `pnpm e2e`: short, and it reads no model.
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
  later,
  lockupHolds,
  must,
  nothingOnTop,
  onlyButtons,
  picture,
  registerClient,
  SITE,
  say,
  signedUp,
  startAuthorization,
  watchSideways,
  whatItSaid,
} from "./window.ts";

const { browser, page } = await aChrome();
const strays = watchSideways(page);
try {
  say("Whoever is not signed in: the sign-in, in the window's own frame");
  await page.goto(SITE);
  await page.getByRole("heading", { name: "Work on AI models like a repo.", level: 1 }).waitFor();
  await saysNoTensor(page, "the landing page");
  await lockupHolds(page);
  must(
    (await page.locator("header.topbar").getByText("LobotoRoboto", { exact: true }).count()) ===
      1 && (await page.getByText("LobotoRoboto", { exact: true }).count()) === 2,
    "the bar names the window once, in the lockup with its mark, and the page's last line again",
  );
  must(
    (await page
      .locator("header.topbar")
      .getByText("Free. Training runs on this computer.", { exact: true })
      .count()) === 1,
    "the bar of a copy on this computer says, once, that it is free and trains here",
  );
  must(
    (await page.locator("header.topbar").getByRole("tab").allInnerTexts()).join() === "Guide",
    "whoever is not signed in has one tab, the guide",
  );
  must(
    (await page.getByText("Any AI LoRA can fine-tune:", { exact: false }).count()) === 1,
    "it names the kinds of model it fine-tunes, once",
  );
  await onlyButtons(page, "the sign-in", ["Sign in with Hugging Face"]);
  must(await nothingOnTop(page), "nothing lies on top of it");
  // The landing page beneath the first screen says nothing twice, in the owner's order: the
  // three steps, the three values, the offer, and the close beside the name.
  must(
    (await page.locator(".landing ~ section h2").allTextContents()).join() ===
      "How a change goes,What you get,Start free. Leave with everything.,Prove your next change.,The name",
    "beneath the first screen, the landing page's parts, in their order",
  );
  must(
    (await page.locator("section.steps h3").allTextContents()).join() ===
      "Say it.,Approve it.,It's committed." &&
      (await page.locator("section.values h3").allTextContents()).join() ===
        "Together like a repo,Change control,Auditability",
    "three steps, then the three values in the owner's order",
  );
  must(
    (await page.getByRole("link", { name: "Open a sample report" }).getAttribute("href")) ===
      "/report/sample",
    "the value of auditability leads to a sample report",
  );
  // The picture is of the real window, sharp on a dense screen, held to their own shape
  // while they load, never opened on top, and light enough to send. Each loads once it comes
  // near the view, as a person scrolls to it.
  for (const each of await page.locator("figure img").all()) {
    await each.scrollIntoViewIfNeeded();
    await each.evaluate((picture) => (picture as HTMLImageElement).decode());
  }
  const shots = await page.locator("figure img").evaluateAll((all) =>
    (all as HTMLImageElement[]).map((each) => ({
      alt: each.alt,
      sized: each.getAttribute("width") !== null && each.getAttribute("height") !== null,
      edge: getComputedStyle(each).borderTopWidth,
      src: each.currentSrc,
      shown: each.getBoundingClientRect().width,
      natural: each.naturalWidth,
    })),
  );
  must(
    shots.length === 1 && shots.every((each) => each.alt.length > 40 && each.sized),
    "one picture of a model's page, with words that say what it shows and its own shape",
  );
  must(
    shots.every((each) => each.edge === "1px"),
    "the picture has a fine edge, so its white keeps to itself",
  );
  for (const each of shots) {
    const sent = await page.request.get(each.src);
    const size = (await sent.body()).length;
    must(
      size < 150_000 && each.natural >= each.shown,
      `the picture is sent at ${Math.round(size / 1000)} kB, ${each.natural} pixels wide for ${Math.round(each.shown)} shown`,
    );
  }
  const words = (await page.locator("main").textContent()) ?? "";
  must(
    ["sha256", "LoRA", "MCP server"].every((term) => words.split(term).length - 1 <= 1) &&
      !/tensor/i.test(words),
    "a builder's word stands at most once, and no tensor is named",
  );
  must(
    (await page.getByText("A repo for your model's weights.", { exact: false }).count()) === 1,
    "it says once what it is: a repo for a model's weights",
  );
  // About 150 words above the pricing: the first screen, the steps and the values.
  const above = await page.evaluate(
    () =>
      [".landing", "section.steps", "section.values"]
        .map((each) => document.querySelector(each)?.textContent ?? "")
        .join(" ")
        .split(/\s+/)
        .filter(Boolean).length,
  );
  must(above <= 175, `the page says it in about 150 words above the pricing (${above})`);
  // The three tiers, side by side: the hosted two coming soon, no button among them, and
  // prices said nowhere else on the page.
  const pricing = page.locator("section.pricing");
  must(
    (await pricing.locator("h3").allInnerTexts()).join() === "Your own copy,Individual,Team" &&
      (await pricing.getByText("Coming soon", { exact: true }).count()) === 2 &&
      (await pricing.getByRole("button").count()) === 0,
    "Pricing shows the three tiers, the hosted two coming soon, with no button",
  );
  must(
    (await pricing
      .getByText(
        "Until then, the hosted service is free. You pay Hugging Face for the GPU you use, by the minute.",
      )
      .count()) === 1,
    "it says the hosted service is free until then, and the GPU is paid to Hugging Face",
  );
  must(
    (await page.getByText(/a month|\$15/).count()) ===
      (await pricing.getByText(/a month/).count()) &&
      (await pricing.getByText(/a month/).count()) === 2,
    "prices stand in Pricing and nowhere else",
  );
  for (const [width, height] of [
    [1920, 1048],
    [1280, 800],
  ] as const) {
    // Three panels side by side, the same height, a fine edge each on the page's own ground,
    // Team's the firm edge; the end
    // in two halves sharing a top line, neither empty; and the page's last line.
    await page.setViewportSize({ width, height });
    await page.waitForTimeout(300);
    const laid = await page.evaluate(() => {
      const box = (each: Element) => each.getBoundingClientRect();
      const panels = [...document.querySelectorAll("section.pricing .tier")].map((each) => {
        const look = getComputedStyle(each);
        return {
          top: box(each).top,
          height: box(each).height,
          edge: look.borderTopWidth,
          ink: look.borderTopColor,
          ground: look.backgroundColor,
          buttons: each.querySelectorAll("button").length,
        };
      });
      const halves = [...document.querySelectorAll(".closing > div")].map((each) => ({
        top: box(each).top,
        words: (each.textContent ?? "").trim().length,
      }));
      return {
        panels,
        page: getComputedStyle(document.body).backgroundColor,
        halves,
        foot: document.querySelectorAll(".foot a").length,
      };
    });
    const [own, one, team] = laid.panels;
    must(
      laid.panels.length === 3 &&
        Math.max(...laid.panels.map((each) => each.top)) -
          Math.min(...laid.panels.map((each) => each.top)) <=
          1 &&
        Math.max(...laid.panels.map((each) => each.height)) -
          Math.min(...laid.panels.map((each) => each.height)) <=
          1 &&
        laid.panels.every(
          (each) => each.edge === "1px" && each.ground === laid.page && each.buttons === 0,
        ) &&
        own?.ink === one?.ink &&
        team?.ink !== one?.ink,
      `at ${width}, the tiers are three panels side by side, the same height (${laid.panels.map((each) => Math.round(each.height)).join("/")}), a fine edge each and Team's the firm one`,
    );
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
    (await page.locator(".proof").getByText("3 tests pass").count()) === 1 &&
      (await page
        .locator("section", { has: page.getByRole("heading", { name: "Tests" }) })
        .locator("li")
        .count()) === 3,
    "it shows the commit's proof line and its three tests",
  );
  await page.getByText("the commit's own hash.", { exact: false }).waitFor();
  must(
    (await page.getByText("Computed in your browser:", { exact: false }).count()) === 1 &&
      (await page.getByText("not the commit's own hash", { exact: false }).count()) === 0,
    "its hash checks in the reader's browser",
  );
  must(
    (await page.locator("main button").count()) === 0 &&
      (await page.locator('meta[name="robots"][content*="noindex"]').count()) === 1,
    "it has no button, and no page to be found",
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
    // by the UI SDK's Separator.
    await page.setViewportSize({ width: 1920, height: 1048 });
    await page.waitForTimeout(300);
    const laid = await page.evaluate(() => {
      const left = (selector: string) =>
        document.querySelector(selector)?.getBoundingClientRect().left ?? 0;
      return {
        title: left("main h1"),
        text: left(".rules-text"),
        links: document.querySelectorAll('nav[aria-labelledby="on-this-page"] a').length,
        parts: document.querySelectorAll(".rules-text section").length,
        rules: document.querySelectorAll('.rules-text [role="separator"]').length,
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
  for (const section of ["Prove", "Undo", "Work as a team", "Change", "Start"]) {
    must(
      (await page.getByRole("heading", { name: section, level: 2 }).count()) === 1,
      `the guide has its part “${section}”, in the north's order`,
    );
  }
  // One ruled grid: at each width every row complete, its cells as tall as each other, lines on
  // every side of every cell, the outer edge as wide as the page's content, and no cell empty.
  for (const [width, height, columns] of [
    [1280, 800, 2],
    [1920, 1048, 3],
  ] as const) {
    await page.setViewportSize({ width, height });
    await page.waitForTimeout(300);
    const grid = await page.evaluate(() => {
      const box = document.querySelector(".guide-grid");
      const head = document.querySelector("main h1")?.getBoundingClientRect();
      const bar = document.querySelector("header.topbar")?.getBoundingClientRect();
      const outer = box?.getBoundingClientRect();
      const look = box ? getComputedStyle(box) : null;
      const cells = [...document.querySelectorAll(".guide-cell")].map((each) => {
        const at = each.getBoundingClientRect();
        const style = getComputedStyle(each);
        return {
          name: each.querySelector("h2")?.textContent ?? "",
          left: Math.round(at.left),
          top: Math.round(at.top),
          height: at.height,
          lines: style.borderRightWidth === "1px" && style.borderBottomWidth === "1px",
          ground: style.backgroundColor !== "rgba(0, 0, 0, 0)" || style.boxShadow !== "none",
          words: (each.textContent ?? "").trim().length,
        };
      });
      return {
        edge: look?.borderTopWidth === "1px" && look?.borderLeftWidth === "1px",
        round: look?.borderTopLeftRadius !== "0px",
        left: Math.round(outer?.left ?? 0),
        right: Math.round(outer?.right ?? 0),
        contentLeft: Math.round(head?.left ?? 0),
        contentRight: Math.round((bar?.right ?? 0) - (head?.left ?? 0)),
        cells,
      };
    });
    const rows = new Map<number, number[]>();
    for (const cell of grid.cells) rows.set(cell.top, [...(rows.get(cell.top) ?? []), cell.height]);
    must(
      new Set(grid.cells.map((each) => each.left)).size === columns &&
        [...rows.values()].every(
          (row) => row.length === columns && Math.max(...row) - Math.min(...row) <= 1,
        ),
      `at ${width}, the guide is ${columns} columns, every row complete and its cells as tall as each other (${[...rows.values()].map((row) => row.map(Math.round).join("/")).join(", ")})`,
    );
    must(
      grid.edge && grid.round && grid.cells.every((each) => each.lines && !each.ground),
      `at ${width}, fine lines on every side of every cell and the outer edge, with no ground`,
    );
    must(
      grid.left === grid.contentLeft && Math.abs(grid.right - grid.contentRight) <= 1,
      `at ${width}, the grid's edge is the page's content width (${grid.left}–${grid.right})`,
    );
    must(
      grid.cells.every((each) => each.words > 40),
      `at ${width}, no cell of the guide is empty`,
    );
  }
  await page.setViewportSize({ width: 1280, height: 800 });
  must(
    (await page.getByRole("heading", { name: "Which AI", level: 2 }).count()) === 1 &&
      (await page
        .locator("main dl dt")
        .filter({ hasText: /^Robots$/ })
        .count()) === 1,
    "the grid's last cell says which AI it works for, one plain line each",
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
  must(
    (await page.locator("header.topbar").getByRole("tab").count()) === 0,
    "before agreeing, the bar holds no tab",
  );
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
  must((await page.getByText("claude mcp add").count()) === 1, "how to add it, once");
  must(
    (await page.getByText(/moving off OpenAI fine-tuning/).count()) === 1,
    "three things to ask, one of them moving off OpenAI fine-tuning",
  );
  await onlyButtons(page, "the first steps");
  await barAndHead(page);
  await picture(page, "empty");

  say("The guide and Settings, in the window: one page, never loaded anew");
  must(
    (await page.locator("header.topbar").getByRole("tab").allInnerTexts()).join() ===
      "Models,Guide,Settings",
    "the bar holds three tabs: Models, Guide and Settings",
  );
  // A mark left on the page's own window survives only where moving swaps the page in place.
  await page.evaluate(() => {
    (window as unknown as { stays: string }).stays = "still here";
  });
  const stays = () =>
    page.evaluate(() => (window as unknown as { stays?: string }).stays === "still here");
  await page.getByRole("tab", { name: "Guide", exact: true }).click();
  await page.getByRole("heading", { name: "Guide", level: 1 }).waitFor();
  await barAndHead(page);
  must(await stays(), "moving to the guide swaps the page in place: nothing is loaded anew");
  must(
    (await page.getByRole("tab", { name: "Guide", exact: true }).getAttribute("aria-selected")) ===
      "true",
    "the guide's tab is the one selected",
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
  await page.getByRole("tab", { name: "Models", exact: true }).click();
  await page.getByRole("heading", { name: "No models yet", level: 1 }).waitFor();
  must(await stays(), "moving to Models swaps the page in place");
  await page.locator("header.topbar a.home").click();
  await page.getByRole("heading", { name: "Connect your agent", level: 1 }).waitFor();
  must(await stays(), "the lockup leads home, in place");
  await page.getByRole("tab", { name: "Settings", exact: true }).click();
  await page.getByRole("heading", { name: "Settings", level: 1 }).waitFor();
  must(await stays(), "moving to Settings swaps the page in place");
  must((await page.title()) === "Settings · LobotoRoboto", "the tab of the browser names the page");
  must(
    (await page.getByRole("heading", { name: "Plan and team", level: 2 }).count()) === 1,
    "Settings says the plan and what a team is",
  );
  await onlyButtons(page, "Settings", ["Sign out", /^Subscribe for /]);
  await barAndHead(page, "Only you can change what is here.");
  must(
    (await page.getByText("Paid plans are coming soon: Individual and Team.").count()) === 1,
    "Settings says the hosted service is free for now, and names the plans coming soon",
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
  await page.getByRole("tab", { name: "Settings", exact: true }).click();
  await page.getByRole("heading", { name: "Settings", level: 1 }).waitFor();
  const before = await page.evaluate(() => performance.timeOrigin);
  await page.getByRole("button", { name: "Sign out", exact: true }).click();
  await page.getByRole("heading", { name: "Work on AI models like a repo.", level: 1 }).waitFor();
  const outTabs = async () =>
    (await page.locator("header.topbar [role=tab]").allInnerTexts()).join() === "Guide" &&
    (await page
      .locator("header.topbar a")
      .evaluateAll((all) => all.map((each) => each.getAttribute("href")).join())) === "/,/guide";
  must(new URL(page.url()).pathname === "/", "signing out brings the address to /");
  must(await outTabs(), "the bar then holds only the guide and the lockup");
  must(
    (await page.evaluate(() => performance.timeOrigin)) === before,
    "signing out does not load the page anew",
  );
  await page.goBack();
  await page.getByRole("heading", { name: "Work on AI models like a repo.", level: 1 }).waitFor();
  must(
    new URL(page.url()).pathname === "/" && (await outTabs()),
    "the browser's back button leads to no signed-in page, and the bar stays as it is",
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
      .locator("main.loading")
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
 * never two marks of waiting at once, nothing shifted, the bar drawn once where it stands,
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
      // A mark of waiting: a progress line, or a part that holds its room.
      const marks = [...document.querySelectorAll('[role="progressbar"], .waiting')].filter(
        (each) => each.getBoundingClientRect().width > 0,
      ).length;
      seen.most = Math.max(seen.most, marks);
      const bar = document.querySelector("header.topbar")?.getBoundingClientRect();
      if (bar) seen.bar.add(`${Math.round(bar.top)}/${Math.round(bar.height)}`);
      for (const each of document.getAnimations()) {
        const target = (each.effect as KeyframeEffect | null)?.target;
        if (!(target instanceof Element) || each.playState !== "running") continue;
        // What may move by itself: the loading screen, and the dots that breathe.
        if (target.closest("main.loading, .breathes, .beat")) continue;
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
    `${path}, ${who}: at most one mark of waiting at once (${seen.most}), no shift (${seen.shift.toFixed(3)}), the bar where it stands (${seen.bar.join(", ")}), nothing else moves by itself (${seen.moved.join(", ") || "none"})`,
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
