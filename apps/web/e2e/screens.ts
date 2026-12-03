// The window's screens that need no model, held to the window's rules and photographed at
// three sizes where `PICTURES` names a folder: the sign-in, the rules and the guide for whoever
// is not signed in, an address that leads nowhere, a report's link that opens nothing,
// agreeing to the rules, the first steps, the guide and Settings in the window, and letting an
// agent in, and signing out to the landing page. Every screen has the lockup in its one bar,
// and moving between the tabs never loads the page anew. Part of `pnpm e2e`: short, and it reads no model.
//
//   node e2e/screens.ts     (from apps/web, with `pnpm dev` running and TEST_SIGN_IN on)

import { randomBytes } from "node:crypto";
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
} from "./window.ts";

const { browser, page } = await aChrome();
try {
  say("Whoever is not signed in: the sign-in, in the window's own frame");
  await page.goto(SITE);
  await page.getByRole("heading", { name: "Work on AI models like a repo.", level: 1 }).waitFor();
  await lockupHolds(page);
  must(
    (await page.getByText("LobotoRoboto", { exact: true }).count()) === 1,
    "the bar names the window once, in the lockup with its mark",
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
  // The change it shows is the window's own history, with a commit's proof.
  must(
    (await page.locator(".landing .moment.commit .proof").getByText("12 tests pass").count()) === 1,
    "beside the north, one change as its history tells it, with its proof line",
  );
  // The landing page beneath the first screen says nothing twice: four close-ups of the real
  // window, each with its caption, then three short parts, the name and the way in.
  must(
    (
      await page.locator(".landing ~ section h2, .landing ~ .settings h2").allInnerTexts()
    ).join() === "Who it is for,Any AI,Yours, and open,Pricing,The name,Prove your next change",
    "beneath the first screen, the landing page's parts, in their order",
  );
  must(
    (await page.locator(".glance figcaption").allInnerTexts())
      .map((each) => each.split("\n")[0])
      .join() ===
      "Nothing changes without your yes.,Tested before and after.,Any change can be undone.,A report your client can open.",
    "four close-ups, each with its caption, in the order a change goes",
  );
  must(
    (await page.getByRole("link", { name: "Open a sample report" }).getAttribute("href")) ===
      "/report/sample",
    "the close-up of a report leads to a sample report",
  );
  // The close-ups are of the real window, sharp on a dense screen, held to their own shape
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
    shots.length === 4 && shots.every((each) => each.alt.length > 40 && each.sized),
    "four close-ups of the window, each with words that say what it shows and its own shape",
  );
  must(
    shots.every((each) => each.edge === "1px"),
    "each close-up has a fine edge, so its white keeps to itself",
  );
  for (const each of shots) {
    const sent = await page.request.get(each.src);
    const size = (await sent.body()).length;
    must(
      size < 150_000 && each.natural >= each.shown,
      `a close-up is sent at ${Math.round(size / 1000)} kB, ${each.natural} pixels wide for ${Math.round(each.shown)} shown`,
    );
  }
  const words = (await page.locator("main").textContent()) ?? "";
  must(
    ["sha256", "LoRA", "MCP server"].every((term) => words.split(term).length - 1 <= 1) &&
      !/tensor/i.test(words),
    "a builder's word stands at most once, and no tensor is named",
  );
  must(
    (await page
      .getByText("Each member fine-tunes on a branch, side by side", { exact: false })
      .count()) === 1,
    "it says once that a team works on a model as on a repo, by branch, pull request and merge",
  );
  must(
    (await page
      .locator(".landing .moment", { hasText: "Shared a change report of commit a1b2c3d." })
      .count()) === 1 && (await page.locator(".landing .moment a").count()) === 0,
    "its sample history ends with the report handed over, as a history tells it, with no link",
  );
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
  const columns = await pricing
    .locator(".tier")
    .evaluateAll((all) => all.map((each) => Math.round(each.getBoundingClientRect().top)));
  must(
    columns.length === 3 && new Set(columns).size === 1,
    `the three tiers stand side by side, their tops level: ${columns.join(", ")}`,
  );
  await picture(page, "landing");

  say("A sample report, opened by anyone from the landing page");
  await page.goto(`${SITE}/report/sample`);
  await page.getByText("A sample report. Yours shows your own model's records.").waitFor();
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
  await picture(page, "rules");
  await page.goto(`${SITE}/guide`);
  await page.getByRole("heading", { name: "Guide", level: 1 }).waitFor();
  for (const section of ["Prove", "Undo", "Work as a team", "Change", "Start"]) {
    must(
      (await page.getByRole("heading", { name: section, level: 2 }).count()) === 1,
      `the guide has its part “${section}”, in the north's order`,
    );
  }
  {
    // A ruled grid, one cell for each part: two columns in a laptop's window, the cells of a
    // row beginning together, each parted from the next by a fine rule and never boxed.
    const cells = await page.locator("main section:not(:has(#which))").evaluateAll((all) =>
      all.map((each) => {
        const box = each.getBoundingClientRect();
        const look = getComputedStyle(each);
        return {
          name: each.querySelector("h2")?.textContent ?? "",
          left: Math.round(box.left),
          top: Math.round(box.top),
          bottom: Math.round(box.bottom),
          ruled: look.borderTopWidth === "1px",
          boxed:
            look.borderBottomWidth !== "0px" ||
            look.boxShadow !== "none" ||
            look.backgroundColor !== "rgba(0, 0, 0, 0)",
        };
      }),
    );
    const at = (name: string) => cells.find((each) => each.name === name);
    must(
      new Set(cells.map((each) => each.left)).size === 2,
      "the guide's parts stand in two columns in a laptop's window",
    );
    must(
      at("Prove")?.top === at("Work as a team")?.top &&
        at("Change")?.top === at("Undo")?.top &&
        at("Change")?.bottom === at("Start")?.bottom,
      "the cells of a row of the guide begin together, and Change ends with Undo and Start beside it",
    );
    must(
      cells.every((each) => each.ruled && !each.boxed),
      "every cell of the guide is parted by a fine rule, with no box, ground or shadow",
    );
  }
  {
    // On the owner's screen, 1,920 wide: thirds, Prove through two rows, and every row ending
    // together; which AI under them on the grid's own edges.
    await page.setViewportSize({ width: 1920, height: 1048 });
    const boxes = await page.locator("main section").evaluateAll((all) =>
      all.map((each) => {
        const box = each.getBoundingClientRect();
        return {
          name: each.querySelector("h2")?.textContent ?? "",
          left: Math.round(box.left),
          right: Math.round(box.right),
          top: Math.round(box.top),
          bottom: Math.round(box.bottom),
        };
      }),
    );
    const at = (name: string) => boxes.find((each) => each.name === name);
    const [prove, team, undo, change, start, which] = [
      "Prove",
      "Work as a team",
      "Undo",
      "Change",
      "Start",
      "Which AI",
    ].map(at);
    must(
      new Set([prove, team, change].map((each) => each?.top)).size === 1 &&
        team?.bottom === change?.bottom &&
        undo?.top === start?.top &&
        new Set([prove, undo, start].map((each) => each?.bottom)).size === 1,
      `at 1,920 the guide's rows end together: Prove ${prove?.top}–${prove?.bottom}, Work as a team and Change to ${team?.bottom}/${change?.bottom}, Undo and Start to ${undo?.bottom}/${start?.bottom}`,
    );
    must(
      which?.left === prove?.left && which?.right === start?.right,
      "which AI shares the grid's edges",
    );
    await page.setViewportSize({ width: 1280, height: 800 });
  }
  must(
    (await page.getByRole("heading", { name: "Which AI", level: 2 }).count()) === 1 &&
      (await page
        .locator("main dl dt")
        .filter({ hasText: /^Robots$/ })
        .count()) === 1,
    "under the grid, parted by a fine rule, which AI it works for, one plain line each",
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
  say("All screens hold.");
} finally {
  await browser.close();
}
