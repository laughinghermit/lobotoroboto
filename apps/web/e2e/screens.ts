// The window's screens that need no model, held to the window's rules and photographed at
// three sizes where `PICTURES` names a folder: the sign-in, the rules and the guide for whoever
// is not signed in, an address that leads nowhere, a report's link that opens nothing,
// agreeing to the rules, the first steps, the guide and Settings in the window, and letting an
// agent in. Every screen has the lockup in its one bar, and moving between the tabs never
// loads the page anew. Part of `pnpm e2e`: short, and it reads no model.
//
//   node e2e/screens.ts     (from apps/web, with `pnpm dev` running and TEST_SIGN_IN on)

import { randomBytes } from "node:crypto";
import {
  AGREE_WORDS,
  aChrome,
  agrees,
  barAndHead,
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
  await page.getByRole("heading", { name: "Change control for AI models.", level: 1 }).waitFor();
  await lockupHolds(page);
  must(
    (await page.getByText("LobotoRoboto", { exact: true }).count()) === 1,
    "the bar names the window once, in the lockup with its mark",
  );
  must(
    (await page
      .locator("header.topbar")
      .getByText("Free for one model.", { exact: false })
      .count()) === 1,
    "the bar says, once, that one model is free",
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
  await picture(page, "landing");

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
    const cells = await page.locator("main section").evaluateAll((all) =>
      all.map((each) => {
        const box = each.getBoundingClientRect();
        const look = getComputedStyle(each);
        return {
          name: each.querySelector("h2")?.textContent ?? "",
          left: Math.round(box.left),
          top: Math.round(box.top),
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
      at("Prove")?.top === at("Work as a team")?.top && at("Change")?.top === at("Start")?.top,
      "the cells of a row of the guide begin together",
    );
    must(
      cells.every((each) => each.ruled && !each.boxed),
      "every cell of the guide is parted by a fine rule, with no box, ground or shadow",
    );
  }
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
  await picture(page, "settings");

  say("An agent asks to be let in: the question, in the window's frame");
  const registered = await registerClient("Photo agent");
  const started = await startAuthorization(registered.body.client_id);
  await page.goto(started.location);
  await page.getByRole("heading", { name: "Let this agent work for you?", level: 1 }).waitFor();
  await lockupHolds(page);
  await onlyButtons(page, "letting an agent in", ["Allow", "Do not allow"]);
  await page.waitForTimeout(1200);
  await picture(page, "connect");
  say("All screens hold.");
} finally {
  await browser.close();
}
