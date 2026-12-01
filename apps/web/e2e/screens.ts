// The window's screens that need no model, held to the window's rules and photographed at
// three sizes where `PICTURES` names a folder: the sign-in, the rules and the guide for whoever
// is not signed in, an address that leads nowhere, a report's link that opens nothing,
// agreeing to the rules, the first steps, the guide and Settings in the window, and letting an
// agent in. Part of `pnpm e2e`: short, and it reads no model.
//
//   node e2e/screens.ts     (from apps/web, with `pnpm dev` running and TEST_SIGN_IN on)

import { randomBytes } from "node:crypto";
import {
  AGREE_WORDS,
  aChrome,
  agrees,
  firstAndLast,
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
  must(
    (await page.locator("header.first").getByText("LobotoRoboto", { exact: true }).count()) === 1,
    "the first line names the window once, with its mark",
  );
  must(
    (await page.getByText("Free for one model.", { exact: false }).count()) === 1,
    "the status line says, once, that one model is free",
  );
  must(
    (await page.getByText("any model LoRA can fine-tune.", { exact: false }).count()) === 1,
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
  await firstAndLast(page);
  await picture(page, "rules");
  await page.goto(`${SITE}/guide`);
  await page.getByRole("heading", { name: "Guide", level: 1 }).waitFor();
  for (const section of ["Prove", "Undo", "Work as a team", "Change", "Start"]) {
    must(
      (await page.getByRole("heading", { name: section, level: 2 }).count()) === 1,
      `the guide has its part “${section}”, in the north's order`,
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
  await picture(page, "not-found");
  await page.goto(`${SITE}/report/${randomBytes(32).toString("base64url")}`);
  await page.getByRole("heading", { name: "This link opens no report", level: 1 }).waitFor();
  await onlyButtons(page, "a report that opens nothing");
  await picture(page, "report-none");

  say("A person signs up: the rules, and one checkbox and one blue button");
  await signedUp(page);
  must(
    await page.getByRole("button", { name: "Agree and continue", exact: true }).isDisabled(),
    "the button cannot be pressed until the box is ticked",
  );
  must((await page.getByRole("checkbox", { name: AGREE_WORDS }).count()) === 1, "one checkbox");
  await picture(page, "agreeing");
  await agrees(page);

  say("The first steps, said once");
  await page.getByRole("heading", { name: "Your models", level: 1 }).waitFor();
  must((await page.getByText("claude mcp add").count()) === 1, "how to add it, once");
  must(
    (await page.getByText(/moving off OpenAI fine-tuning/).count()) === 1,
    "three things to ask, one of them moving off OpenAI fine-tuning",
  );
  await onlyButtons(page, "the first steps");
  await firstAndLast(page);
  await picture(page, "empty");

  say("The guide and Settings, in the window");
  await page.getByRole("link", { name: "Guide", exact: true }).click();
  await page.getByRole("heading", { name: "Guide", level: 1 }).waitFor();
  await picture(page, "guide");
  await page.getByRole("link", { name: "Settings", exact: true }).click();
  await page.getByRole("heading", { name: "Settings", level: 1 }).waitFor();
  must(
    (await page.getByRole("heading", { name: "Plan and team", level: 2 }).count()) === 1,
    "Settings says the plan and what a team is",
  );
  await onlyButtons(page, "Settings", ["Sign out", /^Subscribe for /]);
  await firstAndLast(page, "Only you can change what is here.");
  await picture(page, "settings");

  say("An agent asks to be let in: the question, in the window's frame");
  const registered = await registerClient("Photo agent");
  const started = await startAuthorization(registered.body.client_id);
  await page.goto(started.location);
  await page.getByRole("heading", { name: "Let this agent work for you?", level: 1 }).waitFor();
  await onlyButtons(page, "letting an agent in", ["Allow", "Do not allow"]);
  await page.waitForTimeout(1200);
  await picture(page, "connect");
  say("All screens hold.");
} finally {
  await browser.close();
}
