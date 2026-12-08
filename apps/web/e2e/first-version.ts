// A check of the thin first version, from end to end, against the three programs running
// on this computer (`pnpm dev`): Convex, the engine and the app.
//
//   node e2e/first-version.ts
//
// signs a made-up person in, in a real Chrome, and shows the first steps. One press
// lets their agent in with one press of "Allow". Then it acts as that
// agent through the door: the door is shut without a token and opens with one, onto exactly
// the tools that the package names. The agent opens a model, waits while it is fetched,
// and asks it something; the window shows the model. Someone else sees none of it. Last,
// whoever is not signed in can read the rules of use. It says what it finds and stops at the
// first thing that is wrong.

import type { Door } from "./window.ts";
import {
  aChrome,
  aToken,
  barAndHead,
  call,
  gotThroughTheDoor,
  LANGUAGE_RECIPE,
  labelsHold,
  letAgentIn,
  MODEL,
  modelRows,
  moment,
  must,
  nothingOnTop,
  onlyButtons,
  onlyTheAbout,
  pressesOf,
  SITE,
  say,
  seesTheModel,
  signedIn,
  theDoor,
  toolNames,
  whatItSaid,
} from "./window.ts";

const PROMPT = "The capital of Tanzania is";

/** Asks the door for its tools, with the given headers: only what the door answers. */
async function rawList(headers: Record<string, string>): Promise<Response> {
  return await fetch(`${SITE}/api/mcp`, {
    method: "POST",
    headers: {
      "content-type": "application/json",
      accept: "application/json, text/event-stream",
      ...headers,
    },
    body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list", params: {} }),
  });
}

const { browser, page } = await aChrome();
const other = await aChrome();
let door: Door | undefined;
let otherDoor: Door | undefined;
try {
  say("A made-up person signs in, in a real Chrome, and meets the first steps");
  await signedIn(page);
  const start = page.getByRole("main");
  await start.getByText(`${SITE}/api/mcp`, { exact: true }).waitFor();
  must(
    (await page
      .getByRole("main")
      .getByText(/^Work on a model like a repo: your agent changes it/)
      .count()) === 1,
    "it says the north in one line: the person's own agent does the work",
  );
  must(
    (await start.getByRole("heading", { level: 2 }).allInnerTexts()).join(" | ") ===
      "Add LobotoRoboto to your agent | Then tell it what your model should do",
    "it gives one next step, then what to ask, and no more",
  );
  await start.getByRole("button", { name: "Details" }).click();
  must(
    ((await start.getByText(/^claude mcp add /).textContent()) ?? "").includes(
      "claude mcp add --transport http lobotoroboto ",
    ) && (await page.getByText(/LOBOTOROBOTO_KEY|lbt_/).count()) === 0,
    "the line that adds LobotoRoboto stands under Details, and no code is in it or anywhere",
  );
  await barAndHead(page);
  await onlyButtons(page, "the first steps", []);

  say("The agent signs in through the browser: one press of 'Allow' in the window");
  let agent = null as Awaited<ReturnType<typeof letAgentIn>> | null;
  must(
    (await pressesOf(async () => {
      agent = await letAgentIn(page, "first-version-check");
    })) === 1,
    "it is one press",
  );
  if (!agent) throw new Error("No agent was let in");
  const code = agent.access;
  must(await nothingOnTop(page), "nothing opened on top of the window");

  say("The door");
  const refused = await rawList({});
  must(refused.status === 401, "is shut without a token");
  const wrong = await rawList({ authorization: `Bearer ${code}x` });
  must(wrong.status === 401, "is shut with a wrong token");
  door = await theDoor(code, "first-version-check");
  const listed = (await door.listTools()).tools.map((tool) => tool.name).sort();
  const named = toolNames().sort();
  must(
    named.length === 17 && listed.join(",") === named.join(","),
    `opens with the token, onto exactly the tools that the package names (${named.length}): ${listed.join(", ")}`,
  );
  const told = door.getInstructions() ?? "";
  must(
    told.includes("Start with `models`") &&
      told.includes("the person reads it in LobotoRoboto's window"),
    "and tells the agent where to start, and that the person reads the work in the window",
  );
  const first = await call(door, "models", {});
  must(
    first.models.length === 0 && first.waiting.length === 0 && /search|examine/.test(first.next),
    "`models` says that there is no model yet, and what to do first",
  );

  say(`The agent looks at ${MODEL}`);
  await gotThroughTheDoor(door);
  say(`The agent asks it: ${PROMPT}`);
  const unasked = await call(door, "examine", { model: MODEL, input: PROMPT });
  must(
    unasked.asked === false && /No recipe is kept for this model/.test(unasked.why ?? ""),
    "with no recipe given and none kept, no example stands in: it asks for one",
  );
  const answered = await call(door, "examine", {
    model: MODEL,
    input: PROMPT,
    recipe: LANGUAGE_RECIPE,
  });
  must(
    answered.asked === true && typeof answered.output === "string",
    "the model is asked by its recipe's show, and its output comes back",
  );
  say(`  it says “${answered.output.trim()}”, by ${answered.by}`);

  say("The person sees it");
  await page.goto(`${SITE}/models`);
  const theirs = page.getByRole("navigation", { name: "Your models" }).getByRole("link");
  await theirs.first().waitFor({ timeout: 60_000 });
  must((await theirs.count()) === 1, "the model is in the window's list of the person's models");
  await seesTheModel(page);
  const fold = page.getByRole("button", { name: /^(Agent )?Asked the model 1 thing\b/ });
  await fold.waitFor();
  await fold.click();
  const shownAnswer = page
    .getByRole("paragraph")
    .filter({ hasText: `Asked ${PROMPT}` })
    .first();
  await shownAnswer.waitFor();
  must(
    // The question in quotation marks, then what the model said in its own.
    (await shownAnswer.locator("q").count()) === 2 &&
      ((await shownAnswer.textContent()) ?? "").includes("It says"),
    "what the model said stands beside it, in its own words, in quotation marks",
  );
  must(
    (await page.getByRole("heading", { level: 1 }).getAttribute("title")) === MODEL &&
      (await moment(page, "Cloned from Hugging Face at ")
        .filter({ hasText: "Every change since is written down from here" })
        .count()) === 1,
    "and its history begins where the chain does: the model as cloned, at its revision on the Hub, saying every change since is written down from there",
  );
  const noCase = await call(door, "case", { model: MODEL });
  must(noCase.case === null, "no case was opened: the agent only asked the model something");
  await barAndHead(page);
  must(
    (await page.getByRole("tablist", { name: "This model" }).count()) === 1 &&
      (await page.getByRole("list", { name: "Commits" }).count()) === 1 &&
      (await onlyTheAbout(page)),
    "one page: the model's head, its tabs and its commits, with nothing beside it but its About while no GPU runs",
  );
  must(
    (await page.getByRole("link", { name: /history as a file/i }).count()) === 0 &&
      (
        await page.request.get(`${SITE}/api/models/${page.url().split("/").pop()}/history`)
      ).status() === 404,
    "nothing in the window gives the sheet as a file, and its old address is gone: the tool `log` is how it is read",
  );
  await onlyButtons(page, "the model's page", []);
  say(`  its first column: ${(await labelsHold(page, "the first version's page")).join(" ")}`);
  must(await nothingOnTop(page), "and nothing opened on top of the window");

  say("Someone else does not");
  await signedIn(other.page);
  otherDoor = await theDoor(await aToken(other.page), "first-version-check-other");
  must(
    ((await call(otherDoor, "models", {})).models ?? []).length === 0,
    "another person's agent sees none of it",
  );
  await other.page.goto(`${SITE}/models`);
  await other.page.getByRole("heading", { name: "No models yet", level: 1 }).waitFor();
  must((await modelRows(other.page).count()) === 0, "and neither does their window");

  await door.close();
  await otherDoor.close();

  say("Whoever is not signed in can read the rules of use");
  const outside = await browser.newContext({ viewport: { width: 1280, height: 800 } });
  const bare = await outside.newPage();
  await bare.goto(`${SITE}/sign-in`);
  const link = bare.getByRole("link", { name: "rules of use" });
  await link.waitFor();
  must(
    await bare
      .getByText("Once signed in, you read the rules of use and agree to them.")
      .isVisible(),
    "the sign-in screen names the rules of use",
  );
  must(
    (await onlyButtons(bare, "the sign-in screen", [/^Sign in with Hugging Face$/])).join() ===
      "Sign in with Hugging Face",
    "its one button is signing in",
  );
  await link.click();
  await bare.getByRole("heading", { name: "Rules of use", level: 1 }).waitFor();
  must(
    await bare.getByRole("heading", { name: "What you may not do" }).isVisible(),
    "the link shows the rules, with the part on what you may not do",
  );
  must(
    (await bare.getByText(/^Version \d{4}-\d{2}-\d{2}(\.\d+)?\.\s*$/).count()) === 1 &&
      (await bare.getByRole("checkbox").count()) === 0,
    "whoever is not signed in reads the rules and their version, with nothing to agree to",
  );
  must(await nothingOnTop(bare), "nothing opens on top of the rules");
  await bare.getByRole("link", { name: "LobotoRoboto, home", exact: true }).click();
  await bare
    .getByRole("heading", { name: /^Your AI model, changed as you asked\./, level: 1 })
    .waitFor();
  must(
    (await bare.getByRole("button", { name: "Sign in with Hugging Face" }).count()) === 2,
    "the way back leads to the landing page, with its way to sign in at its top and its end",
  );
  await outside.close();
  say("All of it holds.");
} catch (error) {
  // What the page said when it failed, into the log, for a run on GitHub's runners.
  await whatItSaid(page, String(error));
  throw error;
} finally {
  await browser.close();
  await other.browser.close();
}
