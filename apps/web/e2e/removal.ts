// A check of removing, from the agent's side and the window's, against the three programs
// running on this computer (`pnpm dev`), with `TEST_SIGN_IN=on` in the local Convex
// deployment.
//
//   node e2e/removal.ts     (from apps/web)
//
// A made-up person's agent gets one model. It asks to remove it: the window shows the
// question as words, with no button, and the person's no keeps the model, as two lines. The
// same is not asked again without the person's own words; with them it is asked, and the
// person's yes, passed on, removes the model. Last, in Settings, the person deletes the
// account: the one question the window still answers. The sign-in screen shows, and the old
// code opens nothing.
//
// Before the removal, posting is asked for on a model nothing was changed in: it is refused in
// words, to the agent, and the window offers no posting.
//
// It needs no model to be read: no GPU and no long wait.

import { DatabaseSync } from "node:sqlite";
import type { Door, Reply } from "./window.ts";
import {
  aChrome,
  aToken,
  call as callTool,
  firstAndLast,
  gotThroughTheDoor,
  MODEL,
  must,
  nothingOnTop,
  onlyButtons,
  passedOn,
  picture,
  press,
  readable,
  SHORT,
  SITE,
  say,
  seesTheModel,
  sheet,
  signedIn,
  theDoor,
  youSaid,
} from "./window.ts";

const ANSWER_HERE =
  "The person answers you here, in this conversation. The window only shows the question.";
const SAID_NO =
  "The person said no to this. Ask again only when they ask for it themselves, and pass on what they wrote as `again`.";

/** The clean-up job's own runs, from the workflow library's local record, since `since`. */
function cleanUpRuns(since: number): { status: string; steps: string[] }[] {
  const world = new DatabaseSync(new URL("../.workflow-data/world.db", import.meta.url), {
    readOnly: true,
  });
  try {
    const runs = world
      .prepare(
        "select run_id, status from runs where workflow_name like '%clean-up//cleanUp' and cast(created_at as integer) >= ? order by created_at",
      )
      .all(since) as { run_id: string; status: string }[];
    return runs.map((run) => ({
      status: run.status,
      steps: (
        world
          .prepare(
            "select event_type, doc from events where run_id = ? and event_type like 'step_%' order by seq",
          )
          .all(run.run_id) as { event_type: string; doc: string }[]
      ).map(
        (each) => `${each.event_type}:${/(cancelJobs|forgetFiles)/.exec(each.doc)?.[1] ?? "?"}`,
      ),
    }));
  } finally {
    world.close();
  }
}

const { browser, page } = await aChrome();
let door: Door | undefined;
try {
  say("A made-up person signs in, and their agent gets a model");
  await signedIn(page);
  const code = await aToken(page);
  const opened = await theDoor(code, "removal-check");
  door = opened;
  const call = (tool: string, input: Record<string, unknown>) => callTool(opened, tool, input);
  await gotThroughTheDoor(door, MODEL);
  await seesTheModel(page);
  const listed = (await call("models", {})).models ?? [];
  must(listed.length === 1 && listed[0].model === MODEL, "the agent sees the model");

  say(
    "The model cannot be posted as it stands: the agent is told why, and the window offers no posting",
  );
  const posting = await call("push", { model: MODEL });
  const why = posting.why ?? posting.refused ?? posting.error;
  say(`  the agent was told: ${JSON.stringify(why ?? posting)}`);
  must(posting.asked !== true && typeof why === "string", "the agent is refused in words");
  must(
    (await page.getByText("Post it to Hugging Face").count()) === 0,
    "the window offers no posting where there is nothing to post",
  );

  say("The agent asks to remove the model, and the window shows the question as words");
  const asked = await call("remove", { model: MODEL });
  must(
    asked.asked === true &&
      typeof asked.request === "string" &&
      !("where" in asked) &&
      asked.next.startsWith(ANSWER_HERE),
    "the question is raised, with no address, and the agent is told that the person answers it here",
  );
  const inPage = sheet(page, "Remove this model?");
  await inPage.waitFor();
  must(
    (await inPage.getByText("Answer it in your agent.", { exact: true }).count()) === 1 &&
      (await page.locator("aside").count()) === 0,
    "it says “Answer it in your agent.”, on the model's page, and nothing stands beside it",
  );
  must(
    (await onlyButtons(page, "the question on the page", [], inPage)).length === 0,
    "and it has no button to answer it",
  );
  must(
    (await inPage.getByText("It cannot be brought back. Your facts stay.").count()) === 1,
    "it says that it cannot be brought back",
  );
  must(await nothingOnTop(page), "and nothing opens on top of the window");
  await firstAndLast(page);
  const waiting = (await call("models", {})).waiting;
  must(
    waiting.some((each: Reply) => each.request === asked.request && each.pass_on === true),
    "the agent finds it again in `models`, to pass the person's answer on",
  );
  must(
    (await call("models", {})).models.length === 1,
    "asking removes nothing: the model is still listed",
  );

  say("The person says no, and the agent passes it on: the model is kept");
  const no = await passedOn(door, asked.request, false, "No, keep it.");
  must(no.answered === "no", "the person's no is passed on");
  await page.getByText("No to removing this model. Nothing changed.", { exact: true }).waitFor();
  must(
    (await youSaid(page, "No, keep it.").count()) === 1,
    "the window says it in two lines: the person's own words, and “No to removing this model. Nothing changed.”",
  );
  await inPage.waitFor({ state: "detached" });
  must((await call("models", {})).models.length === 1, "the model is still listed");
  const again = await call("remove", { model: MODEL });
  must(
    again.refused === SAID_NO,
    "the same question is not put to the person again without their own words",
  );

  say("The person asks for it themselves; the agent passes their words on, and the yes removes it");
  const AGAIN = "Please remove it after all.";
  const second = await call("remove", { model: MODEL, again: AGAIN });
  must(second.asked === true && second.request !== asked.request, "with their words, it is asked");
  const inPlace = sheet(page, "Remove this model?");
  await inPlace.waitFor();
  must(
    (await youSaid(page, AGAIN).count()) === 1 &&
      (await onlyButtons(page, "the question", [], inPlace)).length === 0,
    "the window shows their words as their own line, and the question as words, with no button",
  );
  must((await call("models", {})).models.length === 1, "asking removes nothing: it is listed");
  const yesAt = Date.now() - 2000;
  const yes = await passedOn(door, second.request, true, "Yes, remove it.");
  must(yes.answered === "yes", "the person's yes is passed on");
  await page
    .locator("nav.side a.model", { hasText: SHORT })
    .waitFor({ state: "detached", timeout: 60_000 });
  const gone = (await call("models", {})).models ?? [];
  must(gone.length === 0, "the model is gone from the window's list and from the agent's");
  must(await nothingOnTop(page), "and nothing opened on top of the window");
  await picture(page, "removal-model-gone");

  say("The clean-up job ran after the yes and ended, and a second start did not make a second");
  // A second removal right after: the window's own call after a yes, while the first job
  // still stays for a word that more was left. It is told to the one that runs.
  const second204 = await page.request.post(`${SITE}/api/after-yes`);
  must(second204.status() === 204, `a second start is answered plainly (${second204.status()})`);
  let runs = cleanUpRuns(yesAt);
  for (let waited = 0; waited < 60 && !runs.every((r) => r.status === "completed"); waited++) {
    await new Promise((done) => setTimeout(done, 1000));
    runs = cleanUpRuns(yesAt);
  }
  say(`  the clean-up runs since the yes: ${JSON.stringify(runs)}`);
  must(runs.length >= 1, "a clean-up job was started by the yes");
  must(
    runs.length === 1 && runs[0]?.status === "completed",
    "exactly one runs for the person, and it ended: a second start made no second job",
  );
  must(
    runs[0]?.steps.includes("step_completed:cancelJobs") &&
      runs[0]?.steps.includes("step_completed:forgetFiles") &&
      !runs[0]?.steps.some((step) => step.startsWith("step_failed")),
    "both of its steps completed, with none failed: nothing was left owed",
  );

  say("In Settings the person deletes the account: the one question the window answers");
  await page.goto(`${SITE}/settings`);
  await page.getByRole("heading", { name: "Settings", level: 1 }).waitFor();
  const others = await onlyButtons(page, "settings", [/^Remove$/, /^Sign out$/, /^Delete$/]);
  must(
    [...others].sort().join("|") === "Delete|Remove|Sign out",
    "it has removing an agent, signing out and deleting: what an agent cannot do",
  );
  await press(page.getByRole("button", { name: "Delete", exact: true }));
  await firstAndLast(page, "Only you can change what is here.");
  await picture(page, "settings");
  const account = sheet(page, "Delete your account?");
  await account.waitFor();
  must(await nothingOnTop(page), "the question shows in place, and nothing opens on top");
  await picture(page, "removal-the-account-question");
  const accountButtons = await onlyButtons(
    page,
    "the question of deleting the account",
    [/^Delete it$/, /^Keep it$/],
    account,
  );
  must(
    [...accountButtons].sort().join("|") === "Delete it|Keep it",
    "it is answered here, with two buttons that begin with their verb",
  );
  const alone = (await call("models", {})).waiting.find((each: Reply) => each.pass_on === false);
  must(
    alone !== undefined && alone.pass_on === false,
    "the agent is told that it is the person's alone: `models` lists it, and not to be passed on",
  );
  const tried = await passedOn(door, alone.request, true, "Yes");
  must(tried.answered === "not", `an agent cannot answer it: ${tried.why}`);
  must(
    (await account.count()) === 1 && (await call("models", {})).models.length === 0,
    "and nothing was deleted",
  );

  say("The person says yes: the sign-in screen shows, and the old token is refused");
  await readable(page);
  await press(account.getByRole("button", { name: "Delete it" }));
  await page
    .getByRole("button", { name: "Sign in with Hugging Face" })
    .waitFor({ timeout: 60_000 });
  await picture(page, "removal-last-screen");
  let refused = false;
  try {
    const old = await theDoor(code, "removal-check-old");
    const answer = await callTool(old, "models", {});
    refused = "refused" in answer;
    await old.close();
  } catch {
    refused = true;
  }
  must(refused, "the old token opens nothing");
  say("All of it holds.");
} finally {
  await door?.close().catch(() => {});
  await browser.close();
}
