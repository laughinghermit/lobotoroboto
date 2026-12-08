// How an agent is let in, held as an agent does it and as a person sees it: OAuth for MCP,
// with the app as its own authorization server. A short check, part of `pnpm e2e`.
//
// With `PICTURES` set to a folder it leaves pictures (1,920 by 1,048) of the connect page,
// of Settings with "Your agents", and of the first steps on a new account.
//
// A made-up person and made-up agents only. Nothing that opens the door is printed.

import { mkdirSync } from "node:fs";
import type { Locator, Page } from "playwright-core";
import {
  AGREE_WORDS,
  aChrome,
  answerInBrowser,
  DOOR,
  exchanged,
  later,
  letAgentIn,
  must,
  nothingOnTop,
  onlyButtons,
  press,
  registerClient,
  renewed,
  SITE,
  say,
  signedUp,
  startAuthorization,
  theDoor,
  toolNames,
  whatItSaid,
} from "./window.ts";

// What the page the connect check watches keeps on its window.
declare global {
  interface Window {
    __seen: { first: boolean | null; at: number | null; armedAt: number | null };
  }
}

const PICTURES = process.env.PICTURES;
if (PICTURES) mkdirSync(PICTURES, { recursive: true });

/** A picture of a page on the owner's own screen, 1,920 by 1,048. */
async function shot(page: Page, name: string, at?: Locator): Promise<void> {
  if (!PICTURES) return;
  const was = page.viewportSize();
  await page.setViewportSize({ width: 1920, height: 1048 });
  await page.waitForTimeout(600);
  if (at) await at.scrollIntoViewIfNeeded();
  await page.screenshot({ path: `${PICTURES}/${name}.png` });
  if (was) await page.setViewportSize(was);
}

/** A call to the door with no more than what is given. */
function rawList(headers: Record<string, string>): Promise<Response> {
  return fetch(DOOR, {
    method: "POST",
    headers: {
      "content-type": "application/json",
      accept: "application/json, text/event-stream",
      ...headers,
    },
    body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list", params: {} }),
  });
}

/** Whether the door takes this token. */
async function opens(token: string): Promise<boolean> {
  return (await rawList({ authorization: `Bearer ${token}` })).status === 200;
}

const began = Date.now();
let holds = 0;
const hold = (holds_: unknown, what: string): void => {
  must(holds_, what);
  holds++;
};

const { browser, page } = await aChrome();
const opened = [];
try {
  say("The door is shut, and says where an agent signs in");
  const bare = await rawList({});
  const challenge = bare.headers.get("www-authenticate") ?? "";
  const metadata = `${SITE}/.well-known/oauth-protected-resource/api/mcp`;
  hold(bare.status === 401, "the door answers 401 to a call with no token");
  hold(
    /^Bearer\b/i.test(challenge) && challenge.includes(`resource_metadata="${metadata}"`),
    "its WWW-Authenticate names the metadata of the door",
  );
  hold(
    (await rawList({ authorization: "Bearer lbt_oldcodeoldcodeoldcodeoldcodeoldcode" })).status ===
      401,
    "an old pasted code (lbt_) opens nothing",
  );

  say("The two metadata documents");
  const resource = await (await fetch(metadata)).json();
  const resourceAtRoot = await (await fetch(`${SITE}/.well-known/oauth-protected-resource`)).json();
  hold(
    resource.resource === DOOR &&
      resource.authorization_servers?.length === 1 &&
      resource.authorization_servers[0] === SITE,
    `the door's document says the resource is ${DOOR} and its one authorization server is ${SITE}`,
  );
  hold(
    resourceAtRoot.resource === DOOR && resourceAtRoot.authorization_servers?.[0] === SITE,
    "the same document at the root address says the same",
  );
  const server = await (await fetch(`${SITE}/.well-known/oauth-authorization-server`)).json();
  hold(
    server.issuer === SITE &&
      server.authorization_endpoint === `${SITE}/oauth/authorize` &&
      server.token_endpoint === `${SITE}/oauth/token` &&
      server.registration_endpoint === `${SITE}/oauth/register` &&
      server.revocation_endpoint === `${SITE}/oauth/revoke`,
    "the server's document names the issuer and its four addresses",
  );
  hold(
    server.code_challenge_methods_supported?.join() === "S256" &&
      server.response_types_supported?.join() === "code" &&
      server.token_endpoint_auth_methods_supported?.join() === "none" &&
      server.grant_types_supported?.includes("authorization_code") &&
      server.grant_types_supported?.includes("refresh_token") &&
      server.scopes_supported?.join() === "work",
    "it takes only S256, the code response, no client secret, one scope (work), and both grants",
  );
  hold(
    server.client_id_metadata_document_supported === true &&
      server.authorization_response_iss_parameter_supported === true,
    "it says that it takes a client's own document and returns the issuer",
  );

  say("A made-up person signs in, and reads the rules of use before anything else");
  await signedUp(page);
  const box = page.getByRole("checkbox", { name: AGREE_WORDS });
  const agreeing = page.getByRole("button", { name: "Agree and continue", exact: true });
  hold(
    (await page.getByRole("heading", { name: "Rules of use", level: 1 }).count()) === 1 &&
      (await page.getByRole("heading", { name: "What LobotoRoboto does not promise" }).count()) ===
        1 &&
      (await page.getByRole("heading", { name: "Connect your agent" }).count()) === 0 &&
      (await page.getByRole("link", { name: "Settings" }).count()) === 0 &&
      // The rules' own contents ("On this page") is the one way through them: no other.
      (await page.getByRole("navigation").count()) ===
        (await page.getByRole("navigation", { name: "On this page" }).count()) &&
      (await page.getByRole("tablist", { name: "Pages" }).count()) === 0,
    "before agreeing, the window shows the rules and nothing else: no list of models, no Settings",
  );
  hold(
    (await box.count()) === 1 &&
      (await box.getAttribute("aria-checked")) === "false" &&
      (await agreeing.isDisabled()) &&
      (await onlyButtons(page, "the rules to agree to", ["Agree and continue", "Sign out"]))
        .length === 2,
    "one checkbox, unticked, the button to agree, which cannot be pressed until the box is ticked, and the way out",
  );
  hold(await nothingOnTop(page), "nothing opens on top of the window");
  await shot(page, "0-agree-unticked", agreeing);

  say("An agent asks to be let in before the person has agreed: the rules come first");
  const early = await registerClient("Early agent");
  const earlyStart = await startAuthorization(early.body.client_id);
  const earlyTab = await page.context().newPage();
  await earlyTab.goto(earlyStart.location);
  await earlyTab.getByRole("heading", { name: "Rules of use", level: 1 }).waitFor();
  hold(
    (await earlyTab.getByText("Let this agent work for you?").count()) === 0 &&
      (await earlyTab.getByRole("button", { name: "Allow", exact: true }).count()) === 0,
    "the page that lets an agent in shows the rules to agree to, and no question of letting it in",
  );
  await earlyTab.close();

  say("The person ticks the box, and agrees");
  await press(box);
  hold(
    (await box.getAttribute("aria-checked")) === "true" && !(await agreeing.isDisabled()),
    "once the box is ticked, the button can be pressed",
  );
  await shot(page, "0-agree-ticked", agreeing);
  await press(agreeing);
  await page.getByRole("heading", { name: "Connect your agent", level: 1 }).waitFor();
  hold(
    (await page.getByRole("checkbox").count()) === 0,
    "after agreeing the window is as before: their models, and no rules in the way",
  );

  say("The rules of use, readable by anyone, say when the person agreed");
  await page.goto(`${SITE}/rules`);
  await page.getByText(/You agreed to this version on /).waitFor();
  hold(
    (await page.getByText(/^Version \d{4}-\d{2}-\d{2}\./).count()) === 1 &&
      (await page.getByText("A draft. Not yet approved.").count()) === 0,
    "the page of the rules says their version and when the person agreed, and is no draft",
  );
  await shot(page, "0-rules");
  await page.goto(SITE);

  say("The person has no agent yet");
  const steps = page.getByRole("main");
  await steps.getByText(`${SITE}/api/mcp`, { exact: true }).waitFor();
  await steps.getByRole("button", { name: "Details" }).click();
  hold(
    (await steps.getByText("Add LobotoRoboto to Claude Code, in a terminal:").count()) === 1 &&
      (await steps.getByText("Then run /mcp, choose lobotoroboto, and sign in.").count()) === 1 &&
      (await steps.getByText(/^claude mcp add --transport http lobotoroboto /).count()) === 1,
    "the first steps: the address in plain words, and under Details the one line for Claude Code, then /mcp",
  );
  hold(
    (await page.getByText(/LOBOTOROBOTO_KEY|lbt_/).count()) === 0 &&
      (await onlyButtons(page, "the first steps", [])).length === 0,
    "no code and no copy button stand in them",
  );
  await shot(page, "3-first-steps");

  say("An agent registers, and asks to be let in");
  const registered = await registerClient("Test agent");
  hold(
    registered.status === 201 &&
      /^lrk_/.test(registered.body.client_id ?? "") &&
      registered.body.token_endpoint_auth_method === "none" &&
      registered.body.client_secret === undefined,
    "it is registered as a public client: an id, and no secret",
  );
  const first = await startAuthorization(registered.body.client_id);
  hold(
    first.status === 302 && /^http:\/\/localhost:3000\/connect\/[^/?#]+$/.test(first.location),
    "the authorization sends the browser to the window's connect page",
  );

  say("The person reads the page, and the one button that lets the agent in is held back");
  const context = page.context();
  context.route(
    (url) => url.hostname === "127.0.0.1" && url.port === String(first.port),
    (route) => route.fulfill({ status: 200, body: "the agent's address" }),
  );
  const tab = await context.newPage();
  // The first look at the page is not timed with the compiling of it.
  await tab.goto(`${SITE}/connect/aaaaaaaaaaaaaaaa`);
  await tab.getByText(/run out/).waitFor();
  await tab.addInitScript(() => {
    window.__seen = { first: null, at: null, armedAt: null };
    const look = () => {
      const button = [...document.querySelectorAll("button")].find(
        (each) => each.textContent?.trim() === "Allow",
      );
      if (!button) return;
      // Disabled and still reachable (the UI SDK's focusableWhenDisabled): `aria-disabled`.
      const off = button.disabled || button.getAttribute("aria-disabled") === "true";
      if (window.__seen.first === null) {
        window.__seen.first = off;
        window.__seen.at = performance.now();
      }
      if (!off && window.__seen.armedAt === null) {
        window.__seen.armedAt = performance.now();
      }
    };
    new MutationObserver(look).observe(document, {
      subtree: true,
      childList: true,
      attributes: true,
    });
    setInterval(look, 25);
  });
  await tab.bringToFront();
  await tab.goto(first.location);
  const allow = tab.getByRole("button", { name: "Allow", exact: true });
  await allow.waitFor();
  const text = await tab.locator("main").innerText();
  const words = text.split(/\s+/).filter(Boolean).length;
  say(`  the connect page holds ${words} words`);
  hold(
    (await tab.locator("main q", { hasText: "Test agent" }).count()) === 1,
    "the page names the agent, in quotation marks (a q element)",
  );
  hold(
    /asks to work on your models: to look at them, to plan changes, and to pass on your yes when you write that you approve/.test(
      text.replace(/\s+/g, " "),
    ),
    "it says what the agent gets: to look at the models, plan changes and pass on the person's yes",
  );
  hold(
    text.includes("It answers on this computer.") &&
      text.includes("You can remove it in Settings at any time."),
    "it says that the agent answers on this computer (a loopback address), and that Settings removes it",
  );
  hold(
    (await tab.getByRole("button", { name: "Do not allow", exact: true }).isEnabled()) &&
      (await onlyButtons(tab, "the connect page", [/^Allow$/, /^Do not allow$/])).length === 2,
    "two buttons, and 'Do not allow' waits for nothing",
  );
  hold(await nothingOnTop(tab), "nothing opens on top of the page");
  const seen = await tab.evaluate(() => window.__seen);
  hold(seen.first === true, "'Allow' is disabled when it first appears");
  // The pointer is not yet on it: a press now is of no use.
  const wait = 600;
  await tab.waitForFunction(
    () =>
      [...document.querySelectorAll("button")].some(
        (b) =>
          b.textContent === "Allow" && !b.disabled && b.getAttribute("aria-disabled") !== "true",
      ),
    null,
    { timeout: 5000 },
  );
  const after = await tab.evaluate(() => window.__seen);
  if (after.armedAt === null || after.at === null) throw new Error("The button was never armed");
  hold(
    after.armedAt >= wait && after.armedAt - after.at < 5000,
    `and enabled only after the wait: armed ${Math.round(after.armedAt)} ms after the page began (the wait is ${wait} ms), ${Math.round(after.armedAt - after.at)} ms after the button first showed`,
  );
  await shot(tab, "1-connect");
  await tab.close();
  await context.unroute((url) => url.hostname === "127.0.0.1" && url.port === String(first.port));

  say("The person does not allow it");
  const refusedStart = await startAuthorization(registered.body.client_id);
  const denied = await answerInBrowser(page, refusedStart, false);
  hold(
    denied.searchParams.get("error") === "access_denied" &&
      !denied.searchParams.has("code") &&
      denied.searchParams.get("state") === refusedStart.state,
    "the browser goes back with an error (access_denied), its state, and no code",
  );
  await page.goto(`${SITE}/settings`);
  await page.getByRole("heading", { name: "Settings", level: 1 }).waitFor();
  await page
    .getByText("None yet. Home says how to connect your agent.")
    .waitFor({ timeout: 15_000 });
  hold(
    (await page.getByText("None yet. Home says how to connect your agent.").count()) === 1,
    "after a no, Settings still says that no agent was let in",
  );

  say("The person allows it, and the agent comes away with its tokens");
  const let1 = await letAgentIn(page, "Test agent");
  opened.push(let1);
  hold(true, "an agent is let in the real way: one press of 'Allow'");
  hold(
    (await exchanged(let1.started, let1.code)).status === 400,
    "the same code used twice is refused (400)",
  );
  hold(
    !(await opens(let1.access)) && (await renewed(let1.client, let1.refresh)).status === 400,
    "and that shuts the agent out: its access token and its refresh token open nothing",
  );

  say("A call to the door with the token works");
  const second = await letAgentIn(page, "Test agent");
  opened.push(second);
  hold(await opens(second.access), "the door takes the access token (200)");
  const door = await theDoor(second.access, "sign-in-check");
  const listed = (await door.listTools()).tools.map((tool) => tool.name).sort();
  hold(
    listed.join(",") === toolNames().sort().join(","),
    `it opens onto exactly the tools that the package names (${listed.length})`,
  );
  const reading = await door.callTool({ name: "models", arguments: {} });
  hold(reading.isError !== true, "and a tool answers");
  await door.close();
  hold(
    (await rawList({ authorization: `Bearer ${second.refresh}` })).status === 401,
    "the refresh token is not an access token: it opens nothing at the door",
  );

  say("Settings says who was let in, and removes the agent");
  await page.goto(`${SITE}/settings`);
  await page.getByRole("heading", { name: "Settings", level: 1 }).waitFor();
  const your = page.locator("section", {
    has: page.getByRole("heading", { name: "Your agents", level: 2 }),
  });
  const row = your.getByRole("listitem").filter({ hasText: "Test agent" });
  await row.first().waitFor();
  hold(
    (await row.count()) === 1 && /let in /.test(await row.first().innerText()),
    "'Your agents' has one row for the agent that stayed let in, and when it was let in",
  );
  await shot(page, "2-settings");
  await press(row.getByRole("button", { name: "Remove “Test agent”", exact: true }));
  await row.waitFor({ state: "detached", timeout: 30_000 });
  hold(
    (await your.getByText("None yet.").count()) === 1,
    "after 'Remove' the row is gone and the section says none yet",
  );
  hold(!(await opens(second.access)), "after Remove the same access token is refused (401)");
  hold(
    (await renewed(second.client, second.refresh)).status === 400,
    "and the same refresh token is refused too",
  );

  say("A renewal gives a new pair, and the old refresh token shuts the agent out later");
  const third = await letAgentIn(page, "Test agent");
  opened.push(third);
  const renewal = await renewed(third.client, third.refresh);
  hold(
    renewal.status === 200 &&
      renewal.body.access_token !== third.access &&
      renewal.body.refresh_token !== third.refresh,
    "a renewal gives a new access token and a new refresh token",
  );
  hold(
    (await opens(renewal.body.access_token)) && !(await opens(third.access)),
    "the new access token opens the door, and the old one no longer does",
  );
  say("  waiting eleven seconds, longer than the ten that an old token is forgiven");
  await later(11);
  const again = await renewed(third.client, third.refresh);
  hold(
    again.status === 400,
    "the old refresh token, shown again after more than ten seconds, is refused",
  );
  hold(
    !(await opens(renewal.body.access_token)) &&
      (await renewed(third.client, renewal.body.refresh_token)).status === 400,
    "and the agent is shut out: even the newest pair opens nothing",
  );

  hold(await nothingOnTop(page), "nothing opened on top of the window");
  say(
    `All of it holds: ${holds} holds in ${Math.round((Date.now() - began) / 1000)} s, ${opened.length} agents let in.`,
  );
} catch (error) {
  // What the page said when it failed, into the log, for a run on GitHub's runners.
  await whatItSaid(page, String(error));
  throw error;
} finally {
  await browser.close();
}
