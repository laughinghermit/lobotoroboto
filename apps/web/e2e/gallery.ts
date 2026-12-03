// A gallery of the window: every page and state, as made-up people see them, at the owner's
// screen (1,920 by 1,080) and a laptop's (1,280 by 800), each picture the whole page.
//
//   GALLERY=<folder> node e2e/gallery.ts   (from apps/web, with `pnpm dev` running and
//                                           TEST_SIGN_IN on)
//
// Run alone it takes what needs no model, and trains nothing: signed out (the landing page,
// sign-in, the sample report, the rules of use), then a made-up person before and after they
// agree (the rules, Home with no model, which says how to connect an agent, the Models list
// with none, the Guide, Settings, and the page that lets an agent in). The states of a model
// (cloned, a question waiting, work under way, its commits, branches, a merge, a revert, a
// finding kept anyway, each tab, a commit opened and its details) are taken by `shots.ts`,
// which trains the model once and calls `pictured` here: on GitHub's runners, by hand
// (`.github/workflows/pictures.yml`). No picture holds what a model gave to a test that must
// refuse: no test of these people must refuse.

import { mkdirSync } from "node:fs";
import type { Page } from "playwright-core";
import {
  aChrome,
  agrees,
  registerClient,
  SITE,
  say,
  signedUp,
  startAuthorization,
  whatItSaid,
} from "./window.ts";

/** Where the pictures go; none is taken without it. */
export const GALLERY = process.env.GALLERY;
if (GALLERY) mkdirSync(GALLERY, { recursive: true });

/** The two windows: the owner's screen, and a laptop's. */
const SIZES = [
  [1920, 1080],
  [1280, 800],
] as const;

/** With LOOK=1, each picture is taken in dark too: the window follows the computer's setting. */
const SCHEMES = process.env.LOOK === "1" ? (["light", "dark"] as const) : (["light"] as const);

/**
 * The whole page at both sizes, once it has come to rest, as `<name>-<width>.png`, and with
 * LOOK=1 also as `<name>-<width>-dark.png`.
 */
export async function pictured(page: Page, name: string): Promise<void> {
  if (!GALLERY) return;
  const was = page.viewportSize();
  await page.mouse.move(0, 0);
  for (const [width, height] of SIZES) {
    await page.setViewportSize({ width, height });
    for (const scheme of SCHEMES) {
      await page.emulateMedia({ colorScheme: scheme });
      await page.waitForTimeout(700);
      const end = scheme === "dark" ? "-dark" : "";
      await page.screenshot({ path: `${GALLERY}/${name}-${width}${end}.png`, fullPage: true });
    }
    await page.emulateMedia({ colorScheme: "light" });
    // Where a page has a heading, it should start at the bar's lockup: said where it does not.
    const edges = await page.evaluate(() => {
      const lockup = document.querySelector("header.topbar a.home")?.getBoundingClientRect();
      const h1 = document.querySelector("main h1")?.getBoundingClientRect();
      return lockup && h1 ? { lockup: Math.round(lockup.left), h1: Math.round(h1.left) } : null;
    });
    if (edges && Math.abs(edges.lockup - edges.h1) > 1) {
      say(
        `  ! ${name} at ${width}: the heading starts at ${edges.h1}, the lockup at ${edges.lockup}`,
      );
    }
  }
  if (was) await page.setViewportSize(was);
  say(`  pictured ${name}`);
}

/** A page by its address, once its first heading stands. */
async function at(page: Page, path: string): Promise<void> {
  await page.goto(`${SITE}${path}`);
  await page.locator("h1").first().waitFor({ timeout: 60_000 });
  await page.waitForLoadState("networkidle").catch(() => undefined);
}

/** Whoever is not signed in. */
export async function signedOut(page: Page): Promise<void> {
  await at(page, "/");
  await pictured(page, "01-landing");
  await at(page, "/sign-in");
  await pictured(page, "02-sign-in");
  await at(page, "/report/sample");
  await pictured(page, "03-sample-report");
  await at(page, "/rules");
  await pictured(page, "04-rules");
}

/** A made-up person: before they agree, and with nothing yet. */
export async function newPerson(page: Page, name = "Gallery person"): Promise<void> {
  await signedUp(page, name);
  await pictured(page, "05-rules-before-agreeing");
  await agrees(page);
  await page.getByRole("heading", { name: "Connect your agent", level: 1 }).waitFor();
  await pictured(page, "06-home-empty");
  await at(page, "/models");
  await pictured(page, "07-models-empty");
  await at(page, "/guide");
  await pictured(page, "08-guide");
  await at(page, "/settings");
  await pictured(page, "09-settings");
  // The page that lets an agent in, left unanswered: nothing is allowed here.
  const registered = await registerClient("Gallery agent");
  const started = await startAuthorization(registered.body.client_id);
  await page.goto(started.location);
  await page.getByRole("heading", { name: "Let this agent work for you?", level: 1 }).waitFor();
  await pictured(page, "10-connect");
}

if (import.meta.url === `file://${process.argv[1]}`) {
  if (!GALLERY) throw new Error("Set GALLERY to the folder the pictures go to.");
  const { browser, page } = await aChrome();
  try {
    say("Signed out");
    await signedOut(page);
    say("A made-up person, before and after they agree");
    await page.context().clearCookies();
    await newPerson(page);
    say(`Taken into ${GALLERY}`);
  } catch (error) {
    await whatItSaid(page, String(error));
    throw error;
  } finally {
    await browser.close();
  }
}
