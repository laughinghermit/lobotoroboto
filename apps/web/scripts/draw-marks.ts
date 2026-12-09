// Draws the mark's images from its one drawing (app/icon.svg), so that none is drawn twice by
// hand: the browser's icons at 32 and 48, transparent outside the square;
// the home screen's at 180, the black mark on a solid white ground with room around it (iOS
// fills what is transparent and rounds the corners itself); and the picture a shared link
// shows, 1200 by 630: the lockup (the mark and the name together, as the window's bar has
// them), the headline, the two other values and the address, in the window's own face, Geist
// Sans, on white. The drawing is read as it is, in its light form (a page in headless Chrome
// asks for the light scheme), and never redrawn here (the mark, a plain sharp square, chosen on 2026-12-07, sharp since 2026-12-08).
//
//   pnpm exec node scripts/draw-marks.ts   (from apps/web; it needs a Chrome, as the browser checks do)
//
// Run it again only when the drawing or the north changes. Its images are committed.

import { readFileSync } from "node:fs";
import { chromium } from "playwright-core";

const app = new URL("../app/", import.meta.url);
const mark = readFileSync(new URL("icon.svg", app), "utf8");
// The window's own face for words, from the package it ships in.
const fonts = new URL("../node_modules/geist/dist/fonts/geist-sans/", import.meta.url).pathname;
const inline = (file: string) =>
  `data:font/ttf;base64,${readFileSync(`${fonts}${file}`).toString("base64")}`;
const face = inline("Geist-Regular.ttf");
const strong = inline("Geist-SemiBold.ttf");

const browser = await chromium.launch({ channel: "chrome", headless: true });
try {
  const page = await browser.newPage();
  const draw = async (
    html: string,
    width: number,
    height: number,
    path: string,
    clear: boolean,
  ) => {
    await page.setViewportSize({ width, height });
    await page.setContent(`<!doctype html><html><body style="margin:0">${html}</body></html>`);
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(150);
    await page.screenshot({ path: new URL(path, app).pathname, omitBackground: clear });
  };
  const sized = (svg: string, size: number) =>
    svg.replace("<svg ", `<svg width="${size}" height="${size}" style="display:block" `);
  // The browser's icons: the drawing, transparent outside its outline.
  await draw(sized(mark, 32), 32, 32, "icon1.png", true);
  await draw(sized(mark, 48), 48, 48, "icon2.png", true);
  // The home screen's: on a solid white ground, the mark with room around it.
  await draw(
    `<div style="background:#fff;width:180px;height:180px;display:grid;place-items:center">${sized(mark, 136)}</div>`,
    180,
    180,
    "apple-icon.png",
    false,
  );
  // A shared link's picture: the lockup, the north and the address, in the window's own face
  // and colours, on its ground.
  const card = `
    <style>
      @font-face { font-family: g; src: url("${face}"); font-weight: 400; }
      @font-face { font-family: g; src: url("${strong}"); font-weight: 600; }
      body { font-family: g, sans-serif; }
    </style>
    <div style="width:1200px;height:630px;background:#fff;box-sizing:border-box;padding:96px;display:flex;flex-direction:column;justify-content:center;gap:44px;color:#171717">
      <div style="display:flex;align-items:center;gap:28px;font-size:60px;line-height:64px;font-weight:600;letter-spacing:-0.02em">${sized(mark, 96)}LobotoRoboto</div>
      <div style="font-size:76px;line-height:80px;font-weight:600;letter-spacing:-0.035em">Work on AI models like a repo.</div>
      <div style="font-size:32px;line-height:44px;color:#4d4d4d">Every change tested, approved and undoable.<br>A record anyone can audit. · lobotoroboto.com</div>
    </div>`;
  await draw(card, 1200, 630, "opengraph-image.png", false);
  await draw(card, 1200, 630, "twitter-image.png", false);
} finally {
  await browser.close();
}
