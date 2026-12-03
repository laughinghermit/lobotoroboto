// Draws the mark's images from its one drawing (app/icon.svg), so that none is drawn twice by
// hand: the browser's icons at 32 and 48, transparent outside the face's rounded outline; the
// home screen's at 180, on white, the face to its edge (iOS fills what is transparent and
// rounds the corners itself); and the picture a shared link shows, 1200 by 630: the lockup
// (the mark and the name together, as the window's bar has them), the headline, the two other values and the
// address, in the window's own face, Geist Sans. The mark is never redrawn
// (memory: the final drawing of 2026-11-29); every image is cropped to its own outline.
//
//   node scripts/draw-marks.ts      (from apps/web; it needs a Chrome, as the browser checks do)
//
// Run it again only when the drawing or the north changes. Its images are committed.

import { readFileSync } from "node:fs";
import { chromium } from "playwright-core";

const app = new URL("../app/", import.meta.url);
const small = readFileSync(new URL("icon.svg", app), "utf8");
// The large drawing: the same face with the finer lines the window draws above 32 px.
const large = small
  .replace('x="60" y="60" width="392" height="392"', 'x="56" y="56" width="400" height="400"')
  .replace('stroke-width="52"', 'stroke-width="44"')
  .replaceAll('r="38"', 'r="34"')
  .replace('stroke-width="42"', 'stroke-width="36"');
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
  // The browser's icons: the small drawing, transparent outside its outline.
  await draw(sized(small, 32), 32, 32, "icon1.png", true);
  await draw(sized(small, 48), 48, 48, "icon2.png", true);
  // The home screen's: on white, the face to the edge.
  await draw(
    `<div style="background:#fff;width:180px;height:180px">${sized(large, 180)}</div>`,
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
    <div style="width:1200px;height:630px;background:#fff;box-sizing:border-box;padding:96px;display:flex;flex-direction:column;justify-content:center;gap:44px;color:#0f1524">
      <div style="display:flex;align-items:center;gap:28px;font-size:60px;line-height:64px;font-weight:600;letter-spacing:-0.02em">${sized(small, 96)}LobotoRoboto</div>
      <div style="font-size:76px;line-height:80px;font-weight:600;letter-spacing:-0.035em">Work on AI models like a repo.</div>
      <div style="font-size:32px;line-height:44px;color:#454c5e">Every change tested, approved and undoable.<br>A record anyone can audit. · lobotoroboto.com</div>
    </div>`;
  await draw(card, 1200, 630, "opengraph-image.png", false);
  await draw(card, 1200, 630, "twitter-image.png", false);
} finally {
  await browser.close();
}
