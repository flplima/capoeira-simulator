#!/usr/bin/env node
// Fast headless browser smoke test against the built production bundle (`dist/`):
// verifies 0 console/page errors, live MuJoCo WASM simulation, 1-player + Jogo AI mode toggle,
// keyboard Escape, and non-overlapping desktop + mobile (portrait & landscape) layouts.
//
//   npm run build && npm run check:browser

import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { chromium } from "playwright-core";

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..");
const PORT = Number(process.env.SMOKE_PORT) || 4173;
const URL_BASE = `http://127.0.0.1:${PORT}/`;

function findChrome() {
  const candidates = [
    process.env.CHROME_PATH,
    "/usr/bin/google-chrome",
    "/usr/bin/google-chrome-stable",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  ].filter(Boolean);
  return candidates.find((p) => fs.existsSync(p));
}

async function waitForServer(url, timeoutMs = 15_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(url, { signal: AbortSignal.timeout(1000) });
      if (res.ok) return;
    } catch {
      // Server still starting.
    }
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error(`Timed out waiting for preview server at ${url}`);
}

async function assertCleanMoveButtons(page, label, { minWidth, minHeight }) {
  const buttons = await page.locator(".moves button").evaluateAll((els) =>
    els.map((el) => {
      const r = el.getBoundingClientRect();
      return {
        text: el.textContent?.trim() ?? "",
        left: r.left,
        top: r.top,
        right: r.right,
        bottom: r.bottom,
        width: r.width,
        height: r.height,
        scrollWidth: el.scrollWidth,
        clientWidth: el.clientWidth,
      };
    }),
  );
  assert.equal(buttons.length, 9, `${label}: expected 9 move buttons, got ${buttons.length}`);
  for (const b of buttons) {
    assert.ok(b.width >= minWidth, `${label}: "${b.text}" width ${b.width.toFixed(1)} < ${minWidth}`);
    assert.ok(b.height >= minHeight, `${label}: "${b.text}" height ${b.height.toFixed(1)} < ${minHeight}`);
    assert.ok(
      b.scrollWidth <= b.clientWidth + 2,
      `${label}: "${b.text}" text overflows (${b.scrollWidth} > ${b.clientWidth})`,
    );
  }
  for (let i = 0; i < buttons.length; i++) {
    for (let j = i + 1; j < buttons.length; j++) {
      const a = buttons[i];
      const b = buttons[j];
      const overlapX = Math.min(a.right, b.right) - Math.max(a.left, b.left);
      const overlapY = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
      assert.ok(
        overlapX <= 1 || overlapY <= 1,
        `${label}: "${a.text}" overlaps "${b.text}" (${overlapX.toFixed(1)}x${overlapY.toFixed(1)}px)`,
      );
    }
  }
}

async function main() {
  assert.ok(fs.existsSync(path.join(ROOT, "dist/index.html")), "dist/index.html missing — run `npm run build` first");

  const viteBin = path.join(ROOT, "node_modules/vite/bin/vite.js");
  const preview = spawn(process.execPath, [viteBin, "preview", "--port", String(PORT), "--strictPort", "--host", "127.0.0.1"], {
    cwd: ROOT,
    stdio: "ignore",
  });
  let browser;
  const errors = [];

  try {
    await waitForServer(URL_BASE);
    const executablePath = findChrome();
    browser = await chromium.launch({
      headless: true,
      ...(executablePath ? { executablePath } : {}),
      args: [
        "--use-gl=angle",
        "--use-angle=swiftshader",
        "--enable-webgl",
        "--ignore-gpu-blocklist",
        "--no-sandbox",
        "--disable-dev-shm-usage",
      ],
    });

    // 1. Desktop (1280x768): live simulation, Jogo AI switcher, Escape, and 1-player layout.
    const t0 = Date.now();
    const logStep = (msg) => console.log(`[+${((Date.now() - t0) / 1000).toFixed(1)}s] ${msg}`);
    const desktop = await browser.newContext({ viewport: { width: 1280, height: 768 } });
    const page = await desktop.newPage();
    page.on("pageerror", (e) => errors.push(`pageerror: ${e.message}`));
    page.on("console", (msg) => {
      if (msg.type() === "error") errors.push(`console.error: ${msg.text()}`);
    });

    await page.goto(URL_BASE, { waitUntil: "domcontentloaded" });
    const soloBtn = page.getByRole("button", { name: "1 player" });
    await soloBtn.waitFor({ state: "visible", timeout: 25_000 });
    await page.waitForFunction(
      () => {
        const btn = [...document.querySelectorAll("button")].find((b) => b.textContent?.trim() === "1 player");
        return !!btn && !btn.disabled;
      },
      null,
      { timeout: 25_000 },
    );
    logStep("desktop MuJoCo ready");
    assert.equal(await page.locator(".notice").count(), 0, "loading/error notice should clear once MuJoCo loads");
    const canvasBox = await page.locator("canvas").boundingBox();
    assert.ok(canvasBox && canvasBox.width > 200 && canvasBox.height > 200, "3D canvas did not render");

    // Verify live toque-synced beat pulse updates brand .mark and toque rhythm strip without waiting long.
    const markBeat = await page.locator(".mark").evaluate((el) => getComputedStyle(el).getPropertyValue("--beat").trim());
    assert.ok(markBeat !== "", "brand .mark should receive --beat pulse property");
    const stripNotes = await page.locator(".toque-strip .stroke-pill").count();
    assert.equal(stripNotes, 5, "default São Bento Pequeno toque strip should show 4 strokes + pausa");
    const stripBox = await page.locator(".toque-strip").boundingBox();
    const actionsBox = await page.locator(".stage-actions").boundingBox();
    assert.ok(stripBox && actionsBox && stripBox.x + stripBox.width <= actionsBox.x + 1, "toque strip overlaps stage actions");

    // Pause simulation after verifying live physics started so SwiftShader WebGL stays fast during UI assertions.
    await page.getByRole("button", { name: "Pause" }).click();

    // Verify 0.5x slow-motion toggle (H key and button).
    const slowBtn = page.getByRole("button", { name: "0.5× slow motion" });
    assert.equal(await slowBtn.getAttribute("aria-pressed"), "false");
    await page.keyboard.press("h");
    assert.equal(await slowBtn.getAttribute("aria-pressed"), "true");
    await slowBtn.click();
    assert.equal(await slowBtn.getAttribute("aria-pressed"), "false");

    // Verify accessible ? keyboard shortcuts dialog (opens with ?, Escape closes dialog without closing Info).
    await page.keyboard.press("?");
    const shortcutsDialog = page.getByRole("dialog", { name: "Keyboard shortcuts" });
    await shortcutsDialog.waitFor({ state: "visible" });
    await page.keyboard.press("Escape");
    await shortcutsDialog.waitFor({ state: "hidden" });
    assert.equal(await page.locator(".app.info-closed").count(), 0, "Escape on shortcuts dialog should keep info panel open");
    await page.getByRole("button", { name: "Keyboard shortcuts" }).click();
    await shortcutsDialog.waitFor({ state: "visible" });
    await page.getByRole("button", { name: "Close keyboard shortcuts" }).click();
    await shortcutsDialog.waitFor({ state: "hidden" });

    // Verify Jogo AI switcher syncs ?players= (Early AI is default).
    await page.getByRole("button", { name: "Trained" }).click();
    assert.equal(await page.evaluate(() => location.search), "?players=learned");
    await page.getByRole("button", { name: "Scripted" }).click();
    assert.equal(await page.evaluate(() => location.search), "?players=scripted");
    await page.getByRole("button", { name: "Early AI" }).click();
    assert.equal(await page.evaluate(() => location.search), "");

    // Verify camera angle switcher + C shortcut and guides toggle + G shortcut sync to URL.
    const camGroup = page.getByRole("group", { name: "Camera angle" });
    await camGroup.getByRole("button", { name: "Side" }).click();
    assert.equal(await camGroup.getByRole("button", { name: "Side" }).getAttribute("aria-pressed"), "true");
    assert.equal(await page.evaluate(() => location.search), "?cam=side");
    await page.keyboard.press("c");
    assert.equal(await camGroup.getByRole("button", { name: "Top" }).getAttribute("aria-pressed"), "true");
    await page.keyboard.press("c");
    assert.equal(await camGroup.getByRole("button", { name: "3/4" }).getAttribute("aria-pressed"), "true");

    const guidesBtn = page.getByRole("button", { name: "Guides" });
    assert.equal(await guidesBtn.getAttribute("aria-pressed"), "true");
    await page.keyboard.press("g");
    assert.equal(await guidesBtn.getAttribute("aria-pressed"), "false");
    assert.equal(await page.evaluate(() => location.search), "?guides=0");
    await guidesBtn.click();
    assert.equal(await guidesBtn.getAttribute("aria-pressed"), "true");
    assert.equal(await page.evaluate(() => location.search), "");

    // Verify Escape closes the Info panel.
    await page.keyboard.press("Escape");
    assert.equal(await page.locator(".app.info-closed").count(), 1, "Escape should close the info panel");

    // Verify 1-player mode desktop move buttons, Orbit + Shove controls, & clicking a move updates the info topic.
    await soloBtn.click();
    await page.locator(".moves button").first().waitFor({ state: "visible" });
    await assertCleanMoveButtons(page, "desktop-1280x768", { minWidth: 65, minHeight: 30 });
    const orbitBtn = page.getByRole("button", { name: "Orbit" });
    assert.equal(await orbitBtn.getAttribute("aria-pressed"), "false");
    await orbitBtn.click();
    assert.equal(await orbitBtn.getAttribute("aria-pressed"), "true");
    await orbitBtn.click();
    assert.equal(await orbitBtn.getAttribute("aria-pressed"), "false");
    await page.getByRole("button", { name: "Play", exact: true }).click();
    await page.getByRole("button", { name: "Shove" }).click();
    await page.getByRole("button", { name: "Bênção" }).click();
    await page.getByRole("button", { name: "Pause", exact: true }).click();
    await page.getByRole("button", { name: "Open the info panel" }).click();
    assert.equal(await page.locator(".info h1").textContent(), "Bênção");
    logStep("desktop assertions passed");
    await desktop.close();

    // 2. Mobile portrait (390x844) + landscape (844x390): Info starts closed, 3x3 moves grid has no overlap.
    const mobile = await browser.newContext({ viewport: { width: 390, height: 844 } });
    const mpage = await mobile.newPage();
    mpage.on("pageerror", (e) => errors.push(`mobile pageerror: ${e.message}`));
    mpage.on("console", (msg) => {
      if (msg.type() === "error") errors.push(`mobile console.error: ${msg.text()}`);
    });
    await mpage.goto(URL_BASE, { waitUntil: "domcontentloaded" });
    await mpage.waitForFunction(
      () => {
        const btn = [...document.querySelectorAll("button")].find((b) => b.textContent?.trim() === "1 player");
        return !!btn && !btn.disabled;
      },
      null,
      { timeout: 25_000 },
    );
    await mpage.getByRole("button", { name: "Pause" }).click();
    logStep("mobile MuJoCo ready");
    assert.equal(await mpage.locator(".app.info-closed").count(), 1, "mobile should open with info panel closed");
    await mpage.getByRole("button", { name: "1 player" }).click();
    await mpage.locator(".moves button").first().waitFor({ state: "visible" });
    await assertCleanMoveButtons(mpage, "mobile-390x844", { minWidth: 85, minHeight: 44 });
    const mobCtrlBox = await mpage.locator(".stage-controls").boundingBox();
    const mobStageBox = await mpage.locator(".stage").boundingBox();
    const mobStripBox = await mpage.locator(".toque-strip").boundingBox();
    const mobActionsBox = await mpage.locator(".stage-actions").boundingBox();
    const stripOverlapsActions =
      mobStripBox &&
      mobActionsBox &&
      Math.min(mobStripBox.x + mobStripBox.width, mobActionsBox.x + mobActionsBox.width) > Math.max(mobStripBox.x, mobActionsBox.x) + 1 &&
      Math.min(mobStripBox.y + mobStripBox.height, mobActionsBox.y + mobActionsBox.height) > Math.max(mobStripBox.y, mobActionsBox.y) + 1;
    assert.ok(mobStripBox && mobActionsBox && !stripOverlapsActions, "toque strip overlaps mobile stage actions");
    assert.ok(mobCtrlBox && mobStageBox && mobCtrlBox.x >= mobStageBox.x - 1 && mobCtrlBox.x + mobCtrlBox.width <= mobStageBox.x + mobStageBox.width + 1, "stage controls overflow mobile stage");

    await mpage.setViewportSize({ width: 844, height: 390 });
    await assertCleanMoveButtons(mpage, "landscape-844x390", { minWidth: 80, minHeight: 44 });
    const landCtrlBox = await mpage.locator(".stage-controls").boundingBox();
    const landStageBox = await mpage.locator(".stage").boundingBox();
    assert.ok(landCtrlBox && landStageBox && landCtrlBox.x >= landStageBox.x - 1 && landCtrlBox.y + landCtrlBox.height <= landStageBox.y + landStageBox.height + 1, "stage controls overflow landscape stage");
    logStep("mobile + landscape assertions passed");
    await mobile.close();

    assert.deepEqual(errors, [], `Browser errors detected:\n${errors.join("\n")}`);
    console.log("Browser smoke passed: desktop (1280x768), mobile (390x844), landscape (844x390), 0 errors.");
  } finally {
    await browser?.close();
    preview.kill("SIGTERM");
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
