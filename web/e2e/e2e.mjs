// End-to-end check in a real browser: train, break the pattern -> spike, dream.
// Usage: node e2e/e2e.mjs [--shots <dir>]   (needs `npm run build` first; set CHROME to a browser binary)
import { chromium } from "playwright-core";
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";

const dist = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "dist");
const shotsAt = process.argv.indexOf("--shots");
const shots = shotsAt > 0 ? process.argv[shotsAt + 1] : null;
if (shots) fs.mkdirSync(shots, { recursive: true });

const types = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".wasm": "application/wasm" };
const server = http.createServer((req, res) => {
  const rel = decodeURIComponent(new URL(req.url, "http://x").pathname);
  const file = path.normalize(path.join(dist, rel === "/" ? "index.html" : rel));
  if (!file.startsWith(dist) || !fs.existsSync(file)) { res.writeHead(404).end(); return; }
  res.writeHead(200, { "content-type": types[path.extname(file)] ?? "application/octet-stream" });
  fs.createReadStream(file).pipe(res);
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const url = `http://127.0.0.1:${server.address().port}/`;

const exe = process.env.CHROME ?? ["/usr/bin/chromium", "/usr/bin/google-chrome"].find((p) => fs.existsSync(p));
const browser = await chromium.launch({ executablePath: exe, args: ["--no-sandbox"] });
try {
  const page = await browser.newPage({ viewport: { width: 1000, height: 1300 } });
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto(url);
  await page.waitForFunction(() => document.getElementById("status").textContent.startsWith("Model ready"));
  assert.equal(await page.isVisible("#empty"), true, "empty state shows before any input");
  if (shots) await page.screenshot({ path: path.join(shots, "empty.png"), fullPage: true });

  // Train on the default pattern, then feed it for a few rounds.
  await page.click("#train");
  await page.waitForFunction(() => document.getElementById("status").textContent.startsWith("Trained"));
  for (let i = 0; i < 4; i++) await page.click("#feed");
  const surprises = async () =>
    page.$$eval("#history li", (lis) => lis.map((li) => Number(li.querySelector("small").textContent)));
  const learned = await surprises();
  assert.equal(learned.length, 32);
  assert.equal(await page.isVisible("#empty"), false);
  const early = learned.slice(0, 8).reduce((a, b) => a + b) / 8;
  const late = learned.slice(-8).reduce((a, b) => a + b) / 8;
  assert.ok(late < early, `surprise should fall (${early} -> ${late})`);
  assert.equal(
    await page.$$eval("#history li.spike", (l) => l.filter((li) => li.parentElement.children.length - [...li.parentElement.children].indexOf(li) <= 16).length),
    0,
    "no anomaly on the learned pattern once it is familiar",
  );

  // Break the pattern with a wrong note: it must be flagged.
  await page.click("#reset");
  await page.fill("#text", "C E G E C E G B C E G E C E G B");
  await page.click("#feed");
  const before = (await page.$$eval("#history li", (l) => l.length));
  await page.click('#piano button[aria-label="Note F"]');
  await page.click('#piano button[aria-label="Note F"]');
  const after = await surprises();
  assert.equal(after.length, before + 2);
  assert.ok(
    await page.$$eval("#history li", (l) => l.slice(-2).some((li) => li.classList.contains("spike"))),
    "wrong note is highlighted as an anomaly",
  );
  if (shots) await page.screenshot({ path: path.join(shots, "spike.png"), fullPage: true });

  // Dream.
  await page.click("#dream");
  const dreamed = (await page.textContent("#dreamed")).trim().split(/\s+/);
  assert.equal(dreamed.length, 16);
  assert.ok(dreamed.every((n) => /^[A-G]$/.test(n)), `dream notes: ${dreamed}`);
  await page.click("#theme");

  // Keyboard shortcut and mobile layout (no horizontal overflow).
  await page.setViewportSize({ width: 375, height: 800 });
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
  assert.equal(overflow, false, "no horizontal scroll at 375px");
  assert.deepEqual(errors, []);
  console.log("e2e ok");
} finally {
  await browser.close();
  server.close();
}
