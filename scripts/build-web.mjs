#!/usr/bin/env node
/**
 * Build Self-Contained Static Pure-Browser Bundle (`scripts/build-web.mjs` -> `web/`).
 *
 * Produces `web/index.html`, `web/weights.html`, `web/favicon.svg`, `web/favicon.ico`,
 * and stages `web/models/kaldera.vrm` so Kindera runs 100% client-side in any static
 * browser tab (GitHub Pages, `npx serve web`, `python3 -m http.server`) using
 * `sel2metal`-emitted WebGPU WGSL shaders + IndexedDB checkpoint persistence!
 */

import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const root = join(__dirname, "..");
const avatarDir = join(root, "avatar");
const webDir = join(root, "web");

mkdirSync(join(webDir, "models"), { recursive: true });
mkdirSync(join(webDir, "checkpoints"), { recursive: true });

for (const asset of ["favicon.svg", "favicon.ico"]) {
  const src = join(avatarDir, asset);
  if (existsSync(src)) copyFileSync(src, join(webDir, asset));
}

const vrmSrc = join(avatarDir, "models", "kaldera.vrm");
const vrmDst = join(webDir, "models", "kaldera.vrm");
if (existsSync(vrmSrc) && !existsSync(vrmDst)) {
  copyFileSync(vrmSrc, vrmDst);
}

const BOOT_SNIPPET = `<script type="module">
import { bootKinderaInBrowser } from "./inbrowser-host.mjs";
await bootKinderaInBrowser();
</script>`;

function transformHtmlForStaticWeb(rawHtml, isIndex) {
  let out = rawHtml;
  // Relative favicon & weights iframe paths so sub-path static hosting (e.g. GitHub Pages `/kindera/web/`) works!
  out = out.replace(/href="\/favicon\.(svg|ico)"/g, 'href="./favicon.$1"');
  if (isIndex) {
    out = out.replace(/src="\/weights"/g, 'src="./weights.html"');
    out = out.replace(/"\/weights"/g, '"./weights.html"');
    out = out.replace(/<title>([^<]*)<\/title>/, "<title>$1 · Pure-Browser WebGPU</title>");
  }
  // Convert main inline `<script type="module">` into top-level module after `bootKinderaInBrowser()` resolves!
  // Because ES `<script type="module">` tags execute strictly in document order (waiting for top-level `await`!),
  // inserting `BOOT_SNIPPET` right before the first `<script` guarantees `window.fetch` and `window.EventSource`
  // are already intercepted before any UI code executes!
  const firstScriptIdx = out.indexOf("<script");
  if (firstScriptIdx >= 0) {
    out = out.slice(0, firstScriptIdx) + BOOT_SNIPPET + "\n" + out.slice(firstScriptIdx);
  }
  return out;
}

const indexHtml = readFileSync(join(avatarDir, "index.html"), "utf-8");
const weightsHtml = readFileSync(join(avatarDir, "weights.html"), "utf-8");

writeFileSync(join(webDir, "index.html"), transformHtmlForStaticWeb(indexHtml, true), "utf-8");
writeFileSync(join(webDir, "weights.html"), transformHtmlForStaticWeb(weightsHtml, false), "utf-8");

console.log("[build-web] Built self-contained pure-browser Kindera WebGPU bundle in web/ (index.html, weights.html, sel2metal WGSL shaders, BPE merges).");
