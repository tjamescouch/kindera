#!/usr/bin/env node
/**
 * Build Self-Contained Static Pure-Browser Bundle (`scripts/build-web.mjs` -> `web/`).
 *
 * Produces `web/index.html`, `web/weights.html`, `web/inbrowser-bundle.js`, `web/favicon.svg`,
 * `web/favicon.ico`, and stages `web/models/kaldera.vrm` so Kindera runs 100% client-side in any
 * browser tab (GitHub Pages, `:5174/web/`, `npx serve web`, AND `file:///.../web/index.html`!).
 */

import { execFileSync } from "node:child_process";
import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, unlinkSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const root = join(__dirname, "..", "..");
const avatarDir = join(root, "files", "avatar");
const webSrcDir = join(root, "src", "web");
const webDir = join(root, "files", "web");

mkdirSync(join(webDir, "models"), { recursive: true });
mkdirSync(join(webDir, "checkpoints"), { recursive: true });
if (existsSync(join(webSrcDir, "default-bpe.json"))) copyFileSync(join(webSrcDir, "default-bpe.json"), join(webDir, "default-bpe.json"));

for (const asset of ["favicon.svg", "favicon.ico", "logo.png", "sel_ballistics_webgl.js"]) {
  const src = join(avatarDir, asset);
  if (existsSync(src)) copyFileSync(src, join(webDir, asset));
}

const musicSrcDir = join(avatarDir, "music");
if (existsSync(musicSrcDir)) {
  const musicDstDir = join(webDir, "music");
  mkdirSync(musicDstDir, { recursive: true });
  const tracks = [];
  const seen = new Set();
  const srcManifest = join(musicSrcDir, "tracks.json");
  if (existsSync(srcManifest)) {
    try {
      const parsed = JSON.parse(readFileSync(srcManifest, "utf-8"));
      if (Array.isArray(parsed?.tracks)) {
        for (const rt of parsed.tracks) {
          if (rt?.url && rt?.title && !seen.has(String(rt.title).toLowerCase())) {
            seen.add(String(rt.title).toLowerCase());
            tracks.push({ url: String(rt.url), title: String(rt.title) });
          }
        }
      }
    } catch {}
  }
  const mp3s = readdirSync(musicSrcDir).filter((f) => /^[A-Za-z0-9._-]+\.mp3$/i.test(f)).sort();
  for (const f of mp3s) {
    copyFileSync(join(musicSrcDir, f), join(musicDstDir, f));
    const title = f.replace(/\.mp3$/i, "").replace(/^\d+[_-]+/, "").replace(/[_-]+/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
    if (!seen.has(title.toLowerCase())) {
      seen.add(title.toLowerCase());
      tracks.push({ url: `./music/${f}`, title });
    }
  }
  writeFileSync(join(musicDstDir, "tracks.json"), JSON.stringify({ ok: true, tracks }, null, 2), "utf-8");
}

const vrmSrc = join(avatarDir, "models", "kaldera.vrm");
const vrmDst = join(webDir, "models", "kaldera.vrm");
if (existsSync(vrmSrc) && !existsSync(vrmDst)) {
  copyFileSync(vrmSrc, vrmDst);
}

// Create a single self-contained inlineable ESM bundle (`web/inbrowser-bundle.mjs`) via local `esbuild` (with `bun` fallback),
// marking `node:zlib` external for browser builds!
const entryPath = join(webSrcDir, "inbrowser-host.mjs");
const bundlePath = join(webDir, "inbrowser-bundle.mjs");
let inlineBundleCode = "";
try {
  const esbuildBin = join(root, "src", "node_modules", ".bin", "esbuild");
  execFileSync(
    esbuildBin,
    [entryPath, "--bundle", `--outfile=${bundlePath}`, "--format=esm", "--platform=browser", "--target=es2022", "--external:node:zlib"],
    { cwd: join(root, "src"), stdio: "pipe" },
  );
  inlineBundleCode = readFileSync(bundlePath, "utf-8");
  unlinkSync(bundlePath);
} catch {
  try {
    execFileSync("bun", ["build", entryPath, "--outfile", bundlePath, "--format", "esm", "--target", "browser", "--external", "node:zlib"], {
      cwd: join(root, "src"),
      stdio: "pipe",
    });
    inlineBundleCode = readFileSync(bundlePath, "utf-8");
    unlinkSync(bundlePath);
  } catch {
    if (existsSync(bundlePath)) {
      inlineBundleCode = readFileSync(bundlePath, "utf-8");
    }
  }
}

// Escape `</script` inside string literals (e.g. BPE vocab tokens or WGSL comments) so inline `<script>` never terminates early!
const safeInlineJs = inlineBundleCode
  ? inlineBundleCode.replace(/<\/script/gi, "<\\/script").replace(/\bexport\s*\{[^}]*\}\s*;?/g, "")
  : "";

const BOOT_SNIPPET = safeInlineJs
  ? `<script type="module">\n${safeInlineJs}\nwindow.__KINDERA_BOOT_PROMISE__ = bootKinderaInBrowser();\nawait window.__KINDERA_BOOT_PROMISE__;\n</script>`
  : `<script type="module">\nimport { bootKinderaInBrowser } from "./inbrowser-host.mjs";\nwindow.__KINDERA_BOOT_PROMISE__ = bootKinderaInBrowser();\nawait window.__KINDERA_BOOT_PROMISE__;\n</script>`;

function transformHtmlForStaticWeb(rawHtml, isIndex) {
  let out = rawHtml;
  // Relative favicon & weights iframe paths so sub-path static hosting (GitHub Pages `/kindera/`, `:5174/web/`, `file://`) works!
  out = out.replace(/href="\/favicon\.(svg|ico)"/g, 'href="./favicon.$1"');
  out = out.replace(/src="\/logo\.png"/g, 'src="./logo.png"');
  out = out.replace(/href="\/"/g, 'href="./index.html"');
  out = out.replace(/"\/\?v="/g, '"./?v="');
  if (isIndex) {
    out = out.replace(/from "\/sel_ballistics_webgl\.js"/g, 'from "./sel_ballistics_webgl.js"');
    out = out.replace(/src="\/weights"/g, 'src="./weights.html"');
    out = out.replace(/"\/weights\?/g, '"./weights.html?');
    out = out.replace(/"\/weights"/g, '"./weights.html"');
    out = out.replace(/<title>([^<]*)<\/title>/, "<title>$1 · Pure-Browser WebGPU</title>");
    // Ensure main module script awaits `window.__KINDERA_BOOT_PROMISE__` before firing `/config` or `/system-prompt`!
    out = out.replace(
      "const _bootSearch = new URLSearchParams(window.location.search);",
      "if (window.__KINDERA_BOOT_PROMISE__) await window.__KINDERA_BOOT_PROMISE__;\nconst _bootSearch = new URLSearchParams(window.location.search);",
    );
  } else {
    // CRITICAL: In `weights.html`, convert classic `<script>` to `<script type="module">` and await `window.__KINDERA_BOOT_PROMISE__`!
    out = out.replace("<script>\n(() => {", '<script type="module">\nif (window.__KINDERA_BOOT_PROMISE__) await window.__KINDERA_BOOT_PROMISE__;\n(() => {');
  }

  // CRITICAL HTML SPEC RULE: `<script type="importmap">` MUST appear BEFORE any `<script type="module">`!
  const importMapEndIdx = out.indexOf("</script>", out.indexOf('<script type="importmap"'));
  if (out.includes('<script type="importmap"') && importMapEndIdx >= 0) {
    const afterImportMap = importMapEndIdx + "</script>".length;
    out = out.slice(0, afterImportMap) + "\n" + BOOT_SNIPPET + out.slice(afterImportMap);
  } else {
    const firstScriptIdx = out.indexOf("<script");
    if (firstScriptIdx >= 0) {
      out = out.slice(0, firstScriptIdx) + BOOT_SNIPPET + "\n" + out.slice(firstScriptIdx);
    }
  }
  return out;
}

const indexHtml = readFileSync(join(avatarDir, "index.html"), "utf-8");
const weightsHtml = readFileSync(join(avatarDir, "weights.html"), "utf-8");

writeFileSync(join(webDir, "index.html"), transformHtmlForStaticWeb(indexHtml, true), "utf-8");
writeFileSync(join(webDir, "weights.html"), transformHtmlForStaticWeb(weightsHtml, false), "utf-8");

console.log("[build-web] Built self-contained pure-browser Hair Trigger WebGPU bundle in web/ (index.html, weights.html, importmap-first, file:// & HTTP ready).");
