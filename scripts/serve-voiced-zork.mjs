#!/usr/bin/env node
/**
 * Live Voiced Split-Screen Dashboard Daemon (`http://localhost:5180`).
 *
 * Serves Lily's 3D human VRM avatar (`kaldera.vrm`) alongside live MIT-licensed
 * games (`TextArena: Truth & Deception`, `Simple Negotiation`, and `Zork I`) +
 * live 201.94M `W / A / ΔW` Mechanistic Interpretability matrices, waiting quietly
 * behind the centered YouTube-style Play Button overlay until clicked!
 */
import { createServer as createHttpServer } from "node:http";
import { startBodyServer } from "../dist/body-http.js";
import { arenaPlayer } from "../dist/games/arena-player.js";

const port = Number(process.argv[2] || process.env.KINDERA_BODY_PORT || process.env.KALDERA_BODY_PORT || 5180);
startBodyServer(port);

// Purge stale Chrome cache / ServiceWorker on legacy port 5173 and redirect straight to active port!
if (port !== 5173 && process.env.KINDERA_SKIP_LEGACY_5173 !== "1") {
  const legacyRedirect = createHttpServer((_req, res) => {
    const target = `http://localhost:${port}/`;
    res.writeHead(200, {
      "Content-Type": "text/html; charset=utf-8",
      "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
      "Clear-Site-Data": "\"cache\", \"storage\"",
    });
    res.end(
      `<!doctype html><meta charset="utf-8"><title>Redirecting to Kindera :${port}</title>` +
      `<body style="background:#060a0f;color:#7fffe8;font-family:monospace;padding:2em">` +
      `Purging old :5173 cache &amp; ServiceWorkers -> redirecting to <a href="${target}" style="color:#fcd34d">${target}</a>…` +
      `<script>(async()=>{try{if(navigator.serviceWorker){const rs=await navigator.serviceWorker.getRegistrations();for(const r of rs)await r.unregister();}if(window.caches){const ks=await caches.keys();for(const k of ks)await caches.delete(k);}}catch{}location.replace(${JSON.stringify(target)});})();</script></body>`,
    );
  });
  legacyRedirect.on("error", () => {});
  legacyRedirect.listen(5173);
}

// Keep daemon event loop alive cleanly
setInterval(() => {}, 60_000);

setTimeout(async () => {
  // Boot directly into full-screen Hair Trigger 3D SEL Ballistics & Red Hotline Diplomacy with live autoplay enabled!
  await arenaPlayer.start("hair_trigger", false);
  arenaPlayer.setAutoPlay(true, 900);
  console.log(`[voiced-dashboard] Live full-screen Hair Trigger + Games + Neural CT ready at http://localhost:${port}`);
}, 500);
