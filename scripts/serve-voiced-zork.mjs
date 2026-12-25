#!/usr/bin/env node
/**
 * Live Voiced Split-Screen Dashboard Daemon (`http://localhost:5180`).
 *
 * Serves Lily's 3D human VRM avatar (`kaldera.vrm`) alongside live MIT-licensed
 * games (`TextArena: Truth & Deception`, `Simple Negotiation`, and `Zork I`) +
 * live 201.94M `W / A / ΔW` Mechanistic Interpretability matrices, waiting quietly
 * behind the centered YouTube-style Play Button overlay until clicked!
 */
import { startBodyServer } from "../dist/body-http.js";
import { arenaPlayer } from "../dist/games/arena-player.js";

const port = Number(process.argv[2] || process.env.KINDERA_BODY_PORT || process.env.KALDERA_BODY_PORT || 5180);
startBodyServer(port);

// Keep daemon event loop alive cleanly
setInterval(() => {}, 60_000);

setTimeout(async () => {
  // Stage our Taboo Charades World Navigation ready on screen (paused until user clicks the centered Play button!)
  await arenaPlayer.start("charades_nav", false);
  console.log(`[voiced-dashboard] Live split-screen Lily + Custom Games / TextArena / Zork I + Mech Interp ready at http://localhost:${port}`);
}, 500);
