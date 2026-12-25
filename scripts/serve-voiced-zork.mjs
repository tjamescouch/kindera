#!/usr/bin/env node
/**
 * Live Voiced Split-Screen Dashboard Daemon (`http://localhost:5173`).
 *
 * Serves Lily's 3D human VRM avatar (`kaldera.vrm`) alongside the live MIT-licensed
 * Zork I (`zork1.z3` + `xyppy`) split-screen terminal, connected directly to
 * Bigger-Lily (`201.94M`, `http://127.0.0.1:8421`) with local zero-API speech (`Ava (Premium)`).
 */
import { startBodyServer } from "../dist/body-http.js";
import { zorkPlayer } from "../dist/games/zork-player.js";

const port = Number(process.env.KINDERA_BODY_PORT || process.env.KALDERA_BODY_PORT || 5173);
startBodyServer(port);

// Keep daemon event loop alive cleanly
setInterval(() => {}, 60_000);

setTimeout(async () => {
  await zorkPlayer.start(true);
  zorkPlayer.setAutoPlay(true);
  console.log(`[voiced-zork] Live split-screen Lily + Zork I running at http://localhost:${port}`);
}, 1200);
