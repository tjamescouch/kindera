import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");

test("Dashboard preserves large Zip counts (up to 1,000,000), allows T=0.00 greedy decoding, and shows Chess RL Eval bar", () => {
  const html = readFileSync(join(ROOT, "files", "avatar", "index.html"), "utf-8");

  // 1. T = 0.00 greedy decoding enabled in HTML input & JS handler without `0 || 0.72` falsy fallback
  assert.match(html, /id="z-temp-input"[^>]*min="0"[^>]*max="1\.50"/);
  assert.ok(!html.includes("parseFloat(zTempInput.value) || 0.72"), "Must not coerce T=0 to 0.72 via ||");
  assert.ok(html.includes("savedT >= 0.0 && savedT <= 1.50"));

  // 2. Zip count supports up to 1,000,000, persists to localStorage, and is never overwritten by st.zipRemaining
  assert.match(html, /id="z-turbo-count"[^>]*min="1"[^>]*max="1000000"/);
  assert.ok(html.includes('localStorage.getItem("kindera_zip_games_count"'));
  assert.ok(html.includes('localStorage.setItem("kindera_zip_games_count"'));
  assert.ok(!html.includes("zTurboCount.value = String(st.zipRemaining)"), "Must never clobber zTurboCount with zipRemaining");
  assert.ok(!html.includes('zTurboCount.value = "0"'), "Must never reset zTurboCount to 0 after zip completes");

  // 3. Chess RL Evaluation strip sits directly under workspace-tier so it stays visible across tabs
  const wsIdx = html.indexOf('<div id="workspace-tier">');
  const rlIdx = html.indexOf('<div id="rl-eval-strip"');
  const gtIdx = html.indexOf('<div id="game-tabs">');
  assert.ok(wsIdx > 0 && rlIdx > wsIdx && rlIdx < gtIdx, "rl-eval-strip must render directly under workspace-tier");

  // 4. Auto-Flush KV on Sleep checkmark is checked by default, attached directly to Flush KV, and wired to /sleep & /sleep/settings
  assert.match(html, /id="auto-flush-kv-chk"\s+checked/);
  assert.ok(html.includes("let autoFlushKvOnSleep = true;"));
  assert.ok(html.includes('localStorage.getItem("kindera_auto_flush_kv_on_sleep")'));
  assert.ok(html.includes('fetch("/sleep/settings"'));
  assert.ok(html.includes("flushKv: shouldFlushKv"));

  // 5. Dominant +RL / -RL indicator visually pops via .dominant / .recessive classes and strip state
  assert.ok(html.includes(".rl-chip.pos.dominant"));
  assert.ok(html.includes(".rl-chip.neg.dominant"));
  assert.ok(html.includes('stripEl.classList.toggle("pos-dominant", posDominant)'));
  assert.ok(html.includes('stripEl.classList.toggle("neg-dominant", negDominant)'));

  // 6. Center-screen animated points pop-up stage & spawner wired across Arena, Chat, Zork, and RL updates
  assert.ok(html.includes('id="points-popup-stage"'));
  assert.ok(html.includes("function spawnPointsPopup("));
  assert.ok(html.includes("@keyframes ptsPopRise"));
  assert.ok(html.includes("@keyframes ptsPopShakeDrop"));
});

test("DirectChatController avoids overflowing L=128 KV window with static family primer on non-family turns", () => {
  const chatTs = readFileSync(join(ROOT, "src", "games", "chat-player.ts"), "utf-8");
  assert.ok(chatTs.includes("asksAboutSocialOrFamily"), "Family primer should only inject when relevant so distilled memories are not evicted");
});

test("Arena daemon speaker and board labels use Twin naming with zero hardcoded Sam (943M) labels", () => {
  const daemonPy = readFileSync(join(ROOT, "src", "python", "textarena", "arena_daemon.py"), "utf-8");
  assert.ok(!daemonPy.includes("Sam (943M)"), "Must not hardcode Sam (943M)");
  assert.ok(!daemonPy.includes("Lily's Twin (943M)"), "Must not hardcode Lily's Twin (943M)");
  assert.ok(daemonPy.includes('"Sam (Twin)"'), "Partner label should display Sam (Twin)");
});
