/**
 * Embedded body server — Kaldera serves her own avatar and pushes her live body
 * state over Server-Sent Events. The browser connects straight to her; no file, no
 * polling, no second process. Real-time out of the box.
 *
 *   http://localhost:<KALDERA_BODY_PORT>/         → the avatar (Three.js face)
 *   http://localhost:<KALDERA_BODY_PORT>/stream   → SSE stream of body state
 *   http://localhost:<KALDERA_BODY_PORT>/config   → { avatarModel } — front-end config
 *
 * Kaldera itself is render-agnostic: this file's job is state + config, not opinions
 * about the face. `avatar/index.html` is a reference front end that ships a built-in
 * fallback face (no asset required) and optionally loads a custom VRM mesh — see
 * avatar/MESH_INTERFACE.md for the full contract a drop-in mesh (or an entirely custom
 * front end) needs to satisfy.
 */

import { createServer, get as httpGet, request as httpRequest } from "node:http";
import type { IncomingMessage, ServerResponse } from "node:http";
import { PublicDiLoCoWsHub } from "./diloco-ws-hub.js";
import { readFileSync, readdirSync, existsSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { bodyStream, type ProprioceptiveSpindleState, type VoiceSpeaker } from "./body-stream.js";
import { zorkPlayer } from "./games/zork-player.js";
import { arenaPlayer, type ArenaGameKey, type BaseArenaGameKey, type CoopPartnerMode } from "./games/arena-player.js";
import { chatPlayer, isGlobalCotEnabled, setGlobalCotEnabled } from "./games/chat-player.js";
import { corpusPlayer, VALID_CORPUS_MODES, type CorpusModeKey } from "./games/corpus-player.js";
import { getAutoFlushKvOnSleep, setAutoFlushKvOnSleep } from "./games/sleep-settings.js";
import { fetchAndBroadcastMechInterp, resetLiveWeightsToAnchor, setImpactTrackingEnabled } from "./games/mech-bridge.js";
import { GESTURE_POSTURE_LABELS, queryOrTrainBackendMotor, type VoluntaryGestureKey } from "./games/motor-pathway.js";
import { DEFAULT_SYSTEM_PROMPT, getSystemPrompt, resetSystemPrompt, setSystemPrompt } from "./games/system-prompt-store.js";
import {
  detectMacVoice,
  getHostMasterVolume,
  resetBrowserVoiceClaimsIfNoClients,
  setBrowserVoiceClaimed,
  setHostMasterVolume,
  stopHostSpeech,
  synthesizeLocalWav,
} from "./local-voice.js";
import { EyeStore } from "./vision/eye.js";
import { Logger } from "./logger.js";

const __dirname_resolved = dirname(fileURLToPath(import.meta.url));
const SERVER_BOOT_ID = String(Date.now());
const BASE_ARENA_MODE_LIST: ReadonlyArray<BaseArenaGameKey> = [
  "sam_and_lily",
  "hair_trigger",
  "simon_says_body",
  "repeat_first_word",
  "repeat_last_word",
  "repeat_any_word",
  "gt_coordination",
  "gt_anticoordination",
  "gt_stag_hunt",
  "gt_iterated_pd",
  "gt_ultimatum",
  "preschool_animals",
  "preschool_colors",
  "preschool_foods",
  "preschool_things",
  "word_count",
  "telephone",
  "word_bag",
  "synonyms_antonyms",
  "vocab_puzzle",
  "define_and_recall",
  "math_puzzle",
  "whisper_chess",
  "family_social",
  "charades_nav",
  "courtroom_trial",
  "pocket_clue",
  "truth_and_deception",
  "simple_negotiation",
];
const VALID_ARENA_MODES = new Set<ArenaGameKey>([
  ...BASE_ARENA_MODE_LIST,
  ...BASE_ARENA_MODE_LIST.map((g) => `coop_${g}` as ArenaGameKey),
]);
let activeGameMode: "chat" | "zork" | ArenaGameKey | CorpusModeKey = "chat";
bodyStream.setActiveModeFilter(activeGameMode);
let forcedSleepActive = false;
let forcedSleepWakeTimer: ReturnType<typeof setTimeout> | null = null;
let trainAllRunning = false;
let trainAllStopRequested = false;
let trainAllStage = "";
let trainAllCompletedStages = 0;
let trainAllTotalStages = 0;
let trainAllGamesZipped = 0;

const TRAIN_ALL_ARENA_CURRICULUM: ReadonlyArray<{ key: ArenaGameKey; episodes: number; label: string }> = [
  { key: "hair_trigger", episodes: 80, label: "Hair Trigger 3D SEL Wind-Field Ballistics" },
  { key: "simon_says_body", episodes: 100, label: "Simon Says Body Proprioception" },
  { key: "repeat_first_word", episodes: 100, label: "Repeat First Word" },
  { key: "repeat_last_word", episodes: 100, label: "Repeat Last Word" },
  { key: "repeat_any_word", episodes: 100, label: "Repeat Any Word" },
  { key: "word_count", episodes: 100, label: "Word Counting" },
  { key: "preschool_animals", episodes: 80, label: "Preschool Animals" },
  { key: "preschool_colors", episodes: 80, label: "Preschool Colors" },
  { key: "preschool_foods", episodes: 80, label: "Preschool Foods" },
  { key: "preschool_things", episodes: 80, label: "Preschool Everyday Sets" },
  { key: "telephone", episodes: 100, label: "Telephone" },
  { key: "word_bag", episodes: 100, label: "Word Bag POS" },
  { key: "synonyms_antonyms", episodes: 100, label: "Synonyms & Antonyms" },
  { key: "vocab_puzzle", episodes: 100, label: "Vocabulary Reverse Dictionary" },
  { key: "define_and_recall", episodes: 60, label: "Define & Recall Across Sleep" },
  { key: "gt_coordination", episodes: 100, label: "Pure Coordination" },
  { key: "gt_anticoordination", episodes: 100, label: "Anti-Coordination" },
  { key: "gt_stag_hunt", episodes: 100, label: "Stag Hunt" },
  { key: "gt_iterated_pd", episodes: 80, label: "Iterated Share vs Keep" },
  { key: "gt_ultimatum", episodes: 100, label: "4-Coin Ultimatum Split" },
  { key: "charades_nav", episodes: 80, label: "Charades Navigation" },
];

async function runTrainAllCurriculum(episodesPerGame = 100, corpusSec = 12): Promise<void> {
  if (trainAllRunning) return;
  trainAllRunning = true;
  trainAllStopRequested = false;
  trainAllGamesZipped = 0;
  trainAllCompletedStages = 0;
  trainAllTotalStages = TRAIN_ALL_ARENA_CURRICULUM.length + 2; // +1 corpus pass, +1 sleep consolidation
  const prevMode = activeGameMode;
  zorkPlayer.setAutoPlay(false);
  arenaPlayer.setAutoPlay(false);
  corpusPlayer.stop();
  try {
    for (let i = 0; i < TRAIN_ALL_ARENA_CURRICULUM.length; i++) {
      if (trainAllStopRequested) break;
      const item = TRAIN_ALL_ARENA_CURRICULUM[i];
      const eps = Math.max(10, Math.round((item.episodes * episodesPerGame) / 100));
      trainAllStage = `[${i + 1}/${trainAllTotalStages}] ${item.label} (${eps} games)`;
      activeGameMode = item.key;
      bodyStream.setActiveModeFilter(activeGameMode);
      await arenaPlayer.start(item.key, false, false);
      if (trainAllStopRequested) break;
      await arenaPlayer.turboZip(eps, item.key, false);
      trainAllGamesZipped += eps;
      trainAllCompletedStages = i + 1;
    }

    if (!trainAllStopRequested && corpusSec > 0) {
      trainAllStage = `[${TRAIN_ALL_ARENA_CURRICULUM.length + 1}/${trainAllTotalStages}] All Corpora Study (${corpusSec}s)`;
      activeGameMode = "corpus_blended";
      bodyStream.setActiveModeFilter(activeGameMode);
      await corpusPlayer.selectCorpus("corpus_blended");
      await corpusPlayer.trainForDuration(corpusSec, "corpus_blended");
      const waitEnd = Date.now() + (corpusSec + 6) * 1000;
      while (!trainAllStopRequested && corpusPlayer.getState().training && Date.now() < waitEnd) {
        await new Promise((r) => setTimeout(r, 250));
      }
      if (trainAllStopRequested) corpusPlayer.stop();
      trainAllCompletedStages = TRAIN_ALL_ARENA_CURRICULUM.length + 1;
    }

    if (!trainAllStopRequested) {
      trainAllStage = `[${trainAllTotalStages}/${trainAllTotalStages}] Sleep Consolidation -> Disk Weights`;
      const bbtBase = (process.env.KINDERA_BIGBABYTALK_URL || "http://127.0.0.1:8421/v1").replace(/\/+$/, "");
      const wantAutoFlush = getAutoFlushKvOnSleep();
      const workingCtx = [
        wantAutoFlush ? chatPlayer.flushContextForSleep() : chatPlayer.exportWorkingContextForSleep(),
        wantAutoFlush ? await arenaPlayer.flushContextForSleep() : await arenaPlayer.exportWorkingContextForSleep(),
      ]
        .filter(Boolean)
        .join("\n")
        .trim();
      if (wantAutoFlush) zorkPlayer.flushKvWindow();
      try {
        await fetch(`${bbtBase}/sleep`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            sleep: true,
            evicted_text: workingCtx,
            reason: "train_all_curriculum",
            flush_kv: wantAutoFlush,
          }),
          signal: AbortSignal.timeout(5000),
        });
        await fetch(`${bbtBase}/sleep`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ sleep: false }),
          signal: AbortSignal.timeout(3000),
        });
      } catch {
        // backend optional in tests
      }
      trainAllCompletedStages = trainAllTotalStages;
      trainAllStage = `Complete — trained ${trainAllGamesZipped} curriculum games + ${corpusSec}s corpora + sleep-consolidated weights`;
    } else {
      trainAllStage = `Stopped after ${trainAllGamesZipped} curriculum games (${trainAllCompletedStages}/${trainAllTotalStages} stages)`;
    }
  } finally {
    trainAllRunning = false;
    trainAllStopRequested = false;
    if (prevMode === "chat") {
      activeGameMode = "chat";
      bodyStream.setActiveModeFilter("chat");
      bodyStream.publishGame(chatPlayer.getState());
    }
  }
}

function currentGameState(): unknown {
  if (activeGameMode === "chat") return chatPlayer.getState();
  if (activeGameMode === "zork") return zorkPlayer.getState();
  if (VALID_CORPUS_MODES.has(activeGameMode as CorpusModeKey)) return corpusPlayer.getState();
  return arenaPlayer.getState();
}

function avatarHtml(pageFile = "index.html"): string {
  const candidates = [
    join(__dirname_resolved, "..", "files", "avatar", pageFile),
    join(__dirname_resolved, "..", "..", "files", "avatar", pageFile),
    join(process.cwd(), "files", "avatar", pageFile),
  ];
  for (const p of candidates) {
    if (existsSync(p)) {
      try { return readFileSync(p, "utf-8"); } catch { /* try next */ }
    }
  }
  return `<!doctype html><body style='background:#060a0f;color:#3f7d7a;font-family:monospace;padding:2em'>avatar/${pageFile} not found</body>`;
}

function proxyBigBabyTalkGet(upstreamPathAndQuery: string, res: ServerResponse): void {
  const base = (process.env.KINDERA_BIGBABYTALK_URL || "http://127.0.0.1:8421/v1").replace(/\/+$/, "");
  const targetUrl = `${base}${upstreamPathAndQuery}`;
  const reqUp = httpGet(targetUrl, (upRes) => {
    const headers: Record<string, string | string[]> = {
      "Content-Type": upRes.headers["content-type"] || "application/octet-stream",
      "Cache-Control": "no-store",
    };
    if (upRes.headers["content-length"]) headers["Content-Length"] = upRes.headers["content-length"];
    if (upRes.headers["x-tensor-meta"]) headers["X-Tensor-Meta"] = upRes.headers["x-tensor-meta"];
    res.writeHead(upRes.statusCode || 502, headers);
    upRes.pipe(res);
  });
  reqUp.on("error", (err) => {
    if (!res.headersSent) {
      res.writeHead(502, { "Content-Type": "application/json" });
    }
    res.end(JSON.stringify({ ok: false, error: err.message }));
  });
}

function proxyBigBabyTalkPost(
  upstreamPath: string,
  req: IncomingMessage,
  res: ServerResponse,
  onDone?: () => void,
): void {
  const base = (process.env.KINDERA_BIGBABYTALK_URL || "http://127.0.0.1:8421/v1").replace(/\/+$/, "");
  const target = new URL(`${base}${upstreamPath}`);
  const chunks: Buffer[] = [];
  let total = 0;
  req.on("data", (c: Buffer) => {
    total += c.length;
    if (total > 262144) {
      req.destroy();
      return;
    }
    chunks.push(c);
  });
  req.on("end", () => {
    const payload = Buffer.concat(chunks);
    const reqUp = httpRequest(
      {
        hostname: target.hostname,
        port: Number(target.port || 80),
        path: target.pathname + target.search,
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Content-Length": payload.length,
        },
      },
      (upRes) => {
        res.writeHead(upRes.statusCode || 502, {
          "Content-Type": upRes.headers["content-type"] || "application/json",
          "Cache-Control": "no-store",
        });
        upRes.pipe(res);
        upRes.on("end", () => {
          if (onDone) onDone();
        });
      },
    );
    reqUp.on("error", (err) => {
      if (!res.headersSent) {
        res.writeHead(502, { "Content-Type": "application/json" });
      }
      res.end(JSON.stringify({ ok: false, error: err.message }));
    });
    reqUp.end(payload);
  });
}

/** Discover default .vrm / .glb mesh in avatar/models/ when no env var is set. */
function defaultAvatarModelFilename(): string {
  const dirs = [
    join(__dirname_resolved, "..", "files", "avatar", "models"),
    join(__dirname_resolved, "..", "..", "files", "avatar", "models"),
    join(process.cwd(), "files", "avatar", "models"),
  ];
  for (const d of dirs) {
    if (!existsSync(d)) continue;
    for (const preferred of ["kindera.vrm", "lily.vrm", "kaldera.vrm"]) {
      if (existsSync(join(d, preferred))) return preferred;
    }
  }
  return "";
}
function avatarBinaryAsset(filename: string): Buffer | null {
  const candidates = [
    join(__dirname_resolved, "..", "files", "avatar", filename),
    join(__dirname_resolved, "..", "..", "files", "avatar", filename),
    join(process.cwd(), "files", "avatar", filename),
  ];
  for (const p of candidates) {
    if (existsSync(p)) return readFileSync(p);
  }
  return null;
}

function avatarModel(filename: string): Buffer | null {
  const candidates = [
    join(__dirname_resolved, "..", "files", "avatar", "models", filename),
    join(__dirname_resolved, "..", "..", "files", "avatar", "models", filename),
    join(process.cwd(), "files", "avatar", "models", filename),
  ];
  for (const p of candidates) {
    if (existsSync(p)) {
      try { return readFileSync(p); } catch { /* try next */ }
    }
  }
  return null;
}

export function startBodyServer(port: number): void {
  if (!port || port < 1) return;

  const server = createServer((req: IncomingMessage, res: ServerResponse) => {
    const url = (req.url || "/").split("?")[0];

    if (url === "/web") {
      res.writeHead(302, { Location: "/web/" });
      res.end();
      return;
    }

    if (url.startsWith("/web/")) {
      const rel = url.slice("/web/".length) || "index.html";
      if (rel.includes("..") || !/^[A-Za-z0-9._/-]+$/.test(rel)) {
        res.writeHead(400, { "Content-Type": "text/plain" });
        res.end("bad path");
        return;
      }
      const candidates = [
        join(__dirname_resolved, "..", "files", "web", rel),
        join(__dirname_resolved, "..", "..", "files", "web", rel),
        join(process.cwd(), "files", "web", rel),
      ];
      let foundPath = "";
      for (const p of candidates) {
        if (existsSync(p)) { foundPath = p; break; }
      }
      if (!foundPath && rel.startsWith("models/")) {
        const mBuf = avatarModel(rel.slice("models/".length));
        if (mBuf) {
          res.writeHead(200, {
            "Content-Type": "model/gltf-binary",
            "Content-Length": String(mBuf.byteLength),
            "Cache-Control": "public, max-age=3600",
          });
          res.end(req.method === "HEAD" ? undefined : mBuf);
          return;
        }
      }
      if (!foundPath) {
        res.writeHead(404, { "Content-Type": "text/plain" });
        res.end("web asset not found");
        return;
      }
      const ext = foundPath.split(".").pop()?.toLowerCase() || "";
      const mimeMap: Record<string, string> = {
        html: "text/html; charset=utf-8",
        mjs: "text/javascript; charset=utf-8",
        js: "text/javascript; charset=utf-8",
        json: "application/json; charset=utf-8",
        svg: "image/svg+xml",
        ico: "image/x-icon",
        vrm: "model/gltf-binary",
        glb: "model/gltf-binary",
        wgsl: "text/plain; charset=utf-8",
        sel: "text/plain; charset=utf-8",
        npz: "application/octet-stream",
      };
      if (req.method === "HEAD") {
        res.writeHead(200, { "Content-Type": mimeMap[ext] || "application/octet-stream", "Cache-Control": "no-store" });
        res.end();
        return;
      }
      res.writeHead(200, { "Content-Type": mimeMap[ext] || "application/octet-stream", "Cache-Control": "no-store" });
      res.end(readFileSync(foundPath));
      return;
    }

    if (url === "/" || url === "/index.html") {
      res.writeHead(200, { "Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store" });
      res.end(avatarHtml("index.html"));
      return;
    }

    if (url === "/weights" || url === "/weights.html") {
      res.writeHead(200, { "Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store" });
      res.end(avatarHtml("weights.html"));
      return;
    }

    if (url === "/weights/catalog" && req.method === "GET") {
      proxyBigBabyTalkGet("/weights/catalog", res);
      return;
    }

    if (url === "/context/state" && req.method === "GET") {
      void (async () => {
        const base = (process.env.KINDERA_BIGBABYTALK_URL || "http://127.0.0.1:8421/v1").replace(/\/+$/, "");
        let modelCtx: Record<string, unknown> = { ok: false };
        try {
          const r = await fetch(`${base}/context`);
          if (r.ok) modelCtx = (await r.json()) as Record<string, unknown>;
        } catch { /* fallback below */ }
        let socialObj: unknown = null;
        for (const sp of [
          join(__dirname_resolved, "python", "textarena", "lily_social_state.json"),
          join(__dirname_resolved, "..", "python", "textarena", "lily_social_state.json"),
          join(process.cwd(), "src", "python", "textarena", "lily_social_state.json"),
        ]) {
          if (existsSync(sp)) {
            try { socialObj = JSON.parse(readFileSync(sp, "utf-8")); break; } catch { /* ignore */ }
          }
        }
        let samLilyStateObj: unknown = null;
        for (const dp of [
          join(__dirname_resolved, "python", "textarena", "sam_lily_persistent_state.json"),
          join(__dirname_resolved, "..", "python", "textarena", "sam_lily_persistent_state.json"),
          join(process.cwd(), "src", "python", "textarena", "sam_lily_persistent_state.json"),
        ]) {
          if (existsSync(dp)) {
            try { samLilyStateObj = JSON.parse(readFileSync(dp, "utf-8")); break; } catch { /* ignore */ }
          }
        }
        const chatSt = chatPlayer.getState();
        res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
        res.end(JSON.stringify({
          ok: true,
          activeGameMode,
          session: currentGameState(),
          chatState: chatSt,
          socialMemory: socialObj,
          samLilyPersistentState: samLilyStateObj,
          eyeHasFrame: !!EyeStore.latest(),
          modelContext: modelCtx,
        }));
      })();
      return;
    }

    if (url === "/weights/slice" && req.method === "GET") {
      const qs = (req.url || "").includes("?") ? "?" + (req.url || "").split("?").slice(1).join("?") : "";
      proxyBigBabyTalkGet(`/weights/slice${qs}`, res);
      return;
    }

    if (url === "/weights/sparse_network" && req.method === "GET") {
      const qs = (req.url || "").includes("?") ? "?" + (req.url || "").split("?").slice(1).join("?") : "";
      proxyBigBabyTalkGet(`/weights/sparse_network${qs}`, res);
      return;
    }

    if (url === "/weights/concept_probe" && req.method === "GET") {
      const qs = (req.url || "").includes("?") ? "?" + (req.url || "").split("?").slice(1).join("?") : "";
      proxyBigBabyTalkGet(`/weights/concept_probe${qs}`, res);
      return;
    }

    if (url === "/weights/concept_probe" && req.method === "POST") {
      proxyBigBabyTalkPost("/weights/concept_probe", req, res, () => {
        void fetchAndBroadcastMechInterp();
      });
      return;
    }

    if (url === "/weights/concept_steer" && req.method === "POST") {
      proxyBigBabyTalkPost("/weights/concept_steer", req, res, () => {
        void fetchAndBroadcastMechInterp();
      });
      return;
    }

    if (url === "/weights/paint" && req.method === "POST") {
      proxyBigBabyTalkPost("/weights/paint", req, res);
      return;
    }

    if (url === "/weights/filter" && req.method === "POST") {
      proxyBigBabyTalkPost("/weights/filter", req, res, () => {
        void fetchAndBroadcastMechInterp();
      });
      return;
    }

    if (url === "/weights/revert" && req.method === "POST") {
      proxyBigBabyTalkPost("/weights/revert", req, res, () => {
        void fetchAndBroadcastMechInterp();
      });
      return;
    }

    if (url === "/diloco/status" && req.method === "GET") {
      res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
      res.end(JSON.stringify(publicDiLoCoHub.getStatus()));
      return;
    }

    if (url === "/diagnostics/state" && req.method === "GET") {
      const kinderaRoot = join(__dirname_resolved, "..");
      const candidatePaths = [
        process.env.KINDERA_DILOCO_PROGRESS_JSON || "",
        join(kinderaRoot, "..", "hypercloned_lily_1730m_L1024", "diloco_mac_metal", "diloco_big_lily_progress.json"),
        join(kinderaRoot, "..", "hypercloned_lily_382m_L512", "diloco_dual_metal_cuda", "diloco_big_lily_progress.json"),
        join(kinderaRoot, "diloco_big_lily_progress.json"),
      ].filter(Boolean);
      let dilocoData: Record<string, unknown> | null = null;
      let dilocoPath: string | null = null;
      for (const p of candidatePaths) {
        try {
          if (existsSync(p)) {
            dilocoData = JSON.parse(readFileSync(p, "utf8")) as Record<string, unknown>;
            dilocoPath = p;
            break;
          }
        } catch {
          // ignore mid-write race and try next or retry on next poll
        }
      }
      res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
      res.end(JSON.stringify({
        ok: true,
        mode: "server",
        timestamp: Date.now(),
        cotEnabled: isGlobalCotEnabled(),
        activeGameMode,
        dilocoPath: dilocoPath ? dilocoPath.split("/").slice(-3).join("/") : null,
        diloco: dilocoData,
        publicSwarm: publicDiLoCoHub.getStatus(),
        mech: bodyStream.latestMech(),
        game: currentGameState(),
      }));
      return;
    }

    if (url === "/config") {
      // Auto-load shipped VRM human face (`kaldera.vrm` / `kindera.vrm`) by default unless
      // KINDERA_AVATAR_MODEL / KALDERA_AVATAR_MODEL is set to "none" / "primitive".
      const rawEnv = (process.env.KINDERA_AVATAR_MODEL || process.env.KALDERA_AVATAR_MODEL || "").trim();
      const chosen = (rawEnv === "none" || rawEnv === "primitive")
        ? ""
        : (rawEnv || defaultAvatarModelFilename());
      const avatarModel = /^[A-Za-z0-9._-]+\.(vrm|glb)$/.test(chosen) ? `/models/${chosen}` : null;
      res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
      res.end(JSON.stringify({
        bootId: SERVER_BOOT_ID,
        avatarModel,
        localTtsAvailable: !!detectMacVoice(),
        voiceName: detectMacVoice() || null,
        refereeMuted: bodyStream.isRefereeMuted(),
        autoFlushKvOnSleep: getAutoFlushKvOnSleep(),
        cotEnabled: isGlobalCotEnabled(),
        activeGameMode,
        trainAll: {
          running: trainAllRunning,
          stage: trainAllStage,
          completedStages: trainAllCompletedStages,
          totalStages: trainAllTotalStages,
          gamesZipped: trainAllGamesZipped,
        },
        game: currentGameState(),
        mech: bodyStream.latestMech(),
      }));
      return;
    }

    if (url === "/music/tracks" || url === "/music/tracks.json") {
      const musicDirs = [
        join(__dirname_resolved, "..", "files", "avatar", "music"),
        join(__dirname_resolved, "..", "..", "files", "avatar", "music"),
        join(process.cwd(), "files", "avatar", "music"),
      ];
      let files: string[] = [];
      for (const dir of musicDirs) {
        if (existsSync(dir)) {
          try {
            files = readdirSync(dir)
              .filter((f) => /^[A-Za-z0-9._-]+\.mp3$/i.test(f))
              .sort();
            if (files.length > 0) break;
          } catch {}
        }
      }
      const tracks = files.map((f) => ({
        url: `/music/${f}`,
        title: f
          .replace(/\.mp3$/i, "")
          .replace(/^\d+[_-]+/, "")
          .replace(/[_-]+/g, " ")
          .replace(/\b\w/g, (c) => c.toUpperCase()),
      }));
      // Merge external CDN / Hugging Face tracks from avatar/music/tracks.json when local MP3 isn't already listed
      for (const manifestDir of musicDirs) {
        const mf = join(manifestDir, "tracks.json");
        if (existsSync(mf)) {
          try {
            const parsed = JSON.parse(readFileSync(mf, "utf-8"));
            if (Array.isArray(parsed?.tracks)) {
              const seenTitles = new Set(tracks.map((t) => t.title.toLowerCase()));
              for (const rt of parsed.tracks) {
                if (rt?.url && rt?.title && !seenTitles.has(String(rt.title).toLowerCase())) {
                  tracks.push({ url: String(rt.url), title: String(rt.title) });
                }
              }
            }
            break;
          } catch {}
        }
      }
      if (avatarBinaryAsset("hair_trigger_lyria.mp3")) {
        tracks.push({ url: "/hair_trigger_lyria.mp3", title: "Hair Trigger Theme" });
      }
      res.writeHead(200, { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store" });
      res.end(JSON.stringify({ ok: true, tracks }));
      return;
    }

    if (url.startsWith("/music/") && url.endsWith(".mp3")) {
      const fname = url.slice("/music/".length);
      if (!/^[A-Za-z0-9._-]+\.mp3$/i.test(fname)) {
        res.writeHead(400, { "Content-Type": "text/plain" });
        res.end("invalid track filename");
        return;
      }
      const data = avatarBinaryAsset(join("music", fname));
      if (!data) {
        res.writeHead(404, { "Content-Type": "text/plain" });
        res.end("track not found");
        return;
      }
      res.writeHead(200, { "Content-Type": "audio/mpeg", "Cache-Control": "public, max-age=300" });
      res.end(data);
      return;
    }

    if (url === "/hair_trigger_lyria.mp3") {
      const data = avatarBinaryAsset("hair_trigger_lyria.mp3");
      if (!data) {
        res.writeHead(204, { "Cache-Control": "no-store" });
        res.end();
        return;
      }
      res.writeHead(200, { "Content-Type": "audio/mpeg", "Cache-Control": "no-store" });
      res.end(data);
      return;
    }

    if (url === "/sel_ballistics_webgl.js") {
      const data = avatarBinaryAsset("sel_ballistics_webgl.js");
      if (!data) {
        res.writeHead(404, { "Content-Type": "text/plain" });
        res.end("sel_ballistics_webgl.js not found");
        return;
      }
      res.writeHead(200, { "Content-Type": "application/javascript; charset=utf-8", "Cache-Control": "no-store" });
      res.end(data);
      return;
    }

    if (url === "/favicon.svg" || url === "/favicon.ico" || url === "/logo.png") {
      const fname = url === "/favicon.svg" ? "favicon.svg" : (url === "/logo.png" ? "logo.png" : "favicon.ico");
      const data = avatarBinaryAsset(fname);
      if (!data) {
        res.writeHead(404, { "Content-Type": "text/plain" });
        res.end("asset not found");
        return;
      }
      const ctype = url === "/favicon.svg" ? "image/svg+xml" : (url === "/logo.png" ? "image/png" : "image/x-icon");
      res.writeHead(200, { "Content-Type": ctype, "Cache-Control": "public, max-age=3600" });
      res.end(data);
      return;
    }

    if (url.startsWith("/models/")) {
      const filename = url.slice("/models/".length);
      if (!/^[A-Za-z0-9._-]+\.(vrm|glb)$/.test(filename)) {
        res.writeHead(400, { "Content-Type": "text/plain" });
        res.end("bad model filename");
        return;
      }
      const data = avatarModel(filename);
      if (!data) {
        res.writeHead(404, { "Content-Type": "text/plain" });
        res.end("model not found");
        return;
      }
      res.writeHead(200, { "Content-Type": "model/gltf-binary", "Cache-Control": "public, max-age=3600" });
      res.end(data);
      return;
    }

    if (url === "/stream") {
      res.writeHead(200, {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-store",
        Connection: "keep-alive",
        "Access-Control-Allow-Origin": "*",
      });
      res.write("retry: 1000\n\n");
      try { res.write(`event: boot\ndata: ${JSON.stringify({ bootId: SERVER_BOOT_ID })}\n\n`); } catch { /* ignore */ }
      const send = (state: unknown) => {
        try { res.write(`data: ${JSON.stringify(state)}\n\n`); } catch { /* client gone */ }
      };
      const sendSpeech = (payload: { text: string; speaker: VoiceSpeaker }) => {
        try { res.write(`event: speak\ndata: ${JSON.stringify(payload)}\n\n`); } catch { /* client gone */ }
      };
      const sendThought = (payload: { text: string; durationMs: number; active: boolean }) => {
        try { res.write(`event: thought\ndata: ${JSON.stringify(payload)}\n\n`); } catch { /* client gone */ }
      };
      const sendGame = (gameState: unknown) => {
        try { res.write(`event: game\ndata: ${JSON.stringify(gameState)}\n\n`); } catch { /* client gone */ }
      };
      const sendMech = (mechState: unknown) => {
        try { res.write(`event: mech\ndata: ${JSON.stringify(mechState)}\n\n`); } catch { /* client gone */ }
      };
      const unsubscribe = bodyStream.subscribe(send);
      const unsubscribeSpeech = bodyStream.subscribeSpeech(sendSpeech);
      const unsubscribeThought = bodyStream.subscribeThought(sendThought);
      const unsubscribeGame = bodyStream.subscribeGame(sendGame);
      const unsubscribeMech = bodyStream.subscribeMech(sendMech);
      if (!bodyStream.latestMech()) {
        void fetchAndBroadcastMechInterp();
      }
      const pingTimer = setInterval(() => { try { res.write(": ping\n\n"); } catch { /* ignore */ } }, 15000);
      pingTimer.unref?.();
      req.on("close", () => {
        clearInterval(pingTimer);
        unsubscribe();
        unsubscribeSpeech();
        unsubscribeThought();
        unsubscribeGame();
        unsubscribeMech();
        resetBrowserVoiceClaimsIfNoClients(bodyStream.subscriberCount());
      });
      return;
    }

    // Zero-API local TTS WAV endpoint (`Ava (Premium)` for Lily, `Daniel` for Narrator/Referee, `Reed` for Sam)
    if (url === "/tts" && req.method === "POST") {
      let body = "";
      req.on("data", (c: Buffer) => { body += c; if (body.length > 16384) req.destroy(); });
      req.on("end", async () => {
        try {
          const { text, rate, speaker } = JSON.parse(body || "{}");
          const spk: VoiceSpeaker =
            speaker === "narrator"
              ? "narrator"
              : speaker === "sam"
                ? "sam"
                : speaker === "twin"
                  ? "twin"
                  : speaker === "lily_thought"
                    ? "lily_thought"
                    : "lily";
          const baseWpm = spk === "narrator" ? 196 : spk === "sam" ? 192 : spk === "twin" ? 198 : spk === "lily_thought" ? 178 : 188;
          const rateWpm = typeof rate === "number" ? Math.round(baseWpm * rate) : baseWpm;
          const wav = await synthesizeLocalWav(String(text || ""), rateWpm, spk);
          if (!wav) {
            res.writeHead(503, { "Content-Type": "text/plain" });
            res.end("local TTS unavailable");
            return;
          }
          res.writeHead(200, {
            "Content-Type": "audio/wav",
            "Content-Length": wav.length,
            "Cache-Control": "no-store",
          });
          res.end(wav);
        } catch {
          res.writeHead(400, { "Content-Type": "text/plain" });
          res.end("bad tts request");
        }
      });
      return;
    }

    // Browser WebAudio handoff so Node mutes direct host `say` once browser audio is unlocked (zero echo)
    if (url === "/voice/claimed" && req.method === "POST") {
      let body = "";
      req.on("data", (c: Buffer) => { body += c; if (body.length > 2048) req.destroy(); });
      req.on("end", () => {
        try {
          const { claimed } = JSON.parse(body || "{}");
          setBrowserVoiceClaimed(!!claimed);
          res.writeHead(200, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ ok: true, claimed: !!claimed }));
        } catch {
          res.writeHead(400, { "Content-Type": "text/plain" });
          res.end("bad request");
        }
      });
      return;
    }

    if (url === "/voice/referee" && req.method === "POST") {
      let body = "";
      req.on("data", (c: Buffer) => { body += c; if (body.length > 2048) req.destroy(); });
      req.on("end", () => {
        try {
          const { muted } = JSON.parse(body || "{}");
          bodyStream.setRefereeMuted(!!muted);
          if (muted) {
            stopHostSpeech();
            arenaPlayer.nudgeAutoStepIfRefereeMuted();
            zorkPlayer.nudgeAutoStepIfRefereeMuted();
          }
          res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
          res.end(JSON.stringify({ ok: true, refereeMuted: bodyStream.isRefereeMuted() }));
        } catch {
          res.writeHead(400, { "Content-Type": "text/plain" });
          res.end("bad request");
        }
      });
      return;
    }

    // Live Mechanistic Interpretability endpoints (`W`, `A`, `Attn`, `ΔW` & Anchor Reset)
    if (url === "/mech/state" && req.method === "GET") {
      void (async () => {
        const latest = bodyStream.latestMech() || (await fetchAndBroadcastMechInterp());
        res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
        res.end(JSON.stringify(latest || { ok: false }));
      })();
      return;
    }

    if (url === "/mech/reset" && req.method === "POST") {
      void (async () => {
        const snapped = await resetLiveWeightsToAnchor();
        res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
        res.end(JSON.stringify(snapped || { ok: false }));
      })();
      return;
    }

    if (url === "/proprioception" && (req.method === "GET" || req.method === "POST")) {
      if (req.method === "GET") {
        res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
        res.end(JSON.stringify({ ok: true, proprioception: bodyStream.latestProprioception() }));
        return;
      }
      let body = "";
      req.on("data", (c: Buffer) => { body += c; if (body.length > 8192) req.destroy(); });
      req.on("end", () => {
        try {
          const p = JSON.parse(body || "{}");
          const radOrNum = (v: unknown, fb = 0): number => {
            const n = Number(v);
            return Number.isFinite(n) ? Math.round(n * 10) / 10 : fb;
          };
          const posture = String(p.posture || "hands_down").slice(0, 48);
          const gesture = String(p.gesture || posture).slice(0, 48);
          const bpm = radOrNum(p.breathsPerMin, 13.0);
          const spineLean = radOrNum(p.spineLeanDeg, 0);
          const hipShift = radOrNum(p.hipShiftDeg, 0);
          const headP = radOrNum(p.headPitchDeg, 0);
          const headR = radOrNum(p.headRollDeg, 0);
          const headY = radOrNum(p.headYawDeg, 0);
          const gazeH = radOrNum(p.gazeHorizDeg, 0);
          const gazeV = radOrNum(p.gazeVertDeg, 0);
          const lElb = radOrNum(p.leftElbowDeg, 8);
          const rElb = radOrNum(p.rightElbowDeg, 10);
          const lOpen = radOrNum(p.leftHandOpenPct, 78);
          const rOpen = radOrNum(p.rightHandOpenPct, 78);
          const mOpen = radOrNum(p.mouthOpenPct, 0);
          const predErr = radOrNum(p.predictionErrorDeg, 0);
          const vec = Array.isArray(p.spindleVector)
            ? p.spindleVector.slice(0, 16).map((x: unknown) => Math.round(Number(x || 0) * 1000) / 1000)
            : [];
          const summary =
            `posture=${posture}, breath=${bpm}bpm, spine=${spineLean >= 0 ? "+" : ""}${spineLean}deg, ` +
            `hips=${hipShift >= 0 ? "+" : ""}${hipShift}deg, head=(pitch ${headP}deg, tilt ${headR}deg, yaw ${headY}deg), ` +
            `gaze=(${gazeH}deg, ${gazeV}deg), elbows=(L ${lElb}deg, R ${rElb}deg), palms=(L ${lOpen}%, R ${rOpen}%), ` +
            `mouth=${mOpen}%, motor_err=${predErr}deg`;
          const snap: ProprioceptiveSpindleState = {
            ts: Date.now(),
            posture,
            gesture,
            breathsPerMin: bpm,
            spineLeanDeg: spineLean,
            hipShiftDeg: hipShift,
            headPitchDeg: headP,
            headRollDeg: headR,
            headYawDeg: headY,
            gazeHorizDeg: gazeH,
            gazeVertDeg: gazeV,
            leftElbowDeg: lElb,
            rightElbowDeg: rElb,
            leftHandOpenPct: lOpen,
            rightHandOpenPct: rOpen,
            mouthOpenPct: mOpen,
            predictionErrorDeg: predErr,
            spindleVector: vec,
            summary,
          };
          bodyStream.publishProprioception(snap);
          if (vec.length > 0) {
            const bbtBase = (process.env.KINDERA_BIGBABYTALK_URL || "http://127.0.0.1:8421/v1").replace(/\/+$/, "");
            void fetch(`${bbtBase}/proprioception/step`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ spindle_vector: vec, posture }),
              signal: AbortSignal.timeout(900),
            }).catch(() => {});
          }
          res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
          res.end(JSON.stringify({ ok: true }));
        } catch {
          res.writeHead(400, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ ok: false }));
        }
      });
      return;
    }

    if (url === "/mech/impact-tracking" && req.method === "POST") {
      let body = "";
      req.on("data", (c: Buffer) => { body += c; if (body.length > 4096) req.destroy(); });
      req.on("end", async () => {
        try {
          const parsed = JSON.parse(body || "{}");
          const snapped = await setImpactTrackingEnabled(Boolean(parsed.enabled), Boolean(parsed.reset_counters));
          res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
          res.end(JSON.stringify(snapped || { ok: false }));
        } catch (err: unknown) {
          res.writeHead(400, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ ok: false, error: err instanceof Error ? err.message : String(err) }));
        }
      });
      return;
    }

    // Live MIT Games (`Zork I` + `TextArena` dual-speed Turbo Zip & Voiced Showcase)
    if (url === "/voice/volume" && (req.method === "POST" || req.method === "GET")) {
      if (req.method === "GET") {
        res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
        res.end(JSON.stringify({ ok: true, volume: getHostMasterVolume() }));
        return;
      }
      let body = "";
      req.on("data", (c: Buffer) => { body += c; if (body.length > 2048) req.destroy(); });
      req.on("end", () => {
        try {
          const parsed = body.trim() ? JSON.parse(body) : {};
          const volume = setHostMasterVolume(Number(parsed.volume ?? 0.45));
          res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
          res.end(JSON.stringify({ ok: true, volume }));
        } catch {
          res.writeHead(400, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ ok: false }));
        }
      });
      return;
    }

    if (url === "/game/state" && req.method === "GET") {
      res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
      res.end(JSON.stringify(currentGameState()));
      return;
    }

    if (url === "/game/action" && req.method === "POST") {
      let body = "";
      req.on("data", (c: Buffer) => { body += c; if (body.length > 8192) req.destroy(); });
      req.on("end", async () => {
        try {
          const { action, hint, mode, episodes, durationSec, reward, includeCode, partner } = JSON.parse(body || "{}");
          if (partner === "human" || partner === "nontwin_llm") {
            await arenaPlayer.setCoopPartner(partner as CoopPartnerMode);
          }
          if (
            mode === "chat" ||
            mode === "zork" ||
            VALID_ARENA_MODES.has(mode as ArenaGameKey) ||
            VALID_CORPUS_MODES.has(mode as CorpusModeKey)
          ) {
            if (mode !== activeGameMode) {
              // Lock SSE stream to the newly selected mode immediately so zero stale old-game packets can ever leak!
              activeGameMode = mode as "chat" | "zork" | ArenaGameKey | CorpusModeKey;
              bodyStream.setActiveModeFilter(activeGameMode);
              zorkPlayer.setAutoPlay(false, false);
              arenaPlayer.setAutoPlay(false, 600, false);
              corpusPlayer.stop();
            }
          }

          if (forcedSleepActive && (action === "send" || action === "step" || action === "auto" || action === "turbo")) {
            forcedSleepActive = false;
            bodyStream.publish({
              t: Date.now(),
              idle: false,
              sleeping: false,
              dominant: "curiosity",
              gaze: "you",
              affect: { curiosity: 0.65, calm: 0.40 },
              head: { tilt: "level", degrees: 4 },
              breath: { periodMs: 3600 },
            });
          }
          let st: unknown = currentGameState();
          if (activeGameMode === "chat") {
            if (action === "send" || (action === "step" && typeof hint === "string" && hint.trim())) {
              st = await chatPlayer.send(String(hint || ""));
            } else if (action === "reset" || action === "clear") {
              st = chatPlayer.clear(false);
            } else if (action === "feedback") {
              st = await chatPlayer.applyFeedback(typeof reward === "number" ? reward : 2.0);
            } else {
              st = chatPlayer.getState();
              bodyStream.publishGame(st);
            }
          } else if (activeGameMode === "zork") {
            if (action === "start") {
              st = await zorkPlayer.start(true);
            } else if (action === "switch") {
              st = await zorkPlayer.start(false);
            } else if (action === "reset") {
              st = await zorkPlayer.reset();
            } else if (action === "auto") {
              await zorkPlayer.start(false);
              st = zorkPlayer.setAutoPlay(true);
            } else if (action === "pause") {
              st = zorkPlayer.setAutoPlay(false);
            } else if (action === "set_partner") {
              st = await arenaPlayer.setCoopPartner(partner === "human" ? "human" : "nontwin_llm");
            } else if (action === "step") {
              st = await zorkPlayer.step(typeof hint === "string" ? hint : undefined);
            } else if (action === "turbo") {
              st = await zorkPlayer.turboZip(typeof episodes === "number" ? episodes : 500, true);
            }
          } else if (VALID_CORPUS_MODES.has(activeGameMode as CorpusModeKey)) {
            const cKey = activeGameMode as CorpusModeKey;
            const reqDur =
              typeof durationSec === "number"
                ? durationSec
                : typeof episodes === "number"
                  ? episodes
                  : 30;
            if (action === "switch" || action === "start" || action === "auto") {
              st = await corpusPlayer.selectCorpus(cKey);
            } else if (action === "set_partner") {
              st = await arenaPlayer.setCoopPartner(partner === "human" ? "human" : "nontwin_llm");
            } else if (action === "step") {
              st = await corpusPlayer.stepOnePassage(cKey);
            } else if (action === "turbo" || action === "train_time") {
              st = await corpusPlayer.trainForDuration(reqDur, cKey);
            } else if (action === "pause" || action === "stop") {
              st = corpusPlayer.stop();
            } else if (action === "toggle_code") {
              const nextInc = typeof includeCode === "boolean" ? includeCode : !corpusPlayer.getState().includeCode;
              st = await corpusPlayer.setIncludeCode(nextInc);
            } else if (action === "reset") {
              corpusPlayer.stop();
              st = await corpusPlayer.selectCorpus(cKey);
            } else {
              st = corpusPlayer.getState();
            }
          } else {
            const arenaKey: ArenaGameKey = activeGameMode as ArenaGameKey;
            if (action === "start" || action === "reset") {
              st = await arenaPlayer.start(arenaKey, true);
            } else if (action === "switch") {
              st = await arenaPlayer.start(arenaKey, false);
            } else if (action === "auto") {
              const refMuted = bodyStream.isRefereeMuted();
              let firstDelay = refMuted ? 60 : 500;
              const cur = arenaPlayer.getState();
              if (!cur.active || cur.gameKey !== arenaKey || cur.done) {
                const booted = await arenaPlayer.start(arenaKey, !refMuted, false);
                firstDelay = refMuted ? 60 : Math.max(2400, (booted.transcript[0]?.text?.length || 60) * 42);
              } else if (cur.moves === 0 && cur.transcript[0]?.text && !refMuted) {
                bodyStream.publishSpeech(cur.transcript[0].text, "narrator");
                firstDelay = Math.max(2400, cur.transcript[0].text.length * 42);
              }
              st = arenaPlayer.setAutoPlay(true, firstDelay);
            } else if (action === "pause") {
              st = arenaPlayer.setAutoPlay(false);
            } else if (action === "set_partner") {
              st = await arenaPlayer.setCoopPartner(partner === "human" ? "human" : "nontwin_llm");
            } else if (action === "step") {
              st = await arenaPlayer.step(typeof hint === "string" ? hint : undefined);
            } else if (action === "turbo") {
              st = await arenaPlayer.turboZip(typeof episodes === "number" ? episodes : 500, arenaKey, true);
            }
          }
          res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
          res.end(JSON.stringify(st));
        } catch (e: unknown) {
          res.writeHead(500, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ error: e instanceof Error ? e.message : String(e) }));
        }
      });
      return;
    }

    if (url === "/motor/pose" && req.method === "POST") {
      let body = "";
      req.on("data", (c: Buffer) => { body += c; if (body.length > 4096) req.destroy(); });
      req.on("end", async () => {
        try {
          const parsed = body.trim() ? JSON.parse(body) : {};
          const gesture = String(parsed.gesture || "wave_right_hand").trim() as VoluntaryGestureKey;
          const cue = String(parsed.cue || gesture.replace(/_/g, " ")).trim();
          const motorRes = await queryOrTrainBackendMotor({
            cueText: cue,
            targetGesture: gesture,
            reward: Number(parsed.reward ?? 3.0),
          });
          if (gesture && gesture !== "hold_still") {
            bodyStream.publish({
              t: Date.now(),
              idle: false,
              sleeping: false,
              dominant: "joy",
              gaze: gesture === "close_eyes" ? "inward" : "you",
              affect: { joy: 0.72, curiosity: 0.55 },
              head: { tilt: gesture === "bow_head" ? "bowed" : "level", degrees: gesture === "bow_head" ? 10 : 3 },
              breath: { periodMs: 3700 },
              gesture,
              posture: GESTURE_POSTURE_LABELS[gesture] || gesture.replace(/_/g, " "),
            });
          }
          void fetchAndBroadcastMechInterp();
          res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
          res.end(JSON.stringify({ ok: true, gesture, motor_readout: motorRes }));
        } catch (e: unknown) {
          res.writeHead(400, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ ok: false, error: e instanceof Error ? e.message : String(e) }));
        }
      });
      return;
    }

    if ((url === "/checkpoint/list" || url === "/checkpoint/swap") && (req.method === "GET" || req.method === "POST")) {
      const ckptDir = [
        process.env.KINDERA_CHECKPOINT_DIR || "",
        join(__dirname_resolved, "..", "..", "..", "overnight_lily_checkpoints"),
        join(__dirname_resolved, "..", "..", "overnight_lily_checkpoints"),
      ].find((d) => d && existsSync(d)) || join(__dirname_resolved, "..", "..", "..", "overnight_lily_checkpoints");
      const base = (process.env.KINDERA_BIGBABYTALK_URL || "http://127.0.0.1:8421/v1").replace(/\/+$/, "");
      const resolveLocalTiers = () => {
        const out: Array<{ key: string; label: string; path: string }> = [];
        const addIfExists = (key: string, label: string, relFile: string) => {
          const full = join(ckptDir, relFile);
          if (existsSync(full)) out.push({ key, label, path: full });
        };
        addIfExists("1.6b", "👑 Biggest-Lily 1.61B (Top-of-the-Line GRPO)", "rung2_1630m_biggest_lily_phase2_gt_grpo_step800_lily_phase2_gt_grpo_1630m_bf16.npz");
        if (existsSync(ckptDir)) {
          const gen2Big = readdirSync(ckptDir)
            .filter((f) => /^gen2_rung2_1630m_biggest_lily_.*\.npz$/.test(f))
            .sort((a, b) => {
              const sa = Number((/step(\d+)/.exec(a) || [])[1] || 0);
              const sb = Number((/step(\d+)/.exec(b) || [])[1] || 0);
              return sb - sa;
            });
          if (gen2Big[0]) {
            const stNum = (/step(\d+)/.exec(gen2Big[0]) || [])[1] || "latest";
            addIfExists("1.6b_gen2", `👑 Biggest-Lily 1.61B (Gen-2 Step ${stNum})`, gen2Big[0]);
          }
        }
        addIfExists("382m", "🧠 Hyper-Lily 382M (Fluent English)", "stage1b_382m_deep_english_step1200_lily_stage1_best_382m_f32.npz");
        addIfExists("warm85m", "✨ Clean Polished 85M (Scrubbed + Grounded)", "warm_clean_85m_f32.npz");
        addIfExists("gen1", "🕰️ Gen-1 Baseline 84.3M (Fluent)", "stage1a_85m_joint_step800_lily_stage1_85m_f32.npz");
        addIfExists("84m", "🤗 Gen-2 Sawtooth 85.2M", "gen2_85m_little_lily_phase2_gt_grpo_step400_lily_gen2_little_85m_f32.npz");
        return out;
      };

      if (url === "/checkpoint/list" || req.method === "GET") {
        (async () => {
          const tiers = resolveLocalTiers();
          let activePath = "";
          let activeParams = 0;
          try {
            const hr = await fetch(`${base.replace(/\/v1$/, "")}/health`, { signal: AbortSignal.timeout(1500) });
            if (hr.ok) {
              const hj = (await hr.json()) as { checkpoint_path?: string; parameters?: number };
              activePath = String(hj.checkpoint_path || "");
              activeParams = Number(hj.parameters || 0);
            }
          } catch { /* ignore */ }
          const matched = tiers.find((t) => activePath && activePath.endsWith(t.path.split("/").pop() || "__none__"));
          res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
          res.end(JSON.stringify({ ok: true, tiers, activeKey: matched?.key || "", activePath, activeParams }));
        })();
        return;
      }

      let body = "";
      req.on("data", (c: Buffer) => { body += c; if (body.length > 4096) req.destroy(); });
      req.on("end", async () => {
        try {
          const parsed = body.trim() ? JSON.parse(body) : {};
          const tiers = resolveLocalTiers();
          const chosen = tiers.find((t) => t.key === parsed.tier);
          const npzPath = String(parsed.npz_path || chosen?.path || "").trim();
          if (!npzPath) {
            res.writeHead(400, { "Content-Type": "application/json" });
            res.end(JSON.stringify({ ok: false, error: "Unknown checkpoint tier or missing npz_path" }));
            return;
          }
          const r = await fetch(`${base}/checkpoint/swap`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ npz_path: npzPath }),
          });
          const data = (await r.json()) as Record<string, unknown>;
          void fetchAndBroadcastMechInterp();
          bodyStream.publishGame(currentGameState());
          res.writeHead(r.ok ? 200 : 400, { "Content-Type": "application/json", "Cache-Control": "no-store" });
          res.end(JSON.stringify({ ok: r.ok, tier: chosen?.key || "custom", label: chosen?.label || npzPath, ...data }));
        } catch (err: unknown) {
          res.writeHead(500, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ ok: false, error: err instanceof Error ? err.message : String(err) }));
        }
      });
      return;
    }

    if (url === "/temperature" && req.method === "POST") {
      let body = "";
      req.on("data", (c: Buffer) => { body += c; if (body.length > 4096) req.destroy(); });
      req.on("end", async () => {
        try {
          const parsed = body.trim() ? JSON.parse(body) : {};
          if ("cot_enabled" in parsed) {
            setGlobalCotEnabled(Boolean(parsed.cot_enabled));
          }
          const base = (process.env.KINDERA_BIGBABYTALK_URL || "http://127.0.0.1:8421/v1").replace(/\/+$/, "");
          let upstream: Record<string, unknown> = { ok: true };
          if ("temperature" in parsed || "include_code" in parsed || "force_cpu" in parsed) {
            try {
              const r = await fetch(`${base}/corpora/settings`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(parsed),
              });
              if (r.ok) upstream = (await r.json()) as Record<string, unknown>;
            } catch { /* ignore if :8421 offline */ }
          }
          res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
          res.end(JSON.stringify({ ...upstream, ok: true, cot_enabled: isGlobalCotEnabled() }));
        } catch {
          res.writeHead(400, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ ok: false }));
        }
      });
      return;
    }

    if (url === "/system-prompt" && (req.method === "GET" || req.method === "POST")) {
      if (req.method === "GET") {
        res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
        res.end(JSON.stringify({ ok: true, systemPrompt: getSystemPrompt(), defaultSystemPrompt: DEFAULT_SYSTEM_PROMPT }));
        return;
      }
      let body = "";
      req.on("data", (c: Buffer) => { body += c; if (body.length > 8192) req.destroy(); });
      req.on("end", () => {
        try {
          const parsed = body.trim() ? JSON.parse(body) : {};
          const updated = parsed?.reset
            ? resetSystemPrompt()
            : setSystemPrompt(typeof parsed?.systemPrompt === "string" ? parsed.systemPrompt : "");
          bodyStream.publishGame(currentGameState());
          res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
          res.end(JSON.stringify({ ok: true, systemPrompt: updated, defaultSystemPrompt: DEFAULT_SYSTEM_PROMPT }));
        } catch (err: unknown) {
          res.writeHead(400, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ ok: false, error: err instanceof Error ? err.message : String(err) }));
        }
      });
      return;
    }

    if (url === "/train-all" && (req.method === "GET" || req.method === "POST")) {
      if (req.method === "GET") {
        res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
        res.end(JSON.stringify({
          ok: true,
          running: trainAllRunning,
          stage: trainAllStage,
          completedStages: trainAllCompletedStages,
          totalStages: trainAllTotalStages,
          gamesZipped: trainAllGamesZipped,
        }));
        return;
      }
      let body = "";
      req.on("data", (c: Buffer) => { body += c; if (body.length > 4096) req.destroy(); });
      req.on("end", () => {
        try {
          const parsed = body.trim() ? JSON.parse(body) : {};
          const wantStop = parsed.action === "stop" || (parsed.action !== "start" && trainAllRunning);
          if (wantStop) {
            trainAllStopRequested = true;
            corpusPlayer.stop();
            res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
            res.end(JSON.stringify({
              ok: true,
              running: false,
              stopping: true,
              stage: "Stopping Train All…",
              completedStages: trainAllCompletedStages,
              totalStages: trainAllTotalStages,
              gamesZipped: trainAllGamesZipped,
            }));
            return;
          }
          const eps = typeof parsed.episodesPerGame === "number" ? Math.max(10, Math.min(1000, parsed.episodesPerGame)) : 100;
          const cSec = typeof parsed.corpusSec === "number" ? Math.max(0, Math.min(300, parsed.corpusSec)) : 12;
          void runTrainAllCurriculum(eps, cSec);
          res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
          res.end(JSON.stringify({
            ok: true,
            running: true,
            stage: trainAllStage || "Starting full curriculum training…",
            completedStages: 0,
            totalStages: TRAIN_ALL_ARENA_CURRICULUM.length + 2,
            gamesZipped: 0,
          }));
        } catch (err: unknown) {
          res.writeHead(400, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ ok: false, error: err instanceof Error ? err.message : String(err) }));
        }
      });
      return;
    }

    if (url === "/context/flush" && req.method === "POST") {
      let body = "";
      req.on("data", (c: Buffer) => { body += c; if (body.length > 4096) req.destroy(); });
      req.on("end", async () => {
        try {
          const flushedChatTurns = chatPlayer.flushKvWindow();
          const flushedArenaTurns = await arenaPlayer.flushKvWindow();
          const flushedZorkTurns = zorkPlayer.flushKvWindow();
          const bbtBase = (process.env.KINDERA_BIGBABYTALK_URL || "http://127.0.0.1:8421/v1").replace(/\/+$/, "");
          let backendFlush: unknown = null;
          try {
            const upstream = await fetch(`${bbtBase}/context/flush`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ reason: "manual_flush_kv" }),
              signal: AbortSignal.timeout(3000),
            });
            backendFlush = await upstream.json();
          } catch { /* backend optional */ }
          res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
          res.end(JSON.stringify({ ok: true, contextFlushed: true, flushedChatTurns, flushedArenaTurns, flushedZorkTurns, backendFlush }));
        } catch (err: unknown) {
          res.writeHead(400, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ ok: false, error: err instanceof Error ? err.message : String(err) }));
        }
      });
      return;
    }

    if (url === "/sleep/settings" && (req.method === "GET" || req.method === "POST")) {
      if (req.method === "GET") {
        res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
        res.end(JSON.stringify({ ok: true, autoFlushKvOnSleep: getAutoFlushKvOnSleep() }));
        return;
      }
      let body = "";
      req.on("data", (c: Buffer) => { body += c; if (body.length > 2048) req.destroy(); });
      req.on("end", () => {
        try {
          const parsed = body.trim() ? JSON.parse(body) : {};
          const updated = setAutoFlushKvOnSleep(Boolean(parsed.autoFlushKvOnSleep));
          res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
          res.end(JSON.stringify({ ok: true, autoFlushKvOnSleep: updated }));
        } catch (err: unknown) {
          res.writeHead(400, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ ok: false, error: err instanceof Error ? err.message : String(err) }));
        }
      });
      return;
    }

    if (url === "/sleep" && (req.method === "GET" || req.method === "POST")) {
      if (req.method === "GET") {
        res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
        res.end(JSON.stringify({ ok: true, sleeping: forcedSleepActive, autoFlushKvOnSleep: getAutoFlushKvOnSleep() }));
        return;
      }
      let body = "";
      req.on("data", (c: Buffer) => { body += c; if (body.length > 4096) req.destroy(); });
      req.on("end", async () => {
        try {
          const parsed = body.trim() ? JSON.parse(body) : {};
          const wantSleep = typeof parsed.sleep === "boolean" ? parsed.sleep : !forcedSleepActive;
          const wantFlushKv = typeof parsed.flushKv === "boolean" ? parsed.flushKv : getAutoFlushKvOnSleep();
          forcedSleepActive = wantSleep;
          if (forcedSleepWakeTimer) {
            clearTimeout(forcedSleepWakeTimer);
            forcedSleepWakeTimer = null;
          }
          let workingContextText = "";
          if (wantSleep) {
            zorkPlayer.setAutoPlay(false);
            arenaPlayer.setAutoPlay(false);
            // Consolidate pre-sleep working context into weights & disk (and auto-flush KV if checked)!
            const chatEv = wantFlushKv ? chatPlayer.flushContextForSleep() : chatPlayer.exportWorkingContextForSleep();
            const arenaEv = wantFlushKv ? await arenaPlayer.flushContextForSleep() : await arenaPlayer.exportWorkingContextForSleep();
            if (wantFlushKv) zorkPlayer.flushKvWindow();
            workingContextText = [chatEv, arenaEv].filter(Boolean).join("\n").trim();
            bodyStream.publish({
              t: Date.now(),
              idle: true,
              sleeping: true,
              dominant: "calm",
              gaze: "inward",
              affect: { calm: 0.96 },
              head: { tilt: "bowed", degrees: 12 },
              breath: { periodMs: 6200 },
            });
            // Automatically reopen her eyes once her 18-second consolidation nap completes!
            const napMs = typeof parsed.durationMs === "number" ? Math.max(3000, parsed.durationMs) : 18000;
            forcedSleepWakeTimer = setTimeout(() => {
              forcedSleepWakeTimer = null;
              if (!forcedSleepActive) return;
              forcedSleepActive = false;
              bodyStream.publish({
                t: Date.now(),
                idle: false,
                sleeping: false,
                dominant: "calm",
                gaze: "you",
                affect: { calm: 0.72, curiosity: 0.45 },
                head: { tilt: "level", degrees: 3 },
                breath: { periodMs: 3700 },
              });
              const bbtWake = (process.env.KINDERA_BIGBABYTALK_URL || "http://127.0.0.1:8421/v1").replace(/\/+$/, "");
              void fetch(`${bbtWake}/sleep`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ sleep: false }),
              }).catch(() => {});
            }, napMs);
            forcedSleepWakeTimer.unref?.();
          } else {
            bodyStream.publish({
              t: Date.now(),
              idle: false,
              sleeping: false,
              dominant: "curiosity",
              gaze: "you",
              affect: { curiosity: 0.62, calm: 0.48 },
              head: { tilt: "level", degrees: 4 },
              breath: { periodMs: 3600 },
            });
          }
          const bbtBase = (process.env.KINDERA_BIGBABYTALK_URL || "http://127.0.0.1:8421/v1").replace(/\/+$/, "");
          let consolidation: unknown = null;
          try {
            const upstream = await fetch(`${bbtBase}/sleep`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                sleep: wantSleep,
                evicted_text: wantSleep ? workingContextText : "",
                reason: "manual_force_sleep",
                flush_kv: wantFlushKv,
              }),
              signal: AbortSignal.timeout(4000),
            });
            consolidation = await upstream.json();
          } catch { /* backend optional */ }
          res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
          res.end(JSON.stringify({ ok: true, sleeping: forcedSleepActive, contextFlushed: wantSleep && wantFlushKv, consolidation }));
        } catch (err: unknown) {
          res.writeHead(400, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ ok: false, error: err instanceof Error ? err.message : String(err) }));
        }
      });
      return;
    }

    // Embodied 3D HeightMap Room & Pure-SEL Layer-0 Retinal Vision proxy (`/world/state`, `/world/step`)
    if (url === "/world/state" && req.method === "GET") {
      void (async () => {
        const bbtBase = (process.env.KINDERA_BIGBABYTALK_URL || "http://127.0.0.1:8421/v1").replace(/\/+$/, "");
        try {
          const r = await fetch(`${bbtBase}/world/state?observer=lily`, { signal: AbortSignal.timeout(2200) });
          const data = await r.json();
          res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
          res.end(JSON.stringify(data));
        } catch (e: unknown) {
          res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
          res.end(JSON.stringify({ ok: false, error: e instanceof Error ? e.message : String(e) }));
        }
      })();
      return;
    }

    if (url === "/world/step" && req.method === "POST") {
      let body = "";
      req.on("data", (c: Buffer) => { body += c; if (body.length > 4096) req.destroy(); });
      req.on("end", async () => {
        const bbtBase = (process.env.KINDERA_BIGBABYTALK_URL || "http://127.0.0.1:8421/v1").replace(/\/+$/, "");
        try {
          const parsed = body.trim() ? JSON.parse(body) : {};
          const r = await fetch(`${bbtBase}/world/step`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(parsed),
            signal: AbortSignal.timeout(2500),
          });
          const data = await r.json();
          void fetchAndBroadcastMechInterp();
          res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
          res.end(JSON.stringify(data));
        } catch (e: unknown) {
          res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
          res.end(JSON.stringify({ ok: false, error: e instanceof Error ? e.message : String(e) }));
        }
      });
      return;
    }

    // The Eye — the person deliberately drops/pastes an image on the avatar page;
    // held in memory and projected directly through Lily's pure-SEL Layer-0 `vision0.Wv` retinal matrix!
    if (url === "/vision/frame" && req.method === "POST") {
      const MAX = 12 * 1024 * 1024;
      let size = 0;
      const chunks: Buffer[] = [];
      req.on("data", (c: Buffer) => {
        size += c.length;
        if (size > MAX) { req.destroy(); return; }
        chunks.push(c);
      });
      req.on("end", () => {
        try {
          const { image } = JSON.parse(Buffer.concat(chunks).toString("utf8"));
          const m = /^data:(image\/(?:jpeg|png|webp));base64,([A-Za-z0-9+/=]+)$/.exec(typeof image === "string" ? image : "");
          if (!m) {
            res.writeHead(400, { "Content-Type": "text/plain" });
            res.end("expected {image: data-URL} with image/jpeg|png|webp");
            return;
          }
          const frame = EyeStore.setFrame(m[1], m[2]);
          const bbtBase = (process.env.KINDERA_BIGBABYTALK_URL || "http://127.0.0.1:8421/v1").replace(/\/+$/, "");
          void fetch(`${bbtBase}/vision/frame`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ image }),
            signal: AbortSignal.timeout(2500),
          }).then(() => fetchAndBroadcastMechInterp()).catch(() => {});
          Logger.info(`[eye] frame received & projected to vision0.Wv (${(size / 1024).toFixed(0)}kB, ${m[1]})`);
          res.writeHead(200, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ ok: true, id: frame.id }));
        } catch {
          res.writeHead(400, { "Content-Type": "text/plain" });
          res.end("bad request");
        }
      });
      return;
    }

    res.writeHead(404, { "Content-Type": "text/plain" });
    res.end("not found");
  });

  const publicDiLoCoHub = new PublicDiLoCoWsHub({ minQuorum: 3, mu: 0.35, eta: 0.65 });
  server.on("upgrade", (req, socket) => {
    const u = (req.url || "").split("?")[0];
    if (u === "/diloco/ws") {
      publicDiLoCoHub.handleUpgrade(req, socket);
    } else {
      socket.destroy();
    }
  });

  let activePort = port;
  let retries = 0;
  const MAX_PORT_TRIES = 8;

  server.on("error", (e: NodeJS.ErrnoException) => {
    if (e.code === "EADDRINUSE" && retries < MAX_PORT_TRIES) {
      retries += 1;
      activePort += 1;
      server.listen(activePort);
    } else if (e.code === "EADDRINUSE") {
      Logger.warn(`[body] ports ${port}..${activePort} in use — avatar server not started`);
    } else {
      Logger.warn(`[body] server error: ${e.message}`);
    }
  });

  server.listen(activePort, () => {
    Logger.info(`[body] her face is live at http://localhost:${activePort}`);
  });
  server.unref(); // don't keep the process alive on its own (one-shot still exits)
}
