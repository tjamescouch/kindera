/**
 * Pure-Browser In-Page Host Interceptor & Checkpoint Loader Bar (`web/inbrowser-host.mjs`).
 *
 * Replaces Node (`src/body-http.ts`) + Python (`kindera_server.py` & `arena_daemon.py`) completely
 * inside the browser tab so `web/index.html` and `web/weights.html` run 100% client-side on static
 * hosting (GitHub Pages, `python3 -m http.server`, or local preview):
 *   - Intercepts local API `fetch(...)` routes (`/config`, `/game/action`, `/weights/*`, `/mech/*`,
 *     `/sleep`, `/context/*`, `/train-all`, `/system-prompt`, `/temperature`, `/tts`, etc.) while
 *     passing static asset fetches (`./models/kaldera.vrm`, `./default-bpe.json`, `./checkpoints/...`,
 *     Three.js CDN imports) straight through to native `fetch`.
 *   - Replaces `window.EventSource("/stream")` with an in-memory `BroadcastChannel`-synced stream
 *     so `index.html` and `weights.html` (both in the `<iframe>` Scanner tab and full-page) share
 *     one live WebGPU brain!
 *   - Auto-restores any cached checkpoint from IndexedDB, auto-fetches `./checkpoints/default.npz`
 *     (or `?npz=<url>`) when present, AND renders a top-bar `.npz` Drag-and-Drop / Picker / Export pill!
 */

import { BPETokenizer } from "./bpe.mjs";
import defaultBpeSpec from "./default-bpe.json" with { type: "json" };
import { loadNpzTensors, exportNpzBytes } from "./npz.mjs";
import { loadCheckpointFromIdb, saveCheckpointToIdb, savePlasticityTensorsToIdb } from "./idb-store.mjs";
import { KinderaBrowserEngine } from "./webgpu-bpe-engine.mjs";
import { BrowserGameCoordinator } from "./browser-arena.mjs";

const nativeFetch = window.fetch.bind(window);

class InBrowserEventSource extends EventTarget {
  constructor(url) {
    super();
    this.url = url;
    this.readyState = 1; // OPEN
    this.onmessage = null;
    this.onerror = null;
    this.onopen = null;
    InBrowserEventSource.instances.add(this);
    queueMicrotask(() => {
      this.onopen?.(new Event("open"));
      this._emitNamed("boot", { bootId: "kindera-webgpu-v1" });
    });
  }

  _emitDefault(payload) {
    if (this.readyState === 2) return;
    const ev = new MessageEvent("message", { data: JSON.stringify(payload) });
    this.onmessage?.(ev);
    this.dispatchEvent(ev);
  }

  _emitNamed(eventName, payload) {
    if (this.readyState === 2) return;
    const ev = new MessageEvent(eventName, { data: JSON.stringify(payload) });
    this.dispatchEvent(ev);
  }

  close() {
    this.readyState = 2;
    InBrowserEventSource.instances.delete(this);
  }
}
InBrowserEventSource.instances = new Set();

function broadcastSseDefault(payload) {
  for (const es of InBrowserEventSource.instances) es._emitDefault(payload);
}

function broadcastSseNamed(name, payload) {
  for (const es of InBrowserEventSource.instances) es._emitNamed(name, payload);
}

// Browser Web Speech API synthesizer for zero-server Lily / Sam / Twin / Referee voice + mouth lip-sync!
function speakInBrowser(text, speaker = "lily") {
  if (typeof window === "undefined" || !("speechSynthesis" in window)) return;
  const clean = String(text || "").replace(/\\e\[[^\]]*\]/g, "").trim();
  if (!clean) return;
  try {
    const utt = new SpeechSynthesisUtterance(clean);
    const voices = window.speechSynthesis.getVoices() || [];
    if (speaker === "sam") {
      utt.pitch = 0.92;
      utt.rate = 1.02;
      const mv = voices.find((v) => /reed|daniel|alex|fred|male|english/i.test(v.name) && /^en/i.test(v.lang));
      if (mv) utt.voice = mv;
    } else if (speaker === "narrator") {
      utt.pitch = 0.85;
      utt.rate = 1.05;
    } else {
      utt.pitch = speaker === "twin" ? 1.18 : 1.12;
      utt.rate = 1.0;
      const fv = voices.find((v) => /ava|samantha|victoria|karen|moira|tessa|female/i.test(v.name) && /^en/i.test(v.lang));
      if (fv) utt.voice = fv;
    }
    window.speechSynthesis.speak(utt);
  } catch { /* ignore autoplay restrictions before user click */ }
}

function jsonResponse(obj, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(obj), {
    status,
    headers: { "Content-Type": "application/json", ...extraHeaders },
  });
}

async function parseBodyJson(init) {
  if (!init || !init.body) return {};
  if (typeof init.body === "string") {
    return init.body.trim() ? JSON.parse(init.body) : {};
  }
  return {};
}

// Share runtime across parent `index.html` and embedded `<iframe src="./weights.html">`!
export async function bootKinderaInBrowser() {
  if (window.__KINDERA_WEB_RUNTIME__) return window.__KINDERA_WEB_RUNTIME__;
  try {
    if (window.parent && window.parent !== window && window.parent.__KINDERA_WEB_RUNTIME__) {
      const shared = window.parent.__KINDERA_WEB_RUNTIME__;
      window.__KINDERA_WEB_RUNTIME__ = shared;
      window.EventSource = shared.EventSource || InBrowserEventSource;
      window.fetch = shared.interceptFetch;
      return shared;
    }
  } catch {
    // Cross-origin or `file://` null-origin iframe: boot local frame runtime cleanly
  }

  window.EventSource = InBrowserEventSource;

  // 1. Load bundled 4,096-vocab BPE merges (statically imported so even `file://` gets all 4,096 tokens!)
  let bpeSpec = (defaultBpeSpec && Array.isArray(defaultBpeSpec.merges))
    ? defaultBpeSpec
    : { version: 1, vocab_size: 256, merges: [] };
  if (!bpeSpec.merges.length && window.location.protocol !== "file:") {
    try {
      const rBpe = await nativeFetch(new URL("./default-bpe.json", window.location.href));
      if (rBpe.ok) bpeSpec = await rBpe.json();
    } catch { /* fallback 256-byte BPE */ }
  }
  const tokenizer = new BPETokenizer(bpeSpec);

  // 2. Initialize Selection Calculus Engine + Game Coordinator immediately (zero-wait boot!)
  const engine = new KinderaBrowserEngine(tokenizer, {
    onCheckpointConsolidated: (plastic) => savePlasticityTensorsToIdb(plastic),
  });
  await engine.initWebGpu();
  engine.recordBootContextProbe();

  const coordinator = new BrowserGameCoordinator(engine, {
    onBodyEvent: (b) => broadcastSseDefault(b),
    onSpeakEvent: (sp) => broadcastSseNamed("speak", sp),
    onGameEvent: (g) => broadcastSseNamed("game", g),
    onMechEvent: (m) => broadcastSseNamed("mech", m),
  });

  const updateHudPill = (statusMsg = null) => {
    const el = document.getElementById("kw-ckpt-label");
    if (!el) return;
    if (statusMsg) {
      el.textContent = statusMsg;
      return;
    }
    const h = engine.health();
    const mStr = (h.parameters / 1e6).toFixed(2);
    const gpuTag = h.backend.startsWith("sel2metal") ? "⚡sel2metal-WebGPU" : (h.backend.startsWith("webgpu") ? "⚡WebGPU" : "CPU-f32");
    el.textContent = `${h.persona} · ${mStr}M · ${gpuTag}`;
  };

  async function loadNpzBlobIntoRuntime(fileOrBlob, filename = "lily_checkpoint.npz", persistIdb = true) {
    updateHudPill(`⏳ Loading ${filename}…`);
    const { tensors, shapes } = await loadNpzTensors(fileOrBlob, ({ loaded, total }) => {
      if (loaded % 8 === 0 || loaded === total) {
        updateHudPill(`⏳ Unpacking ${loaded}/${total} tensors…`);
      }
    });
    const info = await engine.hotSwapTensors(tensors, shapes, filename);
    if (persistIdb) {
      try {
        await saveCheckpointToIdb({ checkpointName: filename, parameters: info.parameters }, tensors, shapes);
      } catch { /* quota exceeded on multi-GB checkpoints is non-fatal */ }
    }
    updateHudPill();
    broadcastSseNamed("mech", engine.getMechInterp());
    broadcastSseNamed("game", coordinator.getState());
    return info;
  }

  // Probe `./models/kaldera.vrm`, `../avatar/models/kaldera.vrm`, `/models/kaldera.vrm`, and fall back to GitHub Raw CORS URL
  // so her 3D VRM body ALWAYS loads (never stuck on the fallback blob) across GitHub Pages, `:5174/web/`, unbuilt checkouts, and `file://`!
  const REMOTE_VRM_FALLBACK = "https://raw.githubusercontent.com/tjamescouch/kindera/main/avatar/models/kaldera.vrm";
  let resolvedVrmUrl = REMOTE_VRM_FALLBACK;
  if (window.location.protocol !== "file:") {
    for (const cand of ["./models/kaldera.vrm", "../avatar/models/kaldera.vrm", "/models/kaldera.vrm"]) {
      try {
        const u = new URL(cand, window.location.href);
        const r = await nativeFetch(u, { method: "HEAD" });
        if (r.ok && (r.headers.get("content-type") || "").indexOf("text/html") === -1) {
          resolvedVrmUrl = u.href;
          break;
        }
      } catch { /* try next */ }
    }
  }

  // 3. Intercept all Kindera API endpoints in-memory
  const interceptFetch = async (input, init = {}) => {
    const rawUrl = typeof input === "string" ? input : (input instanceof URL ? input.href : input.url);
    const parsed = new URL(rawUrl, window.location.href);
    const sameOrigin = parsed.origin === window.location.origin;
    if (!sameOrigin) return nativeFetch(input, init);

    // Normalize pathname relative to `web/` base so both `/config` and `/kindera/web/config` match!
    const baseDir = window.location.pathname.replace(/\/[^/]*$/, "");
    let route = parsed.pathname;
    if (baseDir && route.startsWith(baseDir)) {
      route = route.slice(baseDir.length) || "/";
    }
    const method = String(init?.method || (input instanceof Request ? input.method : "GET")).toUpperCase();

    if (route === "/config") {
      return jsonResponse({
        bootId: "kindera-webgpu-v1",
        browserOnly: true,
        avatarModel: resolvedVrmUrl,
        localTtsAvailable: false, // instructs index.html to use browser Web Speech + rhythmic syllable lip-sync!
        voiceName: "WebSpeech",
        refereeMuted: coordinator.refereeMuted,
        autoFlushKvOnSleep: coordinator.autoFlushKvOnSleep,
        activeGameMode: coordinator.activeMode,
        trainAll: coordinator.trainAll,
        game: coordinator.getState(),
        mech: engine.getMechInterp(),
      });
    }

    if (route === "/mech/state") return jsonResponse(engine.getMechInterp());
    if (route === "/mech/reset" && method === "POST") {
      const m = engine.applyRewardWeightUpdate({ resetWeights: true });
      broadcastSseNamed("mech", m);
      return jsonResponse(m);
    }
    if (route === "/mech/impact-tracking" && method === "POST") {
      const body = await parseBodyJson(init);
      const m = engine.setImpactTracking(
        typeof body.enabled === "boolean" ? body.enabled : null,
        Boolean(body.reset_counters),
      );
      broadcastSseNamed("mech", m);
      return jsonResponse(m);
    }

    if (route === "/weights/catalog") return jsonResponse(engine.getWeightsCatalog());
    if (route === "/weights/slice") {
      try {
        const name = parsed.searchParams.get("name") || "embed0.Em";
        const head = Number(parsed.searchParams.get("head") ?? -1);
        const stride = Number(parsed.searchParams.get("stride") ?? 1);
        const mode = parsed.searchParams.get("mode") || "w";
        const plane = parsed.searchParams.get("plane") || "axial";
        const coord = Number(parsed.searchParams.get("coord") ?? -1);
        const { bytes, meta } = engine.getWeightSliceBytes({ name, head, stride, mode, plane, coord });
        return new Response(bytes.slice(), {
          status: 200,
          headers: {
            "Content-Type": "application/octet-stream",
            "X-Tensor-Meta": JSON.stringify(meta),
          },
        });
      } catch (err) {
        return jsonResponse({ ok: false, error: String(err?.message || err) }, 400);
      }
    }
    if (route === "/weights/paint" && method === "POST") {
      const body = await parseBodyJson(init);
      const res = engine.paintWeightStrokes({
        name: body.name,
        head: Number(body.head ?? -1),
        polarity: Number(body.polarity ?? 1),
        radiusR: Number(body.radius_r ?? body.radius ?? 12),
        radiusC: Number(body.radius_c ?? body.radius ?? 12),
        delta: Number(body.delta ?? 0.005),
        falloff: body.falloff || "smooth",
        points: body.points || [],
      });
      broadcastSseNamed("mech", engine.getMechInterp());
      return jsonResponse(res, res.ok ? 200 : 400);
    }
    if (route === "/weights/revert" && method === "POST") {
      const body = await parseBodyJson(init);
      const res = engine.revertEditedWeights({ name: body.name || "", all: Boolean(body.all) });
      broadcastSseNamed("mech", engine.getMechInterp());
      return jsonResponse(res);
    }

    if (route === "/game/state") return jsonResponse(coordinator.getState());
    if (route === "/game/action" && method === "POST") {
      const body = await parseBodyJson(init);
      const { action, hint, mode, episodes, durationSec, reward, includeCode } = body;
      if (mode && mode !== coordinator.activeMode) {
        coordinator.setAutoPlay(false);
        coordinator.activeMode = mode;
      }
      const m = coordinator.activeMode;
      let st;
      if (m === "chat") {
        if (action === "send" || (action === "step" && hint)) st = await coordinator.sendChat(hint);
        else if (action === "reset" || action === "clear") st = coordinator.clearChat();
        else if (action === "feedback") st = coordinator.applyChatFeedback(reward);
        else { st = coordinator.getChatState(); broadcastSseNamed("game", st); }
      } else if (m === "zork") {
        if (action === "reset" || action === "start") { coordinator.zorkState = coordinator._freshZorkState(); st = coordinator.zorkState; broadcastSseNamed("game", st); }
        else if (action === "step") st = await coordinator.stepZork(hint);
        else if (action === "turbo") st = await coordinator.turboZipZork(episodes);
        else if (action === "auto") st = coordinator.setAutoPlay(true);
        else if (action === "pause") st = coordinator.setAutoPlay(false);
        else { st = coordinator.zorkState; broadcastSseNamed("game", st); }
      } else if (m.startsWith("corpus_")) {
        if (action === "step") st = await coordinator.stepCorpusPassage(m);
        else if (action === "turbo" || action === "train_time") st = await coordinator.trainCorpusForDuration(durationSec ?? episodes ?? 5, m);
        else if (action === "pause" || action === "stop") { coordinator.corpusState.training = false; st = coordinator.corpusState; }
        else if (action === "toggle_code") { engine.includeCode = typeof includeCode === "boolean" ? includeCode : !engine.includeCode; coordinator.corpusState.includeCode = engine.includeCode; st = coordinator.corpusState; }
        else { coordinator.corpusState = coordinator._freshCorpusState(m); st = coordinator.corpusState; broadcastSseNamed("game", st); }
      } else {
        if (action === "start" || action === "reset") st = coordinator.startArenaMatch(m, true);
        else if (action === "switch") st = coordinator.startArenaMatch(m, false);
        else if (action === "step") st = await coordinator.stepArenaMatch(hint || "");
        else if (action === "turbo") st = await coordinator.turboZipArena(episodes ?? 100, m);
        else if (action === "auto") st = coordinator.setAutoPlay(true);
        else if (action === "pause") st = coordinator.setAutoPlay(false);
        else st = coordinator.getState();
      }
      return jsonResponse(st);
    }

    if (route === "/train-all") {
      if (method === "GET") return jsonResponse({ ok: true, ...coordinator.trainAll });
      const body = await parseBodyJson(init);
      if (body.action === "stop" || (body.action !== "start" && coordinator.trainAll.running)) {
        coordinator.trainAll.stopRequested = true;
        return jsonResponse({ ok: true, ...coordinator.trainAll, running: false });
      }
      void coordinator.runTrainAll(Number(body.episodesPerGame || 40), Number(body.corpusSec ?? 3));
      return jsonResponse({ ok: true, ...coordinator.trainAll, running: true });
    }

    if (route === "/sleep/settings") {
      if (method === "POST") {
        const body = await parseBodyJson(init);
        coordinator.autoFlushKvOnSleep = Boolean(body.autoFlushKvOnSleep);
      }
      return jsonResponse({ ok: true, autoFlushKvOnSleep: coordinator.autoFlushKvOnSleep });
    }

    if (route === "/sleep") {
      if (method === "GET") return jsonResponse({ ok: true, sleeping: engine.sleeping, autoFlushKvOnSleep: coordinator.autoFlushKvOnSleep });
      const body = await parseBodyJson(init);
      const wantSleep = typeof body.sleep === "boolean" ? body.sleep : !engine.sleeping;
      const wantFlush = typeof body.flushKv === "boolean" ? body.flushKv : coordinator.autoFlushKvOnSleep;
      broadcastSseDefault({
        v: 1,
        t: new Date().toISOString(),
        idle: wantSleep,
        sleeping: wantSleep,
        dominant: wantSleep ? "calm" : "curiosity",
        gaze: wantSleep ? "inward" : "you",
        affect: wantSleep ? { calm: 0.96 } : { curiosity: 0.62, calm: 0.48 },
        head: wantSleep ? { tilt: "bowed", degrees: 11 } : { tilt: "level", degrees: 3 },
        breath: { periodMs: wantSleep ? 6000 : 3600 },
      });
      const consolidation = await engine.forceSleepConsolidate({
        sleep: wantSleep,
        evictedText: wantSleep ? coordinator.exportWorkingContext() : "",
        reason: "browser_force_sleep",
        flushKv: wantSleep && wantFlush,
      });
      if (wantSleep && wantFlush) coordinator.clearChat();
      if (wantSleep) {
        setTimeout(() => {
          engine.sleeping = false;
          broadcastSseDefault({
            v: 1,
            t: new Date().toISOString(),
            idle: false,
            sleeping: false,
            dominant: "calm",
            gaze: "you",
            affect: { calm: 0.72, curiosity: 0.45 },
            head: { tilt: "level", degrees: 3 },
            breath: { periodMs: 3700 },
          });
        }, 6000);
      }
      broadcastSseNamed("mech", engine.getMechInterp());
      return jsonResponse({ ok: true, sleeping: wantSleep, contextFlushed: wantSleep && wantFlush, consolidation });
    }

    if (route === "/context/flush" && method === "POST") {
      coordinator.clearChat();
      const out = engine.clearKvCache("manual_flush_kv");
      return jsonResponse({ ok: true, contextFlushed: true, backendFlush: out });
    }

    if (route === "/context/state") {
      return jsonResponse({
        ok: true,
        browserOnly: true,
        activeGameMode: coordinator.activeMode,
        session: coordinator.getState(),
        chatState: coordinator.getChatState(),
        modelContext: engine.getContextInspector(),
      });
    }

    if (route === "/system-prompt") {
      if (method === "POST") {
        const body = await parseBodyJson(init);
        coordinator.systemPrompt = body.reset
          ? "You are Lily, you like to play."
          : (String(body.systemPrompt || "").trim() || "You are Lily, you like to play.");
      }
      return jsonResponse({ ok: true, systemPrompt: coordinator.systemPrompt, defaultSystemPrompt: "You are Lily, you like to play." });
    }

    if (route === "/temperature" && method === "POST") {
      const body = await parseBodyJson(init);
      if ("temperature" in body) {
        engine.temperatureOverride = body.temperature === null ? null : Math.max(0.0, Math.min(1.5, Number(body.temperature)));
      }
      if ("include_code" in body) engine.includeCode = Boolean(body.include_code);
      return jsonResponse({ ok: true, temperature: engine.temperatureOverride ?? 0.42, include_code: engine.includeCode });
    }

    if (route === "/voice/claimed") return jsonResponse({ ok: true, claimed: true });
    if (route === "/voice/referee" && method === "POST") {
      const body = await parseBodyJson(init);
      coordinator.refereeMuted = Boolean(body.muted);
      return jsonResponse({ ok: true, refereeMuted: coordinator.refereeMuted });
    }
    if (route === "/tts") {
      // Return 503 so `index.html` seamlessly routes speech through browser `speechSynthesis` + animated syllable mouth envelope!
      const body = await parseBodyJson(init);
      if (body.text) speakInBrowser(body.text, body.speaker || "lily");
      return new Response("browser speechSynthesis active", { status: 503 });
    }
    if (route === "/vision/frame") return jsonResponse({ ok: true, id: "browser-eye-frame" });

    return nativeFetch(input, init);
  };

  window.fetch = interceptFetch;

  const runtime = { engine, coordinator, tokenizer, interceptFetch, EventSource: InBrowserEventSource, loadNpzBlobIntoRuntime };
  window.__KINDERA_WEB_RUNTIME__ = runtime;

  const isScannerIframe = window.parent !== window || /weights\.html/i.test(window.location.pathname);

  // 4. Mount top-bar Pure-Browser Checkpoint Pill + Big Red Local Memory & CPU Warning Button (top-level page only)!
  const mountCheckpointToolbar = () => {
    if (isScannerIframe || document.getElementById("kw-ckpt-bar") || !document.body) return;

    const playOverlay = document.getElementById("yt-play-overlay");
    if (playOverlay && !document.getElementById("kw-red-compute-card")) {
      const oldBtn = document.getElementById("yt-play-btn");
      if (oldBtn) oldBtn.style.display = "none";
      const card = document.createElement("div");
      card.id = "kw-red-compute-card";
      card.style.cssText = [
        "display:flex", "flex-direction:column", "align-items:center", "gap:12px",
        "max-width:460px", "margin:16px", "padding:22px 24px", "border-radius:16px",
        "background:rgba(15,6,10,0.93)", "border:2px solid #ef4444",
        "box-shadow:0 0 42px rgba(239,68,68,0.45), 0 12px 32px rgba(0,0,0,0.78)",
        "backdrop-filter:blur(10px)", "text-align:center",
        "font:600 12.5px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace", "color:#fee2e2",
      ].join(";");
      card.innerHTML = `
        <div style="font-size:11px;letter-spacing:0.12em;text-transform:uppercase;color:#fca5a5">⚠️ Pure-Browser Neural Runtime</div>
        <button id="kw-big-red-btn" type="button" style="cursor:pointer;width:100%;padding:15px 20px;border-radius:12px;border:2px solid #fecaca;background:linear-gradient(180deg,#ef4444 0%,#b91c1c 100%);color:#ffffff;font:800 14.5px/1.35 ui-monospace,SFMono-Regular,Menlo,monospace;letter-spacing:0.03em;box-shadow:0 6px 24px rgba(239,68,68,0.55)">
          🚨 LAUNCH IN-BROWSER BRAIN<br/>
          <span style="font-size:11.5px;font-weight:700;color:#ffe4e6">Uses Local Memory (RAM) &amp; CPU / WebGPU</span>
        </button>
        <div style="font-size:11px;color:#fecdd3;opacity:0.92">
          Runs Lily's transformer, online ΔW training, Sleep Consolidation, and Neural CT scanner directly inside this browser tab.
        </div>
      `;
      playOverlay.appendChild(card);
      document.getElementById("kw-big-red-btn")?.addEventListener("click", (ev) => {
        ev.stopPropagation();
        if (oldBtn) oldBtn.click();
        else playOverlay.classList.add("dismissed");
      });
    }

    const bar = document.createElement("div");
    bar.id = "kw-ckpt-bar";
    bar.style.cssText = [
      "position:fixed", "top:8px", "left:10px", "z-index:9999",
      "display:flex", "align-items:center", "gap:6px", "flex-wrap:wrap",
      "padding:5px 10px", "border-radius:999px",
      "background:rgba(7,16,24,0.90)", "border:1px solid rgba(239,68,68,0.55)",
      "backdrop-filter:blur(8px)", "font:600 11px ui-monospace,Menlo,monospace",
      "color:#ccfbf1", "box-shadow:0 4px 18px rgba(0,0,0,0.45)",
    ].join(";");
    bar.innerHTML = `
      <span style="padding:2px 8px;border-radius:999px;background:linear-gradient(180deg,#dc2626,#991b1b);border:1px solid #fca5a5;color:#fff;font-weight:800" title="This static web build runs neural inference and online training locally using your browser's RAM, CPU, and WebGPU">🔴 Uses Local RAM &amp; CPU</span>
      <span id="kw-ckpt-label" title="Pure-Browser Selection Calculus WebGPU Runtime (zero Python/Node servers!)">⏳ Initializing…</span>
      <label style="cursor:pointer;padding:2px 8px;border-radius:999px;background:rgba(20,184,166,0.25);border:1px solid #2dd4bf;color:#f0fdfa" title="Load or drag-and-drop any trained Lily .npz checkpoint (23M, 84M, 202M, 382M) into WebGPU + IndexedDB">
        📂 Load .npz
        <input id="kw-ckpt-input" type="file" accept=".npz" style="display:none" />
      </label>
      <button id="kw-ckpt-export" type="button" style="cursor:pointer;padding:2px 8px;border-radius:999px;background:rgba(99,102,241,0.24);border:1px solid rgba(165,180,252,0.55);color:#e0e7ff;font:600 11px ui-monospace,Menlo,monospace" title="Download current weights (including live ΔW &amp; Sleep Consolidations) as a .npz checkpoint">💾 Save .npz</button>
    `;
    document.body.appendChild(bar);
    updateHudPill();

    const inp = document.getElementById("kw-ckpt-input");
    inp?.addEventListener("change", async (e) => {
      const f = e.target.files?.[0];
      if (f) await loadNpzBlobIntoRuntime(f, f.name, true);
    });

    document.getElementById("kw-ckpt-export")?.addEventListener("click", () => {
      const bytes = exportNpzBytes(engine.tensors, engine.shapes, { prefixP: true });
      const blob = new Blob([bytes], { type: "application/octet-stream" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = engine.checkpointName.replace(/\.npz$/i, "") + "_consolidated.npz";
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 5000);
    });

    // Full-window `.npz` drag-and-drop anywhere on the page!
    window.addEventListener("dragover", (e) => {
      if (Array.from(e.dataTransfer?.items || []).some((it) => it.kind === "file")) e.preventDefault();
    });
    window.addEventListener("drop", async (e) => {
      const f = Array.from(e.dataTransfer?.files || []).find((fl) => fl.name.toLowerCase().endsWith(".npz"));
      if (f) {
        e.preventDefault();
        await loadNpzBlobIntoRuntime(f, f.name, true);
      }
    });
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", mountCheckpointToolbar);
  } else {
    mountCheckpointToolbar();
  }

  // 5. Auto-restore cached IndexedDB checkpoint OR auto-fetch `?npz=<url>` / `./checkpoints/default.npz`!
  void (async () => {
    try {
      const urlParam = new URLSearchParams(window.location.search).get("npz");
      if (urlParam) {
        updateHudPill(`⏳ Fetching ${urlParam.split("/").pop()}…`);
        const r = await nativeFetch(urlParam);
        if (r.ok) {
          const blob = await r.blob();
          await loadNpzBlobIntoRuntime(blob, urlParam.split("/").pop() || "remote_lily.npz", true);
          return;
        }
      }
      const cached = await loadCheckpointFromIdb(({ loaded, total }) => {
        if (loaded % 10 === 0 || loaded === total) updateHudPill(`⏳ Restoring IndexedDB (${loaded}/${total})…`);
      });
      if (cached && cached.tensors && cached.tensors["embed0.Em"]) {
        await engine.hotSwapTensors(cached.tensors, cached.shapes, cached.meta.checkpointName || "cached_lily.npz");
        updateHudPill();
        broadcastSseNamed("mech", engine.getMechInterp());
        broadcastSseNamed("game", coordinator.getState());
        return;
      }
      // Probe optional static `./checkpoints/default.npz`
      const defResp = await nativeFetch(new URL("./checkpoints/default.npz", window.location.href), { method: "GET" });
      if (defResp.ok && (defResp.headers.get("content-type") || "").indexOf("text/html") === -1) {
        const blob = await defResp.blob();
        if (blob.size > 1024) {
          await loadNpzBlobIntoRuntime(blob, "default.npz", true);
          return;
        }
      }
    } catch { /* stay on instant Bootstrap Mini-Lily until user drops an .npz */ }
    updateHudPill();
  })();

  return runtime;
}
