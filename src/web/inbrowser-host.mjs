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
import { loadNpzTensors, loadNpzTensorsOffThread, exportNpzBytes } from "./npz.mjs";
import { idbGet, idbSet, loadCheckpointFromIdb, saveCheckpointToIdb, savePlasticityTensorsToIdb } from "./idb-store.mjs";
import { KinderaBrowserEngine, makeBootstrapMiniBrain } from "./webgpu-bpe-engine.mjs";
import { BrowserGameCoordinator } from "./browser-arena.mjs";
import { BrowserDiLoCoSwarmClient } from "./diloco-swarm.mjs";

const nativeFetch = (typeof window !== "undefined" && window.fetch)
  ? window.fetch.bind(window)
  : (typeof globalThis.fetch === "function" ? globalThis.fetch.bind(globalThis) : null);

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
  const effVol = typeof window.__HT_EFFECTIVE_VOICE_VOLUME__ === "number"
    ? Math.max(0, Math.min(1, window.__HT_EFFECTIVE_VOICE_VOLUME__))
    : (typeof window.__HT_MASTER_VOLUME__ === "number" ? Math.max(0, Math.min(1, window.__HT_MASTER_VOLUME__)) : 0.45);
  if (effVol <= 0.005) return;
  const clean = String(text || "").replace(/\\e\[[^\]]*\]/g, "").trim();
  if (!clean) return;
  try {
    const utt = new SpeechSynthesisUtterance(clean);
    utt.volume = Math.pow(effVol, 1.5);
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

/**
 * Procedurally inspect browser & hardware memory capacity and flag `< 8 GB` devices loudly
 * while keeping `>= 8 GB` devices calm and non-alarming.
 */
export function parseCustomHfInput(rawInput) {
  const trimmed = String(rawInput || "").trim();
  if (!trimmed) return null;

  const encodePathSegments = (p) => String(p || "")
    .split("/")
    .filter(Boolean)
    .map((seg) => encodeURIComponent(decodeURIComponent(seg)))
    .join("/");

  if (/^https?:\/\//i.test(trimmed) || /^(?:www\.)?(?:huggingface\.co|hf\.co)\//i.test(trimmed)) {
    const withProto = /^https?:\/\//i.test(trimmed) ? trimmed : `https://${trimmed}`;
    let u;
    try {
      u = new URL(withProto);
    } catch {
      return null;
    }
    const host = u.hostname.replace(/^www\./i, "").toLowerCase();
    if (host === "huggingface.co" || host === "hf.co") {
      const segs = u.pathname.split("/").filter(Boolean);
      if (segs[0] === "models" && segs.length >= 3) segs.shift();
      if (segs.length >= 2) {
        const owner = decodeURIComponent(segs[0]);
        const repo = decodeURIComponent(segs[1]).replace(/\.git$/i, "");
        const repoId = `${owner}/${repo}`;
        const mode = (segs[2] || "").toLowerCase();
        if ((mode === "resolve" || mode === "blob" || mode === "raw") && segs.length >= 5) {
          const revision = decodeURIComponent(segs[3]);
          const rfilename = segs.slice(4).map((s) => decodeURIComponent(s)).join("/");
          if (/\.npz$/i.test(rfilename)) {
            const url = `https://huggingface.co/${owner}/${repo}/resolve/${encodeURIComponent(revision)}/${encodePathSegments(rfilename)}`;
            return {
              kind: "direct_url",
              url,
              filename: rfilename.split("/").pop() || "hf_custom.npz",
              repoId,
              revision,
              rfilename,
            };
          }
          return { kind: "hf_repo", repoId, revision, fileHint: rfilename };
        }
        if (mode === "tree" && segs.length >= 4) {
          const revision = decodeURIComponent(segs[3]);
          const fileHint = segs.slice(4).map((s) => decodeURIComponent(s)).join("/");
          return { kind: "hf_repo", repoId, revision, fileHint };
        }
        if (segs.length >= 3 && /\.npz$/i.test(segs[segs.length - 1])) {
          const fileHint = segs.slice(2).map((s) => decodeURIComponent(s)).join("/");
          return { kind: "hf_repo", repoId, revision: "main", fileHint };
        }
        const revParam = u.searchParams.get("revision") || u.searchParams.get("branch") || "main";
        return { kind: "hf_repo", repoId, revision: revParam, fileHint: "" };
      }
    }
    const fname = decodeURIComponent(u.pathname.split("/").filter(Boolean).pop() || "hf_custom.npz");
    return { kind: "direct_url", url: u.href, filename: fname };
  }

  let work = trimmed.replace(/^\/+|\/+$/g, "");
  let fileHint = "";
  const colonIdx = work.indexOf(":");
  if (colonIdx > 0) {
    fileHint = work.slice(colonIdx + 1).trim();
    work = work.slice(0, colonIdx).trim();
  }
  const atIdx = work.indexOf("@");
  let revision = "main";
  if (atIdx > 0) {
    revision = work.slice(atIdx + 1).trim() || "main";
    work = work.slice(0, atIdx).trim();
  }
  const parts = work.split("/").filter(Boolean);
  if (parts.length < 2) return null;
  const repoId = `${parts[0]}/${parts[1].replace(/\.git$/i, "")}`;
  if (parts.length > 2 && !fileHint) {
    fileHint = parts.slice(2).join("/");
  }
  return { kind: "hf_repo", repoId, revision, fileHint };
}

export async function resolveHuggingFaceRepoNpzFiles(repoId, revision = "main", { fetchFn = nativeFetch, hfToken = "" } = {}) {
  if (!fetchFn) throw new Error("fetch unavailable");
  const cleanRepo = String(repoId || "").trim().replace(/^\/+|\/+$/g, "");
  const cleanRev = String(revision || "main").trim() || "main";
  const headers = hfToken ? { Authorization: `Bearer ${hfToken.trim()}` } : undefined;
  const fetchOpts = { mode: "cors", credentials: "omit", ...(headers ? { headers } : {}) };
  const encodePathSegments = (p) => String(p || "")
    .split("/")
    .filter(Boolean)
    .map((seg) => encodeURIComponent(seg))
    .join("/");

  const found = new Map();
  const addEntry = (rfilename, sizeBytes = 0) => {
    const rf = String(rfilename || "").trim();
    if (!rf || !/\.npz$/i.test(rf)) return;
    const prev = found.get(rf);
    const sz = Number(sizeBytes || 0);
    if (!prev || (sz > 0 && !prev.sizeBytes)) {
      found.set(rf, {
        rfilename: rf,
        filename: rf.split("/").pop() || rf,
        sizeBytes: sz > 0 ? sz : (prev?.sizeBytes || 0),
        url: `https://huggingface.co/${cleanRepo}/resolve/${encodeURIComponent(cleanRev)}/${encodePathSegments(rf)}`,
      });
    }
  };

  let lastStatus = 0;
  try {
    const r = await fetchFn(`https://huggingface.co/api/models/${cleanRepo}/revision/${encodeURIComponent(cleanRev)}?blobs=true`, fetchOpts);
    lastStatus = r.status;
    if (r.ok) {
      const meta = await r.json();
      for (const s of (meta?.siblings || [])) addEntry(s?.rfilename, s?.size || s?.lfs?.size || 0);
    }
  } catch {}
  if (found.size === 0) {
    try {
      const rTree = await fetchFn(`https://huggingface.co/api/models/${cleanRepo}/tree/${encodeURIComponent(cleanRev)}?recursive=true`, fetchOpts);
      if (!lastStatus) lastStatus = rTree.status;
      if (rTree.ok) {
        const items = await rTree.json();
        if (Array.isArray(items)) {
          for (const it of items) addEntry(it?.path || it?.rfilename, it?.size || it?.lfs?.size || 0);
        }
      }
    } catch {}
  }
  if (found.size === 0 && cleanRev === "main") {
    try {
      const rBase = await fetchFn(`https://huggingface.co/api/models/${cleanRepo}?blobs=true`, fetchOpts);
      if (!lastStatus) lastStatus = rBase.status;
      if (rBase.ok) {
        const meta = await rBase.json();
        for (const s of (meta?.siblings || [])) addEntry(s?.rfilename, s?.size || s?.lfs?.size || 0);
      }
    } catch {}
  }
  const files = Array.from(found.values());
  if (files.length === 0) {
    if (lastStatus === 401 || lastStatus === 403) {
      throw new Error(`Private or gated repo ${cleanRepo}@${cleanRev} (HTTP ${lastStatus} — add an HF read token below)`);
    }
    if (lastStatus === 404) {
      throw new Error(`Hugging Face repo or branch not found: ${cleanRepo}@${cleanRev}`);
    }
    throw new Error(`No .npz checkpoint found in ${cleanRepo}@${cleanRev}`);
  }
  return files;
}

export function assessBrowserMemory(env = {}) {
  const nav = env.nav || (typeof navigator !== "undefined" ? navigator : {});
  const perf = env.perf || (typeof performance !== "undefined" ? performance : {});
  const gpuMaxBuf = Number(env.gpuMaxBufferSize || 0);

  const deviceRamGb = typeof nav.deviceMemory === "number" && Number.isFinite(nav.deviceMemory)
    ? nav.deviceMemory
    : null;
  const mem = perf && perf.memory ? perf.memory : null;
  const heapLimitGb = mem && typeof mem.jsHeapSizeLimit === "number"
    ? mem.jsHeapSizeLimit / (1024 ** 3)
    : null;
  const heapUsedGb = mem && typeof mem.usedJSHeapSize === "number"
    ? mem.usedJSHeapSize / (1024 ** 3)
    : null;
  const heapFreeGb = (heapLimitGb !== null && heapUsedGb !== null)
    ? Math.max(0, heapLimitGb - heapUsedGb)
    : null;
  const isMobileUa = /iPhone|iPod|Android/i.test(String(nav.userAgent || ""));

  // Note: Chromium clamps `navigator.deviceMemory` at 8 for `>= 8 GB` machines, so `< 8` (0.25..4)
  // strictly identifies `< 8 GB` physical RAM; V8 also sets `jsHeapSizeLimit < 2.0 GB` on `< 8 GB` hosts.
  const under8GbByDevice = deviceRamGb !== null && deviceRamGb < 8;
  const under8GbByHeap = heapLimitGb !== null && heapLimitGb < 2.0;
  const lowFreeHeap = heapFreeGb !== null && heapFreeGb < 0.85;
  const lowGpuBuf = gpuMaxBuf > 0 && gpuMaxBuf < 256 * 1024 * 1024;
  const mobileFallbackLow = deviceRamGb === null && heapLimitGb === null && isMobileUa;

  const lowMemory = Boolean(under8GbByDevice || under8GbByHeap || lowFreeHeap || lowGpuBuf || mobileFallbackLow);

  const parts = [];
  if (deviceRamGb !== null) {
    parts.push(deviceRamGb >= 8 ? "≥ 8 GB RAM" : `${deviceRamGb} GB RAM (< 8 GB)`);
  }
  if (heapFreeGb !== null && heapLimitGb !== null) {
    parts.push(`${heapFreeGb.toFixed(1)} / ${heapLimitGb.toFixed(1)} GB JS heap free`);
  }
  if (gpuMaxBuf > 0) {
    parts.push(`${(gpuMaxBuf / (1024 ** 3)).toFixed(2)} GB WebGPU max buffer`);
  }
  const summary = parts.length ? parts.join(" · ") : (isMobileUa ? "Mobile browser (< 8 GB likely)" : "Desktop browser (≥ 8 GB assumed)");

  return {
    lowMemory,
    thresholdGb: 8,
    deviceRamGb,
    heapLimitGb,
    heapFreeGb,
    summary,
  };
}

// Share runtime across parent `index.html` and embedded `<iframe src="./weights.html">`!
export function bootKinderaInBrowser() {
  if (window.__KINDERA_WEB_RUNTIME__) return Promise.resolve(window.__KINDERA_WEB_RUNTIME__);
  if (window.__KINDERA_BOOT_PROMISE__) return window.__KINDERA_BOOT_PROMISE__;
  const p = _bootKinderaInBrowserImpl();
  window.__KINDERA_BOOT_PROMISE__ = p;
  return p;
}

async function _bootKinderaInBrowserImpl() {
  if (window.__KINDERA_WEB_RUNTIME__) return window.__KINDERA_WEB_RUNTIME__;
  try {
    if (window.parent && window.parent !== window) {
      const parentRuntime = window.parent.__KINDERA_WEB_RUNTIME__ ||
        (window.parent.__KINDERA_BOOT_PROMISE__ ? await window.parent.__KINDERA_BOOT_PROMISE__ : null);
      if (parentRuntime) {
        window.__KINDERA_WEB_RUNTIME__ = parentRuntime;
        window.EventSource = parentRuntime.EventSource || InBrowserEventSource;
        window.fetch = parentRuntime.interceptFetch;
        return parentRuntime;
      }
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

  const nonTwinEngine = new KinderaBrowserEngine(tokenizer, {
    bootstrapSeed: 91827319,
    checkpointLabel: "nontwin-partner-1.9m.npz",
  });

  const coordinator = new BrowserGameCoordinator(engine, {
    nonTwinEngine,
    onBodyEvent: (b) => broadcastSseDefault(b),
    onSpeakEvent: (sp) => broadcastSseNamed("speak", sp),
    onThoughtEvent: (th) => broadcastSseNamed("thought", th),
    onGameEvent: (g) => broadcastSseNamed("game", g),
    onMechEvent: (m) => broadcastSseNamed("mech", m),
  });

  let topProgressHideTimer = null;
  function ensureTopLoadProgressBanner() {
    if (typeof document === "undefined" || !document.body) return null;
    let ban = document.getElementById("kw-top-progress-banner");
    if (ban) return ban;
    ban = document.createElement("div");
    ban.id = "kw-top-progress-banner";
    ban.style.cssText = [
      "position:fixed", "top:52px", "left:50%", "transform:translateX(-50%)",
      "width:min(560px, calc(100vw - 24px))", "z-index:2147483000",
      "padding:12px 15px", "border-radius:12px",
      "background:rgba(7,15,24,0.96)", "border:1.5px solid rgba(45,212,191,0.68)",
      "box-shadow:0 16px 42px rgba(0,0,0,0.82), 0 0 28px rgba(20,184,166,0.28)",
      "backdrop-filter:blur(12px)", "color:#f1f5f9",
      "font:600 12px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace",
      "display:none", "transition:opacity 0.22s ease",
    ].join(";");
    ban.innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:7px">
        <div id="kw-tpb-title" style="font-weight:800;font-size:12.5px;color:#ecfeff;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">Loading Model…</div>
        <div style="display:flex;align-items:center;gap:8px;flex-shrink:0">
          <span id="kw-tpb-pct" style="font-weight:800;font-size:13px;color:#5eead4">0%</span>
          <button id="kw-tpb-cancel" type="button" title="Cancel download" style="padding:2px 7px;border-radius:6px;border:1px solid rgba(248,113,113,0.45);background:rgba(127,29,29,0.45);color:#fecaca;font:700 10.5px ui-monospace,Menlo,monospace;cursor:pointer">✕</button>
        </div>
      </div>
      <div style="width:100%;height:12px;border-radius:999px;background:rgba(15,23,42,0.92);border:1px solid rgba(94,234,212,0.28);overflow:hidden;box-shadow:inset 0 1px 4px rgba(0,0,0,0.6)">
        <div id="kw-tpb-fill" style="width:0%;height:100%;border-radius:999px;background:linear-gradient(90deg,#14b8a6 0%,#38bdf8 55%,#fbbf24 100%);transition:width 0.12s linear;box-shadow:0 0 12px rgba(45,212,191,0.55)"></div>
      </div>
      <div id="kw-tpb-detail" style="margin-top:6px;font-size:10.8px;color:#94a3b8;display:flex;justify-content:space-between;gap:8px">
        <span id="kw-tpb-sub">Preparing WebGPU tensors…</span>
        <span id="kw-tpb-eta" style="color:#fde68a;font-weight:700"></span>
      </div>
    `;
    document.body.appendChild(ban);
    document.getElementById("kw-tpb-cancel")?.addEventListener("click", (ev) => {
      ev.stopPropagation();
      if (activeHfAbort) {
        try { activeHfAbort.abort(); } catch {}
      }
      ban.style.display = "none";
    });
    return ban;
  }

  function showTopLoadProgress({ title = "Loading Model…", pct = null, sub = "", eta = "", done = false, error = false } = {}) {
    const ban = ensureTopLoadProgressBanner();
    if (!ban) return;
    if (topProgressHideTimer) {
      clearTimeout(topProgressHideTimer);
      topProgressHideTimer = null;
    }
    ban.style.display = "block";
    ban.style.opacity = "1";
    ban.style.borderColor = error ? "rgba(248,113,113,0.75)" : (done ? "rgba(52,211,153,0.82)" : "rgba(45,212,191,0.68)");
    const tEl = document.getElementById("kw-tpb-title");
    const pEl = document.getElementById("kw-tpb-pct");
    const fEl = document.getElementById("kw-tpb-fill");
    const sEl = document.getElementById("kw-tpb-sub");
    const eEl = document.getElementById("kw-tpb-eta");
    const cBtn = document.getElementById("kw-tpb-cancel");
    if (tEl) tEl.textContent = title;
    if (pEl) pEl.textContent = pct !== null ? `${Math.max(0, Math.min(100, Math.round(pct)))}%` : (done ? "✓" : "…");
    if (fEl) {
      fEl.style.width = `${pct !== null ? Math.max(2, Math.min(100, pct)) : (done ? 100 : 100)}%`;
      fEl.style.background = error
        ? "linear-gradient(90deg,#ef4444,#f87171)"
        : (done ? "linear-gradient(90deg,#10b981,#34d399)" : "linear-gradient(90deg,#14b8a6 0%,#38bdf8 55%,#fbbf24 100%)");
    }
    if (sEl) sEl.textContent = sub;
    if (eEl) eEl.textContent = eta;
    if (cBtn) cBtn.style.display = (done || error) ? "none" : "inline-block";
    if (done || error) {
      topProgressHideTimer = setTimeout(() => {
        ban.style.opacity = "0";
        setTimeout(() => { ban.style.display = "none"; }, 240);
      }, error ? 4200 : 2000);
    }
  }

  const updateHudPill = (statusMsg = null) => {
    const el = document.getElementById("kw-ckpt-label");
    const bootEl = document.getElementById("kw-84m-boot-status");
    const menuSum = document.getElementById("kw-menu-summary");
    if (statusMsg) {
      if (el) {
        el.textContent = statusMsg;
        el.style.color = "#fde68a";
      }
      if (bootEl) bootEl.textContent = statusMsg;
      if (menuSum) menuSum.textContent = "File · Loading…";
      return;
    }
    if (!el && !bootEl && !menuSum) return;
    const h = engine.health();
    const fmtParams = h.parameters >= 1e9 ? `${(h.parameters / 1e9).toFixed(2)}B` : `${(h.parameters / 1e6).toFixed(2)}M`;
    if (menuSum) menuSum.textContent = `File · ${fmtParams}`;
    const gpuTag = h.backend.startsWith("sel2metal") ? "⚡sel2metal-WebGPU" : (h.backend.startsWith("webgpu") ? "⚡WebGPU" : "CPU-f32");
    if (h.is_bootstrap) {
      if (el) {
        el.textContent = `${h.persona} · ${fmtParams} · ${gpuTag}`;
        el.style.color = "#ccfbf1";
      }
    } else {
      const shortFile = String(h.checkpoint_path || "loaded.npz").split("/").pop();
      const activeText = `✓ ${shortFile} · ${fmtParams} (${h.layers}L×${h.d_model}d) · ${gpuTag}`;
      if (el) {
        el.textContent = activeText;
        el.style.color = "#6ee7b7";
      }
      if (bootEl) {
        bootEl.textContent = activeText;
        bootEl.style.color = "#6ee7b7";
      }
    }
  };

  const swarmClient = new BrowserDiLoCoSwarmClient(engine, {
    syncEveryUpdates: 4,
    onStatus: (st) => {
      const btn = document.getElementById("kw-diloco-swarm");
      if (btn) {
        if (st.connected) {
          btn.textContent = `Swarm R${st.round} (${st.peersOnline}p) — Disconnect`;
        } else {
          btn.textContent = "Connect DiLoCo Swarm…";
        }
      }
      broadcastSseNamed("mech", engine.getMechInterp());
    },
  });
  try {
    const savedSys = window.localStorage?.getItem("kindera_browser_system_prompt");
    if (savedSys !== null && savedSys !== undefined && savedSys !== "You are Lily, you like to play.") {
      coordinator.systemPrompt = savedSys;
    }
  } catch {}
  engine.activeSystemPrompt = coordinator.systemPrompt;
  engine.contextHistory = [];
  engine.recordBootContextProbe(coordinator.systemPrompt);

  async function loadNpzBlobIntoRuntime(fileOrBlob, filename = "lily_checkpoint.npz", persistIdb = true, { skipMemoryConfirm = false } = {}) {
    const memCheck = assessBrowserMemory({ gpuMaxBufferSize: engine.gpu?.device?.limits?.maxBufferSize || 0 });
    const sizeBytes = Number(fileOrBlob?.size || fileOrBlob?.byteLength || 0);
    // Note: TypedArray ArrayBuffers and WebGPU GPUBuffers allocate outside V8's 4 GB JS pointer-compressed object heap
    // (using ~1.05x packed fp16 size in unified Metal/WebGPU memory, with <60 MB in V8 JS heap). Only warn when the host itself is low-memory (<8 GB)!
    const isFp16Large = sizeBytes >= 900 * 1024 * 1024;
    const neededVramGb = (sizeBytes * (isFp16Large ? 1.08 : 2.1)) / (1024 ** 3);
    const gpuMaxGb = (engine.gpu?.device?.limits?.maxBufferSize || 0) / (1024 ** 3);
    if (!skipMemoryConfirm && typeof window !== "undefined" && typeof window.confirm === "function") {
      if (memCheck.lowMemory) {
        const proceed = window.confirm(
          `LOW MEMORY WARNING: ${memCheck.summary}.\n\n` +
          `Loading ${filename} (${(sizeBytes / (1024 ** 2)).toFixed(0)} MB) uses ~${neededVramGb.toFixed(2)} GB of WebGPU memory${gpuMaxGb > 0 ? ` (adapter max buffer ${gpuMaxGb.toFixed(2)} GB)` : ""}.\n\nProceed anyway?`
        );
        if (!proceed) {
          updateHudPill();
          return null;
        }
      }
    }
    updateHudPill(`⏳ Loading ${filename}…`);
    showTopLoadProgress({ title: `📦 Unpacking ${filename}…`, pct: 92, sub: "Decompressing NPZ tensors off-thread…", eta: "WebWorker" });
    const { tensors, shapes } = await loadNpzTensorsOffThread(fileOrBlob, ({ loaded, total }) => {
      if (loaded % 4 === 0 || loaded === total) {
        const upPct = 92 + Math.round((6 * loaded) / Math.max(1, total));
        updateHudPill(`⏳ Unpacking ${loaded}/${total} tensors…`);
        showTopLoadProgress({ title: `📦 Unpacking ${filename}`, pct: upPct, sub: `Decoded ${loaded} / ${total} tensors`, eta: "Staging WebGPU" });
      }
    });
    const info = await engine.hotSwapTensors(tensors, shapes, filename, {
      onProgress: (msg) => {
        updateHudPill(msg);
        showTopLoadProgress({ title: `⚡ Staging ${filename} to WebGPU`, pct: 99, sub: String(msg || "Uploading GPU buffers…") });
      },
    });
    updateHudPill();
    const fmtLoaded = info.parameters >= 1e9 ? `${(info.parameters / 1e9).toFixed(2)}B` : `${(info.parameters / 1e6).toFixed(2)}M`;
    showTopLoadProgress({ title: `✓ ${filename} Active (${fmtLoaded})`, pct: 100, sub: `${info.layers}L × ${info.d_model}d · ${info.backend}`, eta: "Ready", done: true });
    coordinator.clearKvOnSwap = engine.clearKvCache("checkpoint_hot_swap");
    broadcastSseNamed("mech", engine.getMechInterp());
    broadcastSseNamed("game", coordinator.getState());
    try {
      const ctIframe = document.getElementById("ct-frame") || document.getElementById("ct-iframe");
      ctIframe?.contentWindow?.postMessage({ type: "kindera-checkpoint-swapped", checkpointName: filename, parameters: info.parameters }, "*");
      window.dispatchEvent(new CustomEvent("kindera-checkpoint-swapped", { detail: info }));
    } catch {}
    // Persist asynchronously in background (only auto-cache <= 180M checkpoints to avoid 1.5 GB IndexedDB IPC thrashing)
    if (persistIdb && info.parameters <= 180_000_000) {
      void saveCheckpointToIdb({ checkpointName: filename, parameters: info.parameters }, tensors, shapes).catch(() => {});
    }
    return info;
  }

  // Probe `./models/kaldera.vrm`, `../avatar/models/kaldera.vrm`, `/models/kaldera.vrm`, and fall back to GitHub Raw CORS URL
  // so her 3D VRM body ALWAYS loads (never stuck on the fallback blob) across GitHub Pages, `:5174/web/`, unbuilt checkouts, and `file://`!
  const REMOTE_VRM_FALLBACK = "https://raw.githubusercontent.com/tjamescouch/kindera/main/files/avatar/models/kaldera.vrm";
  let resolvedVrmUrl = REMOTE_VRM_FALLBACK;
  if (window.location.protocol !== "file:") {
    for (const cand of ["./models/kaldera.vrm", "../avatar/models/kaldera.vrm", "../../files/avatar/models/kaldera.vrm", "/models/kaldera.vrm"]) {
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

    if (route === "/music/tracks" || route === "/music/tracks.json") {
      try {
        const r = await nativeFetch(new URL("./music/tracks.json", window.location.href));
        if (r.ok) return r;
      } catch {}
      return jsonResponse({ ok: true, tracks: [] });
    }
    if (route === "/world/state" || route === "/world/step") {
      return jsonResponse({ ok: true, source: "inbrowser-eye" });
    }
    if (route === "/vision/frame" && method === "POST") {
      try {
        const body = await parseBodyJson(init);
        if (body && typeof body.image === "string" && body.image.startsWith("data:image/") && typeof Image !== "undefined") {
          await new Promise((resolve) => {
            const img = new Image();
            img.onload = () => {
              try {
                const cv = document.createElement("canvas");
                cv.width = 96; cv.height = 96;
                const ctx = cv.getContext("2d");
                ctx.drawImage(img, 0, 0, 96, 96);
                const px = ctx.getImageData(0, 0, 96, 96).data;
                if (typeof engine.ingestRetinalRgba96 === "function") {
                  engine.ingestRetinalRgba96(px, body.source || "eye_viewfinder");
                  broadcastSseNamed("mech", engine.getMechInterp());
                }
              } catch {}
              resolve(null);
            };
            img.onerror = () => resolve(null);
            img.src = body.image;
          });
        }
      } catch {}
      return jsonResponse({ ok: true, mode: "inbrowser-retinal-eye" });
    }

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
    if (route === "/weights/sparse_network") {
      const name = parsed.searchParams.get("name") || "";
      const r = Number(parsed.searchParams.get("r") ?? 0);
      const c = Number(parsed.searchParams.get("c") ?? 0);
      const minSigma = Number(parsed.searchParams.get("sigma") ?? 2.0);
      return jsonResponse(engine.extractSparseSubnetwork({ name, r, c, minSigma }));
    }
    if (route === "/weights/concept_probe") {
      if (hfDownloadPromise) await hfDownloadPromise.catch(() => null);
      const body = method === "POST" ? await parseBodyJson(init) : {};
      const res = engine.probeConceptActivations({
        prompt: body.prompt ?? parsed.searchParams.get("prompt") ?? "The golden dragon guarded a glowing lantern by the sea.",
        baselinePrompt: body.baseline_prompt ?? body.baselinePrompt ?? parsed.searchParams.get("baseline") ?? "The thing was there today.",
        thresholdSigma: Number(body.threshold_sigma ?? body.thresholdSigma ?? parsed.searchParams.get("sigma") ?? 2.5),
        contrastive: (body.contrastive ?? parsed.searchParams.get("contrastive")) !== false && parsed.searchParams.get("contrastive") !== "0",
        maxPerLayer: Number(body.max_per_layer ?? body.maxPerLayer ?? 24),
        basis: String(body.basis ?? parsed.searchParams.get("basis") ?? "ffn"),
      });
      delete res._internalTrace;
      broadcastSseNamed("mech", engine.getMechInterp());
      return jsonResponse(res);
    }
    if (route === "/weights/concept_steer" && method === "POST") {
      if (hfDownloadPromise) await hfDownloadPromise.catch(() => null);
      const body = await parseBodyJson(init);
      const res = engine.steerConceptCircuit({
        prompt: body.prompt || "The golden dragon guarded a glowing lantern by the sea.",
        baselinePrompt: body.baseline_prompt ?? body.baselinePrompt ?? "The thing was there today.",
        thresholdSigma: Number(body.threshold_sigma ?? body.thresholdSigma ?? 2.5),
        gain: Number(body.gain ?? 0.65),
        contrastive: body.contrastive !== false,
        maxNeuronsPerLayer: Number(body.max_neurons_per_layer ?? body.maxNeuronsPerLayer ?? 32),
        basis: String(body.basis || "ffn"),
      });
      broadcastSseNamed("mech", engine.getMechInterp());
      return jsonResponse(res);
    }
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
    if (route === "/weights/filter" && method === "POST") {
      const body = await parseBodyJson(init);
      const res = engine.applyWeightFilter({
        name: body.name || "",
        filter: body.filter || "contrast",
        strength: Number(body.strength ?? 0.45),
        radius: Number(body.radius ?? 2),
        scope: body.scope || "tensor",
        preserveNorm: body.preserve_norm !== false && body.preserveNorm !== false,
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
    if (route === "/diloco/swarm") {
      if (method === "POST") {
        const body = await parseBodyJson(init);
        if (body.disconnect) swarmClient.disconnect();
        else if (body.url) swarmClient.connect(body.url);
        else if (body.push) swarmClient.maybePushOuterDelta(true);
      }
      return jsonResponse({ ok: true, ...swarmClient.getState() });
    }

    if (route === "/diagnostics/state" && method === "GET") {
      return jsonResponse({
        ok: true,
        mode: "inbrowser-webgpu",
        timestamp: Date.now(),
        cotEnabled: Boolean(engine.cotEnabled),
        activeGameMode: coordinator.activeMode,
        model: {
          checkpointName: engine.checkpointName,
          params: engine.paramCount,
          spec: engine.spec,
          backend: engine.backendLabel,
          isBootstrap: engine.isBootstrap,
          sleepCount: engine.autoSleepCount,
        },
        diloco: null,
        publicSwarm: swarmClient.getState(),
        mech: engine.getMechInterp(),
        game: coordinator.getState(),
      });
    }

    if (route === "/motor/pose" && method === "POST") {
      const body = await parseBodyJson(init);
      const gesture = String(body.gesture || "wave_right_hand").trim();
      const cue = String(body.cue || gesture.replace(/_/g, " ")).trim();
      const tr = engine.trainMotorHead(gesture, Number(body.reward ?? 3.0), cue);
      if (gesture && gesture !== "hold_still") {
        coordinator._emitGestureBody(gesture, { joy: 0.72, curiosity: 0.55 }, "joy");
      }
      broadcastSseNamed("mech", engine.getMechInterp());
      return jsonResponse({ ok: true, gesture, trained: tr, motor_readout: engine.lastMotorReadout });
    }

    if (route === "/voice/volume") {
      const body = method === "POST" ? await parseBodyJson(init) : {};
      if (typeof body.volume === "number" && typeof window !== "undefined") {
        window.__HT_MASTER_VOLUME__ = Math.max(0, Math.min(1, body.volume));
      }
      return jsonResponse({ ok: true, volume: typeof window !== "undefined" ? (window.__HT_MASTER_VOLUME__ ?? 0.45) : 0.45 });
    }
    if (route === "/game/state") return jsonResponse(coordinator.getState());
    if (route === "/game/action" && method === "POST") {
      const body = await parseBodyJson(init);
      const { action, hint, mode, episodes, durationSec, reward, includeCode, partner } = body;
      if (partner === "human" || partner === "nontwin_llm") {
        coordinator.setCoopPartner(partner, false);
      }
      if (mode && mode !== coordinator.activeMode) {
        coordinator.setAutoPlay(false);
        coordinator.activeMode = mode;
      }
      const m = coordinator.activeMode;
      let st;
      if (m === "chat") {
        if ((action === "send" || (action === "step" && hint)) && hfDownloadPromise) {
          try { await hfDownloadPromise; } catch {}
        }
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
        if (action === "set_partner") st = coordinator.setCoopPartner(partner || "nontwin_llm", true);
        else if (action === "start" || action === "reset") st = coordinator.startArenaMatch(m, true);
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
      if (wantSleep && wantFlush) coordinator.flushWorkingContextPreserveHistory("auto_sleep");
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
      coordinator.flushWorkingContextPreserveHistory("manual_flush_kv");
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
          ? ""
          : String(body.systemPrompt ?? "").replace(/\s+/g, " ").trim().slice(0, 600);
        engine.activeSystemPrompt = coordinator.systemPrompt;
        if (engine.contextHistory.length <= 1 && (!engine.contextHistory[0] || engine.contextHistory[0].kind === "boot_probe")) {
          engine.contextHistory = [];
          engine.recordBootContextProbe(coordinator.systemPrompt);
        }
        try {
          window.localStorage?.setItem("kindera_browser_system_prompt", coordinator.systemPrompt);
        } catch {}
        broadcastSseNamed("game", coordinator.getState());
      }
      return jsonResponse({ ok: true, systemPrompt: coordinator.systemPrompt, defaultSystemPrompt: "" });
    }

    if (route === "/temperature" && method === "POST") {
      const body = await parseBodyJson(init);
      if ("temperature" in body) {
        engine.temperatureOverride = body.temperature === null ? null : Math.max(0.0, Math.min(1.5, Number(body.temperature)));
      }
      if ("include_code" in body) engine.includeCode = Boolean(body.include_code);
      if ("cot_enabled" in body) engine.cotEnabled = Boolean(body.cot_enabled);
      if ("force_cpu" in body) {
        await engine.setForceCpu(Boolean(body.force_cpu));
        broadcastSseNamed("mech", engine.getMechInterp());
      }
      return jsonResponse({
        ok: true,
        temperature: engine.temperatureOverride ?? 0.42,
        include_code: engine.includeCode,
        cot_enabled: engine.cotEnabled,
        force_cpu: Boolean(engine.forceCpu),
        compute_backend: engine.backendLabel,
      });
    }

    if (route === "/voice/claimed") return jsonResponse({ ok: true, claimed: true });
    if (route === "/voice/referee" && method === "POST") {
      const body = await parseBodyJson(init);
      coordinator.refereeMuted = Boolean(body.muted);
      return jsonResponse({ ok: true, refereeMuted: coordinator.refereeMuted });
    }
    if (route === "/voice/volume") {
      if (method === "POST") {
        const body = await parseBodyJson(init);
        if (typeof body.volume === "number" && Number.isFinite(body.volume)) {
          window.__HT_EFFECTIVE_VOICE_VOLUME__ = Math.max(0, Math.min(1, body.volume));
        }
      }
      return jsonResponse({ ok: true, volume: window.__HT_EFFECTIVE_VOICE_VOLUME__ ?? window.__HT_MASTER_VOLUME__ ?? 0.45 });
    }
    if (route === "/tts") {
      // Return 503 so `index.html` routes speech cleanly through Kokoro / Web Speech + `sharedVoiceMasterGain` + 3D VRM lip-sync!
      return new Response("browser speechSynthesis active", { status: 503 });
    }
    if (route === "/vision/frame") return jsonResponse({ ok: true, id: "browser-eye-frame" });

    return nativeFetch(input, init);
  };

  window.fetch = interceptFetch;

  const origApplyReward = engine.applyRewardWeightUpdate.bind(engine);
  engine.applyRewardWeightUpdate = (opts) => {
    const out = origApplyReward(opts);
    swarmClient.maybePushOuterDelta(false);
    return out;
  };

  const runtime = { engine, coordinator, tokenizer, swarmClient, interceptFetch, EventSource: InBrowserEventSource, loadNpzBlobIntoRuntime };
  window.__KINDERA_WEB_RUNTIME__ = runtime;

  const isScannerIframe = window.parent !== window || /weights\.html/i.test(window.location.pathname);

  const HF_GOLDEN_84M_URL = "https://huggingface.co/tjamescouch/kindera-lily-84m/resolve/main/golden_lily_84m_v1.npz";
  const HF_GOLDEN_84M_BYTES = 340971760;
  const HF_GEN1_84M_URL = "https://huggingface.co/tjamescouch/kindera-lily-84m/resolve/v1.0-gen1/golden_lily_84m_v1.npz";
  const HF_GEN1_84M_BYTES = 337178138;
  const HF_BIGGEST_16B_URL = "https://huggingface.co/tjamescouch/kindera-biggest-lily-1.6b/resolve/main/biggest_lily_1.61b_fp16.npz";
  const HF_BIGGEST_16B_BYTES = 3224818816;
  const searchParams = new URLSearchParams(window.location.search);
  const rawModelParam = (searchParams.get("model") || searchParams.get("hf") || "").trim();
  let savedModelKey = "";
  try { savedModelKey = String(window.localStorage?.getItem("kindera_selected_model_key") || "").trim(); } catch {}
  const wantTinyBootstrap = /^(tiny|bootstrap|mini|scratch|0|false)$/i.test(rawModelParam) || (!rawModelParam && savedModelKey === "tiny");
  const wantGen1DeepLink = /^(gen1|v1|v1\.0-gen1|84m-gen1)$/i.test(rawModelParam) || (!rawModelParam && savedModelKey === "gen1");
  const want16bDeepLink = /^(1\.6b|1\.61b|16b|1610m|biggest|top|kindera-biggest-lily-1\.6b)$/i.test(rawModelParam) || (!rawModelParam && savedModelKey === "1.6b");
  const isLocalHost = /^(localhost|127\.0\.0\.1)$/i.test(window.location.hostname || "") || window.location.protocol === "file:";
  const want84mDeepLink = !wantTinyBootstrap && !want16bDeepLink && !wantGen1DeepLink && (
    /^(84m|85m|gen2|golden|hf|kindera-lily-84m|1|true)$/i.test(rawModelParam) ||
    savedModelKey === "84m" ||
    (!isLocalHost && !searchParams.get("npz"))
  );
  let activeHfTierKey = want16bDeepLink ? "1.6b" : (wantGen1DeepLink ? "gen1" : (want84mDeepLink ? "84m" : "tiny"));
  const dynamicHfModels = new Map();

  function syncLiveHfSelectUi(key = activeHfTierKey) {
    activeHfTierKey = key;
    try {
      if (key && key !== "custom") window.localStorage?.setItem("kindera_selected_model_key", key);
    } catch {}
    const liveSel = document.getElementById("kw-live-hf-select");
    if (liveSel && Array.from(liveSel.options).some((o) => o.value === key)) liveSel.value = key;
    const cardSel = document.getElementById("kw-model-tier-select");
    if (cardSel && Array.from(cardSel.options).some((o) => o.value === key)) cardSel.value = key;
  }
  let hfDownloading = false;
  let hfDownloadPromise = null;

  function syncMenuTriggerBadge(customShort = null) {
    const trigLbl = document.getElementById("kw-menu-summary");
    if (!trigLbl) return;
    if (customShort) {
      trigLbl.textContent = customShort;
      return;
    }
    const h = engine.health();
    const fmt = h.parameters >= 1e9 ? `${(h.parameters / 1e9).toFixed(2)}B` : `${(h.parameters / 1e6).toFixed(2)}M`;
    trigLbl.textContent = `File · ${fmt}`;
  }

  let activeHfAbort = null;
  const HF_NPZ_CACHE_NAME = "kindera-hf-npz-cache-v1";
  const HF_NPZ_CACHE_TTL_MS = 30 * 24 * 60 * 60 * 1000; // 30 days persistent browser cache
  const HF_SHARD_BYTES = 24 * 1024 * 1024; // 24 MB shards bypass Chromium's 2.0 GB single-entry CacheStorage limit for 3.22 GB 1.61B!

  function hfManifestKey(url) { return `hf_manifest_v2::${url}`; }
  function hfShardCacheUrl(url, idx) { return `${url}${url.includes("?") ? "&" : "?"}__kindera_shard_v2=${idx}`; }
  function hfShardIdbKey(url, idx) { return `hf_blob_shard_v2::${url}::${idx}`; }

  async function readHfShard(cache, url, idx) {
    if (cache) {
      try {
        const hit = await cache.match(hfShardCacheUrl(url, idx));
        if (hit) {
          const b = await hit.blob();
          if (b && b.size > 0) return b;
        }
      } catch {}
    }
    try {
      const idbBlob = await idbGet("checkpoints", hfShardIdbKey(url, idx));
      if (idbBlob && idbBlob.size > 0) return idbBlob instanceof Blob ? idbBlob : new Blob([idbBlob]);
    } catch {}
    return null;
  }

  async function writeHfShard(cache, url, idx, shardBlob) {
    let wroteCache = false;
    if (cache) {
      try {
        await cache.put(
          hfShardCacheUrl(url, idx),
          new Response(shardBlob, {
            status: 200,
            headers: { "Content-Type": "application/octet-stream", "Content-Length": String(shardBlob.size) },
          }),
        );
        wroteCache = true;
      } catch {}
    }
    if (!wroteCache) {
      try { await idbSet("checkpoints", hfShardIdbKey(url, idx), shardBlob); } catch {}
    }
  }

  async function readHfManifest(url) {
    try {
      const m = await idbGet("metadata", hfManifestKey(url));
      if (m && typeof m === "object") return m;
    } catch {}
    return null;
  }

  async function writeHfManifest(url, meta) {
    try { await idbSet("metadata", hfManifestKey(url), meta); } catch {}
  }

  async function readCachedHfBlob(url, minExpectedBytes = 1024 * 1024) {
    const cache = (typeof caches !== "undefined" && typeof caches.open === "function")
      ? await caches.open(HF_NPZ_CACHE_NAME).catch(() => null)
      : null;
    try {
      // 1. Check v2 24-MB sharded manifest first (supports 3.22 GB 1.61B & 337 MB 85M with zero 2 GB Chromium cap!)
      const man = await readHfManifest(url);
      if (man && man.complete && Number(man.shardCount) > 0) {
        if (man.cachedAt > 0 && Date.now() - man.cachedAt <= HF_NPZ_CACHE_TTL_MS) {
          const shards = [];
          let total = 0;
          let ok = true;
          for (let i = 0; i < man.shardCount; i++) {
            const sb = await readHfShard(cache, url, i);
            if (!sb) { ok = false; break; }
            shards.push(sb);
            total += sb.size;
          }
          const expectedMin = Number(man.totalBytes) > 0 ? Number(man.totalBytes) * 0.98 : Math.max(1024, minExpectedBytes * 0.85);
          if (ok && total >= expectedMin) {
            return new Blob(shards, { type: "application/octet-stream" });
          }
        }
      }
      // 2. Backwards-compatible v1 single-entry CacheStorage hit
      if (cache) {
        const hit = await cache.match(url);
        if (hit) {
          const cachedAt = Number(hit.headers.get("x-kindera-cached-at") || 0);
          if (!(cachedAt > 0 && Date.now() - cachedAt > HF_NPZ_CACHE_TTL_MS)) {
            const blob = await hit.blob();
            if (blob && blob.size >= minExpectedBytes * 0.85) return blob;
          }
          await cache.delete(url).catch(() => {});
        }
      }
    } catch {}
    return null;
  }

  async function writeCachedHfBlob(url, blob) {
    if (!blob || !blob.size) return;
    try { navigator.storage?.persist?.().catch(() => {}); } catch {}
    const cache = (typeof caches !== "undefined" && typeof caches.open === "function")
      ? await caches.open(HF_NPZ_CACHE_NAME).catch(() => null)
      : null;
    const shardCount = Math.ceil(blob.size / HF_SHARD_BYTES);
    for (let i = 0; i < shardCount; i++) {
      const slice = blob.slice(i * HF_SHARD_BYTES, Math.min(blob.size, (i + 1) * HF_SHARD_BYTES));
      await writeHfShard(cache, url, i, slice);
    }
    await writeHfManifest(url, { url, totalBytes: blob.size, shardCount, savedShards: shardCount, complete: true, cachedAt: Date.now() });
  }

  async function streamBlobChunked(url, fallbackBytes, onPct, { label = "Checkpoint", forceRedownload = false, hfToken = "" } = {}) {
    if (!forceRedownload) {
      const minCacheCheck = fallbackBytes > 0 ? Math.min(fallbackBytes, 50_000_000) : 1024;
      const cachedBlob = await readCachedHfBlob(url, minCacheCheck);
      if (cachedBlob) {
        const sizeLabel = cachedBlob.size >= 1e9
          ? `${(cachedBlob.size / (1024 ** 3)).toFixed(2)} GB`
          : `${(cachedBlob.size / (1024 ** 2)).toFixed(0)} MB`;
        showTopLoadProgress({
          title: `⚡ Restoring ${label} from Local Disk Cache`,
          pct: 90,
          sub: `Cached locally (${sizeLabel} · 0 MB network download)`,
          eta: "Cached ✓",
        });
        onPct?.(100, cachedBlob.size, cachedBlob.size, { cached: true });
        return cachedBlob;
      }
    }
    if (activeHfAbort) {
      try { activeHfAbort.abort(); } catch {}
    }
    try { navigator.storage?.persist?.().catch(() => {}); } catch {}
    const cache = (typeof caches !== "undefined" && typeof caches.open === "function")
      ? await caches.open(HF_NPZ_CACHE_NAME).catch(() => null)
      : null;

    // Check for any interrupted partial download shards so even a half-finished 3.22 GB download resumes via HTTP Range!
    const subBlobs = [];
    let resumeBytes = 0;
    let nextShardIdx = 0;
    if (!forceRedownload) {
      const partialMan = await readHfManifest(url);
      if (partialMan && !partialMan.complete && Number(partialMan.savedShards) > 0) {
        for (let i = 0; i < partialMan.savedShards; i++) {
          const sb = await readHfShard(cache, url, i);
          if (!sb) break;
          subBlobs.push(sb);
          resumeBytes += sb.size;
          nextShardIdx = i + 1;
        }
      }
    }

    const ctrl = typeof AbortController !== "undefined" ? new AbortController() : null;
    activeHfAbort = ctrl;
    showTopLoadProgress({
      title: resumeBytes > 0 ? `🤗 Resuming ${label} from ${(resumeBytes / (1024 * 1024)).toFixed(0)} MB…` : `🤗 Connecting to Hugging Face (${label})…`,
      pct: 1,
      sub: "Opening CDN stream…",
      eta: "",
    });
    const tStart = performance.now();
    const fetchHeaders = resumeBytes > 0 ? { Range: `bytes=${resumeBytes}-` } : undefined;
    const resp = await nativeFetch(url, { mode: "cors", credentials: "omit", headers: fetchHeaders, signal: ctrl?.signal });
    if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching Hugging Face checkpoint`);
    if (resumeBytes > 0 && resp.status !== 206) {
      subBlobs.length = 0;
      resumeBytes = 0;
      nextShardIdx = 0;
    }
    const contentLen = Number(resp.headers.get("content-length") || 0);
    const totalBytes = contentLen > 0 ? (resumeBytes + contentLen) : fallbackBytes;
    if (!resp.body || typeof resp.body.getReader !== "function") {
      const fullBlob = await resp.blob();
      await writeCachedHfBlob(url, fullBlob);
      return fullBlob;
    }
    const reader = resp.body.getReader();
    let chunks = [];
    let chunkBytes = 0;
    let received = resumeBytes;
    let netReceived = 0;
    let lastUiMs = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      chunkBytes += value.byteLength;
      received += value.byteLength;
      netReceived += value.byteLength;
      if (chunkBytes >= HF_SHARD_BYTES) {
        const shardBlob = new Blob(chunks, { type: "application/octet-stream" });
        subBlobs.push(shardBlob);
        chunks = [];
        chunkBytes = 0;
        const sIdx = nextShardIdx++;
        await writeHfShard(cache, url, sIdx, shardBlob);
        void writeHfManifest(url, { url, totalBytes, savedShards: nextShardIdx, complete: false, cachedAt: Date.now() });
      }
      const now = performance.now();
      if (now - lastUiMs > 90) {
        lastUiMs = now;
        const pct = totalBytes > 0 ? Math.min(100, Math.round((received / totalBytes) * 100)) : 0;
        const elapsedSec = Math.max(0.1, (now - tStart) / 1000);
        const mbPerSec = (netReceived / (1024 * 1024)) / elapsedSec;
        const remSec = totalBytes > received && mbPerSec > 0.1
          ? Math.ceil(((totalBytes - received) / (1024 * 1024)) / mbPerSec)
          : 0;
        const sizeStr = totalBytes >= 1e9
          ? `${(received / (1024 ** 3)).toFixed(2)} / ${(totalBytes / (1024 ** 3)).toFixed(2)} GB`
          : `${(received / (1024 ** 2)).toFixed(0)} / ${(totalBytes / (1024 ** 2)).toFixed(0)} MB`;
        showTopLoadProgress({
          title: `⬇️ Downloading ${label}`,
          pct,
          sub: `${sizeStr} · ${mbPerSec.toFixed(1)} MB/s (saving 24 MB local disk shards)`,
          eta: remSec > 0 ? `~${remSec}s left` : "",
        });
        onPct?.(pct, received, totalBytes, { cached: false });
      }
    }
    if (chunks.length) {
      const shardBlob = new Blob(chunks, { type: "application/octet-stream" });
      subBlobs.push(shardBlob);
      chunks = [];
      const sIdx = nextShardIdx++;
      await writeHfShard(cache, url, sIdx, shardBlob);
    }
    await writeHfManifest(url, { url, totalBytes: received, shardCount: nextShardIdx, savedShards: nextShardIdx, complete: true, cachedAt: Date.now() });
    onPct?.(100, received, totalBytes, { cached: false });
    return new Blob(subBlobs, { type: "application/octet-stream" });
  }

  async function activateMiniLily187M() {
    if (hfDownloading && activeHfAbort) {
      try { activeHfAbort.abort(); } catch {}
      hfDownloading = false;
      hfDownloadPromise = null;
    }
    showTopLoadProgress({ title: "🪶 Switching to Mini-Lily 1.87M…", pct: 65, sub: "Building 4-layer 128d Selection Calculus weights…", eta: "0 MB" });
    const boot = makeBootstrapMiniBrain(tokenizer.vocabSize, 20261226);
    const info = await engine.hotSwapTensors(boot.tensors, boot.shapes, "bootstrap-mini-lily-1.87m.npz", {
      isBootstrap: true,
      onProgress: (msg) => updateHudPill(msg),
    });
    syncLiveHfSelectUi("tiny");
    updateHudPill();
    syncMenuTriggerBadge();
    coordinator.clearKvOnSwap = engine.clearKvCache("mini_lily_swap");
    broadcastSseNamed("mech", engine.getMechInterp());
    broadcastSseNamed("game", coordinator.getState());
    try {
      const ctIframe = document.getElementById("ct-frame") || document.getElementById("ct-iframe");
      ctIframe?.contentWindow?.postMessage({ type: "kindera-checkpoint-swapped", checkpointName: "bootstrap-mini-lily-1.87m.npz", parameters: info.parameters }, "*");
      window.dispatchEvent(new CustomEvent("kindera-checkpoint-swapped", { detail: info }));
    } catch {}
    showTopLoadProgress({ title: "✓ Mini-Lily 1.87M Active", pct: 100, sub: "4L × 128d · Instant zero-download model ready in Scanner & Chat", eta: "Ready", done: true });
    return info;
  }

  async function streamHuggingFace16B({ skipConfirm = false } = {}) {
    if (hfDownloading && hfDownloadPromise) return hfDownloadPromise;
    const hf16Btn = document.getElementById("kw-load-hf-16b");
    if (!engine.isBootstrap && engine.paramCount >= 1_200_000_000) {
      if (hf16Btn) hf16Btn.textContent = "✓ 1.61B Biggest-Lily Active";
      updateHudPill();
      syncMenuTriggerBadge();
      return { parameters: engine.paramCount, cached: true };
    }
    const memCheck = assessBrowserMemory({
      gpuMaxBufferSize: engine.gpu?.device?.limits?.maxBufferSize || 0,
    });
    const hasCached16b = Boolean(await readCachedHfBlob(HF_BIGGEST_16B_URL, 900 * 1024 * 1024));
    if (!skipConfirm && !hasCached16b && typeof window !== "undefined" && typeof window.confirm === "function") {
      const proceed = window.confirm(
        `👑 Load Top-of-the-Line Biggest-Lily 1.61B from Hugging Face?\n\n` +
        `• Checkpoint: tjamescouch/kindera-biggest-lily-1.6b (3.22 GB fp16, 14L×3072d, 512 ctx)\n` +
        `• Cached in your browser for 30 days after the first download\n` +
        `• Detected device: ${memCheck.summary}\n\n` +
        `Start 3.22 GB stream now?`
      );
      if (!proceed) {
        syncLiveHfSelectUi(activeHfTierKey);
        return null;
      }
    }
    hfDownloading = true;
    const origTxt = "Load 1.61B Biggest-Lily (HF · 3.22 GB)";
    if (hf16Btn) {
      hf16Btn.disabled = true;
      hf16Btn.style.opacity = "0.78";
    }
    const startBtn = document.getElementById("kw-start-84m-btn") || document.getElementById("kw-start-btn");
    hfDownloadPromise = (async () => {
      try {
        updateHudPill("Connecting to Hugging Face (1.61B fp16)…");
        syncMenuTriggerBadge("File · 0%");
        if (hf16Btn) hf16Btn.textContent = "Streaming 1.61B (0%)…";
        const blob = await streamBlobChunked(HF_BIGGEST_16B_URL, HF_BIGGEST_16B_BYTES, (pct, rec, tot) => {
          const gb = (rec / (1024 ** 3)).toFixed(2);
          const totGb = (tot / (1024 ** 3)).toFixed(2);
          updateHudPill(`Streaming 1.61B: ${pct}% (${gb}/${totGb} GB)…`);
          syncMenuTriggerBadge(`File · ${pct}%`);
          if (hf16Btn) hf16Btn.textContent = `Streaming 1.61B (${pct}%)…`;
          if (startBtn) startBtn.textContent = `▶ Enter Kindera (Streaming 1.61B · ${pct}%)`;
        }, { label: "Biggest-Lily 1.61B" });
        if (hf16Btn) hf16Btn.textContent = "Staging 1.61B fp16 to WebGPU…";
        syncMenuTriggerBadge("File · Staging 1.61B");
        const loaded = await loadNpzBlobIntoRuntime(blob, "biggest_lily_1.61b_fp16.npz", false, { skipMemoryConfirm: true });
        syncMenuTriggerBadge();
        if (loaded) syncLiveHfSelectUi("1.6b");
        if (hf16Btn) hf16Btn.textContent = loaded ? "✓ 1.61B Biggest-Lily Active" : origTxt;
        const hf84Btn = document.getElementById("kw-load-hf-84m");
        if (hf84Btn && loaded) hf84Btn.textContent = "Load 85.2M Gen-2 (Hugging Face)";
        if (startBtn && loaded) startBtn.textContent = "▶ Enter Kindera (1.61B Ready)";
        return loaded;
      } catch (err) {
        console.error("HF 1.61B download failed:", err);
        updateHudPill(`HF 1.61B load failed: ${err?.message || err}`);
        syncMenuTriggerBadge();
        if (hf16Btn) hf16Btn.textContent = origTxt;
        return null;
      } finally {
        hfDownloading = false;
        hfDownloadPromise = null;
        if (hf16Btn) {
          hf16Btn.disabled = false;
          hf16Btn.style.opacity = "1";
        }
      }
    })();
    return hfDownloadPromise;
  }

  async function streamHuggingFaceGen1() {
    if (hfDownloading && hfDownloadPromise) return hfDownloadPromise;
    if (!engine.isBootstrap && engine.checkpointName === "gen1_baseline_84m.npz") {
      syncLiveHfSelectUi("gen1");
      updateHudPill();
      syncMenuTriggerBadge();
      return { parameters: engine.paramCount, cached: true };
    }
    hfDownloading = true;
    const hfGen1Btn = document.getElementById("kw-load-hf-gen1");
    const origTxt = "Load 84.3M Gen-1 Baseline (v1.0-gen1)";
    if (hfGen1Btn) hfGen1Btn.disabled = true;
    hfDownloadPromise = (async () => {
      try {
        updateHudPill("Connecting to Hugging Face (84.3M Gen-1 v1.0-gen1)…");
        syncMenuTriggerBadge("File · 0%");
        const blob = await streamBlobChunked(HF_GEN1_84M_URL, HF_GEN1_84M_BYTES, (pct, rec, tot) => {
          const mb = (rec / (1024 * 1024)).toFixed(0);
          const totMb = (tot / (1024 * 1024)).toFixed(0);
          updateHudPill(`Streaming Gen-1 84M: ${pct}% (${mb}/${totMb} MB)…`);
          syncMenuTriggerBadge(`File · ${pct}%`);
          if (hfGen1Btn) hfGen1Btn.textContent = `Streaming Gen-1 (${pct}%)…`;
        }, { label: "Gen-1 Baseline 84.3M" });
        const loaded = await loadNpzBlobIntoRuntime(blob, "gen1_baseline_84m.npz", false, { skipMemoryConfirm: true });
        syncMenuTriggerBadge();
        if (loaded) syncLiveHfSelectUi("gen1");
        if (hfGen1Btn) hfGen1Btn.textContent = loaded ? "✓ 84.3M Gen-1 Baseline Active" : origTxt;
        const hf84Btn = document.getElementById("kw-load-hf-84m");
        if (hf84Btn && loaded) hf84Btn.textContent = "Load 85.2M Gen-2 (Hugging Face)";
        return loaded;
      } catch (err) {
        console.error("HF Gen-1 download failed:", err);
        updateHudPill(`HF Gen-1 load failed: ${err?.message || err}`);
        syncMenuTriggerBadge();
        if (hfGen1Btn) hfGen1Btn.textContent = origTxt;
        return null;
      } finally {
        hfDownloading = false;
        hfDownloadPromise = null;
        if (hfGen1Btn) hfGen1Btn.disabled = false;
      }
    })();
    return hfDownloadPromise;
  }

  function registerCustomHfSelectOption(tierKey, displayLabel) {
    for (const selId of ["kw-live-hf-select", "kw-model-tier-select"]) {
      const sel = document.getElementById(selId);
      if (!sel) continue;
      let opt = Array.from(sel.options).find((o) => o.value === tierKey);
      if (!opt) {
        opt = document.createElement("option");
        opt.value = tierKey;
        const customOpt = Array.from(sel.options).find((o) => o.value === "custom");
        if (customOpt) sel.insertBefore(opt, customOpt);
        else sel.appendChild(opt);
      }
      opt.textContent = displayLabel;
    }
  }

  async function streamHuggingFaceUrl(url, filename = "hf_checkpoint.npz", tierKey = "custom", { expectedBytes = 0, hfToken = "", displayLabel = "" } = {}) {
    if (hfDownloading && hfDownloadPromise) return hfDownloadPromise;
    hfDownloading = true;
    hfDownloadPromise = (async () => {
      try {
        updateHudPill(`Connecting to Hugging Face (${filename})…`);
        syncMenuTriggerBadge("File · 0%");
        const blob = await streamBlobChunked(url, expectedBytes, (pct, rec, tot) => {
          const mb = (rec / (1024 * 1024)).toFixed(1);
          const totMb = tot > 0 ? `${(tot / (1024 * 1024)).toFixed(1)} MB` : "stream";
          updateHudPill(`Streaming ${filename}: ${pct}% (${mb} / ${totMb})…`);
          syncMenuTriggerBadge(tot > 0 ? `File · ${pct}%` : `File · ${mb}MB`);
        }, { label: displayLabel || filename, hfToken });
        showTopLoadProgress({
          title: `🧠 Unpacking ${displayLabel || filename}…`,
          pct: 98,
          sub: engine.gpu ? "Uploading tensors to WebGPU…" : "Preparing CPU-f32 tensors…",
        });
        const loaded = await loadNpzBlobIntoRuntime(blob, filename, true, { skipMemoryConfirm: false });
        syncMenuTriggerBadge();
        if (loaded) {
          if (tierKey && tierKey !== "custom") {
            registerCustomHfSelectOption(tierKey, displayLabel || `🤗 ${filename}`);
            syncLiveHfSelectUi(tierKey);
          }
          showTopLoadProgress({
            title: `✓ ${displayLabel || filename} Active`,
            pct: 100,
            sub: `${(loaded.parameters >= 1e9 ? `${(loaded.parameters / 1e9).toFixed(2)}B` : `${(loaded.parameters / 1e6).toFixed(2)}M`)} params · ${engine.gpu ? "WebGPU" : "CPU-f32"}`,
            done: true,
          });
        }
        return loaded;
      } catch (err) {
        console.error("Custom HF load failed:", err);
        const msg = String(err?.message || err);
        updateHudPill(`HF load failed: ${msg}`);
        showTopLoadProgress({ title: "⚠️ Hugging Face Load Failed", pct: 100, sub: msg, error: true });
        syncMenuTriggerBadge();
        return null;
      } finally {
        hfDownloading = false;
        hfDownloadPromise = null;
      }
    })();
    return hfDownloadPromise;
  }

  let sessionHfToken = "";
  async function loadCustomHfSpec(rawInput, { hfToken = sessionHfToken, selectedRfilename = "" } = {}) {
    const parsed = parseCustomHfInput(rawInput);
    if (!parsed) {
      throw new Error("Enter owner/repo (e.g. tjamescouch/kindera-lily-84m), a Hugging Face URL, or a direct .npz URL.");
    }
    if (hfToken) sessionHfToken = hfToken.trim();
    try { window.localStorage?.setItem("kindera_last_custom_hf", String(rawInput).trim()); } catch {}

    if (parsed.kind === "direct_url") {
      const key = `hf::url::${parsed.url}`;
      const shortLabel = parsed.repoId
        ? `🤗 ${parsed.repoId.split("/").pop()} (${parsed.filename})`
        : `🔗 ${parsed.filename}`;
      dynamicHfModels.set(key, { repoId: parsed.repoId || parsed.filename, url: parsed.url, filename: parsed.filename, label: shortLabel });
      return await streamHuggingFaceUrl(parsed.url, parsed.filename, key, { hfToken: sessionHfToken, displayLabel: shortLabel });
    }

    const files = await resolveHuggingFaceRepoNpzFiles(parsed.repoId, parsed.revision, {
      fetchFn: nativeFetch,
      hfToken: sessionHfToken,
    });
    const hint = (selectedRfilename || parsed.fileHint || "").trim();
    let chosen = hint
      ? (files.find((f) => f.rfilename === hint || f.filename === hint || f.rfilename.toLowerCase().endsWith(hint.toLowerCase())) || null)
      : null;
    if (!chosen) {
      if (files.length === 1) chosen = files[0];
      else return { needsFileChoice: true, repoId: parsed.repoId, revision: parsed.revision, files };
    }
    const key = `hf::${parsed.repoId}@${parsed.revision}::${chosen.rfilename}`;
    const revSuffix = parsed.revision && parsed.revision !== "main" ? `@${parsed.revision}` : "";
    const shortLabel = `🤗 ${parsed.repoId.split("/").pop()}${revSuffix} (${chosen.filename})`;
    dynamicHfModels.set(key, { repoId: parsed.repoId, url: chosen.url, filename: chosen.filename, sizeBytes: chosen.sizeBytes || 0, label: shortLabel });
    return await streamHuggingFaceUrl(chosen.url, chosen.filename, key, {
      expectedBytes: chosen.sizeBytes || 0,
      hfToken: sessionHfToken,
      displayLabel: shortLabel,
    });
  }

  function openCustomHfModal() {
    if (typeof document === "undefined" || !document.body) return Promise.resolve(null);
    return new Promise((resolve) => {
      document.getElementById("kw-custom-hf-modal")?.remove();
      let lastInput = "tjamescouch/kindera-lily-84m";
      try {
        const saved = window.localStorage?.getItem("kindera_last_custom_hf");
        if (saved && saved.trim()) lastInput = saved.trim();
      } catch {}

      const backdrop = document.createElement("div");
      backdrop.id = "kw-custom-hf-modal";
      backdrop.setAttribute("role", "dialog");
      backdrop.setAttribute("aria-modal", "true");
      backdrop.setAttribute("aria-label", "Load Custom Hugging Face Repository or .npz URL");
      backdrop.style.cssText = [
        "position:fixed", "inset:0", "z-index:2147483350",
        "display:flex", "align-items:center", "justify-content:center", "padding:16px",
        "background:rgba(3,7,14,0.72)", "backdrop-filter:blur(8px)",
        "font:500 12px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace", "color:#e2e8f0",
      ].join(";");

      const presetRepos = [
        { label: "lily-84m (Gen-2)", val: "tjamescouch/kindera-lily-84m" },
        { label: "lily-84m@v1.0-gen1", val: "tjamescouch/kindera-lily-84m@v1.0-gen1" },
        { label: "biggest-lily-1.6b", val: "tjamescouch/kindera-biggest-lily-1.6b" },
      ];
      for (const [, m] of dynamicHfModels) {
        if (m.repoId && m.repoId.includes("/") && !presetRepos.some((p) => p.val === m.repoId)) {
          presetRepos.push({ label: m.repoId.split("/").pop(), val: m.repoId });
        }
      }

      backdrop.innerHTML = `
        <div id="kw-custom-hf-card" style="width:min(470px, calc(100vw - 24px));padding:16px 18px;border-radius:13px;background:rgba(9,15,24,0.98);border:1.5px solid rgba(45,212,191,0.58);box-shadow:0 22px 54px rgba(0,0,0,0.88)">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:10px">
            <div style="font-size:13px;font-weight:800;color:#ecfeff">🤗 Load Hugging Face Repo or .npz URL</div>
            <button id="kw-chf-close" type="button" aria-label="Close" style="background:transparent;border:0;color:#94a3b8;font-size:14px;cursor:pointer;padding:2px 6px">✕</button>
          </div>
          <div style="font-size:11px;color:#94a3b8;margin-bottom:8px">
            Paste any <b>owner/repo</b>, <b>owner/repo@branch</b>, full <b>huggingface.co/…</b> link, or direct <b>.npz</b> URL:
          </div>
          <div style="display:flex;gap:6px;margin-bottom:8px">
            <input id="kw-chf-input" type="text" spellcheck="false" autocomplete="off" value="${lastInput.replace(/"/g, "&quot;")}" placeholder="owner/repo@branch or https://huggingface.co/..." style="flex:1;min-width:0;padding:8px 10px;border-radius:8px;background:rgba(15,23,36,0.96);border:1px solid rgba(94,234,212,0.45);color:#f8fafc;font:600 11.5px ui-monospace,Menlo,monospace;outline:none" />
            <button id="kw-chf-browse" type="button" title="Inspect .npz files in this Hugging Face repository" style="padding:8px 10px;border-radius:8px;background:rgba(30,41,59,0.92);border:1px solid rgba(148,163,184,0.38);color:#e2e8f0;font:700 11px ui-monospace,Menlo,monospace;cursor:pointer;flex-shrink:0">🔍 Files</button>
          </div>
          <div id="kw-chf-presets" style="display:flex;flex-wrap:wrap;gap:5px;margin-bottom:9px">
            ${presetRepos.slice(0, 5).map((p) => `<button type="button" data-hf-preset="${p.val.replace(/"/g, "&quot;")}" style="padding:3px 7px;border-radius:6px;background:rgba(15,118,110,0.22);border:1px solid rgba(45,212,191,0.32);color:#99f6e4;font:600 10px ui-monospace,Menlo,monospace;cursor:pointer">${p.label}</button>`).join("")}
          </div>
          <div id="kw-chf-file-row" style="display:none;margin-bottom:9px">
            <label for="kw-chf-file-select" style="display:block;font-size:10.5px;color:#5eead4;font-weight:700;margin-bottom:4px">Select .npz checkpoint in repo:</label>
            <select id="kw-chf-file-select" style="width:100%;padding:6px 8px;border-radius:7px;background:rgba(15,23,36,0.96);border:1px solid rgba(94,234,212,0.42);color:#f1f5f9;font:600 11px ui-monospace,Menlo,monospace;cursor:pointer"></select>
          </div>
          <details style="margin-bottom:10px;font-size:10.5px;color:#94a3b8">
            <summary style="cursor:pointer;user-select:none">🔑 Optional HF Read Token (only for private/gated repos)</summary>
            <input id="kw-chf-token" type="password" autocomplete="off" value="${sessionHfToken.replace(/"/g, "&quot;")}" placeholder="hf_..." style="margin-top:6px;width:100%;box-sizing:border-box;padding:6px 9px;border-radius:7px;background:rgba(15,23,36,0.95);border:1px solid rgba(148,163,184,0.32);color:#f1f5f9;font:600 11px ui-monospace,Menlo,monospace" />
          </details>
          <div id="kw-chf-status" style="display:none;margin-bottom:10px;padding:7px 9px;border-radius:7px;font-size:11px;word-break:break-word"></div>
          <div style="display:flex;justify-content:flex-end;gap:8px">
            <button id="kw-chf-cancel" type="button" style="padding:7px 12px;border-radius:8px;background:transparent;border:1px solid rgba(148,163,184,0.35);color:#cbd5e1;font:600 11.5px ui-monospace,Menlo,monospace;cursor:pointer">Cancel</button>
            <button id="kw-chf-load" type="button" style="padding:7px 14px;border-radius:8px;background:linear-gradient(180deg,rgba(13,148,136,0.85),rgba(15,118,110,0.85));border:1px solid rgba(94,234,212,0.72);color:#ecfeff;font:700 11.5px ui-monospace,Menlo,monospace;cursor:pointer">⬇ Stream &amp; Load</button>
          </div>
        </div>
      `;

      for (const evtName of ["click", "mousedown", "mouseup", "pointerdown", "pointerup", "touchstart", "keydown"]) {
        backdrop.addEventListener(evtName, (ev) => ev.stopPropagation());
      }
      document.body.appendChild(backdrop);

      const inpEl = document.getElementById("kw-chf-input");
      const tokEl = document.getElementById("kw-chf-token");
      const fileRow = document.getElementById("kw-chf-file-row");
      const fileSel = document.getElementById("kw-chf-file-select");
      const stEl = document.getElementById("kw-chf-status");
      const loadBtn = document.getElementById("kw-chf-load");
      const browseBtn = document.getElementById("kw-chf-browse");

      let settled = false;
      const finish = (val) => {
        if (settled) return;
        settled = true;
        backdrop.remove();
        syncLiveHfSelectUi(activeHfTierKey);
        resolve(val);
      };

      const setStatus = (msg, kind = "info") => {
        if (!stEl) return;
        stEl.style.display = msg ? "block" : "none";
        stEl.textContent = msg;
        stEl.style.background = kind === "error" ? "rgba(127,29,29,0.48)" : "rgba(15,118,110,0.28)";
        stEl.style.border = kind === "error" ? "1px solid rgba(248,113,113,0.55)" : "1px solid rgba(45,212,191,0.42)";
        stEl.style.color = kind === "error" ? "#fecaca" : "#ccfbf1";
      };

      const populateFiles = async () => {
        const raw = inpEl?.value || "";
        const parsed = parseCustomHfInput(raw);
        if (!parsed) {
          setStatus("Enter owner/repo (e.g. tjamescouch/kindera-lily-84m) or a direct .npz URL.", "error");
          return null;
        }
        if (parsed.kind === "direct_url") {
          if (fileRow) fileRow.style.display = "none";
          setStatus(`Direct checkpoint URL ready: ${parsed.filename}`, "info");
          return [];
        }
        setStatus(`Inspecting ${parsed.repoId}@${parsed.revision} on Hugging Face…`, "info");
        try {
          const files = await resolveHuggingFaceRepoNpzFiles(parsed.repoId, parsed.revision, {
            fetchFn: nativeFetch,
            hfToken: tokEl?.value || sessionHfToken,
          });
          if (fileSel && fileRow) {
            fileSel.innerHTML = files.map((f) => {
              const sz = f.sizeBytes >= 1e9
                ? ` · ${(f.sizeBytes / (1024 ** 3)).toFixed(2)} GB`
                : (f.sizeBytes > 0 ? ` · ${(f.sizeBytes / (1024 ** 2)).toFixed(1)} MB` : "");
              return `<option value="${f.rfilename.replace(/"/g, "&quot;")}">${f.rfilename}${sz}</option>`;
            }).join("");
            fileRow.style.display = "block";
          }
          setStatus(`Found ${files.length} .npz checkpoint${files.length === 1 ? "" : "s"} in ${parsed.repoId}@${parsed.revision}.`, "info");
          return files;
        } catch (err) {
          setStatus(String(err?.message || err), "error");
          return null;
        }
      };

      let inspectedRepoKey = "";
      inpEl?.addEventListener("input", () => {
        if (fileRow && inspectedRepoKey) {
          fileRow.style.display = "none";
          if (fileSel) fileSel.innerHTML = "";
          inspectedRepoKey = "";
        }
      });

      backdrop.querySelectorAll("[data-hf-preset]").forEach((btn) => {
        btn.addEventListener("click", () => {
          if (inpEl) inpEl.value = btn.getAttribute("data-hf-preset") || "";
          if (fileRow) fileRow.style.display = "none";
          if (fileSel) fileSel.innerHTML = "";
          inspectedRepoKey = "";
          void populateFiles().then((files) => { if (files) inspectedRepoKey = inpEl?.value || ""; });
        });
      });

      browseBtn?.addEventListener("click", () => {
        void populateFiles().then((files) => { if (files) inspectedRepoKey = inpEl?.value || ""; });
      });

      const triggerLoad = async () => {
        const raw = (inpEl?.value || "").trim();
        if (!raw) {
          setStatus("Please enter a Hugging Face repo or .npz URL.", "error");
          return;
        }
        const chosenFile = (fileRow && fileRow.style.display !== "none" && fileSel?.value) ? fileSel.value : "";
        if (loadBtn) {
          loadBtn.disabled = true;
          loadBtn.textContent = "⏳ Connecting…";
        }
        setStatus(`Resolving ${raw}…`, "info");
        try {
          const res = await loadCustomHfSpec(raw, {
            hfToken: tokEl?.value || sessionHfToken,
            selectedRfilename: chosenFile,
          });
          if (res && res.needsFileChoice) {
            if (fileSel && fileRow) {
              fileSel.innerHTML = res.files.map((f) => {
                const sz = f.sizeBytes >= 1e9
                  ? ` · ${(f.sizeBytes / (1024 ** 3)).toFixed(2)} GB`
                  : (f.sizeBytes > 0 ? ` · ${(f.sizeBytes / (1024 ** 2)).toFixed(1)} MB` : "");
                return `<option value="${f.rfilename.replace(/"/g, "&quot;")}">${f.rfilename}${sz}</option>`;
              }).join("");
              fileRow.style.display = "block";
              inspectedRepoKey = raw;
            }
            setStatus(`Multiple .npz files found in ${res.repoId} — pick one above and click Stream & Load.`, "info");
            if (loadBtn) {
              loadBtn.disabled = false;
              loadBtn.textContent = "⬇ Stream & Load";
            }
            return;
          }
          const playOv = document.getElementById("yt-play-overlay");
          if (playOv && !playOv.classList.contains("hidden")) {
            try { document.getElementById("yt-play-btn")?.click(); } catch {}
            playOv.classList.add("hidden", "dismissed");
          }
          finish(res);
        } catch (err) {
          setStatus(String(err?.message || err), "error");
          if (loadBtn) {
            loadBtn.disabled = false;
            loadBtn.textContent = "⬇ Stream & Load";
          }
        }
      };

      loadBtn?.addEventListener("click", () => { void triggerLoad(); });
      inpEl?.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter") { ev.preventDefault(); void triggerLoad(); }
        else if (ev.key === "Escape") { ev.preventDefault(); finish(null); }
      });
      document.getElementById("kw-chf-close")?.addEventListener("click", () => finish(null));
      document.getElementById("kw-chf-cancel")?.addEventListener("click", () => finish(null));
      backdrop.addEventListener("click", (ev) => { if (ev.target === backdrop) finish(null); });
      setTimeout(() => { inpEl?.focus(); inpEl?.select(); }, 20);
    });
  }

  async function promptAndStreamCustomHf(directSpec = "") {
    if (directSpec && String(directSpec).trim()) return await loadCustomHfSpec(String(directSpec).trim());
    syncLiveHfSelectUi(activeHfTierKey);
    return await openCustomHfModal();
  }

  async function discoverAuthorHuggingFaceModels(author = "tjamescouch") {
    try {
      const r = await nativeFetch(`https://huggingface.co/api/models?author=${encodeURIComponent(author)}&limit=40&full=true`, { mode: "cors", credentials: "omit" });
      if (!r.ok) return;
      const list = await r.json();
      if (!Array.isArray(list)) return;
      const knownRepos = new Set(["tjamescouch/kindera-lily-84m", "tjamescouch/kindera-biggest-lily-1.6b"]);
      for (const item of list) {
        const repoId = String(item?.id || item?.modelId || "");
        if (!repoId || knownRepos.has(repoId)) continue;
        const npzSib = (item?.siblings || []).find((s) => String(s?.rfilename || "").endsWith(".npz"));
        if (!npzSib) continue;
        const key = `hf::${repoId}`;
        const url = `https://huggingface.co/${repoId}/resolve/main/${npzSib.rfilename}`;
        const shortName = repoId.split("/").pop();
        dynamicHfModels.set(key, { repoId, url, filename: npzSib.rfilename.split("/").pop(), label: `🤗 ${shortName} (${npzSib.rfilename})` });
        for (const selId of ["kw-live-hf-select", "kw-model-tier-select"]) {
          const sel = document.getElementById(selId);
          if (sel && !Array.from(sel.options).some((o) => o.value === key)) {
            const opt = document.createElement("option");
            opt.value = key;
            opt.textContent = `🤗 ${shortName}`;
            const customOpt = Array.from(sel.options).find((o) => o.value === "custom");
            if (customOpt) sel.insertBefore(opt, customOpt);
            else sel.appendChild(opt);
          }
        }
      }
    } catch { /* offline or rate-limited: static catalog remains active */ }
  }

  async function selectHuggingFaceModelByKey(key, { skipConfirm16b = false } = {}) {
    if (hfDownloading && activeHfAbort) {
      try { activeHfAbort.abort(); } catch {}
      hfDownloading = false;
      hfDownloadPromise = null;
    }
    if (key === "1.6b") return await streamHuggingFace16B({ skipConfirm: skipConfirm16b });
    if (key === "gen1") return await streamHuggingFaceGen1();
    if (key === "84m") return await streamHuggingFace84M({ forceRedownload: engine.checkpointName === "gen1_baseline_84m.npz" });
    if (key === "custom") return await promptAndStreamCustomHf();
    if (dynamicHfModels.has(key)) {
      const m = dynamicHfModels.get(key);
      return await streamHuggingFaceUrl(m.url, m.filename, key);
    }
    if (key === "tiny") {
      return await activateMiniLily187M();
    }
    return null;
  }

  async function streamHuggingFace84M({ forceRedownload = false } = {}) {
    if (hfDownloading && hfDownloadPromise) return hfDownloadPromise;
    const hfBtn = document.getElementById("kw-load-hf-84m");
    if (!forceRedownload && !engine.isBootstrap && engine.checkpointName !== "gen1_baseline_84m.npz" && engine.paramCount >= 80_000_000 && engine.paramCount <= 90_000_000 && engine.spec?.L >= 512) {
      if (hfBtn) hfBtn.textContent = "✓ 85.2M Gen-2 Sawtooth Active";
      syncLiveHfSelectUi("84m");
      updateHudPill();
      syncMenuTriggerBadge();
      return { parameters: engine.paramCount, cached: true };
    }

    // 1. Pre-Download Procedural Memory Guard BEFORE fetching a single byte from Hugging Face!
    const memCheck = assessBrowserMemory({
      gpuMaxBufferSize: engine.gpu?.device?.limits?.maxBufferSize || 0,
    });
    const neededGb = (HF_GOLDEN_84M_BYTES * 2.4) / (1024 ** 3);
    if (typeof window !== "undefined" && typeof window.confirm === "function") {
      if (memCheck.lowMemory || (memCheck.heapFreeGb !== null && neededGb > memCheck.heapFreeGb)) {
        const proceed = window.confirm(
          `⚠️ PRE-DOWNLOAD MEMORY GUARD: ${memCheck.summary}.\n\n` +
          `Downloading and unpacking Golden Lily 84.29M (337 MB) requires ~${neededGb.toFixed(2)} GB of working browser RAM (8 GB+ device memory recommended). ` +
          `Cancel now to download 0 MB and stay safely on the 1.87M scratch model.\n\n` +
          `Download 337 MB anyway?`,
        );
        if (!proceed) {
          updateHudPill();
          syncMenuTriggerBadge();
          return null;
        }
      }
    }

    hfDownloading = true;
    const origTxt = "Load 84.29M (Hugging Face)";
    if (hfBtn) {
      hfBtn.disabled = true;
      hfBtn.style.opacity = "0.78";
    }
    const startBtn84 = document.getElementById("kw-start-84m-btn");
    hfDownloadPromise = (async () => {
      try {
        // 2. Check local IndexedDB cache first so repeat visits activate 84.29M in ~1s with 0 MB re-downloaded!
        if (!forceRedownload) {
          if (wantTinyBootstrap) {
        syncLiveHfSelectUi("tiny");
        updateHudPill();
        syncMenuTriggerBadge();
        return;
      }
      const cached = await loadCheckpointFromIdb(({ loaded, total }) => {
            if (loaded % 12 === 0 || loaded === total) {
              updateHudPill(`Restoring cached 84M (${loaded}/${total})…`);
              syncMenuTriggerBadge(`File · ${Math.round((100 * loaded) / Math.max(1, total))}%`);
            }
          }).catch(() => null);
          if (
            cached?.tensors?.["embed0.Em"] &&
            Number(cached?.shapes?.["posenc0.P"]?.[0] || 0) >= 512 &&
            (cached.meta?.checkpointName === "golden_lily_84m_v1.npz" ||
              (Number(cached.meta?.parameters || 0) >= 80_000_000 && Number(cached.meta?.parameters || 0) <= 90_000_000))
          ) {
            const info = await engine.hotSwapTensors(
              cached.tensors,
              cached.shapes,
              cached.meta?.checkpointName || "golden_lily_84m_v1.npz",
            );
            updateHudPill();
            syncMenuTriggerBadge();
            broadcastSseNamed("mech", engine.getMechInterp());
            broadcastSseNamed("game", coordinator.getState());
            try {
              const ctIframe = document.getElementById("ct-frame") || document.getElementById("ct-iframe");
              ctIframe?.contentWindow?.postMessage({ type: "kindera-checkpoint-swapped", checkpointName: "golden_lily_84m_v1.npz", parameters: info.parameters }, "*");
              window.dispatchEvent(new CustomEvent("kindera-checkpoint-swapped", { detail: info }));
            } catch {}
            if (hfBtn) hfBtn.textContent = "✓ 85.2M Gen-2 Sawtooth Active";
            syncLiveHfSelectUi("84m");
            if (startBtn84) startBtn84.textContent = "▶ Enter Kindera (85.2M Ready)";
            return info;
          }
        }

        // 3. Stream from Hugging Face CDN (or restore 0-MB from 30-day CacheStorage!) with top progress bar
        updateHudPill("Connecting to Hugging Face (85.2M Gen-2)…");
        syncMenuTriggerBadge("File · 0%");
        if (hfBtn) hfBtn.textContent = "Streaming 85.2M (0%)…";
        const blob = await streamBlobChunked(HF_GOLDEN_84M_URL, HF_GOLDEN_84M_BYTES, (pct, rec, tot) => {
          const mb = (rec / (1024 * 1024)).toFixed(0);
          const totMb = (tot / (1024 * 1024)).toFixed(0);
          updateHudPill(`Streaming 85.2M: ${pct}% (${mb}/${totMb} MB)…`);
          syncMenuTriggerBadge(`File · ${pct}%`);
          if (hfBtn) hfBtn.textContent = `Streaming 85.2M (${pct}%)…`;
          if (startBtn84) startBtn84.textContent = `▶ Enter Kindera (Streaming 85.2M · ${pct}%)`;
        }, { label: "Gen-2 Sawtooth 85.2M", forceRedownload });
        if (hfBtn) hfBtn.textContent = "Unpacking 84.29M tensors…";
        syncMenuTriggerBadge("File · Unpacking");
        const loaded = await loadNpzBlobIntoRuntime(blob, "gen2_sawtooth_85m.npz", true, { skipMemoryConfirm: true });
        syncMenuTriggerBadge();
        if (loaded) syncLiveHfSelectUi("84m");
        if (hfBtn) hfBtn.textContent = loaded ? "✓ 85.2M Gen-2 Sawtooth Active" : origTxt;
        if (startBtn84 && loaded) startBtn84.textContent = "▶ Enter Kindera (85.2M Ready)";
        return loaded;
      } catch (err) {
        console.error("HF 84M download failed:", err);
        updateHudPill(`HF load failed: ${err?.message || err}`);
        syncMenuTriggerBadge();
        if (hfBtn) hfBtn.textContent = origTxt;
        return null;
      } finally {
        hfDownloading = false;
        hfDownloadPromise = null;
        if (hfBtn) {
          hfBtn.disabled = false;
          hfBtn.style.opacity = "1";
        }
      }
    })();
    return hfDownloadPromise;
  }

  runtime.streamHuggingFace84M = streamHuggingFace84M;
  runtime.streamHuggingFaceGen1 = streamHuggingFaceGen1;
  runtime.streamHuggingFace16B = streamHuggingFace16B;
  runtime.selectHuggingFaceModelByKey = selectHuggingFaceModelByKey;

  // 4. Mount top-bar Pure-Browser Checkpoint Pill + Procedural Memory-Aware Start Card (top-level page only)!
  const mountCheckpointToolbar = () => {
    if (isScannerIframe || document.getElementById("kw-ckpt-bar") || !document.body) return;

    const memStatus = assessBrowserMemory({
      gpuMaxBufferSize: engine.gpu?.device?.limits?.maxBufferSize || 0,
    });

    const playOverlay = document.getElementById("yt-play-overlay");
    if (playOverlay && !document.getElementById("kw-compute-card")) {
      // Always unhide `#yt-play-overlay` in the browser WebGPU build so the `< 8 GB` memory check runs even when booting directly into `?g=ht` or any `?g=<mode>`!
      playOverlay.classList.remove("hidden");
      const oldBtn = document.getElementById("yt-play-btn");
      if (oldBtn) oldBtn.style.display = "none";
      const card = document.createElement("div");
      card.id = "kw-compute-card";

      const dismissStartOverlay = () => {
        if (oldBtn) oldBtn.click();
        else playOverlay.classList.add("hidden", "dismissed");
      };

      if (memStatus.lowMemory) {
        // LOUD warning ONLY when procedural check detects < 8 GB RAM or constrained browser heap!
        card.style.cssText = [
          "display:flex", "flex-direction:column", "align-items:center", "gap:12px",
          "max-width:460px", "margin:16px", "padding:22px 24px", "border-radius:14px",
          "background:rgba(24,10,12,0.95)", "border:2px solid #f59e0b",
          "box-shadow:0 12px 36px rgba(0,0,0,0.78), 0 0 28px rgba(245,158,11,0.28)",
          "backdrop-filter:blur(10px)", "text-align:center",
          "font:500 12.5px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace", "color:#fef3c7",
        ].join(";");
        card.innerHTML = `
          <div style="font-size:12px;font-weight:800;letter-spacing:0.06em;text-transform:uppercase;color:#fbbf24">
            ⚠️ Low Memory Detected (&lt; 8 GB Recommended)
          </div>
          <div style="font-size:12px;color:#fde68a;background:rgba(120,53,15,0.45);border:1px solid rgba(251,191,36,0.45);padding:8px 12px;border-radius:8px;width:100%">
            <b>Detected:</b> ${memStatus.summary}<br/>
            ${want84mDeepLink
              ? "Auto-downloading the <b>337 MB (84.29M)</b> Hugging Face checkpoint was <b>blocked</b> to prevent running out of memory on this device. Do not use this if you do not have sufficient memory (8 GB+ RAM recommended)."
              : "Do not use this if you do not have sufficient memory (8 GB+ RAM recommended)."}
          </div>
          <button id="kw-start-btn" type="button" style="cursor:pointer;width:100%;padding:11px 18px;border-radius:10px;border:1px solid rgba(251,191,36,0.65);background:rgba(146,64,14,0.65);color:#fef3c7;font:700 12.5px/1.35 ui-monospace,SFMono-Regular,Menlo,monospace">
            ▶ Continue Safely with 1.87M Lightweight Model (0 MB)
          </button>
          ${want84mDeepLink ? `
          <button id="kw-start-84m-override" type="button" style="cursor:pointer;width:100%;padding:7px 14px;border-radius:8px;border:1px solid rgba(248,113,113,0.45);background:rgba(69,10,10,0.55);color:#fecaca;font:600 11px/1.3 ui-monospace,SFMono-Regular,Menlo,monospace">
            Attempt 84.29M Download Anyway (337 MB · May Crash Low-RAM Tab)
          </button>` : ""}
        `;
      } else {
        // Calm, native dark-teal Kindera card when >= 8 GB memory is available!
        card.style.cssText = [
          "display:flex", "flex-direction:column", "align-items:center", "gap:11px",
          "max-width:445px", "margin:16px", "padding:20px 24px", "border-radius:14px",
          "background:rgba(7,16,24,0.90)", "border:1px solid rgba(45,212,191,0.38)",
          "box-shadow:0 14px 36px rgba(0,0,0,0.65)",
          "backdrop-filter:blur(10px)", "text-align:center",
          "font:500 12px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace", "color:#cbd5e1",
        ].join(";");
        const logoSrc = new URL("./logo.png", window.location.href).href;
        const brandHeaderHtml = `
          <div style="display:flex;align-items:center;gap:11px;margin-bottom:3px">
            <img src="${logoSrc}" width="40" height="40" alt="Kindera" style="border-radius:9px;flex-shrink:0;box-shadow:0 2px 10px rgba(0,0,0,0.5)" />
            <div style="text-align:left">
              <div style="font-size:17px;font-weight:800;letter-spacing:0.16em;color:#ecfeff;line-height:1.1">KINDERA</div>
              <div style="font-size:9.5px;font-weight:600;letter-spacing:0.08em;color:#5eead4;margin-top:2px">IN-BROWSER WEBGPU TRANSFORMER · ΔW</div>
            </div>
          </div>
        `;
        const defaultTier = want16bDeepLink ? "1.6b" : (wantGen1DeepLink ? "gen1" : (want84mDeepLink ? "84m" : "tiny"));
        const modelSelectorHtml = `
          <details style="width:100%;text-align:left;background:rgba(15,23,42,0.72);border:1px solid rgba(94,234,212,0.24);padding:7px 10px;border-radius:9px">
            <summary style="cursor:pointer;font-size:10.5px;font-weight:700;letter-spacing:0.05em;color:#5eead4;user-select:none">
              ⚙️ Model Selection (also inside ⚙️ Settings)
            </summary>
            <div style="margin-top:6px">
              <select id="kw-model-tier-select" style="width:100%;padding:6px 8px;border-radius:6px;background:rgba(7,13,20,0.95);border:1px solid rgba(148,163,184,0.35);color:#f1f5f9;font:600 11.2px ui-monospace,SFMono-Regular,Menlo,monospace;cursor:pointer">
                <option value="84m" ${defaultTier === "84m" ? "selected" : ""}>⚡ 85.2M Gen-2 Sawtooth (main · 512 ctx · Default)</option>
                <option value="gen1" ${defaultTier === "gen1" ? "selected" : ""}>🕰️ 84.3M Gen-1 Baseline (v1.0-gen1 · 128 ctx · Compare)</option>
                <option value="1.6b" ${defaultTier === "1.6b" ? "selected" : ""}>👑 1.61B Biggest-Lily Top-of-the-Line (3.22 GB fp16)</option>
                <option value="tiny" ${defaultTier === "tiny" ? "selected" : ""}>🪶 1.87M Mini-Lily Instant Model (0 MB · Offline)</option>
                <option value="custom">🔗 Custom Hugging Face Repo / .npz URL…</option>
              </select>
            </div>
          </details>
        `;
        card.innerHTML = (want84mDeepLink || want16bDeepLink || wantGen1DeepLink) ? `
          ${brandHeaderHtml}
          ${modelSelectorHtml}
          <div id="kw-84m-boot-status" style="font-size:11.5px;font-weight:700;color:#fde68a;background:rgba(15,23,42,0.75);border:1px solid rgba(251,191,36,0.45);padding:8px 12px;border-radius:8px;width:100%">
            ${want16bDeepLink
              ? "👑 Ready to stream 1.61B Biggest-Lily (3.22 GB fp16) from Hugging Face…"
              : "⏳ Auto-streaming Gen-2 Sawtooth 85.2M (338 MB) from Hugging Face…"}
          </div>
          <button id="kw-start-84m-btn" type="button" style="cursor:pointer;width:100%;padding:12px 18px;border-radius:10px;border:1px solid rgba(251,191,36,0.78);background:linear-gradient(180deg,rgba(180,83,9,0.52) 0%,rgba(15,118,110,0.42) 100%);color:#fef3c7;font:700 13px/1.35 ui-monospace,SFMono-Regular,Menlo,monospace;letter-spacing:0.01em">
            ▶ Enter Kindera (${want16bDeepLink ? "1.61B Biggest-Lily" : "85.2M Gen-2"})
          </button>
          <div style="font-size:10.5px;color:#5eead4;opacity:0.9">
            Memory check passed (${memStatus.summary} ✓) — 1.61B stays optional so 8 GB machines load 85.2M fast.
          </div>
        ` : `
          ${brandHeaderHtml}
          ${modelSelectorHtml}
          <button id="kw-start-btn" type="button" style="cursor:pointer;width:100%;padding:12px 18px;border-radius:10px;border:1px solid rgba(45,212,191,0.62);background:linear-gradient(180deg,rgba(13,148,136,0.42) 0%,rgba(15,118,110,0.32) 100%);color:#ecfeff;font:700 13.5px/1.35 ui-monospace,SFMono-Regular,Menlo,monospace;letter-spacing:0.02em">
            ▶ Start Kindera in Browser
          </button>
          <div style="font-size:11px;color:#94a3b8">
            Choose <b>85.2M Gen-2</b> (338 MB) or optional <b>1.61B Biggest-Lily</b> (3.22 GB fp16) above, or switch anytime in <b>File ▾</b>.
          </div>
          <div style="font-size:10.2px;color:#5eead4;opacity:0.85">
            Memory check: ${memStatus.summary} ✓
          </div>
        `;
      }

      playOverlay.appendChild(card);
      // CRITICAL: Never let clicks, pointerdowns, or keystrokes on `<select id="kw-model-tier-select">` or inside `#kw-compute-card`
      // bubble up to `#yt-play-overlay` (`handleYoutubePlayStart`), which would prematurely hide the card and steal focus to `#zork-hint`!
      for (const evtName of ["click", "mousedown", "mouseup", "pointerdown", "pointerup", "touchstart", "keydown"]) {
        card.addEventListener(evtName, (ev) => ev.stopPropagation());
      }
      // Prevent clicking the backdrop around the card on `?model=84m` from bypassing the selected model tier!
      const launchSelectedTier = () => {
        const tier = document.getElementById("kw-model-tier-select")?.value || activeHfTierKey;
        void selectHuggingFaceModelByKey(tier, { skipConfirm16b: true });
      };
      document.getElementById("kw-model-tier-select")?.addEventListener("change", (ev) => {
        const tier = ev.target.value;
        if (tier === "custom") {
          syncLiveHfSelectUi(activeHfTierKey);
          void openCustomHfModal();
          return;
        }
        syncLiveHfSelectUi(tier);
        const st = document.getElementById("kw-84m-boot-status");
        const sb = document.getElementById("kw-start-84m-btn") || document.getElementById("kw-start-btn");
        if (tier === "1.6b") {
          if (st) st.textContent = "👑 Optional 1.61B Biggest-Lily selected (3.22 GB fp16 · streams on click)";
          if (sb) sb.textContent = "▶ Enter Kindera & Stream 1.61B Biggest-Lily";
        } else if (tier === "gen1") {
          if (st) st.textContent = "🕰️ 84.3M Gen-1 Baseline (v1.0-gen1 · 128 ctx) selected for A/B evaluation";
          if (sb) sb.textContent = "▶ Enter Kindera (84.3M Gen-1 Baseline)";
        } else if (tier === "84m") {
          if (st) st.textContent = "⚡ 85.2M Gen-2 Sawtooth selected (338 MB · 512 ctx)";
          if (sb) sb.textContent = "▶ Enter Kindera (85.2M Gen-2)";
        } else if (tier === "custom") {
          if (st) st.textContent = "🔗 Custom Hugging Face repo or .npz URL (prompts on click)";
          if (sb) sb.textContent = "▶ Enter Kindera & Pick Hugging Face Repo…";
        } else {
          if (st) st.textContent = "🪶 1.87M Scratch Model selected (0 MB download)";
          if (sb) sb.textContent = "▶ Enter Kindera (1.87M Offline)";
        }
      });
      if ((want84mDeepLink || want16bDeepLink) && !memStatus.lowMemory) {
        playOverlay.addEventListener("click", (ev) => {
          if (ev.target === playOverlay) {
            ev.stopPropagation();
            dismissStartOverlay();
            launchSelectedTier();
          }
        }, { capture: true });
      }
      document.getElementById("kw-start-btn")?.addEventListener("click", (ev) => {
        ev.stopPropagation();
        dismissStartOverlay();
        launchSelectedTier();
      });
      document.getElementById("kw-start-84m-btn")?.addEventListener("click", (ev) => {
        ev.stopPropagation();
        dismissStartOverlay();
        launchSelectedTier();
      });
      document.getElementById("kw-start-84m-override")?.addEventListener("click", (ev) => {
        ev.stopPropagation();
        dismissStartOverlay();
        void streamHuggingFace84M();
      });
    }

    // Docked inside `⚙️ Settings` (`#ht-settings-model-slot`) so the top bar & 3D viewport stay completely uncluttered!
    const bar = document.createElement("div");
    bar.id = "kw-ckpt-bar";
    bar.style.cssText = [
      "position:relative", "width:100%", "z-index:125",
      "font:600 11px ui-monospace,SFMono-Regular,Menlo,monospace",
      "color:#cbd5e1", "user-select:none",
    ].join(";");
    const pillLogoSrc = new URL("./logo.png", window.location.href).href;
    const itemCss = [
      "display:flex", "align-items:center", "justify-content:space-between", "width:100%",
      "padding:6px 10px", "border:0", "border-radius:6px", "background:transparent",
      "color:#dbe4ee", "font:600 11px ui-monospace,SFMono-Regular,Menlo,monospace",
      "text-align:left", "cursor:pointer",
    ].join(";");
    try {
      const savedRefMute = window.localStorage?.getItem("kindera_mute_referee");
      if (savedRefMute !== null) coordinator.refereeMuted = savedRefMute === "1";
    } catch {}
    const refMuteLabel = () => (coordinator.refereeMuted ? "🔇 Referee Voice: OFF" : "🔊 Referee Voice: ON");
    bar.innerHTML = `
      <div style="display:flex;align-items:center;gap:6px;width:100%">
        <select id="kw-live-hf-select" aria-label="Select Hugging Face Model" title="Hot-swap live between any Kindera / Lily model on Hugging Face (Gen-2 85.2M, Gen-1 84.3M, Biggest-Lily 1.61B, or custom HF repo)" style="flex:1;min-width:0;padding:5px 8px;border-radius:7px;background:rgba(15,23,36,0.95);border:1px solid rgba(94,234,212,0.42);color:#e2e8f0;font:600 11px ui-monospace,SFMono-Regular,Menlo,monospace;cursor:pointer">
          <option value="84m" ${activeHfTierKey === "84m" ? "selected" : ""}>🤗 Gen-2 Sawtooth 85.2M</option>
          <option value="gen1" ${activeHfTierKey === "gen1" ? "selected" : ""}>🕰️ Gen-1 Baseline 84.3M</option>
          <option value="1.6b" ${activeHfTierKey === "1.6b" ? "selected" : ""}>👑 Biggest-Lily 1.61B</option>
          <option value="tiny" ${activeHfTierKey === "tiny" ? "selected" : ""}>🪶 Mini-Lily 1.87M</option>
          <option value="custom">🔗 Custom HF Repo…</option>
        </select>
        <button id="kw-file-trigger" type="button" aria-haspopup="menu" aria-expanded="false" title="Load / Save local .npz checkpoint or connect DiLoCo Swarm" style="display:inline-flex;align-items:center;gap:5px;padding:5px 8px;border-radius:7px;background:rgba(15,23,36,0.95);border:1px solid ${memStatus.lowMemory ? "rgba(217,119,6,0.65)" : "rgba(148,163,184,0.32)"};color:#e2e8f0;font:600 10.5px ui-monospace,SFMono-Regular,Menlo,monospace;cursor:pointer;flex-shrink:0">
          <img src="${pillLogoSrc}" width="14" height="14" alt="" style="border-radius:3px;flex-shrink:0" />
          <span id="kw-menu-summary">File</span>
          <span style="opacity:0.6;font-size:9px">▾</span>
        </button>
      </div>
      <div id="kw-file-menu" role="menu" style="display:none;position:fixed;top:64px;left:14px;width:316px;max-width:calc(100vw - 20px);max-height:calc(100vh - 24px);overflow-y:auto;padding:6px;border-radius:10px;background:rgba(8,13,20,0.98);border:1.5px solid rgba(94,234,212,0.52);box-shadow:0 18px 44px rgba(0,0,0,0.90);backdrop-filter:blur(14px);z-index:2147483200;font:600 11px ui-monospace,SFMono-Regular,Menlo,monospace;color:#cbd5e1;user-select:none">
        <div id="kw-ckpt-label" style="padding:5px 8px 7px;margin-bottom:4px;border-bottom:1px solid rgba(148,163,184,0.16);font-size:10.5px;line-height:1.38;color:#94a3b8;word-break:break-word">Initializing…</div>
        ${memStatus.lowMemory ? `<div style="padding:4px 8px 6px;margin-bottom:4px;border-radius:5px;background:rgba(120,53,15,0.35);color:#fcd34d;font-size:10px">Low RAM detected (&lt;8 GB: ${memStatus.summary})</div>` : ""}
        <button id="kw-load-hf-84m" type="button" role="menuitem" style="${itemCss}" title="Stream Gen-2 Sawtooth 85.2M (main, 338 MB float32 .npz, 512 ctx) from Hugging Face">⚡ Load 85.2M Gen-2 (Hugging Face)</button>
        <button id="kw-load-hf-gen1" type="button" role="menuitem" style="${itemCss}" title="Stream Gen-1 Baseline 84.3M (v1.0-gen1 tag, 337 MB float32 .npz, 128 ctx) from Hugging Face for A/B progress comparison">🕰️ Load 84.3M Gen-1 Baseline (v1.0-gen1)</button>
        <button id="kw-load-hf-16b" type="button" role="menuitem" style="${itemCss};color:#fde68a" title="Optional top-of-the-line 1.61B Biggest-Lily (3.22 GB fp16 .npz, 14L×3072d, 512 ctx) streamed from Hugging Face directly into WebGPU fp16">👑 Load 1.61B Biggest-Lily (HF · 3.22 GB)</button>
        <button id="kw-load-mini-187m" type="button" role="menuitem" style="${itemCss};color:#a7f3d0" title="Switch immediately to Mini-Lily 1.87M (4L×128d Selection Calculus weights, 0 MB download)">🪶 Load 1.87M Mini-Lily (Instant · 0 MB)</button>
        <button id="kw-load-hf-custom" type="button" role="menuitem" style="${itemCss}" title="Stream any Hugging Face owner/repo or direct .npz URL">🔗 Load Custom Hugging Face Repo…</button>
        <label role="menuitem" style="${itemCss}" title="Load or drag-and-drop any local .npz checkpoint into WebGPU + IndexedDB">
          <span>📂 Load Local .npz…</span>
          <input id="kw-ckpt-input" type="file" accept=".npz" style="display:none" />
        </label>
        <button id="kw-ckpt-export" type="button" role="menuitem" style="${itemCss}" title="Download current weights (including live ΔW &amp; Sleep Consolidations) as a .npz checkpoint">💾 Save Checkpoint (.npz)</button>
        <div style="height:1px;margin:4px 2px;background:rgba(148,163,184,0.16)"></div>
        <button id="kw-diloco-swarm" type="button" role="menuitem" style="${itemCss}" title="Connect to a private or known DiLoCo WebSocket hub (no default public address)">🌐 Connect DiLoCo Swarm…</button>
      </div>
    `;
    document.body.appendChild(bar);
    const fileMenu = document.getElementById("kw-file-menu");
    if (fileMenu && fileMenu.parentElement !== document.body) {
      document.body.appendChild(fileMenu);
    }
    const syncCkptBarDocking = () => {
      const settingsSlot = document.getElementById("ht-settings-model-slot");
      const localModelWrap = document.getElementById("ht-local-model-wrap");
      if (localModelWrap) localModelWrap.style.display = "none";
      if (settingsSlot) {
        if (bar.parentElement !== settingsSlot) {
          settingsSlot.appendChild(bar);
        }
      } else if (bar.parentElement !== document.body) {
        bar.style.display = "none";
        document.body.appendChild(bar);
      }
    };
    syncCkptBarDocking();
    setTimeout(syncCkptBarDocking, 60);
    updateHudPill();
    syncMenuTriggerBadge();

    const fileTrig = document.getElementById("kw-file-trigger");
    const positionFloatingFileMenu = () => {
      if (!fileMenu || !fileTrig) return;
      const anchorRect = (bar.getBoundingClientRect().width > 40 ? bar : fileTrig).getBoundingClientRect();
      const trigRect = fileTrig.getBoundingClientRect();
      const vw = window.innerWidth || 1024;
      const vh = window.innerHeight || 768;
      const menuW = Math.min(316, vw - 20);
      fileMenu.style.width = `${menuW}px`;
      const leftPx = Math.max(10, Math.min(vw - menuW - 10, anchorRect.left));
      fileMenu.style.left = `${Math.round(leftPx)}px`;
      fileMenu.style.right = "auto";
      const spaceBelow = vh - trigRect.bottom - 12;
      const spaceAbove = trigRect.top - 12;
      if (spaceBelow >= 250 || spaceBelow >= spaceAbove) {
        fileMenu.style.top = `${Math.max(10, Math.round(trigRect.bottom + 6))}px`;
        fileMenu.style.bottom = "auto";
        fileMenu.style.maxHeight = `${Math.max(150, Math.round(spaceBelow))}px`;
      } else {
        fileMenu.style.bottom = `${Math.max(10, Math.round(vh - trigRect.top + 6))}px`;
        fileMenu.style.top = "auto";
        fileMenu.style.maxHeight = `${Math.max(150, Math.round(spaceAbove))}px`;
      }
    };
    const closeFileMenu = () => {
      if (fileMenu) fileMenu.style.display = "none";
      fileTrig?.setAttribute("aria-expanded", "false");
    };
    window.__closeKinderaFileMenu = closeFileMenu;
    for (const evtName of ["click", "mousedown", "mouseup", "pointerdown", "pointerup", "touchstart"]) {
      fileMenu?.addEventListener(evtName, (ev) => ev.stopPropagation());
    }
    fileTrig?.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const open = fileMenu && fileMenu.style.display !== "block";
      if (fileMenu) {
        if (open) positionFloatingFileMenu();
        fileMenu.style.display = open ? "block" : "none";
      }
      fileTrig.setAttribute("aria-expanded", open ? "true" : "false");
    });
    fileMenu?.querySelectorAll("button, label").forEach((el) => {
      el.addEventListener("mouseenter", () => { el.style.background = "rgba(148,163,184,0.12)"; });
      el.addEventListener("mouseleave", () => { el.style.background = "transparent"; });
    });
    window.addEventListener("resize", () => {
      if (fileMenu && fileMenu.style.display === "block") positionFloatingFileMenu();
    });
    window.addEventListener("pointerdown", (ev) => {
      if (bar && !bar.contains(ev.target) && (!fileMenu || !fileMenu.contains(ev.target))) {
        closeFileMenu();
      }
    }, true);
    window.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") closeFileMenu();
    });

    document.getElementById("kw-referee-voice-toggle")?.addEventListener("click", () => {
      const nextMuted = !coordinator.refereeMuted;
      coordinator.refereeMuted = nextMuted;
      try { window.localStorage?.setItem("kindera_mute_referee", nextMuted ? "1" : "0"); } catch {}
      if (typeof window.toggleRefereeVoice === "function") {
        window.toggleRefereeVoice(nextMuted);
      }
      const btn = document.getElementById("kw-referee-voice-toggle");
      if (btn) btn.textContent = refMuteLabel();
      closeFileMenu();
    });

    document.getElementById("kw-diloco-swarm")?.addEventListener("click", () => {
      closeFileMenu();
      if (swarmClient.connected) {
        if (window.confirm(`Connected to DiLoCo Swarm (${swarmClient.url}) on Round ${swarmClient.round} (${swarmClient.peersOnline} peers, ${swarmClient.rejectedPoisonCount} poisoned submissions blocked).\n\nDisconnect from swarm?`)) {
          swarmClient.disconnect();
        }
        return;
      }
      // Intentionally leave address completely blank — never expose or prefill any public hub address!
      const targetUrl = window.prompt(
        "Enter DiLoCo WebSocket Hub address (leave blank to cancel):",
        "",
      );
      if (targetUrl && targetUrl.trim()) {
        swarmClient.connect(targetUrl.trim());
      }
    });

    const hfBtn = document.getElementById("kw-load-hf-84m");
    hfBtn?.addEventListener("click", (ev) => {
      closeFileMenu();
      const playOv = document.getElementById("yt-play-overlay");
      if (playOv && !playOv.classList.contains("hidden")) {
        document.getElementById("yt-play-btn")?.click();
      }
      void streamHuggingFace84M({ forceRedownload: Boolean(ev.shiftKey) });
    });

    const hf16Btn = document.getElementById("kw-load-hf-16b");
    hf16Btn?.addEventListener("click", () => {
      closeFileMenu();
      const playOv = document.getElementById("yt-play-overlay");
      if (playOv && !playOv.classList.contains("hidden")) {
        document.getElementById("yt-play-btn")?.click();
      }
      void streamHuggingFace16B({ skipConfirm: false });
    });

    document.getElementById("kw-load-hf-gen1")?.addEventListener("click", () => {
      closeFileMenu();
      const playOv = document.getElementById("yt-play-overlay");
      if (playOv && !playOv.classList.contains("hidden")) {
        document.getElementById("yt-play-btn")?.click();
      }
      void streamHuggingFaceGen1();
    });

    document.getElementById("kw-load-mini-187m")?.addEventListener("click", () => {
      closeFileMenu();
      const playOv = document.getElementById("yt-play-overlay");
      if (playOv && !playOv.classList.contains("hidden")) {
        document.getElementById("yt-play-btn")?.click();
      }
      void activateMiniLily187M();
    });

    document.getElementById("kw-load-hf-custom")?.addEventListener("click", () => {
      closeFileMenu();
      void openCustomHfModal();
    });

    const voiceMutePill = document.getElementById("kw-voice-mute-pill");
    voiceMutePill?.addEventListener("click", (ev) => {
      ev.stopPropagation();
      if (typeof window.toggleLilyVoiceMute === "function") {
        window.toggleLilyVoiceMute();
      } else {
        const cur = window.__HT_EFFECTIVE_VOICE_VOLUME__ ?? 0.45;
        const nextMuted = cur > 0.03;
        window.__HT_EFFECTIVE_VOICE_VOLUME__ = nextMuted ? 0 : 0.45;
        if (nextMuted && window.speechSynthesis) {
          try { window.speechSynthesis.cancel(); } catch {}
        }
        voiceMutePill.textContent = nextMuted ? "🔇 Voice OFF" : "🔊 Voice ON";
        voiceMutePill.style.color = nextMuted ? "#fca5a5" : "#6ee7b7";
      }
    });

    const liveHfSel = document.getElementById("kw-live-hf-select");
    for (const evtName of ["click", "mousedown", "mouseup", "pointerdown", "pointerup", "touchstart", "keydown"]) {
      liveHfSel?.addEventListener(evtName, (ev) => ev.stopPropagation());
    }
    liveHfSel?.addEventListener("change", (ev) => {
      const nextKey = ev.target.value;
      if (nextKey === "custom") {
        syncLiveHfSelectUi(activeHfTierKey);
        void openCustomHfModal();
        return;
      }
      const playOv = document.getElementById("yt-play-overlay");
      if (playOv && !playOv.classList.contains("hidden")) {
        syncLiveHfSelectUi(nextKey);
        const cardSel = document.getElementById("kw-model-tier-select");
        cardSel?.dispatchEvent(new Event("change"));
        return;
      }
      void selectHuggingFaceModelByKey(nextKey, { skipConfirm16b: false });
    });

    void discoverAuthorHuggingFaceModels("tjamescouch");

    const inp = document.getElementById("kw-ckpt-input");
    inp?.addEventListener("change", async (e) => {
      closeFileMenu();
      const f = e.target.files?.[0];
      if (f) await loadNpzBlobIntoRuntime(f, f.name, true);
      syncMenuTriggerBadge();
    });

    document.getElementById("kw-ckpt-export")?.addEventListener("click", () => {
      closeFileMenu();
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

  // 5. Auto-restore cached IndexedDB checkpoint OR auto-stream `?model=84m` (on >= 8 GB RAM) / `?npz=<url>`!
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
      if (wantGen1DeepLink) {
        await new Promise((r) => setTimeout(r, 800));
        const bootMem = assessBrowserMemory({ gpuMaxBufferSize: engine.gpu?.device?.limits?.maxBufferSize || 0 });
        if (!bootMem.lowMemory) {
          await streamHuggingFaceGen1();
          return;
        }
        updateHudPill("⚠️ Gen-1 auto-download paused (<8 GB RAM)");
        return;
      }
      if (want16bDeepLink) {
        await new Promise((r) => setTimeout(r, 450));
        const bootMem = assessBrowserMemory({ gpuMaxBufferSize: engine.gpu?.device?.limits?.maxBufferSize || 0 });
        if (!bootMem.lowMemory) {
          const cached16b = Boolean(await readCachedHfBlob(HF_BIGGEST_16B_URL, 900 * 1024 * 1024));
          const playOv = document.getElementById("yt-play-overlay");
          if (!cached16b && !rawModelParam && playOv && !playOv.classList.contains("hidden")) {
            const st = document.getElementById("kw-84m-boot-status");
            if (st) st.textContent = "👑 Click Enter to download & cache 1.61B (3.22 GB), or open ⚙️ Model Selection above";
            updateHudPill();
            return;
          }
          await streamHuggingFace16B({ skipConfirm: true });
          return;
        }
        updateHudPill("⚠️ 1.61B auto-download paused (<8 GB RAM)");
        return;
      }
      if (want84mDeepLink) {
        await new Promise((r) => setTimeout(r, 800));
        const bootMem = assessBrowserMemory({ gpuMaxBufferSize: engine.gpu?.device?.limits?.maxBufferSize || 0 });
        if (!bootMem.lowMemory) {
          // Wait for the user to pick their Hugging Face model on `#kw-compute-card` if the Start Card is open!
          const playOv = document.getElementById("yt-play-overlay");
          if (playOv && !playOv.classList.contains("hidden")) {
            const st = document.getElementById("kw-84m-boot-status");
            if (st) st.textContent = "⚡ Ready: pick Gen-2 85.2M, Gen-1 84.3M, or 1.61B above & click Enter";
            updateHudPill();
            return;
          }
          const selTier = document.getElementById("kw-model-tier-select")?.value;
          if (selTier && selTier !== "84m") return;
          await streamHuggingFace84M();
          return;
        }
        // On < 8 GB / mobile devices, halt auto-download before 1 byte is fetched so the tab never OOMs!
        updateHudPill("⚠️ 84M auto-download paused (<8 GB RAM)");
        return;
      }
      if (wantTinyBootstrap) {
        syncLiveHfSelectUi("tiny");
        updateHudPill();
        syncMenuTriggerBadge();
        return;
      }
      const cached = await loadCheckpointFromIdb(({ loaded, total }) => {
        if (loaded % 10 === 0 || loaded === total) updateHudPill(`⏳ Restoring IndexedDB (${loaded}/${total})…`);
      });
      if (cached && cached.tensors && cached.tensors["embed0.Em"]) {
        await engine.hotSwapTensors(cached.tensors, cached.shapes, cached.meta.checkpointName || "cached_lily.npz");
        updateHudPill();
        if (engine.paramCount >= 80_000_000 && engine.paramCount <= 90_000_000) {
          const btn84 = document.getElementById("kw-load-hf-84m");
          if (btn84) btn84.textContent = "✓ 84M Active";
        }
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
