#!/usr/bin/env node
/**
 * Zero-Downtime Blue-Green Front-Door Proxy & Hot-Swapper (`http://localhost:5174`).
 *
 * Keeps `:5174` bound continuously while Blue (`:5175`) and Green (`:5176`) workers alternate:
 *   - `node scripts/blue-green-serve.mjs 5174` -> starts front-door proxy on `:5174` + Blue worker on `:5175`.
 *   - `curl -X POST http://127.0.0.1:5174/__bluegreen/deploy` (or `SIGUSR2`) ->
 *       1. Runs `npm run build` & `build-web.mjs` in the background while current slot keeps serving `:5174`!
 *       2. Boots the standby slot (`:5176` or `:5175`) and waits until `/config` responds 200 OK.
 *       3. Atomically flips active traffic in <1ms (`Blue <-> Green`) and gracefully retires the old worker!
 */
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { createServer, request as httpRequest } from "node:http";
import { dirname, extname, join } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const projectDir = existsSync(join(__dirname, "..", "package.json"))
  ? join(__dirname, "..")
  : join(__dirname, "..", "src");
const workerScript = join(__dirname, "serve-voiced-zork.mjs");

const publicPort = Number(process.argv[2] || process.env.KINDERA_BODY_PORT || 5174);
const SLOTS = {
  blue: publicPort + 1,
  green: publicPort + 2,
};

let activeColor = "blue";
let activeProc = null;
let deploying = false;
let deployGeneration = 1;
let uiGeneration = 1;
let pendingSwapAfterCurrent = false;

function waitHealth(port, timeoutMs = 15000) {
  const start = Date.now();
  return new Promise((resolve, reject) => {
    const probe = () => {
      const req = httpRequest(
        { hostname: "127.0.0.1", port, path: "/config", method: "GET", timeout: 1200 },
        (res) => {
          res.resume();
          if (res.statusCode === 200) resolve(true);
          else if (Date.now() - start > timeoutMs) reject(new Error(`Slot :${port} returned HTTP ${res.statusCode}`));
          else setTimeout(probe, 140);
        },
      );
      req.on("error", () => {
        if (Date.now() - start > timeoutMs) reject(new Error(`Timed out waiting for slot :${port}`));
        else setTimeout(probe, 140);
      });
      req.end();
    };
    probe();
  });
}

function runNpmScript(scriptName) {
  return new Promise((resolve, reject) => {
    const p = spawn("npm", ["run", scriptName], {
      cwd: projectDir,
      stdio: "pipe",
      env: { ...process.env },
    });
    let stderr = "";
    p.stderr.on("data", (d) => { stderr += d.toString(); });
    p.on("close", (code) => {
      if (code === 0) resolve(true);
      else reject(new Error(`Background npm run ${scriptName} exited ${code}: ${stderr.slice(-300)}`));
    });
  });
}

async function runBgBuild() {
  await runNpmScript("build");
  await runNpmScript("build:web").catch(() => {});
}

function spawnWorker(color) {
  const port = SLOTS[color];
  const child = spawn(process.execPath, [workerScript, String(port)], {
    cwd: projectDir,
    stdio: "inherit",
    env: { ...process.env, KINDERA_SKIP_LEGACY_5173: "1" },
  });
  return child;
}

async function hotSwapDeploy({ runBuild = true } = {}) {
  if (deploying) return { ok: false, status: "deploy_already_in_progress", activeColor, port: SLOTS[activeColor] };
  deploying = true;
  const nextColor = activeColor === "blue" ? "green" : "blue";
  const nextPort = SLOTS[nextColor];
  const t0 = Date.now();
  try {
    if (runBuild) {
      await runBgBuild();
    }
    const nextProc = spawnWorker(nextColor);
    await waitHealth(nextPort, 18000);

    const prevProc = activeProc;
    const prevColor = activeColor;
    activeColor = nextColor;
    activeProc = nextProc;
    deployGeneration += 1;

    // Drain old worker after in-flight requests settle
    if (prevProc) {
      setTimeout(() => {
        try { prevProc.kill("SIGTERM"); } catch {}
      }, 1500);
    }
    console.log(`[blue-green] Atomic swap ${prevColor} -> ${activeColor} (:${nextPort}) completed in ${Date.now() - t0}ms (0ms downtime).`);
    return { ok: true, prevColor, activeColor, upstreamPort: nextPort, generation: deployGeneration, uiGeneration, elapsedMs: Date.now() - t0 };
  } finally {
    deploying = false;
    if (pendingSwapAfterCurrent) {
      pendingSwapAfterCurrent = false;
      setTimeout(() => {
        void hotSwapDeploy({ runBuild: true }).catch((e) => console.error("[blue-green] Queued auto-swap error:", e.message));
      }, 250);
    }
  }
}

const proxy = createServer((req, res) => {
  if (req.url?.startsWith("/__bluegreen/status")) {
    res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
    res.end(JSON.stringify({ ok: true, publicPort, activeColor, upstreamPort: SLOTS[activeColor], deploying, generation: deployGeneration, uiGeneration }));
    return;
  }
  if (req.url?.startsWith("/__bluegreen/deploy") && req.method === "POST") {
    const skipBuild = req.url.includes("build=0");
    hotSwapDeploy({ runBuild: !skipBuild })
      .then((out) => {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify(out));
      })
      .catch((err) => {
        res.writeHead(500, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ ok: false, error: err.message }));
      });
    return;
  }

  const targetPort = SLOTS[activeColor];
  const upReq = httpRequest(
    {
      hostname: "127.0.0.1",
      port: targetPort,
      path: req.url,
      method: req.method,
      headers: req.headers,
    },
    (upRes) => {
      res.writeHead(upRes.statusCode || 502, upRes.headers);
      upRes.pipe(res);
    },
  );
  upReq.on("error", (err) => {
    if (!res.headersSent) res.writeHead(502, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ ok: false, error: `Upstream ${activeColor} (:${targetPort}) unavailable: ${err.message}` }));
  });
  req.pipe(upReq);
});

process.on("SIGUSR2", () => {
  void hotSwapDeploy({ runBuild: true }).catch((e) => console.error("[blue-green] SIGUSR2 deploy error:", e.message));
});

function collectWatchedSources() {
  const repoRoot = existsSync(join(projectDir, "..", "files", "avatar")) ? join(projectDir, "..") : projectDir;
  const backendDirs = [
    projectDir,
    join(repoRoot, "games"),
    join(projectDir, "python"),
    join(projectDir, "web"),
    join(repoRoot, "web"),
  ];
  const uiFiles = [
    join(repoRoot, "files", "avatar", "index.html"),
    join(repoRoot, "files", "avatar", "weights.html"),
    join(repoRoot, "avatar", "index.html"),
    join(repoRoot, "avatar", "weights.html"),
  ].filter((p) => existsSync(p));

  const skipDirs = new Set(["node_modules", "dist", ".git", "__pycache__", "checkpoints", "models"]);
  const backendFiles = [];
  const walk = (dir, depth = 0) => {
    if (depth > 4 || !existsSync(dir)) return;
    let entries = [];
    try { entries = readdirSync(dir, { withFileTypes: true }); } catch { return; }
    for (const ent of entries) {
      if (skipDirs.has(ent.name)) continue;
      const full = join(dir, ent.name);
      if (ent.isDirectory()) {
        if (ent.name === "avatar" || ent.name === "files" || ent.name === "test") continue;
        walk(full, depth + 1);
      } else if (ent.isFile()) {
        if (ent.name === "version.ts" || ent.name.endsWith(".d.ts")) continue;
        const ext = extname(ent.name);
        if (ext === ".ts" || ext === ".py" || ext === ".mjs") {
          backendFiles.push(full);
        }
      }
    }
  };
  for (const d of new Set(backendDirs)) walk(d, 0);
  return { backendFiles: [...new Set(backendFiles)].sort(), uiFiles: [...new Set(uiFiles)].sort() };
}

function hashFileList(files) {
  const h = createHash("sha256");
  for (const f of files) {
    try {
      const st = statSync(f);
      h.update(f + ":" + st.size + ":");
      h.update(readFileSync(f));
    } catch {}
  }
  return h.digest("hex");
}

function startAutoHotReloadWatcher() {
  if (process.env.KINDERA_NO_WATCH === "1") return;
  let { backendFiles, uiFiles } = collectWatchedSources();
  let lastBackendHash = hashFileList(backendFiles);
  let lastUiHash = hashFileList(uiFiles);
  let uiBuilding = false;
  console.log(`[blue-green] Hot-swap & live browser hot-reload watcher active (${backendFiles.length} backend files, ${uiFiles.length} UI templates).`);

  setInterval(() => {
    const cur = collectWatchedSources();
    const bHash = hashFileList(cur.backendFiles);
    const uHash = hashFileList(cur.uiFiles);
    if (bHash !== lastBackendHash) {
      lastBackendHash = bHash;
      lastUiHash = uHash;
      console.log("[blue-green] Source change detected -> running background build & zero-downtime Blue-Green hot-swap…");
      if (deploying) {
        pendingSwapAfterCurrent = true;
      } else {
        void hotSwapDeploy({ runBuild: true }).catch((e) => console.error("[blue-green] Auto hot-swap failed:", e.message));
      }
      return;
    }
    if (uHash !== lastUiHash && !uiBuilding && !deploying) {
      lastUiHash = uHash;
      uiBuilding = true;
      console.log("[blue-green] UI template change detected -> rebuilding web bundle & triggering live browser hot-reload…");
      runNpmScript("build:web")
        .catch(() => {})
        .finally(() => {
          uiGeneration += 1;
          uiBuilding = false;
        });
    }
  }, 1100).unref?.();
}

(async () => {
  activeProc = spawnWorker("blue");
  await waitHealth(SLOTS.blue, 18000);
  proxy.listen(publicPort, () => {
    console.log(`[blue-green] Live zero-downtime front-door ready on http://localhost:${publicPort} -> ${activeColor} (:${SLOTS[activeColor]})`);
    startAutoHotReloadWatcher();
  });
})();
