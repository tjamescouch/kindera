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
import { existsSync } from "node:fs";
import { createServer, request as httpRequest } from "node:http";
import { dirname, join } from "node:path";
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

function runBgBuild() {
  return new Promise((resolve, reject) => {
    const p = spawn("npm", ["run", "build"], {
      cwd: projectDir,
      stdio: "pipe",
      env: { ...process.env },
    });
    let stderr = "";
    p.stderr.on("data", (d) => { stderr += d.toString(); });
    p.on("close", (code) => {
      if (code === 0) resolve(true);
      else reject(new Error(`Background build exited ${code}: ${stderr.slice(-300)}`));
    });
  });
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
    return { ok: true, prevColor, activeColor, upstreamPort: nextPort, generation: deployGeneration, elapsedMs: Date.now() - t0 };
  } finally {
    deploying = false;
  }
}

const proxy = createServer((req, res) => {
  if (req.url === "/__bluegreen/status") {
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ ok: true, publicPort, activeColor, upstreamPort: SLOTS[activeColor], deploying, generation: deployGeneration }));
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

(async () => {
  activeProc = spawnWorker("blue");
  await waitHealth(SLOTS.blue, 18000);
  proxy.listen(publicPort, () => {
    console.log(`[blue-green] Live zero-downtime front-door ready on http://localhost:${publicPort} -> ${activeColor} (:${SLOTS[activeColor]})`);
  });
})();
