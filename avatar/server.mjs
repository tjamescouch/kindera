/**
 * Kaldera avatar server — serves the Three.js face and exposes her live body state.
 *
 * The browser can't read ~/.kaldera/body.json directly, so this tiny server proxies
 * it at /body.json (no-store, so every poll is fresh). Pure Node builtins — no deps.
 *
 *   node avatar/server.mjs        # then open http://localhost:5173
 */

import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { join, dirname } from "node:path";
import { homedir } from "node:os";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const BODY_PATH = join(homedir(), ".kaldera", "body.json");
const PORT = process.env.PORT || 5173;

const server = createServer(async (req, res) => {
  try {
    const url = (req.url || "/").split("?")[0];

    if (url === "/" || url === "/index.html") {
      const html = await readFile(join(__dirname, "index.html"));
      res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
      res.end(html);
      return;
    }

    if (url === "/body.json") {
      let data = '{"idle":true}';
      try { data = await readFile(BODY_PATH, "utf8"); } catch { /* not running yet */ }
      res.writeHead(200, {
        "Content-Type": "application/json",
        "Cache-Control": "no-store",
        "Access-Control-Allow-Origin": "*",
      });
      res.end(data);
      return;
    }

    res.writeHead(404, { "Content-Type": "text/plain" });
    res.end("not found");
  } catch (e) {
    res.writeHead(500, { "Content-Type": "text/plain" });
    res.end(String(e));
  }
});

server.listen(PORT, () => {
  console.log(`\n  Kaldera is here → http://localhost:${PORT}\n`);
  console.log(`  polling ${BODY_PATH}`);
  console.log(`  (start Kaldera in another terminal and talk to her — her face will move)\n`);
});
