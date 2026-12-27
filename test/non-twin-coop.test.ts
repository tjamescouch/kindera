import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { unwrapCoopGameKey } from "../src/games/arena-player.js";
import { getHostMasterVolume, setHostMasterVolume } from "../src/local-voice.js";
import { BPETokenizer } from "../src/web/bpe.mjs";
import { KinderaBrowserEngine, makeBootstrapMiniBrain } from "../src/web/webgpu-bpe-engine.mjs";
import { BrowserGameCoordinator } from "../src/web/browser-arena.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));

describe("Co-op Non-Twin Modes, Dual 3D Eyes, Master Volume & Consolidated Settings", () => {
  it("unwraps twin vs coop_* game keys and controls host master volume cleanly", () => {
    assert.deepEqual(unwrapCoopGameKey("hair_trigger"), { baseKey: "hair_trigger", isCoop: false });
    assert.deepEqual(unwrapCoopGameKey("coop_hair_trigger"), { baseKey: "hair_trigger", isCoop: true });
    assert.deepEqual(unwrapCoopGameKey("coop_whisper_chess"), { baseKey: "whisper_chess", isCoop: true });

    const prevVol = getHostMasterVolume();
    setHostMasterVolume(0.28);
    assert.ok(Math.abs(getHostMasterVolume() - 0.28) < 1e-6);
    setHostMasterVolume(1.5);
    assert.equal(getHostMasterVolume(), 1.0);
    setHostMasterVolume(prevVol);
  });

  it("runs independent Non-Twin LLM and Human Partner turns in BrowserGameCoordinator with Twin vs Non-Twin Elo diff", async () => {
    const bpeJson = JSON.parse(readFileSync(join(__dirname, "..", "src", "web", "default-bpe.json"), "utf8"));
    const tok = new BPETokenizer(bpeJson);
    const lilyEng = new KinderaBrowserEngine(tok, {
      initialCheckpoint: makeBootstrapMiniBrain(tok.vocabSize, 13374201),
    });
    const nonTwinEng = new KinderaBrowserEngine(tok, {
      initialCheckpoint: makeBootstrapMiniBrain(tok.vocabSize, 91827319),
    });
    assert.notEqual(lilyEng.tensors["embed0.Em"][0], nonTwinEng.tensors["embed0.Em"][0]);

    const coord = new BrowserGameCoordinator(lilyEng, { nonTwinEngine: nonTwinEng });
    coord.setCoopPartner("nontwin_llm", false);
    coord.startArenaMatch("coop_whisper_chess", true);
    const st1 = await coord.stepArenaMatch("");
    assert.equal(st1.gameKey, "coop_whisper_chess");
    assert.equal(st1.board.is_coop, true);
    assert.equal(st1.board.coop_partner, "nontwin_llm");
    assert.ok(st1.board.twin_comparison);

    coord.setCoopPartner("human", false);
    coord.startArenaMatch("coop_whisper_chess", true);
    const stHuman = await coord.stepArenaMatch("knight");
    assert.equal(stHuman.board.is_coop, true);
    assert.equal(stHuman.board.coop_partner, "human");
    assert.ok(stHuman.transcript.some((t: { name?: string }) => String(t.name || "").includes("Human") || String(t.name || "").includes("You")));
  });

  it("includes Co-op dropdown category, Dual 3D Eyes, and consolidated bottom-left Settings", () => {
    const html = readFileSync(join(__dirname, "..", "files", "avatar", "index.html"), "utf8");
    assert.ok(html.includes('data-gpcat="coop"'));
    assert.ok(html.includes('value="coop_hair_trigger"'));
    assert.ok(html.includes('id="west-retina-img"'));
    assert.ok(html.includes('id="lily-retina-img"'));
    assert.ok(html.includes('id="ht-settings-btn"'));
    assert.ok(html.includes('id="ht-master-vol-slider"'));
    assert.ok(!html.includes('id="kw-referee-voice-toggle"'));
  });
});
