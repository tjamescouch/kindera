import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { execFileSync } from "node:child_process";

const __dirname_resolved = dirname(fileURLToPath(import.meta.url));
const rootDir = join(__dirname_resolved, "..");

test("Pure-browser Kindera WebGPU runtime: BPE, NPZ streaming, sel2metal WGSL shaders, Sleep Consolidation, Neural CT, Simon Says Body, extra-word trim, and consolation prizes", async () => {
  const bpeMod = await import("../src/web/bpe.mjs");
  const npzMod = await import("../src/web/npz.mjs");
  const engMod = await import("../src/web/webgpu-bpe-engine.mjs");
  const arenaMod = await import("../src/web/browser-arena.mjs");
  const wgslMod = await import("../src/web/shaders/sel2metal-bpe-wgsl.mjs");

  // 0. Verify procedural < 8 GB browser memory detector (`assessBrowserMemory`)
  const hostMod = await import("../src/web/inbrowser-host.mjs");
  const lowMem4 = hostMod.assessBrowserMemory({ nav: { deviceMemory: 4 } });
  assert.equal(lowMem4.lowMemory, true);
  assert.ok(lowMem4.summary.includes("4 GB RAM (< 8 GB)"));
  const okMem8 = hostMod.assessBrowserMemory({
    nav: { deviceMemory: 8 },
    perf: { memory: { jsHeapSizeLimit: 4 * 1024 ** 3, usedJSHeapSize: 0.4 * 1024 ** 3 } },
  });
  assert.equal(okMem8.lowMemory, false);
  assert.ok(okMem8.summary.includes("≥ 8 GB RAM"));
  const hostSrc = readFileSync(join(rootDir, "src", "web", "inbrowser-host.mjs"), "utf-8");
  assert.ok(hostSrc.includes("Do not use this if you do not have sufficient memory"));
  assert.ok(!hostSrc.includes("kw-big-red-btn"));

  const webIndexHtml = readFileSync(join(rootDir, "files", "web", "index.html"), "utf-8");
  assert.ok(webIndexHtml.includes('id="game-cycle-btn"'));
  assert.ok(webIndexHtml.includes('id="game-cycle-rounds"'));
  assert.ok(webIndexHtml.includes('id="compute-device-btn"'));
  assert.ok(webIndexHtml.includes("observeCycleModeProgress"));
  assert.ok(webIndexHtml.includes("toggleCycleMode"));

  // 1. Verify sel2metal-emitted WGSL shaders cover all 4 Lily rungs & 5 step targets
  for (const key of ["512_8_64_2048_4096", "768_12_64_3072_4096", "896_16_56_3584_4096", "1536_24_64_6144_4096"]) {
    assert.ok(wgslMod.SEL2METAL_BPE_WGSL[key], `missing sel2metal WGSL rung ${key}`);
    for (const tgt of ["qkv_proj", "attn_resid", "ffn_out", "ffn_resid", "logits_out"]) {
      const plan = wgslMod.SEL2METAL_BPE_WGSL[key].targets[tgt];
      assert.ok(plan && plan.wgsl.includes("// sel2metal: WGSL compute kernels, float32 (webgpu-f32)"));
      assert.ok(plan.kernels.length >= 1);
    }
  }

  // 2. Verify 4,096-vocab byte-level BPE round-trip
  const bpeSpec = JSON.parse(readFileSync(join(rootDir, "src", "web", "default-bpe.json"), "utf-8"));
  const tok = new bpeMod.BPETokenizer(bpeSpec);
  assert.equal(tok.vocabSize, 4096);
  const sample = '"Simon says raise your right hand!" said Sam.\n"I raise my right hand!" said Lily.';
  const ids = tok.encode(sample);
  assert.ok(ids.length > 5 && ids.length < sample.length);
  assert.equal(tok.decode(ids), sample);

  // 3. Verify NPZ export & streaming reload (`p::*` keys)
  const boot = engMod.makeBootstrapMiniBrain(4096);
  const npzBytes = npzMod.exportNpzBytes(boot.tensors, boot.shapes, { prefixP: true });
  const reloaded = await npzMod.loadNpzTensors(npzBytes);
  assert.deepEqual(reloaded.shapes["embed0.Em"], [4096, 128]);
  assert.equal(reloaded.tensors["ffn3.W2"].length, 128 * 512);

  // 4. Verify in-browser transformer generation, online ΔW REINFORCE, Associative Sleep Consolidation, & Neural CT
  const engine = new engMod.KinderaBrowserEngine(tok);
  const reply = await engine.generateReply([{ role: "user", content: "Simon says raise your right hand!" }]);
  assert.ok(reply.length > 3);

  const sleepOut = await engine.forceSleepConsolidate({
    sleep: true,
    evictedText: '"A zephbell is a copper lighthouse chime." said Sam.\n"A zephbell is a copper lighthouse chime." said Lily.',
    reason: "unit_test_sleep",
    flushKv: true,
  });
  assert.equal(sleepOut.ok, true);
  assert.equal(sleepOut.context_flushed, true);
  assert.ok(sleepOut.auto_consolidation.sleep_nll_end < sleepOut.auto_consolidation.sleep_nll_start);

  const catalog = engine.getWeightsCatalog();
  assert.equal(catalog.ok, true);
  assert.equal(catalog.total_tensors, catalog.tensors.length);
  assert.equal(typeof catalog.update_count, "number");
  assert.ok(catalog.tensors.length > 30);
  assert.equal(typeof catalog.tensors[0].numel, "number");
  assert.equal(typeof catalog.tensors[0].l2_norm, "number");
  const sliceAx = engine.getWeightSliceBytes({ name: "ffn3.W2", plane: "axial" });
  assert.equal(sliceAx.meta.rows, 128);
  assert.equal(sliceAx.meta.cols, 512);
  assert.equal(sliceAx.meta.numel_returned, 128 * 512);
  assert.equal(typeof sliceAx.meta.l2_norm, "number");
  assert.deepEqual(sliceAx.meta.axial_shape, [128, 512]);
  assert.deepEqual(sliceAx.meta.orig_shape, [128, 512]);
  const paintRes = engine.paintWeightStrokes({ name: "ffn3.W2", polarity: 1, delta: 0.02, points: [[10, 12]] });
  assert.equal(paintRes.ok, true);
  assert.ok(paintRes.delta_norm > 0);
  const revRes = engine.revertEditedWeights({ all: true });
  assert.ok(revRes.reverted.includes("ffn3.W2"));

  // 5. Verify browser Simon Says Body, Extra-Word Penalty, and Consolation Prizes
  let lastGesture = "";
  const coord = new arenaMod.BrowserGameCoordinator(engine, {
    onBodyEvent: (b) => { if (b.gesture) lastGesture = b.gesture; },
  });
  assert.equal(arenaMod.inferBodyGestureFromUtterance("I raise my right hand!"), "raise_right_hand");
  assert.equal(arenaMod.inferBodyGestureFromUtterance("I stay still because Simon did not say!"), "hold_still");
  assert.equal(arenaMod.computeExtraWordPenalty("repeat_first_word", "goodbye extra extra").penalty, 4);
  assert.equal(arenaMod.computeConsolationBonus("repeat_first_word", "pebble").bonus, 4);

  const zippedSimon = await coord.turboZipArena(25, "simon_says_body");
  assert.equal(zippedSimon.gameKey, "simon_says_body");
  assert.ok(zippedSimon.stats.episodes_zipped >= 25);
  assert.ok(lastGesture.length > 0 || coord.bodyPostureKey.length > 0);

  // 6. Verify static `web/index.html` & `web/weights.html` exist with boot interceptor & Connect-the-Dots tracer
  assert.ok(existsSync(join(rootDir, "files", "web", "index.html")));
  assert.ok(existsSync(join(rootDir, "files", "web", "weights.html")));
  assert.ok(readFileSync(join(rootDir, "files", "web", "index.html"), "utf-8").includes("bootKinderaInBrowser"));
  assert.ok(readFileSync(join(rootDir, "files", "web", "weights.html"), "utf-8").includes("buildCircuitConstellation"));
});

test("Python arena_daemon.py: Simon Says Body, extra-word trim, and consolation prizes", () => {
  const daemonPy = join(rootDir, "src", "python", "textarena", "arena_daemon.py");
  const pyCheck = `
import importlib.util, os, tempfile
os.environ["KINDERA_MUTE"] = "1"
elo_tf = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
elo_tf.close()
os.environ["KINDERA_SKILL_ELO_PATH"] = elo_tf.name
spec = importlib.util.spec_from_file_location("arena_daemon", ${JSON.stringify(daemonPy)})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

sess = mod.LiveArenaSession()

# Simon Says Body works & zips cleanly
sess.start_match("simon_says_body")
z_ss = sess.turbo_zip(12, "simon_says_body")
assert z_ss["stats"]["episodes_zipped"] >= 12

# Extra-word penalty trims rambling answers ("goodbye friend today" on 1-word repeat_first_word -> 10 - 2 = +8)
sess.start_match("repeat_first_word")
sess.step_match(user_hint="Goodbye quiet little harbor.")
ram_win = sess.step_match(lily_utterance="The word is goodbye really truly")
assert ram_win["score_delta"] < 10 and "extra-word penalty" in ram_win["verdict_speech"], f"expected extra-word trim, got {ram_win}"

# Right-count + right-kind consolation prize on word_count ("There are 9 words" when true is 4 -> +4 consolation at Beginner Elo!)
mod.set_game_skill_elo("word_count", 800)
sess.start_match("word_count")
sess.step_match(user_hint="Warm lanterns shine tonight.")
wc_cons = sess.step_match(lily_utterance="There are 9 words.")
assert wc_cons["score_delta"] == 4 and "Consolation" in wc_cons["verdict_speech"], f"expected +4 number-kind & concise-count consolation, got {wc_cons}"
os.unlink(elo_tf.name)
`;
  execFileSync("python3", ["-c", pyCheck], { stdio: "pipe" });
});
