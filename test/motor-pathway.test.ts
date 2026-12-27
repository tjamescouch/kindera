import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname_resolved = dirname(fileURLToPath(import.meta.url));
const rootDir = join(__dirname_resolved, "..");

test("Multi-layer early+mid+late premotor pathway (motor0.Wm -> VRM body gestures)", async () => {
  const bpeMod = await import("../src/web/bpe.mjs");
  const engMod = await import("../src/web/webgpu-bpe-engine.mjs");
  const arenaMod = await import("../src/web/browser-arena.mjs");

  const bpeSpec = JSON.parse(readFileSync(join(rootDir, "src", "web", "default-bpe.json"), "utf-8"));
  const tok = new bpeMod.BPETokenizer(bpeSpec);
  const engine = new engMod.KinderaBrowserEngine(tok);

  // 1. Step-0 early+mid+late cortical premotor routing discriminates lateral & head actions
  const cases: Array<[string, string]> = [
    ["Raise your right hand high!", "raise_right_hand"],
    ["Lift your left hand up!", "raise_left_hand"],
    ["Raise both arms high into the sky!", "raise_both_arms"],
    ["Wave hello to me!", "wave_right_hand"],
    ["Yes, nod your head!", "nod_yes"],
    ["No, shake your head!", "shake_no"],
    ["Take a bow and thank you!", "bow_head"],
    ["Close your eyes and sleep.", "close_eyes"],
  ];

  for (const [cue, expected] of cases) {
    const pred = engine.predictMotorGesture(cue);
    assert.ok(pred, `expected motor prediction for "${cue}"`);
    assert.ok(Array.isArray(pred.layers) && pred.layers.length === 3, "expected [L_early, L_mid, L_late] layer triplet");
    assert.equal(pred.gesture, expected, `cue "${cue}" predicted ${pred.gesture} (top3=${JSON.stringify(pred.top3)}) instead of ${expected}`);
    assert.ok(pred.prob > 0.16, `expected decisive motor probability > 0.16, got ${pred.prob}`);
  }

  // 2. Online premotor plasticity (`trainMotorHead`) increases target probability monotonically
  const customCue = "Signal the lantern watchtower across the bay.";
  const before = engine.predictMotorGesture(customCue);
  const beforeWaveProb = before.top3.find((x: { gesture: string; prob: number }) => x.gesture === "wave_right_hand")?.prob ?? 0;
  engine.trainMotorHead("wave_right_hand", 4.0, customCue);
  engine.trainMotorHead("wave_right_hand", 4.0, customCue);
  const after = engine.predictMotorGesture(customCue);
  assert.equal(after.gesture, "wave_right_hand");
  assert.ok(after.prob > beforeWaveProb, `expected wave_right_hand prob to rise (${beforeWaveProb} -> ${after.prob})`);

  // 3. Direct Chat emits live VRM body gesture without requiring magic "Simon says" prefix
  const bodyEvents: Array<{ gesture?: string; posture?: string }> = [];
  const coord = new arenaMod.BrowserGameCoordinator(engine, {
    onBodyEvent: (ev: { gesture?: string; posture?: string }) => bodyEvents.push(ev),
  });
  await coord.sendChat("Wave hello and smile!");
  assert.ok(
    bodyEvents.some((ev) => ev.gesture === "wave_right_hand"),
    `expected sendChat("Wave hello and smile!") to emit wave_right_hand body event, got ${JSON.stringify(bodyEvents)}`,
  );
});
