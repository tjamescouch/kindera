import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname_resolved = dirname(fileURLToPath(import.meta.url));
const rootDir = join(__dirname_resolved, "..");

test("Pure-Browser Direct Chat, Loaded .npz Free-Form Arena, Weight Filter Lab (Sharpen/Dull), Motor Head & Anti-Poison DiLoCo", async () => {
  const bpeMod = await import("../src/web/bpe.mjs");
  const engMod = await import("../src/web/webgpu-bpe-engine.mjs");
  const arenaMod = await import("../src/web/browser-arena.mjs");
  const swarmMod = await import("../src/web/diloco-swarm.mjs");

  const bpeSpec = JSON.parse(readFileSync(join(rootDir, "src", "web", "default-bpe.json"), "utf-8"));
  const tok = new bpeMod.BPETokenizer(bpeSpec);
  const engine = new engMod.KinderaBrowserEngine(tok);

  // 1. Direct Chat emits `turns` with `speaker: 'user'` + immediate optimistic `thinking: true` broadcast + trains `motor0.Wm`
  const events: any[] = [];
  const bodyEvents: any[] = [];
  const coord = new arenaMod.BrowserGameCoordinator(engine, {
    onGameEvent: (st: any) => events.push(st),
    onBodyEvent: (b: any) => bodyEvents.push(b),
  });

  const st = await coord.sendChat("Simon says raise your right hand!");
  assert.ok(events.length >= 2);
  assert.equal(events[0].thinking, true);
  assert.equal(events[0].turns.length, 1);
  assert.equal(events[0].turns[0].speaker, "user");
  assert.equal(events[0].turns[0].text, "Simon says raise your right hand!");

  assert.equal(st.thinking, false);
  assert.equal(st.turns.length, 2);
  assert.equal(st.turns[0].speaker, "user");
  assert.equal(st.turns[1].speaker, "lily");
  assert.equal(typeof st.modelLabel, "string");
  assert.ok(bodyEvents.some((b) => b.gesture === "raise_right_hand"));

  const cat = engine.getWeightsCatalog();
  assert.ok(cat.tensors.some((t: any) => t.name === "motor0.Wm"));
  for (let i = 0; i < 8; i++) {
    engine.trainMotorHead("wave_right_hand", 3.0, "wave hello");
  }
  const pred = engine.predictMotorGesture("wave hello");
  assert.equal(pred?.gesture, "wave_right_hand");

  // 2. Loaded (!isBootstrap) checkpoints generate real free-form replies in Arena instead of canned options
  const clonedTensors: Record<string, Float32Array> = {};
  const clonedShapes: Record<string, number[]> = {};
  for (const [k, v] of Object.entries(engine.tensors)) {
    if (k === "motor0.Wm") continue;
    clonedTensors[k] = (v as Float32Array).slice();
    clonedShapes[k] = [...engine.shapes[k]];
  }
  await engine.hotSwapTensors(clonedTensors, clonedShapes, "custom_loaded_test.npz");
  assert.equal(engine.isBootstrap, false);

  let genCalled = 0;
  const origGen = engine.generateReply.bind(engine);
  engine.generateReply = async (...args: any[]) => {
    genCalled += 1;
    return origGen(...args);
  };
  const coord2 = new arenaMod.BrowserGameCoordinator(engine, {});
  coord2.startArenaMatch("repeat_first_word", false);
  await coord2.stepArenaMatch("", false); // Sam speaks
  const matchAfterLily = await coord2.stepArenaMatch("", false); // Lily runs Stage-1 CoT + Stage-2 spoken reply!
  assert.equal(genCalled, 2);
  const lilyTurn = [...matchAfterLily.transcript].reverse().find((t: any) => t.speaker === "lily");
  assert.ok(lilyTurn && typeof lilyTurn.thought === "string" && lilyTurn.thought.length > 0);
  // Toggling CoT off drops back to 1-pass direct generation
  engine.cotEnabled = false;
  await coord2.stepArenaMatch("", false); // Sam speaks
  await coord2.stepArenaMatch("", false); // Lily speaks (no CoT)
  assert.equal(genCalled, 3);
  engine.cotEnabled = true;

  // Zork also generates & records two-stage Chain-of-Thought on entries + transcript
  const zState = await coord2.stepZork("open mailbox", false);
  const lastZEntry = zState.entries[zState.entries.length - 1];
  assert.ok(lastZEntry && typeof lastZEntry.thought === "string" && lastZEntry.thought.length > 0);
  assert.equal(genCalled, 5);

  // 3. Weight Filter Lab sharpens & dulls across all 4 families, preserves ||W||_F, and reverts bit-exact to checkpoint anchor
  const origW2 = engine.anchorW2.slice();
  const sharp = engine.applyWeightFilter({
    name: engine.w2Key,
    filter: "contrast",
    strength: 0.60,
    scope: "tensor",
    preserveNorm: true,
  });
  assert.equal(sharp.ok, true);
  assert.ok(Math.abs(sharp.metrics.frob_after - sharp.metrics.frob_before) < 1e-3);
  assert.ok(sharp.metrics.kurtosis_after > sharp.metrics.kurtosis_before);
  assert.ok(sharp.metrics.sparsity_after_pct > sharp.metrics.sparsity_before_pct);

  engine.revertEditedWeights({ name: engine.w2Key });
  let maxDiff = 0;
  for (let i = 0; i < origW2.length; i++) {
    maxDiff = Math.max(maxDiff, Math.abs(engine.tensors[engine.w2Key][i] - origW2[i]));
  }
  assert.equal(maxDiff, 0);

  const dull = engine.applyWeightFilter({
    name: engine.w2Key,
    filter: "contrast",
    strength: -0.60,
    scope: "tensor",
    preserveNorm: true,
  });
  assert.equal(dull.ok, true);

  // Verify classic photo-editing filters (Sobel edge detect, Laplacian, Emboss, Posterize, Median denoise, Exposure, Invert)
  for (const fx of ["edge_sobel", "edge_laplacian", "emboss", "posterize", "median_denoise", "exposure", "invert"]) {
    const resFx = engine.applyWeightFilter({
      name: engine.w2Key,
      filter: fx,
      strength: 0.55,
      scope: "tensor",
      preserveNorm: true,
    });
    assert.equal(resFx.ok, true, `filter ${fx} should succeed`);
    assert.ok(resFx.delta_norm > 0, `filter ${fx} should mutate weights`);
  }
  engine.revertEditedWeights({ all: true });

  // Verify cross-layer Sparse Subnetwork Extractor decodes BPE tokens & downstream links
  const sparseNet = engine.extractSparseSubnetwork({ name: "ffn0.W1", r: 2, c: 3, minSigma: 1.5 });
  assert.equal(sparseNet.ok, true);
  assert.equal(sparseNet.tensor, "ffn0.W1");
  assert.ok(Array.isArray(sparseNet.inputTokens) && Array.isArray(sparseNet.outputTokens));
  assert.ok(Math.abs(dull.metrics.frob_after - dull.metrics.frob_before) < 1e-3);
  assert.ok(dull.metrics.kurtosis_after < dull.metrics.kurtosis_before);
  engine.revertEditedWeights({ all: true });

  for (const fam of ["spectral", "spatial", "threshold"]) {
    const rPos = engine.applyWeightFilter({ name: "attn0.Wq", filter: fam, strength: 0.5, scope: "tensor", preserveNorm: true });
    assert.equal(rPos.ok, true);
    assert.ok(rPos.delta_norm > 0);
    const rNeg = engine.applyWeightFilter({ name: "posenc0.P", filter: fam, strength: -0.5, scope: "tensor", preserveNorm: true });
    assert.equal(rNeg.ok, true);
  }
  engine.revertEditedWeights({ all: true });

  // 4. 5-Layer Anti-Poisoning Public DiLoCo Aggregator blocks NaN, 10,000x scaling bombs, sign-flip attacks & canary regressions
  const N = 64;
  const trueDir = new Float32Array(N);
  for (let i = 0; i < N; i++) trueDir[i] = Math.sin((i + 1) * 0.3) * 0.05;
  const honest1 = Float32Array.from(trueDir, (v, i) => v + 0.002 * Math.cos(i));
  const honest2 = Float32Array.from(trueDir, (v, i) => v - 0.002 * Math.cos(i));
  const honest3 = Float32Array.from(trueDir, (v, i) => v + 0.001 * Math.sin(i * 2));
  const honest4 = Float32Array.from(trueDir, (v) => v * 1.04);

  const nanAttack = Float32Array.from(trueDir);
  nanAttack[7] = Number.NaN;
  const signFlipBomb = Float32Array.from(trueDir, (v) => -v * 10_000.0);

  const res = swarmMod.aggregateByzantineRobustDeltas([
    { peerId: "honest-1", deltas: { "out0.Wo": honest1 } },
    { peerId: "honest-2", deltas: { "out0.Wo": honest2 } },
    { peerId: "honest-3", deltas: { "out0.Wo": honest3 } },
    { peerId: "honest-4", deltas: { "out0.Wo": honest4 } },
    { peerId: "poison-nan", deltas: { "out0.Wo": nanAttack } },
    { peerId: "poison-signflip-10000x", deltas: { "out0.Wo": signFlipBomb } },
  ], { expectedLengths: { "out0.Wo": N } });

  assert.equal(res.ok, true);
  assert.deepEqual(res.acceptedPeers, ["honest-1", "honest-2", "honest-3", "honest-4"]);
  assert.ok(res.rejectedPeers.some((r: any) => r.peerId === "poison-nan"));
  assert.ok(res.rejectedPeers.some((r: any) => r.peerId === "poison-signflip-10000x"));

  const out = res.consensusDeltas["out0.Wo"];
  let dot = 0, a2 = 0, b2 = 0;
  for (let i = 0; i < N; i++) {
    dot += out[i] * trueDir[i];
    a2 += out[i] * out[i];
    b2 += trueDir[i] * trueDir[i];
  }
  assert.ok(dot / Math.sqrt(a2 * b2) > 0.999);

  const rollbackRes = swarmMod.aggregateByzantineRobustDeltas([
    { peerId: "colluder-1", deltas: { "out0.Wo": honest1 } },
  ], {
    baselineCanaryLoss: 1.20,
    maxCanaryDegradation: 0.03,
    evalCanaryLoss: () => 1.48,
  });
  assert.equal(rollbackRes.ok, false);
  assert.equal(rollbackRes.canaryRolledBack, true);

  // 5. Steeper progressive extra-word verbosity penalty wipes out false-positive keyword-stuffing wins (even at 800 Beginner Elo!)
  const exPen = arenaMod.computeExtraWordPenalty("preschool_animals", "dog cat bird fish horse cow sheep goat pig duck");
  assert.equal(exPen.budget, 3);
  assert.ok(exPen.penalty >= 19, `expected steep >=19 verbosity penalty for 7 extra words, got ${exPen.penalty}`);

  const coordRamble = new arenaMod.BrowserGameCoordinator(engine, {});
  coordRamble.startArenaMatch("preschool_animals", false);
  await coordRamble.stepArenaMatch("", false);
  const tgtWord = coordRamble.currentMatch.scenario.targetUtterance;
  const rambleSnap = await coordRamble.stepArenaMatch(`${tgtWord} plus nine extra rambling filler words right here today`, false);
  assert.ok(rambleSnap.score_delta < 0, `expected net negative score on rambling keyword-stuffed answer even at Beginner Elo, got ${rambleSnap.score_delta}`);
  assert.equal(coordRamble.stats.wins, 0);

  // 6. Verify black hair luminance-desaturated shader is compiled into avatar/index.html
  const idxHtml = readFileSync(join(rootDir, "files", "avatar", "index.html"), "utf-8");
  assert.ok(idxHtml.includes("kindera-black-hair-v1"));

  // 7. Thresholded Concept Activation Probe + Logit-Lens Word Cloud + Surgical Concept Boost/Ablate + Exact Revert
  engine.revertEditedWeights({ all: true });
  const snapW2Before = engine.tensors[engine.w2Key].slice();
  const snapWoBefore = engine.tensors["out0.Wo"].slice();

  const probe = engine.probeConceptActivations({
    prompt: "The golden dragon guarded a glowing lantern by the sea.",
    thresholdSigma: 2.2,
    contrastive: true,
  });
  assert.equal(probe.ok, true);
  assert.ok(probe.activeNeuronCount > 0 && probe.activeNeuronCount < probe.totalFfnNeurons * 0.25);
  assert.ok(Array.isArray(probe.promotedTokens) && probe.promotedTokens.length >= 10);
  assert.ok(Array.isArray(probe.suppressedTokens) && probe.suppressedTokens.length >= 8);
  assert.ok(Array.isArray(probe.topNeurons) && probe.topNeurons.length > 0);
  assert.ok(Array.isArray(probe.topNeurons[0].promotedWords));

  const topWord = probe.promotedTokens[0].token;
  const boostRes = engine.steerConceptCircuit({
    prompt: "The golden dragon guarded a glowing lantern by the sea.",
    thresholdSigma: 2.2,
    gain: 0.75,
    contrastive: true,
  });
  assert.equal(boostRes.ok, true);
  assert.ok(boostRes.modifiedNeuronsCount > 0);
  assert.ok(boostRes.deltaNorm > 0);
  const afterBoostTop = boostRes.afterTopTokens.find((t: any) => t.token === topWord);
  const beforeBoostTop = boostRes.beforeTopTokens.find((t: any) => t.token === topWord);
  if (afterBoostTop && beforeBoostTop) {
    assert.ok(afterBoostTop.deltaLogit > beforeBoostTop.deltaLogit, "Concept boost should strengthen top concept token deltaLogit");
  }

  const ablateRes = engine.steerConceptCircuit({
    prompt: "The golden dragon guarded a glowing lantern by the sea.",
    thresholdSigma: 2.2,
    gain: -1.0,
    contrastive: true,
  });
  assert.equal(ablateRes.ok, true);
  assert.ok(ablateRes.modifiedNeuronsCount > 0);

  engine.revertEditedWeights({ all: true });
  for (let i = 0; i < snapW2Before.length; i += 17) {
    assert.equal(engine.tensors[engine.w2Key][i], snapW2Before[i]);
  }
  for (let i = 0; i < snapWoBefore.length; i += 31) {
    assert.equal(engine.tensors["out0.Wo"][i], snapWoBefore[i]);
  }
});
