#!/usr/bin/env node
/**
 * Empirical Hypothesis Suite for Kindera's Mechanistic Mind Tools on Trained 84.29M Golden Lily Weights.
 * Tests Concept Activation Probing (z >= tau), Logit-Lens Word Clouds, Surgical Concept Boost/Ablation,
 * Magnitude Sparsification (Lottery-Ticket Pruning), and 2D Photo Filters (Contrast, Sharpen, Blur, Sobel Edge).
 */
import { readFileSync, existsSync, writeFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { BPETokenizer } from "../../web/bpe.mjs";
import { loadNpzTensors } from "../../web/npz.mjs";
import { KinderaBrowserEngine } from "../../web/webgpu-bpe-engine.mjs";

const __dirname_resolved = dirname(fileURLToPath(import.meta.url));
const rootDir = join(__dirname_resolved, "..", "..");
const goldenPath = join(rootDir, "..", "hf_staging_kindera_lily_84m", "golden_lily_84m_v1.npz");

const bpeSpec = JSON.parse(readFileSync(join(rootDir, "web", "default-bpe.json"), "utf-8"));
const tok = new BPETokenizer(bpeSpec);
const engine = new KinderaBrowserEngine(tok);

if (existsSync(goldenPath)) {
  const bytes = new Uint8Array(readFileSync(goldenPath));
  const { tensors, shapes } = await loadNpzTensors(bytes);
  await engine.hotSwapTensors(tensors, shapes, "golden_lily_84m_v1.npz");
}

function evalPassageNllAndEntropy(text) {
  const tr = engine._traceConceptForward(text);
  const { V } = engine.spec;
  let mx = -1e30;
  for (let v = 0; v < V; v++) if (tr.logits[v] > mx) mx = tr.logits[v];
  let se = 0;
  const probs = new Float64Array(V);
  for (let v = 0; v < V; v++) { probs[v] = Math.exp(tr.logits[v] - mx); se += probs[v]; }
  let ent = 0;
  for (let v = 0; v < V; v++) {
    const p = probs[v] / se;
    if (p > 1e-15) ent -= p * Math.log(p);
  }
  const topIds = Array.from({ length: V }, (_, i) => i).sort((a, b) => probs[b] - probs[a]).slice(0, 5);
  return {
    entropyNats: Number(ent.toFixed(4)),
    topNext: topIds.map((id) => ({ token: tok.decode([id]).replace(/\n/g, "↵"), prob: Number((probs[id] / se).toFixed(4)) })),
  };
}

const evalSentences = [
  "Once upon a time a little girl found a bright red apple in the garden.",
  "What is two plus three?",
  "The knight opened the wooden door of the dark castle.",
];

async function evalBaselineSummary(tag) {
  const samples = [];
  let entSum = 0;
  for (const s of evalSentences) {
    const m = evalPassageNllAndEntropy(s);
    entSum += m.entropyNats;
    const reply = await engine.generateReply([{ role: "user", content: s }], { maxNewTokens: 20, temperature: 0.0 });
    samples.push({ prompt: s, reply, topNext: m.topNext[0], entropyNats: m.entropyNats });
  }
  return { tag, meanEntropyNats: Number((entSum / evalSentences.length).toFixed(4)), samples };
}

const baseEval = await evalBaselineSummary("unmodified_84m");

// Experiment 1: Concept Activation Probe + Logit-Lens Word Cloud + Surgical Boost (+0.85) vs Zero-Ablation (-1.0)
const conceptPrompt = "The friendly dragon breathed warm fire over the mountain castle.";
const probeBase = engine.probeConceptActivations({ prompt: conceptPrompt, thresholdSigma: 2.5, contrastive: true });
delete probeBase._internalTrace;

const steerBoost = engine.steerConceptCircuit({ prompt: conceptPrompt, thresholdSigma: 2.5, gain: 0.85, contrastive: true });
const replyBoosted = await engine.generateReply([{ role: "user", content: "Tell me a short story about the mountain castle." }], { maxNewTokens: 22, temperature: 0.0 });
const controlBoosted = await engine.generateReply([{ role: "user", content: "What is two plus three?" }], { maxNewTokens: 16, temperature: 0.0 });
engine.revertEditedWeights({ all: true });

const steerAblate = engine.steerConceptCircuit({ prompt: conceptPrompt, thresholdSigma: 2.5, gain: -1.0, contrastive: true });
const replyAblated = await engine.generateReply([{ role: "user", content: "Tell me a short story about the mountain castle." }], { maxNewTokens: 22, temperature: 0.0 });
const controlAblated = await engine.generateReply([{ role: "user", content: "What is two plus three?" }], { maxNewTokens: 16, temperature: 0.0 });
engine.revertEditedWeights({ all: true });

const replyBaselineStory = await engine.generateReply([{ role: "user", content: "Tell me a short story about the mountain castle." }], { maxNewTokens: 22, temperature: 0.0 });

// Experiment 2: Photo Filters & Threshold Sparsification on Top FFN Layer (`ffn10.W2`) & All FFN
const filterTrials = [];
for (const trial of [
  { label: "Contrast S-Curve (+0.45, all_ffn)", filter: "contrast", strength: 0.45, scope: "all_ffn" },
  { label: "Unsharp Mask Sharpen (+0.40, all_ffn)", filter: "spatial", strength: 0.40, scope: "all_ffn" },
  { label: "Gaussian Blur Dull (-0.50, all_ffn)", filter: "spatial", strength: -0.50, scope: "all_ffn" },
  { label: "Magnitude Prune |W|<tau (+0.55, all_ffn)", filter: "threshold", strength: 0.55, scope: "all_ffn" },
  { label: "Sobel Edge-Only (+0.85, top_layer)", filter: "edge_sobel", strength: 0.85, scope: "tensor" },
  { label: "Posterize 5-Level Quantize (+0.60, all_ffn)", filter: "posterize", strength: 0.60, scope: "all_ffn" },
]) {
  const fRes = engine.applyWeightFilter({
    name: engine.w2Key,
    filter: trial.filter,
    strength: trial.strength,
    scope: trial.scope,
    preserveNorm: true,
  });
  const ev = await evalBaselineSummary(trial.label);
  filterTrials.push({
    label: trial.label,
    deltaNorm: fRes.delta_norm,
    metrics: fRes.metrics,
    meanEntropyNats: ev.meanEntropyNats,
    storyReply: ev.samples[0].reply,
    mathReply: ev.samples[1].reply,
  });
  engine.revertEditedWeights({ all: true });
}

const report = {
  model: engine.checkpointName,
  parameters: engine.paramCount,
  spec: engine.spec,
  baseline: baseEval,
  conceptExperiment: {
    prompt: conceptPrompt,
    thresholdSigma: probeBase.thresholdSigma,
    activeNeuronCount: probeBase.activeNeuronCount,
    totalFfnNeurons: probeBase.totalFfnNeurons,
    activePct: probeBase.activePct,
    peakLayer: probeBase.peakLayer,
    perLayerCounts: probeBase.layers.map((l) => ({ layer: l.layer, activeCount: l.activeCount, maxZ: l.maxZ })),
    wordCloudPromotedTop12: probeBase.promotedTokens.slice(0, 12),
    wordCloudSuppressedTop6: probeBase.suppressedTokens.slice(0, 6),
    topLitNeuronsWithWords: probeBase.topNeurons.slice(0, 6),
    storyBaseline: replyBaselineStory,
    boostedCircuit: {
      modifiedNeurons: steerBoost.modifiedNeuronsCount,
      touchedPct: steerBoost.touchedPct,
      deltaNorm: steerBoost.deltaNorm,
      afterTopTokens: steerBoost.afterTopTokens.slice(0, 5),
      storyReply: replyBoosted,
      mathControlReply: controlBoosted,
    },
    ablatedCircuit: {
      modifiedNeurons: steerAblate.modifiedNeuronsCount,
      touchedPct: steerAblate.touchedPct,
      deltaNorm: steerAblate.deltaNorm,
      afterTopTokens: steerAblate.afterTopTokens.slice(0, 5),
      storyReply: replyAblated,
      mathControlReply: controlAblated,
    },
  },
  filterExperiments: filterTrials,
};

console.log(JSON.stringify(report, null, 2));
