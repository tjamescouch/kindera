#!/usr/bin/env node
/**
 * Reproducible benchmark & verification script for Kindera's pure-browser engine (`web/`).
 *
 * Run from repository root:
 *   node results/02-webgpu-engine-benchmarks/benchmark_web_engine.mjs
 *
 * Writes measured timings, parameter counts, and NLL before/after evicted-context
 * weight distillation to `results/02-webgpu-engine-benchmarks/web_engine_receipt.json`.
 */

import { readFileSync, writeFileSync } from "node:fs";
import { cpus, platform, arch } from "node:os";
import { performance } from "node:perf_hooks";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { BPETokenizer } from "../../web/bpe.mjs";
import { exportNpzBytes, loadNpzTensors } from "../../web/npz.mjs";
import { KinderaBrowserEngine } from "../../web/webgpu-bpe-engine.mjs";
import { SEL2METAL_BPE_WGSL } from "../../web/shaders/sel2metal-bpe-wgsl.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const rootDir = join(__dirname, "..", "..");

async function main() {
  const bpeSpec = JSON.parse(readFileSync(join(rootDir, "web", "default-bpe.json"), "utf8"));
  const tok = new BPETokenizer(bpeSpec);
  const tBoot0 = performance.now();
  const engine = new KinderaBrowserEngine(tok);
  const bootMs = performance.now() - tBoot0;

  // 1. Positional horizon slab-norm calibration timing (`posenc0.P`)
  const calIters = 200;
  const tCal0 = performance.now();
  let calibratedL = 0;
  for (let i = 0; i < calIters; i++) {
    calibratedL = engine._calibratePositionalHorizon();
  }
  const horizonCalibrationMs = (performance.now() - tCal0) / calIters;

  // 2. Single-turn online policy-gradient update (`ΔW`) latency & log-prob delta
  const cue = "Pure Coordination: choose left or right.";
  const opts = ["I choose left.", "I choose right."];
  const beforeScore = engine.scoreCandidateOptions(cue, opts, 0.25);
  const tRl0 = performance.now();
  const rlRes = engine.applyRewardWeightUpdate({
    reward: 15.0,
    actionText: opts[0],
    lr: 1.2e-3,
    advantageFactor: 1.4,
  });
  const onlineUpdateMs = performance.now() - tRl0;
  const afterScore = engine.scoreCandidateOptions(cue, opts, 0.25);

  // 3. Evicted-context weight distillation ("sleep consolidation") NLL before/after KV flush
  const evictedDialogue =
    '"Remember this definition: a sunscroll is a cedar map tube sealed with wax." said Sam.\n' +
    '"A sunscroll is a cedar map tube sealed with wax." said Lily.';
  const tSleep0 = performance.now();
  const sleepReceipt = await engine.forceSleepConsolidate({
    sleep: true,
    evictedText: evictedDialogue,
    reason: "benchmark_evicted_kv_distillation",
    flushKv: true,
  });
  engine.sleeping = false;
  const sleepConsolidationMs = performance.now() - tSleep0;

  // 4. `.npz` serialization + streaming parse round-trip on bootstrap checkpoint
  const tExport0 = performance.now();
  const npzBytes = exportNpzBytes(engine.tensors, engine.shapes);
  const npzExportMs = performance.now() - tExport0;

  const tParse0 = performance.now();
  const parsed = await loadNpzTensors(npzBytes);
  const npzParseMs = performance.now() - tParse0;
  const npzThroughputMBps = (npzBytes.byteLength / (1024 * 1024)) / (npzParseMs / 1000);

  // 5. WGSL shader pipeline inventory compiled from `web/sel/bpe_step.sel`
  const wgslGeometries = Object.keys(SEL2METAL_BPE_WGSL);
  const wgslKernelsPerGeometry = wgslGeometries.length
    ? Object.keys(SEL2METAL_BPE_WGSL[wgslGeometries[0]]?.targets || {})
    : [];
  const ac = sleepReceipt.auto_consolidation || {};

  const receipt = {
    schema: "kindera.web_engine_benchmark.v1",
    reproduce_command: "node results/02-webgpu-engine-benchmarks/benchmark_web_engine.mjs",
    environment: {
      node: process.version,
      platform: `${platform()}-${arch()}`,
      cpu_model: cpus()[0]?.model || "unknown",
      logical_cores: cpus().length,
      execution_backend: engine.backendLabel,
    },
    bootstrap_model: {
      parameters: engine.paramCount,
      tensor_count: Object.keys(engine.tensors).length,
      vocab_size: tok.vocabSize,
      spec: engine.spec,
      calibrated_context_L: calibratedL,
      init_ms: Number(bootMs.toFixed(3)),
    },
    wgsl_shader_inventory: {
      source_sel: "web/sel/bpe_step.sel",
      geometries: wgslGeometries,
      kernels_per_geometry: wgslKernelsPerGeometry,
    },
    measurements: {
      posenc_horizon_calibration_ms: Number(horizonCalibrationMs.toFixed(4)),
      online_reinforce_update_ms: Number(onlineUpdateMs.toFixed(3)),
      target_option_logprob_before: Number(beforeScore.scores[0].toFixed(5)),
      target_option_logprob_after: Number(afterScore.scores[0].toFixed(5)),
      online_delta_l2_norm: Number((rlRes.delta_w_frobenius ?? rlRes.deltaWoNorm ?? 0).toFixed(6)),
      evicted_kv_distillation_ms: Number(sleepConsolidationMs.toFixed(3)),
      evicted_kv_tokens_distilled: ac.evicted_tokens ?? 0,
      evicted_kv_nll_before: ac.sleep_nll_start ?? null,
      evicted_kv_nll_after: ac.sleep_nll_end ?? null,
      kv_cache_tokens_after_flush: engine.kvCachedIds.length,
      npz_archive_bytes: npzBytes.byteLength,
      npz_export_ms: Number(npzExportMs.toFixed(3)),
      npz_parse_ms: Number(npzParseMs.toFixed(3)),
      npz_parse_throughput_mib_per_s: Number(npzThroughputMBps.toFixed(1)),
      parsed_tensor_count: Object.keys(parsed.tensors).length,
    },
  };

  const outPath = join(__dirname, "web_engine_receipt.json");
  writeFileSync(outPath, JSON.stringify(receipt, null, 2) + "\n", "utf8");
  console.log(JSON.stringify(receipt, null, 2));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
