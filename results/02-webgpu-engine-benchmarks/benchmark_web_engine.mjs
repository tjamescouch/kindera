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

  // 3. Evicted-context weight distillation ("sleep consolidation") NLL before/after KV flush,
  //    INCLUDING paraphrased recall probe & unrelated held-out collateral damage controls!
  const evictedDialogue =
    '"Remember this definition: a sunscroll is a cedar map tube sealed with wax." said Sam.\n' +
    '"A sunscroll is a cedar map tube sealed with wax." said Lily.';
  const paraphrasePrefix = '"Tell me in your own words, what is a sunscroll?" asked Sam.\n"It is a';
  const paraphraseFull = paraphrasePrefix + ' cedar map tube sealed with wax." said Lily.';
  const unrelatedHeldout =
    '"When winter snow covers the hills, birds gather near the bakery window for crumbs." said Sam.\n' +
    '"They chirp together in the bright morning sun." said Lily.\n' +
    '"The old clock tower chimed twelve times across the quiet town square." said Sam.';

  async function evalZeroKvSpanNll(text, prefix = null) {
    const ids = tok.encode(text);
    const startIdx = prefix ? tok.encode(prefix).length - 1 : 0;
    engine.clearKvCache("bench_eval");
    let nll = 0;
    let cnt = 0;
    for (let t = 0; t < ids.length - 1; t++) {
      const lg = await engine._stepSingleTokenAsync(ids[t], t);
      if (t >= startIdx) {
        let mx = -1e30;
        for (let v = 0; v < lg.length; v++) if (lg[v] > mx) mx = lg[v];
        let se = 0;
        for (let v = 0; v < lg.length; v++) se += Math.exp(lg[v] - mx);
        nll -= (lg[ids[t + 1]] - mx) - Math.log(se);
        cnt++;
      }
    }
    engine.clearKvCache("bench_eval_done");
    return { nll: Number((nll / Math.max(1, cnt)).toFixed(4)), tokens: cnt };
  }

  const paraBefore = await evalZeroKvSpanNll(paraphraseFull, paraphrasePrefix);
  const collateralBefore = await evalZeroKvSpanNll(unrelatedHeldout);
  const tSleep0 = performance.now();
  const sleepReceipt = await engine.forceSleepConsolidate({
    sleep: true,
    evictedText: evictedDialogue,
    reason: "benchmark_evicted_kv_distillation",
    flushKv: true,
  });
  engine.sleeping = false;
  const sleepConsolidationMs = performance.now() - tSleep0;
  const kvAfterFlush = engine.kvCachedIds.length;
  const paraAfter = await evalZeroKvSpanNll(paraphraseFull, paraphrasePrefix);
  const collateralAfter = await evalZeroKvSpanNll(unrelatedHeldout);

  // 4. `.npz` serialization + 50-trial zero-copy header/view parse round-trip on bootstrap checkpoint
  const tExport0 = performance.now();
  const npzBytes = exportNpzBytes(engine.tensors, engine.shapes);
  const npzExportMs = performance.now() - tExport0;

  let parsed = null;
  for (let w = 0; w < 10; w++) parsed = await loadNpzTensors(npzBytes);
  const parseTimes = [];
  for (let i = 0; i < 50; i++) {
    const tParse0 = performance.now();
    parsed = await loadNpzTensors(npzBytes);
    parseTimes.push(performance.now() - tParse0);
  }
  parseTimes.sort((a, b) => a - b);
  const npzParseMs = parseTimes[25];
  const npzParseP95Ms = parseTimes[47];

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
      paraphrased_answer_tokens: paraBefore.tokens,
      paraphrased_answer_nll_before: paraBefore.nll,
      paraphrased_answer_nll_after: paraAfter.nll,
      unrelated_heldout_tokens: collateralBefore.tokens,
      unrelated_heldout_nll_before: collateralBefore.nll,
      unrelated_heldout_nll_after: collateralAfter.nll,
      kv_cache_tokens_after_flush: kvAfterFlush,
      npz_archive_bytes: npzBytes.byteLength,
      npz_export_ms: Number(npzExportMs.toFixed(3)),
      npz_zero_copy_view_parse_median_ms_50trials: Number(npzParseMs.toFixed(4)),
      npz_zero_copy_view_parse_p95_ms_50trials: Number(npzParseP95Ms.toFixed(4)),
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
