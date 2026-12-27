import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import {
  initRandomDiskSlabModel,
  forwardStreamedDiskModel,
  hypercloneDiskSlabsAntithetic,
  ShuffledSliceDiskRLTrainer,
} from "../src/disk-hyperclone-rl.js";

function actionProbAtStep(logits: Float32Array, vocabSize: number, stepIdx: number, tokenId: number): number {
  const base = stepIdx * vocabSize;
  let mx = -Infinity;
  for (let v = 0; v < vocabSize; v++) {
    if (logits[base + v] > mx) mx = logits[base + v];
  }
  let sumE = 0;
  for (let v = 0; v < vocabSize; v++) sumE += Math.exp(logits[base + v] - mx);
  return Math.exp(logits[base + tokenId] - mx) / sumE;
}

test("Disk-native Antithetic HyperClone preserves exact Step-0 logits with O(1) resident layer RAM", () => {
  const workDir = mkdtempSync(join(tmpdir(), "kindera-disk-hc-"));
  try {
    const parentDir = join(workDir, "parent_2L");
    const childDir = join(workDir, "child_4L_2x");
    const parent = initRandomDiskSlabModel(
      parentDir,
      {
        vocabSize: 24,
        contextLength: 16,
        dModel: 16,
        nHeads: 2,
        dHead: 8,
        dFfn: 32,
        nLayers: 2,
      },
      1234,
    );

    const probeTokens = [1, 5, 9, 3, 12, 7];
    const parentLogits = forwardStreamedDiskModel(parent, probeTokens);

    const child = hypercloneDiskSlabsAntithetic(parent, childDir, {
      doubleHeadsAndFfn: true,
      interleaveDepth: true,
      antitheticEps: 0.18,
      seed: 99,
    });

    // Verify 2x width + 2x interleaved depth geometry
    assert.equal(child.config.nHeads, 4);
    assert.equal(child.config.dFfn, 64);
    assert.equal(child.config.nLayers, 4);

    const childLogits = forwardStreamedDiskModel(child, probeTokens);
    assert.equal(childLogits.length, parentLogits.length);

    let maxAbsDiff = 0;
    for (let i = 0; i < parentLogits.length; i++) {
      const d = Math.abs(childLogits[i] - parentLogits[i]);
      if (d > maxAbsDiff) maxAbsDiff = d;
    }
    // Antithetic `+eps*U` and `-eps*U` must cancel out to floating-point precision (`0.000` Step-0 loss spike!)
    assert.ok(
      maxAbsDiff < 1e-5,
      `expected Step-0 antithetic HyperClone logits to match parent (<1e-5), got maxAbsDiff=${maxAbsDiff}`,
    );
    // Strict O(1) streaming check: never holds more than 1 layer slab in RAM during forward or cloning!
    assert.equal(parent.telemetry.peakLoadedLayerSlabs, 1);
    assert.equal(child.telemetry.peakLoadedLayerSlabs, 1);
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
});

test("Shuffled Active-Slice Disk-Native RL optimizes 1 slice in RAM, shuffles all slabs, breaks twin symmetry, and raises target reward", () => {
  const workDir = mkdtempSync(join(tmpdir(), "kindera-disk-rl-"));
  try {
    const parent = initRandomDiskSlabModel(
      join(workDir, "parent"),
      {
        vocabSize: 16,
        contextLength: 12,
        dModel: 12,
        nHeads: 2,
        dHead: 6,
        dFfn: 24,
        nLayers: 2,
      },
      2026,
    );
    const child = hypercloneDiskSlabsAntithetic(parent, join(workDir, "child"), {
      doubleHeadsAndFfn: true,
      interleaveDepth: true, // 4 layers total + head = 5 shuffled slices
      antitheticEps: 0.16,
      seed: 4242,
    });

    const promptTokens = [2, 6, 11];
    const winningAction = [4, 9];
    const losingActionA = [1, 13];
    const losingActionB = [7, 3];
    const losingActionC = [14, 8];

    const logitsBefore = forwardStreamedDiskModel(child, [...promptTokens, winningAction[0]]);
    const pWin0Before = actionProbAtStep(logitsBefore, child.config.vocabSize, promptTokens.length - 1, winningAction[0]);
    const pWin1Before = actionProbAtStep(logitsBefore, child.config.vocabSize, promptTokens.length, winningAction[1]);
    const jointProbBefore = pWin0Before * pWin1Before;

    const trainer = new ShuffledSliceDiskRLTrainer(child, {
      lr: 1.2e-2,
      klBeta: 0.03,
      residenceEpisodes: 2,
      maxStepNormFraction: 0.12,
      includeHeadSlice: true,
      seed: 31415,
    });

    const expectedSliceCount = child.config.nLayers + 1; // 4 layers + head = 5 slices
    let lastKl = 0;
    for (let ep = 0; ep < expectedSliceCount * 2; ep++) {
      // At every instant, ONLY 1 active plastic slice and 0 frozen optimizer floats reside in RAM
      assert.equal(child.telemetry.activePlasticSlicesInRam, 1);
      assert.equal(child.telemetry.frozenOptimizerFloatsInRam, 0);

      const res = trainer.stepGRPOGroup({
        promptTokens,
        candidates: [
          { actionTokens: winningAction, reward: 1.0 },
          { actionTokens: losingActionA, reward: -0.5 },
          { actionTokens: losingActionB, reward: -0.5 },
          { actionTokens: losingActionC, reward: -0.5 },
        ],
      });
      lastKl = res.meanKl;
      assert.ok(Number.isFinite(res.meanKl) && res.meanKl >= -1e-6);
    }
    trainer.flushActiveSliceToDisk();

    // 1. Every single slab (all 4 layers + head) was visited by the Fisher-Yates shuffle deck
    const uniqueVisited = new Set(trainer.visitedSliceHistory);
    assert.equal(
      uniqueVisited.size,
      expectedSliceCount,
      `expected all ${expectedSliceCount} slabs visited by shuffle deck, got ${JSON.stringify([...uniqueVisited])}`,
    );

    // 2. Peak transiently loaded frozen slab during active-slice training is at most 1 (+1 active resident slice)
    assert.equal(child.telemetry.peakLoadedLayerSlabs, 1);

    // 3. Antithetic twin read gates (`W1_A` vs `W1_B`, initially identical at Step 0) diverged under pure RL!
    const w1TwinDiff = child.withLayer(0, (l0) => {
      const half = l0.W1.length / 2;
      let sq = 0;
      for (let i = 0; i < half; i++) {
        const d = l0.W1[i] - l0.W1[half + i];
        sq += d * d;
      }
      return Math.sqrt(sq);
    });
    assert.ok(w1TwinDiff > 1e-4, `expected Twin A & Twin B W1 gates to break symmetry under RL, got diff=${w1TwinDiff}`);

    // 4. Winning trajectory joint probability increased cleanly while frozen-parent KL stayed bounded
    const logitsAfter = forwardStreamedDiskModel(child, [...promptTokens, winningAction[0]]);
    const pWin0After = actionProbAtStep(logitsAfter, child.config.vocabSize, promptTokens.length - 1, winningAction[0]);
    const pWin1After = actionProbAtStep(logitsAfter, child.config.vocabSize, promptTokens.length, winningAction[1]);
    const jointProbAfter = pWin0After * pWin1After;

    assert.ok(
      jointProbAfter > jointProbBefore * 1.35,
      `expected winning trajectory probability to climb substantially (${jointProbBefore.toFixed(5)} -> ${jointProbAfter.toFixed(5)})`,
    );
    assert.ok(lastKl < 1.5, `expected frozen-parent KL anchor to remain bounded (<1.5 nats), got ${lastKl}`);
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
});

test("Sequential MLP Ripple schedule freezes attention bit-exact and ripples layer-by-layer through MLP slabs", () => {
  const workDir = mkdtempSync(join(tmpdir(), "kindera-mlp-ripple-"));
  try {
    const parent = initRandomDiskSlabModel(
      join(workDir, "parent"),
      {
        vocabSize: 14,
        contextLength: 10,
        dModel: 12,
        nHeads: 2,
        dHead: 6,
        dFfn: 24,
        nLayers: 3,
      },
      9001,
    );
    const child = hypercloneDiskSlabsAntithetic(parent, join(workDir, "child"), {
      doubleHeadsAndFfn: true,
      interleaveDepth: false, // 3 layers: layer_00, layer_01, layer_02
      antitheticEps: 0.15,
      seed: 101,
    });

    const wqBeforeL0 = child.withLayer(0, (l0) => new Float32Array(l0.Wq));
    const w1BeforeL0 = child.withLayer(0, (l0) => new Float32Array(l0.W1));

    const trainer = new ShuffledSliceDiskRLTrainer(child, {
      lr: 1.5e-2,
      klBeta: 0.02,
      residenceEpisodes: 1,
      schedule: "ripple",
      trainScope: "mlp_only",
      includeHeadSlice: false,
    });

    for (let ep = 0; ep < 3; ep++) {
      trainer.stepGRPOGroup({
        promptTokens: [1, 4, 8],
        candidates: [
          { actionTokens: [5, 2], reward: 1.0 },
          { actionTokens: [9, 11], reward: -1.0 },
        ],
      });
    }
    trainer.flushActiveSliceToDisk();

    // Verify clean sequential ripple wave: layer_00 -> layer_01 -> layer_02 -> wraps back to layer_00
    assert.deepEqual(trainer.visitedSliceHistory.slice(0, 4), [
      "layer_00",
      "layer_01",
      "layer_02",
      "layer_00",
    ]);

    // Verify attention Wq stayed 100% frozen bit-for-bit while MLP W1 adapted
    child.withLayer(0, (l0) => {
      for (let i = 0; i < wqBeforeL0.length; i++) {
        assert.equal(l0.Wq[i], wqBeforeL0[i], "expected attention Wq to remain bit-exact frozen in mlp_only mode");
      }
      let w1Moved = false;
      for (let i = 0; i < w1BeforeL0.length; i++) {
        if (Math.abs(l0.W1[i] - w1BeforeL0[i]) > 1e-6) {
          w1Moved = true;
          break;
        }
      }
      assert.ok(w1Moved, "expected MLP W1 to adapt during ripple unfreeze");
    });
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
});

test("Companion .sel.yaml sidecar drives Haar wavelet detail plasticity while preserving coarse parent mean bit-exact", async () => {
  const { loadSelSidecarFile, toHyperCloneOptions, toTrainerOptions } = await import("../src/sel-sidecar.js");
  const { fileURLToPath } = await import("node:url");
  const { dirname } = await import("node:path");
  const rootDir = join(dirname(fileURLToPath(import.meta.url)), "..");
  const sidecar = loadSelSidecarFile(join(rootDir, "files", "configs", "hyperclone_wavelet_rl.sel.yaml"));

  assert.equal(sidecar.hyperclone.basis, "haar_wavelet");
  assert.equal(sidecar.hyperclone.freezeCoarse, true);
  assert.equal(sidecar.plasticity.scope, "wavelet_detail");
  assert.equal(sidecar.plasticity.schedule, "ripple");

  const workDir = mkdtempSync(join(tmpdir(), "kindera-wavelet-sidecar-"));
  try {
    const parent = initRandomDiskSlabModel(
      join(workDir, "parent"),
      { vocabSize: 14, contextLength: 10, dModel: 12, nHeads: 2, dHead: 6, dFfn: 24, nLayers: 2 },
      3333,
    );
    const child = hypercloneDiskSlabsAntithetic(parent, join(workDir, "child"), toHyperCloneOptions(sidecar));
    const coarseW1Before = child.withLayer(0, (l0) => {
      const half = l0.W1.length >>> 1;
      const c = new Float32Array(half);
      for (let i = 0; i < half; i++) c[i] = 0.5 * (l0.W1[i] + l0.W1[half + i]);
      return c;
    });

    const trainer = new ShuffledSliceDiskRLTrainer(child, {
      ...toTrainerOptions(sidecar),
      lr: 1.5e-2,
      residenceEpisodes: 1,
      includeHeadSlice: false,
    });
    for (let ep = 0; ep < 4; ep++) {
      trainer.stepGRPOGroup({
        promptTokens: [2, 5, 7],
        candidates: [
          { actionTokens: [3, 9], reward: 1.0 },
          { actionTokens: [10, 4], reward: -1.0 },
        ],
      });
    }
    trainer.flushActiveSliceToDisk();

    // Coarse parent scaling band `0.5*(W_A + W_B)` stays locked while Haar wavelet detail `0.5*(W_A - W_B)` adapts!
    child.withLayer(0, (l0) => {
      const half = l0.W1.length >>> 1;
      let detailNorm = 0;
      for (let i = 0; i < half; i++) {
        const coarseNow = 0.5 * (l0.W1[i] + l0.W1[half + i]);
        const detailNow = 0.5 * (l0.W1[i] - l0.W1[half + i]);
        assert.ok(Math.abs(coarseNow - coarseW1Before[i]) < 1e-6, "expected Haar coarse mean to stay frozen");
        detailNorm += detailNow * detailNow;
      }
      assert.ok(Math.sqrt(detailNorm) > 1e-4, "expected Haar wavelet detail subspace to specialize");
    });
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
});


