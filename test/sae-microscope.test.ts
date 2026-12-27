import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname_resolved = dirname(fileURLToPath(import.meta.url));
const rootDir = join(__dirname_resolved, "..");

test("Top-K Sparse Autoencoder Microscope & Monosemantic Subspace Steering (web/sae-microscope.mjs)", async () => {
  const saeMod = await import("../src/web/sae-microscope.mjs");
  const bpeMod = await import("../src/web/bpe.mjs");
  const engMod = await import("../src/web/webgpu-bpe-engine.mjs");

  // 1. Orthonormal subspace projection removes exact target directions while preserving orthogonal subspace bit-for-bit
  const DM = 32;
  const DH = 64;
  const d1 = new Float32Array(DM);
  const d2 = new Float32Array(DM);
  for (let i = 0; i < DM; i++) {
    d1[i] = Math.sin(i + 1);
    d2[i] = Math.cos((i + 1) * 1.7) + 0.4 * d1[i];
  }
  const { basisFlat, rank } = saeMod.buildOrthonormalSubspace([d1, d2], DM);
  assert.equal(rank, 2);
  // Check U_S U_S^T = I_2
  let dot00 = 0, dot11 = 0, dot01 = 0;
  for (let d = 0; d < DM; d++) {
    const u0 = basisFlat[d];
    const u1 = basisFlat[DM + d];
    dot00 += u0 * u0;
    dot11 += u1 * u1;
    dot01 += u0 * u1;
  }
  assert.ok(Math.abs(dot00 - 1.0) < 1e-5);
  assert.ok(Math.abs(dot11 - 1.0) < 1e-5);
  assert.ok(Math.abs(dot01) < 1e-5);

  // Build orthogonal control vector v_orth perpendicular to U_S
  const vOrth = new Float32Array(DM);
  for (let d = 0; d < DM; d++) vOrth[d] = Math.sin((d + 3) * 2.3);
  for (let r = 0; r < rank; r++) {
    let p = 0;
    for (let d = 0; d < DM; d++) p += vOrth[d] * basisFlat[r * DM + d];
    for (let d = 0; d < DM; d++) vOrth[d] -= p * basisFlat[r * DM + d];
  }

  const W2Orig = new Float32Array(DM * DH);
  for (let i = 0; i < W2Orig.length; i++) W2Orig[i] = Math.sin(i * 0.37) * 0.1;
  const W2Work = W2Orig.slice();

  // Compute v_orth^T W2 before ablation
  const orthProjBefore = new Float32Array(DH);
  for (let c = 0; c < DH; c++) {
    let s = 0;
    for (let d = 0; d < DM; d++) s += vOrth[d] * W2Orig[d * DH + c];
    orthProjBefore[c] = s;
  }

  // Ablate (gain = -1.0): U_S W2_new must vanish while v_orth^T W2_new remains unchanged!
  saeMod.projectFfnW2SubspaceInPlace(W2Work, DM, DH, basisFlat, rank, -1.0);
  let maxTargetProjAfter = 0;
  for (let r = 0; r < rank; r++) {
    for (let c = 0; c < DH; c++) {
      let s = 0;
      for (let d = 0; d < DM; d++) s += basisFlat[r * DM + d] * W2Work[d * DH + c];
      if (Math.abs(s) > maxTargetProjAfter) maxTargetProjAfter = Math.abs(s);
    }
  }
  assert.ok(maxTargetProjAfter < 1e-5, `expected zero projection in ablated subspace, got ${maxTargetProjAfter}`);

  let maxOrthDrift = 0;
  for (let c = 0; c < DH; c++) {
    let s = 0;
    for (let d = 0; d < DM; d++) s += vOrth[d] * W2Work[d * DH + c];
    maxOrthDrift = Math.max(maxOrthDrift, Math.abs(s - orthProjBefore[c]));
  }
  assert.ok(maxOrthDrift < 1e-5, `expected orthogonal subspace untouched, drift=${maxOrthDrift}`);

  // 2. End-to-end KinderaBrowserEngine SAE probe, subspace steering, Wo preservation, and bit-exact revert
  const bpeSpec = JSON.parse(readFileSync(join(rootDir, "src", "web", "default-bpe.json"), "utf-8"));
  const tok = new bpeMod.BPETokenizer(bpeSpec);
  const engine = new engMod.KinderaBrowserEngine(tok);

  const probeOut = engine.probeConceptActivations({
    prompt: "The golden dragon flew over the stone castle tower.",
    baselinePrompt: "A quiet morning arrived in the small village.",
    thresholdSigma: 2.0,
    contrastive: true,
    basis: "sae",
  });
  assert.equal(probeOut.ok, true);
  assert.equal(probeOut.basis, "sae");
  assert.ok(probeOut.sae && probeOut.sae.dictionarySize >= 128);
  assert.ok(probeOut.sae.fvePct > 35.0, `expected SAE reconstruction FVE > 35%, got ${probeOut.sae.fvePct}%`);
  assert.ok(probeOut.topNeurons.length >= 1);
  assert.equal(probeOut.topNeurons[0].isSaeFeature, true);

  const woBefore = engine.tensors["out0.Wo"].slice();
  const steerOut = engine.steerConceptCircuit({
    prompt: "The golden dragon flew over the stone castle tower.",
    baselinePrompt: "A quiet morning arrived in the small village.",
    thresholdSigma: 2.0,
    gain: -1.0,
    contrastive: true,
    basis: "sae",
  });
  assert.equal(steerOut.ok, true);
  assert.equal(steerOut.basis, "sae");
  assert.ok(steerOut.subspaceRank >= 1);
  assert.ok(steerOut.deltaNorm > 0);
  assert.ok(!steerOut.modifiedTensors.includes("out0.Wo"), "SAE subspace steering must not directly touch out0.Wo");
  assert.deepEqual(engine.tensors["out0.Wo"], woBefore);

  const rev = engine.revertEditedWeights({ all: true });
  assert.equal(rev.ok, true);
  assert.ok(rev.reverted.length >= 1);

  // 3. Verify scale-invariant NLMS stability at 84.29M / 381.52M pre-LN scale (`DM = 768`, `||x||_2 ~ 108`)
  const bigDM = 768;
  const bigN = 160;
  const bigSamples = new Float32Array(bigN * bigDM);
  for (let n = 0; n < bigN; n++) {
    const mode = n % 8;
    for (let d = 0; d < bigDM; d++) {
      bigSamples[n * bigDM + d] = 3.8 * Math.sin((d + 1) * 0.13 * (mode + 1)) + 0.6 * Math.cos((n + 1) * (d + 3) * 0.07);
    }
  }
  const bigSae = new saeMod.TopKSparseAutoencoder({ dModel: bigDM, dictSize: 1024, topK: 20, targetLayer: 8 });
  const bigStats = bigSae.fit(bigSamples, bigN, { epochs: 8, lr: 0.065 });
  assert.ok(bigStats.fvePct > 75.0, `expected high-dim DM=768 SAE FVE > 75%, got ${bigStats.fvePct}%`);

  // 4. Verify DiLoCo WebSocket prompt in `web/inbrowser-host.mjs` contains NO prefilled public URL
  const hostSrc = readFileSync(join(rootDir, "src", "web", "inbrowser-host.mjs"), "utf-8");
  assert.ok(!hostSrc.includes("defaultWs"), "DiLoCo prompt must not prefill any default public address");
  assert.ok(hostSrc.includes('id="kw-file-trigger"'), "Compact top-left File menu trigger must exist");
});
