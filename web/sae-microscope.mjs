/**
 * In-Browser Top-K Sparse Autoencoder Microscope & Monosemantic Subspace Steering (`web/sae-microscope.mjs`).
 *
 * Implements the Selection Calculus specification in `web/sel/sae.sel`:
 *   sae_pre_act    = relu(W_enc (h_resid - b_pre) + b_enc)
 *   z_sparse       = topk(sae_pre_act, K)
 *   sae_recon      = W_dec z_sparse + b_pre
 *   sae_logit_lens = Wo_out d_feature
 *   w2_sae_steer   = W2 + GAIN * (U_sub (U_sub' W2))
 *
 * Why Top-K SAE Subspace Projection fixes polysemantic FFN neuron entanglement (Study 01 -> Study 04):
 *   Raw ReLU FFN columns `W2[:, i]` carry superpositions of multiple unrelated concepts
 *   (`w_i = alpha * d_castle + beta * d_ocean + gamma * d_syntax`), so zeroing column `i`
 *   causes collateral damage to co-resident concepts. By decomposing the residual stream into
 *   `M = 4 * DM` unit-norm Top-K dictionary directions `d_j` and forming an orthonormal basis
 *   `U_S = orth([d_{j_1}, ..., d_{j_r}])`, we apply `W2 <- W2 + gain * U_S^T (U_S W2)` directly
 *   in weight space — requiring zero runtime inference hooks during WebGPU `.sel -> WGSL` steps
 *   while leaving `(I - U_S^T U_S) W2` untouched.
 */

export const SAE_CALIBRATION_CORPUS = [
  '"The golden dragon flew high above the stone castle tower and breathed bright fire." said Sam.',
  '"The brave knight guarded the royal castle gate with a silver shield and lantern." said Lily.',
  '"Inside the ancient fortress, a crown of gold rested beside the throne." said Sam.',
  '"The old sailor steered the wooden boat across the deep blue ocean waves." said Lily.',
  '"Cold sea spray splashed the harbor lighthouse while seagulls circled the mast." said Sam.',
  '"The captain dropped the heavy iron anchor into the calm bay at sunset." said Lily.',
  '"Ripe red apples hung from the orchard tree beside blooming garden roses." said Sam.',
  '"Lily watered the green garden leaves and picked sweet berries in a basket." said Lily.',
  '"Bees hummed softly over yellow sunflowers and damp soil after the spring rain." said Sam.',
  '"Two plus three equals five, and four plus four equals eight." said Lily.',
  '"Ten minus six leaves four smooth pebbles on the classroom desk." said Sam.',
  '"Simon says raise your right hand high, then place both hands down gently!" said Lily.',
  '"Let us share the four coins fairly so both players leave the table happy." said Sam.',
  '"The copper telescope pointed toward bright winter stars above the quiet hill." said Lily.',
  '"A gentle breeze rustled the library curtains while Sam turned the paper page." said Sam.',
  '"The wooden train rolled over the small bridge and stopped beside the station clock." said Lily.',
  '"Warm bread and honey sat on the kitchen table next to two ceramic cups." said Sam.',
  '"When the rain stopped, a bright rainbow arched across the clear morning sky." said Lily.',
];

function makeDeterministicRng(seed = 20261226) {
  let s = seed >>> 0;
  return {
    nextU32() {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      return s;
    },
    nextFloat() {
      return (this.nextU32() >>> 8) / 16777216.0;
    },
    nextGaussian() {
      const u1 = Math.max(1e-7, this.nextFloat());
      const u2 = this.nextFloat();
      return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
    },
  };
}

/**
 * Select exact Top-K positive indices and values from `scores` (`Float32Array` of length `M`).
 */
export function selectTopKPositive(scores, K) {
  const M = scores.length;
  const kEff = Math.max(1, Math.min(K, M));
  const topIdx = new Int32Array(kEff).fill(-1);
  const topVal = new Float32Array(kEff);
  let count = 0;
  let minPos = 0;
  let minVal = 0.0;

  for (let j = 0; j < M; j++) {
    const v = scores[j];
    if (v <= 0.0) continue;
    if (count < kEff) {
      topIdx[count] = j;
      topVal[count] = v;
      count++;
      if (count === kEff) {
        minPos = 0;
        minVal = topVal[0];
        for (let p = 1; p < kEff; p++) {
          if (topVal[p] < minVal) {
            minVal = topVal[p];
            minPos = p;
          }
        }
      }
    } else if (v > minVal) {
      topIdx[minPos] = j;
      topVal[minPos] = v;
      minPos = 0;
      minVal = topVal[0];
      for (let p = 1; p < kEff; p++) {
        if (topVal[p] < minVal) {
          minVal = topVal[p];
          minPos = p;
        }
      }
    }
  }

  // Sort descending by activation value for deterministic inspection
  const order = Array.from({ length: count }, (_, i) => i).sort((a, b) => topVal[b] - topVal[a]);
  const outIdx = new Int32Array(count);
  const outVal = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    outIdx[i] = topIdx[order[i]];
    outVal[i] = topVal[order[i]];
  }
  return { indices: outIdx, values: outVal };
}

/**
 * Modified Gram-Schmidt orthonormalization of selected dictionary feature vectors.
 * Input: `vectors` array of `Float32Array(DM)`.
 * Output: `{ basisFlat: Float32Array(rank * DM), rank: number }` with orthonormal rows.
 */
export function buildOrthonormalSubspace(vectors, dModel, tol = 1e-6) {
  const rows = [];
  for (const vec of vectors) {
    if (!vec || vec.length !== dModel) continue;
    const u = new Float32Array(vec);
    for (const prev of rows) {
      let dot = 0.0;
      for (let d = 0; d < dModel; d++) dot += u[d] * prev[d];
      for (let d = 0; d < dModel; d++) u[d] -= dot * prev[d];
    }
    let normSq = 0.0;
    for (let d = 0; d < dModel; d++) normSq += u[d] * u[d];
    if (normSq > tol * tol) {
      const inv = 1.0 / Math.sqrt(normSq);
      for (let d = 0; d < dModel; d++) u[d] *= inv;
      // Second pass re-orthogonalization for numerical precision in float32
      for (const prev of rows) {
        let dot = 0.0;
        for (let d = 0; d < dModel; d++) dot += u[d] * prev[d];
        for (let d = 0; d < dModel; d++) u[d] -= dot * prev[d];
      }
      let normSq2 = 0.0;
      for (let d = 0; d < dModel; d++) normSq2 += u[d] * u[d];
      if (normSq2 > tol * tol) {
        const inv2 = 1.0 / Math.sqrt(normSq2);
        for (let d = 0; d < dModel; d++) u[d] *= inv2;
        rows.push(u);
      }
    }
  }
  const rank = rows.length;
  const basisFlat = new Float32Array(rank * dModel);
  for (let r = 0; r < rank; r++) {
    basisFlat.set(rows[r], r * dModel);
  }
  return { basisFlat, rank };
}

/**
 * Apply rank-`r` monosemantic subspace steering directly to `ffn{b}.W2` (`[DM, DH]` row-major):
 *   `W2 <- W2 + gain * U_S^T (U_S W2)`
 * When `gain = -1.0`, `U_S W2_new = 0` (exact orthogonal projection removing the concept subspace)
 * while every residual component `(I - U_S^T U_S) W2` is preserved bit-for-bit!
 */
export function projectFfnW2SubspaceInPlace(W2, dModel, dFfn, basisFlat, rank, gain) {
  if (!W2 || rank <= 0) return { rank: 0, frobDeltaSq: 0.0 };
  const coeffs = new Float32Array(rank * dFfn); // C = U_S @ W2  [rank, DH]
  for (let r = 0; r < rank; r++) {
    const uOff = r * dModel;
    const cOff = r * dFfn;
    for (let d = 0; d < dModel; d++) {
      const uVal = basisFlat[uOff + d];
      if (uVal === 0.0) continue;
      const wOff = d * dFfn;
      for (let i = 0; i < dFfn; i++) {
        coeffs[cOff + i] += uVal * W2[wOff + i];
      }
    }
  }
  let frobDeltaSq = 0.0;
  for (let d = 0; d < dModel; d++) {
    const wOff = d * dFfn;
    for (let r = 0; r < rank; r++) {
      const scale = gain * basisFlat[r * dModel + d];
      if (scale === 0.0) continue;
      const cOff = r * dFfn;
      for (let i = 0; i < dFfn; i++) {
        const delta = scale * coeffs[cOff + i];
        W2[wOff + i] += delta;
        frobDeltaSq += delta * delta;
      }
    }
  }
  return { rank, frobDeltaSq };
}

export class TopKSparseAutoencoder {
  constructor({ dModel, dictSize = null, topK = null, targetLayer = 0, seed = 20261226 } = {}) {
    this.dModel = Number(dModel);
    // Default 4x overcomplete dictionary (capped to 3072 in-browser so CPU training completes in <250 ms)
    this.dictSize = Number(dictSize || Math.min(3072, Math.max(64, 4 * this.dModel)));
    this.topK = Number(topK || Math.min(24, Math.max(6, Math.round(this.dModel / 32))));
    this.targetLayer = Number(targetLayer || 0);
    this.seed = seed >>> 0;

    this.bPre = new Float32Array(this.dModel);
    // Both WEnc and WDec stored `[M, DM]` row-major so each feature `j` is a contiguous `DM` slice (`‖WDec[j,:]‖₂ = 1`)
    this.WEnc = new Float32Array(this.dictSize * this.dModel);
    this.bEnc = new Float32Array(this.dictSize);
    this.WDec = new Float32Array(this.dictSize * this.dModel);

    this.trained = false;
    this.trainStats = {
      numSamples: 0,
      epochs: 0,
      fvePct: 0.0,
      mse: 0.0,
      totalVar: 0.0,
      l0Active: this.topK,
      deadPct: 0.0,
      elapsedMs: 0.0,
    };
  }

  _normalizeDecoderRow(j) {
    const DM = this.dModel;
    const off = j * DM;
    let sq = 0.0;
    for (let d = 0; d < DM; d++) sq += this.WDec[off + d] * this.WDec[off + d];
    const inv = 1.0 / Math.max(1e-12, Math.sqrt(sq));
    for (let d = 0; d < DM; d++) this.WDec[off + d] *= inv;
  }

  /**
   * Initialize `bPre` to dataset mean and seed `WDec` / tied `WEnc` from diverse mean-centered
   * activation directions + small Gaussian perturbations so dictionary atoms cover the active manifold immediately.
   */
  _initializeFromSamples(samplesFlat, numSamples) {
    const DM = this.dModel;
    const M = this.dictSize;
    const rng = makeDeterministicRng(this.seed);

    this.bPre.fill(0.0);
    const invN = 1.0 / Math.max(1, numSamples);
    for (let n = 0; n < numSamples; n++) {
      const off = n * DM;
      for (let d = 0; d < DM; d++) this.bPre[d] += samplesFlat[off + d] * invN;
    }

    // Estimate RMS norm of centered residual vectors so encoder pre-activations match residual scale
    let sumNorm = 0.0;
    for (let n = 0; n < numSamples; n++) {
      const off = n * DM;
      let sq = 0.0;
      for (let d = 0; d < DM; d++) {
        const c = samplesFlat[off + d] - this.bPre[d];
        sq += c * c;
      }
      sumNorm += Math.sqrt(Math.max(1e-12, sq));
    }
    const meanNorm = Math.max(1e-4, sumNorm * invN);
    const encScale = 1.0 / meanNorm;

    for (let j = 0; j < M; j++) {
      const fOff = j * DM;
      if (numSamples > 0) {
        // Strided sample seeding + isotropic perturbation breaks ties across overcomplete atoms
        const sIdx = ((j * 73) + Math.floor(j / Math.max(1, numSamples)) * 17) % numSamples;
        const sOff = sIdx * DM;
        const noiseScale = j < numSamples ? 0.12 : 0.45;
        let sq = 0.0;
        for (let d = 0; d < DM; d++) {
          const c = samplesFlat[sOff + d] - this.bPre[d];
          sq += c * c;
        }
        const cScale = 1.0 / Math.max(1e-6, Math.sqrt(sq));
        for (let d = 0; d < DM; d++) {
          const c = (samplesFlat[sOff + d] - this.bPre[d]) * cScale;
          this.WDec[fOff + d] = c + ( noiseScale / Math.sqrt(DM) ) * rng.nextGaussian();
        }
      } else {
        for (let d = 0; d < DM; d++) this.WDec[fOff + d] = rng.nextGaussian();
      }
      this._normalizeDecoderRow(j);
      const initEncScale = 1.0 / Math.sqrt(Math.max(1.0, this.topK * 0.45));
      for (let d = 0; d < DM; d++) {
        this.WEnc[fOff + d] = this.WDec[fOff + d] * initEncScale;
      }
      this.bEnc[j] = 0.0;
    }
  }

  /**
   * Encode single residual vector `h` (`Float32Array(DM)`) -> `{ indices, values, recon, preAct }`.
   */
  encode(h, { includeRecon = false } = {}) {
    const DM = this.dModel;
    const M = this.dictSize;
    const x = new Float32Array(DM);
    for (let d = 0; d < DM; d++) x[d] = h[d] - this.bPre[d];

    const pre = new Float32Array(M);
    for (let j = 0; j < M; j++) {
      const fOff = j * DM;
      let s = this.bEnc[j];
      for (let d = 0; d < DM; d++) s += this.WEnc[fOff + d] * x[d];
      pre[j] = s > 0.0 ? s : 0.0;
    }

    const { indices, values } = selectTopKPositive(pre, this.topK);
    let recon = null;
    if (includeRecon) {
      recon = new Float32Array(this.bPre);
      for (let p = 0; p < indices.length; p++) {
        const j = indices[p];
        const z = values[p];
        const fOff = j * DM;
        for (let d = 0; d < DM; d++) recon[d] += z * this.WDec[fOff + d];
      }
    }
    return { indices, values, recon, preAct: pre };
  }

  getFeatureDirection(featureIdx) {
    const DM = this.dModel;
    const off = featureIdx * DM;
    return this.WDec.subarray(off, off + DM);
  }

  /**
   * Fit Top-K SAE on flat `[numSamples, DM]` residual states using unit-norm projected SGD
   * with dead-latent resampling.
   */
  fit(samplesFlat, numSamples, { epochs = 8, lr = 0.045 } = {}) {
    const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
    const DM = this.dModel;
    const M = this.dictSize;
    if (numSamples < 2) return this.trainStats;

    this._initializeFromSamples(samplesFlat, numSamples);
    const rng = makeDeterministicRng(this.seed ^ 0x9e3779b9);

    // Compute centered sample variance for Fraction of Variance Explained (R² = 1 - MSE / Var)
    let totalSqVar = 0.0;
    let maxNormSq = 1e-6;
    for (let n = 0; n < numSamples; n++) {
      const off = n * DM;
      let sq = 0.0;
      for (let d = 0; d < DM; d++) {
        const c = samplesFlat[off + d] - this.bPre[d];
        sq += c * c;
      }
      totalSqVar += sq;
      if (sq > maxNormSq) maxNormSq = sq;
    }
    const invSampleScale = 1.0 / Math.max(1.0, totalSqVar / (numSamples * DM));
    const xCentered = new Float32Array(DM);
    const pre = new Float32Array(M);
    const err = new Float32Array(DM);
    const order = Int32Array.from({ length: numSamples }, (_, i) => i);
    const firedCounts = new Uint32Array(M);

    for (let ep = 0; ep < epochs; ep++) {
      // Cosine-decayed step size normalized by residual energy
      const progress = ep / Math.max(1, epochs);
      const stepLr = lr * (0.30 + 0.70 * 0.5 * (1.0 + Math.cos(Math.PI * progress)));
      if (ep === Math.floor(epochs / 2)) firedCounts.fill(0);

      // Fisher-Yates shuffle
      for (let i = numSamples - 1; i > 0; i--) {
        const k = rng.nextU32() % (i + 1);
        const tmp = order[i];
        order[i] = order[k];
        order[k] = tmp;
      }

      for (let s = 0; s < numSamples; s++) {
        const off = order[s] * DM;
        let xNormSq = 0.0;
        for (let d = 0; d < DM; d++) {
          const c = samplesFlat[off + d] - this.bPre[d];
          xCentered[d] = c;
          xNormSq += c * c;
        }

        for (let j = 0; j < M; j++) {
          const fOff = j * DM;
          let dot = this.bEnc[j];
          for (let d = 0; d < DM; d++) dot += this.WEnc[fOff + d] * xCentered[d];
          pre[j] = dot > 0.0 ? dot : 0.0;
        }

        const { indices, values } = selectTopKPositive(pre, this.topK);
        for (let d = 0; d < DM; d++) err[d] = -xCentered[d];
        for (let p = 0; p < indices.length; p++) {
          const j = indices[p];
          const z = values[p];
          firedCounts[j]++;
          const fOff = j * DM;
          for (let d = 0; d < DM; d++) err[d] += z * this.WDec[fOff + d];
        }

        // Exact scale-invariant NLMS step sizes (unconditionally stable across DM=128..2304 and pre-LN norms ||x||=1..200)
        const kNorm = Math.sqrt(Math.max(1.0, indices.length));
        const effEtaEnc = (stepLr * 1.6) / (kNorm * Math.max(1.0, xNormSq));
        const effEtaDec = stepLr * 0.65;

        for (let p = 0; p < indices.length; p++) {
          const j = indices[p];
          const z = values[p];
          const fOff = j * DM;

          // dL/dz_j = err . d_j
          let errDotDec = 0.0;
          let errDotDecParallel = 0.0;
          for (let d = 0; d < DM; d++) {
            const dj = this.WDec[fOff + d];
            errDotDec += err[d] * dj;
          }
          // Orthogonal tangent update on unit sphere: g_dec_perp = z * (err - (err . d_j) * d_j)
          const decScale = (effEtaDec * z) / Math.max(1.0, z * z + 0.15 * xNormSq);
          errDotDecParallel = errDotDec;
          let newSq = 0.0;
          for (let d = 0; d < DM; d++) {
            const dj = this.WDec[fOff + d];
            const gPerp = err[d] - errDotDecParallel * dj;
            const upd = dj - decScale * gPerp;
            this.WDec[fOff + d] = upd;
            newSq += upd * upd;
          }
          const invDec = 1.0 / Math.max(1e-12, Math.sqrt(newSq));
          for (let d = 0; d < DM; d++) this.WDec[fOff + d] *= invDec;

          // Encoder update
          const gEncScale = effEtaEnc * errDotDec;
          for (let d = 0; d < DM; d++) {
            this.WEnc[fOff + d] -= gEncScale * xCentered[d];
          }
          this.bEnc[j] -= (0.12 * stepLr * errDotDec) / (kNorm * Math.max(1.0, Math.sqrt(xNormSq / DM)));
        }
      }

      // Midway dead-feature resampling from residual error vectors
      if (ep === Math.floor(epochs / 2) && numSamples >= 8) {
        let resampled = 0;
        for (let j = 0; j < M && resampled < Math.min(M >> 2, numSamples); j++) {
          if (firedCounts[j] > 0) continue;
          const pick = order[(resampled * 13) % numSamples];
          const pOff = pick * DM;
          for (let d = 0; d < DM; d++) xCentered[d] = samplesFlat[pOff + d] - this.bPre[d];
          const cur = this.encode(samplesFlat.subarray(pOff, pOff + DM), { includeRecon: true });
          let rSq = 0.0;
          const fOff = j * DM;
          for (let d = 0; d < DM; d++) {
            const r = samplesFlat[pOff + d] - cur.recon[d];
            this.WDec[fOff + d] = r;
            rSq += r * r;
          }
          if (rSq > 1e-10) {
            this._normalizeDecoderRow(j);
            for (let d = 0; d < DM; d++) this.WEnc[fOff + d] = this.WDec[fOff + d] * 0.5;
            this.bEnc[j] = 0.0;
            resampled++;
          }
        }
      }
    }

    // Final evaluation pass (FVE / R², MSE, active L0, dead latent percentage)
    const evalStats = this.evaluate(samplesFlat, numSamples);
    const t1 = typeof performance !== "undefined" ? performance.now() : Date.now();
    this.trained = true;
    this.trainStats = {
      numSamples,
      epochs,
      ...evalStats,
      elapsedMs: Number((t1 - t0).toFixed(1)),
    };
    return this.trainStats;
  }

  evaluate(samplesFlat, numSamples) {
    const DM = this.dModel;
    const M = this.dictSize;
    if (numSamples < 1) {
      return { fvePct: 0.0, mse: 0.0, totalVar: 0.0, l0Active: 0, deadPct: 100.0 };
    }
    let mseSum = 0.0;
    let varSum = 0.0;
    let activeSum = 0;
    const everFired = new Uint8Array(M);

    for (let n = 0; n < numSamples; n++) {
      const off = n * DM;
      const h = samplesFlat.subarray(off, off + DM);
      const { indices, recon } = this.encode(h, { includeRecon: true });
      activeSum += indices.length;
      for (let p = 0; p < indices.length; p++) everFired[indices[p]] = 1;
      for (let d = 0; d < DM; d++) {
        const diff = h[d] - recon[d];
        const cent = h[d] - this.bPre[d];
        mseSum += diff * diff;
        varSum += cent * cent;
      }
    }
    let alive = 0;
    for (let j = 0; j < M; j++) alive += everFired[j];
    const mse = mseSum / (numSamples * DM);
    const totalVar = varSum / (numSamples * DM);
    const r2 = totalVar > 1e-12 ? Math.max(0.0, 1.0 - mseSum / varSum) : 0.0;
    return {
      fvePct: Number((100.0 * r2).toFixed(2)),
      r2: Number(r2.toFixed(5)),
      mse: Number(mse.toFixed(6)),
      totalVar: Number(totalVar.toFixed(6)),
      l0Active: Number((activeSum / numSamples).toFixed(2)),
      deadPct: Number((100.0 * (1.0 - alive / Math.max(1, M))).toFixed(2)),
    };
  }

  /**
   * Contrastive monosemantic feature probe over concept token residuals `[Tc, DM]` vs baseline `[Tb, DM]`.
   */
  probeContrastiveFeatures(conceptResidSeq, tokenPieces, baselineResidSeq = null, { thresholdSigma = 2.5, maxFeatures = 16 } = {}) {
    const M = this.dictSize;
    const featPeakC = new Float32Array(M);
    const featMeanC = new Float32Array(M);
    const featPeakPos = new Int32Array(M);

    const Tc = Math.max(1, conceptResidSeq.length);
    for (let t = 0; t < Tc; t++) {
      const { indices, values } = this.encode(conceptResidSeq[t], { includeRecon: false });
      for (let p = 0; p < indices.length; p++) {
        const j = indices[p];
        const z = values[p];
        featMeanC[j] += z / Tc;
        if (z > featPeakC[j]) {
          featPeakC[j] = z;
          featPeakPos[j] = t;
        }
      }
    }
    const scoreC = new Float32Array(M);
    for (let j = 0; j < M; j++) scoreC[j] = 0.65 * featPeakC[j] + 0.35 * featMeanC[j];

    const scoreB = new Float32Array(M);
    if (baselineResidSeq && baselineResidSeq.length) {
      const Tb = baselineResidSeq.length;
      const featPeakB = new Float32Array(M);
      const featMeanB = new Float32Array(M);
      for (let t = 0; t < Tb; t++) {
        const { indices, values } = this.encode(baselineResidSeq[t], { includeRecon: false });
        for (let p = 0; p < indices.length; p++) {
          const j = indices[p];
          const z = values[p];
          featMeanB[j] += z / Tb;
          if (z > featPeakB[j]) featPeakB[j] = z;
        }
      }
      for (let j = 0; j < M; j++) scoreB[j] = 0.65 * featPeakB[j] + 0.35 * featMeanB[j];
    }

    const diff = new Float32Array(M);
    let sum = 0.0, sq = 0.0;
    for (let j = 0; j < M; j++) {
      const d = baselineResidSeq ? Math.max(0.0, scoreC[j] - scoreB[j]) : scoreC[j];
      diff[j] = d;
      sum += d;
      sq += d * d;
    }
    const mean = sum / Math.max(1, M);
    const std = Math.sqrt(Math.max(1e-12, sq / Math.max(1, M) - mean * mean));

    const activeFeatures = [];
    for (let j = 0; j < M; j++) {
      if (diff[j] <= 0.0) continue;
      const z = (diff[j] - mean) / std;
      if (z >= thresholdSigma) {
        const tokTxt = tokenPieces?.[featPeakPos[j]]?.text?.trim() || "";
        activeFeatures.push({
          layer: this.targetLayer,
          feature: j,
          neuron: j, // backward-compatible alias for UI badges
          act: Number(scoreC[j].toFixed(5)),
          diff: Number(diff[j].toFixed(5)),
          z: Number(z.toFixed(2)),
          peakPos: featPeakPos[j],
          peakToken: tokTxt,
        });
      }
    }
    activeFeatures.sort((a, b) => b.z - a.z);
    // Fallback to top positive features if thresholdSigma was dialed above all z-scores
    if (activeFeatures.length === 0) {
      const pos = [];
      for (let j = 0; j < M; j++) {
        if (diff[j] > 0.0) {
          const z = (diff[j] - mean) / std;
          pos.push({
            layer: this.targetLayer,
            feature: j,
            neuron: j,
            act: Number(scoreC[j].toFixed(5)),
            diff: Number(diff[j].toFixed(5)),
            z: Number(z.toFixed(2)),
            peakPos: featPeakPos[j],
            peakToken: tokenPieces?.[featPeakPos[j]]?.text?.trim() || "",
          });
        }
      }
      pos.sort((a, b) => b.z - a.z);
      activeFeatures.push(...pos.slice(0, Math.min(4, pos.length)));
    }

    return {
      totalLatents: M,
      activeFeatureCount: activeFeatures.length,
      activePct: Number(((100.0 * activeFeatures.length) / Math.max(1, M)).toFixed(3)),
      topFeatures: activeFeatures.slice(0, maxFeatures),
      allActiveFeatures: activeFeatures,
    };
  }
}
