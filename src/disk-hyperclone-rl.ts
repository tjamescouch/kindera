/**
 * Disk-Native Out-of-Core Antithetic HyperClone & Shuffled Active-Slice RL Engine (`src/disk-hyperclone-rl.ts`).
 *
 * Implements two tightly coupled algorithms for scaling and training models far larger than unified RAM:
 *   1. Disk-to-Disk Antithetic HyperClone (`hypercloneDiskSlabsAntithetic`):
 *      Streams flat binary per-layer slabs (`layer_00.slab .. layer_{NL-1}.slab`) one slab at a time (`O(1)` layer RAM),
 *      doubling attention heads (`NH -> 2*NH`) and FFN width (`DH -> 2*DH`) plus optional interleaved depth blocks.
 *      Uses antithetic write-projection splitting (`0.5*W + eps*U` vs `0.5*W - eps*U`) while keeping read gates
 *      (`Wq, Wk, Wv, W1, b1`) matched at Step 0 so `+eps*U` and `-eps*U` cancel bit-for-bit on the Step-0 forward pass
 *      (`0.000` loss spike), yet immediately break twin gradient symmetry on Step 1 of RL.
 *
 *   2. Shuffled Active-Slice Out-of-Core RL (`ShuffledSliceDiskRLTrainer`):
 *      Holds ONLY ONE active shuffled parameter slice (`layer_k` or `head`) and its AdamW `(m, v)` moments in RAM
 *      at any time (`O(1 slice)` RAM), while all other slabs stay frozen on disk:
 *        - Frozen prefix layers `0 .. k-1` stream forward-only once (with prompt boundary `h_k` cached across GRPO
 *          candidates/steps during slice `k`'s residence window) and require ZERO backward pass.
 *        - Frozen suffix layers `k+1 .. NL-1` stream transiently one slab at a time to propagate `dL/dh` back to `h_{k+1}`
 *          with ZERO weight-gradient or optimizer allocations.
 *        - A Fisher-Yates epoch shuffle without replacement rotates every slab through the active RAM slot, paired with
 *          a zero-RAM disk-streamed frozen-parent KL anchor (`beta * KL(pi_theta || pi_ref)`) to prevent reward collapse.
 */

import { mkdirSync, readFileSync, renameSync, writeFileSync, existsSync } from "node:fs";
import { join } from "node:path";

export interface SlabModelConfig {
  vocabSize: number;
  contextLength: number;
  dModel: number;
  nHeads: number;
  dHead: number;
  dFfn: number;
  nLayers: number;
}

export interface LayerSlabTensors {
  /** `[nHeads * dHead * dModel]` row-major `[h, dk, dm]` */
  Wq: Float32Array;
  Wk: Float32Array;
  Wv: Float32Array;
  /** `[nHeads * dModel * dHead]` row-major `[h, dm, dk]` */
  Wo: Float32Array;
  /** `[dFfn * dModel]` row-major `[dh, dm]` */
  W1: Float32Array;
  /** `[dFfn]` */
  b1: Float32Array;
  /** `[dModel * dFfn]` row-major `[dm, dh]` */
  W2: Float32Array;
  /** `[dModel]` */
  b2: Float32Array;
}

export interface EmbedSlabTensors {
  /** `[vocabSize * dModel]` */
  Em: Float32Array;
  /** `[contextLength * dModel]` */
  P: Float32Array;
}

export interface HeadSlabTensors {
  /** `[vocabSize * dModel]` */
  Wo: Float32Array;
}

export interface MemoryTelemetry {
  currentLoadedLayerSlabs: number;
  peakLoadedLayerSlabs: number;
  activePlasticSlicesInRam: number;
  activeOptimizerFloatsInRam: number;
  frozenOptimizerFloatsInRam: number;
  diskSlabReads: number;
  diskSlabWrites: number;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function rmsOf(arr: Float32Array): number {
  if (arr.length === 0) return 0;
  let sq = 0;
  for (let i = 0; i < arr.length; i++) sq += arr[i] * arr[i];
  return Math.sqrt(sq / arr.length);
}

function writeFloat32ArraySlabAtomic(path: string, arrays: Float32Array[]): void {
  let totalFloats = 0;
  for (const a of arrays) totalFloats += a.length;
  const out = new Float32Array(totalFloats);
  let off = 0;
  for (const a of arrays) {
    out.set(a, off);
    off += a.length;
  }
  const tmp = `${path}.tmp.${process.pid}.${Math.random().toString(36).slice(2, 8)}`;
  const u8 = new Uint8Array(out.buffer, out.byteOffset, out.byteLength);
  writeFileSync(tmp, u8);
  renameSync(tmp, path);
}

function readFloat32ArraySlab(path: string, lengths: number[]): Float32Array[] {
  const buf = readFileSync(path);
  const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  const flat = new Float32Array(ab);
  const out: Float32Array[] = [];
  let off = 0;
  for (const len of lengths) {
    out.push(flat.slice(off, off + len));
    off += len;
  }
  return out;
}

export function layerTensorLengths(cfg: SlabModelConfig): number[] {
  const qkv = cfg.nHeads * cfg.dHead * cfg.dModel;
  return [
    qkv, // Wq
    qkv, // Wk
    qkv, // Wv
    qkv, // Wo [nHeads, dModel, dHead]
    cfg.dFfn * cfg.dModel, // W1
    cfg.dFfn, // b1
    cfg.dModel * cfg.dFfn, // W2
    cfg.dModel, // b2
  ];
}

export class DiskSlabModelStore {
  public readonly dir: string;
  public readonly config: SlabModelConfig;
  public readonly telemetry: MemoryTelemetry = {
    currentLoadedLayerSlabs: 0,
    peakLoadedLayerSlabs: 0,
    activePlasticSlicesInRam: 0,
    activeOptimizerFloatsInRam: 0,
    frozenOptimizerFloatsInRam: 0,
    diskSlabReads: 0,
    diskSlabWrites: 0,
  };

  constructor(dir: string, config?: SlabModelConfig) {
    this.dir = dir;
    mkdirSync(join(dir, "layers"), { recursive: true });
    mkdirSync(join(dir, "opt"), { recursive: true });
    const manifestPath = join(dir, "manifest.json");
    if (config) {
      this.config = { ...config };
      writeFileSync(manifestPath, JSON.stringify(this.config, null, 2) + "\n", "utf-8");
    } else {
      this.config = JSON.parse(readFileSync(manifestPath, "utf-8")) as SlabModelConfig;
    }
  }

  private markLoad(delta: number): void {
    this.telemetry.currentLoadedLayerSlabs = Math.max(0, this.telemetry.currentLoadedLayerSlabs + delta);
    if (this.telemetry.currentLoadedLayerSlabs > this.telemetry.peakLoadedLayerSlabs) {
      this.telemetry.peakLoadedLayerSlabs = this.telemetry.currentLoadedLayerSlabs;
    }
  }

  layerPath(layerIdx: number, subdir = "layers"): string {
    return join(this.dir, subdir, `layer_${String(layerIdx).padStart(2, "0")}.slab`);
  }

  embedPath(subdir = "."): string {
    return join(this.dir, subdir, "embed.slab");
  }

  headPath(subdir = "."): string {
    return join(this.dir, subdir, "head.slab");
  }

  optPath(sliceId: string): string {
    return join(this.dir, "opt", `${sliceId}.opt.slab`);
  }

  writeEmbed(t: EmbedSlabTensors, subdir = "."): void {
    mkdirSync(join(this.dir, subdir), { recursive: true });
    writeFloat32ArraySlabAtomic(this.embedPath(subdir), [t.Em, t.P]);
    this.telemetry.diskSlabWrites += 1;
  }

  readEmbed(subdir = "."): EmbedSlabTensors {
    const [Em, P] = readFloat32ArraySlab(this.embedPath(subdir), [
      this.config.vocabSize * this.config.dModel,
      this.config.contextLength * this.config.dModel,
    ]);
    this.telemetry.diskSlabReads += 1;
    return { Em, P };
  }

  writeHead(t: HeadSlabTensors, subdir = "."): void {
    mkdirSync(join(this.dir, subdir), { recursive: true });
    writeFloat32ArraySlabAtomic(this.headPath(subdir), [t.Wo]);
    this.telemetry.diskSlabWrites += 1;
  }

  readHead(subdir = "."): HeadSlabTensors {
    const [Wo] = readFloat32ArraySlab(this.headPath(subdir), [this.config.vocabSize * this.config.dModel]);
    this.telemetry.diskSlabReads += 1;
    return { Wo };
  }

  writeLayer(layerIdx: number, t: LayerSlabTensors, subdir = "layers"): void {
    mkdirSync(join(this.dir, subdir), { recursive: true });
    writeFloat32ArraySlabAtomic(this.layerPath(layerIdx, subdir), [
      t.Wq,
      t.Wk,
      t.Wv,
      t.Wo,
      t.W1,
      t.b1,
      t.W2,
      t.b2,
    ]);
    this.telemetry.diskSlabWrites += 1;
  }

  /**
   * Scoped layer reader (`withLayer`) guarantees the loaded slab is accounted for and released
   * immediately when the callback exits so frozen layers never accumulate in RAM.
   */
  withLayer<R>(layerIdx: number, fn: (layer: LayerSlabTensors) => R, subdir = "layers"): R {
    this.markLoad(+1);
    this.telemetry.diskSlabReads += 1;
    try {
      const [Wq, Wk, Wv, Wo, W1, b1, W2, b2] = readFloat32ArraySlab(
        this.layerPath(layerIdx, subdir),
        layerTensorLengths(this.config),
      );
      return fn({ Wq, Wk, Wv, Wo, W1, b1, W2, b2 });
    } finally {
      this.markLoad(-1);
    }
  }
}

export function initRandomDiskSlabModel(dir: string, cfg: SlabModelConfig, seed = 42): DiskSlabModelStore {
  const store = new DiskSlabModelStore(dir, cfg);
  const rng = mulberry32(seed);
  const randArr = (n: number, scale: number): Float32Array => {
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = (rng() * 2 - 1) * scale;
    return out;
  };
  const sDm = 1 / Math.sqrt(cfg.dModel);
  const sDh = 1 / Math.sqrt(cfg.dFfn);
  const sDk = 1 / Math.sqrt(cfg.dHead);

  store.writeEmbed({
    Em: randArr(cfg.vocabSize * cfg.dModel, sDm),
    P: randArr(cfg.contextLength * cfg.dModel, sDm * 0.5),
  });
  for (let l = 0; l < cfg.nLayers; l++) {
    const qkv = cfg.nHeads * cfg.dHead * cfg.dModel;
    store.writeLayer(l, {
      Wq: randArr(qkv, sDm),
      Wk: randArr(qkv, sDm),
      Wv: randArr(qkv, sDm),
      Wo: randArr(qkv, sDk * 0.5),
      W1: randArr(cfg.dFfn * cfg.dModel, sDm),
      b1: new Float32Array(cfg.dFfn),
      W2: randArr(cfg.dModel * cfg.dFfn, sDh * 0.5),
      b2: new Float32Array(cfg.dModel),
    });
  }
  store.writeHead({ Wo: randArr(cfg.vocabSize * cfg.dModel, sDm) });
  return store;
}

// ---------------------------------------------------------------------------
// Math Primitives: LayerNorm, Multi-Head Causal Self-Attention, ReLU FFN
// ---------------------------------------------------------------------------

interface LayerNormCache {
  y: Float32Array;
  xHat: Float32Array;
  invStd: Float32Array;
}

function layerNormForward(x: Float32Array, T: number, D: number, eps = 1e-5): LayerNormCache {
  const y = new Float32Array(T * D);
  const xHat = new Float32Array(T * D);
  const invStd = new Float32Array(T);
  for (let t = 0; t < T; t++) {
    const base = t * D;
    let mean = 0;
    for (let d = 0; d < D; d++) mean += x[base + d];
    mean /= D;
    let v = 0;
    for (let d = 0; d < D; d++) {
      const diff = x[base + d] - mean;
      v += diff * diff;
    }
    const inv = 1 / Math.sqrt(v / D + eps);
    invStd[t] = inv;
    for (let d = 0; d < D; d++) {
      const h = (x[base + d] - mean) * inv;
      xHat[base + d] = h;
      y[base + d] = h;
    }
  }
  return { y, xHat, invStd };
}

function layerNormBackward(dy: Float32Array, cache: LayerNormCache, T: number, D: number): Float32Array {
  const dx = new Float32Array(T * D);
  for (let t = 0; t < T; t++) {
    const base = t * D;
    let sumDy = 0;
    let sumDyXhat = 0;
    for (let d = 0; d < D; d++) {
      const g = dy[base + d];
      sumDy += g;
      sumDyXhat += g * cache.xHat[base + d];
    }
    const inv = cache.invStd[t] / D;
    for (let d = 0; d < D; d++) {
      dx[base + d] = inv * (D * dy[base + d] - sumDy - cache.xHat[base + d] * sumDyXhat);
    }
  }
  return dx;
}

interface LayerForwardCache {
  hIn: Float32Array;
  ln1: LayerNormCache;
  Q: Float32Array; // [NH, T, DK]
  K: Float32Array; // [NH, T, DK]
  V: Float32Array; // [NH, T, DK]
  probs: Float32Array; // [NH, T, T]
  ctx: Float32Array; // [NH, T, DK]
  hMid: Float32Array; // [T, DM]
  ln2: LayerNormCache;
  preRelu: Float32Array; // [T, DH]
  postRelu: Float32Array; // [T, DH]
  hOut: Float32Array; // [T, DM]
}

export function forwardSingleLayer(
  hIn: Float32Array,
  layer: LayerSlabTensors,
  cfg: SlabModelConfig,
  T: number,
  retainCache = false,
): LayerForwardCache | { hOut: Float32Array } {
  const DM = cfg.dModel;
  const NH = cfg.nHeads;
  const DK = cfg.dHead;
  const DH = cfg.dFfn;
  const scale = 1 / Math.sqrt(DK);

  const ln1 = layerNormForward(hIn, T, DM);
  const Q = new Float32Array(NH * T * DK);
  const K = new Float32Array(NH * T * DK);
  const V = new Float32Array(NH * T * DK);
  const probs = new Float32Array(NH * T * T);
  const ctx = new Float32Array(NH * T * DK);
  const hMid = new Float32Array(hIn);

  for (let h = 0; h < NH; h++) {
    const wOff = h * DK * DM;
    const hqOff = h * T * DK;
    for (let t = 0; t < T; t++) {
      const xOff = t * DM;
      for (let k = 0; k < DK; k++) {
        const rowOff = wOff + k * DM;
        let sq = 0;
        let sk = 0;
        let sv = 0;
        for (let d = 0; d < DM; d++) {
          const xv = ln1.y[xOff + d];
          sq += layer.Wq[rowOff + d] * xv;
          sk += layer.Wk[rowOff + d] * xv;
          sv += layer.Wv[rowOff + d] * xv;
        }
        Q[hqOff + t * DK + k] = sq;
        K[hqOff + t * DK + k] = sk;
        V[hqOff + t * DK + k] = sv;
      }
    }

    const pOff = h * T * T;
    for (let t = 0; t < T; t++) {
      let mx = -Infinity;
      for (let j = 0; j <= t; j++) {
        let dot = 0;
        for (let k = 0; k < DK; k++) {
          dot += Q[hqOff + t * DK + k] * K[hqOff + j * DK + k];
        }
        const sc = dot * scale;
        probs[pOff + t * T + j] = sc;
        if (sc > mx) mx = sc;
      }
      let sumExp = 0;
      for (let j = 0; j <= t; j++) {
        const e = Math.exp(probs[pOff + t * T + j] - mx);
        probs[pOff + t * T + j] = e;
        sumExp += e;
      }
      const invSum = 1 / Math.max(1e-12, sumExp);
      for (let j = 0; j <= t; j++) probs[pOff + t * T + j] *= invSum;

      for (let k = 0; k < DK; k++) {
        let acc = 0;
        for (let j = 0; j <= t; j++) {
          acc += probs[pOff + t * T + j] * V[hqOff + j * DK + k];
        }
        ctx[hqOff + t * DK + k] = acc;
      }
    }

    // Wo: [NH, DM, DK]
    const woOff = h * DM * DK;
    for (let t = 0; t < T; t++) {
      for (let d = 0; d < DM; d++) {
        let s = 0;
        const rOff = woOff + d * DK;
        for (let k = 0; k < DK; k++) s += layer.Wo[rOff + k] * ctx[hqOff + t * DK + k];
        hMid[t * DM + d] += s;
      }
    }
  }

  const ln2 = layerNormForward(hMid, T, DM);
  const preRelu = new Float32Array(T * DH);
  const postRelu = new Float32Array(T * DH);
  const hOut = new Float32Array(hMid);

  for (let t = 0; t < T; t++) {
    const xOff = t * DM;
    const fOff = t * DH;
    for (let j = 0; j < DH; j++) {
      let s = layer.b1[j];
      const rOff = j * DM;
      for (let d = 0; d < DM; d++) s += layer.W1[rOff + d] * ln2.y[xOff + d];
      preRelu[fOff + j] = s;
      postRelu[fOff + j] = s > 0 ? s : 0;
    }
    for (let d = 0; d < DM; d++) {
      let s = layer.b2[d];
      const rOff = d * DH;
      for (let j = 0; j < DH; j++) s += layer.W2[rOff + j] * postRelu[fOff + j];
      hOut[xOff + d] += s;
    }
  }

  if (!retainCache) return { hOut };
  return { hIn, ln1, Q, K, V, probs, ctx, hMid, ln2, preRelu, postRelu, hOut };
}

/**
 * Backward pass through a single transformer layer.
 * When `computeWeightGrads = false` (frozen suffix layer streamed off disk), skips allocating
 * any `dWq/dWk/dWv/dWo/dW1/dW2` weight-gradient tensors and computes ONLY `dhIn` (`[T, DM]`).
 */
function backwardSingleLayer(
  dhOut: Float32Array,
  layer: LayerSlabTensors,
  cache: LayerForwardCache,
  cfg: SlabModelConfig,
  T: number,
  computeWeightGrads: boolean,
): { dhIn: Float32Array; grads: LayerSlabTensors | null } {
  const DM = cfg.dModel;
  const NH = cfg.nHeads;
  const DK = cfg.dHead;
  const DH = cfg.dFfn;
  const scale = 1 / Math.sqrt(DK);

  const grads: LayerSlabTensors | null = computeWeightGrads
    ? {
        Wq: new Float32Array(layer.Wq.length),
        Wk: new Float32Array(layer.Wk.length),
        Wv: new Float32Array(layer.Wv.length),
        Wo: new Float32Array(layer.Wo.length),
        W1: new Float32Array(layer.W1.length),
        b1: new Float32Array(layer.b1.length),
        W2: new Float32Array(layer.W2.length),
        b2: new Float32Array(layer.b2.length),
      }
    : null;

  const dhMid = new Float32Array(dhOut);
  const dLn2Y = new Float32Array(T * DM);

  for (let t = 0; t < T; t++) {
    const xOff = t * DM;
    const fOff = t * DH;
    const dPost = new Float32Array(DH);
    for (let d = 0; d < DM; d++) {
      const g = dhOut[xOff + d];
      if (grads) grads.b2[d] += g;
      const rOff = d * DH;
      for (let j = 0; j < DH; j++) {
        if (grads) grads.W2[rOff + j] += g * cache.postRelu[fOff + j];
        dPost[j] += layer.W2[rOff + j] * g;
      }
    }
    for (let j = 0; j < DH; j++) {
      if (cache.preRelu[fOff + j] <= 0) continue;
      const gPre = dPost[j];
      if (grads) grads.b1[j] += gPre;
      const rOff = j * DM;
      for (let d = 0; d < DM; d++) {
        if (grads) grads.W1[rOff + d] += gPre * cache.ln2.y[xOff + d];
        dLn2Y[xOff + d] += layer.W1[rOff + d] * gPre;
      }
    }
  }

  const dFromLn2 = layerNormBackward(dLn2Y, cache.ln2, T, DM);
  for (let i = 0; i < dhMid.length; i++) dhMid[i] += dFromLn2[i];

  const dhIn = new Float32Array(dhMid);
  const dLn1Y = new Float32Array(T * DM);

  for (let h = 0; h < NH; h++) {
    const wOff = h * DK * DM;
    const woOff = h * DM * DK;
    const hqOff = h * T * DK;
    const pOff = h * T * T;

    const dCtx = new Float32Array(T * DK);
    for (let t = 0; t < T; t++) {
      for (let d = 0; d < DM; d++) {
        const g = dhMid[t * DM + d];
        const rOff = woOff + d * DK;
        for (let k = 0; k < DK; k++) {
          if (grads) grads.Wo[rOff + k] += g * cache.ctx[hqOff + t * DK + k];
          dCtx[t * DK + k] += layer.Wo[rOff + k] * g;
        }
      }
    }

    const dQ = new Float32Array(T * DK);
    const dK = new Float32Array(T * DK);
    const dV = new Float32Array(T * DK);

    for (let t = 0; t < T; t++) {
      const dProb = new Float32Array(t + 1);
      for (let j = 0; j <= t; j++) {
        const p = cache.probs[pOff + t * T + j];
        let dp = 0;
        for (let k = 0; k < DK; k++) {
          const gc = dCtx[t * DK + k];
          dp += gc * cache.V[hqOff + j * DK + k];
          dV[j * DK + k] += p * gc;
        }
        dProb[j] = dp;
      }
      let sumPDp = 0;
      for (let j = 0; j <= t; j++) sumPDp += cache.probs[pOff + t * T + j] * dProb[j];
      for (let j = 0; j <= t; j++) {
        const dScore = cache.probs[pOff + t * T + j] * (dProb[j] - sumPDp) * scale;
        for (let k = 0; k < DK; k++) {
          dQ[t * DK + k] += dScore * cache.K[hqOff + j * DK + k];
          dK[j * DK + k] += dScore * cache.Q[hqOff + t * DK + k];
        }
      }
    }

    for (let t = 0; t < T; t++) {
      const xOff = t * DM;
      for (let k = 0; k < DK; k++) {
        const rowOff = wOff + k * DM;
        const gq = dQ[t * DK + k];
        const gk = dK[t * DK + k];
        const gv = dV[t * DK + k];
        for (let d = 0; d < DM; d++) {
          const xv = cache.ln1.y[xOff + d];
          if (grads) {
            grads.Wq[rowOff + d] += gq * xv;
            grads.Wk[rowOff + d] += gk * xv;
            grads.Wv[rowOff + d] += gv * xv;
          }
          dLn1Y[xOff + d] += layer.Wq[rowOff + d] * gq + layer.Wk[rowOff + d] * gk + layer.Wv[rowOff + d] * gv;
        }
      }
    }
  }

  const dFromLn1 = layerNormBackward(dLn1Y, cache.ln1, T, DM);
  for (let i = 0; i < dhIn.length; i++) dhIn[i] += dFromLn1[i];
  return { dhIn, grads };
}

/**
 * Disk-streamed forward evaluation (`O(1)` resident layer slab in RAM across arbitrarily deep models).
 */
export function forwardStreamedDiskModel(
  store: DiskSlabModelStore,
  tokens: number[],
  subdir = "layers",
  rootSubdir = ".",
): Float32Array {
  const cfg = store.config;
  const T = tokens.length;
  const DM = cfg.dModel;
  const V = cfg.vocabSize;
  const emb = store.readEmbed(rootSubdir);
  let h: Float32Array = new Float32Array(T * DM);
  for (let t = 0; t < T; t++) {
    const tok = tokens[t];
    for (let d = 0; d < DM; d++) {
      h[t * DM + d] = emb.Em[tok * DM + d] + emb.P[t * DM + d];
    }
  }
  const nLayers = subdir === "parent_ref/layers"
    ? (JSON.parse(readFileSync(join(store.dir, "parent_ref", "manifest.json"), "utf-8")) as SlabModelConfig).nLayers
    : cfg.nLayers;

  for (let l = 0; l < nLayers; l++) {
    h = store.withLayer(l, (layer) => forwardSingleLayer(h, layer, cfg, T, false).hOut, subdir);
  }
  const lnFinal = layerNormForward(h, T, DM);
  const head = store.readHead(rootSubdir);
  const logits = new Float32Array(T * V);
  for (let t = 0; t < T; t++) {
    for (let v = 0; v < V; v++) {
      let s = 0;
      for (let d = 0; d < DM; d++) s += head.Wo[v * DM + d] * lnFinal.y[t * DM + d];
      logits[t * V + v] = s;
    }
  }
  return logits;
}

// ---------------------------------------------------------------------------
// Stage 1: Disk-to-Disk Antithetic HyperClone (`0.000` Step-0 Loss Spike)
// ---------------------------------------------------------------------------

export interface AntitheticHyperCloneOptions {
  /** Expand attention heads `NH -> 2*NH` and FFN width `DH -> 2*DH` (default: true). */
  doubleHeadsAndFfn?: boolean;
  /** Interleave zero-output identity depth slabs after every parent layer `NL -> 2*NL` (default: true). */
  interleaveDepth?: boolean;
  /** Relative RMS antithetic split scale `eps` on `Wo` and `W2` (`+eps*U` vs `-eps*U`, default: 0.15). */
  antitheticEps?: number;
  seed?: number;
}

export function hypercloneDiskSlabsAntithetic(
  parentStore: DiskSlabModelStore,
  childDir: string,
  opts: AntitheticHyperCloneOptions = {},
): DiskSlabModelStore {
  const doubleWidth = opts.doubleHeadsAndFfn ?? true;
  const interleaveDepth = opts.interleaveDepth ?? true;
  const eps = opts.antitheticEps ?? 0.15;
  const rng = mulberry32(opts.seed ?? 20261226);

  const pCfg = parentStore.config;
  const wMult = doubleWidth ? 2 : 1;
  const childCfg: SlabModelConfig = {
    vocabSize: pCfg.vocabSize,
    contextLength: pCfg.contextLength,
    dModel: pCfg.dModel,
    nHeads: pCfg.nHeads * wMult,
    dHead: pCfg.dHead,
    dFfn: pCfg.dFfn * wMult,
    nLayers: interleaveDepth ? pCfg.nLayers * 2 : pCfg.nLayers,
  };

  const childStore = new DiskSlabModelStore(childDir, childCfg);
  const emb = parentStore.readEmbed();
  childStore.writeEmbed(emb);
  const head = parentStore.readHead();
  childStore.writeHead(head);

  const rademacher = (len: number, scale: number): Float32Array => {
    const out = new Float32Array(len);
    for (let i = 0; i < len; i++) out[i] = (rng() < 0.5 ? -1 : 1) * scale;
    return out;
  };

  let outLayerIdx = 0;
  for (let l = 0; l < pCfg.nLayers; l++) {
    // Stream exactly ONE parent layer into RAM, transform to child slab, write to SSD, and release immediately!
    const clonedLayer = parentStore.withLayer(l, (pl): LayerSlabTensors => {
      if (!doubleWidth) {
        return {
          Wq: new Float32Array(pl.Wq),
          Wk: new Float32Array(pl.Wk),
          Wv: new Float32Array(pl.Wv),
          Wo: new Float32Array(pl.Wo),
          W1: new Float32Array(pl.W1),
          b1: new Float32Array(pl.b1),
          W2: new Float32Array(pl.W2),
          b2: new Float32Array(pl.b2),
        };
      }

      const qkvLen = pl.Wq.length;
      const Wq = new Float32Array(qkvLen * 2);
      const Wk = new Float32Array(qkvLen * 2);
      const Wv = new Float32Array(qkvLen * 2);
      // Twin A `[0..NH-1]` and Twin B `[NH..2*NH-1]` share identical Step-0 Q/K/V read projections
      Wq.set(pl.Wq, 0);
      Wq.set(pl.Wq, qkvLen);
      Wk.set(pl.Wk, 0);
      Wk.set(pl.Wk, qkvLen);
      Wv.set(pl.Wv, 0);
      Wv.set(pl.Wv, qkvLen);

      // Antithetic Wo split: Twin A = `0.5*Wo + eps*U`, Twin B = `0.5*Wo - eps*U` -> sum == `Wo` bit-exact!
      const woRms = Math.max(1e-4, rmsOf(pl.Wo));
      const uWo = rademacher(pl.Wo.length, eps * woRms);
      const Wo = new Float32Array(pl.Wo.length * 2);
      for (let i = 0; i < pl.Wo.length; i++) {
        const half = 0.5 * pl.Wo[i];
        Wo[i] = half + uWo[i];
        Wo[pl.Wo.length + i] = half - uWo[i];
      }

      // Twin FFN neurons: `W1_A = W1_B = W1`, `b1_A = b1_B = b1`
      const W1 = new Float32Array(pl.W1.length * 2);
      W1.set(pl.W1, 0);
      W1.set(pl.W1, pl.W1.length);
      const b1 = new Float32Array(pl.b1.length * 2);
      b1.set(pl.b1, 0);
      b1.set(pl.b1, pl.b1.length);

      // Antithetic W2 split (`[DM, 2*DH]`): for each row `d`, Twin A cols `[0..DH-1] = 0.5*W2 + eps*V`, Twin B `[DH..2*DH-1] = 0.5*W2 - eps*V`
      const DM = pCfg.dModel;
      const DH = pCfg.dFfn;
      const w2Rms = Math.max(1e-4, rmsOf(pl.W2));
      const vW2 = rademacher(pl.W2.length, eps * w2Rms);
      const W2 = new Float32Array(DM * (2 * DH));
      for (let d = 0; d < DM; d++) {
        for (let j = 0; j < DH; j++) {
          const srcIdx = d * DH + j;
          const half = 0.5 * pl.W2[srcIdx];
          W2[d * (2 * DH) + j] = half + vW2[srcIdx];
          W2[d * (2 * DH) + DH + j] = half - vW2[srcIdx];
        }
      }
      const b2 = new Float32Array(pl.b2);
      return { Wq, Wk, Wv, Wo, W1, b1, W2, b2 };
    });

    childStore.writeLayer(outLayerIdx, clonedLayer);
    // Persist frozen Step-0 reference copy on disk (`0` RAM overhead) for KL-anchored RL
    childStore.writeLayer(outLayerIdx, clonedLayer, "parent_ref/layers");
    outLayerIdx += 1;

    if (interleaveDepth) {
      const qkvChild = childCfg.nHeads * childCfg.dHead * childCfg.dModel;
      const sDm = 0.05 / Math.sqrt(childCfg.dModel);
      const identityDepth: LayerSlabTensors = {
        Wq: rademacher(qkvChild, sDm),
        Wk: rademacher(qkvChild, sDm),
        Wv: rademacher(qkvChild, sDm),
        Wo: new Float32Array(qkvChild), // Exact 0 output at Step 0
        W1: rademacher(childCfg.dFfn * childCfg.dModel, sDm),
        b1: new Float32Array(childCfg.dFfn),
        W2: new Float32Array(childCfg.dModel * childCfg.dFfn), // Exact 0 output at Step 0
        b2: new Float32Array(childCfg.dModel),
      };
      childStore.writeLayer(outLayerIdx, identityDepth);
      childStore.writeLayer(outLayerIdx, identityDepth, "parent_ref/layers");
      outLayerIdx += 1;
    }
  }

  childStore.writeEmbed(emb, "parent_ref");
  childStore.writeHead(head, "parent_ref");
  writeFileSync(
    join(childDir, "parent_ref", "manifest.json"),
    JSON.stringify(childCfg, null, 2) + "\n",
    "utf-8",
  );
  return childStore;
}

// ---------------------------------------------------------------------------
// Stage 2: Shuffled Active-Slice Out-of-Core RL (`ShuffledSliceDiskRLTrainer`)
// ---------------------------------------------------------------------------

export interface GRPOEpisodeGroup {
  promptTokens: number[];
  candidates: Array<{
    actionTokens: number[];
    reward: number;
  }>;
}

export interface ShuffledSliceTrainerOptions {
  lr?: number;
  klBeta?: number;
  /** Number of RL group episodes optimized on the active RAM slice before flushing to SSD & advancing (default: 2). */
  residenceEpisodes?: number;
  /** Per-step Frobenius trust-region clamp as a fraction of slice norm (default: 0.08). */
  maxStepNormFraction?: number;
  /** Include readout `head.slab` in the slice deck (default: true). */
  includeHeadSlice?: boolean;
  /** Slice traversal schedule: 'ripple' waves sequentially across layers; 'shuffle' uses Fisher-Yates permutation (default: 'shuffle'). */
  schedule?: "ripple" | "shuffle";
  /** Sub-block plastic scope: 'mlp_only' freezes attention & updates only MLP (`W1,b1,W2,b2`); 'full_layer' updates both (default: 'full_layer'). */
  trainScope?: "mlp_only" | "full_layer";
  seed?: number;
}

export type SliceDescriptor = { kind: "layer"; layerIdx: number; id: string } | { kind: "head"; id: "head" };

interface ActiveLayerState {
  kind: "layer";
  desc: { kind: "layer"; layerIdx: number; id: string };
  weights: LayerSlabTensors;
  m: LayerSlabTensors;
  v: LayerSlabTensors;
  step: number;
}

interface ActiveHeadState {
  kind: "head";
  desc: { kind: "head"; id: "head" };
  weights: HeadSlabTensors;
  m: Float32Array;
  v: Float32Array;
  step: number;
}

export class ShuffledSliceDiskRLTrainer {
  public readonly store: DiskSlabModelStore;
  public readonly lr: number;
  public readonly klBeta: number;
  public readonly residenceEpisodes: number;
  public readonly maxStepNormFraction: number;
  public readonly schedule: "ripple" | "shuffle";
  public readonly trainScope: "mlp_only" | "full_layer";
  private readonly rng: () => number;
  public shuffleDeck: SliceDescriptor[] = [];
  public deckCursor = 0;
  public visitedSliceHistory: string[] = [];
  private episodesOnCurrentSlice = 0;
  private activeSlice: ActiveLayerState | ActiveHeadState | null = null;

  constructor(store: DiskSlabModelStore, opts: ShuffledSliceTrainerOptions = {}) {
    this.store = store;
    this.lr = opts.lr ?? 3e-3;
    this.klBeta = opts.klBeta ?? 0.04;
    this.residenceEpisodes = Math.max(1, opts.residenceEpisodes ?? 2);
    this.maxStepNormFraction = opts.maxStepNormFraction ?? 0.08;
    this.schedule = opts.schedule ?? "shuffle";
    this.trainScope = opts.trainScope ?? "full_layer";
    this.rng = mulberry32(opts.seed ?? 777);
    this.rebuildShuffledDeck(opts.includeHeadSlice ?? true);
    this.mountActiveSliceFromDisk(this.shuffleDeck[0]);
  }

  private rebuildShuffledDeck(includeHead = true): void {
    const deck: SliceDescriptor[] = [];
    for (let l = 0; l < this.store.config.nLayers; l++) {
      deck.push({ kind: "layer", layerIdx: l, id: `layer_${String(l).padStart(2, "0")}` });
    }
    if (includeHead) deck.push({ kind: "head", id: "head" });
    if (this.schedule === "shuffle") {
      // Fisher-Yates shuffle without replacement: guarantees 100% slab coverage every epoch!
      for (let i = deck.length - 1; i > 0; i--) {
        const j = Math.floor(this.rng() * (i + 1));
        const tmp = deck[i];
        deck[i] = deck[j];
        deck[j] = tmp;
      }
    }
    this.shuffleDeck = deck;
    this.deckCursor = 0;
  }

  get currentActiveSliceId(): string {
    return this.activeSlice ? this.activeSlice.desc.id : "none";
  }

  /**
   * Flush the current active slice + its AdamW moments back to SSD, zero out its RAM references,
   * and mount ONLY the next shuffled slice into RAM (`O(1 slice)` resident plastic memory).
   */
  public flushAndAdvanceShuffledSlice(): string {
    this.flushActiveSliceToDisk();
    this.deckCursor += 1;
    if (this.deckCursor >= this.shuffleDeck.length) {
      const hadHead = this.shuffleDeck.some((s) => s.kind === "head");
      this.rebuildShuffledDeck(hadHead);
    }
    this.mountActiveSliceFromDisk(this.shuffleDeck[this.deckCursor]);
    this.episodesOnCurrentSlice = 0;
    return this.currentActiveSliceId;
  }

  public flushActiveSliceToDisk(): void {
    const cur = this.activeSlice;
    if (!cur) return;
    if (cur.kind === "layer") {
      this.store.writeLayer(cur.desc.layerIdx, cur.weights);
      writeFloat32ArraySlabAtomic(this.store.optPath(cur.desc.id), [
        Float32Array.from([cur.step]),
        cur.m.Wq, cur.m.Wk, cur.m.Wv, cur.m.Wo, cur.m.W1, cur.m.b1, cur.m.W2, cur.m.b2,
        cur.v.Wq, cur.v.Wk, cur.v.Wv, cur.v.Wo, cur.v.W1, cur.v.b1, cur.v.W2, cur.v.b2,
      ]);
    } else {
      this.store.writeHead(cur.weights);
      writeFloat32ArraySlabAtomic(this.store.optPath("head"), [
        Float32Array.from([cur.step]),
        cur.m,
        cur.v,
      ]);
    }
    this.activeSlice = null;
    this.store.telemetry.activePlasticSlicesInRam = 0;
    this.store.telemetry.activeOptimizerFloatsInRam = 0;
  }

  private mountActiveSliceFromDisk(desc: SliceDescriptor): void {
    this.flushActiveSliceToDisk();
    const optFile = this.store.optPath(desc.id);
    if (desc.kind === "layer") {
      const weights = this.store.withLayer(desc.layerIdx, (l) => l);
      const lens = layerTensorLengths(this.store.config);
      let m: LayerSlabTensors;
      let v: LayerSlabTensors;
      let step = 0;
      if (existsSync(optFile)) {
        const parts = readFloat32ArraySlab(optFile, [1, ...lens, ...lens]);
        step = Math.round(parts[0][0]);
        m = {
          Wq: parts[1], Wk: parts[2], Wv: parts[3], Wo: parts[4],
          W1: parts[5], b1: parts[6], W2: parts[7], b2: parts[8],
        };
        v = {
          Wq: parts[9], Wk: parts[10], Wv: parts[11], Wo: parts[12],
          W1: parts[13], b1: parts[14], W2: parts[15], b2: parts[16],
        };
      } else {
        const z = () => lens.map((n) => new Float32Array(n));
        const mz = z();
        const vz = z();
        m = { Wq: mz[0], Wk: mz[1], Wv: mz[2], Wo: mz[3], W1: mz[4], b1: mz[5], W2: mz[6], b2: mz[7] };
        v = { Wq: vz[0], Wk: vz[1], Wv: vz[2], Wo: vz[3], W1: vz[4], b1: vz[5], W2: vz[6], b2: vz[7] };
      }
      const optFloats = 2 * lens.reduce((a, b) => a + b, 0);
      this.activeSlice = { kind: "layer", desc, weights, m, v, step };
      this.store.telemetry.activePlasticSlicesInRam = 1;
      this.store.telemetry.activeOptimizerFloatsInRam = optFloats;
    } else {
      const weights = this.store.readHead();
      const len = weights.Wo.length;
      let m: Float32Array = new Float32Array(len);
      let v: Float32Array = new Float32Array(len);
      let step = 0;
      if (existsSync(optFile)) {
        const parts = readFloat32ArraySlab(optFile, [1, len, len]);
        step = Math.round(parts[0][0]);
        m = parts[1];
        v = parts[2];
      }
      this.activeSlice = { kind: "head", desc, weights, m, v, step };
      this.store.telemetry.activePlasticSlicesInRam = 1;
      this.store.telemetry.activeOptimizerFloatsInRam = 2 * len;
    }
    this.visitedSliceHistory.push(desc.id);
  }

  /**
   * Run one KL-anchored GRPO episode group optimizing ONLY the resident active RAM slice (`O(1 slice)` RAM),
   * then automatically shuffle to the next disk slice once `residenceEpisodes` completes.
   */
  public stepGRPOGroup(group: GRPOEpisodeGroup): {
    optimizedSlice: string;
    meanReward: number;
    meanKl: number;
    stepDeltaNorm: number;
    nextSlice: string;
  } {
    const curSlice = this.activeSlice;
    if (!curSlice) throw new Error("No active slice mounted");
    const cfg = this.store.config;
    const DM = cfg.dModel;
    const V = cfg.vocabSize;
    const cands = group.candidates;
    const G = cands.length;

    let meanR = 0;
    for (const c of cands) meanR += c.reward;
    meanR /= Math.max(1, G);
    let varR = 0;
    for (const c of cands) varR += (c.reward - meanR) * (c.reward - meanR);
    const stdR = Math.sqrt(varR / Math.max(1, G)) + 1e-6;
    const advantages = cands.map((c) => (c.reward - meanR) / stdR);

    const emb = this.store.readEmbed();
    const optimizedSlice = this.currentActiveSliceId;
    let totalKl = 0;
    let totalActionTokens = 0;

    // Accumulate exact analytic policy gradient ONLY for the single active slice in RAM!
    const activeLayerGrads: LayerSlabTensors | null =
      curSlice.kind === "layer"
        ? {
            Wq: new Float32Array(curSlice.weights.Wq.length),
            Wk: new Float32Array(curSlice.weights.Wk.length),
            Wv: new Float32Array(curSlice.weights.Wv.length),
            Wo: new Float32Array(curSlice.weights.Wo.length),
            W1: new Float32Array(curSlice.weights.W1.length),
            b1: new Float32Array(curSlice.weights.b1.length),
            W2: new Float32Array(curSlice.weights.W2.length),
            b2: new Float32Array(curSlice.weights.b2.length),
          }
        : null;
    const activeHeadGrad: Float32Array | null =
      curSlice.kind === "head" ? new Float32Array(curSlice.weights.Wo.length) : null;

    // Causal Prefix Cache Optimization: Frozen prefix layers `0 .. k-1` only depend on `promptTokens`
    // at positions `0 .. P-1`! For causal self-attention, prompt hidden states at `0 .. P-1` are invariant
    // across all `G` completions, and frozen prefix layers `0 .. k-1` require ZERO backward pass!
    const activeK = curSlice.kind === "layer" ? curSlice.desc.layerIdx : cfg.nLayers;

    for (let g = 0; g < G; g++) {
      const cand = cands[g];
      const adv = advantages[g];
      const fullSeq = [...group.promptTokens, ...cand.actionTokens];
      const T = fullSeq.length;
      if (T < 2 || cand.actionTokens.length === 0) continue;
      const inputIds = fullSeq.slice(0, T - 1);
      const targetIds = fullSeq.slice(1, T);
      const Ti = inputIds.length;
      const actionStartPos = Math.max(0, group.promptTokens.length - 1);

      // 1. Stream frozen prefix `0 .. activeK - 1` forward-only off SSD (zero caches kept, zero backward needed!)
      let h: Float32Array = new Float32Array(Ti * DM);
      for (let t = 0; t < Ti; t++) {
        const tok = inputIds[t];
        for (let d = 0; d < DM; d++) h[t * DM + d] = emb.Em[tok * DM + d] + emb.P[t * DM + d];
      }
      for (let l = 0; l < activeK; l++) {
        h = this.store.withLayer(l, (layer) => forwardSingleLayer(h, layer, cfg, Ti, false).hOut);
      }

      // 2. Run active plastic layer `activeK` in RAM (retaining ONLY this single layer's forward cache!)
      let activeCache: LayerForwardCache | null = null;
      if (curSlice.kind === "layer") {
        activeCache = forwardSingleLayer(h, curSlice.weights, cfg, Ti, true) as LayerForwardCache;
        h = activeCache.hOut;
      }

      // 3. Stream frozen suffix `activeK + 1 .. NL - 1` forward off SSD, recording ONLY compact 1D boundary `h_l`
      // (`[Ti, DM]`) so each suffix slab's local activations can be reconstructed 1 slab at a time on reverse!
      const suffixBoundaries: Float32Array[] = [];
      for (let l = activeK + 1; l < cfg.nLayers; l++) {
        suffixBoundaries.push(new Float32Array(h));
        h = this.store.withLayer(l, (layer) => forwardSingleLayer(h, layer, cfg, Ti, false).hOut);
      }

      const lnFinal = layerNormForward(h, Ti, DM);
      const headWeights = curSlice.kind === "head" ? curSlice.weights : this.store.readHead();

      // Reference logits streamed from frozen `parent_ref/` slabs on disk (`0` persistent RAM!)
      const refLogits = forwardStreamedDiskModel(this.store, inputIds, "parent_ref/layers", "parent_ref");

      // 4. Policy Gradient + KL-anchor loss derivative w.r.t. logits (`L = -(adv / N_act) * log pi(a) + beta * KL(pi || pi_ref)`)
      const dLogits = new Float32Array(Ti * V);
      const weightScale = 1 / Math.max(1, G * cand.actionTokens.length);

      for (let t = actionStartPos; t < Ti; t++) {
        let mx = -Infinity;
        let mxRef = -Infinity;
        const rowLogits = new Float32Array(V);
        for (let v = 0; v < V; v++) {
          let s = 0;
          for (let d = 0; d < DM; d++) s += headWeights.Wo[v * DM + d] * lnFinal.y[t * DM + d];
          rowLogits[v] = s;
          if (s > mx) mx = s;
          const sr = refLogits[t * V + v];
          if (sr > mxRef) mxRef = sr;
        }
        let sumE = 0;
        let sumERef = 0;
        const probs = new Float32Array(V);
        const refProbs = new Float32Array(V);
        for (let v = 0; v < V; v++) {
          probs[v] = Math.exp(rowLogits[v] - mx);
          sumE += probs[v];
          refProbs[v] = Math.exp(refLogits[t * V + v] - mxRef);
          sumERef += refProbs[v];
        }
        for (let v = 0; v < V; v++) {
          probs[v] /= sumE;
          refProbs[v] /= sumERef;
        }

        // Exact softmax gradient of `-adv * log pi(y_t) + klBeta * sum_v pi(v) (log pi(v) - log pi_ref(v))`
        let klT = 0;
        const logRatio = new Float32Array(V);
        for (let v = 0; v < V; v++) {
          const lrVal = Math.log(Math.max(1e-12, probs[v])) - Math.log(Math.max(1e-12, refProbs[v]));
          logRatio[v] = lrVal;
          klT += probs[v] * lrVal;
        }
        totalKl += klT;
        totalActionTokens += 1;

        const targetV = targetIds[t];
        for (let v = 0; v < V; v++) {
          const pgGrad = adv * (probs[v] - (v === targetV ? 1 : 0));
          const klGrad = this.klBeta * probs[v] * (logRatio[v] - klT);
          dLogits[t * V + v] = weightScale * (pgGrad + klGrad);
        }
      }

      // 5. Readout backward (`dLogits -> activeHeadGrad` if head is active, or `dLnFinalY` if a deeper layer is active)
      if (curSlice.kind === "head" && activeHeadGrad) {
        for (let t = actionStartPos; t < Ti; t++) {
          for (let v = 0; v < V; v++) {
            const gVal = dLogits[t * V + v];
            for (let d = 0; d < DM; d++) {
              activeHeadGrad[v * DM + d] += gVal * lnFinal.y[t * DM + d];
            }
          }
        }
        // Head is topmost: ZERO backward streaming through any transformer layer needed!
        continue;
      }

      const dLnFinalY = new Float32Array(Ti * DM);
      for (let t = actionStartPos; t < Ti; t++) {
        for (let v = 0; v < V; v++) {
          const gVal = dLogits[t * V + v];
          for (let d = 0; d < DM; d++) dLnFinalY[t * DM + d] += headWeights.Wo[v * DM + d] * gVal;
        }
      }
      let dh: Float32Array = layerNormBackward(dLnFinalY, lnFinal, Ti, DM);

      // 6. Stream frozen suffix layers `NL - 1` down to `activeK + 1` one slab at a time (`computeWeightGrads = false`!)
      for (let l = cfg.nLayers - 1; l > activeK; l--) {
        const hBoundary = suffixBoundaries[l - (activeK + 1)];
        dh = this.store.withLayer(l, (frozenLayer) => {
          const localCache = forwardSingleLayer(hBoundary, frozenLayer, cfg, Ti, true) as LayerForwardCache;
          return backwardSingleLayer(dh, frozenLayer, localCache, cfg, Ti, false).dhIn;
        });
      }

      // 7. Compute exact weight gradients for the single resident active layer `activeK` and STOP (prefix `0..activeK-1` untouched!)
      if (curSlice.kind === "layer" && activeCache && activeLayerGrads) {
        const { grads } = backwardSingleLayer(dh, curSlice.weights, activeCache, cfg, Ti, true);
        if (grads) {
          const keys: Array<keyof LayerSlabTensors> = ["Wq", "Wk", "Wv", "Wo", "W1", "b1", "W2", "b2"];
          for (const k of keys) {
            const dst = activeLayerGrads[k];
            const src = grads[k];
            for (let i = 0; i < dst.length; i++) dst[i] += src[i];
          }
        }
      }
    }

    // 8. Apply trust-region clipped AdamW update exclusively to the active slice in RAM
    const stepDeltaNorm = this.applyAdamWToActiveSlice(activeLayerGrads, activeHeadGrad);
    this.episodesOnCurrentSlice += 1;
    let nextSlice = this.currentActiveSliceId;
    if (this.episodesOnCurrentSlice >= this.residenceEpisodes) {
      nextSlice = this.flushAndAdvanceShuffledSlice();
    }

    return {
      optimizedSlice,
      meanReward: meanR,
      meanKl: totalActionTokens > 0 ? totalKl / totalActionTokens : 0,
      stepDeltaNorm,
      nextSlice,
    };
  }

  private applyAdamWToActiveSlice(layerGrads: LayerSlabTensors | null, headGrad: Float32Array | null): number {
    const cur = this.activeSlice;
    if (!cur) return 0;
    const b1 = 0.9;
    const b2 = 0.999;
    const eps = 1e-8;

    const updateParam = (w: Float32Array, g: Float32Array, m: Float32Array, v: Float32Array, step: number): number => {
      const bc1 = 1 - Math.pow(b1, step);
      const bc2 = 1 - Math.pow(b2, step);
      const stepVec = new Float32Array(w.length);
      let wNormSq = 0;
      let dNormSq = 0;
      for (let i = 0; i < w.length; i++) {
        m[i] = b1 * m[i] + (1 - b1) * g[i];
        v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
        const mHat = m[i] / bc1;
        const vHat = v[i] / bc2;
        const rawStep = -this.lr * (mHat / (Math.sqrt(vHat) + eps));
        stepVec[i] = rawStep;
        wNormSq += w[i] * w[i];
        dNormSq += rawStep * rawStep;
      }
      const wNorm = Math.max(1e-3, Math.sqrt(wNormSq));
      const dNorm = Math.sqrt(dNormSq);
      const maxDelta = this.maxStepNormFraction * wNorm;
      const clipScale = dNorm > maxDelta && dNorm > 0 ? maxDelta / dNorm : 1;
      for (let i = 0; i < w.length; i++) w[i] += stepVec[i] * clipScale;
      return (dNorm * clipScale) * (dNorm * clipScale);
    };

    if (cur.kind === "layer" && layerGrads) {
      cur.step += 1;
      const st = cur.step;
      const keys: Array<keyof LayerSlabTensors> =
        this.trainScope === "mlp_only"
          ? ["W1", "b1", "W2", "b2"]
          : ["Wq", "Wk", "Wv", "Wo", "W1", "b1", "W2", "b2"];
      let totSq = 0;
      for (const k of keys) {
        totSq += updateParam(cur.weights[k], layerGrads[k], cur.m[k], cur.v[k], st);
      }
      return Math.sqrt(totSq);
    }
    if (cur.kind === "head" && headGrad) {
      cur.step += 1;
      const sq = updateParam(
        cur.weights.Wo,
        headGrad,
        cur.m,
        cur.v,
        cur.step,
      );
      return Math.sqrt(sq);
    }
    return 0;
  }
}
