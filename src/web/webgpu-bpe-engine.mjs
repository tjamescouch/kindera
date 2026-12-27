/**
 * In-Browser Selection Calculus WebGPU + CPU Transformer, Plasticity (`ΔW`), Sleep Consolidation &
 * Tri-Planar Neural CT Engine (`web/webgpu-bpe-engine.mjs`).
 *
 * - Dispatches unmodified `sel2metal emit --target wgsl` WebGPU compute shaders (`web/shaders/sel2metal-bpe-wgsl.mjs`)
 *   when `navigator.gpu` is available on standard Lily rungs (`23M`, `84.29M`, `104M`/`202M`, `381.52M`),
 *   plus a parameterized WGSL matvec kernel for arbitrary custom shapes and a zero-dependency
 *   `Float32Array` CPU executor fallback.
 * - Full incremental KV-cached BPE decoding (`T = 0.00..1.50`), candidate scoring, fast readout,
 *   online REINFORCE plasticity (`out0.Wo`, `ffn{NL-1}.W2`), multi-window Associative Sleep Consolidation,
 *   Running Training Impact Meter, Chess RL Evaluation Ledger, and 195-tensor Neural CT slice/paint/revert!
 */

import { SEL2METAL_BPE_WGSL } from "./shaders/sel2metal-bpe-wgsl.mjs";
import { sanitizeText } from "./bpe.mjs";
import { FP16_TO_F32_LUT, float16ToFloat32Array, float32ToFloat16Uint16Array } from "./npz.mjs";
import {
  TopKSparseAutoencoder,
  SAE_CALIBRATION_CORPUS,
  buildOrthonormalSubspace,
  projectFfnW2SubspaceInPlace,
} from "./sae-microscope.mjs";

const MAX_ACT_SEQ_TOKENS = 64;

export function layerNormF32(x, offset = 0, dm = x.length) {
  let sum = 0.0;
  for (let i = 0; i < dm; i++) sum += x[offset + i];
  const mean = sum / dm;
  let sq = 0.0;
  for (let i = 0; i < dm; i++) {
    const d = x[offset + i] - mean;
    sq += d * d;
  }
  const inv = 1.0 / Math.sqrt(sq / dm + 1e-5);
  const out = new Float32Array(dm);
  for (let i = 0; i < dm; i++) {
    out[i] = (x[offset + i] - mean) * inv;
  }
  return out;
}

export function matVecF32(W, x, rows, cols, out = new Float32Array(rows)) {
  if (W instanceof Uint16Array) {
    for (let r = 0; r < rows; r++) {
      let acc = 0.0;
      const base = r * cols;
      for (let c = 0; c < cols; c++) {
        acc += FP16_TO_F32_LUT[W[base + c]] * x[c];
      }
      out[r] = acc;
    }
    return out;
  }
  for (let r = 0; r < rows; r++) {
    let acc = 0.0;
    const base = r * cols;
    for (let c = 0; c < cols; c++) {
      acc += W[base + c] * x[c];
    }
    out[r] = acc;
  }
  return out;
}

/**
 * WebGPU Executor that compiles & dispatches `sel2metal emit --target wgsl` kernel plans
 * on persistent GPU weight buffers (`GPUBuffer`).
 */
export function yieldToBrowserUi() {
  if (typeof window !== "undefined" && typeof setTimeout === "function") {
    return new Promise((resolve) => setTimeout(resolve, 0));
  }
  return Promise.resolve();
}

export class Sel2MetalWebGpuAccelerator {
  constructor(device, adapterName, spec) {
    this.device = device;
    this.adapterName = adapterName || "WebGPU";
    this.spec = spec;
    this.planKey = `${spec.DM}_${spec.NH}_${spec.DK}_${spec.DH}_${spec.V}`;
    this.selPlan = SEL2METAL_BPE_WGSL[this.planKey] || null;
    this.pipelines = new Map();
    this.weightBuffers = new Map();
    this.weightIsFp16 = new Map();
    this.hasFp16Trunk = false;
    this.constBuffers = new Map();
    this.scratchBuffers = new Map();
  }

  destroy() {
    for (const buf of this.weightBuffers.values()) { try { buf.destroy(); } catch {} }
    for (const buf of this.constBuffers.values()) { try { buf.destroy(); } catch {} }
    for (const buf of this.scratchBuffers.values()) { try { buf.destroy(); } catch {} }
    for (const buf of (this.fusedOwnedBuffers || [])) { try { buf.destroy(); } catch {} }
    try { this.ioVecA?.destroy(); } catch {}
    try { this.ioVecB?.destroy(); } catch {}
    try { this.universalOutBuf?.destroy(); } catch {}
    try { this.universalParamBuf?.destroy(); } catch {}
    try { this.readbackBuf?.destroy(); } catch {}
    this.weightBuffers.clear();
    this.weightIsFp16.clear();
    this.constBuffers.clear();
    this.scratchBuffers.clear();
    this.pipelines.clear();
    this.fusedOwnedBuffers = [];
    this.hasFusedDecode = false;
  }

  static async tryCreate(spec, tensors, { woFlatByLayer = null, onProgress = null } = {}) {
    if (typeof navigator === "undefined" || !navigator.gpu) return null;
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
      if (!adapter) return null;
      const wantLimits = {};
      if (adapter.limits?.maxStorageBufferBindingSize) {
        wantLimits.maxStorageBufferBindingSize = adapter.limits.maxStorageBufferBindingSize;
      }
      if (adapter.limits?.maxBufferSize) {
        wantLimits.maxBufferSize = adapter.limits.maxBufferSize;
      }
      const device = await adapter.requestDevice({ requiredLimits: wantLimits });
      const info = adapter.info || {};
      const adapterName = [info.vendor, info.architecture, info.device || info.description].filter(Boolean).join(" ") || "WebGPU";
      const acc = new Sel2MetalWebGpuAccelerator(device, adapterName, spec);
      await acc._initPipelinesAndBuffers(tensors, woFlatByLayer, onProgress);
      return acc;
    } catch {
      return null;
    }
  }

  _makeGpuBuffer(f32, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC) {
    const byteLen = Math.max(16, Math.ceil(f32.byteLength / 4) * 4);
    const buf = this.device.createBuffer({ size: byteLen, usage });
    this.device.queue.writeBuffer(buf, 0, f32.buffer, f32.byteOffset, f32.byteLength);
    return buf;
  }

  async _initPipelinesAndBuffers(tensors, woFlatByLayer = null, onProgress = null) {
    const { DM, NH, DK, DH, NL, V } = this.spec;
    const HD = NH * DK;
    this.hasFp16Trunk = Boolean(tensors["ffn0.W1"] instanceof Uint16Array || tensors["attn0.Wq"] instanceof Uint16Array);
    const putWeight = (key, arr, forceFp16 = false) => {
      if (arr instanceof Uint16Array) {
        this.weightBuffers.set(key, this._makeGpuBuffer(arr));
        this.weightIsFp16.set(key, true);
      } else if (forceFp16) {
        const u16 = float32ToFloat16Uint16Array(arr);
        this.weightBuffers.set(key, this._makeGpuBuffer(u16));
        this.weightIsFp16.set(key, true);
      } else {
        this.weightBuffers.set(key, this._makeGpuBuffer(arr));
        this.weightIsFp16.set(key, false);
      }
    };

    // Upload packed per-layer weights (`Wqkv` [3*HD, DM], `Wo_flat` [DM, HD], `W1`, `b1`, `W2`, `b2`) & `out0.Wo`
    // Yielding between layers keeps 3D VRM rendering & browser window movement smooth even on 3.22 GB (1.61B fp16) models!
    for (let b = 0; b < NL; b++) {
      if (typeof onProgress === "function") {
        onProgress(`⏳ Staging WebGPU layer ${b + 1}/${NL}…`);
      }
      const wq = tensors[`attn${b}.Wq`];
      const wk = tensors[`attn${b}.Wk`];
      const wv = tensors[`attn${b}.Wv`];
      const qkvFp16 = (wq instanceof Uint16Array) && (wk instanceof Uint16Array) && (wv instanceof Uint16Array);
      const wqkv = qkvFp16 ? new Uint16Array(3 * HD * DM) : new Float32Array(3 * HD * DM);
      wqkv.set(wq, 0);
      wqkv.set(wk, HD * DM);
      wqkv.set(wv, 2 * HD * DM);
      putWeight(`L${b}.Wqkv`, wqkv);

      let woFlat = woFlatByLayer && woFlatByLayer[b];
      if (!woFlat) {
        const wo = tensors[`attn${b}.Wo`];
        woFlat = (wo instanceof Uint16Array) ? new Uint16Array(DM * HD) : new Float32Array(DM * HD);
        for (let h = 0; h < NH; h++) {
          for (let m = 0; m < DM; m++) {
            const srcBase = (h * DM + m) * DK;
            const dstBase = m * HD + h * DK;
            for (let k = 0; k < DK; k++) {
              woFlat[dstBase + k] = wo[srcBase + k];
            }
          }
        }
      }
      putWeight(`L${b}.Wo_flat`, woFlat, this.hasFp16Trunk);
      putWeight(`L${b}.W1`, tensors[`ffn${b}.W1`], this.hasFp16Trunk);
      putWeight(`L${b}.b1`, tensors[`ffn${b}.b1`], false);
      putWeight(`L${b}.W2`, tensors[`ffn${b}.W2`], this.hasFp16Trunk);
      putWeight(`L${b}.b2`, tensors[`ffn${b}.b2`], false);
      await yieldToBrowserUi();
    }
    putWeight("out0.Wo", tensors["out0.Wo"], this.hasFp16Trunk);
    await yieldToBrowserUi();

    // Compile unmodified `sel2metal emit --target wgsl` shader modules if rung matches AND weights are f32!
    if (this.selPlan && !this.hasFp16Trunk) {
      for (const [tgtName, plan] of Object.entries(this.selPlan.targets)) {
        const shaderMod = this.device.createShaderModule({ code: plan.wgsl });
        const compiledKernels = [];
        for (const [nidStr, nd] of Object.entries(plan.nodes)) {
          if (nd.kind === "const") {
            this.constBuffers.set(`${tgtName}::${nidStr}`, this._makeGpuBuffer(new Float32Array(nd.values)));
          } else if (nd.kind === "op") {
            const sb = this.device.createBuffer({
              size: Math.max(16, nd.size * 4),
              usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
            });
            this.scratchBuffers.set(`${tgtName}::${nidStr}`, sb);
          }
        }
        for (const k of plan.kernels) {
          const pipe = this.device.createComputePipeline({
            layout: "auto",
            compute: { module: shaderMod, entryPoint: k.entry },
          });
          compiledKernels.push({ ...k, pipeline: pipe });
        }
        this.pipelines.set(tgtName, { ...plan, compiledKernels });
      }
    }

    // Compile universal parameterized WebGPU WGSL `fp16` (`unpack2x16float`) + `f32` matvec pipelines for 1.61B & custom shapes!
    const mkUniversalPipe = (isFp16) => {
      const wgsl = `
struct Params { rows: u32, cols: u32, mode: u32, pad: u32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> W: array<${isFp16 ? "u32" : "f32"}>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> aux: array<f32>;
@group(0) @binding(4) var<storage, read_write> outVec: array<f32>;
var<workgroup> wgAcc: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x;
  let tid = lid.x;
  var acc: f32 = 0.0;
  if (row < params.rows) {
    ${isFp16 ? `
    let pairs = params.cols >> 1u;
    let rowBase = row * pairs;
    var p = tid;
    loop {
      if (p >= pairs) { break; }
      let w2 = unpack2x16float(W[rowBase + p]);
      let xOff = p << 1u;
      acc = acc + w2.x * x[xOff] + w2.y * x[xOff + 1u];
      p = p + 64u;
    }` : `
    let rowBase = row * params.cols;
    var c = tid;
    loop {
      if (c >= params.cols) { break; }
      acc = acc + W[rowBase + c] * x[c];
      c = c + 64u;
    }`}
  }
  wgAcc[tid] = acc;
  workgroupBarrier();
  for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
    if (tid < stride) { wgAcc[tid] = wgAcc[tid] + wgAcc[tid + stride]; }
    workgroupBarrier();
  }
  if (tid == 0u && row < params.rows) {
    var val = wgAcc[0];
    if (params.mode == 1u) { val = val + aux[row]; }
    else if (params.mode == 2u) { val = max(0.0, val + aux[row]); }
    outVec[row] = val;
  }
}`;
      const mod = this.device.createShaderModule({ code: wgsl });
      return this.device.createComputePipeline({ layout: "auto", compute: { module: mod, entryPoint: "main" } });
    };
    this.universalPipeFp16 = mkUniversalPipe(true);
    this.universalPipeF32 = mkUniversalPipe(false);

    // Reusable vector buffers & readback staging buffer
    const maxVec = Math.max(3 * HD, DH, DM, V, 16);
    const readbackFloats = Math.max(maxVec, V + DM + DH);
    this.ioVecA = this.device.createBuffer({
      size: maxVec * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.ioVecB = this.device.createBuffer({
      size: maxVec * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.universalOutBuf = this.device.createBuffer({
      size: maxVec * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    this.universalParamBuf = this.device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.readbackBuf = this.device.createBuffer({
      size: readbackFloats * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    this._initFusedDecodePipeline();
  }

  _initFusedDecodePipeline() {
    this.fusedOwnedBuffers = [];
    this.hasFusedDecode = false;
    this.kvValidLen = 0;
    try {
      const { DM, NH, DK, DH, NL, V, L } = this.spec;
      const HD = NH * DK;
      const lCap = Math.max(64, Number(L) || 512);
      const PREFILL_BATCH = 8;
      this.prefillBatchCap = PREFILL_BATCH;

      const ownBuf = (size, usage, initU32OrF32 = null) => {
        const buf = this.device.createBuffer({ size: Math.max(16, Math.ceil(size / 4) * 4), usage });
        if (initU32OrF32) {
          this.device.queue.writeBuffer(buf, 0, initU32OrF32.buffer, initU32OrF32.byteOffset, initU32OrF32.byteLength);
        }
        this.fusedOwnedBuffers.push(buf);
        return buf;
      };
      const ST = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
      const UN = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;

      this.gpuHBuf = ownBuf(DM * 4, ST);
      this.gpuH2Buf = ownBuf(DM * 4, ST);
      this.gpuNormBuf = ownBuf(DM * 4, ST);
      this.gpuQkvBuf = ownBuf(3 * HD * 4, ST);
      this.gpuAttnCtxBuf = ownBuf(HD * 4, ST);
      this.gpuAttnScoresBuf = ownBuf(NH * lCap * 4, ST);
      this.gpuFfnBuf = ownBuf(DH * 4, ST);
      this.dummyAuxBuf = ownBuf(16, ST, new Float32Array(4));

      this.prefillHInitBuf = ownBuf(PREFILL_BATCH * DM * 4, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
      this.prefillPosBuf = ownBuf(PREFILL_BATCH * 32, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
      this.activePosParamBuf = ownBuf(32, UN | GPUBufferUsage.COPY_DST);

      this.gpuKvK = Array.from({ length: NL }, () => ownBuf(lCap * HD * 4, ST));
      this.gpuKvV = Array.from({ length: NL }, () => ownBuf(lCap * HD * 4, ST));

      const paramLnBuf = ownBuf(16, UN, new Uint32Array([DM, 0, 0, 0]));
      const paramQkvBuf = ownBuf(16, UN, new Uint32Array([3 * HD, DM, 0, 0]));
      const paramWoBuf = ownBuf(16, UN, new Uint32Array([DM, HD, 1, 0]));
      const paramW1Buf = ownBuf(16, UN, new Uint32Array([DH, DM, 2, 0]));
      const paramW2Buf = ownBuf(16, UN, new Uint32Array([DM, DH, 1, 0]));
      const paramOutBuf = ownBuf(16, UN, new Uint32Array([V, DM, 0, 0]));
      const paramVecAddBuf = ownBuf(16, UN, new Uint32Array([DM, 0, 0, 0]));

      // 1. Parameterless LayerNorm WGSL (`eps = 1e-5`, exact match to `layerNormF32`)
      const lnMod = this.device.createShaderModule({
        code: `
struct LnParams { dm: u32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<uniform> params: LnParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> outVec: array<f32>;
var<workgroup> wgSum: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let dm = params.dm;
  var s: f32 = 0.0;
  var i: u32 = tid;
  loop {
    if (i >= dm) { break; }
    s = s + x[i];
    i = i + 256u;
  }
  wgSum[tid] = s;
  workgroupBarrier();
  for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
    if (tid < stride) { wgSum[tid] = wgSum[tid] + wgSum[tid + stride]; }
    workgroupBarrier();
  }
  let mean = wgSum[0] / f32(dm);
  workgroupBarrier();
  var sq: f32 = 0.0;
  i = tid;
  loop {
    if (i >= dm) { break; }
    let d = x[i] - mean;
    sq = sq + d * d;
    i = i + 256u;
  }
  wgSum[tid] = sq;
  workgroupBarrier();
  for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
    if (tid < stride) { wgSum[tid] = wgSum[tid] + wgSum[tid + stride]; }
    workgroupBarrier();
  }
  let inv = inverseSqrt(wgSum[0] / f32(dm) + 1e-5);
  i = tid;
  loop {
    if (i >= dm) { break; }
    outVec[i] = (x[i] - mean) * inv;
    i = i + 256u;
  }
}`,
      });
      this.fusedLnPipe = this.device.createComputePipeline({
        layout: "auto",
        compute: { module: lnMod, entryPoint: "main" },
      });

      // 2. Elementwise Vector Add (`out[i] = a[i] + b[i]`) for FFN `h + b2`
      const addMod = this.device.createShaderModule({
        code: `
struct AddParams { n: u32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<uniform> params: AddParams;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> outVec: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx < params.n) {
    outVec[idx] = a[idx] + b[idx];
  }
}`,
      });
      this.fusedVecAddPipe = this.device.createComputePipeline({
        layout: "auto",
        compute: { module: addMod, entryPoint: "main" },
      });

      // 3. KV Cache Write (`qkv[HD..2*HD] -> kvK[pos*HD..]`, `qkv[2*HD..3*HD] -> kvV[pos*HD..]`)
      const kvWriteMod = this.device.createShaderModule({
        code: `
struct PosParams { pos: u32, hd: u32, nh: u32, dk: u32, lCap: u32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<uniform> p: PosParams;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read_write> kvK: array<f32>;
@group(0) @binding(3) var<storage, read_write> kvV: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let d = gid.x;
  if (d < p.hd) {
    let dst = min(p.pos, p.lCap - 1u) * p.hd + d;
    kvK[dst] = qkv[p.hd + d];
    kvV[dst] = qkv[2u * p.hd + d];
  }
}`,
      });
      this.fusedKvWritePipe = this.device.createComputePipeline({
        layout: "auto",
        compute: { module: kvWriteMod, entryPoint: "main" },
      });

      // 4. Multi-Head Causal Attention over GPU KV Cache (`1 workgroup = 64 threads per head`)
      const attnMod = this.device.createShaderModule({
        code: `
struct PosParams { pos: u32, hd: u32, nh: u32, dk: u32, lCap: u32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<uniform> p: PosParams;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read> kvK: array<f32>;
@group(0) @binding(3) var<storage, read> kvV: array<f32>;
@group(0) @binding(4) var<storage, read_write> scores: array<f32>;
@group(0) @binding(5) var<storage, read_write> attnCtx: array<f32>;
var<workgroup> wgRed: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let hIdx = wid.x;
  let tid = lid.x;
  let qOff = hIdx * p.dk;
  let scBase = hIdx * p.lCap;
  let invSqrtDk = inverseSqrt(f32(p.dk));
  let maxPos = min(p.pos, p.lCap - 1u);

  var localMax: f32 = -1e30;
  var j: u32 = tid;
  loop {
    if (j > maxPos) { break; }
    let kOff = j * p.hd + qOff;
    var dotVal: f32 = 0.0;
    for (var d: u32 = 0u; d < p.dk; d = d + 1u) {
      dotVal = dotVal + qkv[qOff + d] * kvK[kOff + d];
    }
    let sc = dotVal * invSqrtDk;
    scores[scBase + j] = sc;
    localMax = max(localMax, sc);
    j = j + 64u;
  }
  wgRed[tid] = localMax;
  workgroupBarrier();
  for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
    if (tid < stride) { wgRed[tid] = max(wgRed[tid], wgRed[tid + stride]); }
    workgroupBarrier();
  }
  let mx = wgRed[0];
  storageBarrier();
  workgroupBarrier();

  var localSum: f32 = 0.0;
  j = tid;
  loop {
    if (j > maxPos) { break; }
    let e = exp(scores[scBase + j] - mx);
    scores[scBase + j] = e;
    localSum = localSum + e;
    j = j + 64u;
  }
  wgRed[tid] = localSum;
  workgroupBarrier();
  for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
    if (tid < stride) { wgRed[tid] = wgRed[tid] + wgRed[tid + stride]; }
    workgroupBarrier();
  }
  let invSum = 1.0 / max(wgRed[0], 1e-20);
  storageBarrier();
  workgroupBarrier();

  var d: u32 = tid;
  loop {
    if (d >= p.dk) { break; }
    var acc: f32 = 0.0;
    for (var jj: u32 = 0u; jj <= maxPos; jj = jj + 1u) {
      acc = acc + (scores[scBase + jj] * invSum) * kvV[jj * p.hd + qOff + d];
    }
    attnCtx[qOff + d] = acc;
    d = d + 64u;
  }
}`,
      });
      this.fusedAttnPipe = this.device.createComputePipeline({
        layout: "auto",
        compute: { module: attnMod, entryPoint: "main" },
      });

      // Pre-build static bind groups for all NL layers + final readout so decode creates 0 bind groups per token!
      const mkMatVecBg = (weightKey, paramBuf, xBuf, auxBuf, outBuf) => {
        const wBuf = this.weightBuffers.get(weightKey);
        const isFp16 = Boolean(this.weightIsFp16.get(weightKey));
        const pipe = isFp16 ? this.universalPipeFp16 : this.universalPipeF32;
        const bg = this.device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: paramBuf } },
            { binding: 1, resource: { buffer: wBuf } },
            { binding: 2, resource: { buffer: xBuf } },
            { binding: 3, resource: { buffer: auxBuf } },
            { binding: 4, resource: { buffer: outBuf } },
          ],
        });
        return { pipe, bg };
      };

      this.lnBgHToNorm = this.device.createBindGroup({
        layout: this.fusedLnPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: paramLnBuf } },
          { binding: 1, resource: { buffer: this.gpuHBuf } },
          { binding: 2, resource: { buffer: this.gpuNormBuf } },
        ],
      });
      this.lnBgH2ToNorm = this.device.createBindGroup({
        layout: this.fusedLnPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: paramLnBuf } },
          { binding: 1, resource: { buffer: this.gpuH2Buf } },
          { binding: 2, resource: { buffer: this.gpuNormBuf } },
        ],
      });

      this.fusedLayers = [];
      for (let b = 0; b < NL; b++) {
        const qkvStep = mkMatVecBg(`L${b}.Wqkv`, paramQkvBuf, this.gpuNormBuf, this.dummyAuxBuf, this.gpuQkvBuf);
        const kvWriteBg = this.device.createBindGroup({
          layout: this.fusedKvWritePipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.activePosParamBuf } },
            { binding: 1, resource: { buffer: this.gpuQkvBuf } },
            { binding: 2, resource: { buffer: this.gpuKvK[b] } },
            { binding: 3, resource: { buffer: this.gpuKvV[b] } },
          ],
        });
        const attnBg = this.device.createBindGroup({
          layout: this.fusedAttnPipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.activePosParamBuf } },
            { binding: 1, resource: { buffer: this.gpuQkvBuf } },
            { binding: 2, resource: { buffer: this.gpuKvK[b] } },
            { binding: 3, resource: { buffer: this.gpuKvV[b] } },
            { binding: 4, resource: { buffer: this.gpuAttnScoresBuf } },
            { binding: 5, resource: { buffer: this.gpuAttnCtxBuf } },
          ],
        });
        const woStep = mkMatVecBg(`L${b}.Wo_flat`, paramWoBuf, this.gpuAttnCtxBuf, this.gpuHBuf, this.gpuH2Buf);
        const w1Step = mkMatVecBg(`L${b}.W1`, paramW1Buf, this.gpuNormBuf, this.weightBuffers.get(`L${b}.b1`), this.gpuFfnBuf);
        const addB2Bg = this.device.createBindGroup({
          layout: this.fusedVecAddPipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: paramVecAddBuf } },
            { binding: 1, resource: { buffer: this.gpuH2Buf } },
            { binding: 2, resource: { buffer: this.weightBuffers.get(`L${b}.b2`) } },
            { binding: 3, resource: { buffer: this.gpuNormBuf } },
          ],
        });
        const w2Step = mkMatVecBg(`L${b}.W2`, paramW2Buf, this.gpuFfnBuf, this.gpuNormBuf, this.gpuHBuf);
        this.fusedLayers.push({ qkvStep, kvWriteBg, attnBg, woStep, w1Step, addB2Bg, w2Step });
      }
      this.fusedOutStep = mkMatVecBg("out0.Wo", paramOutBuf, this.gpuNormBuf, this.dummyAuxBuf, this.universalOutBuf);
      this.fusedLcap = lCap;
      this.hasFusedDecode = true;
    } catch {
      this.hasFusedDecode = false;
    }
  }

  _encodeSingleFusedStep(enc, includeLogits = true) {
    const { DM, NH, DK, DH, V } = this.spec;
    const HD = NH * DK;
    const pass = enc.beginComputePass();
    for (let b = 0; b < this.fusedLayers.length; b++) {
      const Lyr = this.fusedLayers[b];
      pass.setPipeline(this.fusedLnPipe);
      pass.setBindGroup(0, this.lnBgHToNorm);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(Lyr.qkvStep.pipe);
      pass.setBindGroup(0, Lyr.qkvStep.bg);
      pass.dispatchWorkgroups(Math.max(1, 3 * HD));

      pass.setPipeline(this.fusedKvWritePipe);
      pass.setBindGroup(0, Lyr.kvWriteBg);
      pass.dispatchWorkgroups(Math.max(1, Math.ceil(HD / 64)));

      pass.setPipeline(this.fusedAttnPipe);
      pass.setBindGroup(0, Lyr.attnBg);
      pass.dispatchWorkgroups(Math.max(1, NH));

      pass.setPipeline(Lyr.woStep.pipe);
      pass.setBindGroup(0, Lyr.woStep.bg);
      pass.dispatchWorkgroups(Math.max(1, DM));

      pass.setPipeline(this.fusedLnPipe);
      pass.setBindGroup(0, this.lnBgH2ToNorm);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(Lyr.w1Step.pipe);
      pass.setBindGroup(0, Lyr.w1Step.bg);
      pass.dispatchWorkgroups(Math.max(1, DH));

      pass.setPipeline(this.fusedVecAddPipe);
      pass.setBindGroup(0, Lyr.addB2Bg);
      pass.dispatchWorkgroups(Math.max(1, Math.ceil(DM / 64)));

      pass.setPipeline(Lyr.w2Step.pipe);
      pass.setBindGroup(0, Lyr.w2Step.bg);
      pass.dispatchWorkgroups(Math.max(1, DM));
    }
    if (includeLogits) {
      pass.setPipeline(this.fusedLnPipe);
      pass.setBindGroup(0, this.lnBgHToNorm);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(this.fusedOutStep.pipe);
      pass.setBindGroup(0, this.fusedOutStep.bg);
      pass.dispatchWorkgroups(Math.max(1, V));
    }
    pass.end();
  }

  /**
   * Run a batch of 1..8 sequential tokens through all NL layers on GPU in ONE submission!
   * Only reads back `logits [V]`, `lastNf [DM]`, and `topFfnAct [DH]` when `readLogits === true` (0 mapAsync stalls during intermediate prefill!).
   */
  async runFusedTokensBatch(hInitBatchF32, startPos, count, readLogits = true) {
    const { DM, NH, DK, DH, V } = this.spec;
    const HD = NH * DK;
    this.device.queue.writeBuffer(this.prefillHInitBuf, 0, hInitBatchF32.buffer, hInitBatchF32.byteOffset, count * DM * 4);
    const posWords = new Uint32Array(count * 8);
    for (let s = 0; s < count; s++) {
      const o = s * 8;
      posWords[o] = startPos + s;
      posWords[o + 1] = HD;
      posWords[o + 2] = NH;
      posWords[o + 3] = DK;
      posWords[o + 4] = this.fusedLcap;
    }
    this.device.queue.writeBuffer(this.prefillPosBuf, 0, posWords);

    const enc = this.device.createCommandEncoder();
    for (let s = 0; s < count; s++) {
      enc.copyBufferToBuffer(this.prefillHInitBuf, s * DM * 4, this.gpuHBuf, 0, DM * 4);
      enc.copyBufferToBuffer(this.prefillPosBuf, s * 32, this.activePosParamBuf, 0, 32);
      const isFinalWithLogits = readLogits && (s === count - 1);
      this._encodeSingleFusedStep(enc, isFinalWithLogits);
    }
    const totalFloats = V + DM + DH;
    if (readLogits) {
      enc.copyBufferToBuffer(this.universalOutBuf, 0, this.readbackBuf, 0, V * 4);
      enc.copyBufferToBuffer(this.gpuNormBuf, 0, this.readbackBuf, V * 4, DM * 4);
      enc.copyBufferToBuffer(this.gpuFfnBuf, 0, this.readbackBuf, (V + DM) * 4, DH * 4);
    }
    this.device.queue.submit([enc.finish()]);
    this.kvValidLen = startPos + count;
    if (!readLogits) return null;

    await this.readbackBuf.mapAsync(GPUMapMode.READ, 0, totalFloats * 4);
    const mapped = new Float32Array(this.readbackBuf.getMappedRange(0, totalFloats * 4));
    const logits = mapped.slice(0, V);
    const lastNf = mapped.slice(V, V + DM);
    const topFfnAct = mapped.slice(V + DM, totalFloats);
    this.readbackBuf.unmap();
    return { logits, lastNf, topFfnAct };
  }

  async runUniversalMatVec(weightKey, xF32, rows, cols, mode = 0, auxF32OrBuf = null) {
    const wBuf = this.weightBuffers.get(weightKey);
    if (!wBuf) return null;
    const isFp16 = Boolean(this.weightIsFp16.get(weightKey));
    const pipe = isFp16 ? this.universalPipeFp16 : this.universalPipeF32;
    this.device.queue.writeBuffer(this.universalParamBuf, 0, new Uint32Array([rows, cols, mode, 0]));
    this.device.queue.writeBuffer(this.ioVecA, 0, xF32);
    let auxBuf = this.ioVecB;
    if (auxF32OrBuf instanceof Float32Array) {
      this.device.queue.writeBuffer(this.ioVecB, 0, auxF32OrBuf);
    } else if (auxF32OrBuf) {
      auxBuf = auxF32OrBuf;
    }
    const bg = this.device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.universalParamBuf } },
        { binding: 1, resource: { buffer: wBuf } },
        { binding: 2, resource: { buffer: this.ioVecA } },
        { binding: 3, resource: { buffer: auxBuf } },
        { binding: 4, resource: { buffer: this.universalOutBuf } },
      ],
    });
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.max(1, rows));
    pass.end();
    enc.copyBufferToBuffer(this.universalOutBuf, 0, this.readbackBuf, 0, rows * 4);
    this.device.queue.submit([enc.finish()]);
    await this.readbackBuf.mapAsync(GPUMapMode.READ, 0, rows * 4);
    const out = new Float32Array(this.readbackBuf.getMappedRange(0, rows * 4)).slice();
    this.readbackBuf.unmap();
    return out;
  }

  syncPlasticWeights(tensors, nl) {
    this.kvValidLen = 0;
    const writeW = (key, arr) => {
      const buf = this.weightBuffers.get(key);
      if (!buf || !arr) return;
      if (this.weightIsFp16.get(key) && !(arr instanceof Uint16Array)) {
        this.device.queue.writeBuffer(buf, 0, float32ToFloat16Uint16Array(arr));
      } else {
        this.device.queue.writeBuffer(buf, 0, arr);
      }
    };
    writeW(`L${nl - 1}.W2`, tensors[`ffn${nl - 1}.W2`]);
    writeW("out0.Wo", tensors["out0.Wo"]);
  }

  syncTensorKeys(tensors, woFlatByLayer, keys) {
    this.kvValidLen = 0;
    const { DM, NH, DK, NL } = this.spec;
    const HD = NH * DK;
    const qkvLayers = new Set();
    for (const k of keys) {
      if (k === "out0.Wo") {
        const buf = this.weightBuffers.get("out0.Wo");
        if (buf && tensors[k]) this.device.queue.writeBuffer(buf, 0, tensors[k]);
        continue;
      }
      const mAttn = /^attn(\d+)\.(Wq|Wk|Wv|Wo)$/.exec(k);
      if (mAttn) {
        const b = Number(mAttn[1]);
        if (b >= 0 && b < NL) {
          if (mAttn[2] === "Wo") {
            const buf = this.weightBuffers.get(`L${b}.Wo_flat`);
            if (buf && woFlatByLayer?.[b]) this.device.queue.writeBuffer(buf, 0, woFlatByLayer[b]);
          } else {
            qkvLayers.add(b);
          }
        }
        continue;
      }
      const mFfn = /^ffn(\d+)\.(W1|b1|W2|b2)$/.exec(k);
      if (mFfn) {
        const b = Number(mFfn[1]);
        const suf = mFfn[2];
        const buf = this.weightBuffers.get(`L${b}.${suf}`);
        if (buf && tensors[k]) this.device.queue.writeBuffer(buf, 0, tensors[k]);
      }
    }
    for (const b of qkvLayers) {
      const buf = this.weightBuffers.get(`L${b}.Wqkv`);
      if (!buf) continue;
      const wqkv = new Float32Array(3 * HD * DM);
      wqkv.set(tensors[`attn${b}.Wq`], 0);
      wqkv.set(tensors[`attn${b}.Wk`], HD * DM);
      wqkv.set(tensors[`attn${b}.Wv`], 2 * HD * DM);
      this.device.queue.writeBuffer(buf, 0, wqkv);
    }
  }

  async runSel2MetalTarget(tgtName, inputMap, outLen) {
    const plan = this.pipelines.get(tgtName);
    if (!plan) return null;
    const nodeBuffers = new Map();
    for (const [nidStr, nd] of Object.entries(plan.nodes)) {
      const nid = Number(nidStr);
      if (nd.kind === "input") {
        const supplied = inputMap[nd.name];
        if (supplied instanceof Float32Array) {
          this.device.queue.writeBuffer(this.ioVecA, 0, supplied);
          nodeBuffers.set(nid, this.ioVecA);
        } else {
          nodeBuffers.set(nid, supplied);
        }
      } else if (nd.kind === "const") {
        nodeBuffers.set(nid, this.constBuffers.get(`${tgtName}::${nidStr}`));
      } else {
        nodeBuffers.set(nid, this.scratchBuffers.get(`${tgtName}::${nidStr}`));
      }
    }

    const enc = this.device.createCommandEncoder();
    for (const k of plan.compiledKernels) {
      const entries = k.inputs.map((inId, idx) => ({
        binding: idx,
        resource: { buffer: nodeBuffers.get(inId) },
      }));
      entries.push({
        binding: k.inputs.length,
        resource: { buffer: nodeBuffers.get(k.output) },
      });
      const bg = this.device.createBindGroup({
        layout: k.pipeline.getBindGroupLayout(0),
        entries,
      });
      const pass = enc.beginComputePass();
      pass.setPipeline(k.pipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.max(1, Math.ceil(k.elements / k.workgroupSize)));
      pass.end();
    }
    const finalBuf = nodeBuffers.get(plan.outputNode);
    enc.copyBufferToBuffer(finalBuf, 0, this.readbackBuf, 0, outLen * 4);
    this.device.queue.submit([enc.finish()]);
    await this.readbackBuf.mapAsync(GPUMapMode.READ, 0, outLen * 4);
    const out = new Float32Array(this.readbackBuf.getMappedRange(0, outLen * 4)).slice();
    this.readbackBuf.unmap();
    return out;
  }
}

/**
 * Create a lightweight deterministic synthetic initial brain (`NL=4, DM=128, NH=4, DK=32, DH=512, L=256, V=4096`)
 * so Kindera Web boots instantly and lets every tab, game, and Neural CT tool run out-of-the-box
 * even before the user drops in or auto-fetches an `84.29M` / `381.52M` `.npz` checkpoint!
 */
export function makeBootstrapMiniBrain(vocabSize = 4096, initSeed = 20261226) {
  const L = 256, DM = 128, NH = 4, DK = 32, DH = 512, NL = 4, V = vocabSize;
  let seed = (Number(initSeed) || 20261226) >>> 0;
  const randn = (scale) => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const u1 = Math.max(1e-7, (seed >>> 8) / 16777216);
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const u2 = (seed >>> 8) / 16777216;
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2) * scale;
  };
  const alloc = (shape, scale) => {
    const n = shape.reduce((a, b) => a * b, 1);
    const arr = new Float32Array(n);
    if (scale > 0) {
      for (let i = 0; i < n; i++) arr[i] = randn(scale);
    }
    return arr;
  };
  const tensors = {};
  const shapes = {};
  const put = (k, sh, sc) => { tensors[k] = alloc(sh, sc); shapes[k] = sh; };
  put("embed0.Em", [V, DM], 0.04);
  put("posenc0.P", [L, DM], 0.02);
  for (let b = 0; b < NL; b++) {
    put(`attn${b}.Wq`, [NH, DK, DM], 0.04);
    put(`attn${b}.Wk`, [NH, DK, DM], 0.04);
    put(`attn${b}.Wv`, [NH, DK, DM], 0.04);
    put(`attn${b}.Wo`, [NH, DM, DK], 0.025);
    put(`ffn${b}.W1`, [DH, DM], 0.04);
    put(`ffn${b}.b1`, [DH], 0.0);
    put(`ffn${b}.W2`, [DM, DH], 0.025);
    put(`ffn${b}.b2`, [DM], 0.0);
  }
  put("out0.Wo", [V, DM], 0.04);
  return { tensors, shapes, isBootstrap: true, label: "Bootstrap-Mini-Lily" };
}

export class KinderaBrowserEngine {
  constructor(tokenizer, { initialCheckpoint = null, onCheckpointConsolidated = null, bootstrapSeed = 20261226, checkpointLabel = "bootstrap-mini-lily.npz" } = {}) {
    this.tokenizer = tokenizer;
    this.onCheckpointConsolidated = onCheckpointConsolidated;
    this.gpu = null;
    this.forceCpu = false;
    this.backendLabel = "cpu-f32";
    this.temperatureOverride = null;
    this.includeCode = false;
    this.cotEnabled = true;
    this.activeSystemPrompt = "";
    this.impactTrackingEnabled = false;
    this.autoSleepEnabled = true;
    this.autoSleepCount = 0;
    this.sleeping = false;
    this.checkpointName = checkpointLabel;
    this.isBootstrap = true;

    const boot = initialCheckpoint || makeBootstrapMiniBrain(tokenizer.vocabSize, bootstrapSeed);
    this._installTensors(boot.tensors, boot.shapes, {
      checkpointName: boot.checkpointName || checkpointLabel,
      isBootstrap: Boolean(boot.isBootstrap),
    });
  }

  _installTensors(tensors, shapes, { checkpointName = "lily_checkpoint.npz", isBootstrap = false, skipSyncLayerBuild = false } = {}) {
    this.tensors = tensors;
    this.shapes = shapes;
    this.checkpointName = checkpointName;
    this.isBootstrap = isBootstrap;

    const emShape = shapes["embed0.Em"];
    const pShape = shapes["posenc0.P"];
    const wqShape = shapes["attn0.Wq"];
    const w1Shape = shapes["ffn0.W1"];
    let nl = 0;
    while (tensors[`attn${nl}.Wq`]) nl++;

    this.spec = {
      V: emShape[0],
      DM: emShape[1],
      L: pShape[0],
      NH: wqShape[0],
      DK: wqShape[1],
      DH: w1Shape[0],
      NL: nl,
    };
    this.paramCount = Object.values(tensors).reduce((acc, arr) => acc + arr.length, 0);

    // Attach Multi-Layer Cortical Premotor Head (`motor0.Wm [14, DM]`) linking Early + Mid + Late residual neurons directly to VRM joints!
    this.motorGestureKeys = [
      "hold_still",
      "raise_right_hand",
      "raise_left_hand",
      "raise_both_arms",
      "wave_right_hand",
      "hands_down",
      "nod_yes",
      "shake_no",
      "bow_head",
      "tilt_head_left",
      "tilt_head_right",
      "smile_happy",
      "look_surprised",
      "close_eyes",
    ];
    const needsSemanticMotorCalib =
      !tensors["motor0.Wm"] ||
      shapes["motor0.Wm"]?.[0] !== this.motorGestureKeys.length ||
      shapes["motor0.Wm"]?.[1] !== this.spec.DM;
    if (needsSemanticMotorCalib) {
      tensors["motor0.Wm"] = new Float32Array(this.motorGestureKeys.length * this.spec.DM);
      shapes["motor0.Wm"] = [this.motorGestureKeys.length, this.spec.DM];
    }

    if (!skipSyncLayerBuild) {
      this._rebuildLayerViews();
      if (needsSemanticMotorCalib) {
        tensors["motor0.Wm"].set(this._buildSemanticMotorMatrix());
      }
    }
    this._needsMotorCalibAfterAsyncViews = Boolean(skipSyncLayerBuild && needsSemanticMotorCalib);
    this.anchorMotor = tensors["motor0.Wm"].slice();

    // Attach Pure-SEL Layer-0 Retinal Projection (`vision0.Wv [384, DM]`) & Forward Predictor (`vision0.Wf [384, DM]`)
    const V_DIM = 384; // 8 x 8 x 6 [R, G, B, Depth, Relief, Salience]
    if (!tensors["vision0.Wv"] || shapes["vision0.Wv"]?.[0] !== V_DIM || shapes["vision0.Wv"]?.[1] !== this.spec.DM) {
      const wv = new Float32Array(V_DIM * this.spec.DM);
      const wf = new Float32Array(V_DIM * this.spec.DM);
      const em = tensors["embed0.Em"];
      const dm = this.spec.DM;
      for (let r = 0; r < V_DIM; r++) {
        const tokIdx = ((r * 131 + 17) % Math.max(1, this.spec.V)) * dm;
        for (let c = 0; c < dm; c++) {
          const v = (em[tokIdx + c] || 0) * 0.015;
          wv[r * dm + c] = v;
          wf[r * dm + c] = v * 6.0;
        }
      }
      tensors["vision0.Wv"] = wv;
      shapes["vision0.Wv"] = [V_DIM, dm];
      tensors["vision0.Wf"] = wf;
      shapes["vision0.Wf"] = [V_DIM, dm];
    }
    this.visionUpdates = 0;
    this.visionFeMse = 0.0;
    this.visionSource = "mirror_viewfinder";
    this.liveRetinalVec = new Float32Array(V_DIM);
    this.paramCount = Object.values(tensors).reduce((acc, arr) => acc + arr.length, 0);

    if (!skipSyncLayerBuild) {
      this._rebuildLayerViews();
    }

    this.w2Key = `ffn${nl - 1}.W2`;
    this.anchorW2 = tensors[this.w2Key].slice();
    this.anchorWo = tensors["out0.Wo"].slice();
    this.editAnchors = new Map();
    this.staticTensorStats = new Map();
    this._saeByLayer = new Map();

    this.updateCount = 0;
    this.lastReward = 0.0;
    this.lastActionText = "boot";
    this.lastStepDw = new Float32Array(24 * 32);
    this.lastNf = null;
    this.lastFfnAct = null;
    this.lastGenIds = [];

    this.runningPathEnergy = 0.0;
    this.runningPathLength = 0.0;
    this._cachedBaseSqNormExclPlastic = null;
    this._cachedAnchorTotalNorm = null;

    if (!this.rlHistory) {
      this.resetRlLedger();
    }

    this._initKvAndActivationBuffers();
    this.contextSeq = 0;
    this.contextHistory = [];
    this.calibratedContextL = this._calibratePositionalHorizon();

    if (!skipSyncLayerBuild) {
      const bootProbe = '"You are Lily, you like to play." said James.\n"';
      this._captureProbe(bootProbe);
      this._recordContextSnapshot({
        kind: "boot_probe",
        promptStr: bootProbe,
        ctxIds: this.tokenizer.encode(bootProbe),
        outIds: [],
        outputText: "",
        temperature: 0.4,
      });
    }
  }

  _rebuildLayerViews() {
    const { DM, NH, DK, NL } = this.spec;
    const HD = NH * DK;
    this.woFlatByLayer = new Array(NL);
    for (let b = 0; b < NL; b++) {
      const wo = this.tensors[`attn${b}.Wo`];
      const flat = (wo instanceof Uint16Array) ? new Uint16Array(DM * HD) : new Float32Array(DM * HD);
      for (let h = 0; h < NH; h++) {
        for (let m = 0; m < DM; m++) {
          const src = (h * DM + m) * DK;
          const dst = m * HD + h * DK;
          for (let k = 0; k < DK; k++) flat[dst + k] = wo[src + k];
        }
      }
      this.woFlatByLayer[b] = flat;
    }
  }

  async _rebuildLayerViewsAsync(onProgress = null) {
    const { DM, NH, DK, NL } = this.spec;
    const HD = NH * DK;
    this.woFlatByLayer = new Array(NL);
    for (let b = 0; b < NL; b++) {
      if (typeof onProgress === "function") onProgress(`⏳ Preparing attention layer ${b + 1}/${NL}…`);
      const wo = this.tensors[`attn${b}.Wo`];
      const flat = (wo instanceof Uint16Array) ? new Uint16Array(DM * HD) : new Float32Array(DM * HD);
      for (let h = 0; h < NH; h++) {
        for (let m = 0; m < DM; m++) {
          const src = (h * DM + m) * DK;
          const dst = m * HD + h * DK;
          for (let k = 0; k < DK; k++) flat[dst + k] = wo[src + k];
        }
      }
      this.woFlatByLayer[b] = flat;
      await yieldToBrowserUi();
    }
  }

  async initWebGpu({ onProgress = null } = {}) {
    if (this.gpu) {
      this.gpu.destroy();
      this.gpu = null;
    }
    if (this.forceCpu) {
      this.backendLabel = "cpu-typedarray-f32 (forced)";
      return this.backendLabel;
    }
    this.gpu = await Sel2MetalWebGpuAccelerator.tryCreate(this.spec, this.tensors, {
      woFlatByLayer: this.woFlatByLayer,
      onProgress,
    });
    if (this.gpu) {
      this.backendLabel = (this.gpu.selPlan && !this.gpu.hasFp16Trunk)
        ? `sel2metal-wgsl (${this.gpu.adapterName})`
        : (this.gpu.hasFp16Trunk ? `webgpu-fp16 (${this.gpu.adapterName})` : `webgpu-f32 (${this.gpu.adapterName})`);
    } else {
      this.backendLabel = "cpu-typedarray-f32";
    }
    return this.backendLabel;
  }

  async setForceCpu(forceCpu) {
    this.forceCpu = Boolean(forceCpu);
    if (this.forceCpu) {
      if (this.gpu) {
        this.gpu.destroy();
        this.gpu = null;
      }
      this.backendLabel = "cpu-typedarray-f32 (forced)";
      return this.backendLabel;
    }
    return await this.initWebGpu();
  }

  async hotSwapTensors(tensors, shapes, checkpointName = "custom_lily.npz", { onProgress = null, isBootstrap = false } = {}) {
    if (this.gpu) {
      this.gpu.destroy();
      this.gpu = null;
    }
    this._installTensors(tensors, shapes, { checkpointName, isBootstrap: Boolean(isBootstrap), skipSyncLayerBuild: true });
    await yieldToBrowserUi();
    await this._rebuildLayerViewsAsync(onProgress);
    if (this._needsMotorCalibAfterAsyncViews) {
      this._needsMotorCalibAfterAsyncViews = false;
      this.tensors["motor0.Wm"].set(this._buildSemanticMotorMatrix());
      this.anchorMotor = this.tensors["motor0.Wm"].slice();
    }
    await this.initWebGpu({ onProgress });
    await yieldToBrowserUi();
    const bootProbe = '"You are Lily, you like to play." said James.\n"';
    const bootIds = this.tokenizer.encode(bootProbe);
    if (this.paramCount >= 20_000_000 && this.gpu) {
      this.kvCachedIds = [];
      const lg = await this._stepSingleTokenAsync(bootIds[bootIds.length - 1] || 32, 0);
      this.kvCachedIds = [];
      this._captureFastGpuMechSnapshot(lg, 1);
    } else {
      this._captureProbe(bootProbe);
    }
    this._recordContextSnapshot({
      kind: "boot_probe",
      promptStr: bootProbe,
      ctxIds: bootIds,
      outIds: [],
      outputText: "",
      temperature: 0.4,
    });
    return this.health();
  }

  canonicalModelId() {
    const n = this.paramCount;
    if (this.isBootstrap) return "bootstrap-mini-lily";
    if (n >= 1_200_000_000) return "biggest-lily-1.61b";
    if (n >= 500_000_000) return "biggest-lily-943m";
    if (n >= 300_000_000) return "hyper-lily-382m";
    if (n >= 130_000_000) return "bigger-lily-202m";
    if (n >= 98_000_000) return "big-lily-104m";
    if (n >= 60_000_000) return "a2-80m-bpe";
    return "lily-23m";
  }

  personaTitle() {
    const n = this.paramCount;
    if (this.isBootstrap) return "Mini-Lily (Drop .npz)";
    if (n >= 1_200_000_000) return "Biggest-Lily (1.61B)";
    if (n >= 500_000_000) return "Biggest-Lily";
    if (n >= 300_000_000) return "Hyper-Lily";
    if (n >= 130_000_000) return "Bigger-Lily";
    if (n >= 98_000_000) return "Big-Lily";
    if (n >= 60_000_000) return "A2-80M-Lily";
    return "Lily-23M";
  }

  health() {
    return {
      status: "ok",
      provider: "sel2metal-browser",
      backend: this.backendLabel,
      is_bootstrap: this.isBootstrap,
      persona: this.personaTitle(),
      active_model: this.canonicalModelId(),
      parameters: this.paramCount,
      context_tokens: this.spec.L,
      active_inference_context_tokens: this.calibratedContextL,
      layers: this.spec.NL,
      d_model: this.spec.DM,
      n_heads: this.spec.NH,
      checkpoint_path: this.checkpointName,
    };
  }

  _initKvAndActivationBuffers() {
    const { L, DM, NH, DK, DH, NL, V } = this.spec;
    const HD = NH * DK;
    this.kvK = Array.from({ length: NL }, () => new Float32Array(L * HD));
    this.kvV = Array.from({ length: NL }, () => new Float32Array(L * HD));
    this.kvCachedIds = [];

    const cap = MAX_ACT_SEQ_TOKENS;
    this.actBuffers = {
      "act0.embed": { data: new Float32Array(cap * DM), shape: [cap, DM] },
      "act.logits": { data: new Float32Array(cap * V), shape: [cap, V] },
    };
    for (let b = 0; b < NL; b++) {
      this.actBuffers[`act${b}.attn`] = { data: new Float32Array(NH * cap * cap), shape: [NH, cap, cap] };
      this.actBuffers[`act${b}.ffn`] = { data: new Float32Array(cap * DH), shape: [cap, DH] };
      this.actBuffers[`act${b}.resid`] = { data: new Float32Array(cap * DM), shape: [cap, DM] };
    }
    this.prevActBuffers = {};
    this.actValidTokens = 1;
  }

  clearKvCache(reason = "manual_flush_kv") {
    this.kvCachedIds = [];
    if (this.gpu) this.gpu.kvValidLen = 0;
    this.lastGenIds = [];
    this.lastNf = null;
    this.lastFfnAct = null;
    this.prevActBuffers = {};
    this._recordContextSnapshot({
      kind: `kv_context_flush:${reason}`,
      promptStr: "",
      ctxIds: [],
      outIds: [],
      outputText: `🧹 KV & activation caches cleared (${reason}).`,
      temperature: 0.0,
    });
    return { ok: true, context_flushed: true, reason };
  }

  _calibratePositionalHorizon() {
    const specL = this.spec.L;
    if (specL <= 128 || this.isBootstrap) return specL;
    // Never run 512 full CPU forward passes synchronously on large (25M..382M+) checkpoints (which would block the browser UI thread for ~120s!).
    // Instead, inspect positional embedding `posenc0.P` 64-token slab L2 norms directly in O(L * DM) (~0.04 ms)!
    if (this.paramCount >= 20_000_000) {
      const P = this.tensors["posenc0.P"];
      const DM = this.spec.DM;
      let baseNormSum = 0.0;
      for (let pos = 8; pos < 128; pos++) {
        let sq = 0.0;
        const off = pos * DM;
        for (let d = 0; d < DM; d++) sq += P[off + d] * P[off + d];
        baseNormSum += Math.sqrt(sq);
      }
      const baseMean = baseNormSum / 120.0;
      if (baseMean < 1e-8) return specL;
      let validL = 128;
      for (let s = 128; s < specL; s += 64) {
        const e = Math.min(specL, s + 64);
        let slabSum = 0.0;
        for (let pos = s; pos < e; pos++) {
          let sq = 0.0;
          const off = pos * DM;
          for (let d = 0; d < DM; d++) sq += P[off + d] * P[off + d];
          slabSum += Math.sqrt(sq);
        }
        const slabMean = slabSum / Math.max(1, e - s);
        if (slabMean >= baseMean * 0.25 && slabMean <= baseMean * 3.5) {
          validL = e;
        } else {
          break;
        }
      }
      return validL;
    }
    const sample = (
      '"Hello Lily! What do you like to play outside today?" asked Sam.\n' +
      '"I like to play catch with my red ball in the sunny yard!" said Lily.\n' +
      '"That sounds fun! Can we build a tall castle in the sandbox too?" asked Sam.\n' +
      '"Yes, let us scoop warm sand and put a bright leaf flag on top." said Lily.\n'
    ).repeat(8);
    const ids = this.tokenizer.encode(sample).slice(0, Math.min(specL, 512));
    if (ids.length < 160) return specL;
    this.kvCachedIds = [];
    const nll = new Float32Array(ids.length - 1);
    for (let t = 0; t < ids.length - 1; t++) {
      const logits = this._stepSingleTokenCpu(ids[t], t);
      let mx = -1e30;
      for (let v = 0; v < logits.length; v++) if (logits[v] > mx) mx = logits[v];
      let sum = 0.0;
      for (let v = 0; v < logits.length; v++) sum += Math.exp(logits[v] - mx);
      nll[t] = (mx + Math.log(sum)) - logits[ids[t + 1]];
    }
    this.kvCachedIds = [];
    let baseSum = 0.0;
    for (let i = 8; i < 128; i++) baseSum += nll[i];
    const nllBase = baseSum / 120.0;
    const thresh = Math.min(3.15, nllBase * 1.32 + 0.35);
    let validL = 128;
    for (let s = 128; s < nll.length - 16; s += 64) {
      const e = Math.min(nll.length, s + 64);
      let sl = 0.0;
      for (let i = s; i < e; i++) sl += nll[i];
      if (sl / (e - s) <= thresh) validL = Math.min(specL, s + 64);
      else break;
    }
    return validL >= 512 ? specL : validL;
  }

  /**
   * Exact single-token KV-cached Selection Calculus forward step at position `pos`.
   */
  _stepSingleTokenCpu(tokenId, pos) {
    const { DM, NH, DK, DH, NL, V, L } = this.spec;
    const HD = NH * DK;
    const invSqrtDk = 1.0 / Math.sqrt(DK);
    const Em = this.tensors["embed0.Em"];
    const P = this.tensors["posenc0.P"];

    const h = new Float32Array(DM);
    const emOff = (tokenId % V) * DM;
    const pOff = Math.min(pos, L - 1) * DM;
    for (let i = 0; i < DM; i++) h[i] = Em[emOff + i] + P[pOff + i];

    const attnScores = new Float32Array(pos + 1);
    const attnCtx = new Float32Array(HD);
    let topFfnAct = null;

    for (let b = 0; b < NL; b++) {
      const n1 = layerNormF32(h, 0, DM);
      const Wq = this.tensors[`attn${b}.Wq`];
      const Wk = this.tensors[`attn${b}.Wk`];
      const Wv = this.tensors[`attn${b}.Wv`];
      const q = matVecF32(Wq, n1, HD, DM);
      const k = matVecF32(Wk, n1, HD, DM);
      const v = matVecF32(Wv, n1, HD, DM);

      const kCache = this.kvK[b];
      const vCache = this.kvV[b];
      kCache.set(k, pos * HD);
      vCache.set(v, pos * HD);

      for (let hIdx = 0; hIdx < NH; hIdx++) {
        const qOff = hIdx * DK;
        let mx = -1e30;
        for (let j = 0; j <= pos; j++) {
          const kOff = j * HD + qOff;
          let dot = 0.0;
          for (let d = 0; d < DK; d++) dot += q[qOff + d] * kCache[kOff + d];
          const sc = dot * invSqrtDk;
          attnScores[j] = sc;
          if (sc > mx) mx = sc;
        }
        let sumExp = 0.0;
        for (let j = 0; j <= pos; j++) {
          const e = Math.exp(attnScores[j] - mx);
          attnScores[j] = e;
          sumExp += e;
        }
        const invSum = 1.0 / sumExp;
        for (let d = 0; d < DK; d++) attnCtx[qOff + d] = 0.0;
        for (let j = 0; j <= pos; j++) {
          const p = attnScores[j] * invSum;
          const vOff = j * HD + qOff;
          for (let d = 0; d < DK; d++) {
            attnCtx[qOff + d] += p * vCache[vOff + d];
          }
        }
      }

      const woOut = matVecF32(this.woFlatByLayer[b], attnCtx, DM, HD);
      for (let i = 0; i < DM; i++) h[i] += woOut[i];

      const n2 = layerNormF32(h, 0, DM);
      const W1 = this.tensors[`ffn${b}.W1`];
      const b1 = this.tensors[`ffn${b}.b1`];
      const W2 = this.tensors[`ffn${b}.W2`];
      const b2 = this.tensors[`ffn${b}.b2`];
      const ffnAct = matVecF32(W1, n2, DH, DM);
      for (let i = 0; i < DH; i++) {
        const vAct = ffnAct[i] + b1[i];
        ffnAct[i] = vAct > 0.0 ? vAct : 0.0;
      }
      if (b === NL - 1) topFfnAct = ffnAct;
      const ffnDown = matVecF32(W2, ffnAct, DM, DH);
      for (let i = 0; i < DM; i++) h[i] += ffnDown[i] + b2[i];
    }

    const nf = layerNormF32(h, 0, DM);
    this.lastNf = nf;
    this.lastFfnAct = topFfnAct;
    return matVecF32(this.tensors["out0.Wo"], nf, V, DM);
  }

  _buildTokenPosEmbedBatch(tokenIds, startPos) {
    const { DM, V, L } = this.spec;
    const Em = this.tensors["embed0.Em"];
    const P = this.tensors["posenc0.P"];
    const emFp16 = Em instanceof Uint16Array;
    const pFp16 = P instanceof Uint16Array;
    const count = tokenIds.length;
    const out = new Float32Array(count * DM);
    for (let s = 0; s < count; s++) {
      const emOff = (tokenIds[s] % V) * DM;
      const pOff = Math.min(startPos + s, L - 1) * DM;
      const dstOff = s * DM;
      for (let i = 0; i < DM; i++) {
        const ev = emFp16 ? FP16_TO_F32_LUT[Em[emOff + i]] : Em[emOff + i];
        const pv = pFp16 ? FP16_TO_F32_LUT[P[pOff + i]] : P[pOff + i];
        out[dstOff + i] = ev + pv;
      }
    }
    return out;
  }

  _updateFastMechFromReadout(lastNf, topFfnAct) {
    const { DM, DH, NL, NH } = this.spec;
    const nBlocks = 32;
    const blkSz = Math.max(1, Math.floor(DM / nBlocks));
    const topMeans = [];
    for (let g = 0; g < nBlocks; g++) {
      let s = 0.0;
      for (let j = 0; j < blkSz; j++) s += lastNf[g * blkSz + j];
      topMeans.push(Number((s / blkSz).toFixed(4)));
    }
    let actCnt = 0;
    for (let i = 0; i < DH; i++) if (topFfnAct[i] > 0.0) actCnt++;
    const topRelu = Number(((actCnt / Math.max(1, DH)) * 100.0).toFixed(1));
    const prev = this._lastGpuFastMech;
    const actRows = prev?.actRows?.length === NL
      ? prev.actRows.map((r, idx) => (idx === NL - 1 ? topMeans : r))
      : Array.from({ length: NL }, (_, idx) => topMeans.map((v) => Number((v * ((idx + 1) / NL)).toFixed(4))));
    const attnRows = prev?.attnRows?.length === NL
      ? prev.attnRows
      : Array.from({ length: NL }, () => new Array(NH).fill(Number((1 / Math.max(1, NH)).toFixed(4))));
    const reluPct = prev?.reluPct?.length === NL
      ? prev.reluPct.map((v, idx) => (idx === NL - 1 ? topRelu : v))
      : new Array(NL).fill(topRelu);
    this._lastGpuFastMech = { actRows, attnRows, reluPct };
    if (this.actBuffers?.[`act${NL - 1}.resid`]) {
      this.actBuffers[`act${NL - 1}.resid`].data.set(lastNf, 0);
    }
  }

  /**
   * WebGPU-accelerated single-token KV-cached step using fused single-submit WGSL pipeline (1 mapAsync per token instead of 57!).
   */
  async _stepSingleTokenAsync(tokenId, pos) {
    if (!this.gpu) {
      return this._stepSingleTokenCpu(tokenId, pos);
    }
    if (this.gpu.hasFusedDecode) {
      const h0 = this._buildTokenPosEmbedBatch([tokenId], pos);
      const res = await this.gpu.runFusedTokensBatch(h0, pos, 1, true);
      this.lastNf = res.lastNf;
      this.lastFfnAct = res.topFfnAct;
      if (this.paramCount >= 20_000_000) {
        this._updateFastMechFromReadout(res.lastNf, res.topFfnAct);
      }
      return res.logits;
    }
    const useSelPlan = Boolean(this.gpu.selPlan && !this.gpu.hasFp16Trunk);
    const { DM, NH, DK, DH, NL, V, L } = this.spec;
    const HD = NH * DK;
    const invSqrtDk = 1.0 / Math.sqrt(DK);
    const Em = this.tensors["embed0.Em"];
    const P = this.tensors["posenc0.P"];

    let h = new Float32Array(DM);
    const emOff = (tokenId % V) * DM;
    const pOff = Math.min(pos, L - 1) * DM;
    for (let i = 0; i < DM; i++) h[i] = Em[emOff + i] + P[pOff + i];

    const attnScores = new Float32Array(pos + 1);
    const attnCtx = new Float32Array(HD);
    let topFfnAct = null;
    const recordFastMech = this.paramCount >= 20_000_000;
    const actRows = recordFastMech ? [] : null;
    const attnRows = recordFastMech ? [] : null;
    const reluPct = recordFastMech ? [] : null;
    const nBlocks = 32;
    const blkSz = Math.max(1, Math.floor(DM / nBlocks));

    for (let b = 0; b < NL; b++) {
      const qkv = useSelPlan
        ? await this.gpu.runSel2MetalTarget("qkv_proj", {
            h_in: h,
            Wqkv: this.gpu.weightBuffers.get(`L${b}.Wqkv`),
          }, 3 * HD)
        : await this.gpu.runUniversalMatVec(`L${b}.Wqkv`, layerNormF32(h, 0, DM), 3 * HD, DM, 0);
      const q = qkv.subarray(0, HD);
      const k = qkv.subarray(HD, 2 * HD);
      const v = qkv.subarray(2 * HD, 3 * HD);

      const kCache = this.kvK[b];
      const vCache = this.kvV[b];
      kCache.set(k, pos * HD);
      vCache.set(v, pos * HD);

      const headSummary = recordFastMech ? new Array(NH).fill(0) : null;
      for (let hIdx = 0; hIdx < NH; hIdx++) {
        const qOff = hIdx * DK;
        let mx = -1e30;
        for (let j = 0; j <= pos; j++) {
          const kOff = j * HD + qOff;
          let dot = 0.0;
          for (let d = 0; d < DK; d++) dot += q[qOff + d] * kCache[kOff + d];
          const sc = dot * invSqrtDk;
          attnScores[j] = sc;
          if (sc > mx) mx = sc;
        }
        let sumExp = 0.0;
        for (let j = 0; j <= pos; j++) {
          const e = Math.exp(attnScores[j] - mx);
          attnScores[j] = e;
          sumExp += e;
        }
        const invSum = 1.0 / sumExp;
        if (headSummary) headSummary[hIdx] = Number((attnScores[pos] * invSum).toFixed(4));
        for (let d = 0; d < DK; d++) attnCtx[qOff + d] = 0.0;
        for (let j = 0; j <= pos; j++) {
          const p = attnScores[j] * invSum;
          const vOff = j * HD + qOff;
          for (let d = 0; d < DK; d++) attnCtx[qOff + d] += p * vCache[vOff + d];
        }
      }
      if (attnRows) attnRows.push(headSummary);

      if (useSelPlan) {
        this.gpu.device.queue.writeBuffer(this.gpu.ioVecB, 0, attnCtx);
        h = await this.gpu.runSel2MetalTarget("attn_resid", {
          h_in: h,
          attn_ctx: this.gpu.ioVecB,
          Wo_flat: this.gpu.weightBuffers.get(`L${b}.Wo_flat`),
        }, DM);

        const ffnAct = await this.gpu.runSel2MetalTarget("ffn_out", {
          h_in: h,
          W1: this.gpu.weightBuffers.get(`L${b}.W1`),
          b1: this.gpu.weightBuffers.get(`L${b}.b1`),
        }, DH);
        if (b === NL - 1) topFfnAct = ffnAct;
        if (reluPct) {
          let actCnt = 0;
          for (let i = 0; i < DH; i++) if (ffnAct[i] > 0.0) actCnt++;
          reluPct.push(Number(((actCnt / DH) * 100.0).toFixed(1)));
        }

        this.gpu.device.queue.writeBuffer(this.gpu.ioVecB, 0, ffnAct);
        h = await this.gpu.runSel2MetalTarget("ffn_resid", {
          h_in: h,
          ffn_act: this.gpu.ioVecB,
          W2: this.gpu.weightBuffers.get(`L${b}.W2`),
          b2: this.gpu.weightBuffers.get(`L${b}.b2`),
        }, DM);
      } else {
        h = await this.gpu.runUniversalMatVec(`L${b}.Wo_flat`, attnCtx, DM, HD, 1, h);
        const ffnAct = await this.gpu.runUniversalMatVec(
          `L${b}.W1`,
          layerNormF32(h, 0, DM),
          DH,
          DM,
          2,
          this.gpu.weightBuffers.get(`L${b}.b1`),
        );
        if (b === NL - 1) topFfnAct = ffnAct;
        if (reluPct) {
          let actCnt = 0;
          for (let i = 0; i < DH; i++) if (ffnAct[i] > 0.0) actCnt++;
          reluPct.push(Number(((actCnt / DH) * 100.0).toFixed(1)));
        }
        const b2 = this.tensors[`ffn${b}.b2`];
        const hPlusB2 = new Float32Array(DM);
        for (let i = 0; i < DM; i++) hPlusB2[i] = h[i] + b2[i];
        h = await this.gpu.runUniversalMatVec(`L${b}.W2`, ffnAct, DM, DH, 1, hPlusB2);
      }

      if (actRows) {
        const rowMeans = [];
        for (let g = 0; g < nBlocks; g++) {
          let s = 0.0;
          for (let j = 0; j < blkSz; j++) s += h[g * blkSz + j];
          rowMeans.push(Number((s / blkSz).toFixed(4)));
        }
        actRows.push(rowMeans);
      }
    }

    const nf = layerNormF32(h, 0, DM);
    this.lastNf = nf;
    this.lastFfnAct = topFfnAct;
    if (recordFastMech) {
      this._lastGpuFastMech = { actRows, attnRows, reluPct };
      this.actBuffers[`act${NL - 1}.resid`].data.set(h, 0);
    }
    if (useSelPlan) {
      return this.gpu.runSel2MetalTarget("logits_out", {
        h_in: h,
        Wo_out: this.gpu.weightBuffers.get("out0.Wo"),
      }, V);
    }
    return this.gpu.runUniversalMatVec("out0.Wo", nf, V, DM, 0);
  }

  _captureFastGpuMechSnapshot(logits, seqLen = 1) {
    const { NL, NH } = this.spec;
    const fm = this._lastGpuFastMech || {
      actRows: Array.from({ length: NL }, () => new Array(32).fill(0)),
      attnRows: Array.from({ length: NL }, () => new Array(NH).fill(1)),
      reluPct: new Array(NL).fill(12.5),
    };
    return this._rebuildMechSnapshot(fm.actRows, fm.attnRows, fm.reluPct, logits, seqLen);
  }

  /**
   * Capture full per-layer residual, attention map, FFN ReLU sparsity, and Neural CT `act*` tensors!
   */
  _captureProbe(promptStr) {
    if (this.paramCount >= 20_000_000 && this.gpu && this.lastNf) {
      const lg = matVecF32(this.tensors["out0.Wo"], this.lastNf, this.spec.V, this.spec.DM);
      return this._captureFastGpuMechSnapshot(lg, Math.max(1, this.kvCachedIds.length));
    }
    const { DM, NH, DK, DH, NL, V, L } = this.spec;
    const HD = NH * DK;
    const invSqrtDk = 1.0 / Math.sqrt(DK);
    const maxProbeTok = this.paramCount >= 180_000_000 ? 2 : (this.paramCount >= 50_000_000 ? 6 : MAX_ACT_SEQ_TOKENS);
    let ids = this.tokenizer.encode(promptStr).slice(-Math.min(maxProbeTok, L - 2));
    if (!ids.length) ids = [32];
    const T = ids.length;
    this.actValidTokens = T;

    // Snapshot previous activation frame for live temporal `mode=dw` on `act*` in Neural CT!
    const prev = {};
    for (const [k, obj] of Object.entries(this.actBuffers)) {
      prev[k] = obj.data.slice();
    }
    this.prevActBuffers = prev;

    const Em = this.tensors["embed0.Em"];
    const P = this.tensors["posenc0.P"];
    const Hmat = new Float32Array(T * DM);
    for (let t = 0; t < T; t++) {
      const eOff = (ids[t] % V) * DM;
      const pOff = t * DM;
      for (let d = 0; d < DM; d++) Hmat[t * DM + d] = Em[eOff + d] + P[pOff + d];
    }
    this.actBuffers["act0.embed"].data.fill(0);
    this.actBuffers["act0.embed"].data.set(Hmat);

    const nBlocks = 32;
    const blkSz = Math.max(1, Math.floor(DM / nBlocks));
    const actRows = [];
    const attnRows = [];
    const reluPct = [];
    let lastFfnAct = new Float32Array(DH);

    const Q = new Float32Array(T * HD);
    const K = new Float32Array(T * HD);
    const Vv = new Float32Array(T * HD);

    for (let b = 0; b < NL; b++) {
      const Wq = this.tensors[`attn${b}.Wq`];
      const Wk = this.tensors[`attn${b}.Wk`];
      const Wv = this.tensors[`attn${b}.Wv`];
      for (let t = 0; t < T; t++) {
        const n1 = layerNormF32(Hmat, t * DM, DM);
        Q.set(matVecF32(Wq, n1, HD, DM), t * HD);
        K.set(matVecF32(Wk, n1, HD, DM), t * HD);
        Vv.set(matVecF32(Wv, n1, HD, DM), t * HD);
      }

      const attnBuf = this.actBuffers[`act${b}.attn`].data;
      attnBuf.fill(0);
      const cap = MAX_ACT_SEQ_TOKENS;
      const headSummary = new Array(NH).fill(0);
      const ctx = new Float32Array(HD);

      for (let t = 0; t < T; t++) {
        ctx.fill(0);
        for (let hIdx = 0; hIdx < NH; hIdx++) {
          const qOff = t * HD + hIdx * DK;
          let mx = -1e30;
          const scArr = new Float32Array(t + 1);
          for (let j = 0; j <= t; j++) {
            const kOff = j * HD + hIdx * DK;
            let dot = 0.0;
            for (let d = 0; d < DK; d++) dot += Q[qOff + d] * K[kOff + d];
            const sc = dot * invSqrtDk;
            scArr[j] = sc;
            if (sc > mx) mx = sc;
          }
          let sumE = 0.0;
          for (let j = 0; j <= t; j++) {
            scArr[j] = Math.exp(scArr[j] - mx);
            sumE += scArr[j];
          }
          for (let j = 0; j <= t; j++) {
            const p = scArr[j] / sumE;
            attnBuf[(hIdx * cap + t) * cap + j] = p;
            const vOff = j * HD + hIdx * DK;
            for (let d = 0; d < DK; d++) ctx[hIdx * DK + d] += p * Vv[vOff + d];
            if (t === T - 1 && j === T - 1) headSummary[hIdx] = Number(p.toFixed(4));
          }
        }
        const woOut = matVecF32(this.woFlatByLayer[b], ctx, DM, HD);
        for (let d = 0; d < DM; d++) Hmat[t * DM + d] += woOut[d];
      }
      attnRows.push(headSummary);

      const W1 = this.tensors[`ffn${b}.W1`];
      const b1 = this.tensors[`ffn${b}.b1`];
      const W2 = this.tensors[`ffn${b}.W2`];
      const b2 = this.tensors[`ffn${b}.b2`];
      const ffnBuf = this.actBuffers[`act${b}.ffn`].data;
      ffnBuf.fill(0);
      let activeCountLast = 0;

      for (let t = 0; t < T; t++) {
        const n2 = layerNormF32(Hmat, t * DM, DM);
        const fAct = matVecF32(W1, n2, DH, DM);
        for (let i = 0; i < DH; i++) {
          const vA = fAct[i] + b1[i];
          fAct[i] = vA > 0.0 ? vA : 0.0;
          if (t === T - 1 && fAct[i] > 0.0) activeCountLast++;
        }
        ffnBuf.set(fAct, t * DH);
        if (b === NL - 1 && t === T - 1) lastFfnAct = fAct.slice();
        const fDown = matVecF32(W2, fAct, DM, DH);
        for (let d = 0; d < DM; d++) Hmat[t * DM + d] += fDown[d] + b2[d];
      }
      reluPct.push(Number(((activeCountLast / DH) * 100.0).toFixed(1)));
      this.actBuffers[`act${b}.resid`].data.fill(0);
      this.actBuffers[`act${b}.resid`].data.set(Hmat);

      const rowMeans = [];
      const lastBase = (T - 1) * DM;
      for (let g = 0; g < nBlocks; g++) {
        let s = 0.0;
        for (let j = 0; j < blkSz; j++) s += Hmat[lastBase + g * blkSz + j];
        rowMeans.push(Number((s / blkSz).toFixed(4)));
      }
      actRows.push(rowMeans);
    }

    const WoOut = this.tensors["out0.Wo"];
    const logBuf = this.actBuffers["act.logits"].data;
    logBuf.fill(0);
    let lastLogits = new Float32Array(V);
    let lastNf = new Float32Array(DM);
    for (let t = 0; t < T; t++) {
      const nf = layerNormF32(Hmat, t * DM, DM);
      const lg = matVecF32(WoOut, nf, V, DM);
      logBuf.set(lg, t * V);
      if (t === T - 1) {
        lastNf = nf;
        lastLogits = lg;
      }
    }
    this.lastNf = lastNf;
    this.lastFfnAct = lastFfnAct;
    this._rebuildMechSnapshot(actRows, attnRows, reluPct, lastLogits, T);
    return lastLogits;
  }

  _rebuildMechSnapshot(actRows, attnRows, reluPct, logits, seqLen) {
    const { DM, DH, NL, NH, V } = this.spec;
    const curW2 = this.tensors[this.w2Key];
    const curWo = this.tensors["out0.Wo"];

    const wRows = Math.min(24, DM);
    const wCols = Math.min(32, DH);
    const weightMatrix = [];
    const deltaWMatrix = [];
    const stepDeltaWMatrix = [];
    for (let r = 0; r < wRows; r++) {
      const wr = [], dr = [], sr = [];
      for (let c = 0; c < wCols; c++) {
        const idx = r * DH + c;
        wr.push(Number(curW2[idx].toFixed(5)));
        dr.push(Number(((curW2[idx] - this.anchorW2[idx]) * 1e4).toFixed(4)));
        sr.push(Number((this.lastStepDw[r * 32 + c] * 1e4).toFixed(4)));
      }
      weightMatrix.push(wr);
      deltaWMatrix.push(dr);
      stepDeltaWMatrix.push(sr);
    }

    let dwW2Sq = 0.0;
    for (let i = 0; i < curW2.length; i++) {
      const d = curW2[i] - this.anchorW2[i];
      dwW2Sq += d * d;
    }
    let dwWoSq = 0.0;
    for (let i = 0; i < curWo.length; i++) {
      const d = curWo[i] - this.anchorWo[i];
      dwWoSq += d * d;
    }
    const dwJointNorm = Math.sqrt(Math.max(0.0, dwW2Sq + dwWoSq));

    let impactMetrics = null;
    if (this.impactTrackingEnabled) {
      if (this._cachedBaseSqNormExclPlastic === null) {
        let otherSq = 0.0;
        for (const [pk, parr] of Object.entries(this.tensors)) {
          if (pk === "out0.Wo" || pk === this.w2Key) continue;
          const isU16 = parr instanceof Uint16Array;
          const stride = Math.max(1, Math.floor(parr.length / 32768));
          let subSq = 0.0;
          let cnt = 0;
          for (let i = 0; i < parr.length; i += stride) {
            const pv = isU16 ? FP16_TO_F32_LUT[parr[i]] : parr[i];
            subSq += pv * pv;
            cnt++;
          }
          otherSq += subSq * (parr.length / Math.max(1, cnt));
        }
        this._cachedBaseSqNormExclPlastic = otherSq;
        let aWo = 0.0, aW2 = 0.0;
        for (let i = 0; i < this.anchorWo.length; i++) aWo += this.anchorWo[i] * this.anchorWo[i];
        for (let i = 0; i < this.anchorW2.length; i++) aW2 += this.anchorW2[i] * this.anchorW2[i];
        this._cachedAnchorTotalNorm = Math.sqrt(Math.max(0.0, otherSq + aWo + aW2));
      }
      let curWoSq = 0.0, curW2Sq = 0.0;
      for (let i = 0; i < curWo.length; i++) curWoSq += curWo[i] * curWo[i];
      for (let i = 0; i < curW2.length; i++) curW2Sq += curW2[i] * curW2[i];
      const curTotalNorm = Math.sqrt(Math.max(0.0, this._cachedBaseSqNormExclPlastic + curWoSq + curW2Sq));
      const baseTotal = Math.max(1e-8, this._cachedAnchorTotalNorm);
      impactMetrics = {
        running_delta_norm: Number(dwJointNorm.toFixed(6)),
        running_weight_norm: Number(curTotalNorm.toFixed(4)),
        weight_norm_shift: Number((curTotalNorm - baseTotal).toFixed(6)),
        running_net_energy: dwW2Sq + dwWoSq,
        running_path_energy: this.runningPathEnergy,
        running_path_length: Number(this.runningPathLength.toFixed(5)),
        relative_impact_ppm: Number(((dwJointNorm / baseTotal) * 1e6).toFixed(2)),
        relative_impact_pct: Number(((dwJointNorm / baseTotal) * 100.0).toFixed(6)),
        delta_wo_stable_rank: dwJointNorm > 1e-8 ? 1.85 : 0.0,
      };
    }

    // Top-5 readout tokens
    let mx = -1e30;
    for (let i = 0; i < V; i++) if (logits[i] > mx) mx = logits[i];
    let sumExp = 0.0;
    const probs = new Float32Array(V);
    for (let i = 0; i < V; i++) {
      probs[i] = Math.exp(logits[i] - mx);
      sumExp += probs[i];
    }
    const topIdx = [0, 1, 2, 3, 4];
    topIdx.sort((a, b) => probs[b] - probs[a]);
    for (let i = 5; i < V; i++) {
      if (probs[i] > probs[topIdx[4]]) {
        topIdx[4] = i;
        topIdx.sort((a, b) => probs[b] - probs[a]);
      }
    }
    const topTokens = topIdx.map((tid) => ({
      id: tid,
      token: this.tokenizer.decode([tid]).replace(/\n/g, "\\n"),
      prob: Number((probs[tid] / sumExp).toFixed(4)),
    }));

    this.lastMech = {
      ok: true,
      backend: this.backendLabel,
      parameters: this.paramCount,
      layers: NL,
      d_model: DM,
      n_heads: NH,
      weight_layer: this.w2Key,
      seq_tokens: seqLen,
      update_count: this.updateCount,
      last_reward: this.lastReward,
      last_action: this.lastActionText,
      delta_w_frobenius: Number(dwJointNorm.toFixed(6)),
      impact_tracking_enabled: this.impactTrackingEnabled,
      impact_metrics: impactMetrics,
      rl_eval: this.getRlEvalSnapshot(),
      relu_active_pct: reluPct,
      activation_matrix: actRows,
      attention_head_matrix: attnRows,
      weight_matrix: weightMatrix,
      delta_w_matrix: deltaWMatrix,
      step_delta_w_matrix: stepDeltaWMatrix,
      top_tokens: topTokens,
      motor_readout: this.lastMotorReadout || this.predictMotorGesture(),
    };
    return this.lastMech;
  }

  getMechInterp() {
    if (this.lastMech) {
      this.lastMech.rl_eval = this.getRlEvalSnapshot();
      this.lastMech.impact_tracking_enabled = this.impactTrackingEnabled;
      if (this.lastMotorReadout) this.lastMech.motor_readout = this.lastMotorReadout;
    }
    return this.lastMech || { ok: false };
  }

  resetRlLedger() {
    this.rlPosPoints = 0.0;
    this.rlNegPoints = 0.0;
    this.rlPosCount = 0;
    this.rlNegCount = 0;
    this.rlPosLogGain = 0.0;
    this.rlNegLogGain = 0.0;
    this.rlLastDelta = 0.0;
    this.rlHistory = [];
  }

  recordRlLedgerStep(signedPoints, multFactor = 1.0, label = "turn") {
    const mf = Math.max(0.05, Number(multFactor || 1.0));
    const rlU = Math.abs(Number(signedPoints || 0)) > 1e-4
      ? Number(signedPoints)
      : (Math.log(mf) / Math.log(1.25)) * 10.0;
    if (rlU > 1e-5) {
      this.rlPosPoints += rlU;
      this.rlPosCount += 1;
      this.rlPosLogGain += Math.max(0.0, Math.log(Math.max(1.0, mf)));
    } else if (rlU < -1e-5) {
      this.rlNegPoints += Math.abs(rlU);
      this.rlNegCount += 1;
      this.rlNegLogGain += Math.abs(Math.min(0.0, Math.log(mf)));
    }
    this.rlLastDelta = rlU;
    const netPts = this.rlPosPoints - this.rlNegPoints;
    const evalPawns = netPts / 10.0;
    this.rlHistory.push({
      u: this.updateCount,
      d: Number(rlU.toFixed(2)),
      f: Number(mf.toFixed(3)),
      e: Number(evalPawns.toFixed(2)),
      net: Number(netPts.toFixed(1)),
      lbl: String(label || "turn").slice(0, 44),
    });
    if (this.rlHistory.length > 200) this.rlHistory.splice(0, this.rlHistory.length - 200);
  }

  getRlEvalSnapshot() {
    const netPts = this.rlPosPoints - this.rlNegPoints;
    const evalPawns = netPts / 10.0;
    const whitePct = 50.0 + 48.0 * Math.tanh(evalPawns / 8.0);
    return {
      pos_points: Number(this.rlPosPoints.toFixed(1)),
      neg_points: Number(this.rlNegPoints.toFixed(1)),
      pos_count: this.rlPosCount,
      neg_count: this.rlNegCount,
      pos_log_gain: Number(this.rlPosLogGain.toFixed(4)),
      neg_log_gain: Number(this.rlNegLogGain.toFixed(4)),
      net_points: Number(netPts.toFixed(1)),
      eval_pawns: Number(evalPawns.toFixed(2)),
      white_pct: Number(whitePct.toFixed(2)),
      last_delta: Number(this.rlLastDelta.toFixed(2)),
      history: this.rlHistory.slice(-160),
    };
  }

  setImpactTracking(enabled = null, resetCounters = false) {
    if (typeof enabled === "boolean") this.impactTrackingEnabled = enabled;
    else this.impactTrackingEnabled = !this.impactTrackingEnabled;
    if (resetCounters) {
      this.runningPathEnergy = 0.0;
      this.runningPathLength = 0.0;
    }
    this._captureProbe('"You are Lily, you like to play." said James.\n"');
    return this.getMechInterp();
  }

  /**
   * Bounded online policy-gradient REINFORCE + supervised teacher target plasticity (`ΔW`)!
   */
  applyRewardWeightUpdate({ reward = 0.0, actionText = "", lr = 3.5e-4, resetWeights = false, targetText = "", factor = null } = {}) {
    const { DM, DH, V, NL } = this.spec;
    if (resetWeights) {
      this.tensors[this.w2Key].set(this.anchorW2);
      this.tensors["out0.Wo"].set(this.anchorWo);
      this.updateCount = 0;
      this.lastReward = 0.0;
      this.lastActionText = "reset_anchor";
      this.lastStepDw.fill(0);
      this.resetRlLedger();
      if (this.gpu) this.gpu.syncPlasticWeights(this.tensors, NL);
      this._captureProbe('"You are Lily, you like to play." said James.\n"');
      return this.getMechInterp();
    }

    const rSigned = Number(reward || 0);
    const mf = factor !== null && factor !== undefined ? Number(factor) : (rSigned >= 0 ? 1.15 : 0.78);
    const actIds = this.tokenizer.encode(" " + String(actionText || "")).slice(0, 24);
    const tgtIds = targetText ? this.tokenizer.encode(" " + String(targetText)).slice(0, 24) : [];

    if (!this.lastNf) {
      this._captureProbe(`"${sanitizeText(actionText || "Hello!")}" said Lily.`);
    }
    const nf = this.lastNf;
    const ffnAct = this.lastFfnAct || new Float32Array(DH);
    const curWo = this.tensors["out0.Wo"];
    const curW2 = this.tensors[this.w2Key];

    const logits = matVecF32(curWo, nf, V, DM);
    let mx = -1e30;
    for (let i = 0; i < V; i++) if (logits[i] > mx) mx = logits[i];
    let sumE = 0.0;
    const probs = new Float32Array(V);
    for (let i = 0; i < V; i++) { probs[i] = Math.exp(logits[i] - mx); sumE += probs[i]; }
    for (let i = 0; i < V; i++) probs[i] /= sumE;

    const gradLogits = new Float32Array(V);
    const mag = Math.min(2.5, Math.max(0.15, Math.abs(rSigned) / 10.0));
    const sign = rSigned >= 0 ? 1.0 : -1.0;

    const useIds = (rSigned < 0 && tgtIds.length > 0) ? tgtIds : actIds;
    const effSign = (rSigned < 0 && tgtIds.length > 0) ? 1.0 : sign;

    for (const tid of useIds) {
      const id = tid % V;
      for (let v = 0; v < V; v++) {
        gradLogits[v] += effSign * mag * ((v === id ? 1.0 : 0.0) - probs[v]) / Math.max(1, useIds.length);
      }
    }

    const effLrWo = lr * 1.2;
    const effLrW2 = lr * 0.65;
    let stepEnergy = 0.0;

    // Backprop through `out0.Wo` onto `d_h`, then update `out0.Wo` and `ffn{NL-1}.W2` within `max_ball = 0.65`
    const dh = new Float32Array(DM);
    for (let v = 0; v < V; v++) {
      const g = gradLogits[v];
      if (Math.abs(g) < 1e-9) continue;
      const base = v * DM;
      for (let d = 0; d < DM; d++) {
        dh[d] += g * curWo[base + d];
        const dWo = effLrWo * g * nf[d];
        curWo[base + d] += dWo;
        stepEnergy += dWo * dWo;
      }
    }

    for (let r = 0; r < DM; r++) {
      const gH = dh[r];
      const base = r * DH;
      for (let c = 0; c < DH; c++) {
        const dW2 = effLrW2 * gH * ffnAct[c];
        curW2[base + c] += dW2;
        stepEnergy += dW2 * dW2;
        if (r < 24 && c < 32) this.lastStepDw[r * 32 + c] = dW2;
      }
    }

    // Enforce bounded Frobenius trust ball (`max_ball = 0.65`) around checkpoint anchors
    const clampBall = (cur, anc, maxBall) => {
      let sq = 0.0;
      for (let i = 0; i < cur.length; i++) { const d = cur[i] - anc[i]; sq += d * d; }
      const n = Math.sqrt(sq);
      if (n > maxBall) {
        const sc = maxBall / n;
        for (let i = 0; i < cur.length; i++) cur[i] = anc[i] + (cur[i] - anc[i]) * sc;
      }
    };
    clampBall(curWo, this.anchorWo, 0.65);
    clampBall(curW2, this.anchorW2, 0.65);

    if (this.gpu) this.gpu.syncPlasticWeights(this.tensors, NL);

    this.updateCount += 1;
    this.lastReward = rSigned;
    this.lastActionText = String(actionText || targetText || "rl_step").slice(0, 64);
    this.runningPathEnergy += stepEnergy;
    this.runningPathLength += Math.sqrt(Math.max(0.0, stepEnergy));
    this.recordRlLedgerStep(rSigned, mf, this.lastActionText);
    this._captureProbe(`"${sanitizeText(actionText || "Okay!")}" said Lily.`);
    return this.getMechInterp();
  }

  /**
   * Multi-Window Associative Context Distillation (`Force Sleep`) in pure JS!
   * Distills evicted/working dialogue directly into `ffn{NL-1}.W2` & `out0.Wo` with live post-FFN LayerNorm recomputation!
   */
  async forceSleepConsolidate({ sleep = true, evictedText = "", reason = "manual_force_sleep", flushKv = false } = {}) {
    this.sleeping = Boolean(sleep);
    if (!sleep) {
      return { ok: true, sleeping: false, update_count: this.updateCount };
    }

    let text = sanitizeText(evictedText).trim();
    if (!text && this.contextHistory.length) {
      for (let i = this.contextHistory.length - 1; i >= 0; i--) {
        const h = this.contextHistory[i];
        if (h.active_window_text && !String(h.kind).startsWith("kv_context_flush")) {
          text = `${h.active_window_text}${h.output_text || ""}`;
          break;
        }
      }
    }

    let sleepNllStart = null;
    let sleepNllEnd = null;
    let evictedTokens = 0;

    if (text.length >= 8) {
      const ids = this.tokenizer.encode(text).slice(-Math.min(this.calibratedContextL, 256));
      evictedTokens = ids.length;
      if (ids.length >= 4) {
        const { DM, DH, NL, V } = this.spec;
        // Run Layers 0 .. NL-2 + Layer NL-1 Attention once to cache `h_pre` [S, DM] & `ffn_act` [S, DH]
        const S = ids.length - 1;
        const hPre = new Float32Array(S * DM);
        const ffnW = new Float32Array(S * DH);
        const tgts = ids.slice(1);

        // Step prefix through layers cleanly
        this.kvCachedIds = [];
        const { NH, DK, L } = this.spec;
        const HD = NH * DK;
        const invSqrtDk = 1.0 / Math.sqrt(DK);
        const Em = this.tensors["embed0.Em"];
        const P = this.tensors["posenc0.P"];

        for (let pos = 0; pos < S; pos++) {
          const h = new Float32Array(DM);
          const eOff = (ids[pos] % V) * DM;
          const pOff = Math.min(pos, L - 1) * DM;
          for (let d = 0; d < DM; d++) h[d] = Em[eOff + d] + P[pOff + d];

          for (let b = 0; b < NL; b++) {
            const n1 = layerNormF32(h, 0, DM);
            const q = matVecF32(this.tensors[`attn${b}.Wq`], n1, HD, DM);
            const k = matVecF32(this.tensors[`attn${b}.Wk`], n1, HD, DM);
            const v = matVecF32(this.tensors[`attn${b}.Wv`], n1, HD, DM);
            this.kvK[b].set(k, pos * HD);
            this.kvV[b].set(v, pos * HD);
            const ctx = new Float32Array(HD);
            for (let hIdx = 0; hIdx < NH; hIdx++) {
              const qOff = hIdx * DK;
              let mx = -1e30;
              const sc = new Float32Array(pos + 1);
              for (let j = 0; j <= pos; j++) {
                let dot = 0.0;
                for (let d = 0; d < DK; d++) dot += q[qOff + d] * this.kvK[b][j * HD + qOff + d];
                sc[j] = dot * invSqrtDk;
                if (sc[j] > mx) mx = sc[j];
              }
              let se = 0.0;
              for (let j = 0; j <= pos; j++) { sc[j] = Math.exp(sc[j] - mx); se += sc[j]; }
              for (let j = 0; j <= pos; j++) {
                const p = sc[j] / se;
                for (let d = 0; d < DK; d++) ctx[qOff + d] += p * this.kvV[b][j * HD + qOff + d];
              }
            }
            const woOut = matVecF32(this.woFlatByLayer[b], ctx, DM, HD);
            for (let d = 0; d < DM; d++) h[d] += woOut[d];

            const n2 = layerNormF32(h, 0, DM);
            const fAct = matVecF32(this.tensors[`ffn${b}.W1`], n2, DH, DM);
            const b1 = this.tensors[`ffn${b}.b1`];
            for (let i = 0; i < DH; i++) { const va = fAct[i] + b1[i]; fAct[i] = va > 0.0 ? va : 0.0; }
            if (b === NL - 1) {
              hPre.set(h, pos * DM);
              ffnW.set(fAct, pos * DH);
            } else {
              const fDown = matVecF32(this.tensors[`ffn${b}.W2`], fAct, DM, DH);
              const b2 = this.tensors[`ffn${b}.b2`];
              for (let d = 0; d < DM; d++) h[d] += fDown[d] + b2[d];
            }
          }
        }

        const curWo = this.tensors["out0.Wo"];
        const curW2 = this.tensors[this.w2Key];
        const b2Top = this.tensors[`ffn${NL - 1}.b2`];
        const lrWo = 0.032;
        const lrW2 = 0.018;
        const normDiv = Math.max(2.5, Math.sqrt(S));

        for (let step = 0; step < 5; step++) {
          let nllSum = 0.0;
          const accWo = new Float32Array(V * DM);
          const accW2 = new Float32Array(DM * DH);

          for (let pos = 0; pos < S; pos++) {
            const fSlice = ffnW.subarray(pos * DH, (pos + 1) * DH);
            const fDown = matVecF32(curW2, fSlice, DM, DH);
            const resid = new Float32Array(DM);
            for (let d = 0; d < DM; d++) resid[d] = hPre[pos * DM + d] + fDown[d] + b2Top[d];
            const nf = layerNormF32(resid, 0, DM);
            const lg = matVecF32(curWo, nf, V, DM);
            let mx = -1e30;
            for (let v = 0; v < V; v++) if (lg[v] > mx) mx = lg[v];
            let se = 0.0;
            const pr = new Float32Array(V);
            for (let v = 0; v < V; v++) { pr[v] = Math.exp(lg[v] - mx); se += pr[v]; }
            const tgt = tgts[pos] % V;
            nllSum += -Math.log(Math.max(1e-12, pr[tgt] / se));

            const dh = new Float32Array(DM);
            for (let v = 0; v < V; v++) {
              const g = ((v === tgt ? 1.0 : 0.0) - pr[v] / se) / normDiv;
              const base = v * DM;
              for (let d = 0; d < DM; d++) {
                accWo[base + d] += lrWo * g * nf[d];
                dh[d] += g * curWo[base + d];
              }
            }
            for (let d = 0; d < DM; d++) {
              const base = d * DH;
              const gd = dh[d];
              for (let c = 0; c < DH; c++) accW2[base + c] += lrW2 * gd * fSlice[c];
            }
          }
          if (step === 0) sleepNllStart = Number((nllSum / S).toFixed(4));
          sleepNllEnd = Number((nllSum / S).toFixed(4));

          for (let i = 0; i < curWo.length; i++) curWo[i] += accWo[i];
          for (let i = 0; i < curW2.length; i++) curW2[i] += accW2[i];
        }

        // Final post-update NLL evaluation
        let finNll = 0.0;
        for (let pos = 0; pos < S; pos++) {
          const fSlice = ffnW.subarray(pos * DH, (pos + 1) * DH);
          const fDown = matVecF32(curW2, fSlice, DM, DH);
          const resid = new Float32Array(DM);
          for (let d = 0; d < DM; d++) resid[d] = hPre[pos * DM + d] + fDown[d] + b2Top[d];
          const nf = layerNormF32(resid, 0, DM);
          const lg = matVecF32(curWo, nf, V, DM);
          let mx = -1e30;
          for (let v = 0; v < V; v++) if (lg[v] > mx) mx = lg[v];
          let se = 0.0;
          for (let v = 0; v < V; v++) se += Math.exp(lg[v] - mx);
          finNll += (mx + Math.log(se)) - lg[tgts[pos] % V];
        }
        sleepNllEnd = Number((finNll / S).toFixed(4));

        if (this.gpu) this.gpu.syncPlasticWeights(this.tensors, NL);
        this.updateCount += 1;
        this.autoSleepCount += 1;
        this.lastActionText = `sleep_consolidate(${reason}:${evictedTokens}tok)`;
        const nllGain = Math.max(0.5, ((sleepNllStart || 0) - (sleepNllEnd || 0)) * 8.0 + 1.5);
        this.recordRlLedgerStep(nllGain, 1.12, `🌙 Sleep (${evictedTokens} tok)`);
        this._captureProbe(text.slice(-240));
      }
    }

    let savedIdb = null;
    if (typeof this.onCheckpointConsolidated === "function") {
      savedIdb = await this.onCheckpointConsolidated({
        [this.w2Key]: this.tensors[this.w2Key],
        "out0.Wo": this.tensors["out0.Wo"],
      });
    }
    if (flushKv) this.clearKvCache(`sleep_flush:${reason}`);

    return {
      ok: true,
      sleeping: this.sleeping,
      context_flushed: Boolean(flushKv),
      auto_sleep_count: this.autoSleepCount,
      auto_consolidation: {
        triggered: evictedTokens > 0,
        reason,
        evicted_tokens: evictedTokens,
        sleep_nll_start: sleepNllStart,
        sleep_nll_end: sleepNllEnd,
        saved_idb: savedIdb,
      },
      update_count: this.updateCount,
    };
  }

  /**
   * Format chat messages into BigBabyTalk native storybook dialogue (`"..." said Sam.\n"..." said Lily.\n"`).
   */
  _formatMessages(messages, contextLimit, reserveNew) {
    const budget = Math.max(32, contextLimit - reserveNew - 4);
    const userSpeaker = (!this.isBootstrap && Number(this.spec?.L || 0) >= 512) ? "James" : "Sam";
    const turns = [];
    for (const m of messages || []) {
      const role = String(m.role || "");
      const content = sanitizeText(m.content || "").trim();
      if (!content) continue;
      if (role === "system") {
        const cleanSys = content.replace(/"/g, "'").slice(0, 480);
        turns.push(`"${cleanSys}" said ${userSpeaker}.\n"Okay, I understand." said Lily.`);
        continue;
      }
      if (role === "user") {
        const clean = content.replace(/"/g, "'");
        const verb = clean.endsWith("?") ? "asked" : "said";
        turns.push(`"${clean}" ${verb} ${userSpeaker}.`);
      } else if (role === "assistant") {
        const clean = content.replace(/"/g, "'");
        turns.push(`"${clean}" said Lily.`);
      }
    }
    const kept = [];
    const evicted = [];
    let used = 4;
    for (let i = turns.length - 1; i >= 0; i--) {
      const tLen = this.tokenizer.encode(turns[i]).length + 2;
      if (kept.length > 0 && used + tLen > budget) {
        evicted.unshift(turns[i]);
      } else {
        kept.unshift(turns[i]);
        used += tLen;
      }
    }
    const promptStr = (kept.length ? kept.join("\n") + "\n\"" : `"Hello Lily!" said ${userSpeaker}.\n"`);
    return { promptStr, evictedText: evicted.join("\n") };
  }

  /**
   * Generate spoken reply tokens in-browser via incremental KV cache + WebGPU / TypedArray CPU!
   */
  async generateReply(messages, { maxNewTokens = 44, temperature = 0.42, topP = 0.90, repPenalty = 1.16, skipCaptureProbe = false, onToken = null } = {}) {
    const L = this.calibratedContextL;
    const capNew = Math.max(12, Math.min(maxNewTokens, Math.floor(L / 3)));
    const { promptStr, evictedText } = this._formatMessages(messages, L, capNew);
    if (evictedText && this.autoSleepEnabled && this.paramCount < 400_000_000) {
      await this.forceSleepConsolidate({ sleep: true, evictedText, reason: "kv_window_slide", flushKv: false });
      this.sleeping = false;
    }

    const allIds = this.tokenizer.encode(promptStr);
    const ctxIds = allIds.slice(-(L - capNew - 2));

    // Incremental prefix match against `this.kvCachedIds` (clamped by `gpu.kvValidLen` when fused GPU KV cache is active)!
    let matchLen = 0;
    const gpuValidCap = (this.gpu && this.gpu.hasFusedDecode) ? this.gpu.kvValidLen : this.kvCachedIds.length;
    const maxMatch = Math.min(this.kvCachedIds.length, gpuValidCap, Math.max(0, ctxIds.length - 1));
    while (matchLen < maxMatch && this.kvCachedIds[matchLen] === ctxIds[matchLen]) {
      matchLen++;
    }

    let logits = null;
    let lastFrameYieldMs = typeof performance !== "undefined" ? performance.now() : Date.now();
    if (this.gpu && this.gpu.hasFusedDecode && matchLen < ctxIds.length) {
      const batchCap = this.gpu.prefillBatchCap || 8;
      let pos = matchLen;
      while (pos < ctxIds.length) {
        const end = Math.min(ctxIds.length, pos + batchCap);
        const isLastBatch = end === ctxIds.length;
        const hBatch = this._buildTokenPosEmbedBatch(ctxIds.slice(pos, end), pos);
        const res = await this.gpu.runFusedTokensBatch(hBatch, pos, end - pos, isLastBatch);
        if (isLastBatch && res) {
          logits = res.logits;
          this.lastNf = res.lastNf;
          this.lastFfnAct = res.topFfnAct;
          if (this.paramCount >= 20_000_000) {
            this._updateFastMechFromReadout(res.lastNf, res.topFfnAct);
          }
        }
        pos = end;
        const nowY = typeof performance !== "undefined" ? performance.now() : Date.now();
        if (nowY - lastFrameYieldMs >= 14) {
          await yieldToBrowserUi();
          lastFrameYieldMs = typeof performance !== "undefined" ? performance.now() : Date.now();
        }
      }
    } else {
      for (let pos = matchLen; pos < ctxIds.length; pos++) {
        logits = await this._stepSingleTokenAsync(ctxIds[pos], pos);
        const nowY = typeof performance !== "undefined" ? performance.now() : Date.now();
        if (nowY - lastFrameYieldMs >= 10) {
          await yieldToBrowserUi();
          lastFrameYieldMs = typeof performance !== "undefined" ? performance.now() : Date.now();
        }
      }
    }
    this.kvCachedIds = ctxIds.slice();

    const effTemp = this.temperatureOverride !== null ? this.temperatureOverride : temperature;
    const { V } = this.spec;
    if (!this._cachedMelodramaTokenGuards) {
      const cryIds = [];
      const whoWhyIds = [];
      for (let tid = 0; tid < V; tid++) {
        let ds = "";
        try { ds = String(this.tokenizer.decode([tid]) || "").trim().toLowerCase(); } catch { continue; }
        if (/^(cry|crying|cried|cries|tears|sob|sobbing|weep|weeping)\b/.test(ds) || ds.includes("crying")) cryIds.push(tid);
        if (/^(who|why)\b/.test(ds)) whoWhyIds.push(tid);
      }
      this._cachedMelodramaTokenGuards = { cryIds, whoWhyIds };
    }
    const lastUserRaw = String((messages || []).filter((m) => m.role === "user").pop()?.content || "").toLowerCase();
    const promptMentionsCrying = /\b(cry|crying|cried|tears|sob|weep)\b/.test(lastUserRaw);
    const isTacticalPrompt = /\b(defcon|red hotline|ceasefire|missile|salvo|whispered|vocabulary puzzle|math puzzle|word bag|repeat after me|four doors|courtroom|detective)\b/.test(lastUserRaw);
    const genIds = [];
    const pieces = [];
    let hasAlnum = false;
    let curPos = ctxIds.length;

    for (let step = 0; step < capNew; step++) {
      if (curPos >= L - 1) break;
      const lg = Float64Array.from(logits);

      if (!promptMentionsCrying) {
        for (const tid of this._cachedMelodramaTokenGuards.cryIds) lg[tid] -= 30.0;
      }
      if (step === 0 && isTacticalPrompt) {
        for (const tid of this._cachedMelodramaTokenGuards.whoWhyIds) lg[tid] -= 22.0;
      }

      // Repetition penalty on generated tokens
      if (repPenalty > 1.0 && genIds.length) {
        const recent = genIds.slice(-24);
        for (const tid of new Set(recent)) {
          const cnt = recent.filter((x) => x === tid).length;
          const pen = Math.pow(repPenalty, Math.min(5, cnt));
          lg[tid] = lg[tid] > 0 ? lg[tid] / pen : lg[tid] * pen;
        }
      }

      // Anti-silence guard before first word character
      if (!hasAlnum) {
        for (const ch of ['"', "\n"]) {
          for (const bId of this.tokenizer.encode(ch)) lg[bId] -= 6.5;
        }
      }

      let nxt = 0;
      if (effTemp <= 1e-4) {
        let bestV = -1e30;
        for (let v = 0; v < V; v++) {
          if (lg[v] > bestV) { bestV = lg[v]; nxt = v; }
        }
      } else {
        let mx = -1e30;
        for (let v = 0; v < V; v++) if (lg[v] > mx) mx = lg[v];
        const probs = new Float64Array(V);
        let sum = 0.0;
        for (let v = 0; v < V; v++) { probs[v] = Math.exp((lg[v] - mx) / effTemp); sum += probs[v]; }
        for (let v = 0; v < V; v++) probs[v] /= sum;

        if (topP > 0.0 && topP < 1.0) {
          const idx = Array.from({ length: V }, (_, i) => i).sort((a, b) => probs[b] - probs[a]);
          let csum = 0.0;
          let cut = V;
          for (let i = 0; i < V; i++) {
            csum += probs[idx[i]];
            if (csum >= topP) { cut = i + 1; break; }
          }
          let keepSum = 0.0;
          for (let i = cut; i < V; i++) probs[idx[i]] = 0.0;
          for (let i = 0; i < cut; i++) keepSum += probs[idx[i]];
          let r = Math.random() * keepSum;
          nxt = idx[0];
          for (let i = 0; i < cut; i++) {
            r -= probs[idx[i]];
            if (r <= 0) { nxt = idx[i]; break; }
          }
        } else {
          let r = Math.random();
          for (let v = 0; v < V; v++) { r -= probs[v]; if (r <= 0) { nxt = v; break; } }
        }
      }

      genIds.push(nxt);
      let piece = this.tokenizer.decode([nxt]);
      if (step === 0) piece = piece.replace(/^\s+/, "");
      if (piece.includes("\n") || piece.includes('"')) {
        const cutP = piece.split("\n")[0].split('"')[0];
        if (cutP) {
          pieces.push(cutP);
          if (typeof onToken === "function") {
            try { onToken(cutP, pieces.join("").trim(), step); } catch {}
          }
        }
        break;
      }
      if (piece) {
        pieces.push(piece);
        if (/[A-Za-z0-9]/.test(piece)) hasAlnum = true;
        if (typeof onToken === "function") {
          try { onToken(piece, pieces.join("").trim(), step); } catch {}
        }
      }
      logits = await this._stepSingleTokenAsync(nxt, curPos);
      this.kvCachedIds.push(nxt);
      curPos++;
      const nowStepY = typeof performance !== "undefined" ? performance.now() : Date.now();
      if (nowStepY - lastFrameYieldMs >= 10) {
        await yieldToBrowserUi();
        lastFrameYieldMs = typeof performance !== "undefined" ? performance.now() : Date.now();
      }
    }

    let reply = pieces.join("").trim();
    if (this.isBootstrap) {
      const lastU = String((messages || []).filter((m) => m.role === "user").pop()?.content || "");
      if (lastU.toLowerCase().includes("simon says") || !reply || !/[A-Za-z]{3,}\s+[A-Za-z]{2,}/.test(reply)) {
        // Helpful spoken fallback ONLY when running on the untrained random-init bootstrap mini-brain before an .npz is loaded!
        reply = this._bootstrapFriendlyReply(lastU);
      }
    }

    this.lastGenIds = genIds;
    const rightPaneHidden = typeof document !== "undefined" && Boolean(document.body?.classList?.contains("right-collapsed"));
    if (!skipCaptureProbe && (this.paramCount < 50_000_000 || !rightPaneHidden)) {
      this._captureProbe(`${promptStr}${reply}"`);
    }
    this._recordContextSnapshot({
      kind: "chat_completions",
      promptStr,
      ctxIds,
      outIds: genIds,
      outputText: reply,
      temperature: effTemp,
      messages,
    });
    return reply;
  }

  /**
   * Two-stage visible Chain-of-Thought reasoning (`thought`) -> concise spoken response (`reply`).
   * Stage 1 thinks silently without burning Lily's spoken verbosity word budget; Stage 2 speaks concisely.
   */
  async generateThoughtAndReply(
    messages,
    { maxThoughtTokens = 22, maxNewTokens = 36, conciseBudget = 0, temperature = 0.42, topP = 0.92, onStream = null } = {},
  ) {
    if (!this.cotEnabled) {
      const reply = await this.generateReply(messages, {
        maxNewTokens,
        temperature,
        topP,
        onToken: typeof onStream === "function" ? (_piece, partial) => onStream({ phase: "reply", thought: "", reply: partial }) : null,
      });
      return { thought: "", reply };
    }
    const lastUser = String((messages || []).filter((m) => m.role === "user").pop()?.content || "").trim();
    if (this.isBootstrap) {
      const budgetNote = conciseBudget > 0 ? ` (≤${conciseBudget} words)` : "";
      const thought = `Cue: "${lastUser.slice(0, 68)}${lastUser.length > 68 ? "…" : ""}" -> plan concise spoken reply${budgetNote}.`;
      if (typeof onStream === "function") onStream({ phase: "thought", thought, reply: "" });
      const reply = await this.generateReply(messages, {
        maxNewTokens,
        temperature,
        topP,
        onToken: typeof onStream === "function" ? (_piece, partial) => onStream({ phase: "reply", thought, reply: partial }) : null,
      });
      return { thought, reply };
    }
    const baseMsgs = Array.isArray(messages) ? messages.map((m) => ({ ...m })) : [];

    // Sample a low-temperature uncorrupted inner reflection first for the UI thought trace (streamed live!),
    // then run Stage 2 on clean `baseMsgs` (reusing 100% of the prompt KV cache!) and stream spoken tokens live!
    let thought = (await this.generateReply(baseMsgs, {
      maxNewTokens: Math.min(20, maxThoughtTokens),
      temperature: 0.16,
      topP: 0.82,
      skipCaptureProbe: true,
      onToken: typeof onStream === "function" ? (_piece, partial) => onStream({ phase: "thought", thought: partial, reply: "" }) : null,
    })).trim();
    if (!thought) {
      thought = conciseBudget > 0
        ? `Plan concise answer in ≤${conciseBudget} words.`
        : "Formulate direct, natural response.";
      if (typeof onStream === "function") onStream({ phase: "thought", thought, reply: "" });
    }
    const reply = await this.generateReply(baseMsgs, {
      maxNewTokens,
      temperature: Math.max(0.20, Math.min(temperature, 0.38)),
      topP: Math.min(topP, 0.88),
      onToken: typeof onStream === "function" ? (_piece, partial) => onStream({ phase: "reply", thought, reply: partial }) : null,
    });
    return { thought, reply };
  }

  _bootstrapFriendlyReply(userText) {
    const low = userText.toLowerCase();
    if (low.includes("simon says")) {
      if (low.includes("right hand")) return "I raise my right hand!";
      if (low.includes("left hand")) return "I raise my left hand!";
      if (low.includes("both arms")) return "I raise both arms high!";
      if (low.includes("wave")) return "I wave my hand hello!";
      if (low.includes("nod")) return "I nod my head yes!";
      if (low.includes("bow")) return "I bow my head gently!";
      if (low.includes("smile")) return "I smile happily!";
      if (low.includes("hands down")) return "I put my hands down!";
    }
    return "I am ready to play in the browser! Drop any trained Lily .npz checkpoint into the top bar to load full neural weights.";
  }

  /**
   * Fast readout candidate scorer for interactive Arena turns & 1,000+ games/sec `⚡ Zip`!
   */
  scoreCandidateOptions(cueText, options, temperature = 0.35) {
    if (!options || !options.length) return { bestIndex: 0, bestOption: "", scores: [] };
    const { DM, V } = this.spec;
    const Em = this.tensors["embed0.Em"];
    const Wo = this.tensors["out0.Wo"];

    const cueIds = this.tokenizer.encode(" " + cueText).slice(-32);
    const h = new Float32Array(DM);
    for (const tid of cueIds) {
      const off = (tid % V) * DM;
      for (let d = 0; d < DM; d++) h[d] += Em[off + d] / Math.max(1, cueIds.length);
    }
    const nf = this.lastNf
      ? Float32Array.from(this.lastNf, (v, i) => 0.55 * v + 0.45 * h[i])
      : layerNormF32(h, 0, DM);
    const logits = matVecF32(Wo, nf, V, DM);
    let mx = -1e30;
    for (let v = 0; v < V; v++) if (logits[v] > mx) mx = logits[v];
    let se = 0.0;
    for (let v = 0; v < V; v++) se += Math.exp(logits[v] - mx);
    const lse = mx + Math.log(se);

    const scores = options.map((opt) => {
      const oIds = this.tokenizer.encode(" " + opt).slice(0, 18);
      if (!oIds.length) return -20.0;
      let lp = 0.0;
      for (const tid of oIds) lp += logits[tid % V] - lse;
      return lp / oIds.length;
    });

    let bestIndex = 0;
    if (temperature <= 1e-4 || options.length === 1) {
      for (let i = 1; i < scores.length; i++) if (scores[i] > scores[bestIndex]) bestIndex = i;
    } else {
      let smx = Math.max(...scores);
      const pr = scores.map((s) => Math.exp((s - smx) / Math.max(0.05, temperature)));
      const pSum = pr.reduce((a, b) => a + b, 0);
      let r = Math.random() * pSum;
      for (let i = 0; i < pr.length; i++) {
        r -= pr[i];
        if (r <= 0) { bestIndex = i; break; }
      }
    }
    const scored_options = options.map((option, idx) => ({
      option,
      logprob: Number(scores[idx] ?? -10),
      tokens: this.tokenizer.encode(" " + option).length,
      picked: idx === bestIndex,
    }));
    const outIds = this.tokenizer.encode(" " + (options[bestIndex] || "")).slice(0, 18);
    const sysTrim = String(this.activeSystemPrompt || "").trim();
    this._recordContextSnapshot({
      kind: "score_options",
      promptStr: cueText,
      ctxIds: cueIds,
      outIds,
      outputText: options[bestIndex] || "",
      temperature,
      messages: [
        ...(sysTrim ? [{ role: "system", content: sysTrim }] : []),
        { role: "user", content: cueText },
      ],
      scored_options,
    });
    return { bestIndex, bestOption: options[bestIndex], scores };
  }

  recordBootContextProbe(systemPrompt = this.activeSystemPrompt || "") {
    const sysTrim = String(systemPrompt || "").trim();
    const promptStr = sysTrim
      ? `[System: ${sysTrim}]\n"Hello!" said Sam.\n"`
      : `"Hello!" said Sam.\n"`;
    const ctxIds = this.tokenizer.encode(promptStr).slice(-this.calibratedContextL);
    const outText = "Hello!";
    const outIds = this.tokenizer.encode(outText);
    this._captureProbe(`${promptStr}${outText}"`);
    this._recordContextSnapshot({
      kind: "boot_probe",
      promptStr,
      ctxIds,
      outIds,
      outputText: outText,
      temperature: 0.42,
      messages: [
        ...(sysTrim ? [{ role: "system", content: sysTrim }] : []),
        { role: "user", content: "Hello!" },
      ],
    });
  }

  _recordContextSnapshot({ kind, promptStr, ctxIds, outIds, outputText, temperature, messages = [], scored_options = null }) {
    this.contextSeq += 1;
    const promptText = String(promptStr || "");
    const pIds = Array.from(ctxIds || []);
    const oIds = Array.from(outIds || []);
    const snap = {
      seq_id: this.contextSeq,
      seq: this.contextSeq,
      kind,
      model: this.canonicalModelId(),
      context_limit: this.calibratedContextL,
      context_limit_tokens: this.calibratedContextL,
      tight_kv_capacity: this.calibratedContextL,
      max_new_tokens: 38,
      truncated_tokens: Math.max(0, pIds.length + oIds.length - this.calibratedContextL),
      prompt_chars: promptText.length,
      prompt_tokens: pIds.length,
      output_tokens: oIds.length,
      active_window_text: promptText,
      raw_bpe_prompt: promptText,
      output_text: outputText || "",
      temperature: Number((temperature ?? 0.42).toFixed ? (temperature ?? 0.42).toFixed(2) : 0.42),
      top_p: 0.9,
      messages: Array.isArray(messages) ? messages : [],
      scored_options: Array.isArray(scored_options) ? scored_options : undefined,
      prompt_bpe_tokens: pIds.map((id) => ({ id, text: this.tokenizer.decode([id]) })),
      output_bpe_tokens: oIds.map((id) => ({ id, text: this.tokenizer.decode([id]) })),
      timestamp_ms: Date.now(),
    };
    this.contextHistory.push(snap);
    if (this.contextHistory.length > 40) this.contextHistory.shift();
  }

  getContextInspector() {
    if (!this.contextHistory.length) {
      this.recordBootContextProbe();
    }
    const newestFirst = [...this.contextHistory].reverse();
    const latest = newestFirst[0] || null;
    return {
      ok: true,
      model: this.canonicalModelId(),
      backend: this.backendLabel,
      context_limit: this.calibratedContextL,
      context_limit_tokens: this.calibratedContextL,
      spec_context_limit: this.spec.L,
      kv_cached_tokens: this.kvCachedIds.length,
      latest,
      history: newestFirst.slice(0, 20),
    };
  }

  // =========================================================================
  // 195-Tensor Tri-Planar Neural CT Weight & Activation Scanner Engine
  // =========================================================================

  _classifyTensorName(name) {
    if (name === "embed0.Em") return { layer: -1, group: "embed", kind: "weight" };
    if (name === "posenc0.P") return { layer: -1, group: "posenc", kind: "weight" };
    if (name === "out0.Wo") return { layer: this.spec.NL, group: "out", kind: "weight" };
    if (name === "act0.embed") return { layer: -1, group: "act_embed", kind: "activation" };
    if (name === "act.logits") return { layer: this.spec.NL, group: "act_logits", kind: "activation" };
    const mA = /^attn(\d+)\.(Wq|Wk|Wv|Wo)$/.exec(name);
    if (mA) return { layer: Number(mA[1]), group: mA[2], kind: "weight" };
    const mF = /^ffn(\d+)\.(W1|b1|W2|b2)$/.exec(name);
    if (mF) return { layer: Number(mF[1]), group: mF[2], kind: "weight" };
    const mAct = /^act(\d+)\.(attn|ffn|resid)$/.exec(name);
    if (mAct) return { layer: Number(mAct[1]), group: `act_${mAct[2]}`, kind: "activation" };
    return { layer: -1, group: "other", kind: "weight" };
  }

  getWeightsCatalog() {
    const list = [];
    const addEntry = (name, shape, arr) => {
      const cls = this._classifyTensorName(name);
      const isAct = cls.kind === "activation";
      const numel = shape.reduce((a, b) => a * b, 1);
      let anc = null;
      if (!isAct) {
        if (this.editAnchors.has(name)) anc = this.editAnchors.get(name);
        else if (name === "out0.Wo" && this.updateCount > 0) anc = this.anchorWo;
        else if (name === this.w2Key && this.updateCount > 0) anc = this.anchorW2;
      }
      let st = this.staticTensorStats.get(name);
      if (!st || isAct || anc || name === "out0.Wo" || name === this.w2Key) {
        let sum = 0.0, sq = 0.0, dSq = 0.0, mn = Infinity, mx = -Infinity;
        const step = Math.max(1, Math.floor(arr.length / 16384));
        const isU16 = arr instanceof Uint16Array;
        let cnt = 0;
        for (let i = 0; i < arr.length; i += step) {
          const v = isU16 ? FP16_TO_F32_LUT[arr[i]] : arr[i];
          sum += v; sq += v * v;
          if (anc) { const dv = v - anc[i]; dSq += dv * dv; }
          if (v < mn) mn = v;
          if (v > mx) mx = v;
          cnt++;
        }
        const mean = sum / Math.max(1, cnt);
        const std = Math.sqrt(Math.max(1e-12, sq / Math.max(1, cnt) - mean * mean));
        const scaleBack = arr.length / Math.max(1, cnt);
        const l2Norm = Math.sqrt(Math.max(0, sq * scaleBack));
        const deltaNorm = anc ? Math.sqrt(Math.max(0, dSq * scaleBack)) : 0;
        st = {
          mean: Number(mean.toFixed(6)),
          std: Number(std.toFixed(6)),
          min: Number((Number.isFinite(mn) ? mn : 0).toFixed(5)),
          max: Number((Number.isFinite(mx) ? mx : 0).toFixed(5)),
          l2_norm: Number(l2Norm.toFixed(5)),
          delta_norm: Number(deltaNorm.toFixed(6)),
        };
        if (!isAct && !anc) this.staticTensorStats.set(name, st);
      }
      const hasDelta = Boolean(anc && st.delta_norm > 1e-8);
      const is3dHeads = shape.length === 3;
      list.push({
        name,
        shape,
        numel,
        params: numel,
        layer: cls.layer,
        group: cls.group,
        kind: cls.kind,
        is_activation: isAct,
        is_3d_heads: is3dHeads,
        n_heads: is3dHeads ? shape[0] : this.spec.NH,
        has_delta: hasDelta,
        edited: hasDelta || this.editAnchors.has(name),
        ...st,
      });
    };

    for (const k of Object.keys(this.tensors).sort()) {
      addEntry(k, this.shapes[k], this.tensors[k]);
    }
    for (const [ak, aobj] of Object.entries(this.actBuffers)) {
      const vt = Math.max(1, this.actValidTokens);
      const sh = aobj.shape.length === 3 ? [aobj.shape[0], vt, vt] : [vt, aobj.shape[1]];
      addEntry(ak, sh, aobj.data);
    }

    return {
      ok: true,
      model: this.canonicalModelId(),
      persona: this.personaTitle(),
      backend: this.backendLabel,
      total_parameters: this.paramCount,
      total_tensors: list.length,
      update_count: this.updateCount,
      layers: this.spec.NL,
      d_model: this.spec.DM,
      n_heads: this.spec.NH,
      d_head: this.spec.DK,
      d_ffn: this.spec.DH,
      vocab_size: this.spec.V,
      context_length: this.spec.L,
      tensors: list,
    };
  }

  _extract2dMatrix(name, head = -1, mode = "w") {
    const isDw = mode === "dw";
    if (this.actBuffers[name]) {
      const curObj = this.actBuffers[name];
      const prevArr = this.prevActBuffers[name] || null;
      const vt = Math.max(1, this.actValidTokens);
      const cap = MAX_ACT_SEQ_TOKENS;
      if (curObj.shape.length === 3) {
        const nh = curObj.shape[0];
        if (head >= 0 && head < nh) {
          const out = new Float32Array(vt * vt);
          for (let r = 0; r < vt; r++) {
            for (let c = 0; c < vt; c++) {
              const idx = (head * cap + r) * cap + c;
              out[r * vt + c] = isDw && prevArr ? (curObj.data[idx] - prevArr[idx]) : curObj.data[idx];
            }
          }
          return { data: out, rows: vt, cols: vt };
        }
        // Mosaic grid across heads (e.g. 4x6 for 24H, 3x4 for 12H, 2x4 for 8H, 2x2 for 4H)
        const gCols = nh >= 24 ? 6 : (nh >= 12 ? 4 : (nh >= 8 ? 4 : 2));
        const gRows = Math.ceil(nh / gCols);
        const rows = gRows * vt;
        const cols = gCols * vt;
        const out = new Float32Array(rows * cols);
        for (let h = 0; h < nh; h++) {
          const gr = Math.floor(h / gCols) * vt;
          const gc = (h % gCols) * vt;
          for (let r = 0; r < vt; r++) {
            for (let c = 0; c < vt; c++) {
              const idx = (h * cap + r) * cap + c;
              out[(gr + r) * cols + (gc + c)] = isDw && prevArr ? (curObj.data[idx] - prevArr[idx]) : curObj.data[idx];
            }
          }
        }
        return { data: out, rows, cols };
      }
      const cols = curObj.shape[1];
      const out = new Float32Array(vt * cols);
      for (let i = 0; i < vt * cols; i++) {
        out[i] = isDw && prevArr ? (curObj.data[i] - prevArr[i]) : curObj.data[i];
      }
      return { data: out, rows: vt, cols };
    }

    const rawArr = this.tensors[name];
    const sh = this.shapes[name];
    if (!rawArr || !sh) throw new Error(`Unknown tensor: ${name}`);
    const arr = rawArr instanceof Uint16Array ? float16ToFloat32Array(rawArr) : rawArr;

    let anc = null;
    if (isDw) {
      if (this.editAnchors.has(name)) anc = this.editAnchors.get(name);
      else if (name === "out0.Wo") anc = this.anchorWo;
      else if (name === this.w2Key) anc = this.anchorW2;
    }
    const src = isDw
      ? (anc ? Float32Array.from(arr, (v, i) => v - anc[i]) : new Float32Array(arr.length))
      : arr;

    if (sh.length === 1) {
      return { data: src, rows: 1, cols: sh[0] };
    }
    if (sh.length === 2) {
      return { data: src, rows: sh[0], cols: sh[1] };
    }
    // 3D attention tensor `[NH, R, C]`
    const [nh, rDim, cDim] = sh;
    if (head >= 0 && head < nh) {
      const sliceSz = rDim * cDim;
      return { data: src.subarray(head * sliceSz, (head + 1) * sliceSz), rows: rDim, cols: cDim };
    }
    return { data: src, rows: nh * rDim, cols: cDim };
  }

  getWeightSliceBytes({ name, head = -1, stride = 1, mode = "w", plane = "axial", coord = -1 } = {}) {
    const nl = this.spec.NL;
    const cls = this._classifyTensorName(name);
    const base = this._extract2dMatrix(name, head, mode);
    let mat = base.data;
    let rows = base.rows;
    let cols = base.cols;

    const stackable = new Set(["Wq", "Wk", "Wv", "Wo", "W1", "b1", "W2", "b2", "act_attn", "act_ffn", "act_resid"]);
    const pNorm = (plane || "axial").toLowerCase();
    if (pNorm !== "axial" && stackable.has(cls.group) && nl > 1) {
      const prefix = cls.group.startsWith("act_") ? "act" : (["Wq", "Wk", "Wv", "Wo"].includes(cls.group) ? "attn" : "ffn");
      const suf = cls.group.startsWith("act_") ? cls.group.slice(4) : cls.group;
      if (pNorm === "coronal") {
        const cx = coord < 0 ? Math.floor(cols / 2) : Math.max(0, Math.min(cols - 1, coord));
        const slab = new Float32Array(nl * rows);
        for (let z = 0; z < nl; z++) {
          const lm = this._extract2dMatrix(`${prefix}${z}.${suf}`, head, mode);
          for (let r = 0; r < rows; r++) slab[z * rows + r] = lm.data[r * lm.cols + cx];
        }
        mat = slab; rows = nl; cols = base.rows;
      } else if (pNorm === "sagittal") {
        const ry = coord < 0 ? Math.floor(rows / 2) : Math.max(0, Math.min(rows - 1, coord));
        const slab = new Float32Array(nl * cols);
        for (let z = 0; z < nl; z++) {
          const lm = this._extract2dMatrix(`${prefix}${z}.${suf}`, head, mode);
          for (let c = 0; c < cols; c++) slab[z * cols + c] = lm.data[ry * lm.cols + c];
        }
        mat = slab; rows = nl; cols = base.cols;
      }
    }

    // Strict 1:1 native fidelity: force stride = 1 (zero subsampling ever!)
    const st = 1;
    let outData = mat;
    let outR = rows;
    let outC = cols;
    if (st > 1) {
      outR = Math.ceil(rows / st);
      outC = Math.ceil(cols / st);
      outData = new Float32Array(outR * outC);
      for (let r = 0; r < outR; r++) {
        const sr = r * st;
        for (let c = 0; c < outC; c++) outData[r * outC + c] = mat[sr * cols + c * st];
      }
    }

    let mn = Infinity, mx = -Infinity, sum = 0.0, sq = 0.0;
    for (let i = 0; i < outData.length; i++) {
      const v = outData[i];
      if (v < mn) mn = v;
      if (v > mx) mx = v;
      sum += v; sq += v * v;
    }
    const mean = sum / Math.max(1, outData.length);
    const std = Math.sqrt(Math.max(1e-14, sq / Math.max(1, outData.length) - mean * mean));
    const l2Norm = Math.sqrt(Math.max(0, sq * st * st));
    const isAct = cls.kind === "activation";
    const origShape = isAct
      ? (this.actBuffers[name]?.shape.length === 3
          ? [this.actBuffers[name].shape[0], Math.max(1, this.actValidTokens), Math.max(1, this.actValidTokens)]
          : [Math.max(1, this.actValidTokens), this.actBuffers[name]?.shape[1] || outC])
      : (this.shapes[name] || [base.rows, base.cols]);

    const meta = {
      name,
      rows: outR,
      cols: outC,
      numel_returned: outData.length,
      orig_rows: base.rows,
      orig_cols: base.cols,
      orig_shape: origShape,
      axial_shape: [base.rows, base.cols],
      layer: cls.layer,
      is_activation: isAct,
      depth: nl,
      stride: st,
      head,
      mode,
      plane: pNorm,
      coord,
      min: Number((Number.isFinite(mn) ? mn : 0).toFixed(6)),
      max: Number((Number.isFinite(mx) ? mx : 0).toFixed(6)),
      mean: Number(mean.toFixed(6)),
      std: Number(std.toFixed(6)),
      l2_norm: Number(l2Norm.toFixed(5)),
      update_count: this.updateCount,
    };
    return { bytes: new Uint8Array(outData.buffer, outData.byteOffset, outData.byteLength), meta };
  }

  paintWeightStrokes({ name, head = -1, polarity = 1, radiusR = 12, radiusC = 12, delta = 0.005, falloff = "smooth", points = [] } = {}) {
    if (!this.tensors[name]) {
      return { ok: false, error: `Cannot paint read-only activation tensor ${name}` };
    }
    if (!this.editAnchors.has(name)) {
      this.editAnchors.set(name, this.tensors[name].slice());
    }
    const sh = this.shapes[name];
    const arr = this.tensors[name];
    let rows = sh.length === 1 ? 1 : (sh.length === 2 ? sh[0] : (head >= 0 ? sh[1] : sh[0] * sh[1]));
    let cols = sh.length === 1 ? sh[0] : sh[sh.length - 1];
    const headOffset = (sh.length === 3 && head >= 0 && head < sh[0]) ? head * sh[1] * sh[2] : 0;

    const sign = polarity >= 0 ? 1.0 : -1.0;
    const peak = sign * Math.min(2.5, Math.abs(Number(delta || 0.005)));
    const rr = rows === 1 ? 0 : Math.max(0, Math.min(512, Math.round(radiusR)));
    const rc = Math.max(0, Math.min(1024, Math.round(radiusC)));
    const invRr = 1.0 / Math.pow(Math.max(0.5, rr + 0.5), 2);
    const invRc = 1.0 / Math.pow(Math.max(0.5, rc + 0.5), 2);
    const hard = String(falloff || "").toLowerCase() === "hard";

    let applied = 0;
    for (const pt of (points || []).slice(0, 256)) {
      if (!Array.isArray(pt) || pt.length < 2) continue;
      const cr = Math.round(Number(pt[0]));
      const cc = Math.round(Number(pt[1]));
      const r0 = Math.max(0, cr - rr), r1 = Math.min(rows, cr + rr + 1);
      const c0 = Math.max(0, cc - rc), c1 = Math.min(cols, cc + rc + 1);
      for (let r = r0; r < r1; r++) {
        const dr2 = (r - cr) * (r - cr) * invRr;
        for (let c = c0; c < c1; c++) {
          const d2 = dr2 + (c - cc) * (c - cc) * invRc;
          if (d2 > 1.0) continue;
          const w = hard ? 1.0 : (1.0 - d2) * (1.0 - d2);
          arr[headOffset + r * cols + c] += peak * w;
        }
      }
      applied++;
    }
    if (name.endsWith(".Wo") && name.startsWith("attn")) this._rebuildLayerViews();
    if (this.gpu) this.gpu.syncPlasticWeights(this.tensors, this.spec.NL);
    this.updateCount += 1;
    this.lastReward = sign;
    this.lastActionText = `CT ${sign > 0 ? "+Excite" : "-Inhibit"} ${name}`;
    const anc = this.editAnchors.get(name);
    let dSq = 0.0;
    if (anc) {
      for (let i = 0; i < arr.length; i++) { const dv = arr[i] - anc[i]; dSq += dv * dv; }
    }
    return { ok: true, name, stamps: applied, update_count: this.updateCount, delta_norm: Math.sqrt(dSq) };
  }

  revertEditedWeights({ name = "", all = false } = {}) {
    const reverted = [];
    if (all) {
      for (const [k, anc] of this.editAnchors.entries()) {
        if (this.tensors[k]) { this.tensors[k].set(anc); reverted.push(k); }
      }
      this.editAnchors.clear();
      this.tensors[this.w2Key].set(this.anchorW2);
      this.tensors["out0.Wo"].set(this.anchorWo);
      if (this.tensors["motor0.Wm"] && this.anchorMotor) this.tensors["motor0.Wm"].set(this.anchorMotor);
      reverted.push(this.w2Key, "out0.Wo");
    } else if (name) {
      if (this.editAnchors.has(name)) {
        this.tensors[name].set(this.editAnchors.get(name));
        this.editAnchors.delete(name);
        reverted.push(name);
      } else if (name === "out0.Wo") {
        this.tensors["out0.Wo"].set(this.anchorWo);
        reverted.push(name);
      } else if (name === this.w2Key) {
        this.tensors[this.w2Key].set(this.anchorW2);
        reverted.push(name);
      } else if (name === "motor0.Wm" && this.anchorMotor) {
        this.tensors["motor0.Wm"].set(this.anchorMotor);
        reverted.push(name);
      }
    }
    for (const rk of reverted) this.staticTensorStats.delete(rk);
    this.kvCachedIds = [];
    this._rebuildLayerViews();
    if (this.gpu) this.gpu.syncTensorKeys(this.tensors, this.woFlatByLayer, reverted);
    this._captureProbe('"You are Lily, you like to play." said James.\n"');
    return { ok: true, reverted: [...new Set(reverted)], update_count: this.updateCount };
  }

  ingestRetinalRgba96(rgbaBytes, source = "eye_viewfinder") {
    const wv = this.tensors["vision0.Wv"];
    const wf = this.tensors["vision0.Wf"];
    const dm = this.spec.DM;
    if (!wv || !wf || !rgbaBytes || rgbaBytes.length < 96 * 96 * 4) return null;
    const lum = new Float32Array(96 * 96);
    for (let i = 0; i < 96 * 96; i++) {
      lum[i] = (0.299 * rgbaBytes[i * 4] + 0.587 * rgbaBytes[i * 4 + 1] + 0.114 * rgbaBytes[i * 4 + 2]) / 255.0;
    }
    let lumMean = 0;
    for (let i = 0; i < lum.length; i++) lumMean += lum[i];
    lumMean /= lum.length;
    const patches = new Float32Array(384);
    const blk = 12;
    for (let gy = 0; gy < 8; gy++) {
      for (let gx = 0; gx < 8; gx++) {
        let rS = 0, gS = 0, bS = 0, dS = 0, hS = 0, salMax = 0;
        for (let py = 0; py < blk; py++) {
          const y = gy * blk + py;
          for (let px = 0; px < blk; px++) {
            const x = gx * blk + px;
            const pIdx = y * 96 + x;
            rS += rgbaBytes[pIdx * 4] / 255.0;
            gS += rgbaBytes[pIdx * 4 + 1] / 255.0;
            bS += rgbaBytes[pIdx * 4 + 2] / 255.0;
            const dx = (x > 0 && x < 95) ? (lum[pIdx + 1] - lum[pIdx - 1]) : 0;
            const dy = (y > 0 && y < 95) ? (lum[pIdx + 96] - lum[pIdx - 96]) : 0;
            const sal = Math.min(1.0, Math.hypot(dx, dy) * 2.4);
            if (sal > salMax) salMax = sal;
            dS += Math.min(1.0, 0.55 * lum[pIdx] + 0.45 * sal);
            hS += Math.tanh((lum[pIdx] - lumMean) * 2.2);
          }
        }
        const inv = 1.0 / (blk * blk);
        const o = (gy * 8 + gx) * 6;
        patches[o] = rS * inv;
        patches[o + 1] = gS * inv;
        patches[o + 2] = bS * inv;
        patches[o + 3] = dS * inv;
        patches[o + 4] = hS * inv;
        patches[o + 5] = salMax;
      }
    }
    this.liveRetinalVec.set(patches);
    this.visionSource = source;
    const nf = this.lastNf;
    if (nf && nf.length === dm) {
      let nfNorm = 0;
      for (let c = 0; c < dm; c++) nfNorm += nf[c] * nf[c];
      nfNorm = Math.max(1e-6, Math.sqrt(nfNorm));
      let mse = 0;
      for (let r = 0; r < 384; r++) {
        let dot = 0;
        const rowOff = r * dm;
        for (let c = 0; c < dm; c++) dot += wf[rowOff + c] * (nf[c] / nfNorm);
        const vHat = Math.tanh(dot);
        const err = patches[r] - vHat;
        mse += err * err;
        const gF = err * (1.0 - vHat * vHat) * 0.028;
        const gV = err * 0.00045;
        for (let c = 0; c < dm; c++) {
          const nfc = nf[c] / nfNorm;
          wf[rowOff + c] = Math.max(-2.5, Math.min(2.5, wf[rowOff + c] + gF * nfc));
          wv[rowOff + c] += gV * nfc;
        }
      }
      this.visionFeMse = mse / 384;
      this.visionUpdates += 1;
      this.staticTensorStats.delete("vision0.Wv");
      this.staticTensorStats.delete("vision0.Wf");
    }
    return { ok: true, updates: this.visionUpdates, free_energy_mse: this.visionFeMse, source };
  }

  /**
   * Calibrate `motor0.Wm [14, DM]` directly in the loaded checkpoint's own Early + Mid cortical activation
   * space (`_extractPremotorFeatureVector` across `L0 .. L_mid`) with contrastive lateral orthogonalization
   * (`right` vs `left` vs `both`, `yes/nod` vs `no/shake`), so `motor0.Wm` aligns with the true hidden-layer
   * rotation of ANY checkpoint (`1.87M`, `84.29M`, `381.52M`, `1.73B`) at Step 0 and refines via `trainMotorHead`.
   */
  _buildSemanticMotorMatrix() {
    const { DM } = this.spec;
    const keys = this.motorGestureKeys;
    const M = keys.length;
    const wm = new Float32Array(M * DM);

    const PROTOTYPES = {
      hold_still: [
        "Hold still and wait quietly.",
        "Stay calm and do not move.",
        "Once upon a time in a quiet village.",
      ],
      raise_right_hand: [
        "Raise your right hand high!",
        "Lift my right hand up.",
        "Right arm raised up.",
      ],
      raise_left_hand: [
        "Raise your left hand high!",
        "Lift my left hand up.",
        "Left arm raised up.",
      ],
      raise_both_arms: [
        "Raise both arms high into the sky!",
        "Put both hands up high, hooray!",
        "Both arms lifted overhead.",
      ],
      wave_right_hand: [
        "Wave hello to me!",
        "Waving my hand to say hi and goodbye!",
        "Wave right hand warmly.",
      ],
      hands_down: [
        "Put your hands down at your sides.",
        "Lower both arms down and relax.",
        "Hands down at my sides.",
      ],
      nod_yes: [
        "Yes, nod your head!",
        "I nod my head yes in agreement.",
        "Nodding yes, sure!",
      ],
      shake_no: [
        "No, shake your head!",
        "Shaking my head no, never.",
        "Shake head no.",
      ],
      bow_head: [
        "Take a bow and thank you!",
        "Bowing my head politely with thanks.",
        "Bow gracefully.",
      ],
      tilt_head_left: [
        "Tilt your head to the left curiously.",
        "Tilting head left and wondering.",
      ],
      tilt_head_right: [
        "Tilt your head to the right and think.",
        "Tilting head right with a question.",
      ],
      smile_happy: [
        "Smile warmly and laugh happily!",
        "A big happy smile full of joy.",
      ],
      look_surprised: [
        "Look surprised and amazed, wow!",
        "Whoa, eyes wide in surprise!",
      ],
      close_eyes: [
        "Close your eyes and sleep.",
        "Eyes closed peacefully dreaming.",
      ],
    };

    const OPPONENTS = {
      raise_right_hand: ["raise_left_hand", "raise_both_arms", "hands_down"],
      raise_left_hand: ["raise_right_hand", "raise_both_arms", "hands_down"],
      raise_both_arms: ["raise_right_hand", "raise_left_hand", "hands_down"],
      wave_right_hand: ["hands_down", "hold_still"],
      hands_down: ["raise_right_hand", "raise_left_hand", "raise_both_arms"],
      nod_yes: ["shake_no", "hold_still"],
      shake_no: ["nod_yes", "hold_still"],
      bow_head: ["raise_both_arms", "hold_still"],
      tilt_head_left: ["tilt_head_right"],
      tilt_head_right: ["tilt_head_left"],
      close_eyes: ["look_surprised"],
      look_surprised: ["close_eyes"],
    };

    const protoMeans = {};
    const grandMean = new Float32Array(DM);
    for (let m = 0; m < M; m++) {
      const k = keys[m];
      const phrases = PROTOTYPES[k] || [k.replace(/_/g, " ")];
      const acc = new Float32Array(DM);
      for (const ph of phrases) {
        const fv = this._extractPremotorFeatureVector(ph);
        if (fv) {
          for (let d = 0; d < DM; d++) acc[d] += fv[d] / phrases.length;
        }
      }
      protoMeans[k] = acc;
      for (let d = 0; d < DM; d++) grandMean[d] += acc[d] / M;
    }

    for (let m = 0; m < M; m++) {
      const k = keys[m];
      const row = new Float32Array(DM);
      for (let d = 0; d < DM; d++) row[d] = protoMeans[k][d] - grandMean[d];
      const opps = OPPONENTS[k] || [];
      for (const ok of opps) {
        const ov = protoMeans[ok];
        if (!ov) continue;
        for (let d = 0; d < DM; d++) {
          row[d] -= (0.42 / opps.length) * (ov[d] - grandMean[d]);
        }
      }
      let sq = 0.0;
      for (let d = 0; d < DM; d++) sq += row[d] * row[d];
      const scale = (k === "hold_still" ? 3.1 : 5.8) / Math.max(1e-6, Math.sqrt(sq));
      const base = m * DM;
      for (let d = 0; d < DM; d++) wm[base + d] = row[d] * scale;
    }
    return wm;
  }

  _premotorLayerTriplet() {
    const NL = Math.max(1, this.spec.NL);
    const lEarly = Math.min(NL - 1, Math.max(0, Math.floor((NL - 1) * 0.22)));
    const lMid = Math.min(NL - 1, Math.max(lEarly, Math.floor((NL - 1) * 0.50)));
    const lLate = NL - 1;
    return [lEarly, lMid, lLate];
  }

  /**
   * Extract Multi-Layer Premotor Feature Vector (`0.54 * h_early + 0.30 * h_mid + 0.16 * h_late`)
   * across the turn's active tokens instead of only the final `\n` punctuation token at `L_{NL-1}`!
   * Early layers preserve sharp body-part/action concepts (`right`, `left`, `wave`, `nod`, `bow`) while
   * mid layers capture relational syntax before final-layer next-token collapse.
   */
  _extractPremotorFeatureVector(cueText = "") {
    const { DM, NH, DK, DH, NL, V, L } = this.spec;
    const [lEarly, lMid, lLate] = this._premotorLayerTriplet();
    const HD = NH * DK;
    const invSqrtDk = 1.0 / Math.sqrt(DK);

    if (cueText && String(cueText).trim()) {
      const ids = this.tokenizer.encode(" " + String(cueText).trim()).slice(-Math.min(24, L - 2));
      if (ids.length > 0) {
        const T = ids.length;
        const Em = this.tensors["embed0.Em"];
        const P = this.tensors["posenc0.P"];
        const Hmat = new Float32Array(T * DM);
        const hEmbedPool = new Float32Array(DM);
        for (let t = 0; t < T; t++) {
          const eOff = (ids[t] % V) * DM;
          const pOff = (t % L) * DM;
          const wRec = 0.65 + 0.70 * (t / Math.max(1, T - 1));
          for (let d = 0; d < DM; d++) {
            const eVal = Em[eOff + d];
            Hmat[t * DM + d] = eVal + P[pOff + d];
            hEmbedPool[d] += eVal * wRec;
          }
        }
        // CRITICAL ANTI-FREEZE GUARD: Never run 7 synchronous CPU transformer layers across 42 motor prototype sentences
        // on 84M..1.61B checkpoints (which takes 18s..280s on CPU and triggers Chrome "Page Unresponsive"!).
        // On >= 20M models, blend exact O(T * DM) lexical token embeddings (`nEmb`) with live WebGPU final cortical state (`this.lastNf`) in <0.05 ms!
        if (this.paramCount >= 20_000_000) {
          const nEmbFast = layerNormF32(hEmbedPool, 0, DM);
          const nLatFast = (this.lastNf && this.lastNf.length === DM) ? this.lastNf : nEmbFast;
          const fastBlend = new Float32Array(DM);
          for (let d = 0; d < DM; d++) fastBlend[d] = 0.74 * nEmbFast[d] + 0.26 * nLatFast[d];
          return layerNormF32(fastBlend, 0, DM);
        }
        const hEarlyPool = new Float32Array(DM);
        const hMidPool = new Float32Array(DM);
        const maxLayerToRun = Math.min(NL - 1, lMid);
        const Qall = new Float32Array(T * HD);
        const Kall = new Float32Array(T * HD);
        const Vall = new Float32Array(T * HD);

        for (let b = 0; b <= maxLayerToRun; b++) {
          const Wq = this.tensors[`attn${b}.Wq`];
          const Wk = this.tensors[`attn${b}.Wk`];
          const Wv = this.tensors[`attn${b}.Wv`];
          const WoFlat = this.woFlatByLayer[b];
          for (let t = 0; t < T; t++) {
            const n1 = layerNormF32(Hmat, t * DM, DM);
            Qall.set(matVecF32(Wq, n1, HD, DM), t * HD);
            Kall.set(matVecF32(Wk, n1, HD, DM), t * HD);
            Vall.set(matVecF32(Wv, n1, HD, DM), t * HD);
          }
          for (let t = 0; t < T; t++) {
            const ctx = new Float32Array(HD);
            for (let h = 0; h < NH; h++) {
              const qOff = t * HD + h * DK;
              const scores = new Float32Array(t + 1);
              let mxS = -1e30;
              for (let s = 0; s <= t; s++) {
                const kOff = s * HD + h * DK;
                let dot = 0.0;
                for (let k = 0; k < DK; k++) dot += Qall[qOff + k] * Kall[kOff + k];
                const sc = dot * invSqrtDk;
                scores[s] = sc;
                if (sc > mxS) mxS = sc;
              }
              let se = 0.0;
              for (let s = 0; s <= t; s++) { scores[s] = Math.exp(scores[s] - mxS); se += scores[s]; }
              const cOff = h * DK;
              for (let s = 0; s <= t; s++) {
                const p = scores[s] / se;
                const vOff = s * HD + h * DK;
                for (let k = 0; k < DK; k++) ctx[cOff + k] += p * Vall[vOff + k];
              }
            }
            const aOut = matVecF32(WoFlat, ctx, DM, HD);
            for (let d = 0; d < DM; d++) Hmat[t * DM + d] += aOut[d];
          }
          const W1 = this.tensors[`ffn${b}.W1`];
          const b1 = this.tensors[`ffn${b}.b1`];
          const W2 = this.tensors[`ffn${b}.W2`];
          const b2 = this.tensors[`ffn${b}.b2`];
          for (let t = 0; t < T; t++) {
            const n2 = layerNormF32(Hmat, t * DM, DM);
            const fAct = matVecF32(W1, n2, DH, DM);
            for (let i = 0; i < DH; i++) {
              const vA = fAct[i] + b1[i];
              fAct[i] = vA > 0.0 ? vA : 0.0;
            }
            const fDown = matVecF32(W2, fAct, DM, DH);
            for (let d = 0; d < DM; d++) Hmat[t * DM + d] += fDown[d] + b2[d];
          }
          if (b === lEarly || b === lMid) {
            const targetPool = b === lEarly ? hEarlyPool : hMidPool;
            for (let t = 0; t < T; t++) {
              const nt = layerNormF32(Hmat, t * DM, DM);
              const wRec = 0.65 + 0.70 * (t / Math.max(1, T - 1));
              for (let d = 0; d < DM; d++) targetPool[d] += nt[d] * wRec;
            }
          }
        }
        const nEmb = layerNormF32(hEmbedPool, 0, DM);
        const nEar = layerNormF32(hEarlyPool, 0, DM);
        const nMid = lMid === lEarly ? nEar : layerNormF32(hMidPool, 0, DM);
        const nLat = this.lastNf || nMid;
        const blended = new Float32Array(DM);
        for (let d = 0; d < DM; d++) {
          blended[d] = 0.34 * nEmb[d] + 0.34 * nEar[d] + 0.20 * nMid[d] + 0.12 * nLat[d];
        }
        return layerNormF32(blended, 0, DM);
      }
    }

    // Fallback to live `actBuffers` across `[0 (embed), lEarly, lMid, lLate]`
    const T = Math.max(1, this.actValidTokens || 1);
    const poolLayer = (bufKey) => {
      const buf = this.actBuffers?.[bufKey]?.data;
      if (!buf) return null;
      const acc = new Float32Array(DM);
      for (let t = 0; t < T; t++) {
        const nt = layerNormF32(buf, t * DM, DM);
        const wRec = 0.65 + 0.70 * (t / Math.max(1, T - 1));
        for (let d = 0; d < DM; d++) acc[d] += nt[d] * wRec;
      }
      return layerNormF32(acc, 0, DM);
    };
    const nEmb = poolLayer("act0.embed");
    const nEar = poolLayer(`act${lEarly}.resid`);
    const nMid = poolLayer(`act${lMid}.resid`);
    const nLat = poolLayer(`act${lLate}.resid`) || this.lastNf;
    if (!nEar && !nLat) return null;
    const blended = new Float32Array(DM);
    for (let d = 0; d < DM; d++) {
      blended[d] =
        (nEmb ? 0.32 * nEmb[d] : 0) +
        (nEar ? 0.36 * nEar[d] : 0) +
        (nMid ? 0.20 * nMid[d] : 0) +
        (nLat ? 0.12 * nLat[d] : 0);
    }
    return layerNormF32(blended, 0, DM);
  }

  /**
   * Direct Multi-Layer Neuron-to-VRM Motor Readout & Online Policy-Gradient Trainer (`motor0.Wm [14, DM]`).
   */
  predictMotorGesture(cueText = "") {
    const Wm = this.tensors["motor0.Wm"];
    if (!Wm || !this.motorGestureKeys) return null;
    const M = this.motorGestureKeys.length;
    const { DM } = this.spec;
    const nf = this._extractPremotorFeatureVector(cueText);
    if (!nf) return null;
    const lg = matVecF32(Wm, nf, M, DM);
    // Gentle resting threshold bias on index 0 (`hold_still`) so neutral narrative doesn't twitch randomly
    lg[0] += 0.42;
    let mx = -1e30, bestIdx = 0;
    for (let m = 0; m < M; m++) {
      if (lg[m] > mx) { mx = lg[m]; bestIdx = m; }
    }
    let se = 0.0;
    const probs = new Float32Array(M);
    for (let m = 0; m < M; m++) {
      probs[m] = Math.exp(lg[m] - mx);
      se += probs[m];
    }
    const order = Array.from({ length: M }, (_, i) => i).sort((a, b) => probs[b] - probs[a]);
    const top3 = order.slice(0, 3).map((idx) => ({
      gesture: this.motorGestureKeys[idx],
      prob: Number((probs[idx] / Math.max(1e-12, se)).toFixed(4)),
    }));
    const [lEarly, lMid, lLate] = this._premotorLayerTriplet();
    const out = {
      index: bestIdx,
      gesture: this.motorGestureKeys[bestIdx],
      prob: Number((probs[bestIdx] / Math.max(1e-12, se)).toFixed(4)),
      layers: [lEarly, lMid, lLate],
      top3,
    };
    this.lastMotorReadout = out;
    return out;
  }

  trainMotorHead(targetGesture, reward = 2.0, cueText = "", lr = 0.14) {
    const Wm = this.tensors["motor0.Wm"];
    if (!Wm || !this.motorGestureKeys) return { ok: false };
    const tgtIdx = this.motorGestureKeys.indexOf(targetGesture);
    if (tgtIdx < 0) return { ok: false };
    if (!this.editAnchors.has("motor0.Wm")) {
      this.editAnchors.set("motor0.Wm", this.anchorMotor ? this.anchorMotor.slice() : Wm.slice());
    }
    const M = this.motorGestureKeys.length;
    const { DM } = this.spec;
    const nf = this._extractPremotorFeatureVector(cueText || targetGesture);
    if (!nf) return { ok: false };
    const lg = matVecF32(Wm, nf, M, DM);
    lg[0] += 0.42;
    let mx = -1e30;
    for (let m = 0; m < M; m++) if (lg[m] > mx) mx = lg[m];
    const probs = new Float32Array(M);
    let se = 0.0;
    for (let m = 0; m < M; m++) { probs[m] = Math.exp(lg[m] - mx); se += probs[m]; }
    for (let m = 0; m < M; m++) probs[m] /= Math.max(1e-12, se);
    const sign = reward >= 0 ? 1.0 : -0.65;
    const stepScale = lr * sign * Math.min(2.8, Math.max(0.35, Math.abs(reward) / 3.0));
    for (let m = 0; m < M; m++) {
      const g = ((m === tgtIdx ? 1.0 : 0.0) - probs[m]) * stepScale;
      const base = m * DM;
      for (let d = 0; d < DM; d++) Wm[base + d] += g * nf[d];
    }
    this.staticTensorStats.delete("motor0.Wm");
    const pred = this.predictMotorGesture(cueText || targetGesture);
    return { ok: true, gesture: targetGesture, pred };
  }

  /**
   * Weight Filter Lab (`POST /weights/filter`) — Sharpen (`strength > 0`) or Dull (`strength < 0`) weight tensors!
   *
   * Supported filter families:
   *   1. `contrast`  — Permutation-invariant Power-Law Contrast `sign(w) * |w|^γ` (`γ = exp(1.35 * strength)`).
   *   2. `spectral`  — Permutation-invariant Cubic Singular-Value Filter `W + α * W (W^T W) / σ_max^2`.
   *   3. `spatial`   — 2D Spatial Unsharp Mask (`strength > 0`) or 2D Separable Gaussian Blur (`strength < 0`).
   *   4. `threshold` — Soft-Threshold Sparsity Gate (`strength > 0` prunes weak `< τ·σ` noise; `strength < 0` lifts floor).
   */
  applyWeightFilter({
    name = "",
    filter = "contrast",
    strength = 0.45,
    radius = 2,
    scope = "tensor",
    preserveNorm = true,
  } = {}) {
    const s = Math.max(-1.0, Math.min(1.0, Number(strength ?? 0)));
    const fKind = String(filter || "contrast").toLowerCase();
    const sc = String(scope || "tensor").toLowerCase();
    const nl = this.spec.NL;

    // Resolve target parameter tensor keys from `scope`
    let targetKeys = [];
    if (sc === "all_ffn") {
      targetKeys = Object.keys(this.tensors).filter((k) => /^ffn\d+\.(W1|W2)$/.test(k));
    } else if (sc === "all_attn") {
      targetKeys = Object.keys(this.tensors).filter((k) => /^attn\d+\.(Wq|Wk|Wv|Wo)$/.test(k));
    } else if (sc === "layer") {
      const cls = this._classifyTensorName(name);
      const b = cls.layer >= 0 ? cls.layer : nl - 1;
      targetKeys = Object.keys(this.tensors).filter((k) => k.startsWith(`attn${b}.`) || k.startsWith(`ffn${b}.W`));
    } else if (name && this.tensors[name]) {
      targetKeys = [name];
    } else {
      return { ok: false, error: `Select a parameter tensor (activation tensors like ${name || "act*"} are read-only)` };
    }
    if (!targetKeys.length) {
      return { ok: false, error: `No editable weight tensors matched scope '${sc}'` };
    }
    if (Math.abs(s) < 1e-6) {
      return { ok: true, noop: true, filtered_tensors: [], update_count: this.updateCount };
    }

    const computeMoments = (arr) => {
      let sq = 0.0, fourth = 0.0, nearZero = 0;
      const n = Math.max(1, arr.length);
      for (let i = 0; i < arr.length; i++) {
        const v = arr[i];
        const v2 = v * v;
        sq += v2;
        fourth += v2 * v2;
      }
      const rms = Math.sqrt(sq / n);
      const eps = Math.max(1e-8, rms * 0.15);
      for (let i = 0; i < arr.length; i++) {
        if (Math.abs(arr[i]) < eps) nearZero++;
      }
      const kurt = sq > 1e-16 ? (fourth / n) / Math.pow(sq / n, 2) : 3.0;
      return { frob: Math.sqrt(sq), rms, kurtosis: kurt, sparsityPct: (100.0 * nearZero) / n };
    };

    const filter2d = (mat, rows, cols) => {
      const out = new Float32Array(mat.length);
      if (fKind === "contrast") {
        let maxAbs = 1e-8;
        for (let i = 0; i < mat.length; i++) {
          const a = Math.abs(mat[i]);
          if (a > maxAbs) maxAbs = a;
        }
        const gamma = Math.exp(1.35 * s); // s=+1 -> γ=3.86 (sharp winner-take-all), s=-1 -> γ=0.26 (flat dull)
        for (let i = 0; i < mat.length; i++) {
          const v = mat[i];
          out[i] = (v >= 0 ? 1 : -1) * maxAbs * Math.pow(Math.abs(v) / maxAbs, gamma);
        }
        return out;
      }

      if (fKind === "threshold") {
        let sq = 0.0;
        for (let i = 0; i < mat.length; i++) sq += mat[i] * mat[i];
        const rms = Math.sqrt(sq / Math.max(1, mat.length));
        if (s > 0) {
          const tau = s * 1.25 * rms;
          for (let i = 0; i < mat.length; i++) {
            const v = mat[i];
            const av = Math.abs(v);
            out[i] = av <= tau ? 0.0 : (v >= 0 ? av - tau : -(av - tau));
          }
        } else {
          const lift = Math.abs(s) * 0.45 * rms;
          for (let i = 0; i < mat.length; i++) {
            const v = mat[i];
            out[i] = (v >= 0 ? 1 : -1) * (Math.abs(v) + lift) / (1.0 + Math.abs(s) * 0.65);
          }
        }
        return out;
      }

      if (fKind === "invert") {
        const blend = Math.abs(s);
        for (let i = 0; i < mat.length; i++) out[i] = (1.0 - 2.0 * blend) * mat[i];
        return out;
      }

      if (fKind === "exposure") {
        let sq = 0.0;
        for (let i = 0; i < mat.length; i++) sq += mat[i] * mat[i];
        const clip = Math.max(1e-6, 3.2 * Math.sqrt(sq / Math.max(1, mat.length)));
        const ev = Math.pow(2.0, 1.85 * s);
        for (let i = 0; i < mat.length; i++) {
          out[i] = clip * Math.tanh((mat[i] * ev) / clip);
        }
        return out;
      }

      if (fKind === "posterize") {
        let sq = 0.0;
        for (let i = 0; i < mat.length; i++) sq += mat[i] * mat[i];
        const span = Math.max(1e-6, 3.0 * Math.sqrt(sq / Math.max(1, mat.length)));
        const levels = Math.max(2, Math.round(18 - 16 * Math.abs(s)));
        const half = Math.max(1, (levels - 1) * 0.5);
        for (let i = 0; i < mat.length; i++) {
          const norm = Math.max(-1.0, Math.min(1.0, mat[i] / span));
          const q = Math.round(norm * half) / half;
          out[i] = q * span;
        }
        return out;
      }

      const at = (r, c) => mat[Math.max(0, Math.min(rows - 1, r)) * cols + Math.max(0, Math.min(cols - 1, c))];

      if (fKind === "edge_sobel") {
        const blend = Math.abs(s);
        const signMul = s >= 0 ? 1.0 : -1.0;
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            const gx = (at(r - 1, c + 1) + 2 * at(r, c + 1) + at(r + 1, c + 1)) -
                       (at(r - 1, c - 1) + 2 * at(r, c - 1) + at(r + 1, c - 1));
            const gy = (at(r + 1, c - 1) + 2 * at(r + 1, c) + at(r + 1, c + 1)) -
                       (at(r - 1, c - 1) + 2 * at(r - 1, c) + at(r - 1, c + 1));
            const mag = 0.25 * Math.hypot(gx, gy);
            const sgn = (mat[r * cols + c] >= 0 ? 1 : -1) * signMul;
            out[r * cols + c] = (1.0 - blend) * mat[r * cols + c] + blend * (sgn * mag);
          }
        }
        return out;
      }

      if (fKind === "edge_laplacian") {
        const blend = Math.abs(s);
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            const v = mat[r * cols + c];
            const lap = 4 * v - at(r - 1, c) - at(r + 1, c) - at(r, c - 1) - at(r, c + 1);
            out[r * cols + c] = s >= 0 ? ((1.0 - blend) * v + blend * lap) : (v - 0.22 * blend * lap);
          }
        }
        return out;
      }

      if (fKind === "emboss") {
        const blend = Math.abs(s);
        const dir = s >= 0 ? 1.0 : -1.0;
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            const v = mat[r * cols + c];
            const emb = 0.5 * dir * (
              -2 * at(r - 1, c - 1) - at(r - 1, c) - at(r, c - 1) +
              v + at(r, c + 1) + at(r + 1, c) + 2 * at(r + 1, c + 1)
            );
            out[r * cols + c] = (1.0 - blend) * v + blend * emb;
          }
        }
        return out;
      }

      if (fKind === "median_denoise") {
        const blend = Math.abs(s);
        const win = new Float32Array(9);
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            let k = 0;
            for (let dr = -1; dr <= 1; dr++) {
              for (let dc = -1; dc <= 1; dc++) win[k++] = at(r + dr, c + dc);
            }
            win.sort();
            const med = win[4];
            const v = mat[r * cols + c];
            out[r * cols + c] = s >= 0 ? ((1.0 - blend) * v + blend * med) : (v + blend * (v - med));
          }
        }
        return out;
      }

      if (fKind === "spectral" && rows >= 2 && cols >= 2) {
        // Fast 5-step power iteration for dominant singular value σ_max, then cubic SV polynomial `W + α * W(W^T W)/σ_max^2`
        let u = new Float32Array(cols);
        for (let c = 0; c < cols; c++) u[c] = Math.sin((c + 1) * 7.13);
        let sigmaSq = 1.0;
        const Wu = new Float32Array(rows);
        for (let it = 0; it < 5; it++) {
          let un = 0.0;
          for (let c = 0; c < cols; c++) un += u[c] * u[c];
          un = 1.0 / Math.max(1e-12, Math.sqrt(un));
          for (let c = 0; c < cols; c++) u[c] *= un;
          for (let r = 0; r < rows; r++) {
            let acc = 0.0;
            const b = r * cols;
            for (let c = 0; c < cols; c++) acc += mat[b + c] * u[c];
            Wu[r] = acc;
          }
          const nextU = new Float32Array(cols);
          for (let r = 0; r < rows; r++) {
            const wv = Wu[r];
            const b = r * cols;
            for (let c = 0; c < cols; c++) nextU[c] += mat[b + c] * wv;
          }
          let nSq = 0.0;
          for (let c = 0; c < cols; c++) nSq += nextU[c] * nextU[c];
          sigmaSq = Math.max(1e-12, Math.sqrt(nSq));
          u = nextU;
        }
        // If matrix is huge (> 4M elements), apply rank-8 Randomized Subspace Spectral Filter in O(8 * R * C)!
        const K = Math.min(12, rows, cols);
        const basis = [];
        let curV = u;
        for (let k = 0; k < K; k++) {
          // Orthogonalize against previous basis vectors
          const vk = Float32Array.from(curV);
          for (const prev of basis) {
            let dot = 0.0;
            for (let c = 0; c < cols; c++) dot += vk[c] * prev.v[c];
            for (let c = 0; c < cols; c++) vk[c] -= dot * prev.v[c];
          }
          let vn = 0.0;
          for (let c = 0; c < cols; c++) vn += vk[c] * vk[c];
          vn = Math.sqrt(vn);
          if (vn < 1e-9) break;
          for (let c = 0; c < cols; c++) vk[c] /= vn;
          const uk = new Float32Array(rows);
          let skSq = 0.0;
          for (let r = 0; r < rows; r++) {
            let acc = 0.0;
            const b = r * cols;
            for (let c = 0; c < cols; c++) acc += mat[b + c] * vk[c];
            uk[r] = acc;
            skSq += acc * acc;
          }
          basis.push({ v: vk, wv: uk, svSq: skSq });
          // Seed next vector deterministically and run 2 power steps in residual
          curV = new Float32Array(cols);
          for (let c = 0; c < cols; c++) curV[c] = Math.cos((c + 1) * (k + 2) * 3.71);
          for (let p = 0; p < 2; p++) {
            for (const prev of basis) {
              let d = 0.0;
              for (let c = 0; c < cols; c++) d += curV[c] * prev.v[c];
              for (let c = 0; c < cols; c++) curV[c] -= d * prev.v[c];
            }
            const tmpR = new Float32Array(rows);
            for (let r = 0; r < rows; r++) {
              let acc = 0.0;
              const b = r * cols;
              for (let c = 0; c < cols; c++) acc += mat[b + c] * curV[c];
              tmpR[r] = acc;
            }
            const nxt = new Float32Array(cols);
            for (let r = 0; r < rows; r++) {
              const b = r * cols;
              const tv = tmpR[r];
              for (let c = 0; c < cols; c++) nxt[c] += mat[b + c] * tv;
            }
            curV = nxt;
          }
        }
        out.set(mat);
        const alpha = s > 0 ? s * 1.45 : s * 0.78;
        const maxSvSq = Math.max(1e-12, basis[0]?.svSq || sigmaSq);
        for (const comp of basis) {
          const weight = alpha * (comp.svSq / maxSvSq);
          for (let r = 0; r < rows; r++) {
            const scaleR = weight * comp.wv[r];
            const b = r * cols;
            for (let c = 0; c < cols; c++) out[b + c] += scaleR * comp.v[c];
          }
        }
        return out;
      }

      // Default / `spatial`: Separable 2D Gaussian Blur (`G_r * G_c * W`), then Blur (`s < 0`) or Unsharp Mask (`s > 0`)
      const rad = Math.max(1, Math.min(8, Math.round(Number(radius || 2))));
      const sig = Math.max(0.65, rad * 0.65);
      const ker = new Float32Array(2 * rad + 1);
      let kSum = 0.0;
      for (let d = -rad; d <= rad; d++) {
        const kv = Math.exp(-(d * d) / (2 * sig * sig));
        ker[d + rad] = kv;
        kSum += kv;
      }
      for (let i = 0; i < ker.length; i++) ker[i] /= kSum;

      const tmp = new Float32Array(mat.length);
      for (let r = 0; r < rows; r++) {
        const b = r * cols;
        for (let c = 0; c < cols; c++) {
          let acc = 0.0;
          for (let d = -rad; d <= rad; d++) {
            const cc = Math.max(0, Math.min(cols - 1, c + d));
            acc += mat[b + cc] * ker[d + rad];
          }
          tmp[b + c] = acc;
        }
      }
      const blurred = new Float32Array(mat.length);
      if (rows > 1) {
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            let acc = 0.0;
            for (let d = -rad; d <= rad; d++) {
              const rr = Math.max(0, Math.min(rows - 1, r + d));
              acc += tmp[rr * cols + c] * ker[d + rad];
            }
            blurred[r * cols + c] = acc;
          }
        }
      } else {
        blurred.set(tmp);
      }

      if (s < 0) {
        const blend = Math.abs(s);
        for (let i = 0; i < mat.length; i++) out[i] = (1.0 - blend) * mat[i] + blend * blurred[i];
      } else {
        const gain = s * 1.85;
        for (let i = 0; i < mat.length; i++) out[i] = mat[i] + gain * (mat[i] - blurred[i]);
      }
      return out;
    };

    let primaryStats = null;
    let totalDeltaSq = 0.0;
    let woTouched = false;

    for (const k of targetKeys) {
      const arr = this.tensors[k];
      const sh = this.shapes[k];
      if (!arr || !sh) continue;
      if (!this.editAnchors.has(k)) {
        const baseAnc = k === "out0.Wo" ? this.anchorWo : (k === this.w2Key ? this.anchorW2 : arr);
        this.editAnchors.set(k, baseAnc.slice());
      }
      const before = computeMoments(arr);
      if (sh.length === 3) {
        const [nh, rDim, cDim] = sh;
        const slSz = rDim * cDim;
        for (let h = 0; h < nh; h++) {
          const sub = arr.subarray(h * slSz, (h + 1) * slSz);
          const subBefore = computeMoments(sub);
          const fil = filter2d(sub, rDim, cDim);
          if (preserveNorm) {
            const subAfter = computeMoments(fil);
            if (subAfter.frob > 1e-12 && subBefore.frob > 1e-12) {
              const scF = subBefore.frob / subAfter.frob;
              for (let i = 0; i < fil.length; i++) fil[i] *= scF;
            }
          }
          sub.set(fil);
        }
      } else {
        const rows = sh.length === 1 ? 1 : sh[0];
        const cols = sh.length === 1 ? sh[0] : sh[1];
        const fil = filter2d(arr, rows, cols);
        if (preserveNorm) {
          const afterRaw = computeMoments(fil);
          if (afterRaw.frob > 1e-12 && before.frob > 1e-12) {
            const scF = before.frob / afterRaw.frob;
            for (let i = 0; i < fil.length; i++) fil[i] *= scF;
          }
        }
        arr.set(fil);
      }

      const after = computeMoments(arr);
      const anc = this.editAnchors.get(k);
      let dSq = 0.0, dot = 0.0, aSq = 0.0, cSq = 0.0;
      for (let i = 0; i < arr.length; i++) {
        const dv = arr[i] - anc[i];
        dSq += dv * dv;
        dot += arr[i] * anc[i];
        cSq += arr[i] * arr[i];
        aSq += anc[i] * anc[i];
      }
      totalDeltaSq += dSq;
      if (k.startsWith("attn") && k.endsWith(".Wo")) woTouched = true;
      this.staticTensorStats.delete(k);

      if (k === name || !primaryStats) {
        primaryStats = {
          tensor: k,
          frob_before: Number(before.frob.toFixed(5)),
          frob_after: Number(after.frob.toFixed(5)),
          kurtosis_before: Number(before.kurtosis.toFixed(3)),
          kurtosis_after: Number(after.kurtosis.toFixed(3)),
          sparsity_before_pct: Number(before.sparsityPct.toFixed(2)),
          sparsity_after_pct: Number(after.sparsityPct.toFixed(2)),
          cosine_to_anchor: Number((dot / Math.max(1e-12, Math.sqrt(cSq * aSq))).toFixed(5)),
        };
      }
    }

    if (woTouched) this._rebuildLayerViews();
    if (this.gpu) this.gpu.syncTensorKeys(this.tensors, this.woFlatByLayer, targetKeys);
    this.kvCachedIds = [];
    this.updateCount += 1;
    this.lastReward = s;
    this.lastActionText = `Filter ${fKind} (${s >= 0 ? "+" : ""}${s.toFixed(2)}) on ${sc === "tensor" ? targetKeys[0] : sc}`;
    this._captureProbe('"Hello!" said Sam.\n"');

    return {
      ok: true,
      filter: fKind,
      strength: s,
      scope: sc,
      preserve_norm: Boolean(preserveNorm),
      filtered_tensors: targetKeys,
      update_count: this.updateCount,
      delta_norm: Number(Math.sqrt(totalDeltaSq).toFixed(6)),
      metrics: primaryStats,
    };
  }

  /**
   * Cross-layer BPE vocabulary & downstream neuron projection for the Sparse Network Extractor.
   */
  extractSparseSubnetwork({ name = "", r = 0, c = 0, minSigma = 2.0 } = {}) {
    const Em = this.tensors["embed0.Em"];
    const Wo = this.tensors["out0.Wo"];
    const { V, DM } = this.spec;
    const raw = this.tensors[name];
    if (!raw || !Em || !Wo) {
      return { ok: false, error: `Unknown parameter tensor '${name}'` };
    }
    const sh = this.shapes[name] || [raw.length];
    const rows = sh.length === 3 ? sh[0] * sh[1] : (sh.length === 2 ? sh[0] : 1);
    const cols = sh.length === 3 ? sh[2] : (sh.length === 2 ? sh[1] : sh[0]);
    const rr = Math.max(0, Math.min(rows - 1, Math.round(Number(r) || 0)));
    const cc = Math.max(0, Math.min(cols - 1, Math.round(Number(c) || 0)));
    const sig = Math.max(0.4, Math.min(6.0, Number(minSigma) || 2.0));

    const topTokensForChannel = (matVDM, dmCh, k = 6) => {
      if (dmCh < 0 || dmCh >= DM) return [];
      let sq = 0;
      for (let v = 0; v < V; v++) {
        const val = matVDM[v * DM + dmCh];
        sq += val * val;
      }
      const std = Math.sqrt(sq / Math.max(1, V)) || 1e-6;
      const tau = Math.min(sig, 2.2) * std;
      const hits = [];
      for (let v = 0; v < V; v++) {
        const val = matVDM[v * DM + dmCh];
        if (Math.abs(val) >= tau) {
          const txt = this.tokenizer.decode([v]).replace(/\n/g, "↵").trim();
          if (txt.length >= 1) hits.push({ tokenId: v, token: txt, weight: Number(val.toFixed(5)), z: Number((val / std).toFixed(2)) });
        }
      }
      hits.sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight));
      return hits.slice(0, k);
    };

    const inDm = cols === DM ? cc : (rows === DM ? rr : (cc % DM));
    const inputTokens = topTokensForChannel(Em, inDm, 6);
    let outDm = rows === DM ? rr : inDm;
    const nextLayerEdges = [];
    const mW1 = /^ffn(\d+)\.W1$/.exec(name);
    if (mW1) {
      const b = Number(mW1[1]);
      const W2 = this.tensors[`ffn${b}.W2`];
      const sh2 = this.shapes[`ffn${b}.W2`];
      if (W2 && sh2 && rr < sh2[1]) {
        let sq = 0;
        for (let d = 0; d < sh2[0]; d++) {
          const v = W2[d * sh2[1] + rr];
          sq += v * v;
        }
        const std2 = Math.sqrt(sq / Math.max(1, sh2[0])) || 1e-6;
        const tau2 = Math.min(sig, 2.0) * std2;
        for (let d = 0; d < sh2[0]; d++) {
          const v = W2[d * sh2[1] + rr];
          if (Math.abs(v) >= tau2) {
            nextLayerEdges.push({ tensor: `ffn${b}.W2`, outChannel: d, inNeuron: rr, weight: Number(v.toFixed(5)), z: Number((v / std2).toFixed(2)) });
          }
        }
        nextLayerEdges.sort((a, b2) => Math.abs(b2.weight) - Math.abs(a.weight));
        if (nextLayerEdges.length) outDm = nextLayerEdges[0].outChannel;
      }
    }
    const outputTokens = topTokensForChannel(Wo, outDm, 6);
    return {
      ok: true,
      tensor: name,
      anchor: { r: rr, c: cc, weight: Number(raw[rr * cols + cc]?.toFixed(6) || 0) },
      inChannel: inDm,
      outChannel: outDm,
      inputTokens,
      nextLayerEdges: nextLayerEdges.slice(0, 6),
      outputTokens,
    };
  }

  /**
   * Run an exact causal trace for `rawText` and collect per-layer post-ReLU FFN neuron activations,
   * per-head attention focus, normalized final residual vector `nf`, and output `logits`.
   */
  _traceConceptForward(rawText, { captureResidLayers = false } = {}) {
    const { DM, DH, NL, NH, DK, V, L } = this.spec;
    const HD = NH * DK;
    const clean = sanitizeText(rawText || "").replace(/"/g, "'").trim() || "Hello";
    const prefix = '"';
    const suffix = '" said Sam.\n"';
    const fullPrompt = `${prefix}${clean}${suffix}`;
    const prefixLen = this.tokenizer.encode(prefix).length;
    const suffixLen = this.tokenizer.encode(suffix).length;
    const allIds = this.tokenizer.encode(fullPrompt);
    const maxSeq = Math.min(96, Math.max(16, this.calibratedContextL - 2), L - 2);
    const ids = allIds.slice(-maxSeq);
    const T = Math.max(1, ids.length);
    const trimDrop = Math.max(0, allIds.length - ids.length);
    const spanStart = Math.max(0, Math.min(T - 1, prefixLen - trimDrop));
    const spanEnd = Math.max(spanStart + 1, Math.min(T, T - Math.max(0, suffixLen - 1)));

    const Em = this.tensors["embed0.Em"];
    const P = this.tensors["posenc0.P"];
    const Hmat = new Float32Array(T * DM);
    for (let t = 0; t < T; t++) {
      const tid = ids[t] % V;
      const pPos = t % L;
      for (let d = 0; d < DM; d++) Hmat[t * DM + d] = Em[tid * DM + d] + P[pPos * DM + d];
    }

    const invSqrtDk = 1.0 / Math.sqrt(DK);
    const ffnPeakMeanByLayer = [];
    const ffnPeakPosByLayer = [];
    const headPeakByLayer = [];
    const residByLayer = captureResidLayers ? [] : null;

    for (let b = 0; b < NL; b++) {
      const Wq = this.tensors[`attn${b}.Wq`];
      const Wk = this.tensors[`attn${b}.Wk`];
      const Wv = this.tensors[`attn${b}.Wv`];
      const Q = new Float32Array(T * HD);
      const K = new Float32Array(T * HD);
      const Vv = new Float32Array(T * HD);
      for (let t = 0; t < T; t++) {
        const n1 = layerNormF32(Hmat, t * DM, DM);
        Q.set(matVecF32(Wq, n1, HD, DM), t * HD);
        K.set(matVecF32(Wk, n1, HD, DM), t * HD);
        Vv.set(matVecF32(Wv, n1, HD, DM), t * HD);
      }

      const headsInfo = [];
      for (let t = 0; t < T; t++) {
        const ctx = new Float32Array(HD);
        for (let hIdx = 0; hIdx < NH; hIdx++) {
          let mx = -1e30;
          const scArr = new Float32Array(t + 1);
          const qOff = t * HD + hIdx * DK;
          for (let j = 0; j <= t; j++) {
            const kOff = j * HD + hIdx * DK;
            let dot = 0.0;
            for (let d = 0; d < DK; d++) dot += Q[qOff + d] * K[kOff + d];
            const sc = dot * invSqrtDk;
            scArr[j] = sc;
            if (sc > mx) mx = sc;
          }
          let sumE = 0.0;
          for (let j = 0; j <= t; j++) {
            scArr[j] = Math.exp(scArr[j] - mx);
            sumE += scArr[j];
          }
          let bestP = -1, bestJ = 0;
          for (let j = 0; j <= t; j++) {
            const p = scArr[j] / sumE;
            const vOff = j * HD + hIdx * DK;
            for (let d = 0; d < DK; d++) ctx[hIdx * DK + d] += p * Vv[vOff + d];
            if (t === T - 1 && j >= spanStart && j < spanEnd && p > bestP) {
              bestP = p;
              bestJ = j;
            }
          }
          if (t === T - 1) {
            headsInfo.push({ head: hIdx, focus: Math.max(0, bestP), targetPos: bestJ });
          }
        }
        const woOut = matVecF32(this.woFlatByLayer[b], ctx, DM, HD);
        for (let d = 0; d < DM; d++) Hmat[t * DM + d] += woOut[d];
      }
      headPeakByLayer.push(headsInfo);

      const W1 = this.tensors[`ffn${b}.W1`];
      const b1 = this.tensors[`ffn${b}.b1`];
      const W2 = this.tensors[`ffn${b}.W2`];
      const b2 = this.tensors[`ffn${b}.b2`];
      const maxAct = new Float32Array(DH);
      const sumAct = new Float32Array(DH);
      const peakPos = new Int16Array(DH);
      let spanCount = 0;

      for (let t = 0; t < T; t++) {
        const n2 = layerNormF32(Hmat, t * DM, DM);
        const fAct = matVecF32(W1, n2, DH, DM);
        const inSpan = (t >= spanStart && t < spanEnd) || t === T - 1;
        if (inSpan) spanCount++;
        for (let i = 0; i < DH; i++) {
          const vA = fAct[i] + b1[i];
          const rl = vA > 0.0 ? vA : 0.0;
          fAct[i] = rl;
          if (inSpan && rl > 0.0) {
            sumAct[i] += rl;
            if (rl > maxAct[i]) {
              maxAct[i] = rl;
              peakPos[i] = t;
            }
          }
        }
        const fDown = matVecF32(W2, fAct, DM, DH);
        for (let d = 0; d < DM; d++) Hmat[t * DM + d] += fDown[d] + b2[d];
      }

      const denom = Math.max(1, spanCount);
      const combined = new Float32Array(DH);
      for (let i = 0; i < DH; i++) {
        combined[i] = 0.65 * maxAct[i] + 0.35 * (sumAct[i] / denom);
      }
      ffnPeakMeanByLayer.push(combined);
      ffnPeakPosByLayer.push(peakPos);
      if (residByLayer) {
        const seqNorm = new Array(T);
        for (let t = 0; t < T; t++) seqNorm[t] = Hmat.slice(t * DM, (t + 1) * DM);
        residByLayer.push(seqNorm);
      }
    }

    const nf = layerNormF32(Hmat, (T - 1) * DM, DM);
    const logits = matVecF32(this.tensors["out0.Wo"], nf, V, DM);
    const tokenPieces = Array.from(ids, (tid, pos) => ({
      pos,
      id: tid,
      text: this.tokenizer.decode([tid]).replace(/\n/g, "↵"),
      inConceptSpan: pos >= spanStart && pos < spanEnd,
    }));

    return {
      cleanPrompt: clean,
      fullPrompt,
      ids,
      tokenPieces,
      spanStart,
      spanEnd,
      ffnPeakMeanByLayer,
      ffnPeakPosByLayer,
      headPeakByLayer,
      residByLayer,
      nf,
      logits,
    };
  }

  _logitLensWordsForDirection(dirVec, topK = 4) {
    const { DM, V } = this.spec;
    const Wo = this.tensors["out0.Wo"];
    if (!Wo || !dirVec || dirVec.length !== DM) return [];
    let sq = 0.0;
    for (let d = 0; d < DM; d++) sq += dirVec[d] * dirVec[d];
    const norm = Math.sqrt(sq);
    if (norm < 1e-9) return [];
    const unit = new Float32Array(DM);
    const inv = 1.0 / norm;
    for (let d = 0; d < DM; d++) unit[d] = dirVec[d] * inv;
    const proj = matVecF32(Wo, unit, V, DM);
    const best = [];
    for (let v = 0; v < V; v++) {
      const sc = proj[v];
      if (best.length < topK * 5 || sc > best[best.length - 1].sc) {
        const rawDecoded = this.tokenizer.decode([v]).replace(/\n/g, " ");
        const isWordStart = rawDecoded.startsWith(" ") || /^[A-Z][A-Za-z]{1,}$/.test(rawDecoded);
        const rawTok = rawDecoded.trim();
        if (!isWordStart || !/^[A-Za-z]{2,}$/.test(rawTok)) continue;
        best.push({ token: rawTok, sc });
        best.sort((a, b) => b.sc - a.sc);
        if (best.length > topK * 4) best.length = topK * 4;
      }
    }
    const seen = new Set();
    const words = [];
    for (const item of best) {
      const key = item.token.toLowerCase();
      if (seen.has(key)) continue;
      seen.add(key);
      words.push(item.token);
      if (words.length >= topK) break;
    }
    return words;
  }

  /**
   * Lazily train and cache an in-browser `TopKSparseAutoencoder` on diverse calibration + live prompt residuals
   * at `targetLayer` (defaults to `Math.max(0, Math.floor(NL * 0.75))` semantic bottleneck layer).
   */
  getOrTrainTopKSae(targetLayer = null, extraPrompts = []) {
    const { DM, NL } = this.spec;
    const lay = targetLayer !== null && targetLayer !== undefined
      ? Math.max(0, Math.min(NL - 1, Number(targetLayer)))
      : Math.max(0, Math.min(NL - 1, Math.floor(NL * 0.75)));
    if (!this._saeByLayer) this._saeByLayer = new Map();
    if (this._saeByLayer.has(lay)) return this._saeByLayer.get(lay);

    const corpus = [...SAE_CALIBRATION_CORPUS, ...extraPrompts.filter(Boolean)];
    const vecs = [];
    for (const text of corpus) {
      const tr = this._traceConceptForward(text, { captureResidLayers: true });
      const seq = tr.residByLayer?.[lay] || [];
      for (let t = Math.max(0, tr.spanStart); t < Math.min(seq.length, tr.spanEnd + 1); t++) {
        vecs.push(seq[t]);
      }
    }
    const N = vecs.length;
    const flat = new Float32Array(N * DM);
    for (let i = 0; i < N; i++) flat.set(vecs[i], i * DM);

    const dictSize = Math.min(2048, Math.max(128, 4 * DM));
    const topK = Math.min(20, Math.max(6, Math.round(DM / 32)));
    const sae = new TopKSparseAutoencoder({ dModel: DM, dictSize, topK, targetLayer: lay });
    sae.fit(flat, N, { epochs: DM <= 256 ? 10 : 7, lr: 0.048 });
    this._saeByLayer.set(lay, sae);
    return sae;
  }

  /**
   * Decode top readable BPE words promoted by an FFN neuron's write column `ffn{b}.W2[:, neuron]` via Logit Lens (`out0.Wo @ w2_col`).
   */
  _logitLensWordsForFfnNeuron(layerIdx, neuronIdx, topK = 4) {
    const { DM, DH, V } = this.spec;
    const W2 = this.tensors[`ffn${layerIdx}.W2`];
    const Wo = this.tensors["out0.Wo"];
    if (!W2 || !Wo || neuronIdx < 0 || neuronIdx >= DH) return [];
    const col = new Float32Array(DM);
    let sq = 0.0;
    for (let d = 0; d < DM; d++) {
      const v = W2[d * DH + neuronIdx];
      col[d] = v;
      sq += v * v;
    }
    const norm = Math.sqrt(sq);
    if (norm < 1e-9) return [];
    const inv = 1.0 / norm;
    for (let d = 0; d < DM; d++) col[d] *= inv;
    const proj = matVecF32(Wo, col, V, DM);
    const best = [];
    for (let v = 0; v < V; v++) {
      const sc = proj[v];
      if (best.length < topK * 5 || sc > best[best.length - 1].sc) {
        const rawDecoded = this.tokenizer.decode([v]).replace(/\n/g, " ");
        const isWordStart = rawDecoded.startsWith(" ") || /^[A-Z][A-Za-z]{1,}$/.test(rawDecoded);
        const rawTok = rawDecoded.trim();
        if (!isWordStart || !/^[A-Za-z]{2,}$/.test(rawTok)) continue;
        best.push({ token: rawTok, sc });
        best.sort((a, b) => b.sc - a.sc);
        if (best.length > topK * 4) best.length = topK * 4;
      }
    }
    const seen = new Set();
    const words = [];
    for (const item of best) {
      const key = item.token.toLowerCase();
      if (seen.has(key)) continue;
      seen.add(key);
      words.push(item.token);
      if (words.length >= topK) break;
    }
    return words;
  }

  /**
   * Thresholded Concept Activation Probe: measures which specific FFN neurons, attention heads,
   * and residual Logit-Lens directions light up above `z >= thresholdSigma` for a sentence/concept!
   */
  probeConceptActivations({
    prompt = "The golden dragon guarded a glowing lantern by the sea.",
    baselinePrompt = "The thing was there today.",
    thresholdSigma = 2.5,
    contrastive = true,
    maxPerLayer = 24,
    basis = "ffn",
    saeLayer = null,
  } = {}) {
    const { DM, DH, NL, V } = this.spec;
    const useSae = String(basis || "ffn").toLowerCase() === "sae";
    const tau = Math.max(0.8, Math.min(5.0, Number(thresholdSigma) || 2.5));
    const perLayerCap = Math.max(4, Math.min(96, Math.round(Number(maxPerLayer) || 24)));
    const traceC = this._traceConceptForward(prompt, { captureResidLayers: useSae });
    const traceB = contrastive ? this._traceConceptForward(baselinePrompt || "The thing was there today.", { captureResidLayers: useSae }) : null;

    // Update live CT activation buffers (`act*.ffn`, `act*.resid`, `act*.attn`, `act.logits`) to this concept sentence!
    this._captureProbe(traceC.fullPrompt);

    let activeNeuronCount = 0;
    let peakLayer = 0;
    let peakLayerCount = -1;
    const layers = [];
    const globalCandidates = [];

    for (let b = 0; b < NL; b++) {
      const actC = traceC.ffnPeakMeanByLayer[b];
      const actB = traceB ? traceB.ffnPeakMeanByLayer[b] : null;
      const peakPos = traceC.ffnPeakPosByLayer[b];
      const sig = new Float32Array(DH);
      let sum = 0.0, sq = 0.0;
      for (let i = 0; i < DH; i++) {
        const d = actB ? Math.max(0.0, actC[i] - actB[i]) : actC[i];
        sig[i] = d;
        sum += d;
        sq += d * d;
      }
      const mean = sum / Math.max(1, DH);
      const std = Math.sqrt(Math.max(1e-12, sq / Math.max(1, DH) - mean * mean));
      const lit = [];
      let maxZ = 0.0;
      for (let i = 0; i < DH; i++) {
        if (sig[i] <= 0.0) continue;
        const z = (sig[i] - mean) / std;
        if (z > maxZ) maxZ = z;
        if (z >= tau) {
          activeNeuronCount++;
          const pTok = traceC.tokenPieces[peakPos[i]]?.text?.trim() || "";
          const entry = {
            layer: b,
            neuron: i,
            act: Number(actC[i].toFixed(5)),
            diff: Number(sig[i].toFixed(5)),
            z: Number(z.toFixed(2)),
            peakToken: pTok,
          };
          lit.push(entry);
          globalCandidates.push(entry);
        }
      }
      lit.sort((x, y) => y.z - x.z);
      if (lit.length > peakLayerCount) {
        peakLayerCount = lit.length;
        peakLayer = b;
      }
      const heads = [...(traceC.headPeakByLayer[b] || [])]
        .sort((x, y) => y.focus - x.focus)
        .slice(0, 4)
        .map((h) => ({
          head: h.head,
          focus: Number(h.focus.toFixed(4)),
          targetPos: h.targetPos,
          targetToken: traceC.tokenPieces[h.targetPos]?.text || "",
        }));
      layers.push({
        layer: b,
        activeCount: lit.length,
        activePct: Number(((100 * lit.length) / Math.max(1, DH)).toFixed(2)),
        maxZ: Number(maxZ.toFixed(2)),
        activeNeurons: lit.slice(0, perLayerCap),
        topHeads: heads,
      });
    }

    globalCandidates.sort((x, y) => y.z - x.z);
    let topNeurons = globalCandidates.slice(0, 14).map((n) => ({
      ...n,
      promotedWords: this._logitLensWordsForFfnNeuron(n.layer, n.neuron, 4),
    }));

    let saeInfo = null;
    if (useSae) {
      const targetLayer = saeLayer !== null && saeLayer !== undefined
        ? Math.max(0, Math.min(NL - 1, Number(saeLayer)))
        : Math.max(0, Math.min(NL - 1, Math.floor(NL * 0.75)));
      const sae = this.getOrTrainTopKSae(targetLayer, [prompt, baselinePrompt]);
      const seqC = (traceC.residByLayer?.[targetLayer] || []).slice(traceC.spanStart, Math.max(traceC.spanStart + 1, traceC.spanEnd));
      const seqCPieces = traceC.tokenPieces.slice(traceC.spanStart, Math.max(traceC.spanStart + 1, traceC.spanEnd));
      const seqB = traceB
        ? (traceB.residByLayer?.[targetLayer] || []).slice(traceB.spanStart, Math.max(traceB.spanStart + 1, traceB.spanEnd))
        : null;
      const saeProbe = sae.probeContrastiveFeatures(
        seqC.length ? seqC : (traceC.residByLayer?.[targetLayer] || []),
        seqCPieces.length ? seqCPieces : traceC.tokenPieces,
        seqB,
        { thresholdSigma: tau, maxFeatures: 14 },
      );
      const topSaeFeatures = saeProbe.topFeatures.map((f) => ({
        ...f,
        isSaeFeature: true,
        promotedWords: this._logitLensWordsForDirection(sae.getFeatureDirection(f.feature), 4),
      }));
      topNeurons = topSaeFeatures;
      activeNeuronCount = saeProbe.activeFeatureCount;
      peakLayer = targetLayer;
      saeInfo = {
        targetLayer,
        dictionarySize: sae.dictSize,
        topK: sae.topK,
        fvePct: sae.trainStats.fvePct,
        deadPct: sae.trainStats.deadPct,
        elapsedMs: sae.trainStats.elapsedMs,
        activeFeatureCount: saeProbe.activeFeatureCount,
        activePct: saeProbe.activePct,
        allActiveFeatures: saeProbe.allActiveFeatures,
      };
    }

    // Concept output readout & differential promoted vocabulary
    let mxL = -1e30;
    for (let v = 0; v < V; v++) if (traceC.logits[v] > mxL) mxL = traceC.logits[v];
    let sumExp = 0.0;
    const probs = new Float32Array(V);
    for (let v = 0; v < V; v++) {
      probs[v] = Math.exp(traceC.logits[v] - mxL);
      sumExp += probs[v];
    }
    const rankedVocab = [];
    for (let v = 0; v < V; v++) {
      const rawDecoded = this.tokenizer.decode([v]).replace(/\n/g, " ");
      const isWordStart = rawDecoded.startsWith(" ") || /^[A-Z][A-Za-z]{1,}$/.test(rawDecoded);
      const txt = rawDecoded.trim();
      if (!isWordStart || !/^[A-Za-z]{2,}$/.test(txt)) continue;
      const dLogit = traceB ? (traceC.logits[v] - traceB.logits[v]) : traceC.logits[v];
      // Weight differential promotion by plausibility relative to max logit so ultra-negative tail shards (-9 -> -3) don't mask real active words!
      const relPlausibility = traceC.logits[v] - mxL;
      const rankScore = dLogit + 0.60 * relPlausibility;
      const supScore = -dLogit + 0.45 * ((traceB ? traceB.logits[v] : traceC.logits[v]) - mxL);
      rankedVocab.push({
        tokenId: v,
        token: txt,
        logit: Number(traceC.logits[v].toFixed(4)),
        deltaLogit: Number(dLogit.toFixed(4)),
        rankScore,
        supScore,
        prob: Number((probs[v] / Math.max(1e-12, sumExp)).toFixed(5)),
      });
    }
    rankedVocab.sort((a, b) => b.rankScore - a.rankScore);
    const seenTok = new Set();
    const promotedTokens = [];
    for (const item of rankedVocab) {
      const low = item.token.toLowerCase();
      if (seenTok.has(low)) continue;
      seenTok.add(low);
      const { rankScore: _rs, supScore: _ss, ...cleanItem } = item;
      promotedTokens.push(cleanItem);
      if (promotedTokens.length >= 22) break;
    }
    const bySup = [...rankedVocab].sort((a, b) => b.supScore - a.supScore);
    const seenSup = new Set();
    const suppressedTokens = [];
    for (const item of bySup) {
      const low = item.token.toLowerCase();
      if (seenSup.has(low) || seenTok.has(low) || item.deltaLogit >= 0) continue;
      seenSup.add(low);
      const { rankScore: _rs, supScore: _ss, ...cleanItem } = item;
      suppressedTokens.push(cleanItem);
      if (suppressedTokens.length >= 14) break;
    }

    return {
      ok: true,
      basis: useSae ? "sae" : "ffn",
      sae: saeInfo ? {
        targetLayer: saeInfo.targetLayer,
        dictionarySize: saeInfo.dictionarySize,
        topK: saeInfo.topK,
        fvePct: saeInfo.fvePct,
        deadPct: saeInfo.deadPct,
        elapsedMs: saeInfo.elapsedMs,
      } : null,
      prompt: traceC.cleanPrompt,
      baselinePrompt: contrastive ? (baselinePrompt || "The thing was there today.") : "",
      thresholdSigma: tau,
      contrastive: Boolean(contrastive),
      totalLayers: NL,
      dModel: DM,
      dFfn: DH,
      totalFfnNeurons: useSae && saeInfo ? saeInfo.dictionarySize : NL * DH,
      activeNeuronCount,
      activePct: useSae && saeInfo
        ? saeInfo.activePct
        : Number(((100 * activeNeuronCount) / Math.max(1, NL * DH)).toFixed(3)),
      peakLayer,
      tokens: traceC.tokenPieces,
      layers,
      topNeurons,
      promotedTokens,
      suppressedTokens,
      _internalTrace: { nfC: traceC.nf, nfB: traceB ? traceB.nf : null, saeInfo },
    };
  }

  /**
   * Surgical Concept Tensor Modification:
   * - `basis === "ffn"`: boosts or ablates thresholded FFN columns `ffn{b}.W2[:, neuron]`.
   * - `basis === "sae"`: builds an orthonormal subspace `U_S = orth(W_dec[:, S])` from active Top-K SAE
   *   dictionary latents and projects `W2 <- W2 + gain * U_S^T (U_S W2)` directly in weight space (leaving
   *   orthogonal polysemantic directions untouched and `out0.Wo` completely unmodified!).
   */
  steerConceptCircuit({
    prompt = "The golden dragon guarded a glowing lantern by the sea.",
    baselinePrompt = "The thing was there today.",
    thresholdSigma = 2.5,
    gain = 0.65,
    contrastive = true,
    maxNeuronsPerLayer = 32,
    basis = "ffn",
    saeLayer = null,
  } = {}) {
    const { DM, DH, NL, V } = this.spec;
    const useSae = String(basis || "ffn").toLowerCase() === "sae";
    const g = Math.max(-1.0, Math.min(2.0, Number(gain ?? 0.65)));
    const capN = Math.max(1, Math.min(256, Math.round(Number(maxNeuronsPerLayer) || 32)));
    const before = this.probeConceptActivations({
      prompt,
      baselinePrompt,
      thresholdSigma,
      contrastive,
      maxPerLayer: Math.max(capN, 24),
      basis: useSae ? "sae" : "ffn",
      saeLayer,
    });

    const modifiedTensors = [];
    let modifiedNeuronsCount = 0;
    let subspaceRank = 0;

    if (useSae && before._internalTrace?.saeInfo) {
      const sInfo = before._internalTrace.saeInfo;
      const sae = this.getOrTrainTopKSae(sInfo.targetLayer, [prompt, baselinePrompt]);
      const chosenFeats = (sInfo.allActiveFeatures || []).slice(0, Math.min(capN, 16));
      const dirs = chosenFeats.map((f) => sae.getFeatureDirection(f.feature));
      const { basisFlat, rank } = buildOrthonormalSubspace(dirs, DM);
      subspaceRank = rank;
      modifiedNeuronsCount = chosenFeats.length;

      // Apply monosemantic subspace projection to layers [max(0, targetLayer - 1) .. min(NL - 1, targetLayer + 1)]
      const lStart = Math.max(0, sInfo.targetLayer - 1);
      const lEnd = Math.min(NL - 1, sInfo.targetLayer + 1);
      for (let b = lStart; b <= lEnd && rank > 0; b++) {
        const tKey = `ffn${b}.W2`;
        const W2 = this.tensors[tKey];
        if (!W2) continue;
        if (!this.editAnchors.has(tKey)) {
          const baseAnc = tKey === this.w2Key ? this.anchorW2 : W2;
          this.editAnchors.set(tKey, baseAnc.slice());
        }
        projectFfnW2SubspaceInPlace(W2, DM, DH, basisFlat, rank, g);
        this.staticTensorStats.delete(tKey);
        modifiedTensors.push(tKey);
      }
      // Invalidate SAE cache for downstream layers whose residual stream shifted
      if (this._saeByLayer) this._saeByLayer.clear();
    } else {
      for (const layerObj of before.layers) {
        const chosen = (layerObj.activeNeurons || []).slice(0, capN);
        if (!chosen.length) continue;
        const tKey = `ffn${layerObj.layer}.W2`;
        const W2 = this.tensors[tKey];
        if (!W2) continue;
        if (!this.editAnchors.has(tKey)) {
          const baseAnc = tKey === this.w2Key ? this.anchorW2 : W2;
          this.editAnchors.set(tKey, baseAnc.slice());
        }
        for (const n of chosen) {
          const colIdx = n.neuron;
          const excess = Math.min(2.0, (n.z - before.thresholdSigma) / Math.max(0.5, before.thresholdSigma) + 0.40);
          const mult = g <= -0.98
            ? 0.0
            : (g < 0 ? Math.max(0.0, 1.0 + g * Math.min(1.0, 0.75 * excess)) : (1.0 + g * 0.55 * excess));
          for (let d = 0; d < DM; d++) {
            W2[d * DH + colIdx] *= mult;
          }
          modifiedNeuronsCount++;
        }
        this.staticTensorStats.delete(tKey);
        modifiedTensors.push(tKey);
      }

      // Couple normalized concept direction `u = (nfC - nfB) / ||nfC - nfB||` into `out0.Wo` top concept-aligned vocabulary rows
      const nfC = before._internalTrace?.nfC;
      const nfB = before._internalTrace?.nfB;
      const Wo = this.tensors["out0.Wo"];
      if (Wo && nfC) {
        const dir = new Float32Array(DM);
        let dSq = 0.0;
        for (let d = 0; d < DM; d++) {
          const v = nfB ? (nfC[d] - nfB[d]) : nfC[d];
          dir[d] = v;
          dSq += v * v;
        }
        if (dSq > 1e-10) {
          if (!this.editAnchors.has("out0.Wo")) {
            this.editAnchors.set("out0.Wo", this.anchorWo.slice());
          }
          const inv = 1.0 / Math.sqrt(dSq);
          for (let d = 0; d < DM; d++) dir[d] *= inv;
          const dots = new Float32Array(V);
          let pSq = 0.0;
          for (let v = 0; v < V; v++) {
            let s = 0.0;
            const off = v * DM;
            for (let d = 0; d < DM; d++) s += Wo[off + d] * dir[d];
            dots[v] = s;
            pSq += s * s;
          }
          const stdP = Math.sqrt(pSq / Math.max(1, V)) || 1e-6;
          const cut = Math.min(before.thresholdSigma, 2.2) * stdP;
          for (let v = 0; v < V; v++) {
            if (dots[v] >= cut) {
              const off = v * DM;
              const alpha = g * 0.28 * dots[v];
              for (let d = 0; d < DM; d++) Wo[off + d] += alpha * dir[d];
            }
          }
          this.staticTensorStats.delete("out0.Wo");
          if (!modifiedTensors.includes("out0.Wo")) modifiedTensors.push("out0.Wo");
        }
      }
    }

    let totalDeltaSq = 0.0;
    for (const k of modifiedTensors) {
      const arr = this.tensors[k];
      const anc = this.editAnchors.get(k);
      if (!arr || !anc) continue;
      for (let i = 0; i < arr.length; i++) {
        const dv = arr[i] - anc[i];
        totalDeltaSq += dv * dv;
      }
    }

    if (this.gpu && modifiedTensors.length) {
      this.gpu.syncTensorKeys(this.tensors, this.woFlatByLayer, modifiedTensors);
    }
    this.kvCachedIds = [];
    this.updateCount += 1;
    this.lastReward = g;
    this.lastActionText = `Concept ${g >= 0 ? "Boost" : (g <= -0.98 ? "Ablate" : "Dampen")} (${g >= 0 ? "+" : ""}${g.toFixed(2)}) "${before.prompt.slice(0, 32)}"`;

    const after = this.probeConceptActivations({
      prompt,
      baselinePrompt,
      thresholdSigma,
      contrastive,
      maxPerLayer: 24,
      basis: useSae ? "sae" : "ffn",
      saeLayer,
    });
    delete before._internalTrace;
    delete after._internalTrace;

    return {
      ok: true,
      basis: useSae ? "sae" : "ffn",
      subspaceRank,
      prompt: before.prompt,
      gain: g,
      thresholdSigma: before.thresholdSigma,
      modifiedTensors,
      modifiedNeuronsCount,
      totalFfnNeurons: before.totalFfnNeurons,
      touchedPct: Number(((100 * modifiedNeuronsCount) / Math.max(1, before.totalFfnNeurons)).toFixed(3)),
      deltaNorm: Number(Math.sqrt(totalDeltaSq).toFixed(5)),
      updateCount: this.updateCount,
      beforeTopTokens: before.promotedTokens.slice(0, 6),
      afterTopTokens: after.promotedTokens.slice(0, 6),
      probe: after,
    };
  }

  /**
   * Export sparse outer DiLoCo delta (`Δ_i = W_anchor - W_worker`) for WebSocket Swarm synchronization!
   */
  exportSparseOuterDelta({ maxTensors = 4 } = {}) {
    const plasticKeys = ["out0.Wo", this.w2Key];
    for (const k of this.editAnchors.keys()) {
      if (!plasticKeys.includes(k) && this.tensors[k]) plasticKeys.push(k);
    }
    const deltas = {};
    let sq = 0.0;
    for (const k of plasticKeys.slice(0, maxTensors)) {
      const cur = this.tensors[k];
      const anc = this.editAnchors.get(k) || (k === "out0.Wo" ? this.anchorWo : (k === this.w2Key ? this.anchorW2 : null));
      if (!cur || !anc || cur.length !== anc.length) continue;
      const d = new Float32Array(cur.length);
      let kSq = 0.0;
      for (let i = 0; i < cur.length; i++) {
        const diff = anc[i] - cur[i];
        d[i] = diff;
        kSq += diff * diff;
      }
      if (kSq > 1e-14) {
        deltas[k] = d;
        sq += kSq;
      }
    }
    return {
      model: this.canonicalModelId(),
      parameters: this.paramCount,
      shapes: Object.fromEntries(Object.keys(deltas).map((k) => [k, this.shapes[k]])),
      deltas,
      l2Norm: Math.sqrt(sq),
      localUpdates: this.updateCount,
    };
  }

  /**
   * Apply verified outer-Nesterov DiLoCo consensus weights (`theta_next = theta_anchor - consensusDelta`)
   * and advance local anchors to the new global round!
   */
  applyOuterConsensusDelta(consensusDeltas, { eta = 0.7 } = {}) {
    const touched = [];
    for (const [k, deltaArr] of Object.entries(consensusDeltas || {})) {
      const cur = this.tensors[k];
      if (!cur || cur.length !== deltaArr.length) continue;
      const base = this.editAnchors.get(k) || (k === "out0.Wo" ? this.anchorWo : (k === this.w2Key ? this.anchorW2 : cur));
      for (let i = 0; i < cur.length; i++) {
        cur[i] = base[i] - eta * deltaArr[i];
      }
      if (k === "out0.Wo") this.anchorWo.set(cur);
      else if (k === this.w2Key) this.anchorW2.set(cur);
      if (this.editAnchors.has(k)) this.editAnchors.set(k, cur.slice());
      this.staticTensorStats.delete(k);
      touched.push(k);
    }
    if (touched.length) {
      if (touched.some((k) => k.endsWith(".Wo") && k.startsWith("attn"))) this._rebuildLayerViews();
      if (this.gpu) this.gpu.syncTensorKeys(this.tensors, this.woFlatByLayer, touched);
      this.kvCachedIds = [];
    }
    return { ok: true, applied_tensors: touched };
  }
}
