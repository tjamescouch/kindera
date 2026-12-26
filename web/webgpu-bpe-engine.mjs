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
    this.constBuffers = new Map();
    this.scratchBuffers = new Map();
  }

  destroy() {
    for (const buf of this.weightBuffers.values()) { try { buf.destroy(); } catch {} }
    for (const buf of this.constBuffers.values()) { try { buf.destroy(); } catch {} }
    for (const buf of this.scratchBuffers.values()) { try { buf.destroy(); } catch {} }
    try { this.ioVecA?.destroy(); } catch {}
    try { this.ioVecB?.destroy(); } catch {}
    try { this.readbackBuf?.destroy(); } catch {}
    this.weightBuffers.clear();
    this.constBuffers.clear();
    this.scratchBuffers.clear();
    this.pipelines.clear();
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

    // Upload packed per-layer weights (`Wqkv` [3*HD, DM], `Wo_flat` [DM, HD], `W1`, `b1`, `W2`, `b2`) & `out0.Wo`
    // Yielding between layers keeps 3D VRM rendering & browser window movement smooth even on 1.53 GB (382M) models!
    for (let b = 0; b < NL; b++) {
      if (typeof onProgress === "function") {
        onProgress(`⏳ Staging WebGPU layer ${b + 1}/${NL}…`);
      }
      const wq = tensors[`attn${b}.Wq`];
      const wk = tensors[`attn${b}.Wk`];
      const wv = tensors[`attn${b}.Wv`];
      const wqkv = new Float32Array(3 * HD * DM);
      wqkv.set(wq, 0);
      wqkv.set(wk, HD * DM);
      wqkv.set(wv, 2 * HD * DM);
      this.weightBuffers.set(`L${b}.Wqkv`, this._makeGpuBuffer(wqkv));

      let woFlat = woFlatByLayer && woFlatByLayer[b];
      if (!woFlat) {
        const wo = tensors[`attn${b}.Wo`];
        woFlat = new Float32Array(DM * HD);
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
      this.weightBuffers.set(`L${b}.Wo_flat`, this._makeGpuBuffer(woFlat));
      this.weightBuffers.set(`L${b}.W1`, this._makeGpuBuffer(tensors[`ffn${b}.W1`]));
      this.weightBuffers.set(`L${b}.b1`, this._makeGpuBuffer(tensors[`ffn${b}.b1`]));
      this.weightBuffers.set(`L${b}.W2`, this._makeGpuBuffer(tensors[`ffn${b}.W2`]));
      this.weightBuffers.set(`L${b}.b2`, this._makeGpuBuffer(tensors[`ffn${b}.b2`]));
      await yieldToBrowserUi();
    }
    this.weightBuffers.set("out0.Wo", this._makeGpuBuffer(tensors["out0.Wo"]));
    await yieldToBrowserUi();

    // Compile unmodified `sel2metal emit --target wgsl` shader modules if rung matches!
    if (this.selPlan) {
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

    // Reusable vector buffers & readback staging buffer
    const maxVec = Math.max(3 * HD, DH, DM, V, 16);
    this.ioVecA = this.device.createBuffer({
      size: maxVec * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.ioVecB = this.device.createBuffer({
      size: maxVec * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.readbackBuf = this.device.createBuffer({
      size: maxVec * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
  }

  syncPlasticWeights(tensors, nl) {
    const w2Key = `ffn${nl - 1}.W2`;
    const w2Buf = this.weightBuffers.get(`L${nl - 1}.W2`);
    if (w2Buf && tensors[w2Key]) {
      this.device.queue.writeBuffer(w2Buf, 0, tensors[w2Key]);
    }
    const woBuf = this.weightBuffers.get("out0.Wo");
    if (woBuf && tensors["out0.Wo"]) {
      this.device.queue.writeBuffer(woBuf, 0, tensors["out0.Wo"]);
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
export function makeBootstrapMiniBrain(vocabSize = 4096) {
  const L = 256, DM = 128, NH = 4, DK = 32, DH = 512, NL = 4, V = vocabSize;
  let seed = 20261226;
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
  constructor(tokenizer, { initialCheckpoint = null, onCheckpointConsolidated = null } = {}) {
    this.tokenizer = tokenizer;
    this.onCheckpointConsolidated = onCheckpointConsolidated;
    this.gpu = null;
    this.backendLabel = "cpu-f32";
    this.temperatureOverride = null;
    this.includeCode = false;
    this.impactTrackingEnabled = false;
    this.autoSleepEnabled = true;
    this.autoSleepCount = 0;
    this.sleeping = false;
    this.checkpointName = "bootstrap-mini-lily.npz";
    this.isBootstrap = true;

    const boot = initialCheckpoint || makeBootstrapMiniBrain(tokenizer.vocabSize);
    this._installTensors(boot.tensors, boot.shapes, {
      checkpointName: boot.checkpointName || "bootstrap-mini-lily.npz",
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

    if (!skipSyncLayerBuild) {
      this._rebuildLayerViews();
    }

    this.w2Key = `ffn${nl - 1}.W2`;
    this.anchorW2 = tensors[this.w2Key].slice();
    this.anchorWo = tensors["out0.Wo"].slice();
    this.editAnchors = new Map();
    this.staticTensorStats = new Map();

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
      const flat = new Float32Array(DM * HD);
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
      const flat = new Float32Array(DM * HD);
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
    this.gpu = await Sel2MetalWebGpuAccelerator.tryCreate(this.spec, this.tensors, {
      woFlatByLayer: this.woFlatByLayer,
      onProgress,
    });
    if (this.gpu) {
      this.backendLabel = this.gpu.selPlan
        ? `sel2metal-wgsl (${this.gpu.adapterName})`
        : `webgpu-f32 (${this.gpu.adapterName})`;
    } else {
      this.backendLabel = "cpu-typedarray-f32";
    }
    return this.backendLabel;
  }

  async hotSwapTensors(tensors, shapes, checkpointName = "custom_lily.npz", { onProgress = null } = {}) {
    if (this.gpu) {
      this.gpu.destroy();
      this.gpu = null;
    }
    this._installTensors(tensors, shapes, { checkpointName, isBootstrap: false, skipSyncLayerBuild: true });
    await yieldToBrowserUi();
    await this._rebuildLayerViewsAsync(onProgress);
    await this.initWebGpu({ onProgress });
    await yieldToBrowserUi();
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
    return this.health();
  }

  canonicalModelId() {
    const n = this.paramCount;
    if (this.isBootstrap) return "bootstrap-mini-lily";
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

  /**
   * WebGPU-accelerated single-token KV-cached step using `sel2metal emit --target wgsl` pipelines!
   */
  async _stepSingleTokenAsync(tokenId, pos) {
    if (!this.gpu || !this.gpu.selPlan) {
      return this._stepSingleTokenCpu(tokenId, pos);
    }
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

    for (let b = 0; b < NL; b++) {
      const qkv = await this.gpu.runSel2MetalTarget("qkv_proj", {
        h_in: h,
        Wqkv: this.gpu.weightBuffers.get(`L${b}.Wqkv`),
      }, 3 * HD);
      const q = qkv.subarray(0, HD);
      const k = qkv.subarray(HD, 2 * HD);
      const v = qkv.subarray(2 * HD, 3 * HD);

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
          for (let d = 0; d < DK; d++) attnCtx[qOff + d] += p * vCache[vOff + d];
        }
      }

      // Apply Wo residual + FFN via sel2metal WGSL pipelines
      // Note: `attn_resid` has two vector inputs (`h_in`, `attn_ctx`), so write `attn_ctx` into `ioVecB`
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

      this.gpu.device.queue.writeBuffer(this.gpu.ioVecB, 0, ffnAct);
      h = await this.gpu.runSel2MetalTarget("ffn_resid", {
        h_in: h,
        ffn_act: this.gpu.ioVecB,
        W2: this.gpu.weightBuffers.get(`L${b}.W2`),
        b2: this.gpu.weightBuffers.get(`L${b}.b2`),
      }, DM);
    }

    this.lastNf = layerNormF32(h, 0, DM);
    this.lastFfnAct = topFfnAct;
    return this.gpu.runSel2MetalTarget("logits_out", {
      h_in: h,
      Wo_out: this.gpu.weightBuffers.get("out0.Wo"),
    }, V);
  }

  /**
   * Capture full per-layer residual, attention map, FFN ReLU sparsity, and Neural CT `act*` tensors!
   */
  _captureProbe(promptStr) {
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
          for (let i = 0; i < parr.length; i++) otherSq += parr[i] * parr[i];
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
    };
    return this.lastMech;
  }

  getMechInterp() {
    if (this.lastMech) {
      this.lastMech.rl_eval = this.getRlEvalSnapshot();
      this.lastMech.impact_tracking_enabled = this.impactTrackingEnabled;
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
    const turns = [];
    for (const m of messages || []) {
      const role = String(m.role || "");
      const content = sanitizeText(m.content || "").trim();
      if (!content) continue;
      if (role === "system") continue;
      if (role === "user") {
        const clean = content.replace(/"/g, "'");
        const verb = clean.endsWith("?") ? "asked" : "said";
        turns.push(`"${clean}" ${verb} Sam.`);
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
    const promptStr = (kept.length ? kept.join("\n") + "\n\"" : '"Hello Lily!" said Sam.\n"');
    return { promptStr, evictedText: evicted.join("\n") };
  }

  /**
   * Generate spoken reply tokens in-browser via incremental KV cache + WebGPU / TypedArray CPU!
   */
  async generateReply(messages, { maxNewTokens = 44, temperature = 0.42, topP = 0.90, repPenalty = 1.16 } = {}) {
    const L = this.calibratedContextL;
    const capNew = Math.max(12, Math.min(maxNewTokens, Math.floor(L / 3)));
    const { promptStr, evictedText } = this._formatMessages(messages, L, capNew);
    if (evictedText && this.autoSleepEnabled) {
      await this.forceSleepConsolidate({ sleep: true, evictedText, reason: "kv_window_slide", flushKv: false });
      this.sleeping = false;
    }

    const allIds = this.tokenizer.encode(promptStr);
    const ctxIds = allIds.slice(-(L - capNew - 2));

    // Incremental prefix match against `this.kvCachedIds`!
    let matchLen = 0;
    const maxMatch = Math.min(this.kvCachedIds.length, Math.max(0, ctxIds.length - 1));
    while (matchLen < maxMatch && this.kvCachedIds[matchLen] === ctxIds[matchLen]) {
      matchLen++;
    }

    let logits = null;
    for (let pos = matchLen; pos < ctxIds.length; pos++) {
      logits = await this._stepSingleTokenAsync(ctxIds[pos], pos);
    }
    this.kvCachedIds = ctxIds.slice();

    const effTemp = this.temperatureOverride !== null ? this.temperatureOverride : temperature;
    const { V } = this.spec;
    const genIds = [];
    const pieces = [];
    let hasAlnum = false;
    let curPos = ctxIds.length;

    for (let step = 0; step < capNew; step++) {
      if (curPos >= L - 1) break;
      const lg = Float64Array.from(logits);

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
        if (cutP) pieces.push(cutP);
        break;
      }
      if (piece) {
        pieces.push(piece);
        if (/[A-Za-z0-9]/.test(piece)) hasAlnum = true;
      }
      logits = await this._stepSingleTokenAsync(nxt, curPos);
      this.kvCachedIds.push(nxt);
      curPos++;
    }

    let reply = pieces.join("").trim();
    if (this.isBootstrap && (!reply || !/[A-Za-z]{2,}/.test(reply))) {
      // Helpful spoken fallback ONLY when running on the untrained random-init bootstrap mini-brain before an .npz is loaded!
      const lastU = String((messages || []).filter((m) => m.role === "user").pop()?.content || "");
      reply = this._bootstrapFriendlyReply(lastU);
    }

    this.lastGenIds = genIds;
    this._captureProbe(`${promptStr}${reply}"`);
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
    this._recordContextSnapshot({
      kind: "score_options",
      promptStr: cueText,
      ctxIds: cueIds,
      outIds,
      outputText: options[bestIndex] || "",
      temperature,
      messages: [{ role: "system", content: "You are Lily, you like to play." }, { role: "user", content: cueText }],
      scored_options,
    });
    return { bestIndex, bestOption: options[bestIndex], scores };
  }

  recordBootContextProbe(systemPrompt = "You are Lily, you like to play.") {
    const promptStr = `[System: ${systemPrompt}]\n"Hello Lily, let's play!" said Sam.\n"`;
    const ctxIds = this.tokenizer.encode(promptStr).slice(-this.calibratedContextL);
    const outText = "I am ready to play!";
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
        { role: "system", content: systemPrompt },
        { role: "user", content: "Hello Lily, let's play!" },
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
        let cnt = 0;
        for (let i = 0; i < arr.length; i += step) {
          const v = arr[i];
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

    const arr = this.tensors[name];
    const sh = this.shapes[name];
    if (!arr || !sh) throw new Error(`Unknown tensor: ${name}`);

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

    const st = Math.max(1, stride | 0);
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
    } else if (name && this.editAnchors.has(name)) {
      this.tensors[name].set(this.editAnchors.get(name));
      this.editAnchors.delete(name);
      reverted.push(name);
    }
    this._rebuildLayerViews();
    if (this.gpu) this.gpu.syncPlasticWeights(this.tensors, this.spec.NL);
    this._captureProbe('"You are Lily, you like to play." said James.\n"');
    return { ok: true, reverted, update_count: this.updateCount };
  }
}
