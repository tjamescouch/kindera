/**
 * Byzantine-Fault-Tolerant ("Anti-Poisoning") WebSocket DiLoCo Swarm Engine (`web/diloco-swarm.mjs`).
 *
 * Enables distributed public browser-based transformer training across untrusted WebGPU peers with
 * a 5-layer anti-poisoning defense pipeline:
 *   1. Finite & Shape Sanitizer: Rejects any NaN/Inf, mismatched tensor shape, or zero-norm spam payload.
 *   2. L2 Trust-Region Norm Clipping: Caps each peer's delta norm to `maxNormFactor * median(||Δ_j||_2)`
 *      so a `10,000x` gradient-scaling attack cannot hijack the outer Nesterov step.
 *   3. Multi-Krum / Pairwise-Cosine Outlier Quarantine: Rejects peers whose gradient direction opposes
 *      the honest majority cluster (defeating sign-flip, targeted backdoor, and random noise poisoning).
 *   4. Coordinate-Wise Trimmed Mean Consensus: Trims the top `trimFraction` and bottom `trimFraction`
 *      extremes at every single weight coordinate before outer Nesterov momentum (`v <- μv + Δ`, `θ <- θ - η(μv + Δ)`).
 *   5. Canary Validation-Loss Gate: Evaluates an optional locked canary loss `evalCanaryLoss(proposedDeltas)`
 *      before committing; if canary loss degrades beyond `maxCanaryDegradation`, the poisoned round is rolled back!
 */

export function encodeFloat32Base64(f32) {
  const u8 = new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength);
  if (typeof Buffer !== "undefined") {
    return Buffer.from(u8).toString("base64");
  }
  let bin = "";
  const chunk = 0x8000;
  for (let i = 0; i < u8.length; i += chunk) {
    bin += String.fromCharCode(...u8.subarray(i, i + chunk));
  }
  return btoa(bin);
}

export function decodeFloat32Base64(b64) {
  if (typeof Buffer !== "undefined") {
    const buf = Buffer.from(b64, "base64");
    const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
    return new Float32Array(ab);
  }
  const bin = atob(b64);
  const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return new Float32Array(u8.buffer);
}

function medianOf(nums) {
  if (!nums.length) return 0;
  const s = [...nums].sort((a, b) => a - b);
  const mid = s.length >> 1;
  return s.length % 2 === 1 ? s[mid] : 0.5 * (s[mid - 1] + s[mid]);
}

/**
 * Aggregate untrusted peer DiLoCo deltas with 5-layer anti-poisoning defense.
 *
 * @param {Array<{ peerId: string, deltas: Record<string, Float32Array> }>} submissions
 * @param {Object} opts
 */
export function aggregateByzantineRobustDeltas(submissions, {
  expectedLengths = null,
  maxAbsoluteNorm = 2.5,
  maxMedianNormMultiplier = 2.25,
  minClusterCosine = -0.05,
  trimFraction = 0.20,
  evalCanaryLoss = null,
  baselineCanaryLoss = null,
  maxCanaryDegradation = 0.05,
} = {}) {
  const rejected = [];
  const clipped = [];
  const sanitized = [];

  // Layer 1: Finite, Non-Zero, and Exact Shape Sanitizer
  for (const sub of submissions || []) {
    const peerId = String(sub?.peerId || "unknown");
    const deltas = sub?.deltas;
    if (!deltas || typeof deltas !== "object" || !Object.keys(deltas).length) {
      rejected.push({ peerId, reason: "empty_delta_payload" });
      continue;
    }
    let badReason = "";
    let sq = 0.0;
    const cleanTensors = {};
    for (const [k, arrRaw] of Object.entries(deltas)) {
      const arr = arrRaw instanceof Float32Array ? arrRaw : Float32Array.from(arrRaw || []);
      if (expectedLengths && expectedLengths[k] !== undefined && arr.length !== expectedLengths[k]) {
        badReason = `shape_mismatch:${k}(${arr.length}!=${expectedLengths[k]})`;
        break;
      }
      for (let i = 0; i < arr.length; i++) {
        const v = arr[i];
        if (!Number.isFinite(v)) {
          badReason = `non_finite_value:${k}[${i}]`;
          break;
        }
        sq += v * v;
      }
      if (badReason) break;
      cleanTensors[k] = arr;
    }
    if (badReason) {
      rejected.push({ peerId, reason: badReason });
      continue;
    }
    const norm = Math.sqrt(sq);
    if (norm < 1e-10) {
      rejected.push({ peerId, reason: "zero_norm_noop" });
      continue;
    }
    sanitized.push({ peerId, deltas: cleanTensors, rawNorm: norm });
  }

  if (!sanitized.length) {
    return {
      ok: false,
      reason: "no_valid_submissions",
      acceptedPeers: [],
      clippedPeers: [],
      rejectedPeers: rejected,
      consensusDeltas: {},
    };
  }

  // Layer 2: Median-Relative L2 Trust-Region Norm Clipping (blocks 10,000x magnitude bombs)
  const medNorm = medianOf(sanitized.map((s) => s.rawNorm));
  const normCap = Math.min(maxAbsoluteNorm, Math.max(1e-5, medNorm * maxMedianNormMultiplier));
  const normBounded = sanitized.map((s) => {
    if (s.rawNorm <= normCap) {
      return { ...s, effNorm: s.rawNorm, scaledDeltas: s.deltas };
    }
    const sc = normCap / s.rawNorm;
    const scaled = {};
    for (const [k, arr] of Object.entries(s.deltas)) {
      const out = new Float32Array(arr.length);
      for (let i = 0; i < arr.length; i++) out[i] = arr[i] * sc;
      scaled[k] = out;
    }
    clipped.push({ peerId: s.peerId, rawNorm: Number(s.rawNorm.toFixed(5)), clippedTo: Number(normCap.toFixed(5)) });
    return { ...s, effNorm: normCap, scaledDeltas: scaled };
  });

  // Layer 3: Multi-Krum / Pairwise-Cosine Outlier Quarantine (blocks sign-flip & adversarial direction attacks)
  let survivors = normBounded;
  if (normBounded.length >= 3) {
    const P = normBounded.length;
    const fByz = Math.max(1, Math.floor((P - 1) / 3)); // tolerate up to < 1/3 Byzantine peers (or 1 of 3)
    const keepNeighbors = Math.max(1, P - fByz - 1);

    const dotPeer = (a, b) => {
      let dot = 0.0;
      for (const k of Object.keys(a.scaledDeltas)) {
        const va = a.scaledDeltas[k];
        const vb = b.scaledDeltas[k];
        if (!vb || va.length !== vb.length) continue;
        for (let i = 0; i < va.length; i++) dot += va[i] * vb[i];
      }
      return dot;
    };

    const krumScores = new Array(P).fill(0);
    const neighborCosines = new Array(P).fill(0);
    for (let i = 0; i < P; i++) {
      const dists = [];
      const cosList = [];
      for (let j = 0; j < P; j++) {
        if (i === j) continue;
        const dot = dotPeer(normBounded[i], normBounded[j]);
        const denom = Math.max(1e-12, normBounded[i].effNorm * normBounded[j].effNorm);
        const cos = dot / denom;
        const distSq = Math.max(0.0, normBounded[i].effNorm ** 2 + normBounded[j].effNorm ** 2 - 2 * dot);
        dists.push(distSq);
        cosList.push(cos);
      }
      dists.sort((a, b) => a - b);
      cosList.sort((a, b) => b - a);
      let kSum = 0.0, cSum = 0.0;
      for (let m = 0; m < keepNeighbors; m++) {
        kSum += dists[m];
        cSum += cosList[m];
      }
      krumScores[i] = kSum;
      neighborCosines[i] = cSum / keepNeighbors;
    }

    const medKrum = medianOf(krumScores);
    survivors = [];
    for (let i = 0; i < P; i++) {
      const avgCos = neighborCosines[i];
      const tooFar = medKrum > 1e-12 && krumScores[i] > medKrum * 3.2 && avgCos < 0.15;
      if (avgCos < minClusterCosine || tooFar) {
        rejected.push({
          peerId: normBounded[i].peerId,
          reason: `byzantine_direction_outlier(cos=${avgCos.toFixed(3)},krum=${krumScores[i].toFixed(4)})`,
        });
      } else {
        survivors.push(normBounded[i]);
      }
    }
    if (!survivors.length) {
      // Fall back to single lowest Multi-Krum center peer if everyone disagreed
      let bestI = 0;
      for (let i = 1; i < P; i++) if (krumScores[i] < krumScores[bestI]) bestI = i;
      survivors = [normBounded[bestI]];
    }
  }

  // Layer 4: Coordinate-Wise Trimmed Mean Consensus across surviving peers
  const allKeys = new Set();
  for (const s of survivors) for (const k of Object.keys(s.scaledDeltas)) allKeys.add(k);

  const consensusDeltas = {};
  for (const k of allKeys) {
    const peerArrs = survivors.map((s) => s.scaledDeltas[k]).filter(Boolean);
    if (!peerArrs.length) continue;
    const len = peerArrs[0].length;
    const out = new Float32Array(len);
    const M = peerArrs.length;
    const trimK = M >= 4 ? Math.min(Math.floor((M - 1) / 2), Math.max(1, Math.floor(M * trimFraction))) : 0;

    if (M === 1) {
      out.set(peerArrs[0]);
    } else if (trimK === 0) {
      const inv = 1.0 / M;
      for (let p = 0; p < M; p++) {
        const pa = peerArrs[p];
        for (let i = 0; i < len; i++) out[i] += pa[i] * inv;
      }
    } else {
      const scratch = new Float64Array(M);
      const keepCount = M - 2 * trimK;
      for (let i = 0; i < len; i++) {
        for (let p = 0; p < M; p++) scratch[p] = peerArrs[p][i];
        scratch.sort();
        let sum = 0.0;
        for (let p = trimK; p < M - trimK; p++) sum += scratch[p];
        out[i] = sum / keepCount;
      }
    }
    consensusDeltas[k] = out;
  }

  // Layer 5: Locked Canary Validation-Loss Gate (rolls back stealth poisoning that degrades canary NLL!)
  let canaryLossAfter = null;
  if (typeof evalCanaryLoss === "function") {
    canaryLossAfter = Number(evalCanaryLoss(consensusDeltas));
    if (
      baselineCanaryLoss !== null &&
      Number.isFinite(baselineCanaryLoss) &&
      (!Number.isFinite(canaryLossAfter) || canaryLossAfter > baselineCanaryLoss + maxCanaryDegradation)
    ) {
      return {
        ok: false,
        reason: `canary_loss_degraded(${Number(canaryLossAfter).toFixed(4)}>${Number(baselineCanaryLoss + maxCanaryDegradation).toFixed(4)})`,
        canaryRolledBack: true,
        acceptedPeers: [],
        clippedPeers: clipped,
        rejectedPeers: [
          ...rejected,
          ...survivors.map((s) => ({ peerId: s.peerId, reason: "canary_rollback_quarantine" })),
        ],
        consensusDeltas: {},
      };
    }
  }

  return {
    ok: true,
    canaryRolledBack: false,
    canaryLossAfter,
    acceptedPeers: survivors.map((s) => s.peerId),
    clippedPeers: clipped,
    rejectedPeers: rejected,
    consensusDeltas,
  };
}

/**
 * Browser WebSocket DiLoCo Worker Client (`BrowserDiLoCoSwarmClient`).
 * Connects a pure-browser `KinderaBrowserEngine` to a public/local Kindera DiLoCo WebSocket Hub (`/diloco/ws`).
 */
export class BrowserDiLoCoSwarmClient {
  constructor(engine, { onStatus = null, syncEveryUpdates = 4 } = {}) {
    this.engine = engine;
    this.onStatus = onStatus;
    this.syncEveryUpdates = syncEveryUpdates;
    this.ws = null;
    this.url = "";
    this.peerId = `web-${Math.random().toString(36).slice(2, 9)}`;
    this.connected = false;
    this.round = 0;
    this.peersOnline = 0;
    this.rejectedPoisonCount = 0;
    this.lastSyncAt = null;
    this.lastSyncedUpdateCount = 0;
  }

  getState() {
    return {
      connected: this.connected,
      url: this.url,
      peerId: this.peerId,
      round: this.round,
      peersOnline: this.peersOnline,
      rejectedPoisonCount: this.rejectedPoisonCount,
      lastSyncAt: this.lastSyncAt,
    };
  }

  _emit() {
    this.onStatus?.(this.getState());
  }

  connect(wsUrl) {
    this.disconnect();
    const cleanUrl = String(wsUrl || "").trim();
    if (!cleanUrl || typeof WebSocket === "undefined") return this.getState();
    this.url = cleanUrl;
    const ws = new WebSocket(cleanUrl);
    this.ws = ws;

    ws.onopen = () => {
      this.connected = true;
      ws.send(JSON.stringify({
        type: "hello",
        peerId: this.peerId,
        model: this.engine.canonicalModelId(),
        parameters: this.engine.paramCount,
      }));
      this._emit();
    };

    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(String(ev.data || "{}"));
        if (msg.type === "welcome" || msg.type === "swarm_state") {
          if (typeof msg.peerId === "string") this.peerId = msg.peerId;
          this.round = Number(msg.round ?? this.round);
          this.peersOnline = Number(msg.peersOnline ?? this.peersOnline);
          this.rejectedPoisonCount = Number(msg.rejectedPoisonCount ?? this.rejectedPoisonCount);
          this._emit();
        } else if (msg.type === "outer_consensus" && msg.deltas) {
          // Verify incoming hub deltas are finite before applying locally (client-side poison shield!)
          const decoded = {};
          let valid = true;
          for (const [k, b64] of Object.entries(msg.deltas)) {
            const arr = decodeFloat32Base64(b64);
            for (let i = 0; i < arr.length; i++) {
              if (!Number.isFinite(arr[i])) { valid = false; break; }
            }
            if (!valid) break;
            decoded[k] = arr;
          }
          if (valid && Object.keys(decoded).length) {
            this.engine.applyOuterConsensusDelta(decoded, { eta: Number(msg.eta ?? 0.65) });
            this.round = Number(msg.round ?? (this.round + 1));
            this.peersOnline = Number(msg.peersOnline ?? this.peersOnline);
            this.rejectedPoisonCount = Number(msg.rejectedPoisonCount ?? this.rejectedPoisonCount);
            this.lastSyncAt = new Date().toISOString();
            this.lastSyncedUpdateCount = this.engine.updateCount;
            this._emit();
          }
        }
      } catch { /* ignore malformed frame */ }
    };

    ws.onclose = () => {
      this.connected = false;
      this._emit();
    };
    ws.onerror = () => {
      this.connected = false;
      this._emit();
    };
    return this.getState();
  }

  disconnect() {
    if (this.ws) {
      try { this.ws.close(); } catch {}
      this.ws = null;
    }
    this.connected = false;
    this._emit();
  }

  maybePushOuterDelta(force = false) {
    if (!this.connected || !this.ws || this.ws.readyState !== 1) return false;
    const stepsSince = this.engine.updateCount - this.lastSyncedUpdateCount;
    if (!force && stepsSince < this.syncEveryUpdates) return false;
    const pkg = this.engine.exportSparseOuterDelta();
    const keys = Object.keys(pkg.deltas);
    if (!keys.length) return false;
    const encoded = {};
    for (const k of keys) encoded[k] = encodeFloat32Base64(pkg.deltas[k]);
    this.ws.send(JSON.stringify({
      type: "submit_delta",
      peerId: this.peerId,
      round: this.round,
      model: pkg.model,
      parameters: pkg.parameters,
      l2Norm: pkg.l2Norm,
      shapes: pkg.shapes,
      deltas: encoded,
    }));
    this.lastSyncedUpdateCount = this.engine.updateCount;
    return true;
  }
}
