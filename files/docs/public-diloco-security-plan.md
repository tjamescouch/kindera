# Hardened Public & Hybrid DiLoCo Network Security Plan

## 1. Threat Model & Current Codebase Audit

An audit of [`src/diloco-ws-hub.ts`](../src/diloco-ws-hub.ts) and [`web/diloco-swarm.mjs`](../web/diloco-swarm.mjs) shows that while Kindera already implements a 5-stage numerical aggregator (`aggregateByzantineRobustDeltas`), **four critical security gaps** must be closed before opening any hub beyond localhost:

1. **Unauthenticated WebSocket Upgrade & Sybil Bypass (`src/diloco-ws-hub.ts:150-165`):**
   - `/diloco/ws` currently accepts raw upgrades without TLS client auth or signed tokens and assigns ephemeral `peer-${Math.random()}` IDs.
   - An attacker opening multiple sockets easily exceeds the `< 1/3` Byzantine threshold required by Multi-Krum (`fByz = floor((P - 1) / 3)`) and resets `poisonStrikes` by reconnecting.
2. **Low-Quorum Collapse (`src/diloco-ws-hub.ts:224`, `web/diloco-swarm.mjs:140`):**
   - `effQuorum = Math.min(this.minQuorum, Math.max(1, this.peers.size))` allows a 1-peer or 2-peer round to close immediately, while Multi-Krum only activates at `normBounded.length >= 3`. A single early connection during an idle window can push an unquorumed update.
3. **Unwired Shape Whitelist & Canary Gate on Hub (`src/diloco-ws-hub.ts:238`):**
   - `closeRound()` calls `aggregateByzantineRobustDeltas(subs)` with default `{}` options, leaving `expectedLengths` (strict tensor key/shape whitelist) and `evalCanaryLoss` (pre-commit held-out NLL rollback gate) inactive on the server.
4. **Sparse / In-Cone Backdoor Poisoning:**
   - Global L2 clipping and cosine clustering stop blunt magnitude bombs and sign-flip attacks, but a sparse backdoor needle hidden inside a single vocabulary row of `out0.Wo` or `ffn.W2` can preserve positive global cosine similarity with honest updates.

---

## 2. Network & Transport Architecture (Zero Exposed Home Ports)

```
  [Mac Studio Metal Hub]  <-- outbound-only mTLS / WireGuard -->  [Stateless Edge Relay (VPS / Cloudflare Tunnel)]
    (Private Master θ,                                                    ^
     Canary Verifier,                                                     |  wss:// (TLS 1.3 only, blank UI default)
     Immutable Ring Snapshots)                                            |
                                                   +----------------------+----------------------+
                                                   |                                             |
                                        [Tier 1: Trusted GPU Nodes]                  [Tier 2: Public / Invite Peers]
                                         (mTLS + Ed25519 Node Key)                    (Signed Invite JWT + WebAuthn/PoW
                                                                                       + Per-ASN / Per-Identity Quota)
```

1. **Zero Inbound Port Forwarding on the Mac Studio:**
   - The Mac Studio never exposes a raw IP or inbound port. It connects **outbound-only** over WireGuard/Tailscale or an mTLS reverse tunnel to a disposable stateless edge relay (`wss://...`).
   - Consistent with UI policy, **no default public address is hardcoded in the client**; operators paste or load an explicit `wss://` endpoint and invite token via the top-left `File` menu.
2. **Authenticated TLS 1.3 + Two-Tier Cryptographic Identity:**
   - **Tier 1 (Trusted Heavy Compute — CUDA/Metal Boxes):** Mutual TLS (mTLS) client certificates + pinned Ed25519 worker public keys.
   - **Tier 2 (Community / Browser WebGPU Workers):** Short-lived Ed25519 capability tokens (invite-issued or OAuth/GitHub-bound, 1 active worker lease per verified identity + `/24` IPv4 / `/48` IPv6 ASN rate limit) so reconnecting never resets `poisonStrikes` or multiplies voting weight.
3. **Signed Envelope, Round Pinning & Pre-Decode Size Guards:**
   - Every message uses binary framing (replacing bloated JSON Base64) prefixed by an Ed25519 signature over `(hub_id, round_id, base_theta_sha256, assigned_shard_id, payload_sha256)`.
   - Any submission referencing a stale `base_theta_sha256`, wrong `round_id`, or unwhitelisted tensor name is dropped at the header before allocating tensor buffers.

---

## 3. Seven-Layer Anti-Poisoning Pipeline

To stop both blunt gradient destruction and subtle backdoor injection, outer consensus enforces **strict hard quorum (`P >= max(minQuorum, 4)` for untrusted tiers, never `Math.min(minQuorum, peers.size)`)** and runs seven sequential gates before touching master weights:

1. **Strict Schema, Shape & Finite Gate (Pre-Allocation):**
   - Lock `expectedLengths` to the exact active model manifest (or explicitly permitted plastic subset). Reject any unexpected tensor key, byte-length mismatch, `NaN`/`Inf`, or zero-norm replay.
2. **Redundant Spot-Check Proof-of-Learning (Defeats Fabricated Gradients):**
   - The hub assigns deterministic seeded corpus shards with a **10% canary micro-batch overlap** across randomly paired peers (or re-evaluates 1 micro-step of `H` on the hub).
   - If a peer's submitted delta disagrees in cosine direction on the deterministic spot-check micro-step (or fails loss-decrease consistency), the peer is quarantined immediately before aggregation.
3. **Per-Tensor L2 Trust Region + Coordinate `L_inf` Clamp (Defeats Sparse Vocabulary Needles):**
   - Replace global-only norm clipping with **per-tensor** median-relative L2 clipping (`||Δ_k||_2 <= min(cap_k, 1.8 * median_j ||Δ_{j,k}||_2)`) **plus** an elementwise `L_inf` spike cap (`|Δ_k[i]| <= 4.0 * RMS(Δ_k)`) so an attacker cannot pack all allowed L2 energy into one token row of `out0.Wo`.
4. **Identity-Weighted Multi-Krum & Pairwise Cosine Quarantine:**
   - Run Multi-Krum per layer group (`embed`, `attn`, `ffn`, `out`) rather than only flattened global dot products, preventing an attacker from hiding a poisoned `out0.Wo` behind an honest `ffn` gradient.
5. **Coordinate-Wise Trimmed Mean (`trimFraction = 0.25`):**
   - At every parameter coordinate, sort surviving peers and discard the top 25% and bottom 25% values before computing the outer pseudo-gradient.
6. **Pre-Commit Held-Out NLL + Behavioral Canary Gate (`evalCanaryLoss`):**
   - Stage proposed `θ_candidate = θ_t - η (μ v_{t+1} + Δ_consensus)` in scratch memory and evaluate on a **private, server-only canary suite** never revealed to workers:
     1. Disjoint held-out character/token NLL must not regress beyond `+0.003` nats/char.
     2. Output entropy must stay inside calibrated bounds (blocks entropy-collapse or gibberish bombs).
     3. Behavioral & Theory-of-Mind probes (pronoun attribution, greeting fluency, refusal of repetitive token loops) must remain green.
   - If any canary trips, discard `θ_candidate`, revert `v_{t+1} <- v_t`, log the round forensics, and bisect/penalize the outlier subset.
7. **Immutable Ring-Buffer Checkpoints & Separate Untrusted Mixing Weight:**
   - Persist atomic `SHA-256`-verified snapshots for the last `K = 5` clean rounds (`hub_round_{r}.npz`) plus periodic cold backups.
   - Blend untrusted public-tier consensus separately from Tier-1 trusted Metal/CUDA workers (`Δ_total = (1 - α_pub) Δ_trusted + α_pub Δ_public_vetted` with `α_pub <= 0.15`), bounding worst-case drift per round while letting honest community compute accelerate convergence.

---

## 4. Topology 1 vs. Topology 2 — Architecture Comparison (Pick One to Implement)

### Topology 1: Public Untrusted Byzantine Swarm ("SETI@Home" Open Mesh)
Designed for **anonymous or semi-trusted community WebGPU / GPU peers** joining through a stateless `wss://` TLS 1.3 edge relay.
- **Assignment Rule:** Peers are grouped into **randomly reshuffled 4+ peer buckets** assigned to the *same* active layer slice each round so Multi-Krum (`< 1/3` Byzantine) and 25% coordinate trimmed-mean have quorum on every unfrozen slice.
- **Sync Cadence:** Moderate horizons (`H = 250–500` steps) with `10%` overlapping micro-batch spot-checks (Proof-of-Learning) and server-side `evalCanaryLoss` gating before merging at capped `α_pub <= 0.15`.

### Topology 2: Trusted-Mesh Long-Horizon Disjoint Slice Leases (Private WireGuard / mTLS)
Designed for **100% trusted nodes** (your own Mac Studio, secondary Macs/PCs, Colab A100s, or trusted collaborators over Tailscale / WireGuard / mTLS) where **poisoning defenses are unnecessary** and **maximum useful FLOPs per watt and minimum network chatter** are the sole goals.

```
  [Immutable Base Slabs W_base on SSD (FlexClone CoW Reference)]
         |                     |                     |
   Node 0 (Mac M3)       Node 1 (CUDA Box)     Node 2 (Trusted Peer)
   Lease: Layers {0,3,6} Lease: Layers {1,4,7} Lease: Layers {2,5,8}
   Run H = 1,000 steps   Run H = 1,000 steps   Run H = 1,000 steps
   (~25–40 min solo)     (~25–40 min solo)     (~25–40 min solo)
         \                     |                     /
          +---> Rare Epoch Merge: Swap ONLY Owned Slice Deltas <--- +
                (Zero Multi-Krum, Zero Quorum Replication, Rotate Stride +1)
```

1. **Zero Replication Tax (`1` Node Owns `1` Disjoint Strided Lease):**
   - Instead of 4 peers redundantly computing the same layer to outvote poisoners, `K` trusted nodes partition the network into **disjoint strided ("checkerboard") layer leases**—for example, with `K = 3` nodes across `15` layers: Node 0 unfreezes `{0, 3, 6, 9, 12}` (or ripples 1 layer at a time within its lease), Node 1 owns `{1, 4, 7, 10, 13}`, and Node 2 owns `{2, 5, 8, 11, 14}`.
   - **100% of every GPU's FLOPs advance distinct parameters** (`K×` true structural throughput instead of `K/4×`).
2. **Very Long Autonomous Horizons (`H = 500` to `2,000` Steps — 20 to 60 Minutes Between Syncs):**
   - Nodes stay completely resident on Metal/CUDA without hub interrupts or archive round-trips for `20–60` minutes at a time.
   - Communication overhead drops below **`< 1%` of wall-clock time**, even over asymmetric home internet or high-latency WAN links.
3. **FlexClone Copy-on-Write + Sparse Slice Patching (`15×`–`100×` Less Wire Data):**
   - Every node shares the immutable `SHA-256`-pinned `W_base` slabs on SSD. At sync time, Node `i` transmits **only the delta for its leased slice(s)** (never the frozen `1 - 1/K` of the model!), optionally Top-K / column-sparsified with local error feedback (`~15–120 MB` once every 40 minutes instead of `3.4 GB` every 3 minutes).
4. **Damped Outer Stitch + Lease Rotation:**
   - Because adjacent layers evolved under separate leases (`Node 0` moved Layer `3` while `Node 1` moved Layer `4` against frozen Layer `3`), the outer stitch applies a conservative Nesterov/convex step (`η = 0.5 .. 0.7`, or holds 1 buffer layer frozen between active leases so active layers are never immediately adjacent!), runs a single fast held-out sanity check against divergence, and **rotates leases (`stride + 1` or deterministic shuffle)** for the next long epoch.

### Side-by-Side Tradeoff Matrix

| Dimension | **Topology 1: Untrusted Byzantine Swarm** | **Topology 2: Trusted Long-Horizon Slice Mesh** |
| :--- | :--- | :--- |
| **Trust Assumption** | Zero-trust public peers (Sybil & poison resistant) | Mutual-trust private mesh (WireGuard / Tailscale / mTLS) |
| **Useful Compute Efficiency** | **`~22%`** (`>= 4×` bucket replication + `10%` spot-check tax) | **`~98%+`** (`1` node per disjoint slice, zero spot-check tax) |
| **Sync Interval (`H`)** | Medium (`H = 250–500`, tighter drift leash) | **Long (`H = 500–2,000`, `20–60+` min autonomous runs)** |
| **Per-Node RAM (`7B` model)** | `~2.0–3.0 GB` (`1` active slice in RAM, rest frozen on SSD) | **`~2.0–3.0 GB`** (`1` active rippled slice in RAM, rest on SSD) |
| **Wire Payload per Sync (`1.73B`)** | `~120–220 MB` per peer (4 peers upload per slice) | **`~15–120 MB` per peer once per `30–60` min** |
| **Co-Adaptation Risk** | Low (global/bucket consensus at shorter `H`) | **Moderate if adjacent layers move too far at `H = 2,000`** (mitigated by non-adjacent strided leases + `η <= 0.65` damping) |
| **Straggler / Dropout Handling** | Quorum closes as soon as `4` of `N` peers respond | Asynchronous lease expiry: if a friend's box drops offline, its frozen layers simply stay at `W_base` until next lease rotation! |
| **Implementation Complexity** | High (Ed25519 invites, ASN limits, Multi-Krum, canaries) | **Low & clean** (Tailscale/mTLS + `.slab` lease manifest + damped merge) |

---

## 5. Selected Direction: Cloud-First Software, Mac Studio as Proving Ground

Rather than coupling production training to a home Mac over residential broadband, the system separates cleanly into two tiers sharing the **exact same `.sel` programs and `.slab` binary layout**:

1. **Cloud-First Production Tier (Linux + CUDA TensorCores, Topology 2):**
   - Portable single-binary `sel2metal` (`--backend cuda-tc`, NVRTC + CUDA Driver API, zero Python runtime mess) deployed onto homogeneous ephemeral spot/on-demand cloud GPU nodes (`H100` / `A100` / `L40S` / `4090`).
   - Nodes pull immutable Copy-on-Write `W_base` slabs from cloud NVMe / S3-compatible object storage, run long autonomous horizons (`H = 500–2,000`) on strided Topology 2 slice leases (or multi-GPU DiLoCo across matched cloud boxes), and write atomic per-slice delta slabs so spot preemptions resume cleanly in seconds.
2. **Mac Studio Proving Ground (`$0/hr` Local Validation & Inspection):**
   - Runs the identical `.sel` models and `.slab` HyperClone / active-slice GRPO code locally on `--backend metal-f32` to prove correctness, memory bounds, and convergence behavior before spinning up paid cloud GPUs—and hosts the local Kindera Weight Scanner and VRM avatar (`WebGPU`) to inspect and test exported cloud checkpoints.
