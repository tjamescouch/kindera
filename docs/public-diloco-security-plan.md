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

## 4. Phased Rollout Checklist

- **Phase 1 (Local Isolation — Active Now):** `1.73B` Bigger Lily Metal DiLoCo runs completely air-gapped from public sockets (`online_inbox` disabled, UI DiLoCo URL blank by default).
- **Phase 2 (Hub Hardening in `kindera`):** Fix `effQuorum` floor (`>= 3`), wire `expectedLengths` + per-tensor `L2`/`L_inf` clipping + server-side `evalCanaryLoss` into `PublicDiLoCoWsHub.closeRound()`, and replace JSON Base64 frames with signed Ed25519 binary frames.
- **Phase 3 (Private mTLS Dual-Node Relay):** Connect trusted remote CUDA workers (`colab` / secondary GPU box) to the Mac Studio hub over outbound WireGuard/mTLS with `SHA-256` round pinning.
- **Phase 4 (Invite-Only Public Browser/GPU Swarm):** Turn on Ed25519 invite tokens, 10% redundant shard spot-checks, ASN Sybil quotas, and capped `α_pub = 0.15` mixing behind a stateless TLS 1.3 edge relay.
