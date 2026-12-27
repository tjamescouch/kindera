# Shuffled Active-Slice Disk-Native HyperClone + RL (`O(1 Slice)` RAM)

## 1. Core Idea: One Hot Plastic Slice in RAM, Frozen Slabs on Disk, Shuffled Every Epoch

Full-graph training of a `7B`–`14B` transformer in `float32` requires **`180 GB`–`360 GB` of RAM** (weights + gradients + Adam `m, v` + `NL` layers of saved `[NH, T, T]` attention and `[T, DH]` FFN activations).

Because post-upscale **reinforcement learning runs at inference-paced rollouts**, we can trade disk streaming bandwidth (`~6.5 GB/s` on Apple Silicon NVMe) for an **`NL ×` (`15×`–`28×`) drop in peak unified memory** using **Shuffled Active-Slice Out-of-Core RL** ([`src/disk-hyperclone-rl.ts`](../src/disk-hyperclone-rl.ts)):

1. **Always keep exactly ONE active slice `S_k` (`layer_k` or `head`) + its AdamW `(m, v)` moments in RAM**, while all other `NL - 1` slabs stay **frozen on disk** (`layer_00.slab .. layer_{NL-1}.slab`).
2. **Ripple or Shuffle Traversal (`schedule: "ripple" | "shuffle"`, `trainScope: "mlp_only" | "full_layer"`):**
   - **Ripple Wave (`schedule: "ripple"`):** Unfreezes one slab at a time sequentially (`layer_00 → layer_01 → ... → layer_{NL-1}`), optionally freezing attention bit-exact (`trainScope: "mlp_only"`) so only MLP projections (`W1, b1, W2, b2`) allocate optimizer moments and adapt as the wave ripples across the network.
   - **Epoch Shuffle (`schedule: "shuffle"`):** Permutes all slabs via Fisher-Yates without replacement so every slab receives equal residence time (`M` GRPO episode groups) without cyclic bias.
3. **Zero Prefix Backprop (`0 .. k - 1`) & Clean `.sel` / C++ Compiler Boundary (Zero Python Sprawl):**
   - Frozen prefix slabs `0 .. k - 1` stream **forward-only** and **never run a backward pass**.
   - Rather than growing ad-hoc Python glue scripts, this belongs cleanly in two library layers:
     1. **`sel2metal` C++ SSA Compiler (`models/grpo.sel`):** Lowering frozen slabs as read-only `OpKind::Input` tensors and only the active rippled/shuffled slice (`ffn{k}.*`) as `OpKind::Param` lets `prune_dead_nodes()` in `src/autodiff.cpp` automatically strip all frozen gradients, Adam moments, and prefix backward kernels at compile time across Metal, CUDA, and WGSL.
     2. **Kindera Zero-Dependency Slab Engine ([`src/disk-hyperclone-rl.ts`](../src/disk-hyperclone-rl.ts)):** Clean TypeScript reference library for disk-to-disk antithetic `.slab` expansion and active-slice GRPO scheduling.

| Component (`7.0B` Model, `NL=28, DM=4096, NH=64, DH=16384, L=1024`) | Monolithic In-RAM AdamW | Full Out-of-Core Backprop | **Shuffled Active-Slice Disk RL** |
| :--- | :--- | :--- | :--- |
| **Resident Plastic Weights + Grads** | `56.0 GB` | `2.0 GB` | **`1.0 GB`** (`1` active slab + its grad) |
| **Resident Optimizer (`m, v`)** | `56.0 GB` | `0.5 GB` (streamed all 28) | **`1.0 GB`** (`1` active slab; `0 B` for 27 frozen slabs) |
| **Transient Frozen Streaming Slab** | `—` | `1.0 GB` | **`0.5 GB`** (`fp16`/`fp32` single transient slab) |
| **Saved Forward Activations in RAM** | `~95.0 GB` (all 28 layers) | `~0.9 GB` | **`~0.4 GB`** (**only** active layer `k`'s cache!) |
| **Backward Pass Cost per Step** | `28 / 28` layers | `28 / 28` layers | **`~(NL - k) / 2` layers avg (`0` prefix backprop!)** |
| **Peak Unified RAM** | **`~207 GB` (OOM)** | **`~3.4 GB`** | **`~1.8–2.9 GB` (`>93 GB` free on 96 GB Mac!)** |

---

## 2. Stage 1: Disk-to-Disk Antithetic HyperClone (`0.000` Step-0 Loss Spike)

If we upscale and rely **only on RL** afterward, Step-0 **cannot** afford a random perturbation loss spike (`0.324 → 0.943`), which previously required corpus pretraining just to heal.

`hypercloneDiskSlabsAntithetic()` streams one parent slab at a time disk-to-disk (`peakLoadedLayerSlabs === 1`) and breaks twin symmetry using **Antithetic Write-Projection Splitting (`+εU / -εU`)**:

- **Matched Step-0 Read Gates:** Twin A and Twin B start with identical query/key/value and FFN gate projections:
  $$W_{q,A} = W_{q,B} = W_q, \quad W_{k,A} = W_{k,B} = W_k, \quad W_{v,A} = W_{v,B} = W_v, \quad W_{1,A} = W_{1,B} = W_1$$
- **Antithetic Write Projections (`Wo` and `W2`):** Using Rademacher/orthogonal directions `U, V` scaled to `ε · RMS(W)`:
  $$W_{o,A} = \tfrac{1}{2} W_o + \varepsilon U, \qquad W_{o,B} = \tfrac{1}{2} W_o - \varepsilon U$$
  $$W_{2,A} = \tfrac{1}{2} W_2 + \varepsilon V, \qquad W_{2,B} = \tfrac{1}{2} W_2 - \varepsilon V$$
- **Interleaved Identity Depth Slabs:** New depth blocks initialize `Wo_new = 0, W2_new = 0` with small orthogonal `Wq, Wk, Wv, W1`.
- **Exact Cancellation + Immediate RL Divergence:**
  - **Step 0 Forward:** `(0.5 W_2 + εV)\,\text{ReLU}(W_1 x) + (0.5 W_2 - εV)\,\text{ReLU}(W_1 x) = W_2\,\text{ReLU}(W_1 x)` — **Step-0 logits match the parent bit-for-bit (`< 1e-5` float32 rounding)**!
  - **Step 1 RL Backward:** Whenever layer `k` is shuffled into the active RAM slot, `∂L/∂W_{1,A}` receives `(0.5 W_2 + εV)^\top δ` while `∂L/∂W_{1,B}` receives `(0.5 W_2 - εV)^\top δ`, driving Twin A and Twin B into distinct feature subspaces under pure RL rewards.

---

## 3. Stage 2: Shuffled Active-Slice GRPO + Zero-RAM Disk KL Anchor

For each shuffled active slice `S_k` mounted in RAM (`ShuffledSliceDiskRLTrainer.stepGRPOGroup`):

1. **Group Rollout & Advantage (`G` candidates per prompt):**
   $$A_g = \frac{R_g - \mu_R}{\sigma_R + 10^{-6}}$$
2. **Streamed Forward (`0 .. NL - 1`):**
   - Frozen prefix `0 .. k - 1` streams forward-only off SSD with zero saved caches (`h_k` at prompt positions is invariant across all `G` completions).
   - Resident active slice `k` runs forward in RAM and retains its local cache.
   - Frozen suffix `k + 1 .. NL - 1` streams forward off SSD, saving only compact 1D boundary vectors `h_l` (`[T, DM]`).
3. **Frozen-Parent Disk KL Anchor (`parent_ref/*.slab`):**
   - Reference logits `π_ref` stream off the read-only `parent_ref/` slabs on SSD (`0 B` persistent RAM), adding `β · KL(π_θ || π_ref)` to the token-level policy gradient so narrow game rewards never collapse conversational fluency.
4. **Partial Suffix-Only Adjoint + Shuffle Rotation:**
   - If `head` is the active slice, `∇_{Wo} L` updates immediately with **zero** transformer layer backprop.
   - If `layer_k` is the active slice, `δ` streams backward through `NL - 1 .. k + 1` (`computeWeightGrads = false`, zero gradient buffers), computes `∇_{W_k} L` on the active slice in RAM, applies Frobenius trust-region clipped AdamW, and **stops at `k`** (`0 .. k - 1` never backpropagated).
   - After `residenceEpisodes`, `layer_k.slab` and `opt/layer_k.opt.slab` flush atomically to SSD and the next slice in the Fisher-Yates shuffle deck mounts into RAM.
