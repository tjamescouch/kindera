# Mechanistic Interpretability Atlas · `Biggest-Lily-943.41M`

**Full-resolution Neural CT radiology, geometric streak decomposition, HyperClone / Twin-Clone symmetry breaking, and live `ΔW` plasticity across `943,409,152` IEEE-754 `float32` weights (`24L × 1792d × 32H`, `DK = 56`, `FFN = 7168`, `L = 2,048`, `V = 4,096` BPE).**

---

## 1. Executive Summary

Using Kindera's in-page and full-workstation **Neural CT Scanner** (`/weights`, streaming native `float32` tensor slices from `emergent-inference` on `:8421` alongside `15×15` voxel loupe readouts, log-compressed weight histograms, and `1D` row cross-section oscilloscopes), we conducted an empirical survey of **`Biggest-Lily-943.41M`** during active multi-agent game-theory training (`🦌 Stag Hunt`, `🤝 Iterated Share vs Keep`, reverse-dictionary / WordNet puzzles) and continuous Metal DiLoCo training.

Four structural signatures stand out immediately under PACS radiology windowing (`Soft Core ±1σ`, `Micro ±0.15σ`, `Diverging Cyan–Black–Amber`, `Plasticity Crimson–Black–Emerald`, and `Thermal Magma`):

1. **Cartesian `2×2` Quadrant Seams & `+896` Twin Echoes**: Sharp orthogonal cross-hairs appear at exact midpoints—row `1024` and column `896` in `posenc0.P [2048 × 1792]`, row `896` and column `3584` in `ffn23.W2 [1792 × 7168]`, and lag `+896` column-norm autocorrelation (`r = 0.4922` vs. `0.0814` control)—directly visualizing the function-preserving `201.94M → 943.41M` `2×` width and context up-projection.
2. **Twin-Paired Cross-Layer Residual Bus Streaks**: Continuous vertical and horizontal lines cutting across all 24 transformer blocks map to specific outlier residual-stream dimensions that appear in exact `+896` Twin-Cloned pairs: `(d = 152, 1048)` at `+2.75σ / +2.84σ`, `(d = 584, 1480)` at `+2.47σ / +2.31σ`, `(d = 600, 1496)` at `+2.44σ`, and `(d = 161, 1057)` at `+2.41σ`.
3. **HyperClone Zero-Residual Depth Gradient (`L5 → L11 → L17 → L23`)**: Interleaved HyperClone expansion blocks retain full pretrained input scale on `Wq, Wk, Wv` (`σ ≈ 0.0120`, `‖W‖_F ≈ 10.75`), while their zero-initialized output projections (`attn*.Wo`, `ffn*.W2`) exhibit `50×–120×` finer scale that grows monotonically with depth (`attn5.Wo` `σ = 0.00011` → `attn11.Wo` `σ = 0.00012` → `attn17.Wo` `σ = 0.00017` → `attn23.Wo` `σ = 0.00020`) as DiLoCo and online REINFORCE signals propagate backward from the readout.
4. **Low-Rank Outer-Product Plaid in Live Plasticity (`ΔW`)**: Cumulative sleep-consolidated and online policy-gradient updates on `out0.Wo` (`‖ΔW‖_F = 1.6485`) have an **effective stable rank of `1.804`** (`‖ΔW‖_F² / σ₁²`), concentrating **`70.32%` of total energy into the top 5 singular modes** (`σ₁ = 1.2275`, `σ₂ = 0.4629`, `σ₃ = 0.2889`) and rendering visually as a razor-sharp orthogonal grid of reinforced/penalized BPE token rows intersected by active residual feature columns, whereas `ffn23.W2` distributes plasticity across a broader semantic subspace (**effective stable rank `12.363`**).

---

## 2. Linear Algebra vs. Learning: How HyperClone & Twin-Clone Work

A central theoretical question when viewing the CT slices is: **Which parts of a HyperClone up-projection are pure linear algebra, and which parts require gradient-based learning?**

### 2.1 Step 0 Function Preservation Is Exact Linear Algebra

Upscaling `Bigger-Lily-202M` (`201,940,480` parameters: `NL = 20, DM = 896, NH = 16, DK = 56, DH = 3584`) by `4.67×` to `Biggest-Lily-943.41M` (`943,409,152` parameters: `NL = 24, DM = 1792, NH = 32, DK = 56, DH = 7168`) is performed deterministically at **Step 0** using block-matrix linear algebra so that, for **every** input token sequence $X \in \{0,\dots,V-1\}^L$, the `943.41M` network outputs the **exact same logits** as the `201.94M` parent network (`step0_max_abs_logit_diff_f64 = 2.287 × 10⁻¹⁴`, machine epsilon in IEEE-754 `float64`):

1. **`2×` Width Twin-Cloning (`DM: 896 → 1792`, `NH: 16 → 32`, `DH: 3584 → 7168`)**:
   - Token and positional embeddings are duplicated across the twin residual halves (`h_big = [h; h]`), and linear/readout projections scale by `1/2` across the duplicated fan-in so inner products remain invariant:
     $$W_{\text{big}} = \frac{1}{2}\begin{bmatrix} W + \varepsilon U & W - \varepsilon U \\ W - \varepsilon U & W + \varepsilon U \end{bmatrix}$$
   - On identical twin inputs $[h; h]$, the antisymmetric perturbation terms $+\varepsilon U h - \varepsilon U h = 0$ cancel algebraically to zero! Thus the forward pass is **100% invariant at Step 0** while heads $H_k$ and $H_{k+16}$ (`k ∈ 0..15`) no longer share identical weight rows.
2. **Interleaved Zero-Residual Depth Expansion (`NL: 20 → 24` at `L5, L11, L17, L23`)**:
   - Four new transformer blocks are inserted at indices `5, 11, 17, 23`. Their upstream query/key/value/gate projections (`Wq, Wk, Wv, ffn.W1`) are cloned with non-zero variance (`σ ≈ 0.0120`) so internal activations $A = \text{Attn}(x)$ and $\phi(W_1 x + b_1)$ are immediately live and non-degenerate, while their **residual write-back matrices are initialized strictly to zero** (`attn.Wo = 0`, `ffn.W2 = 0`):
     $$x_{\ell+1} = x_\ell + W_o^{(\ell)}\,\text{Attn}_\ell(x_\ell) + W_2^{(\ell)}\,\text{ReLU}(W_1^{(\ell)} x_\ell + b_1^{(\ell)}) = x_\ell + 0 + 0 = x_\ell$$
   - Because $W_1^{(\ell)} \neq 0$ and $W_{q,k,v}^{(\ell)} \neq 0$, the backward gradient $\nabla_{W_2^{(\ell)}} \mathcal{L} = (\nabla_{x_{\ell+1}} \mathcal{L})\,\phi(W_1^{(\ell)} x_\ell)^\top \neq 0$ is **non-zero on the very first training step** (avoiding the saddle-point trap where $W_1 = W_2 = 0$ yields zero gradient everywhere).

### 2.2 Why Linear Algebra Alone Cannot Add Capacity—Learning Breaks the Symmetry

Linear algebra embeds the smaller `202M` function losslessly inside the `943M` parameter manifold, **but a lossless linear embedding spans the exact same rank-896 / 20-layer functional subspace as the parent model**. New representational capacity emerges **only through gradient-based learning** (Metal DiLoCo + corpus slices + live Arena REINFORCE + Force Sleep consolidation):

- Without the antisymmetric $\pm\varepsilon U$ perturbation, Twin Heads $H_k$ and $H_{k+16}$ would receive identical gradients forever and stay locked in a `rank-896` subspace. With $\pm\varepsilon U$ (`corr(Q00, Q11) = 0.9531` at initialization), `H0` and `H16` steer slightly different attention queries and diverge across DiLoCo rounds (visible in **Plates 08 & 09**, where voxel `[r=27, c=857]` shifts from `-0.02441 (-1.81σ)` in `H0` to `-0.02835 (-2.10σ)` in `H16`).
- Similarly, HyperClone blocks `L5, L11, L17, L23` start at `‖Wo‖_F = 0` and `‖W2‖_F = 0` and acquire non-zero singular directions purely from post-upscale training gradients (`‖attn5.Wo‖_F = 0.0971` → `‖attn23.Wo‖_F = 0.1829`; `‖ffn5.W2‖_F = 0.2431` → `‖ffn23.W2‖_F = 0.2875`).

---

## 3. Mathematical Anatomy of the Geometric Streaks

Every geometric streak, cross-hair seam, and plaid grid observed in the CT Scanner traces back to one of four quantitative mechanisms:

| Visual Pattern in CT Slice | Where Most Visible | Mathematical Cause | Quantitative Verification (`943.41M` Checkpoint) |
|---|---|---|---|
| **`2×2` Cross-Hair Quadrant Seams** | `posenc0.P` (`r=1024, c=896`), `ffn23.W2` (`r=896, c=3584`) | Context window extension (`L: 1024 → 2048`) crossed with `2×` Twin-Clone width doubling (`DM: 896 → 1792`, `DH: 3584 → 7168`). | Column-norm autocorrelation spikes **`6.0×`** at lag `+896` (`r = 0.4922` vs. `0.0814` at lag `17`); quadrant correlation `corr(Q00, Q11) = 0.9531`. |
| **Continuous Vertical / Horizontal "Bus" Lines** | `out0.Wo`, `embed0.Em`, `attn*.Wq/Wo`, `ffn*.W2` | Outlier residual-stream channels (`d ∈ 0..1791`) used as shared cross-layer feature buses, duplicated across twin halves `d` and `(d + 896) mod 1792`. | Top global bus channels across `L0..L23` occur in exact `+896` pairs: **`(152, 1048)`** (`+2.75σ, +2.84σ`), **`(584, 1480)`** (`+2.47σ, +2.31σ`), **`(600, 1496)`** (`+2.44σ`), **`(161, 1057)`** (`+2.41σ`). In `out0.Wo`, `‖W[:, 650]‖₂ = 1.5595` (>2× typical row norm). |
| **Orthogonal Rank-1 Plaid Grid (`ΔW`)** | `out0.Wo (ΔW)`, `ffn23.W2 (ΔW)` | Online reward-modulated REINFORCE & Sleep consolidation write outer products $\Delta W = \eta R (e_{\text{tok}} - p) h_{\text{last}}^\top$: active token rows crossed with active hidden columns. | Sleep-consolidated `Δout0.Wo` (`‖ΔW‖_F = 1.6485`) has **effective stable rank `1.804`** (`70.32%` energy in top 5 singular values `1.227, 0.463, 0.289, 0.243, 0.217`), led by BPE token `id=10` (`'\n'`, `‖Δw‖₂ = 0.1267`, silence/stop shaping). |
| **Harmonic Vertical Wave Stripes & `56`-px Head Tiles** | `posenc0.P`, `attn*.Wq/Wo` mosaics | Multi-frequency positional phase wavelengths along `0..2047` and `32` discrete `DK = 56`-column head tiles (`32 × 56 = 1792`). | `posenc0.P` spans `[-0.2201, +0.2713]` (`σ = 0.04079`, `‖W‖_F = 39.09`) with abrupt spectral frequency shift across the `r = 1024` seam. |

---

## 4. Quantitative Layer-by-Layer CT Survey (`943,409,152` Weights)

Measured directly via Kindera's `/weights` CT workstation across base blocks, interleaved HyperClone expansion blocks (`L5, L11, L17, L23`), single `1:1` Twin-Cloned heads (`H0, H1, H16`), and live online `ΔW` plasticity buffers:

| Tensor | Shape | Architectural Role | `MIN` | `MAX` | `μ` (Mean) | `σ` (Std) | `WW` (Window) | `‖W‖_F` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `embed0.Em` | `[4096 × 1792]` | BPE Token Embeddings | `-0.2522` | `+0.2171` | `-5.660e-5` | `0.04480` | `0.089609` | `60.6933` |
| `posenc0.P` | `[2048 × 1792]` | Learned Positional Table | `-0.2201` | `+0.2713` | `-0.00124` | `0.04079` | `0.081586` | `39.0919` |
| `attn0.Wq` | `[32 × 56 × 1792]` | Base Block `L0` Query | `-0.0545` | `+0.0592` | `-6.494e-5` | `0.01232` | `0.024638` | `11.0379` |
| `attn0.Wo` | `[32 × 1792 × 56]` | Base Block `L0` Output | `-0.0602` | `+0.0645` | `-1.191e-5` | `0.01326` | `0.026516` | `11.8790` |
| `ffn0.W2` | `[1792 × 7168]` | Base Block `L0` FFN Out | `-0.0546` | `+0.1233` | `-2.040e-5` | `0.01077` | `0.006129` | `12.8779` |
| `attn4.Wq` | `[32 × 56 × 1792]` | Base Block `L4` Query | `-0.0603` | `+0.0595` | `-3.318e-5` | `0.01253` | `0.025053` | `11.2236` |
| `attn4.Wo` | `[32 × 1792 × 56]` | Base Block `L4` Output | `-0.0676` | `+0.0631` | `-5.257e-6` | `0.01370` | `0.027400` | `12.2752` |
| `ffn4.W2` | `[1792 × 7168]` | Base Block `L4` FFN Out | `-0.0601` | `+0.0628` | `+6.079e-6` | `0.01198` | `0.023968` | `14.3271` |
| `attn5.Wq` | `[32 × 56 × 1792]` | **HyperClone `L5`** Query | `-0.0577` | `+0.0576` | `+1.511e-5` | `0.01202` | `0.024038` | `10.7692` |
| `attn5.Wo` | `[32 × 1792 × 56]` | **HyperClone `L5`** Zero-Init Out | `-0.0009` | `+0.0010` | `-1.175e-7` | **`0.00011`** | `3.251e-5` | **`0.0971`** |
| `ffn5.W2` | `[1792 × 7168]` | **HyperClone `L5`** Zero-Init FFN | `-0.0016` | `+0.0016` | `+7.595e-7` | **`0.00020`** | `6.100e-5` | **`0.2431`** |
| `attn11.Wq` | `[32 × 56 × 1792]` | **HyperClone `L11`** Query | `-0.0629` | `+0.0574` | `-6.483e-6` | `0.01199` | `0.023988` | `10.7465` |
| `attn11.Wo` | `[32 × 1792 × 56]` | **HyperClone `L11`** Zero-Init Out | `-0.0008` | `+0.0009` | `+4.710e-8` | **`0.00012`** | `0.000238` | **`0.1068`** |
| `ffn11.W2` | `[1792 × 7168]` | **HyperClone `L11`** Zero-Init FFN | `-0.0013` | `+0.0015` | `+5.097e-8` | **`0.00022`** | `0.000435` | **`0.2598`** |
| `attn12.Wq` | `[32 × 56 × 1792]` | Base Block `L12` Query Mosaic | `-0.0682` | `+0.0620` | `+6.676e-5` | `0.01388` | `0.027759` | `12.4364` |
| `attn12.Wq [H0]` | `[56 × 1792]` | `L12` Primary Head `H0` (`1:1`) | `-0.0628` | `+0.0592` | `+2.523e-5` | `0.01353` | `0.027066` | `4.2870` |
| `attn12.Wq [H1]` | `[56 × 1792]` | `L12` Neighbor Head `H1` (`1:1`) | `-0.0652` | `+0.0566` | `-2.759e-6` | `0.01292` | `0.025838` | `4.0925` |
| `attn12.Wq [H16]` | `[56 × 1792]` | `L12` **Twin Partner `H16`** (`1:1`) | `-0.0650` | `+0.0562` | `+2.503e-5` | `0.01353` | `0.027061` | `4.2862` |
| `attn12.Wv` | `[32 × 56 × 1792]` | Base Block `L12` Value | `-0.0501` | `+0.0467` | `-4.631e-5` | `0.01052` | `0.021041` | `9.4265` |
| `attn12.Wo` | `[32 × 1792 × 56]` | Base Block `L12` Output | `-0.0690` | `+0.0616` | `+3.082e-5` | `0.01391` | `0.027826` | `12.4659` |
| `ffn12.W2` | `[1792 × 7168]` | Base Block `L12` FFN Out | `-0.0602` | `+0.0833` | `-4.407e-6` | `0.01206` | `0.024116` | `14.4153` |
| `attn17.Wq` | `[32 × 56 × 1792]` | **HyperClone `L17`** Query | `-0.0628` | `+0.0543` | `-1.936e-6` | `0.01199` | `0.023985` | `10.7452` |
| `attn17.Wo` | `[32 × 1792 × 56]` | **HyperClone `L17`** Zero-Init Out | `-0.0009` | `+0.0011` | `+2.151e-7` | **`0.00017`** | `0.000332` | **`0.1488`** |
| `ffn17.W2` | `[1792 × 7168]` | **HyperClone `L17`** Zero-Init FFN | `-0.0012` | `+0.0014` | `+9.775e-7` | **`0.00024`** | `0.000481` | **`0.2875`** |
| `attn22.Wq` | `[32 × 56 × 1792]` | Pre-Final Base `L22` Query | `-0.0500` | `+0.0486` | `-4.473e-5` | `0.01015` | `0.020291` | `9.0903` |
| `attn22.Wo` | `[32 × 1792 × 56]` | Pre-Final Base `L22` Dampened Out | `-0.0143` | `+0.0153` | `+1.743e-6` | `0.00305` | `0.026516` | `2.7355` |
| `ffn22.W2` | `[1792 × 7168]` | Pre-Final Base `L22` Dampened FFN | `-0.0158` | `+0.0139` | `+3.041e-6` | `0.00306` | `0.006129` | `3.6634` |
| `attn23.Wq` | `[32 × 56 × 1792]` | **HyperClone `L23`** Query | `-0.0547` | `+0.0580` | `+1.201e-6` | `0.01203` | `0.024057` | `10.7777` |
| `attn23.Wv` | `[32 × 56 × 1792]` | **HyperClone `L23`** Value | `-0.0574` | `+0.0587` | `+1.517e-5` | `0.01200` | `0.024006` | `10.7548` |
| `attn23.Wo` | `[32 × 1792 × 56]` | **HyperClone `L23`** Zero-Init Out | `-0.0013` | `+0.0011` | `+4.142e-7` | **`0.00020`** | `6.123e-5` | **`0.1829`** |
| `ffn23.W2` | `[1792 × 7168]` | **HyperClone `L23`** Plasticity FFN | `-0.0012` | `+0.0011` | `-1.286e-6` | **`0.00023`** | `6.948e-5` | **`0.2769`** |
| `ffn23.W2 (ΔW)` | `[1792 × 7168]` | Live Session `ΔW` Buffer | `-0.0001` | `+0.0001` | `+5.933e-8` | `9.57e-6` | `1.914e-5` | `0.0114` |
| `out0.Wo` | `[4096 × 1792]` | BPE Vocabulary Readout | `-0.1112` | `+0.1575` | `+0.00059` | `0.02259` | `0.045171` | `30.6054` |
| `out0.Wo (ΔW)` | `[4096 × 1792]` | Live Session `ΔW` Buffer | `-0.0021` | `+0.0016` | `-1.480e-9` | `1.82e-5` | `3.645e-5` | `0.0247` |

---

## 5. Fourteen-Plate Visual Atlas (`results/images/`)

### Plate 01 · Live Strategic Game-Theory Arena (`🦌 Stag Hunt`) & 4-Panel Mechanistic Strip
![Plate 01: Live Stag Hunt Game Theory Arena and 4-Panel Mechanistic Telemetry](images/01_arena_stag_hunt_plasticity.png)
- **Observation**: Live `gt_stag_hunt` episode alongside Lily and Lily's Twin (`943.41M`). The 4-panel mechanistic strip streams `Activations [24×32]` across `157` prompt tokens, `Attn [24×32]` showing **`ReLU 20.0%` active FFN sparsity** (80% of `7,168` FFN units gated strictly to zero), `ffn23.W2` slice weights, and real-time `Update ΔW [24×32]` (`×10⁻⁴` scale, `‖ΔW‖_F = 0.05205`) after headless Zip + voiced evaluation.

---

### Plate 02 · Split-Screen 3D VRM Avatar & Embedded Neural CT Workstation
![Plate 02: Split-Screen VRM Avatar and Embedded Neural CT Scanner](images/02_ct_split_vrm_avatar.png)
- **Observation**: `50/50` split-screen inspection of `attn0.Wq` (`32-Head Twin-Cloned Attention Mosaic`, `Diverging Cyan–Black–Amber` LUT, `Soft Core ±1σ`, `WW = 0.024638`) while keeping Lily's viscous Stokes-damped VRM avatar live on the left. Voxel `[r=576, c=688]` reads `-0.0158890 (-1.28σ)`.

---

### Plate 03 · Positional Encoding Table `posenc0.P [2048 × 1792]` — `2×2` Context & Width Quadrant Seams
![Plate 03: Positional Encodings posenc0.P showing r=1024 context seam and c=896 Twin-Clone seam](images/03_ct_posenc_2048_quadrant_seams.png)
- **Observation**: One of the clearest geometric artifacts in the entire `943.41M` model. Two perpendicular structural boundaries divide `posenc0.P` into four quadrants:
  1. **Horizontal seam at sequence position `r = 1024`**: separates the original `0..1023` context window trained on earlier ladder rungs from the `1024..2047` extended `L = 2,048` context window (`~8,200` English characters).
  2. **Vertical seam at residual dimension `c = 896`**: separates primary residual channels `0..895` from Twin-Cloned residual channels `896..1791`, overlaid on vertical multi-frequency positional wave stripes (`MIN -0.2201`, `MAX +0.2713`, `σ = 0.04079`, `‖W‖_F = 39.0919`).

---

### Plate 04 · BPE Token Embedding Matrix `embed0.Em [4096 × 1792]` (`Thermal Magma`, `Soft Core ±1σ`)
![Plate 04: BPE Token Embeddings embed0.Em under Thermal Magma LUT](images/04_ct_embed0_bpe_4096x1792.png)
- **Observation**: Across all `4,096` BPE subword rows (`7.34M` `float32` weights, `‖W‖_F = 60.6933`), vertical bright/dark filaments run top-to-bottom at fixed column coordinates—most prominently near the `c = 896` Twin-Clone boundary and shared outlier bus channels `(152, 1048)` and `(584, 1480)`—while rows `0..255` (raw byte tokens and ASCII control/punctuation tokens) form a distinct horizontal band at the top margin.

---

### Plate 05 · Early Base Block `L0` Query Mosaic `attn0.Wq [32 × 56 × 1792]`
![Plate 05: Early Layer L0 attn0.Wq 32-Head Mosaic](images/05_ct_L0_attn0_wq_32head_mosaic.png)
- **Observation**: Reshaped across all `32` heads (`[1792 × 1792]`, `2×2` strided `[896 × 896]` preview, `Diverging Cyan–Black–Amber`, `Soft Core ±1σ`), `L0` exhibits fine-grained local token/character feature detectors (`σ = 0.01232`, `‖W‖_F = 11.0379`) and faint `2×2` quadrant repetition between heads `0..15` (top half) and twin heads `16..31` (bottom half).

---

### Plate 06 · First Interleaved HyperClone Block `L5` Output `attn5.Wo` (`Micro ±0.15σ`, `Plasticity` LUT)
![Plate 06: HyperClone Layer L5 attn5.Wo under Micro 0.15 sigma windowing](images/06_ct_L5_hyperclone_attn5_wo_micro.png)
- **Observation**: Initialized strictly to `0.0` at Step 0 so block `L5` acted as a lossless identity pass-through, `attn5.Wo` now holds `σ = 0.00011` (`‖W‖_F = 0.0971`, `WW = 3.251e-5` under `Micro ±0.15σ`). Notice the **vertical green/crimson column bands** and the `1D` Row Oscilloscope modulation: rather than uniform Gaussian noise, DiLoCo gradients selectively grew specific head-output blocks aligned with active residual bus dimensions.

---

### Plate 07 · Mid-Network Base Block `L12` Query Mosaic `attn12.Wq` (`Thermal Magma`, `Soft Core ±1σ`)
![Plate 07: Mid-Network Layer L12 attn12.Wq 32-Head Mosaic](images/07_ct_L12_attn12_wq_32head_mosaic.png)
- **Observation**: Mid-network semantic routing block `L12` (`σ = 0.01388`, `‖W‖_F = 12.4364`, highest base attention variance in the stack). Horizontal `56`-row head bands and vertical residual-bus streaks form a crisp woven texture.

---

### Plates 08 & 09 · `1:1` Native Full-Resolution Twin-Head Symmetry Breaking (`attn12.Wq` Head `H0` vs. Twin `H16`)
![Plate 08: L12 Single Attention Head H0 at 1:1 full resolution](images/08_ct_L12_twin_head_H0_1to1.png)
![Plate 09: L12 Twin Partner Attention Head H16 at 1:1 full resolution](images/09_ct_L12_twin_head_H16_1to1.png)
- **Observation**: Direct `1:1` full-resolution (`[56 × 1792]`, `100,352` `float32` weights each) comparison of **Head `H0`** and its Twin-Cloned partner **Head `H16`** at the exact same voxel coordinate `[r = 27, c = 857]`:
  - Both heads preserve matched macro-scale statistics (`σ = 0.01353` vs. `0.01353`, `ROW ‖W[27,:]‖₂ = 0.5745` vs. `0.5746`—distinct from non-twin neighbor `H1` at `σ = 0.01292`).
  - Yet under the `15×15` Voxel Magnifier and `1D` Row Oscilloscope, individual weights have cleanly diverged (`H0 = -0.0244059 / -1.81σ`, range `[-0.0628, +0.0592]`, `‖W‖_F = 4.2870` vs. `H16 = -0.0283457 / -2.10σ`, range `[-0.0650, +0.0562]`, `‖W‖_F = 4.2862`), confirming functional head specialization post-cloning.

---

### Plate 10 · Final HyperClone Block `L23` Attention Output `attn23.Wo` (`CT Grayscale`, `Micro ±0.15σ`)
![Plate 10: Deepest HyperClone Block L23 attn23.Wo under Hounsfield CT Grayscale](images/10_ct_L23_hyperclone_attn23_wo_grayscale.png)
- **Observation**: Compared to `L5` (`σ = 0.00011`, `‖W‖_F = 0.0971`), final-layer HyperClone `attn23.Wo` has grown nearly **`2×` larger in Frobenius norm and standard deviation** (`σ = 0.00020`, `‖W‖_F = 0.1829`), reflecting stronger gradient flow close to the vocabulary readout.

---

### Plate 11 · Final-Layer FFN Output `ffn23.W2 [1792 × 7168]` — Twin Seams & Residual Bus Streaks
![Plate 11: Final-Layer FFN Output Projection ffn23.W2 under Plasticity LUT and Micro 0.15 sigma](images/11_ct_ffn23_w2_twin_seams_plasticity.png)
- **Observation**: `ffn23.W2` (`12.84M` weights, direct target of both Metal DiLoCo and bounded online REINFORCE plasticity) under `Plasticity Crimson–Black–Emerald` and `Micro ±0.15σ` (`WW = 6.948e-5`) displays **bright horizontal streaks** at the primary/twin midpoint (`r = 896`) and outlier residual bus rows, crossed by a **vertical Twin-FFN seam** at `c = 3584` (`7168 / 2`). Cumulative sleep-consolidated plasticity on `ffn23.W2` reaches `‖ΔW‖_F = 0.8307` across an **effective stable rank of `12.363`**.

---

### Plate 12 · BPE Vocabulary Readout `out0.Wo [4096 × 1792]` — Byte Band & Residual Column Filaments
![Plate 12: BPE Vocabulary Readout out0.Wo under Thermal Magma LUT](images/12_ct_out0_wo_bpe_readout_streaks.png)
- **Observation**: `out0.Wo` (`‖W‖_F = 30.6054`, `σ = 0.02259`) shows a bright crown across rows `0..255` (base UTF-8 byte & punctuation tokens) and high-contrast vertical column streaks running down all `4,096` vocabulary tokens (e.g., `COL ‖W[:, 650]‖₂ = 1.5595` vs. `ROW ‖W[1826, :]‖₂ = 0.7557`), showing how specific residual channels broadcast global logit biases (such as dialogue punctuation, turn boundaries, or lexical part-of-speech gates) across large swathes of the vocabulary.

---

### Plate 13 · Live Session Readout Plasticity `out0.Wo (ΔW)` — Rank-1 Outer-Product Plaid
![Plate 13: Live Readout Plasticity Delta W showing exact Rank-1 Outer-Product Horizontal and Vertical Plaid](images/13_ct_out0_wo_delta_rank1_plaid.png)
- **Observation**: Switching the CT signal mode from `W (Weights)` to **`ΔW (Plasticity)`** isolates the live online policy-gradient update $\Delta W = W_{\text{live}} - W_{\text{anchor}}$ (`‖ΔW‖_F = 0.0247` in the active session; `1.6485` cumulative across sleep consolidations, **effective stable rank `1.804`**). Because each REINFORCE step adds $\eta R (e_{\text{tok}} - p) h_{\text{last}}^\top$, `ΔW` materializes visually as **razor-sharp horizontal lines** on reinforced/penalized BPE token rows (positive amber for rewarded game-theory/dictionary tokens, negative cyan for out-of-dictionary mashups and premature newline silence fouls) intersected by a **single sharp vertical amber line at column `c = 1714`** (`COL ‖ΔW[:, 1714]‖₂ = 0.0012`).

---

### Plate 14 · Full `2,048`-Token BPE KV-Cache Context & Live System Prompt Inspector
![Plate 14: 2,048-Token BPE KV-Cache Context Occupancy and Verbatim Prompt Inspector](images/14_context_2048_kv_cache_inspector.png)
- **Observation**: Live `Context` tab showing `1892 / 2048 KV tokens (100.0% FULL · sliding + auto-sleep active)` (`1,865` prompt BPE tokens + `27` generated BPE tokens, with `781` older tokens auto-consolidated into weights via Force Sleep before rolling off the FIFO window), inline editable System Prompt (`Section 0`), and Referee feedback notes threaded directly into Lily's active KV cache.
