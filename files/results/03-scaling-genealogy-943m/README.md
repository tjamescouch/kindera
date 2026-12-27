# Study 03 · Checkpoint Audit, Scaling Genealogy & Attention Analysis · `Biggest-Lily` (`943M`)

[← Back to `results/` Index](../README.md)

This directory documents an empirical audit of `Biggest-Lily` (`24` layers, `d_model = 1792`, `32` heads, `d_k = 56`, `d_ff = 7168`, `L = 2048`, `V = 4096` byte-level BPE) comparing the **Step-0 upscaled checkpoint** (`biggest_lily_943m_init.npz`), **DiLoCo Round 39–40** (`~640k–655k` tokens trained at `batch = 1, H = 8`), and the **online plasticity overlay** (`kindera_sleep_consolidated_tensors.npz`), across **18 plates** (`14` viewer captures + `4` controlled diagnostic plots).

Throughout, **pipeline construction artifacts** (seams, symmetry copies, and rank-1 outer-product lines created directly by the upscaling and REINFORCE equations) are separated from **measured post-upscale training effects**, with explicit Gaussian, random-channel, and counterfactual controls.

- **Reproducible Audit Script**: [`audit_checkpoint.py`](audit_checkpoint.py) (pure `numpy` + standalone 4,096-vocab byte-level BPE; reproduces every norm table, null control, counterfactual attention pass, causal head/channel ablation, and 24-layer induction survey below).
- **Recorded Quantitative Receipt**: [`audit_receipt_943m_round40.json`](audit_receipt_943m_round40.json).

```bash
python3 results/audit_checkpoint.py \
  --step0-npz /path/to/biggest_lily_943m_init.npz \
  --trained-npz /path/to/round_000040/shared_weights.npz \
  --sleep-npz /path/to/kindera_sleep_consolidated_tensors.npz \
  --bpe-json /path/to/bpe.json \
  --out-json results/audit_receipt_943m_round40.json
```

---

## 1. Main Conclusions

1. **Actionable capacity bottleneck: both the fresh `202M → 943M` width doubling and the older `23M → 104M` width doubling broke symmetry weakly (`8.6%` and `21.0%` final-layer divergence), leaving `943M` running far below its nominal capacity (`perturb_scale = 0.006` is too small relative to layer norm).**
   - At Step 0 of `202M → 943M`, `float64` logits match the `202M` parent to `2.29 × 10⁻¹⁴` and `‖h[:896] − h[896:]‖₂ / ‖h‖₂ = 0.00%` across all 24 layers.
   - After `~640k` tokens (Round 39–40), the fresh Rung-4 twin split `‖h[:896] − h[896:1792]‖₂ / ‖h‖₂` reaches only **`4.20%` at `L12` and `8.61%` after `L23`** (**Plate 15, right**; `100%` = orthogonal equal-norm halves).
   - More tellingly, measuring the **older Rung-2 twin split inside the same checkpoint** (`‖h[:448] − h[448:896]‖₂ / ‖h[:896]‖₂`, from the earlier `23M → 104M` `448 → 896` width doubling that already completed `104M` and `202M` training) reaches only **`12.79%` at `L12` and `21.04%` after `L23`**, with `L12` attention-map correlation between `H0..7` and `H8..15` still at **`r = 0.9080`** (**Plate 18, left**). Because `perturb_scale = 0.006–0.008` is small relative to base-layer `‖Wo‖_F ≈ 24`, the 32 heads in base layers still operate largely as **`4` near-copies of `Lily-23M`'s original `8` heads**.
2. **All four historical scaling rungs (`23M → 104M → 202M → 943M`) remain stratified by output norm.**
   - Unstrided `‖attn.Wo‖_F` across `L0..L23` (**Plate 15, left**) partitions cleanly into four strata:
     - **Rung 1 (`23M` base, 8 blocks — `L0, 2, 4, 7, 12, 14, 16, 19`)**: `‖Wo‖_F = 22.92–29.17`, `‖W2‖_F = 38.56–46.41`.
     - **Rung 2 (`23M → 104M` zero-init, 2 blocks — `L9, L21`)**: `‖Wo‖_F = 8.52, 9.16`, `‖W2‖_F = 23.63, 24.09`.
     - **Rung 3 (`104M → 202M` zero-init, 10 odd blocks — `L1, 3, 6, 8, 10, 13, 15, 18, 20, 22`)**: `‖Wo‖_F = 5.42–5.48`, `‖W2‖_F = 10.91–11.14`. `L22` (`src = 19` in `202M`) is `4×` smaller than `L0` or `L12` because it was zero-initialized in Rung 3, not due to depth regularization.
     - **Rung 4 (`202M → 943M` zero-init, 4 blocks — `L5, 11, 17, 23`)**: `‖Wo‖_F = [0.222, 0.241, 0.323, 0.393]` (`~1%–1.6%` of Rung 1) and `‖W2‖_F = [0.792, 0.846, 0.933, 0.885]` (non-monotonic in `W2`, peaking at `L17`).
3. **Rung-4 zero-init output matrices are low-rank (`stable rank 4.2–6.7`), though `±0.15σ` display windowing visually clips them into speckle.**
   - Against an isotropic `[1792 × 1792]` Gaussian null (Marchenko–Pastur stable rank `‖W‖_F² / σ₁² = 455.9`, base `L12` `attn12.Wo = 86.9`), `attn{5,11,17,23}.Wo` have stable ranks **`5.51, 6.70, 4.47, 4.21`** (`ffn{5,11,17,23}.W2` = **`42.3, 35.4, 30.1, 13.9`** vs. `827.7` Gaussian null). Few outer DiLoCo steps have populated only a small number of singular directions, even though a `±0.15σ` viewer window clips `~88%` of pixels to colormap endpoints (**Plate 06**).
4. **Held-out prose loss has not improved over the `202M` parent, and online `ΔW` mostly adjusts newline (`'\n'`) stopping.**
   - Held-out prose cross-entropy started at **`0.36263` nats/char** at Step 0 (`202M` parent), rose (worsened) to **`0.38958`** at Round 28 under `batch = 1` mixed-domain/code updates, and stands at **`0.37641` nats/char** at Round 39 (`+0.01378` nats/char worse than Step 0, **Plate 16, left**).
   - Online REINFORCE + sleep updates on `out0.Wo` (`‖ΔW‖_F = 1.6485`, stable rank `1.804`, `70.32%` energy in top 5 singular values) are led by **`token_id = 10` (`'\n'`, row `‖Δw₁₀‖₂ = 0.1396`)**, `1.75×` any lexical token (`' sle'` `0.0799`, `' newsp'` `0.0782`, `' teleph'` `0.0769`).
   - Across all 24 layers on `[A B … A] → B` repeated random 32-token sequences (**Plate 18, right**), peak induction-head mass $\mathbb{E}[P(i, i-31)]$ reaches only **`12.48%` (`L14`) and `10.51%` (`L15`)**, yielding a modest `0.82`-nat second-half copy reduction (`12.18 → 11.36` nats; `+0.31` nats lost when top 6 induction pairs are ablated vs. `-0.21` nats for low-induction controls).
5. **High-norm residual channel pairs (`(152, 1048)`, `+2.84σ`) are ordinary Gaussian maxima with null causal ablation effect, whereas `act0.attn` diagonals split cleanly under counterfactuals into Positional Shift (`j = i − 1`) vs. Content Self-Affinity (`j = i`) heads.**
   - Across `896` independent standard-normal draws, the median maximum is `3.166σ` ($P(\max_{1 \le c \le 896} Z_c > 2.835) = 0.872$, i.e. `87.2%`), and ablating `(152, 1048)` across all 24 layers shifts logits by `KL = 0.00250` nats vs. `0.00247 ± 0.00196` nats for 24 random twin pairs (`z = +0.014σ`, **Plate 16, right**).
   - Conversely, in `act0.attn` (**Plate 17**), zeroing token embeddings (`Em = 0`) vs. zeroing positional encodings (`P = 0` on 64 distinct BPE tokens) cleanly separates `4` **positional previous-token shift quadruplets** ($j = i - 1$, `91.6%–97.5%` mass when `Em = 0`, collapsing to `4.2%–8.3%` when `P = 0`; group ablation `+0.636` nats/tok) from `8` **content self-affinity quadruplets** ($j = i$, `88.3%–99.88%` mass when `P = 0` driven by positive bilinear trace $\frac{1}{\sqrt{d_k}}\mathrm{Tr}(W_q^\top W_k) = +1.03\text{ to }+2.03$; group ablation `+3.395` nats/tok) and `4` **diffuse context-wedge quadruplets** (`entropy = 0.40–0.87`; group ablation `+0.598` nats/tok, highest single-pair impact `+0.0815` nats/tok).

- **Caveat on early training horizon**: `~640k–655k` tokens (`40` outer rounds at `batch = 1, H = 8`) is a very early snapshot for a `943M`-parameter model. However, checking `HyperClone-Lily 381.52M` after `80` rounds at `batch = 16` (`~40M` tokens, base `‖Wo‖_F ≈ 46–50`) confirms that fixed `perturb_scale = 0.006` still reaches only `7.41%` final-layer twin divergence (`L6` twin head correlation `r = 0.9985`), showing that perturbation scale should be normalized to parent layer RMS (e.g., `0.15 × RMS(W)`) rather than a fixed absolute constant.

---

## 2. Twin-Clone Symmetry-Breaking Algebra & Step-0 Diffs

In `emergent_inference/upscale_incontext.py` (`upscale_kid_bpe_params`, `perturb_scale = 0.006`), `2×` width expansion (`DM: 896 → 1792`, `NH: 16 → 32`, `DH: 3584 → 7168`) uses **independent** Gaussian perturbations across Twin A vs. Twin B and across top vs. bottom residual halves (not a single symmetric perturbation matrix, which would leave the twin subspace invariant forever):

```math
W_{q,\text{twin }A} = \frac{1}{2}\begin{bmatrix} W_q + D_a & W_q - D_a \end{bmatrix}, \qquad W_{q,\text{twin }B} = \frac{1}{2}\begin{bmatrix} W_q + D_b & W_q - D_b \end{bmatrix} \qquad (D_a \neq D_b)
```

```math
W_{o,\text{twin }A} = \frac{1}{2}\begin{bmatrix} W_o + \Gamma_o \\ W_o + H_o \end{bmatrix}, \quad W_{o,\text{twin }B} = \frac{1}{2}\begin{bmatrix} W_o - \Gamma_o \\ W_o - H_o \end{bmatrix} \quad (\Gamma_o \neq H_o), \qquad W_{\text{out}} = \frac{1}{2}\begin{bmatrix} W_{\text{out},s} + D_{\text{out}} & W_{\text{out},s} - D_{\text{out}} \end{bmatrix}
```

- **Forward Step 0**: On twin input $h_{\text{twin}} = (h, h)$, $W_{q,A} h_{\text{twin}} = W_{q,B} h_{\text{twin}} = W_q h \implies v_A = v_B$, so $\pm\Gamma_o, \pm H_o, \pm D_{\text{out}}$ cancel identically (`2.29 × 10⁻¹⁴` in `float64`).
- **Backward Step 0**: $D_{\text{out}} \neq 0$ makes $g_{\text{top}} = \nabla_{h[:896]}\mathcal{L} \neq g_{\text{bot}} = \nabla_{h[896:]}\mathcal{L}$, and $\Gamma_o \neq H_o$ gives $\nabla_{v_A}\mathcal{L} - \nabla_{v_B}\mathcal{L} = \Gamma_o^\top g_{\text{top}} + H_o^\top g_{\text{bot}} \neq 0$.
- **Why base-layer divergence is slow**: Relative to `‖Wo‖_F ≈ 24–29` in Rung-1 blocks, `perturb_scale = 0.006` injects only a `~0.2%` gradient asymmetry per step, so `cos(ΔWq_A, ΔWq_B)` stays `0.971–0.990` in Rung-1 blocks vs. `-0.13 .. +0.58` in smaller-norm Rung-3 blocks (`‖Wo‖_F ≈ 5.44`).

![Plate 15: 24-Layer Output Scale Genealogy across 4 Scaling Rungs and Empirical Twin Activation Divergence](../images/15_genealogy_and_twin_divergence.png)

![Plate 16: Held-Out Prose Loss Rounds 0..39 vs 202M Parent and Causal Channel Knockout Null Distribution](../images/16_heldout_loss_and_channel_ablation.png)

![Plate 18: Mature Rung-2 vs Fresh Rung-4 Twin Divergence and 24-Layer Induction Circuit Survey](../images/18_twin_maturity_and_induction_circuit.png)

---

## 3. Complete 24-Layer Norm, Genealogy & Step-0 Movement Table

Exact unstrided `float64` Frobenius norms comparing Step 0 (`biggest_lily_943m_init.npz`) against DiLoCo Round 39 (`shared_weights.npz`). *(Note: In the `/weights` UI screenshots below, full-tensor mosaic previews downsample by `2×2` or `3×3` striding and report the norm of the strided preview buffer—roughly `1/2` or `1/3` of the full tensor norm.)*

| Block | `202M` Src | Rung Origin | `‖Wo‖_F` (Step 0) | `‖Wo‖_F` (R39) | `‖ΔWo‖_F` | `‖W2‖_F` (Step 0) | `‖W2‖_F` (R39) | `‖ΔW2‖_F` | `‖ΔWq‖ / ‖Wq₀‖` | `cos(ΔWq_A, ΔWq_B)` | Twin Asym Ratio |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `L0` | `0` | Rung 1 (`23M`) | `23.9029` | `23.8892` | `0.4413` | `38.5595` | `38.5606` | `1.0484` | `2.34%` | `0.9889` | `0.1056` |
| `L1` | `1` | Rung 3 (`104→202M`) | `5.4362` | `5.4443` | `0.2183` | `10.8990` | `10.9600` | `1.0189` | `1.81%` | `0.5768` | `0.6506` |
| `L2` | `2` | Rung 1 (`23M`) | `22.9308` | `22.9186` | `0.3538` | `41.2628` | `41.2644` | `0.9796` | `2.33%` | `0.9706` | `0.1715` |
| `L3` | `3` | Rung 3 (`104→202M`) | `5.4130` | `5.4239` | `0.3482` | `10.8602` | `10.9127` | `0.9737` | `2.15%` | `0.1473` | `0.9234` |
| `L4` | `4` | Rung 1 (`23M`) | `24.4758` | `24.4741` | `0.4462` | `42.8293` | `42.8310` | `1.0122` | `2.32%` | `0.9830` | `0.1305` |
| `L5` | `—` | **Rung 4 (`202→943M`)** | **`0.0000`** | **`0.2000`** | `0.2000` | **`0.0000`** | **`0.7448`** | `0.7448` | `3.38%` | `-0.0158` | `1.0079` |
| `L6` | `5` | Rung 3 (`104→202M`) | `5.4445` | `5.4753` | `0.5130` | `10.8905` | `10.9535` | `1.0513` | `2.48%` | `0.1369` | `0.9290` |
| `L7` | `6` | Rung 1 (`23M`) | `24.0024` | `23.9970` | `0.4793` | `43.0114` | `43.0102` | `1.0519` | `2.25%` | `0.9831` | `0.1299` |
| `L8` | `7` | Rung 3 (`104→202M`) | `5.4460` | `5.4811` | `0.5445` | `10.9231` | `10.9960` | `1.1065` | `2.45%` | `-0.1262` | `1.0612` |
| `L9` | `8` | Rung 2 (`23→104M`) | `8.5188` | `8.5191` | `0.3452` | `23.5903` | `23.6325` | `1.2149` | `2.27%` | `0.9925` | `0.0863` |
| `L10` | `9` | Rung 3 (`104→202M`) | `5.4056` | `5.4189` | `0.4045` | `11.0518` | `11.1381` | `1.1489` | `2.52%` | `0.4770` | `0.7232` |
| `L11` | `—` | **Rung 4 (`202→943M`)** | **`0.0000`** | **`0.2222`** | `0.2222` | **`0.0000`** | **`0.7977`** | `0.7977` | `3.00%` | `0.0138` | `0.9931` |
| `L12` | `10` | Rung 1 (`23M`) | `24.9179` | `24.9119` | `0.4897` | `43.1961` | `43.1953` | `1.0653` | `2.30%` | `0.9824` | `0.1328` |
| `L13` | `11` | Rung 3 (`104→202M`) | `5.4437` | `5.4767` | `0.5311` | `10.9233` | `10.9906` | `1.0646` | `2.43%` | `-0.0512` | `1.0253` |
| `L14` | `12` | Rung 1 (`23M`) | `25.9022` | `25.8970` | `0.4938` | `43.6369` | `43.6384` | `1.0754` | `2.41%` | `0.9831` | `0.1302` |
| `L15` | `13` | Rung 3 (`104→202M`) | `5.4474` | `5.4809` | `0.5357` | `10.9275` | `11.0001` | `1.0973` | `2.50%` | `-0.1088` | `1.0530` |
| `L16` | `14` | Rung 1 (`23M`) | `25.9127` | `25.9051` | `0.4802` | `44.6996` | `44.7027` | `1.0767` | `2.37%` | `0.9843` | `0.1254` |
| `L17` | `—` | **Rung 4 (`202→943M`)** | **`0.0000`** | **`0.3072`** | `0.3072` | **`0.0000`** | **`0.8805`** | `0.8805` | `2.80%` | `0.0223` | `0.9888` |
| `L18` | `15` | Rung 3 (`104→202M`) | `5.4466` | `5.4790` | `0.5295` | `10.9202` | `10.9917` | `1.0860` | `2.60%` | `-0.0371` | `1.0184` |
| `L19` | `16` | Rung 1 (`23M`) | `29.1714` | `29.1652` | `0.4879` | `46.4091` | `46.4134` | `1.1345` | `2.41%` | `0.9897` | `0.1016` |
| `L20` | `17` | Rung 3 (`104→202M`) | `5.4396` | `5.4667` | `0.5135` | `10.9210` | `10.9963` | `1.1264` | `2.55%` | `0.0282` | `0.9858` |
| `L21` | `18` | Rung 2 (`23→104M`) | `9.1552` | `9.1639` | `0.5011` | `24.0325` | `24.0875` | `1.2997` | `3.14%` | `0.9283` | `0.2679` |
| `L22` | `19` | Rung 3 (`104→202M`) | `5.4363` | `5.4648` | `0.5498` | `10.9144` | `10.9864` | `1.0465` | `3.27%` | `0.3993` | `0.7751` |
| `L23` | `—` | **Rung 4 (`202→943M`)** | **`0.0000`** | **`0.3767`** | `0.3767` | **`0.0000`** | **`0.8425`** | `0.8425` | `2.96%` | `0.0084` | `0.9958` |

---

## 4. Plate-by-Plate Quantitative Breakdown (`Plates 01`–`18`)

### Plate 01 · Live `Stag Hunt` Turn, 4-Panel Mini-Strip & Behavioral Failure Mode
![Plate 01: Live Stag Hunt turn and 4-panel activation strip](../images/01_arena_stag_hunt_plasticity.png)
- **What each mini-canvas actually plots (`24` rows = layers `L0..L23`, `32` cols)**:
  - `Activations [24×32]`: last-token residual vector sampled at stride `56` (`h_l[T-1, ::56]`). Continuous vertical columns simply mean the residual stream `h_{l+1} = h_l + Δ_l` preserves channel sign across depth.
  - `Attn [24×32]`: peak attention weight per head on the final token (`max_j P[l, h, T-1, j]`). Notice two exact artifacts: (a) columns `0..15` and `16..31` are visually identical (Rung-4 twin heads), and columns `0..7` and `8..15` also closely repeat (Rung-2 twin heads); (b) rows `5, 11, 17, 23` are noticeably darker/more uniform because Rung-4 blocks have random-initialized `Wq, Wk` (`σ = 0.012`) producing high-entropy uniform softmax rows (`max_j P ≈ 1/T`), whereas Rung-1 rows (`L0, 2, 4, 7, 12, 14, 16, 19`) show bright focused peaks.
  - `ReLU 20.0%`: mean fraction of positive post-ReLU FFN units (`act > 0`) on the final token across layers.
- **Behavioral diagnosis**: On live free-form Turn 2, Lily outputs `"Repeat me: the exact answer is my exact word for a simple definition matches that"` (`-12 pts · ×0.52`, uncommitted foul) and places `98.0%` probability on `'\n'`. As **Plate 14** shows directly, earlier `Vocabulary Puzzle` and `Telephone` turns remained inside the shared `1,892`-token KV prompt buffer and bled into `Stag Hunt` generation. Meanwhile, the green banner above (`74.0% win rate · Score 1000000.0 pts (×10000.00)`) came from `126` headless `⚡ Zip` episodes, where candidates are chosen from pre-written valid templates and `max(prev_pts + delta, prev_pts * factor)` hits the `1,000,000.0` ceiling in `arena_daemon.py`.

---

### Plate 02 · Split-Screen VRM Avatar & Embedded `/weights` Viewer (`attn0.Wq`)
![Plate 02: Split-screen VRM avatar and embedded weight viewer](../images/02_ct_split_vrm_avatar.png)
- **Left pane**: Dual Three.js VRM instances (Lily and Lily's Twin, rendered side-by-side when a Rung-4 Twin mode is active).
- **Right pane**: `/weights?embed=1` filtered to `Embed/Out` (`5/269` catalog items) while displaying `attn0.Wq` at `2×2` striding (`[896 × 896]` of `[1792 × 1792]`). Because `2×2` striding samples `1/4` of entries (`802,816` voxels), the UI's preview L2 norm (`11.0379`) is `≈ 1/2` of the full unstrided Frobenius norm (`21.8260`, since $\sqrt{N/4} \cdot \sigma = \frac{1}{2}\sqrt{N} \cdot \sigma$).

---

### Plate 03 · `posenc0.P [2048 × 1792]` — Multi-Rung Context & Width Splicing Map
![Plate 03: Positional table posenc0.P showing multi-rung row seams and 4x448 column strips](../images/03_ct_posenc_2048_quadrant_seams.png)
- **Four `448`-column vertical strips (`448 → 896 → 1792`)**: Two successive `2×` width doublings duplicated `Lily-23M`'s `448`-dim positional table into four `448`-wide strips (`[0:448], [448:896], [896:1344], [1344:1792]`). Measuring pairwise correlations confirms `corr(cols 0:448, 448:896) = 0.9814` (Rung-2 twins) and `corr(cols 0:896, 896:1792) = 1.0000` (Rung-4 twins).
- **Horizontal discontinuities & `64`-row tiling**: Computing adjacent-row L2 jumps `‖P[r] − P[r−1]‖₂` across `0..2047` (median jump `0.7394`) pinpoints sharp splicing jumps at **`r = 1024` (`2.1485`, `2.91×` median)**, **`r = 1536` (`2.1780`)**, **`r = 1792` (`1.7352`)**, **`r = 768` (`1.7342`)**, and **`r = 1280` (`1.7033`)**, plus a `64`-row periodic autocorrelation (`r = 0.6677` at lag `64`) produced directly by `0.5 * P_interp[L_s:] + 0.5 * np.tile(P_s[-64:], ...)` in `upscale_incontext.py:171`.

---

### Plate 04 (`embed0.Em`) & Plate 12 (`out0.Wo`) · Why Rows `0..255` Flip from Dark to Bright
![Plate 04: BPE token embeddings embed0.Em](../images/04_ct_embed0_bpe_4096x1792.png)
![Plate 12: out0.Wo readout matrix](../images/12_ct_out0_wo_bpe_readout_streaks.png)
- Both matrices have shape `[4096 × 1792]` (`2×2` strided `[2048 × 896]` in full preview) with four `448`-column vertical echoes (`corr(0:448, 448:896) = 0.9969` in `Em`, `0.9550` in `out0.Wo`; `corr(0:896, 896:1792) = 1.0000` in `Em`, `0.9635` in `out0.Wo`).
- **Why the top `256`-row byte band (`rows 0..255`) is dark in `embed0.Em` (Plate 04) yet bright white-gold in `out0.Wo` (Plate 12)**:
  - In byte-level BPE, token IDs `0..255` are raw single bytes (`161` of which are ASCII control bytes `0..31` or non-ASCII bytes `127..255` that almost never appear unmerged in English inputs).
  - In **`embed0.Em`**, unused input rows receive zero gradient while AdamW weight decay (`λ = 0.05`) shrinks them toward zero: their mean row L2 norm is **`0.7610`**, **`2.6×` smaller** than printable ASCII bytes (`1.8134`) and merged BPE subwords (`1.9815` for early merges `256..767`; `1.9100` for merges `768..4095`). Under `Magma`, small-magnitude rows near zero render dark.
  - In **`out0.Wo`**, every vocabulary row receives negative softmax gradient $-\sum p_v h$ on *every* predicted token, pushing never-occurring byte tokens to large **negative-logit** projection vectors (`mean row L2 = 1.2489` vs. `0.9530` for early BPE merges and `0.9118` for late merges) so $p(\text{dead byte}) \to 0$ — creating the high-contrast top crown in Plate 12.

---

### Plates 05 (`L0 attn0.Wq`) & 07 (`L12 attn12.Wq`) · 32-Head Query Mosaics
![Plate 05: L0 attn0.Wq mosaic](../images/05_ct_L0_attn0_wq_32head_mosaic.png)
![Plate 07: L12 attn12.Wq mosaic](../images/07_ct_L12_attn12_wq_32head_mosaic.png)
- `[32 × 56 × 1792]` reshaped to `[1792 × 1792]` (`2×2` strided `[896 × 896]`). Because both Rung-2 (`8H → 16H`, `448 → 896`) and Rung-4 (`16H → 32H`, `896 → 1792`) correlations remain high (`0.8995` and `0.9532` in `L12`), horizontal `56`-row head bands repeat `4×` vertically (`H_k, H_{k+8}, H_{k+16}, H_{k+24}`) and `448`-col blocks repeat `4×` horizontally.

---

### Plates 06 (`L5 attn5.Wo`), 10 (`L23 attn23.Wo`) & 11 (`ffn23.W2`) · Zero-Init Expansion Blocks
![Plate 06: L5 attn5.Wo under tight 0.15 sigma window](../images/06_ct_L5_hyperclone_attn5_wo_micro.png)
![Plate 10: L23 attn23.Wo grayscale](../images/10_ct_L23_hyperclone_attn23_wo_grayscale.png)
![Plate 11: ffn23.W2 showing r=896 and c=3584 seams](../images/11_ct_ffn23_w2_twin_seams_plasticity.png)
- **Visual texture vs. underlying rank**: All three tensors started strictly at `0.0` at Step 0 and remain `50×–120×` smaller in elementwise `σ` (`0.00011–0.00023`) than Rung-1 blocks (`σ ≈ 0.012–0.014`). Viewing them under `Micro (±0.15σ)` clips `~88%` of entries to the colormap extremes, producing a dense speckled appearance in **Plates 06 & 10**. However, singular-value analysis shows they are **not** isotropic Gaussian matrices: `attn5.Wo` and `attn23.Wo` have stable ranks **`5.51` and `4.21`** (vs. `455.9` Gaussian null), and `ffn23.W2` has stable rank **`13.94`** (vs. `827.7` Gaussian null).
- **Seams in Plate 11 (`ffn23.W2 [1792 × 7168]`, `3×3` strided `[598 × 2390]`)**: Because `ffn23.W1` was initialized with i.i.d. random Gaussian rows (breaking `3584 + 3584` FFN hidden symmetry on `L23`), while the incoming residual stream $h_{23}$ still has `~91.4%` identical top (`0..895`) and bottom (`896..1791`) halves (`corr ≈ 0.99`), the backpropagated gradient $\nabla_{W_2}\mathcal{L} = g_{24} a_{23}^\top$ writes nearly identical updates onto rows `0..895` and `896..1791`, creating a `2×` vertical duplication with a visible horizontal seam at `r = 896` (plus subtle horizontal outlier lines where online REINFORCE updated `ffn23.W2`).

---

### Plates 08 & 09 · `1:1` Single-Head Comparison (`attn12.Wq` Head `H0` vs. Twin `H16`)
![Plate 08: L12 Head H0](../images/08_ct_L12_twin_head_H0_1to1.png)
![Plate 09: L12 Head H16](../images/09_ct_L12_twin_head_H16_1to1.png)
- Full `1:1` unstrided `[56 × 1792]` slices (`‖W_{H0}‖_F = 4.2872`, `‖W_{H16}‖_F = 4.2864`).
- **Exact decomposition of why individual pixels differ**:
  - Step-0 initialization difference `‖W_{H0,0} − W_{H16,0}‖_F = 1.34188` (from $D_a - D_b$ at `perturb_scale = 0.006`).
  - Round-40 total difference `‖W_{H0,40} − W_{H16,40}‖_F = 1.34183`.
  - Actual learned differential update `‖(W_{H0,40} − W_{H0,0}) − (W_{H16,40} − W_{H16,0})‖_F = 0.02418` (`1.8%` in norm, `0.03%` in energy).
  - Thus **virtually 100% of the visible pixel differences between Plates 08 and 09 are the Step-0 $D_a - D_b$ perturbation**, not post-upscale specialization. (For comparison, `H0` vs. its older Rung-2 twin `H8` has total difference `1.88073`.)

---

### Plate 13 · `out0.Wo (ΔW)` — Rank-1 Outer-Product REINFORCE Sanity Check
![Plate 13: out0.Wo live Delta W outer-product lines](../images/13_ct_out0_wo_delta_rank1_plaid.png)
- Switching `/weights` to `ΔW (Plasticity)` subtracts the session anchor (`W_live − W_anchor`, `10` online updates in that session, `‖ΔW‖_F = 0.0247`). Because each online step adds $\eta R (e_{\text{tok}} - p) h_{\text{last}}^\top$, only the small set of spoken/target BPE token rows receive non-zero updates (horizontal lines, led by `row 10` = `'\n'` and active dialogue subwords), while shared peak coordinates of $h_{\text{last}}$ across those 10 turns (`col 1714` and its `-896` twin `col 818`) appear as faint vertical lines.

---

### Plate 14 · `2,048`-Token KV-Cache Context Inspector — Root Cause of Cross-Game Bleed
![Plate 14: Context tab showing 1892/2048 active BPE tokens](../images/14_context_2048_kv_cache_inspector.png)
- Displays the verbatim `1,892`-token BPE prompt inside the `2,048`-token KV buffer during `gt_stag_hunt`. Inspecting the text directly explains **Plate 01's failure**: `persistent_recent_turns` threaded prior `Synonyms & Antonyms`, `Vocabulary Puzzle`, and `Repeat me` turns directly ahead of the `Stag Hunt` prompt, and without strong late-layer induction/instruction-routing heads (**Plate 18, right**), the model copied the repeated `"Repeat me: the exact answer..."` prefix rather than committing to `stag` or `hare`.

---

### Plate 17 · Counterfactual & Causal Decomposition of the `4 × 8` Attention Diagonal Mosaic (`act0.attn`)
![Plate 17: Three-panel counterfactual decomposition of act0.attn on real BPE tokens](../images/17_attention_mosaic_counterfactual_proof.png)

In `/weights`, `act0.attn` (`[32, 64, 64]`) is tiled into `4` rows × `8` columns (`[256 × 512]`): Row `0` = `H0..7`, Row `1` = `H8..15` (Rung-2 twins of Row `0`), Row `2` = `H16..23`, Row `3` = `H24..31` (Rung-4 twins of Rows `0–1`).
- **Sky-blue upper triangles**: Causal masking forces $P_{h,i,j} = 0$ for $j > i$. Because each of the `64` rows sums to `1`, the exact tensor mean is $\mu = 1/64 = 0.015625$ ($\sigma = 0.0861$). Centering the Cyan–Black–Amber window at $WL = +0.015625$ maps `0.0` to `-0.18σ` (sky blue), diffuse `~1/64` weights to black, and focused weights ($P \gg 1/64$) to gold.
- **Four-row column repetition**: Because both Rung-2 (`H0..7` vs. `H8..15`) and Rung-4 (`H0..15` vs. `H16..31`) twin correlations remain high in `L0`, **all four tiles in each of the 8 columns execute nearly the same head pattern** (with partial divergence in Col `1` between `H1` and `H9`).
- **Counterfactual separation & real-BPE causal head ablations** (`8` held-out BPE passages, baseline `NLL = 4.1249` nats/tok):

| `L0` Column(s) | Head Quadruplets | Live BPE Pattern (Panel 1) | Positional-Only `Em = 0` (Panel 2) | Content-Only `P = 0`, 64 Distinct BPE Tokens (Panel 3) | $\frac{1}{\sqrt{d_k}}\mathrm{Tr}(W_q^\top W_k)$ | Group Ablation $\Delta\text{NLL}$ (Mean 1-Pair) |
|---|---|---|---|---|---:|---:|
| **Cols `0, 3`** | `(H0,8,16,24)`, `(H3,11,19,27)` | Offset sub-diagonal $j = i - 1$ (`46%–62%` mass) | $j = i - 1$ **sharpens to `91.6%–97.5%`** | **Diagonal vanishes** (`lag-1` drops to `4.2%–8.3%`) | `+0.16 .. +0.63` | **`+0.636` nats/tok** (`+0.048` / pair) |
| **Cols `2, 4, 5, 7`** | `(H2,10,18,26)`, `(H4,12,20,28)`, `(H5,13,21,29)`, `(H7,15,23,31)` | Main diagonal $j = i$ (`49%–77%` mass) + repeat-token dots | Col `2` shatters into blocky patches (`lag-0 = 11%–13%`) | $j = i$ **sharpens to `88.3%–99.88%`** (`99.88%` in `H10`) | **`+1.03 .. +2.03`** | **`+3.395` nats/tok** (`+0.062` / pair) |
| **Cols `1, 6`** | `(H1,9,17,25)`, `(H6,14,22,30)` | Dark diffuse causal wedge (`entropy = 0.40–0.87`) | Diffuse positional wedge | Diffuse content wedge | `+0.12 .. +0.59` | **`+0.598` nats/tok** (**`+0.081` / pair**) |

Thus the two visually similar gold diagonals in `act0.attn` have opposite causes: **Columns `0` & `3` are pure positional previous-token shift operators** ($P_i W_q^\top W_k P_{i-1}^\top$), whereas **Columns `2, 4, 5, 7` are content self-affinity operators** ($\mathrm{Tr}(W_q^\top W_k) \gg 0 \implies e_x^\top W_q^\top W_k e_x \gg e_x^\top W_q^\top W_k e_y$).

---

### Plates 15, 16 & 18 · Controlled Scaling, Ablation & Induction Diagnostics
- **Plate 15** (embedded in Section 2): 24-layer `‖attn.Wo‖_F` genealogy across Rungs 1–4 (`L0..L23`) and fresh Rung-4 twin residual-stream divergence (`0.00%` at Step 0 → `8.53%–8.61%` at `L23`).
- **Plate 16** (embedded in Section 2): Held-out prose cross-entropy trajectory across DiLoCo Rounds `0..39` vs. the `202M` parent (`0.3626 → 0.3896 → 0.3764` nats/char) and the `24`-pair random twin-channel knockout null distribution (`(152, 1048)` at `z = +0.014σ`).
- **Plate 18** (embedded in Section 2): Mature Rung-2 (`448` vs. `448:896`, `21.04%` at `L23`) vs. fresh Rung-4 (`896` vs. `896:1792`, `8.61%` at `L23`) twin divergence, alongside the 24-layer previous-token ($j = i - 1$) to induction-head ($j = i - 31$ on `[A B … A] → B`, peaking at `12.48%` in `L14` and `10.51%` in `L15`) circuit profile.
