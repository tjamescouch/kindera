# Weight Inspection & Scaling Audit · `Biggest-Lily` (`943M`, Round 39)

This directory records a checkpoint audit of `Biggest-Lily` (`24` layers, `d_model = 1792`, `32` heads, `d_k = 56`, `d_ff = 7168`, `L = 2048`, `V = 4096` BPE) comparing the **Step-0 upscaled checkpoint** (`biggest_lily_943m_init.npz`), **DiLoCo Round 39** (`638,976` tokens trained at `batch = 1, H = 8`), and the **live online plasticity overlay** (`kindera_sleep_consolidated_tensors.npz`), alongside 16 reference plates from the weight viewer (`/weights`) and diagnostic scripts.

It separates **construction artifacts** (patterns put into the weights by the upscaling and update rules themselves, which serve only as pipeline sanity checks) from **empirical training measurements** (how much the `943M` model has actually diverged from its `202M` parent).

---

## 1. Summary of Findings

1. **The `943M` model has barely departed from its `202M` functional subspace (`8.5%` final-layer twin divergence, worse held-out prose loss).**
   - At Step 0, `202M → 943M` upscaling matches the `202M` parent's `float64` logits to `2.29 × 10⁻¹⁴`, with `‖h[:896] − h[896:]‖₂ / ‖h‖₂ = 0.00%` at every layer.
   - After `39` DiLoCo rounds (`638,976` tokens, `~2.5 MB` of mixed procedural/story text at `batch = 1`), twin residual-stream divergence `‖h[:896] − h[896:]‖₂ / ‖h‖₂` reaches only **`3.87%` at `L12` and `8.53%` after `L23`** (`100%` corresponds to orthogonal equal-norm halves).
   - Over the same 39 rounds, held-out prose cross-entropy **regressed** relative to the `202M` parent (`0.36263` nats/char at Step 0 → `0.38958` at Round 28 → **`0.37641` nats/char at Round 39**, `+0.01378` nats/char worse than Step 0). The four newly interleaved blocks (`L5, L11, L17, L23`) remain at **`0.8%–1.6%`** of base-layer output norm (`‖attn.Wo‖_F = 0.20–0.38` vs. `22.9–29.2`).
2. **All four scaling rungs (`23M → 104M → 202M → 943M`) remain visibly stratified by output norm—explaining `L22`.**
   - Plotting `‖attn.Wo‖_F` across all 24 layers (**Plate 15, left**) reveals four discrete strata corresponding to when each block was zero-initialized:
     - **Rung 1 (`23M` original 8 blocks → `L0, 2, 4, 7, 12, 14, 16, 19`)**: `‖Wo‖_F = 22.92–29.17`, `‖W2‖_F = 38.56–46.41`.
     - **Rung 2 (`23M → 104M`, 2 zero-init blocks → `L9, L21`)**: `‖Wo‖_F = 8.52, 9.16`, `‖W2‖_F = 23.63, 24.09`.
     - **Rung 3 (`104M → 202M`, 10 zero-init odd blocks → `L1, 3, 6, 8, 10, 13, 15, 18, 20, 22`)**: `‖Wo‖_F = 5.42–5.48`, `‖W2‖_F = 10.91–11.14`. `L22` (`src = 19` in `202M`) is `4×` smaller than `L0` or `L12` simply because it was a zero-init block from the `104M → 202M` expansion, not because of depth regularization.
     - **Rung 4 (`202M → 943M`, 4 zero-init blocks → `L5, 11, 17, 23`)**: `‖Wo‖_F = [0.200, 0.222, 0.307, 0.377]` and `‖W2‖_F = [0.745, 0.798, 0.881, 0.843]` (non-monotonic in `W2`, peaking at `L17`; `L23` is additionally touched by online REINFORCE).
3. **Online plasticity (`ΔW`) is overwhelmingly shaping newline / stop behavior (`'\n'`), not game strategy.**
   - Cumulative online REINFORCE + sleep consolidation on `out0.Wo` (`‖ΔW‖_F = 1.6485`) has effective stable rank `‖ΔW‖_F² / σ₁² = 1.804` (`70.32%` of energy in the top 5 singular values `1.227, 0.463, 0.289, 0.243, 0.217`).
   - Decoding the vocabulary axis shows **`token_id = 10` (`'\n'`) has the largest row update (`‖Δw₁₀‖₂ = 0.13956`)**, `1.75×` larger than the next highest BPE piece (`' sle'` at `0.07991`, `' newsp'` `0.07816`, `' teleph'` `0.07689`). In live free generation (**Plate 01**), Lily still emits cross-game prompt fragments and puts `98.0%` readout probability on `'\n'`; the `74% win rate` and `1000000.0 pts (×10000.00)` banner beside it are artifacts of template-constrained scoring and multiplicative `10⁶` point capping during headless `⚡ Zip`.
4. **High-norm residual channel pairs (`(152, 1048)`, `(584, 1480)`) are ordinary Gaussian maxima—causal ablation shows zero special effect.**
   - Across `896` independent channel-pair norms, the median maximum of standard normal draws is **`3.166σ`**, and `P(\max_{1..896} Z > 2.835) = 87.2%`. Thus `+2.835σ` at `(152, 1048)` is not an outlier.
   - Knocking out `(152, 1048)` across all 24 layers on held-out prompts shifts output distributions by **`KL(p_clean ‖ p_ablated) = 0.00250` nats** (`3.81%` top-1 flips), virtually identical to the mean of 24 random twin pairs (**`0.00247 ± 0.00196` nats**, **`z = +0.014σ`**, **Plate 16, right**).
5. **Visual seams and plaids in the viewer are construction sanity checks, not emergent features.**
   - The cross-hair seams at `(r = 1024, c = 896)` in `posenc0.P` (**Plate 03**) and `(r = 896, c = 3584)` in `ffn23.W2` (**Plate 11**) confirm where the `L: 1024 → 2048` and `2×` width concatenations were spliced. The orthogonal lines in `out0.Wo (ΔW)` (**Plate 13**) reflect the rank-1 outer-product form $\Delta W = \eta R (e_{\text{tok}} - p) h^\top$ of the REINFORCE rule. Under a tight `±0.15σ` window (**Plate 06**), near-Gaussian weights clip into speckled red/green texture and should not be over-interpreted as structured bands.

---

## 2. Corrected Twin-Clone Symmetry-Breaking Algebra & Step-0 Weight Diffs

An earlier draft wrote the `2×` width expansion as a single-perturbation symmetric block $\frac{1}{2}\bigl[\begin{smallmatrix} W+\varepsilon U & W-\varepsilon U \\ W-\varepsilon U & W+\varepsilon U \end{smallmatrix}\bigr]$. That formula would **not** break symmetry: on twin inputs $[h; h]$, both halves would produce identical activations and receive identical gradients forever.

The actual implementation in `emergent_inference/upscale_incontext.py` (`upscale_kid_bpe_params`, `perturb_scale = 0.006`) breaks backward-pass symmetry using **independent** Gaussian perturbations for Twin A vs. Twin B and for the top vs. bottom halves of the residual stream:

1. **Input projections (`Wq, Wk, Wv` per head `h ∈ 0..15`, and `ffn.W1`)**: draw **two independent** noise tensors $D_a \neq D_b$:
   $$W_{q,\text{twin }A} = \tfrac{1}{2}[\,W_q + D_a,\; W_q - D_a\,], \qquad W_{q,\text{twin }B} = \tfrac{1}{2}[\,W_q + D_b,\; W_q - D_b\,]$$
   On identical Step-0 halves $[h; h]$, both evaluate to $W_q h$, so head outputs satisfy $v_A = v_B$ at Step 0. (Comparing `H0` against `H16` in a single snapshot therefore shows $D_a - D_b$ even at Step 0 with zero learning.)
2. **Residual write-backs (`attn.Wo`, `ffn.W2`) and LM readout (`out0.Wo`)**: draw **independent** top-half and bottom-half perturbations $\Gamma_o \neq H_o$ and $D_{\text{out}} \neq 0$:
   $$W_{o,\text{twin }A} = \tfrac{1}{2}\begin{bmatrix} W_o + \Gamma_o \\ W_o + H_o \end{bmatrix}, \quad W_{o,\text{twin }B} = \tfrac{1}{2}\begin{bmatrix} W_o - \Gamma_o \\ W_o - H_o \end{bmatrix}, \quad W_{\text{out}} = \tfrac{1}{2}[\,W_{\text{out},s} + D_{\text{out}},\; W_{\text{out},s} - D_{\text{out}}\,]$$
   At Step 0 forward pass, $v_A = v_B \implies W_{o,A} v_A + W_{o,B} v_B = \bigl[\begin{smallmatrix} W_o v \\ W_o v \end{smallmatrix}\bigr]$, cancelling $\pm\Gamma_o, \pm H_o, \pm D_{\text{out}}$ to `2.29 × 10⁻¹⁴` in `float64`. On the backward pass, $D_{\text{out}} \neq 0$ makes $\nabla_{h[:896]}\mathcal{L} \neq \nabla_{h[896:]}\mathcal{L}$, and $\Gamma_o \neq H_o$ projects different gradients onto Twin A and Twin B ($\nabla_{v_A}\mathcal{L} - \nabla_{v_B}\mathcal{L} = \Gamma_o^\top g_{\text{top}} + H_o^\top g_{\text{bot}} \neq 0$).

### Diffing Twin Pairs Against Step 0 (`Δ_A = W_{A,39} − W_{A,0}` vs. `Δ_B = W_{B,39} − W_{B,0}`)

Measuring actual **training updates** relative to Step 0 (rather than comparing `H0` to `H16` at a single step) exposes why overall functional divergence is still small at Round 39:

![Plate 15: 24-Layer Output Scale Genealogy across 4 Scaling Rungs and Empirical Twin Activation Divergence](images/15_genealogy_and_twin_divergence.png)

- **In Rung-1 (`23M`) high-norm layers (`L0, 2, 4, 7, 12, 14, 16, 19`)**, `‖Wo‖_F ≈ 24–29` dwarfs `perturb_scale = 0.006`. As a result, the shared component of the backpropagated gradient dominates the asymmetric $\Gamma_o, H_o$ terms: **`cos(Δ_A, Δ_B) = 0.971–0.990`** (`‖Δ_A − Δ_B‖_F / \sqrt{‖Δ_A‖_F² + ‖Δ_B‖_F²} = 0.10–0.17`). Roughly `98%` of `Wq` movement in `L12` is still symmetric across twins.
- **In Rung-3 (`104M → 202M`) smaller-norm layers (`L1, 3, 6, 8, 10, 13, 15, 18, 20, 22`)**, where `‖Wo‖_F ≈ 5.44` is `4.5×` smaller relative to the same `perturb_scale = 0.006`, asymmetric gradient routing is proportionally stronger and **`cos(Δ_A, Δ_B)` drops to `-0.13 .. +0.58`** (`asymmetry ratio = 0.65–1.06`).
- Across the full 24-layer stack on 6 held-out prose and game prompts, `‖h_l[:896] − h_l[896:]‖₂ / ‖h_l‖₂` grows smoothly from `0.14%` after embeddings (due only to `posenc` / `embed` updates) to `3.87%` at `L12` and **`8.53%` at `L23`** (**Plate 15, right**). Output predictions at Round 39 differ from Step 0 by `KL(p_0 ‖ p_39) = 0.343` nats (`68.6%` top-1 token agreement).

---

## 3. Held-Out Loss vs. `202M` Parent & Causal Channel-Knockout Ablation

![Plate 16: Held-Out Prose Loss Rounds 0..39 vs 202M Parent and Causal Channel Knockout Null Distribution](images/16_heldout_loss_and_channel_ablation.png)

- **Held-Out Prose Loss Trajectory (Plate 16, left)**:
  - Step 0 (`202M` parent equivalence): **`0.36263` nats/char** full (`0.36856` strided tail).
  - Rounds `1..28` (`batch = 1`, `H = 8`, mixed procedural subjects + code): prose loss degraded to **`0.38958` nats/char** (`0.39693` tail) due to domain shift and `batch = 1` gradient variance.
  - Rounds `29..39` (code excluded from mix): prose loss recovered partially to **`0.37641` nats/char** (`0.38363` tail), still `+0.01378` nats/char worse than the `202M` parent. Out-of-distribution subject accuracy moved trivially (`56.67%` → `56.76%`; `preschool` `33.33%` → `36.11%`). At `638,976` tokens (`< 0.3` tokens per parameter), `Biggest-Lily` is severely under-trained relative to its parameter count.
- **Causal Knockout Ablation of High-Norm Channel Pairs (Plate 16, right)**:
  - Zeroing residual dimensions `(152, 1048)` at every layer yields `KL(p_clean ‖ p_ablated) = 0.002498` nats (`3.81%` top-1 flips); zeroing `(584, 1480)` yields `0.002019` nats (`4.29%` top-1 flips).
  - Across `24` randomly sampled twin pairs `(c, c + 896)`, the null distribution is **`0.002471 ± 0.001956` nats** (`min = 0.001442`, `max = 0.011378`, mean top-1 flip rate `3.25%`). Pair `(152, 1048)` sits at `z = +0.014σ` (`79.2`nd percentile)—indistinguishable from a typical channel pair.

---

## 3.5 Counterfactual Proof of the `4 × 8` Attention Diagonal Streaking (`act0.attn`)

When viewing live attention activations (`act0.attn`, shape `[32, 64, 64]`), `kindera_server.py` reshapes the `32` heads into a **`4 rows × 8 columns`** grid (`arr.reshape(4, 8, 64, 64).transpose(0, 2, 1, 3).reshape(256, 512)`), producing `32` lower-triangular tiles against a uniform sky-blue background with sharp gold diagonal streaks and dark diffuse wedges.

Every visual element in that mosaic is explained—and separated into two distinct diagonal mechanisms—by three exact tests:

1. **Why every tile has a flat sky-blue upper-right triangle (`j > i`)**:
   - Causal masking sets $P_{h,i,j} = 0$ for all future keys $j > i$. Because each row $i \in 0..63$ sums to $1$, the mean of *any* `[32, 64, 64]` attention probability tensor is identically $\mu = 1/64 = 0.015625$ ($\sigma = 0.08610$ in `act0.attn`). Centering the diverging Cyan–Black–Amber colormap at $WL = \mu = +0.015625$ places `0.0` at $-0.1815\sigma$ on the negative **cyan/sky-blue** side, uniform diffuse attention ($P \approx 1/64$) at **black**, and concentrated attention ($P \gg 1/64$) in **gold**.
2. **Why Rows `2–3` repeat Rows `0–1`**:
   - Row `0` (`H0..H7`) and Row `1` (`H8..H15`) are the `16` primary heads; Row `2` (`H16..H23`) and Row `3` (`H24..H31`) are their Twin-Cloned partners directly two rows below. In `L0`, primary and twin attention maps correlate at **`r = 1.0000`** (`cos(ΔWq_A, ΔWq_B) = 0.9889`).
3. **Two opposite algebraic mechanisms generate the gold diagonals (Counterfactual Decomposition, Plate 17)**:
   - Although `12` of the `16` primary heads in `act0.attn` look like similar gold diagonal streaks in a normal forward pass ($h_0 = E_{x} + P$, **Panel 1**), running two counterfactual passes—**Positional-Only** ($E = 0, h_0 = P$, **Panel 2**) vs. **Content-Only** ($P = 0$ on `64` *distinct* non-repeating tokens $x_0 \neq \dots \neq x_{63}$, **Panel 3**)—splits them cleanly into three disjoint head classes:
     - **Positional Previous-Token Shift Heads (`H0, H3, H8, H11` and twins `H16, H19, H24, H27` in Cols 0 & 3)**: Put `46.2%–62.0%` mass on the **first sub-diagonal $j = i - 1$** (shifted 1 pixel below/left of the corner) on real text. Setting **$E = 0$ (Panel 2)** sharpens their $j = i - 1$ sub-diagonal to **`91.6%–97.5%`** even with zero words in the input, whereas setting **$P = 0$ (Panel 3)** destroys their diagonal completely (`lag-1` collapses to `4.2%–8.3%`; $\frac{1}{\sqrt{d_k}}\operatorname{Tr}(W_q^\top W_k) = 0.16–0.63$). Their streak is a pure positional shift operator $P_i W_q^\top W_k P_{i-1}^\top$.
     - **Content Self-Affinity Diagonal Heads (`H2, H4, H5, H7, H10, H12, H13, H15` and twins in Cols 2, 4, 5, 7)**: Put `48.5%–76.5%` mass on the **main diagonal $j = i$**. Setting **$P = 0$ on 64 distinct tokens (Panel 3)** sharpens their $j = i$ main diagonal to **`88.3%–99.88%`** (`99.85%` in `H2`, `99.88%` in `H10`), whereas setting **$E = 0$ (Panel 2)** breaks Col 2 (`H2, H10`) into blocky positional patches (`lag-0` drops to `10.8%–13.0%`). Algebraically, these heads have large positive bilinear trace $\frac{1}{\sqrt{d_k}}\operatorname{Tr}(W_q^{(h)\top} W_k^{(h)}) = +1.03\text{ to }+2.03$ (`13×` `H8`), so every token embedding $e_x$ aligns strongly with itself ($e_x^\top W_q^\top W_k e_x \gg e_x^\top W_q^\top W_k e_y$ for $x \neq y$, also lighting up off-diagonal dots whenever the same token repeats earlier in the window).
     - **Broad Context-Wedge Heads (`H1, H6, H14` and twins `H17, H22, H30` in Cols 1 & 6)**: Small bilinear trace (`0.12–0.59`) and high normalized row entropy (`0.58–0.87`), spreading probability near `1/64` across the causal prefix (rendering as dark black/blue lower triangles with vertical stripes on shared anchor tokens).

![Plate 17: Three-panel counterfactual decomposition of act0.attn proving Positional Shift (j=i-1) vs Content Self-Affinity (j=i) diagonals](images/17_attention_mosaic_counterfactual_proof.png)

---

## 4. Complete 24-Layer Norm, Genealogy & Step-0 Movement Table

All norms below are exact `float64` Frobenius norms over the full `3D`/`2D` tensors (`[32, 1792, 56]` for `attn.Wo`, `[1792, 7168]` for `ffn.W2`, `[32, 56, 1792]` for `attn.Wq`) comparing Step 0 (`biggest_lily_943m_init.npz`) against DiLoCo Round 39 (`round_000039/shared_weights.npz`):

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

*(Note: In the live `/weights` viewer UI table captured in Plates 03–13, full-matrix mosaic previews report norms over `2×2` or `3×3` strided preview slices—hence ~`1/2` or ~`1/3` of the exact unstrided Frobenius norms tabulated above.)*

---

## 5. Reference Viewer Plates (`results/images/01`–`14`)

### Plate 01 · Live `Stag Hunt` Turn, Activation Strip & Behavioral Failure Mode
![Plate 01: Live Stag Hunt turn and 4-panel activation strip](images/01_arena_stag_hunt_plasticity.png)
- Shows both the live 4-panel telemetry (`Activations [24×32]`, `Attn [24×32]` with `ReLU 20.0%` active units, `ffn23.W2`, `Update ΔW`) and the current behavioral limitations: during free-form BPE decoding on Turn 2, Lily outputs cross-game prompt bleed (`"Repeat me: the exact answer is my exact word..."`, `-12 pts · ×0.52`) with `'\n' 98.0%` as top next-token logit, while the `74.0% win rate` and `1000000.0 pts (×10000.00)` banner above came from template-scored `⚡ Zip` hitting the `10⁶` multiplicative point cap.

### Plate 02 · Split-Screen Avatar & Embedded Weight Viewer (`attn0.Wq`)
![Plate 02: Split-screen VRM avatar and embedded weight viewer](images/02_ct_split_vrm_avatar.png)
- `50/50` split view of the VRM avatar and `/weights?embed=1` inspecting `attn0.Wq` (`±1σ` window).

### Plate 03 · `posenc0.P [2048 × 1792]` — Splicing Seams Sanity Check
![Plate 03: Positional table posenc0.P showing r=1024 and c=896 construction seams](images/03_ct_posenc_2048_quadrant_seams.png)
- Pipeline construction check: row `1024` marks where `L = 1024` learned positional embeddings were extended to `2048`, and column `896` marks where `[P_s, P_s]` was concatenated across twin width halves.

### Plate 04 · `embed0.Em [4096 × 1792]` — BPE Token Embeddings
![Plate 04: BPE token embeddings embed0.Em](images/04_ct_embed0_bpe_4096x1792.png)
- `4,096` BPE token embeddings (`σ = 0.0448`). Rows `0..255` at top are single-byte base tokens; the right half (`896..1791`) mirrors the left half (`0..895`) from Step-0 duplication plus subsequent gradient drift.

### Plate 05 · `attn0.Wq` (`L0`, 32-Head Strided Mosaic)
![Plate 05: L0 attn0.Wq mosaic](images/05_ct_L0_attn0_wq_32head_mosaic.png)
- Rung-1 base layer `L0` (`σ = 0.01232`).

### Plate 06 · `attn5.Wo` (`L5` Zero-Init Block under `±0.15σ` Window)
![Plate 06: L5 attn5.Wo under tight 0.15 sigma window](images/06_ct_L5_hyperclone_attn5_wo_micro.png)
- Rung-4 zero-init block `L5` (`σ = 0.00011`, `~1%` of base-layer scale). Because the `±0.15σ` window (`WW = 3.25 × 10⁻⁵`) clips `~88%` of a Gaussian distribution to the colormap endpoints, the speckled red/green field largely reflects clipped small-scale weights rather than discrete macro-circuits.

### Plate 07 · `attn12.Wq` (`L12`, 32-Head Strided Mosaic)
![Plate 07: L12 attn12.Wq mosaic](images/07_ct_L12_attn12_wq_32head_mosaic.png)
- Rung-1 base layer `L12` (`σ = 0.01388`).

### Plates 08 & 09 · `attn12.Wq` Single Heads `H0` vs. `H16` (`1:1` `[56 × 1792]`)
![Plate 08: L12 Head H0](images/08_ct_L12_twin_head_H0_1to1.png)
![Plate 09: L12 Head H16](images/09_ct_L12_twin_head_H16_1to1.png)
- Single-head `1:1` slices of Twin pair `H0` (`‖W‖_F = 4.2870`) and `H16` (`‖W‖_F = 4.2862`). Note that visible voxel-level differences between `H0` and `H16` in a single snapshot are dominated by the Step-0 $D_a \neq D_b$ initialization (`perturb_scale = 0.006`); as shown in Section 4 (`L12` `cos(ΔWq_A, ΔWq_B) = 0.9824`), their actual learned updates since Step 0 remain `98.2%` aligned.

### Plate 10 · `attn23.Wo` (`L23` Zero-Init Block, Grayscale `±0.15σ`)
![Plate 10: L23 attn23.Wo grayscale](images/10_ct_L23_hyperclone_attn23_wo_grayscale.png)
- Rung-4 zero-init block `L23` (`σ = 0.00020`, `‖Wo‖_F = 0.3767` unstrided).

### Plate 11 · `ffn23.W2 [1792 × 7168]` — Twin Concatenation Seams
![Plate 11: ffn23.W2 showing r=896 and c=3584 seams](images/11_ct_ffn23_w2_twin_seams_plasticity.png)
- Final FFN projection (`σ = 0.00023`), showing the expected `r = 896` (`1792 / 2`) and `c = 3584` (`7168 / 2`) Twin-FFN block boundaries.

### Plate 12 · `out0.Wo [4096 × 1792]` — Vocabulary Readout Weights
![Plate 12: out0.Wo readout matrix](images/12_ct_out0_wo_bpe_readout_streaks.png)
- Full BPE readout matrix (`σ = 0.02259`), showing the byte-token band at rows `0..255` and duplicated twin columns (`0..895` and `896..1791`).

### Plate 13 · `out0.Wo (ΔW)` — Outer-Product REINFORCE Update Check
![Plate 13: out0.Wo live Delta W outer-product lines](images/13_ct_out0_wo_delta_rank1_plaid.png)
- Live session `ΔW` (`σ = 1.82 × 10⁻⁵`), confirming that online REINFORCE updates touch sparse vocabulary rows (`'\n'` and recently spoken game tokens) as rank-1 outer products.

### Plate 14 · `2,048`-Token KV-Cache Context Inspector
![Plate 14: Context tab showing 1892/2048 active BPE tokens](images/14_context_2048_kv_cache_inspector.png)
- Live `Context` view verifying sliding `2,048`-token (`1,892` active) BPE prompt assembly and editable system prompt injection.
