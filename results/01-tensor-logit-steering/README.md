# Study 01 · Causal Logit Steering & Weight-Space Filtering (`84.29M` & `381.52M`)

[← Back to `results/` Index](../README.md)

This document reports controlled mechanistic interpretability experiments on trained **Kindera / BigBabyTalk** BPE transformers, measuring how direct manipulations of hidden feed-forward weight tensors (`ffn{b}.W2`) and readout projections (`out0.Wo`) alter downstream token logits, concept probabilities on unseen prompts, and held-out prose cross-entropy.

All experiments are evaluated across two checkpoints of the exact same Selection Calculus architecture (`net = embed(V, DM) >> posenc(L, DM) >> (block(DM, DK, NH, DH) ** NL) >> out(DM, V)`, `V = 4096` byte-level BPE):

1. **`Golden-Lily 84.29M`** ([`tjamescouch/kindera-lily-84m`](https://huggingface.co/tjamescouch/kindera-lily-84m)): `84,288,768` parameters (`NL = 11`, `DM = 768`, `NH = 12`, `DK = 64`, `DH = 3072`, `33,792` total FFN neurons, `L = 128`).
2. **`HyperClone-Lily 381.52M` (DiLoCo Round 80)**: `381,519,360` parameters (`NL = 13`, `DM = 1536`, `NH = 24`, `DK = 64`, `DH = 6144`, `79,872` total FFN neurons, `L = 512`), function-preservingly expanded from `Golden-Lily 84.29M` and trained via dual-island DiLoCo.

Every number in this report is reproducible from clean `numpy` forward passes with zero external dependencies:

- **Controlled Study Script**: [`run_tensor_logit_manipulation_study.py`](run_tensor_logit_manipulation_study.py) → [`tensor_logit_manipulation_receipt.json`](tensor_logit_manipulation_receipt.json)
- **Browser Engine Behavioral Receipt**: [`test_mind_tools_hypotheses.mjs`](test_mind_tools_hypotheses.mjs) → [`mind_tools_hypothesis_receipt.json`](mind_tools_hypothesis_receipt.json)
- **943M Scaling Genealogy & Counterfactual Attention Audit**: [`../03-scaling-genealogy-943m/README.md`](../03-scaling-genealogy-943m/README.md) ([`../03-scaling-genealogy-943m/audit_checkpoint.py`](../03-scaling-genealogy-943m/audit_checkpoint.py))

```bash
python3 results/01-tensor-logit-steering/run_tensor_logit_manipulation_study.py
node results/01-tensor-logit-steering/test_mind_tools_hypotheses.mjs
```

---

## 1. Summary of Findings

1. **Contrastive thresholding (`z ≥ 2.5σ`) isolates `2.8%–3.2%` of FFN neurons per concept, and modifying `≤ 1.04%` of FFN write columns (`ffn{b}.W2[:, i]`) — with `out0.Wo` completely untouched — causally steers target concept logits on unseen prompts (`z = +3.83σ` boost, `z = −2.61σ` zero-ablation vs. matched random-neuron controls on `381.52M`).**
   - To rule out trivial direct-readout effects, we decompose every intervention into **(a) Pure Hidden-Circuit FFN Steering** (`ffn{b}.W2[:, i]` only; `out0.Wo` untouched), **(b) Direct Readout Steering** (`out0.Wo` only; `ffn*.W2` untouched), **(c) Joint Steering**, and **(d) Matched Random-Neuron Null Controls** (identical per-layer column counts and multipliers applied to randomly sampled FFN indices).
   - On unseen evaluation prompts (distinct from the probe sentence), **hidden FFN write columns account for `100%` of the generalized concept shift on `84.29M` (`+0.0751` nats pure FFN vs. `−0.0028` nats `out0.Wo`-only) and `75.9%` on `381.52M` (`+0.0873` of `+0.1151` nats)**.
2. **Cross-concept `3 × 3` interventions reveal clean `5×–7×` double dissociation for concrete object circuits (`garden_apple`), alongside an important baseline-selection caveat for broad narrative prompts (`castle_dragon`).**
   - On `HyperClone-Lily 381.52M`, zero-ablating or boosting ONLY the `0.52%` `garden_apple` FFN columns shifts `apple/garden/tree/fruit/red` log-probabilities on unseen prompts by **`−0.2093` / `+0.1813` nats**, while moving `castle_dragon` by **`−0.0287` / `+0.0043` nats** and `ocean_sailor` by **`−0.0413` / `−0.0110` nats**.
   - Conversely, probing an adventure sentence (`castle_dragon`) against a dry declarative baseline (`"The thing was there today."`) recruits both domain-specific castle/dragon neurons and shared **narrative-genre neurons** that also modulate `ocean_sailor`. Contrastive probing therefore requires **genre-matched baselines** whenever one wants to separate narrow lexical concepts from broader discourse register.
3. **Norm-preserving weight filtering uncovers a `~72%` heavy-tail pruning optimum (`ΔNLL = −0.028` on `84.29M`, `−0.052` on `381.52M`), an `88%` percolation cliff (`+0.318` / `+0.430` nats/tok), and an asymmetry between spatial sharpening (`−0.065` nats/tok) and Gaussian blurring (`+0.022` to `+0.047` nats/tok).**
   - Zeroing sub-`1.07σ` entries (`~72%` of all `ffn*.W2` weights) while rescaling Frobenius norm `‖W‖_F` onto the surviving `28%` heavy tail **reduces** held-out prose cross-entropy on both models, while grammar survives and brittle multi-step arithmetic degrades first. Crossing `88.2%` sparsity (`|W| < 1.56σ`) triggers abrupt representation collapse.
   - 2D Gaussian blur across `ffn*.W2` consistently worsens held-out cross-entropy because adjacent FFN neuron indices are not topographically ordered; blurring mixes unrelated feature directions. Conversely, Unsharp Masking (`W + γ(W − G * W)` with `‖W‖_F` preserved) improves held-out cross-entropy — especially on `HyperClone-Lily 381.52M` (`−0.0652` nats/tok), where high-pass amplification counteracts residual channel correlation inherited from width expansion.

---

## 2. Mathematical Formulation of Tensor-to-Logit Interventions

In each Selection Calculus transformer block $b \in \{0, \dots, NL-1\}$, the feed-forward sublayer maps pre-normalized residual state $n_2(h_t^{(b)}) \in \mathbb{R}^{d_m}$ through `W1` (`[DH, DM]`), ReLU, and `W2` (`[DM, DH]`):

```math
a_t^{(b)} = \mathrm{ReLU}\!\left(W_1^{(b)}\, \mathrm{LN}(h_t^{(b)}) + b_1^{(b)}\right) \in \mathbb{R}_{\ge 0}^{d_{ff}}, \qquad h_t^{(b+1)} = h_t^{(b)} + \sum_{i=0}^{d_{ff}-1} a_{t,i}^{(b)}\, W_{2,:,i}^{(b)} + b_2^{(b)}
```

Final token logits over the `V = 4096` vocabulary are produced by the output unembedding matrix $W_{\text{out}} \in \mathbb{R}^{V \times d_m}$ (`out0.Wo`):

```math
\ell_T = W_{\text{out}}\, \mathrm{LN}\!\left(h_T^{(NL)}\right)
```

Because each FFN hidden unit $i$ contributes $a_{t,i}^{(b)} W_{2,:,i}^{(b)}$ additively into the residual stream, **column $i$ of `ffn{b}.W2` ($W_{2,:,i}^{(b)} \in \mathbb{R}^{d_m}$) is that neuron's exact downstream write vector**, and its direct unembedding projection (**Logit Lens**) onto vocabulary token $v$ is:

```math
s_{b,i}(v) = \left(W_{\text{out}} \frac{W_{2,:,i}^{(b)}}{\|W_{2,:,i}^{(b)}\|_2}\right)_{\!v}
```

### 2.1 Contrastive Concept Activation Probing (`POST /weights/concept_probe`)

Running a single prompt $x^{(c)}$ in isolation activates many universal structural neurons (dialogue punctuation, quotes, LayerNorm bias offsets, and stopword syntax). To isolate neurons driven by the concept content of $x^{(c)}$, we run a matched forward pass on a neutral baseline sentence $x^{(0)}$ (`"The thing was there today."`) in the identical BPE dialogue frame (`"..." said Sam.\n"`). Over the active concept token span $\mathcal{S}$, we pool peak and mean post-ReLU firing per neuron $i$ in layer $b$:

```math
\bar{a}_{b,i}(x) = 0.65 \max_{t \in \mathcal{S}} a_{t,i}^{(b)}(x) + 0.35 \frac{1}{|\mathcal{S}|}\sum_{t \in \mathcal{S}} a_{t,i}^{(b)}(x), \qquad \Delta a_{b,i} = \max\!\left(0,\; \bar{a}_{b,i}(x^{(c)}) - \bar{a}_{b,i}(x^{(0)})\right)
```

Standardizing across all $d_{ff}$ units in layer $b$ yields per-neuron z-scores $z_{b,i} = (\Delta a_{b,i} - \mu_b)/\sigma_b$. Neurons with $\Delta a_{b,i} > 0$ and $z_{b,i} \ge \tau$ (default $\tau = 2.5\sigma$, capped to the top $K = 32$ units per layer during surgical edits) form the extracted sparse concept circuit $\mathcal{C}_\tau$.

### 2.2 Surgical Column Scaling & Zero-Ablation (`POST /weights/concept_steer`)

Given gain $g \in [-1, +2]$, for each selected neuron $(b, i) \in \mathcal{C}_\tau$ with excess significance $e_{b,i} = \min\!\big(2.0,\, \frac{z_{b,i} - \tau}{\max(0.5, \tau)} + 0.40\big)$, we modify **only** column $i$ of `ffn{b}.W2`:

```math
W_{2,:,i}^{(b)} \;\leftarrow\; m(g, e_{b,i}) \cdot W_{2,:,i}^{(b)}, \qquad m(g, e) = \begin{cases} 0 & g \le -0.98 \;\text{(exact zero-ablation)} \\ \max(0,\, 1 + 0.75\, g\, e) & -0.98 < g < 0 \;\text{(dampening)} \\ 1 + 0.55\, g\, e & g \ge 0 \;\text{(amplification)} \end{cases}
```

All remaining $>98.9\%$ of columns in `ffn{b}.W2`, all attention weights (`Wq, Wk, Wv, Wo`), all `ffn{b}.W1` detector rows, and (in pure FFN-only mode) `out0.Wo` remain **bit-for-bit untouched**. When optional readout coupling is enabled in the interactive UI, `out0.Wo` rows aligned above $\min(\tau, 2.2)\sigma$ with the unit differential residual vector $u = (\hat{h}_T^{(c)} - \hat{h}_T^{(0)}) / \|\hat{h}_T^{(c)} - \hat{h}_T^{(0)}\|_2$ receive rank-1 update $\Delta W_{\text{out}, v} = 0.28\, g\, (W_{\text{out}, v} \cdot u)\, u^\top$.

---

## 3. Causal Decomposition vs. Random-Neuron Null Controls

A common pitfall in activation/weight steering is testing on the *same* prompt used to select neurons (or conflating `out0.Wo` unembedding edits with internal circuit steering). To avoid both confounds:

1. We probe `castle_dragon` on `"The friendly dragon breathed warm fire over the stone castle."` ($\tau = 2.5\sigma$).
   - On **`Golden-Lily 84.29M`**, `1,073` of `33,792` FFN neurons (`3.175%`) cross $z \ge 2.5\sigma$; the top-32 cap per layer selects **`352` neurons (`1.042%` of FFN)**.
   - On **`HyperClone-Lily 381.52M`**, `2,418` of `79,872` FFN neurons (`3.027%`) cross $z \ge 2.5\sigma$; the top-32 cap per layer selects **`416` neurons (`0.521%` of FFN)**.
2. We then evaluate log-probabilities of target domain tokens (`" dragon"`, `" castle"`, `" fire"`, `" king"`, `" knight"`) on **novel unseen prompts** (`"Tell me an exciting adventure story in the mountains."` and `"The brave traveler looked up at the high tower."` followed by `"Once upon a time, the"`), plus cross-entropy (`NLL`, nats/token) across four independent held-out passages.
3. For the **Random-Neuron Null Control**, we apply the exact same per-layer neuron counts and multipliers $m(g, e)$ to uniformly random FFN columns across $N = 16$ (`84.29M`) and $N = 12$ (`381.52M`) independent trials.

| Model | Intervention (`castle_dragon`, $\tau=2.5\sigma$) | Touched FFN Units | `‖ΔW‖_F` | Novel-Prompt Target $\Delta\log p$ (nats) | Random-Neuron Null $\Delta\log p$ ($\mu \pm \sigma$) | Null $z$-Score | Target Prob Sum (`Before → After`) | Held-Out Prose $\Delta\text{NLL}$ (nats/tok) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Golden-Lily 84.29M`** | **Pure `ffn*.W2` Boost (`g = +1.0`)** | `352 / 33,792` (`1.042%`) | `10.499` | **`+0.07506`** | `-0.00140 ± 0.03841` | **`+1.99σ`** | `1.288% → 1.479%` | `-0.01947` |
| `Golden-Lily 84.29M` | Pure `out0.Wo` Readout Only (`g = +1.0`) | `0` (`Wo` rows only) | `1.048` | `-0.00276` | — | — | `1.288% → 1.282%` | `0.00000` |
| `Golden-Lily 84.29M` | Joint `ffn*.W2 + out0.Wo` (`g = +1.0`) | `352` + `Wo` | `10.552` | `+0.07211` | — | — | `1.288% → 1.473%` | `-0.01947` |
| **`Golden-Lily 84.29M`** | **Pure `ffn*.W2` Zero-Ablate (`g = -1.0`)** | `352 / 33,792` (`1.042%`) | `18.106` | **`-0.09129`** (`Δlogit -0.227`) | `-0.04523 ± 0.06472` | `-0.71σ` | `1.288% → 1.055%` | `+0.03764` |
| **`HyperClone 381.52M`** | **Pure `ffn*.W2` Boost (`g = +1.0`)** | `416 / 79,872` (`0.521%`) | `9.251` | **`+0.08733`** | `+0.00305 ± 0.02201` | **`+3.83σ`** | `1.167% → 1.264%` | `-0.00739` |
| `HyperClone 381.52M` | Pure `out0.Wo` Readout Only (`g = +1.0`) | `0` (`Wo` rows only) | `0.273` | `+0.03025` | — | — | `1.167% → 1.215%` | `0.00000` |
| `HyperClone 381.52M` | Joint `ffn*.W2 + out0.Wo` (`g = +1.0`) | `416` + `Wo` | `9.255` | **`+0.11513`** | — | — | `1.167% → 1.313%` | `-0.00736` |
| **`HyperClone 381.52M`** | **Pure `ffn*.W2` Zero-Ablate (`g = -1.0`)** | `416 / 79,872` (`0.521%`) | `13.278` | **`-0.09138`** (`Δlogit -0.110`) | `+0.01839 ± 0.04200` | **`-2.61σ`** | `1.167% → 1.083%` | `+0.00915` |

### Key Mechanistic Takeaways from Table 1

- **Hidden FFN columns drive out-of-prompt generalization**: When evaluated on the *exact* probe prompt (`mind_tools_hypothesis_receipt.json`), joint steering produces massive `+1.66` logit boosts (`+6.70 → +8.36` on `castle` subwords) because $\hat{h}_T$ aligns directly with the probe residual vector $u$. On *novel unseen prompts* with a different continuation prefix (`"Once upon a time, the"`), the rank-1 `out0.Wo` update contributes zero shift on `84.29M` (`-0.0028` nats) and `26%` on `381.52M` (`+0.0303` nats), whereas **scaling just `0.52%–1.04%` of internal `ffn*.W2` columns carries the generalized semantic shift (`+0.0751` and `+0.0873` nats)** while leaving orthogonal deterministic math generation unchanged (`"What is two plus three?"` → `"That comes out to four!"` across baseline, boosted, and ablated runs).
- **Sharper circuit localization at `381.52M`**: On `HyperClone-Lily 381.52M`, random `0.521%` FFN perturbations have `1.7×` smaller variance ($\sigma_{\text{null}} = 0.0220$ vs. $0.0384$), pushing pure FFN concept amplification to **`+3.83σ`** and pure FFN zero-ablation to **`-2.61σ`** with negligible held-out prose degradation (`+0.00915` nats/tok).

---

## 4. Cross-Concept `3 × 3` Specificity & Superposition Analysis

To test whether thresholded FFN circuits are **concept-specific** or **polysemantic across domains**, we probed three distinct domains at $\tau = 2.5\sigma$ (`castle_dragon`, `ocean_sailor`, `garden_apple`) and measured **Pure FFN-Only (`out0.Wo` untouched)** novel-prompt $\Delta\log p$ across all $3 \times 3$ pairs (`tensor_logit_manipulation_receipt.json`):

| Checkpoint & Pure `ffn*.W2` Intervention | Eval: `castle_dragon` (`dragon, castle, fire, king, knight`) | Eval: `ocean_sailor` (`ship, ocean, sea, water, boat`) | Eval: `garden_apple` (`apple, garden, tree, fruit, red`) | Interpretation |
|---|---:|---:|---:|---|
| **`381.52M` · Zero-Ablate `garden_apple` (`0.52%` FFN)** | `-0.0287` | `-0.0413` | **`-0.2093`** | **`5.1×–7.3×` selective** target suppression |
| **`381.52M` · Boost `garden_apple` (`0.52%` FFN)** | `+0.0043` | `-0.0110` | **`+0.1813`** | **Clean selective boost** (off-targets $\approx 0$) |
| **`84.29M` · Boost `garden_apple` (`1.04%` FFN)** | `-0.0157` | `+0.0117` | **`+0.1088`** | **Clean selective boost** (`9.3×` over off-targets) |
| **`84.29M` · Zero-Ablate `ocean_sailor` (`1.04%` FFN)** | `-0.1497` | **`-0.2929`** | `-0.1137` | **`2.0×–2.6×` strongest on target**, partial narrative overlap |
| **`381.52M` · Zero-Ablate `castle_dragon` (`0.52%` FFN)** | `-0.0914` | `-0.2969` | `-0.1427` | **Co-recruits shared storybook-opening circuit** (see note) |
| **`381.52M` · Boost `castle_dragon` (`0.52%` FFN)** | `+0.0873` | `+0.1905` | `+0.1189` | Boosts concrete storybook nouns broadly vs. dry baseline |

**Why `garden_apple` dissociates cleanly while `castle_dragon` co-modulates `ocean_sailor`:**
Because the default baseline prompt (`"The thing was there today."`) is abstract and non-narrative, contrasting `"The friendly dragon breathed warm fire over the stone castle."` against it selects *both* castle/dragon feature neurons *and* high-firing **TinyStories fairy-tale / adventure-register neurons** in Layers `0–4`. When evaluated after the fairy-tale continuation prefix `"Once upon a time, the"`, boosting or ablating those shared adventure-register neurons moves high-frequency voyage nouns (`ship, sea, water`, baseline prob `6.00%`) alongside `dragon, castle` (baseline prob `1.17%`). By contrast, `garden_apple` (`apple, garden, tree, fruit, red`) relies on concrete food/plant FFN detectors that do not overlap with adventure/maritime register, producing sharp `5×–9×` diagonal selectivity.

---

## 5. Weight-Matrix Spatial Filters & Magnitude-Pruning Phase Transition

In the Weight Scanner (`avatar/weights.html` → `POST /weights/filter`), 2D image-processing operators can be applied directly across parameter matrices `[rows × cols]` with Frobenius norm rescaling (`‖W_filtered‖_F = ‖W_orig‖_F`) so logit temperature remains calibrated. Below is the controlled 14-filter sweep applied simultaneously across **all** `ffn{0..NL-1}.W2` matrices (`11` layers on `84.29M`; `13` layers on `381.52M`):

| Filter Operator (`all ffn*.W2`, `‖W‖_F` Preserved) | `84.29M` $\cos(W, W_0)$ | `84.29M` Near-Zero `%` | `84.29M` Held-Out NLL (`ΔNLL`) | `381.52M` $\cos(W, W_0)$ | `381.52M` Near-Zero `%` | `381.52M` Held-Out NLL (`ΔNLL`) |
|---|---:|---:|---:|---:|---:|---:|
| **Unmodified Checkpoint Baseline** | `1.0000` | `8.02%` | `3.31703` (`0.00000`) | `1.0000` | `8.11%` | `3.49969` (`0.00000`) |
| **Unsharp Mask Sharpen (`+0.25`)** | `0.9970` | `8.02%` | `3.30465` (**`-0.01238`**) | `0.9970` | `8.11%` | `3.46461` (**`-0.03508`**) |
| **Unsharp Mask Sharpen (`+0.45`)** | `0.9936` | `8.02%` | `3.30408` (**`-0.01296`**) | `0.9935` | `8.11%` | `3.44729` (**`-0.05240`**) |
| **Unsharp Mask Sharpen (`+0.85`)** | `0.9878` | `8.02%` | `3.30715` (`-0.00988`) | `0.9878` | `8.11%` | `3.43449` (**`-0.06520`**) |
| **Gaussian Blur Dull (`-0.25`)** | `0.9973` | `8.03%` | `3.33491` (`+0.01788`) | `0.9973` | `8.11%` | `3.51882` (`+0.01913`) |
| **Gaussian Blur Dull (`-0.50`)** | `0.9800` | `8.03%` | `3.36365` (**`+0.04661`**) | `0.9799` | `8.10%` | `3.52201` (`+0.02233`) |
| **Magnitude Prune `|W| < 0.59σ` (`str = 0.30`)** | `0.9756` | `44.39%` | `3.32221` (`+0.00518`) | `0.9754` | `44.76%` | `3.48093` (**`-0.01876`**) |
| **Magnitude Prune `|W| < 1.07σ` (`str = 0.55`)** | `0.8748` | **`71.84%`** | **`3.28942`** (**`-0.02761`**) | `0.8752` | **`72.11%`** | **`3.44778`** (**`-0.05191`**) |
| **Magnitude Prune `|W| < 1.56σ` (`str = 0.80`)** | `0.7002` | **`88.17%`** | `3.63538` (**`+0.31835`**) | `0.7033` | **`88.22%`** | `3.92975` (**`+0.43006`**) |
| **Contrast S-Curve (`+0.25`)** | `0.9923` | `3.52%` | `3.31926` (`+0.00223`) | `0.9921` | `3.55%` | `3.45921` (**`-0.04048`**) |
| **Contrast Dull (`-0.30`)** | `0.9842` | `17.29%` | `3.35301` (`+0.03598`) | `0.9837` | `17.53%` | `3.56908` (**`+0.06939`**) |
| **Posterize 8-Level Quantize (`str = 0.40`)** | `0.9946` | `13.40%` | `3.30235` (**`-0.01468`**) | `0.9947` | `13.55%` | `3.48255` (`-0.01714`) |
| **Posterize 5-Level Quantize (`str = 0.60`)** | `0.9728` | `20.39%` | `3.33655` (`+0.01952`) | `0.9729` | `20.60%` | `3.47679` (`-0.02290`) |
| **Sobel Edge Blend (`str = 0.50`)** | `0.9065` | `0.16%` | `3.29979` (`-0.01724`) | `0.9059` | `0.16%` | `3.45975` (`-0.03993`) |

### Mechanistic Interpretation of the Three Weight-Filtering Regimes

1. **The `~72%` Heavy-Tail Denoising Optimum vs. the `88%` Percolation Cliff**:
   Zeroing all `ffn*.W2` entries below `1.07σ` eliminates `~72%` of weights (`cos ≈ 0.875`), yet rescaling `‖W‖_F` onto the surviving `28%` outlier weights **lowers** held-out prose NLL by `0.0276` nats/tok on `84.29M` and `0.0519` nats/tok on `381.52M`. In free-form generation (`mind_tools_hypothesis_receipt.json`), `>56%` FFN pruning preserves grammatical storybook English (`"The red apple is very special. It was the brightest apple in the world..."`) while degrading exact arithmetic (`"four plus two equals 10."`), indicating that core syntactic transitions reside in large-magnitude heavy-tail synapses whereas arithmetic precision depends on mid-magnitude weights. Between `72%` and `88.2%` sparsity (`|W| < 1.56σ`), the network crosses a sharp percolation cliff where prose NLL jumps by `+0.32` to `+0.43` nats/tok and predictive entropy surges by `+1.17` to `+1.63` nats.
2. **Why Unsharp Masking Helps HyperCloned Models (`-0.0652` nats/tok) While Blurring Hurts (`+0.0466` nats/tok)**:
   Unlike natural images, transformer weight columns have no spatial smoothness prior—averaging neighboring matrix entries via Gaussian blur (`-0.25`, `-0.50`) blends unrelated neuron write vectors and degrades NLL at every tested strength. Conversely, subtracting a local 5-tap Gaussian mean (`Unsharp Mask +0.25 .. +0.85`) acts as a local contrast/decorrelation operator. Its `5×` larger NLL improvement on `HyperClone-Lily 381.52M` (`-0.0652` vs. `-0.0130` on `84.29M`) aligns with HyperClone's width-expansion geometry, where tiled twin channels retain residual low-frequency correlation that high-pass emphasis helps separate.
3. **Coarse Weight Quantization (`Posterize`)**:
   Blending `ffn*.W2` toward 8 discrete uniform levels (`str = 0.40`, `cos = 0.9947`) slightly improves prose NLL (`-0.0147` and `-0.0171` nats/tok), confirming high tolerance to low-bit FFN weight discretization when layer Frobenius norms are preserved.
