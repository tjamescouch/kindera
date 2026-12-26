# Study 04 — Top-K Sparse Autoencoder Feature Unmixing vs. ReLU FFN Column Steering (`84.29M`)

- **Checkpoint**: [`tjamescouch/kindera-lily-84m`](https://huggingface.co/tjamescouch/kindera-lily-84m) (`golden_lily_84m_v1.npz`, `84,288,768` parameters: `11L × 768d × 12H`, `d_ffn = 3072`, `V = 4096`, `L = 128`)
- **Selection Calculus Kernel**: [`../../web/sel/sae.sel`](../../web/sel/sae.sel) & [`../../web/sae-microscope.mjs`](../../web/sae-microscope.mjs)
- **Reproducer**: [`run_sae_unmixing_study.py`](run_sae_unmixing_study.py) (`python3 results/04-sae-feature-unmixing/run_sae_unmixing_study.py --target-layer 9`)
- **Recorded Receipt**: [`sae_unmixing_receipt.json`](sae_unmixing_receipt.json)

---

## 1. Research Question & Falsifiable Hypothesis

In [Study 01](../01-tensor-logit-steering/README.md), scaling top contrastive `ffn*.W2` columns (`out0.Wo` untouched) produced clean cross-concept dissociation between `ocean_sailor` and `garden_apple`, while `castle_dragon` remained polysemantically entangled with other concrete story nouns.

A standard mechanistic-interpretability hypothesis is that training an overcomplete **Top-K Sparse Autoencoder (Top-K SAE)** on residual-stream activations (`M = 4 × d_model = 3072`, `K = 24` active latents per token, unit-norm decoder atoms) will unmix polysemantic residual directions and yield cleaner weight-space steering via orthonormal subspace projection:

$$U_{\mathcal{S}} = \operatorname{orth}\!\big(W_{\text{dec}}[:, \mathcal{S}]\big), \qquad W_2 \leftarrow W_2 + g \, U_{\mathcal{S}}\!\left(U_{\mathcal{S}}^\top W_2\right)$$

To test this without cherry-picking, we evaluate **all three steering mechanisms** across the **complete 18-row (`3 methods × 3 concepts × {ablate, boost}`)** cross-concept matrix on unseen evaluation prompts, keeping `out0.Wo` untouched (`out0_wo_modified = false`), alongside `N = 32` matched random rank-`10` orthonormal subspace null draws per concept and held-out TinyStories token NLL (`2,281` disjoint tokens):

1. **`ffn_columns` (Static ReLU-Gated FFN Column Scaling)**: Scales the top `r = 10` contrastive `ffn{8,9,10}.W2` columns by `(1 + g)`.
2. **`topk_sae_subspace` (Static Ungated Weight-Space Subspace Projection)**: Projects `ffn{8,9,10}.W2` onto the orthonormalized `r = 10` Top-K SAE decoder subspace $U_{\mathcal{S}}$ at Layer 9.
3. **`gated_topk_sae_activation` (Runtime Encoder-Gated Top-K SAE Clamping)**: Evaluates the exact same `r = 10` SAE atoms at Layer 9 *with* the Top-K encoder gate active ($H \leftarrow H + g \, z_{\mathcal{S}} W_{\text{dec}}[\mathcal{S}]$), isolating whether losing selectivity comes from dictionary overfitting or from dropping the nonlinear encoder gate during static weight projection.

---

## 2. Headline Verdict (Negative Result on Static Small-Sample SAE Steering)

**The naive static-SAE-projection hypothesis is falsified at browser calibration scale (`7,312` tokens):**

| Steering Method | Weight-Only (Zero Runtime Hook)? | Preserves Nonlinear Input Gate? | Strictly Selective Cells (`own` sign + beats all off-targets) | Mean Selectivity Ratio (`\|own\| / max \|off\|`) | Mean Collateral Held-Out `\|ΔNLL\|` (`2,281` tokens) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ffn_columns`** (`ffn{8,9,10}.W2` columns) | **Yes** | **Yes (`ReLU(W1 x + b1)`)** | **`4 / 6`** | **`1.628×`** | **`0.00144` nats/tok** |
| **`gated_topk_sae_activation`** (runtime `L9` Top-K gate) | No | **Yes (`TopK(ReLU(W_enc x))`)** | **`2 / 6`** | **`0.704×`** | **`0.00120` nats/tok** |
| **`topk_sae_subspace`** (static `ffn{8,9,10}.W2` projection) | **Yes** | No (unconditional linear projection) | **`0 / 6`** | **`0.355×`** | **`0.00413` nats/tok** |

Two distinct mechanisms explain this `4/6 → 2/6 → 0/6` progression:

1. **Sample-complexity bottleneck of overcomplete dictionaries (`86.66%` train FVE vs. `51.67%` holdout FVE)**: A `4×` overcomplete dictionary at `d_model = 768` (`M = 3,072`) contains `4.72M` encoder+decoder parameters. Trained with Riemannian Adam on `7,312` TinyStories + dialogue tokens (`24.2s` on CPU, `0.55%` dead atoms), it explains **`86.66%`** of training residual variance (`R² = 0.8666`), but generalizes to **`51.67%`** of variance (`R² = 0.5167`) on `2,281` disjoint held-out TinyStories tokens. By contrast, `ffn{8,9,10}`'s native ReLU basis was trained across hundreds of millions of pretraining tokens.
2. **Dropping the nonlinear gate degrades static weight projection (`2/6 → 0/6`)**: When the *exact same* learned SAE features are steered with their runtime Top-K encoder gate active (`gated_topk_sae_activation`), `garden_apple` recovers clean two-sided dissociation (`1.30×` ablate, `1.95×` boost) and collateral `|ΔNLL|` drops `3.4×` (`0.00413 → 0.00120` nats/tok). Compiling those directions into static `W2` weights via linear projection $W_2 + g U_{\mathcal{S}} U_{\mathcal{S}}^\top W_2$ alters *every* FFN neuron writing along $U_{\mathcal{S}}$ unconditionally on all tokens—even when the SAE latent $z_k(x) = 0$ would not have fired—causing cross-concept interference (`0/6` selective; `5/6` cells indistinguishable from random rank-`10` subspace noise).

---

## 3. Complete `3 × 3` Cross-Concept Matrices (All 18 Interventions)

Every cell reports $\Delta \log \sum_{t \in \mathcal{T}_c} P(t \mid \text{unseen eval prompt})$ in nats (`baseline_holdout_nll = 1.76918` nats/tok). **Strict selectivity (`Pass`)** requires the expected causal sign on the steered concept *and* $|\Delta_{\text{own}}| > \max_{c' \neq c} |\Delta_{c'}|$.

### 3A. Basis-Aligned ReLU FFN Column Scaling (`ffn_columns`, `r = 10` cols/layer in `ffn{8,9,10}.W2`)

| Steered Concept | Action (`g`) | `‖ΔW‖_F` | Δ `castle_dragon` | Δ `ocean_sailor` | Δ `garden_apple` | Ratio vs. Max Off-Target | Strict Selective? | Held-Out `ΔNLL` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `castle_dragon` | Ablate (`-1.0`) | `5.710` | `-0.01581` | `-0.02870` | `-0.01013` | `0.551×` | Fail | `-0.00010` |
| `castle_dragon` | Boost (`+1.0`) | `5.710` | `+0.01766` | `+0.02997` | `+0.00920` | `0.589×` | Fail | `+0.00102` |
| `ocean_sailor` | Ablate (`-1.0`) | `5.847` | `-0.00489` | **`-0.02541`** | `-0.01535` | **`1.655×`** | **Pass** | `-0.00103` |
| `ocean_sailor` | Boost (`+1.0`) | `5.847` | `+0.00521` | **`+0.02706`** | `+0.01347` | **`2.009×`** | **Pass** | `+0.00183` |
| `garden_apple` | Ablate (`-1.0`) | `5.857` | `-0.00610` | `+0.00681` | **`-0.01798`** | **`2.640×`** | **Pass** | `+0.00315` |
| `garden_apple` | Boost (`+1.0`) | `5.857` | `+0.00615` | `-0.00706` | **`+0.01642`** | **`2.326×`** | **Pass** | `-0.00150` |

### 3B. Runtime Encoder-Gated Top-K SAE Steering (`gated_topk_sae_activation`, `r = 10` latents at `L9`)

| Steered Concept | Action (`g`) | Δ `castle_dragon` | Δ `ocean_sailor` | Δ `garden_apple` | Ratio vs. Max Off-Target | Strict Selective? | Held-Out `ΔNLL` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `castle_dragon` | Ablate (`-1.0`) | `+0.00885` | `-0.00009` | `-0.23206` | `0.038×` | Fail | `+0.00168` |
| `castle_dragon` | Boost (`+1.0`) | `+0.00003` | `-0.00153` | `+0.21496` | `0.000×` | Fail | `-0.00010` |
| `ocean_sailor` | Ablate (`-1.0`) | `+0.05674` | `-0.04441` | `-0.11145` | `0.398×` | Fail | `-0.00024` |
| `ocean_sailor` | Boost (`+1.0`) | `-0.03219` | `+0.06541` | `+0.12191` | `0.537×` | Fail | `+0.00229` |
| `garden_apple` | Ablate (`-1.0`) | `+0.00668` | `-0.02723` | **`-0.03537`** | **`1.299×`** | **Pass** | `+0.00051` |
| `garden_apple` | Boost (`+1.0`) | `+0.00549` | `+0.01508` | **`+0.02945`** | **`1.953×`** | **Pass** | `+0.00238` |

### 3C. Static Ungated Top-K SAE Weight-Space Projection (`topk_sae_subspace`, `r = 10` dirs in `ffn{8,9,10}.W2`)

| Steered Concept | Action (`g`) | `‖ΔW‖_F` | Δ `castle_dragon` | Δ `ocean_sailor` | Δ `garden_apple` | Ratio vs. Max Off-Target | Strict Selective? | Null `z` (`N = 32` Random Subspaces) | Held-Out `ΔNLL` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `castle_dragon` | Ablate (`-1.0`) | `12.885` | `-0.04806` | `-0.12218` | `-0.22766` | `0.211×` | Fail | `-1.24σ` | `+0.00079` |
| `castle_dragon` | Boost (`+1.0`) | `12.885` | `+0.10746` | `+0.11140` | `+0.27585` | `0.390×` | Fail | `+2.55σ` | `+0.00667` |
| `ocean_sailor` | Ablate (`-1.0`) | `12.868` | `-0.33258` | `-0.10244` | `-0.17257` | `0.308×` | Fail | `-1.66σ` | `+0.00101` |
| `ocean_sailor` | Boost (`+1.0`) | `12.868` | `+0.35139` | `+0.05796` | `+0.13410` | `0.165×` | Fail | `+0.82σ` | `+0.00740` |
| `garden_apple` | Ablate (`-1.0`) | `12.893` | `-0.06759` | `-0.03651` | `-0.03262` | `0.483×` | Fail | `-0.60σ` | `+0.00482` |
| `garden_apple` | Boost (`+1.0`) | `12.893` | `+0.08180` | `+0.03235` | `-0.04692` | `0.574×` | Fail | `-1.17σ` | `+0.00412` |

---

## 4. Practical Guidance for the In-Browser Weight Scanner

The Weight Scanner exposes **`Basis: [FFN Neurons] [Top-K SAE]`** in the Concept Activation Probe:

- **Use `FFN Neurons` (default) for causal weight surgery**: Because native FFN columns were learned over the full pretraining corpus and keep their upstream `ReLU` input gating intact, `FFN Neurons` delivers `4.6×` higher cross-concept selectivity (`1.63×` vs. `0.36×`) and `2.9×` lower collateral NLL drift than static SAE weight projection.
- **Use `Top-K SAE` for exploratory residual dictionary inspection**: Even on a small in-browser calibration buffer, Top-K dictionary atoms surface human-readable residual-stream clusters via `out0.Wo` Logit-Lens projection without assuming axis alignment, provided users keep in mind that a few thousand calibration tokens cannot substitute for large-corpus (`10M+` token) offline SAE training.
