# Study 01 · Causal Logit Steering, Baseline-Matched Dissociation & Temperature-Controlled Weight Filtering (`84.29M` & `381.52M`)

[← Back to `results/` Index](../README.md)

This study tests how direct manipulations of hidden feed-forward write tensors (`ffn{b}.W2`) and readout projections (`out0.Wo`) affect concept probabilities on unseen prompts and held-out cross-entropy across two Selection Calculus BPE checkpoints (`V = 4096`):

1. **`Golden-Lily 84.29M`** ([`tjamescouch/kindera-lily-84m`](https://huggingface.co/tjamescouch/kindera-lily-84m)): `84,288,768` parameters (`NL = 11`, `DM = 768`, `NH = 12`, `DK = 64`, `DH = 3072`, `33,792` FFN neurons, `L = 128`).
2. **`HyperClone-Lily 381.52M` (DiLoCo Round 80)**: `381,519,360` parameters (`NL = 13`, `DM = 1536`, `NH = 24`, `DK = 64`, `DH = 6144`, `79,872` FFN neurons, `L = 512`).

- **Controlled Study Script**: [`run_tensor_logit_manipulation_study.py`](run_tensor_logit_manipulation_study.py) → [`tensor_logit_manipulation_receipt.json`](tensor_logit_manipulation_receipt.json)
- **Browser Engine Behavioral Receipt**: [`test_mind_tools_hypotheses.mjs`](test_mind_tools_hypotheses.mjs) → [`mind_tools_hypothesis_receipt.json`](mind_tools_hypothesis_receipt.json)

---

## 1. Summary of Findings (Including Negative Controls & Calibration Falsification)

1. **Hidden `ffn*.W2` columns drive out-of-prompt concept shifts relative to `out0.Wo` rank-1 edits, with modest absolute effect sizes (`~8%–15%` relative shift on `~1.2%` probability mass) that clear a random-neuron null cleanly on `381.52M` (`+3.83σ` / `-2.61σ`), while only marginal on `84.29M` (`+1.99σ` / `-0.71σ`).**
   - Scaling or zero-ablating `≤ 1.04%` of `ffn{b}.W2` columns (`out0.Wo` untouched) carries `100%` (`84.29M`) and `75.9%` (`381.52M`) of the unseen-prompt target log-probability shift on `castle_dragon`, showing that generalized steering propagates through internal FFN write vectors rather than the final unembedding tweak.
   - *(Note on earlier arithmetic control)*: The greedy check `"What is two plus three?" → "That comes out to four!"` in `mind_tools_hypothesis_receipt.json` is an invariance sanity check on an already-wrong baseline answer, not an accuracy benchmark.
2. **Publishing the full `12`-row `3 × 3` matrix for both models shows why baseline matching matters: against a dry baseline (`"The thing was there today."`), only `garden_apple` is selective (`3/12` rows); switching to a genre-matched narrative baseline yields a two-way double dissociation between `ocean_sailor` and `garden_apple`, while `castle_dragon` remains polysemantically entangled.**
   - Under the dry baseline, `ocean_sailor` on `381.52M` fails (`-0.0497` ablate vs `+0.0655` on `castle_dragon`; `-0.0165` wrong-sign boost), and `castle_dragon` moves `ocean_sailor` `~3×` more than its own targets on both models.
   - Under a genre-matched narrative baseline (`"Once upon a time, the traveler walked quietly down the village road."`), **`ocean_sailor` and `garden_apple` dissociate cleanly on both checkpoints** (e.g., on `84.29M`, ablating `ocean_sailor` shifts `ocean_sailor` by **`-0.3200`** vs `garden_apple` `-0.0194`, while ablating `garden_apple` shifts `garden_apple` by **`-0.1281`** vs `ocean_sailor` `-0.0495` and `castle_dragon` `+0.0213`). By contrast, `castle_dragon` still shifts all concrete story-noun groups together, showing the limits of raw basis-aligned ReLU neuron thresholding without sparse dictionary learning (SAEs).
3. **Temperature-matched & `4,000`-token locked-holdout controls falsify the apparent "72% pruning / Unsharp Masking NLL optimum": the negative `ΔNLL` on the original `173`-token hand-written passages was an overconfidence calibration effect.**
   - On the original `4` hand-written passages (`173` predicted tokens), baseline entropy (`2.03` nats) sat well below NLL (`3.32` nats). Plain logit temperature scaling (`T = 1.27`, zero weight changes) lowers NLL by **`-0.1579` nats/tok** on `84.29M`, and **every weight filter performs worse than plain temperature scaling matched to the same predictive entropy** (`+0.026` to `+0.203` nats/tok worse).
   - Evaluating on **`4,000` tokens (`40` windows) from the cryptographically locked TinyStories holdout (`hold.u16.bin`)** — where both models are well-calibrated (`base_nll = 1.5568` on `84.29M`, `1.5043` on `381.52M`; optimal plain `T = 1.02–1.04` changes NLL by `≤ 0.002` nats/tok) — confirms with `2,000`-sample paired-bootstrap 95% CIs that **every weight filter strictly increases NLL**:
     - What **does** survive on the `4,000`-token holdout: (a) a gradual degradation plateau through `~45%–72%` FFN sparsity (`+0.084` nats/tok on `84.29M`, `+0.139` on `381.52M`) before an abrupt `88.2%` collapse cliff, (b) `Contrast Dull (-0.30)` hurting `1.5×` more (`+0.131` nats/tok at `83%` nonzero weights) than zeroing `72%` of small weights (`+0.084`), confirming heavy-tail weight importance beyond entropy alone, and (c) on `HyperClone-Lily 381.52M`, `Unsharp (+0.45)` degrading NLL less than half as much as `Gaussian Blur (-0.50)` (`+0.0113` `[+0.0065, +0.0160]` vs `+0.0254` `[+0.0174, +0.0335]`), whereas on non-upscaled `84.29M` both cost `+0.015` nats/tok.

---

## 2. Causal Decomposition vs. Random-Neuron Null (`castle_dragon`, $\tau = 2.5\sigma$)

Evaluated on unseen generalization prompts distinct from the probe prompt (`N = 16` random-neuron null draws on `84.29M`, `N = 12` on `381.52M`, matching exact per-layer neuron counts and multipliers):

| Model | Intervention (`castle_dragon`, $\tau=2.5\sigma$) | Touched FFN Units | `‖ΔW‖_F` | Novel-Prompt Target $\Delta\log p$ (nats) | Random-Neuron Null $\Delta\log p$ ($\mu \pm \sigma$) | Null $z$-Score | Target Prob Sum (`Before → After`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Golden-Lily 84.29M`** | **Pure `ffn*.W2` Boost (`g = +1.0`)** | `352 / 33,792` (`1.042%`) | `10.499` | `+0.07506` | `-0.00140 ± 0.03841` | `+1.99σ` | `1.288% → 1.479%` |
| `Golden-Lily 84.29M` | Pure `out0.Wo` Readout Only (`g = +1.0`) | `0` (`Wo` rows only) | `1.048` | `-0.00276` | — | — | `1.288% → 1.282%` |
| `Golden-Lily 84.29M` | Joint `ffn*.W2 + out0.Wo` (`g = +1.0`) | `352` + `Wo` | `10.552` | `+0.07211` | — | — | `1.288% → 1.473%` |
| **`Golden-Lily 84.29M`** | **Pure `ffn*.W2` Zero-Ablate (`g = -1.0`)** | `352 / 33,792` (`1.042%`) | `18.106` | `-0.09129` | `-0.04523 ± 0.06472` | `-0.71σ` *(ns)* | `1.288% → 1.055%` |
| **`HyperClone 381.52M`** | **Pure `ffn*.W2` Boost (`g = +1.0`)** | `416 / 79,872` (`0.521%`) | `9.251` | **`+0.08733`** | `+0.00305 ± 0.02201` | **`+3.83σ`** | `1.167% → 1.264%` |
| `HyperClone 381.52M` | Pure `out0.Wo` Readout Only (`g = +1.0`) | `0` (`Wo` rows only) | `0.273` | `+0.03025` | — | — | `1.167% → 1.215%` |
| `HyperClone 381.52M` | Joint `ffn*.W2 + out0.Wo` (`g = +1.0`) | `416` + `Wo` | `9.255` | `+0.11513` | — | — | `1.167% → 1.313%` |
| **`HyperClone 381.52M`** | **Pure `ffn*.W2` Zero-Ablate (`g = -1.0`)** | `416 / 79,872` (`0.521%`) | `13.278` | **`-0.09138`** | `+0.01839 ± 0.04200` | **`-2.61σ`** | `1.167% → 1.083%` |

---

## 3. Complete `12`-Row Cross-Concept `3 × 3` Matrices (Both Models, Dry vs. Genre-Matched Baseline)

### 3A. Original Dry Baseline (`"The thing was there today."`) — All 12 Interventions

Only `garden_apple` (3 of 12 rows: `381.52M` ablate/boost and `84.29M` boost) is cleanly selective under an unmatched dry baseline; `ocean_sailor` fails on `381.52M`, and `castle_dragon` moves `ocean_sailor` `~3×` more than itself:

| Model & Pure `ffn*.W2` Intervention (Dry Baseline) | Eval: `castle_dragon` | Eval: `ocean_sailor` | Eval: `garden_apple` | Outcome |
|---|---:|---:|---:|---|
| `84.29M` · Zero-Ablate `castle_dragon` | `-0.0913` | `-0.2932` | `-0.2645` | Non-selective (hits all 3) |
| `84.29M` · Boost `castle_dragon` | `+0.0751` | `+0.2254` | `+0.1515` | Non-selective (hits all 3) |
| `84.29M` · Zero-Ablate `ocean_sailor` | `-0.1497` | **`-0.2929`** | `-0.1137` | Partial (`2.0×–2.6×` on target) |
| `84.29M` · Boost `ocean_sailor` | `+0.1077` | `+0.1346` | `+0.0918` | Weak selectivity (`1.2×–1.5×`) |
| `84.29M` · Zero-Ablate `garden_apple` | `-0.0039` | `-0.1795` | `-0.1960` | Spares `castle`, co-hits `ocean` |
| **`84.29M` · Boost `garden_apple`** | `-0.0157` | `+0.0117` | **`+0.1088`** | **Selective (`9.3×` over off-targets)** |
| `381.52M` · Zero-Ablate `castle_dragon` | `-0.0914` | `-0.2969` | `-0.1427` | Non-selective (`3.2×` larger on `ocean`) |
| `381.52M` · Boost `castle_dragon` | `+0.0873` | `+0.1905` | `+0.1189` | Non-selective (`2.2×` larger on `ocean`) |
| `381.52M` · Zero-Ablate `ocean_sailor` | `+0.0655` | `-0.0497` | `-0.0875` | Fails (hits `garden` harder) |
| `381.52M` · Boost `ocean_sailor` | `-0.0288` | `-0.0165` | `+0.0652` | Fails (wrong sign on target) |
| **`381.52M` · Zero-Ablate `garden_apple`** | `-0.0287` | `-0.0413` | **`-0.2093`** | **Selective (`5.1×–7.3×`)** |
| **`381.52M` · Boost `garden_apple`** | `+0.0043` | `-0.0110` | **`+0.1813`** | **Selective (off-targets $\approx 0$)** |

### 3B. Genre-Matched Narrative Baseline (`"Once upon a time, the traveler walked quietly down the village road."`)

Matching the narrative register of the baseline rescues a genuine **two-way double dissociation between `ocean_sailor` and `garden_apple`** on both checkpoints, while `castle_dragon` remains non-selective:

| Model & Pure `ffn*.W2` Intervention (Genre-Matched Baseline) | Eval: `castle_dragon` | Eval: `ocean_sailor` | Eval: `garden_apple` | Outcome |
|---|---:|---:|---:|---|
| `84.29M` · Zero-Ablate `castle_dragon` | `-0.1029` | `-0.1609` | `-0.1808` | Still polysemantic across story nouns |
| `84.29M` · Boost `castle_dragon` | `+0.0754` | `+0.1572` | `+0.1470` | Still polysemantic across story nouns |
| **`84.29M` · Zero-Ablate `ocean_sailor`** | `-0.1368` | **`-0.3200`** | **`-0.0194`** | **`16.5×` selective over `garden_apple`** |
| **`84.29M` · Boost `ocean_sailor`** | `+0.0969` | **`+0.1761`** | `+0.1004` | **`1.8×` strongest on `ocean_sailor`** |
| **`84.29M` · Zero-Ablate `garden_apple`** | `+0.0213` | **`-0.0495`** | **`-0.1281`** | **`2.6×` selective over `ocean`, spares `castle`** |
| **`84.29M` · Boost `garden_apple`** | `-0.0051` | `-0.0289` | **`+0.0860`** | **Selective boost (off-targets $\le 0$)** |
| `381.52M` · Zero-Ablate `castle_dragon` | `-0.0837` | `-0.1729` | `-0.1688` | Still polysemantic across story nouns |
| `381.52M` · Boost `castle_dragon` | `+0.0704` | `+0.1317` | `+0.1402` | Still polysemantic across story nouns |
| **`381.52M` · Zero-Ablate `ocean_sailor`** | `-0.0405` | **`-0.2494`** | `-0.1214` | **`6.2×` over `castle`, `2.1×` over `garden`** |
| `381.52M` · Boost `ocean_sailor` | `+0.0468` | `+0.0730` | `+0.1200` | Positive (+0.073 vs -0.017 dry), overlaps `garden` |
| **`381.52M` · Zero-Ablate `garden_apple`** | `-0.0509` | **`-0.0093`** | **`-0.0816`** | **`8.8×` selective over `ocean_sailor`** |
| **`381.52M` · Boost `garden_apple`** | `+0.0347` | `-0.0490` | **`+0.1300`** | **Selective boost (`3.7×` over `castle`, `-0.049` `ocean`)** |

---

## 4. Weight-Filter Sweep vs. Entropy-Matched Temperature Scaling (`4,000` Locked Holdout Tokens)

To separate genuine weight-space effects from logit-temperature calibration, we compare every filter on **`40` non-overlapping windows (`4,000` predicted tokens)** of the cryptographically locked TinyStories holdout (`hold.u16.bin`, SHA-256 `63bb2270…`) against **unmodified weights temperature-scaled (`logits / T`) to the exact same predictive entropy**, with `2,000`-resample paired-bootstrap 95% confidence intervals:

| Filter (`all ffn*.W2`, `‖W‖_F` Preserved) | `84.29M` `ΔNLL` vs Base (`95% CI`) | `84.29M` Filter − Matched-`T` `NLL` | `381.52M` `ΔNLL` vs Base (`95% CI`) | `381.52M` Filter − Matched-`T` `NLL` |
|---|---:|---:|---:|---:|
| **Baseline (`4,000` locked holdout tokens)** | `1.55682` (`H = 1.448` nats) | `T_opt = 1.04` (`-0.00214`) | `1.50428` (`H = 1.442` nats) | `T_opt = 1.02` (`-0.00071`) |
| **Unsharp Mask (`+0.45`, `cos = 0.9935`)** | `+0.01516` (`[+0.0104, +0.0199]`) | `+0.01646` | **`+0.01131`** (`[+0.0065, +0.0160]`) | **`+0.01196`** |
| **Unsharp Mask (`+0.85`, `cos = 0.9878`)** | `+0.02623` (`[+0.0195, +0.0329]`) | `+0.02805` | `+0.02257` (`[+0.0160, +0.0289]`) | `+0.02328` |
| **Gaussian Blur (`-0.50`, `cos = 0.9799`)** | `+0.01553` (`[+0.0074, +0.0242]`) | `+0.01580` | **`+0.02542`** (`[+0.0174, +0.0335]`) | **`+0.02575`** |
| **Sobel Edge Blend (`+0.50`, `cos = 0.906`)** | `+0.04647` (`[+0.0352, +0.0587]`) | `+0.04856` | `+0.04130` (`[+0.0294, +0.0544]`) | `+0.04178` |
| **Magnitude Prune `72%` (`|W| < 1.07σ`)** | **`+0.08416`** (`[+0.0682, +0.1004]`) | **`+0.08607`** (`T=1.053`) | **`+0.13881`** (`[+0.1165, +0.1616]`) | **`+0.13290`** (`T=1.097`) |
| **Contrast Dull (`-0.30`, `17%` near-zero)** | **`+0.13065`** (`[+0.1122, +0.1494]`) | **`+0.131+`** (`T=1.10`) | **`+0.13798`** (`[+0.1193, +0.1584]`) | **`+0.13177`** (`T=1.099`) |

**Key Conclusions from the `4,000`-Token Temperature-Controlled Audit:**
1. **No post-hoc 2D filter improves calibrated in-distribution NLL**: On the small `173`-token hand-written set (`base_nll = 3.317`, `H = 2.028`), filters that raised entropy (`Prune 72%`, `Unsharp`, `Sobel`) lowered NLL solely because the model was overconfident on off-distribution phrasing (`plain T = 1.27` gave `-0.158` nats/tok and beat every filter at matched entropy). On `4,000` locked holdout tokens, every filter has a strictly positive `ΔNLL`.
2. **Heavy-tail resilience is real**: Zeroing `72%` of all `ffn*.W2` weights (`|W| < 1.07σ`) costs `+0.084` nats/tok on `84.29M` — **less damage than `Contrast Dull (-0.30)` (`+0.131` nats/tok)**, which leaves `83%` of weights nonzero while compressing outlier magnitudes toward the bulk, and far ahead of the `88.2%` sparsity cliff (`+0.32` to `+0.43` nats/tok).
3. **HyperClone sharpening vs. blurring asymmetry**: On `HyperClone-Lily 381.52M`, `Unsharp (+0.45)` costs less than half the NLL of `Gaussian Blur (-0.50)` (`+0.0113` vs `+0.0254`, non-overlapping CIs), whereas on non-upscaled `84.29M` both cost `+0.015` nats/tok.
