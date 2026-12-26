# Kindera Mechanistic Interpretability & Engine Benchmarks (`results/`)

This directory organizes Kindera's empirical mechanistic interpretability studies, reproducible audit scripts, and recorded quantitative JSON receipts into three self-contained sub-studies:

| Study Directory | Scope & Checkpoints Evaluated | Reproducer Script | Recorded Receipt |
| :--- | :--- | :--- | :--- |
| **[`01-tensor-logit-steering/`](01-tensor-logit-steering/README.md)** | **Causal Tensor-to-Logit Steering, Cross-Concept Double Dissociation & Weight-Space Filtering** across `Golden-Lily 84.29M` and `HyperClone-Lily 381.52M` (Round 80) | [`run_tensor_logit_manipulation_study.py`](01-tensor-logit-steering/run_tensor_logit_manipulation_study.py), [`test_mind_tools_hypotheses.mjs`](01-tensor-logit-steering/test_mind_tools_hypotheses.mjs) | [`tensor_logit_manipulation_receipt.json`](01-tensor-logit-steering/tensor_logit_manipulation_receipt.json), [`mind_tools_hypothesis_receipt.json`](01-tensor-logit-steering/mind_tools_hypothesis_receipt.json) |
| **[`02-webgpu-engine-benchmarks/`](02-webgpu-engine-benchmarks/README.md)** | **In-Browser Engine Timings, `.sel → WGSL` Kernel Inventory, Web Worker `.npz` Streaming & Evicted-Context Sleep Distillation** | [`benchmark_web_engine.mjs`](02-webgpu-engine-benchmarks/benchmark_web_engine.mjs) | [`web_engine_receipt.json`](02-webgpu-engine-benchmarks/web_engine_receipt.json) |
| **[`03-scaling-genealogy-943m/`](03-scaling-genealogy-943m/README.md)** | **Multi-Rung HyperClone Twin Symmetry-Breaking Genealogy & Counterfactual Attention Mosaic Audit** (`23M → 104M → 202M → 943M`, Plates `01`–`18`) | [`audit_checkpoint.py`](03-scaling-genealogy-943m/audit_checkpoint.py) | [`audit_receipt_943m_round40.json`](03-scaling-genealogy-943m/audit_receipt_943m_round40.json) |

---

## Headline Findings Across the Three Studies

1. **[Study 01 · Causal Tensor-to-Logit Steering & Weight Filtering](01-tensor-logit-steering/README.md)**
   - **Pure hidden-circuit FFN steering (`out0.Wo` untouched)**: Contrastive thresholding ($z \ge 2.5\sigma$) isolates `2.8%–3.2%` of FFN units per concept. Scaling or zero-ablating only the top `32` units/layer (**`0.521%`** of `79,872` FFN units on `381.52M`) shifts target concept log-probabilities on *unseen generalization prompts* by **`+0.0873` nats ($z = +3.83\sigma$ vs. matched random-neuron null)** and **`-0.0914` nats ($z = -2.61\sigma$)** while leaving orthogonal arithmetic controls unchanged.
   - **Selectivity vs. register overlap**: Concrete object circuits (`garden_apple`) achieve **`5.1×–7.3×` diagonal selectivity** across a $3 \times 3$ cross-concept matrix, whereas contrasting fairy-tale prompts (`castle_dragon`) against a dry declarative baseline co-recruits shared narrative-register neurons (`ocean_sailor`).
   - **Heavy-tail pruning & Unsharp Masking**: Zeroing **`~72%`** of all `ffn*.W2` weights (`|W| < 1.07σ`) with Frobenius norm rescaling *reduces* held-out prose cross-entropy (`-0.0276` nats/tok on `84.29M`, **`-0.0519` nats/tok** on `381.52M`) right before an **`88.2%` percolation cliff** (`+0.318` / `+0.430` nats/tok). Spatial Unsharp Masking improves `381.52M` prose NLL by **`-0.0652` nats/tok** (counteracting HyperClone twin correlation), while Gaussian Blur degrades NLL at every tested strength.
2. **[Study 02 · Browser Engine & Evicted-Context Distillation](02-webgpu-engine-benchmarks/README.md)**
   - Five `@compute @workgroup_size(64)` WGSL shaders emitted from [`web/sel/bpe_step.sel`](../web/sel/bpe_step.sel) cover all 4 Lily geometries; evicted-context weight distillation drops post-flush recall cross-entropy from **`8.414 → 4.152` nats/token** across `57` evicted tokens (`kv_cache_tokens_after_flush = 0`); streaming `.npz` parsing runs at **`5.54 GiB/s`** (`7.50 MB` in `1.29 ms`).
3. **[Study 03 · 943M Scaling Genealogy & Counterfactual Attention](03-scaling-genealogy-943m/README.md)**
   - Decomposes 24-layer output Frobenius norms across four historical scaling rungs (`23M → 104M → 202M → 943M`) and proves via `Em = 0` vs. `P = 0` counterfactuals that `act0.attn`'s two visually similar diagonal head families execute opposite operators: **positional previous-token shift** ($j = i - 1$, `91.6%–97.5%` mass when `Em = 0`) vs. **content self-affinity** ($j = i$, `88.3%–99.9%` mass when `P = 0`, driven by $\mathrm{Tr}(W_q^\top W_k) > 0$).

---

## Reproducing All Receipts

```bash
# Study 01: Tensor-to-logit steering, random-null controls, 3x3 dissociation & 14-filter sweeps
python3 results/01-tensor-logit-steering/run_tensor_logit_manipulation_study.py
node results/01-tensor-logit-steering/test_mind_tools_hypotheses.mjs

# Study 02: Pure-browser engine, NPZ round-trip & evicted-KV sleep distillation
node results/02-webgpu-engine-benchmarks/benchmark_web_engine.mjs

# Study 03: 943M multi-rung genealogy & counterfactual attention audit
python3 results/03-scaling-genealogy-943m/audit_checkpoint.py --help
```
