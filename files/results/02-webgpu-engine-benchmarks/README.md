# Study 02 · Browser JS Runtime (`cpu-f32` Fallback), `.npz` View Slicing & Controlled Sleep Distillation

[← Back to `results/` Index](../README.md)

This study benchmarks Kindera's pure-JavaScript browser engine ([`web/`](../../web/)) running in headless Node (`cpu-f32` `Float32Array` execution fallback), inventories the ahead-of-time compiled `.sel → WGSL` shader pipelines (note: WebGPU shader execution itself requires a browser GPU adapter and is not timed in headless Node), and evaluates evicted-context weight distillation ("sleep consolidation") against **paraphrased recall** and **unrelated held-out collateral-damage** controls.

- **Reproducer Script**: [`benchmark_web_engine.mjs`](benchmark_web_engine.mjs)
- **Recorded Receipt**: [`web_engine_receipt.json`](web_engine_receipt.json)

```bash
node results/02-webgpu-engine-benchmarks/benchmark_web_engine.mjs
```

---

## 1. Headless `cpu-f32` Runtime & `.npz` Timings ([`web_engine_receipt.json`](web_engine_receipt.json))

| Metric (`cpu-f32` Fallback in Node, `1.87M` Bootstrap) | Measured Value | What It Actually Measures |
| :--- | :--- | :--- |
| **Bootstrap Scratch Allocation (`1,870,336` params)** | `~91 ms` | Allocates & initializes `36` `float32` tensors (`4L × 128d × 4H`, `V = 4096`, `L = 256`) |
| **Positional Horizon Calibration (`posenc0.P`)** | `0.0001 ms` (`0.1 µs`) | Reads active context horizon from `posenc0.P` row L2 norms (`0` forward passes) |
| **Single-Turn REINFORCE `ΔW` Update (`cpu-f32`)** | `~25 ms` | Shifts target candidate log-prob `-8.2736 → -8.1983` (`‖ΔW‖_F = 0.01233`) |
| **`.npz` Export (`35` `float32` tensors, `7.50 MB`)** | `~18.5 ms` | Uncompressed IEEE-754 `<f4` ZIP serialization compatible with NumPy `np.load` |
| **`.npz` Zero-Copy Header/View Slice (`50` warm trials)** | **`~0.49 ms` median** (`~1.40 ms` p95) | Zero-copy ZIP32/NPY header walk returning `Float32Array` buffer views (no decompression copy) |
| **Compiled `.sel → WGSL` Shader Inventory** | `4` rungs × `5` kernels (`20` shaders) | Static inventory of `qkv_proj`, `attn_resid`, `ffn_out`, `ffn_resid`, `logits_out` from [`web/sel/bpe_step.sel`](../../web/sel/bpe_step.sel) (*not GPU-timed in Node*) |

---

## 2. Controlled Evicted-Context Distillation: Verbatim vs. Paraphrased Recall vs. Collateral Damage

Evaluating distillation solely on the `57` evicted tokens only tests verbatim memorization. Below we evaluate **all three zero-KV regimes** (`kv_cache_tokens_after_flush = 0`) after distilling the single synthetic definition `"Remember this definition: a sunscroll is a cedar map tube sealed with wax."`:

1. **Verbatim Evicted Span (`56` predicted tokens)**: exact distilled dialogue.
2. **Paraphrased Unseen Question (`15` answer-span tokens)**: `"Tell me in your own words, what is a sunscroll?" asked Sam.\n"It is a` → answer span **` cedar map tube sealed with wax." said Lily.`** (never seen during distillation).
3. **Unrelated Held-Out Prose Collateral Damage (`63` predicted tokens)**: independent winter-bakery & town-clock dialogue to measure catastrophic forgetting / interference.

| Checkpoint (`kv_cache_tokens = 0` on all evals) | Verbatim Distilled Span (`56` tok) | **Paraphrased Answer Span (`15` tok)** | **Unrelated Held-Out Collateral (`63` tok)** | Signal-to-Collateral Ratio |
| :--- | :---: | :---: | :---: | :---: |
| **`Bootstrap-Scratch 1.87M`** (`web_engine_receipt.json`) | `8.414 → 4.152` (`-4.262`) | **`8.532 → 4.036` (`-4.496`)** | `8.439 → 7.666` (`-0.773`, unigram shift on random init) | — (untrained init) |
| **`Golden-Lily 84.29M`** (pretrained checkpoint) | `2.250 → 0.017` (`-2.233`) | **`2.189 → 0.305` (`-1.884` nats/tok)** | **`3.780 → 3.865` (`+0.085` nats/tok)** | **`22.2×` (`-1.884` vs `+0.085`)** |

On pretrained **`Golden-Lily 84.29M`**, distilling the evicted turn into `ffn10.W2` + `out0.Wo` reduces zero-KV answer cross-entropy on a **paraphrased question** by **`86%` (`2.189 → 0.305` nats/tok)** at a collateral cost of **`+0.085` nats/tok (`+2.2%`)** on unrelated held-out dialogue.
