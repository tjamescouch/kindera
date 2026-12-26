# Study 02 · Browser Engine, `.npz` Streaming & Evicted-Context Distillation

[← Back to `results/` Index](../README.md)

This study measures deterministic runtime performance, `.npz` serialization throughput, online REINFORCE update latency, and zero-KV post-eviction recall for Kindera's pure-browser runtime ([`web/`](../../web/)).

- **Reproducer Script**: [`benchmark_web_engine.mjs`](benchmark_web_engine.mjs)
- **Recorded Receipt**: [`web_engine_receipt.json`](web_engine_receipt.json)

```bash
node results/02-webgpu-engine-benchmarks/benchmark_web_engine.mjs
```

---

## Measured Summary ([`web_engine_receipt.json`](web_engine_receipt.json))

| Metric | Measured Value | Notes |
| :--- | :--- | :--- |
| **Bootstrap Scratch Allocation (`1,870,336` params)** | `93.88 ms` | `36` `float32` tensors (`4L × 128d × 4H`, `V = 4096`, `L = 256`) |
| **Positional Horizon Calibration (`posenc0.P`)** | `0.0001 ms` (`0.1 µs`) | Reads active horizon directly from `posenc0.P` row L2 norms (zero forward passes) |
| **Single-Turn REINFORCE `ΔW` Update** | `25.17 ms` (CPU fallback) | Shifts target candidate log-prob `-8.2736 → -8.1983` (`‖ΔW‖_F = 0.01233`) |
| **Evicted-Context Weight Distillation ("Sleep")** | **`8.4142 → 4.1523` nats/tok** | `57` evicted dialogue tokens distilled into `ffn.W2` + `out0.Wo` (`654.1 ms`), verified with `kv_cache_tokens = 0` |
| **`.npz` Export (`35` `float32` tensors, `7.50 MB`)** | `18.41 ms` | IEEE-754 `<f4` ZIP archive compatible with NumPy `np.load` |
| **`.npz` Parse (`7.50 MB` round-trip)** | **`1.29 ms` (`5,543.6 MiB/s`)** | Zero-copy TypedArray header parser used inside [`web/npz.mjs`](../../web/npz.mjs) Web Worker |
| **Compiled `.sel → WGSL` Compute Pipelines** | `4` rungs × `5` kernels (`20` shaders) | `qkv_proj`, `attn_resid`, `ffn_out`, `ffn_resid`, `logits_out` emitted from [`web/sel/bpe_step.sel`](../../web/sel/bpe_step.sel) |
