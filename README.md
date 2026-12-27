<p>
  <a href="https://tjamescouch.github.io/kindera/">
    <img src="files/docs/images/kindera-human-mark.png" alt="Kindera Human Synaptic Emblem" width="96" />
  </a>
</p>

# Kindera

Kindera is an experimental **in-browser WebGPU Mechanistic Interpretability & Online Plasticity (`ΔW`) Workbench** for the **BabyTalk / Lily** BPE transformer lineage. It runs, inspects, and updates `.npz` transformer checkpoints inside a static browser tab with no backend server required, compiling forward kernels ([`src/web/sel/bpe_step.sel`](src/web/sel/bpe_step.sel)) and 3D environments ([`src/sel/hair_trigger_ballistics.sel`](src/sel/hair_trigger_ballistics.sel)) from **Selection Calculus** (`.sel`) to WebGPU WGSL and WebGL2 GLSL.

> **50/50 Scanner + Chat Default (`/`):** **[https://tjamescouch.github.io/kindera/](https://tjamescouch.github.io/kindera/)** opens directly in a **50/50 split** with the live **Neural CT Weight Tensor Scanner & Top-K SAE Microscope** on the left half and **persistent streaming Direct Chat** on the right half (`⚙️ Settings -> Model & Checkpoint` switches between `85.2M Gen-2`, `84.3M Gen-1`, `1.61B Biggest-Lily` cached in 24 MB local disk shards, `1.87M Mini-Lily`, any **Custom Hugging Face Repo**, or any local `.npz` file, while `Tools ▾` tucks away neural diagnostics until needed).

[![Launch Kindera in your browser](files/docs/images/kindera-dashboard.png)](https://tjamescouch.github.io/kindera/)

| 50/50 Neural CT Scanner + Persistent Streaming Chat | Unified `⚙️ System Settings`, Custom HF Repo & Floating `File ▾` Menu |
|---|---|
| ![Kindera 50/50 Scanner and Direct Chat](files/docs/images/kindera-dashboard.png) | ![Kindera System Settings and Floating File Menu](files/docs/images/kindera-ct-split.png) |

---

## What Works Today

- **Fused Single-Submit WebGPU BPE Engine & Live Token Streaming ([`src/web/webgpu-bpe-engine.mjs`](src/web/webgpu-bpe-engine.mjs)):**
  - Compiles WGSL LayerNorm, GPU KV-cache writes, multi-head causal attention, FFN projections, and residual adds across all layers into 1 `GPUCommandEncoder` submission per token, streaming thought and reply tokens word-by-word in the browser (with automatic `Float32Array` CPU fallback).
  - Supports zero-copy Web Worker `.npz` unpacking ([`src/web/npz.mjs`](src/web/npz.mjs)) and 24 MB sharded local disk caching (`CacheStorage` + `IndexedDB` fallback + HTTP `Range` resume) so `338 MB` (`85M`) and `3.22 GB` (`1.61B` fp16) checkpoints load from local disk on repeat visits without re-downloading.
- **Live Neural CT Weight Scanner, Logit-Lens Word Cloud & 2D Weight Filter Lab ([`files/avatar/weights.html`](files/avatar/weights.html)):**
  - Probe prompts to inspect per-layer residual norms, thresholded (`z ≥ τ`) contrastive FFN columns, Top-K Sparse Autoencoder (`src/web/sae-microscope.mjs`) monosemantic feature steering, and 2D weight matrix perturbations with one-click anchor rollback.
- **Online `ΔW` Updates & Evicted-Context Sleep Consolidation:**
  - Applies single-turn REINFORCE updates to `out0.Wo`, top `ffn.W2`, and `motor0.Wm` in browser memory, and runs gradient steps over evicted context turns before KV window reset (benchmarked in [`files/results/02-webgpu-engine-benchmarks/README.md`](files/results/02-webgpu-engine-benchmarks/README.md)) while keeping the user-visible chat history persistent across KV flushes and reloads.

---

## Known Limitations & Active Shortcomings

We explicitly document what is still incomplete or fragile so no capability is overstated:

1. **Unproven Scaling Gain Across HyperCloning Rungs (`85M -> 382M -> 1.61B` & `85.2M` Student):**
   - Growth from `85M` to `382M` to `1.61B` used function-preserving *Antithetic HyperCloning* (which computes the exact same function on step 0 of expansion), and the `1.61B` shape (`14L × 3072d`, `12288` FFN, `4096` BPE, `512` context) is unusually wide/shallow for a 512-token window.
   - *Missing Today / Planned Fix:* We have not yet published a unified held-out table comparing `85M` vs. `382M` vs. `1.61B` vs. distilled `85.2M` on the same evaluation set (with random baselines, confidence intervals, per-game breakdowns, and an untrained held-out game). Until that table is published on clean weights, larger parameter counts should not be treated as proof of higher capability.
2. **Conversational Drift & Unfiltered Pretraining Corpus Lines:**
   - All temporary hardcoded sampler token masks (`-30` on `cry/tears/sob`, `-22` on step-0 `who/why`) have been removed from [`src/web/webgpu-bpe-engine.mjs`](src/web/webgpu-bpe-engine.mjs) and `kindera_server.py` so token probabilities are unmanipulated. Because unfiltered OASST2 and stage-play boilerplate existed in the Gen-1 world stream (and steep `1.61B -> 85M` folding degraded dialogue fluency), raw sampling can still drift off-persona until the scrubbed-corpus Gen-2 checkpoints land.
   - *Planned Fix:* Complete the scrubbed-corpus SFT + Phase-2 GRPO pass and step-down distillation polish.
3. **Multimodal Vision (`vision0.Wv`) & Proprioception (`proprio0.Wp`) Ablations Pending:**
   - Layer 0 sums `Em[x] + P + r @ Wv + s @ Wp` from the `96 × 96` eye camera and 16-d VRM joint state, but `vision0.Wv` in the published Hugging Face checkpoints sits near initialization scale (`~0.09` Frobenius norm on 382M) without a published blank-the-eyes ablation showing outputs change causally with visual input.
   - *Planned Fix:* Train contrastive live-eye vs. blank-eye visual grounding onto the clean checkpoints and publish the blanked-vision ablation table.
4. **Custom `.npz` Packaging & Reproducibility:**
   - Checkpoints currently ship as custom NumPy `.npz` archives rather than standard Hugging Face `safetensors` + `config.json`, without named dataset mixture cards or unedited sample transcripts on the model card.
   - *Planned Fix:* Export `model.safetensors` + `config.json` alongside `.npz`, document exact dataset mixtures and token counts, and include raw uncherrypicked transcripts and failure modes on the model cards.

---

## Repository Layout

- [`.github/`](.github/) — CI and GitHub Pages WebGPU deployment workflows.
- [`src/`](src/) — WebGPU BPE engine (`src/web/`), Selection Calculus `.sel` kernels (`src/web/sel/`, `src/sel/`), and optional local TypeScript/Python server & curriculum harnesses.
- [`files/`](files/) — Scanner & chat UI templates (`files/avatar/`), built static WebGPU bundle (`files/web/`), interpretability receipts (`files/results/`), and minigame docs (`files/minigames/`).
- [`test/`](test/) — 27 Node/TypeScript verification suites (`cd src && npm test`).

## Build & Run Locally

```bash
cd src
npm install
npm run build
npm run build:web
npm test
```

## License

MIT.
