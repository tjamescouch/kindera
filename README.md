<p>
  <a href="https://tjamescouch.github.io/kindera/?model=84m">
    <img src="files/docs/images/kindera-human-mark.png" alt="Kindera Human Synaptic Emblem" width="96" />
  </a>
</p>

# Kindera

Kindera is a **Mechanistic Interpretability Universe** that runs and trains an **embodied visual and proprioceptive BPE transformer** inside a single static browser tab on WebGPU, with no backend server and no Python runtime required. Both the transformer's forward/plasticity kernels ([`web/sel/bpe_step.sel`](src/web/sel/bpe_step.sel)) and its 3D physical testbeds ([`sel/hair_trigger_ballistics.sel`](src/sel/hair_trigger_ballistics.sel)) compile ahead-of-time from `.sel` (**Selection Calculus**) into WebGPU WGSL and WebGL2 GLSL shaders.

> **Tensor-First Default (`/` — Pure Mechanistic Interpretability Microscope):** **[https://tjamescouch.github.io/kindera/](https://tjamescouch.github.io/kindera/)** opens directly into the **100% full-screen Neural CT Tensor Scanner & Top-K SAE Microscope** (`splitRatio = 0.0`, zero avatar distraction), streaming the `84.29M` Hugging Face checkpoint on `≥ 8 GB` RAM (or **[`?model=tiny`](https://tjamescouch.github.io/kindera/?model=tiny)** for the zero-download `1.87M` bootstrap model).
> **Minigames & Multimodal Sensorimotor Universe (`minigames/`):** **[`minigames/README.md`](files/minigames/README.md)** — illustrated gallery and `382.78M` circuit receipts across 35 deep-linked worlds, including **[`?g=ht` (Hair Trigger: 3D SEL Island, Ocean, Civilian Cities & ABM Defense)](https://tjamescouch.github.io/kindera/?g=ht)**, **[`?g=ht&s=0.5&v=brain` (Live 3D World + Neural CT Tensors)](https://tjamescouch.github.io/kindera/?g=ht&s=0.5&v=brain)**, **[`?g=wc` (Whisper Chess)](https://tjamescouch.github.io/kindera/?g=wc)**, **[`?g=zk` (MIT Zork I)](https://tjamescouch.github.io/kindera/?g=zk)**, and **[`?g=ss` (Simon Says Body Proprioception)](https://tjamescouch.github.io/kindera/?g=ss)**.
> **Pretrained Weights (Hugging Face):** **[`tjamescouch/kindera-lily-84m`](https://huggingface.co/tjamescouch/kindera-lily-84m)** — open the top-left **`File ▾`** menu anytime to switch checkpoints, load local `.npz` files, or export updated weights.
> **Research & Mechanistic Interpretability (`results/`):** **[`results/README.md`](files/results/README.md)** — reproducible suites covering multi-rung twin symmetry-breaking genealogy (**[`03-scaling-genealogy-943m/`](files/results/03-scaling-genealogy-943m/README.md)**), Top-K Sparse Autoencoder monosemantic subspace steering vs. raw FFN columns (**[`04-sae-feature-unmixing/`](files/results/04-sae-feature-unmixing/README.md)** and **[`01-tensor-logit-steering/`](files/results/01-tensor-logit-steering/README.md)**), and runtime/sleep distillation benchmarks (**[`02-webgpu-engine-benchmarks/`](files/results/02-webgpu-engine-benchmarks/README.md)**).

[![Launch Kindera in your browser](files/docs/images/kindera-dashboard.png)](https://tjamescouch.github.io/kindera/?model=84m)

---

## What This Does Differently

- **Live pixel-stream visual cortex (`vision0.Wv`) & closed-loop 16-channel proprioception (`proprio0.Wp`)**: Unlike disembodied text-only interpretability tools, Kindera streams continuous first-person RGB/depth/elevation/salience retinal frames (`96 × 96` Three.js eye camera -> `384` channels via `vision0.Wv`) and 16-channel 3D VRM muscle-spindle joint states (`proprio0.Wp`) straight into Layer 0 (`h = Em[x] + P + r @ Wv + s @ Wp`), while mapping transformer layer bands outward across a 52-bone somatotopic neural homunculus and a vocalized Chain-of-Thought soliloquy (documented with live `382.78M` circuit probes in [`minigames/README.md`](files/minigames/README.md)).
- **In-browser weight updates (`ΔW`), not frozen-weight inference only**: After graded interactive turns, Kindera applies single-turn REINFORCE policy-gradient updates directly to the output projection (`out0.Wo`), top feed-forward projection (`ffn.W2`), and embodied motor head (`motor0.Wm`) in browser memory.
- **Evicted-context weight distillation ("sleep consolidation")**: Before older dialogue turns slide out of the finite KV cache, the engine runs gradient descent steps on `ffn.W2` and `out0.Wo` over the evicted tokens so newly introduced facts can be queried after the KV cache is flushed to zero tokens (`8.41 → 4.15` nats/token verbatim and `8.53 → 4.04` paraphrased on `1.87M` scratch; `2.19 → 0.31` nats/token paraphrased vs `+0.085` held-out collateral on pretrained `84.29M` in [`results/02-webgpu-engine-benchmarks/README.md`](files/results/02-webgpu-engine-benchmarks/README.md), reproduced via `node results/02-webgpu-engine-benchmarks/benchmark_web_engine.mjs`).
- **Kernels compiled from `.sel` to WGSL**: [`web/sel/bpe_step.sel`](src/web/sel/bpe_step.sel) compiles via `sel2metal emit --target wgsl` into five `@compute @workgroup_size(64)` IEEE-754 `float32` pipelines (`qkv_proj`, `attn_resid`, `ffn_out`, `ffn_resid`, `logits_out`) in [`web/shaders/sel2metal-bpe-wgsl.mjs`](src/web/shaders/sel2metal-bpe-wgsl.mjs), with an automatic `Float32Array` CPU fallback when WebGPU is unavailable.
- **Client-side `.npz` checkpoint portability**: No model weights are stored in this GitHub repository. On startup, the browser allocates a `1,870,336`-parameter scratch transformer (`36` tensors, `V = 4096`, `L = 256`; [`results/02-webgpu-engine-benchmarks/web_engine_receipt.json`](files/results/02-webgpu-engine-benchmarks/web_engine_receipt.json)) so every training and inspection path works immediately; clicking **`🤗 Load 84M`** streams [`tjamescouch/kindera-lily-84m`](https://huggingface.co/tjamescouch/kindera-lily-84m) (`84.29M` parameters) straight from Hugging Face's CDN into a background Web Worker ([`web/npz.mjs`](src/web/npz.mjs)) and caches it in IndexedDB, or any local [BigBabyTalk](https://github.com/tjamescouch/bigbabytalk) `.npz` file can be dragged into the window and exported back to `.npz`.

---

## Architecture & Scope: Core Engine vs. Developmental Environment

This repository combines the browser training engine with the interactive curriculum and inspection tools used to train and audit [BigBabyTalk](https://github.com/tjamescouch/bigbabytalk) checkpoints.

![Kindera Architecture: The Embodied Avatar and Her In-Browser WebGPU Brain](files/docs/images/avatar-and-brain-diagram.svg)

### 1. Core Engine (`web/`)

- **[`web/webgpu-bpe-engine.mjs`](src/web/webgpu-bpe-engine.mjs)** — Incremental prefix KV-cache inference, two-stage chain-of-thought decoding, online REINFORCE weight updates (`applyRewardWeightUpdate` — `25.2 ms` on CPU fallback in [`results/02-webgpu-engine-benchmarks/web_engine_receipt.json`](files/results/02-webgpu-engine-benchmarks/web_engine_receipt.json)), evicted-context weight distillation (`forceSleepConsolidate`), positional horizon detection from `posenc0.P` row norms, and in-place 2D weight filters.
- **[`web/npz.mjs`](src/web/npz.mjs) & [`web/idb-store.mjs`](src/web/idb-store.mjs)** — Zero-copy ZIP32/ZIP64 `.npz` / `.npy` (`<f4`, `<f2`, `<f8`) header/view reader and writer inside a dedicated Web Worker with transferable `ArrayBuffer`s (`7.50 MB` zero-copy view slice in `~0.49 ms` median across 50 warm trials in [`results/02-webgpu-engine-benchmarks/web_engine_receipt.json`](files/results/02-webgpu-engine-benchmarks/web_engine_receipt.json)) and IndexedDB storage.
- **[`web/diloco-swarm.mjs`](src/web/diloco-swarm.mjs) & [`src/diloco-ws-hub.ts`](src/diloco-ws-hub.ts)** — Optional WebSocket **DiLoCo** (*Distributed Low-Communication training*, where workers run local inner steps before exchanging outer weight deltas `Δθ`) client and hub with proof-of-work gating, norm trust-clipping, coordinate-wise trimmed mean aggregation, and anchor validation rollback (tested in [`tests/weight-filters-chat-and-diloco.test.ts`](test/weight-filters-chat-and-diloco.test.ts)).

### 2. Developmental Curriculum & Inspection Extras (`avatar/`, `src/games/`, `games/`)

Each component below is an optional layer built around the core engine, listed with its current status and test suite:

- **Weight Scanner, Concept Activation Probe & Logit-Lens Word Cloud ([`avatar/weights.html`](files/avatar/weights.html))** — *Status: active in both static browser (`web/`) and local server (`:5174`); covered by [`tests/browser-webgpu-and-simon.test.ts`](test/browser-webgpu-and-simon.test.ts) and [`tests/weight-filters-chat-and-diloco.test.ts`](test/weight-filters-chat-and-diloco.test.ts).* Probe any sentence to isolate thresholded (`z ≥ τ`) contrastive FFN neurons and attention heads, project their output directions onto a 4096-token BPE **Logit-Lens Word Cloud** (promoted vs. suppressed words), surgically boost or zero-ablate only the lit concept columns (`ffn*.W2`), extract connected sparse subnetworks (`|W| ≥ τ`), or apply 2D image-processing filters (contrast, unsharp/Gaussian blur, Sobel/Laplacian edge detection, emboss, posterize, median denoise, invert) directly to live weights with exact checkpoint revert.
- **Developmental Game & Corpus Curriculum ([`web/browser-arena.mjs`](src/web/browser-arena.mjs), [`games/textarena/arena_daemon.py`](src/python/textarena/arena_daemon.py))** — *Status: developmental training environment for BigBabyTalk across preschool lexical tasks, 2-choice game theory, MIT Zork I, and timed reading corpora; covered by [`tests/game-theory-arena.test.ts`](test/game-theory-arena.test.ts), [`tests/repeat-word-and-dict.test.ts`](test/repeat-word-and-dict.test.ts), [`tests/dictionary-guard.test.ts`](test/dictionary-guard.test.ts), and [`tests/zork-voiced.test.ts`](test/zork-voiced.test.ts).* Provides automatic turn grading, verbosity penalties, and Elo-scaled reward shaping for online updates.
- **3D VRM Embodied Avatar ([`avatar/index.html`](files/avatar/index.html))** — *Status: visual/voice front-end and proprioceptive motor target (`Simon Says Body` -> `motor0.Wm` joint readout); covered by [`tests/pose-tool.test.ts`](test/pose-tool.test.ts) and [`tests/speech-stream.test.ts`](test/speech-stream.test.ts).* Renders a Three.js VRM humanoid rig with WebSpeech lip-sync and gesture coupling, falling back to a procedural primitive mesh if WebGL VRM assets are disabled.
- **Mechanistic Interpretability & Checkpoint Audit Suites ([`results/`](files/results/README.md))** — *Status: standalone offline Python & Node verification suites.* Includes [`results/01-tensor-logit-steering/`](files/results/01-tensor-logit-steering/README.md) (sparse FFN column steering, random-null controls, and 2D weight-filter sweeps), [`results/02-webgpu-engine-benchmarks/`](files/results/02-webgpu-engine-benchmarks/README.md), and [`results/03-scaling-genealogy-943m/`](files/results/03-scaling-genealogy-943m/README.md) ([`audit_checkpoint.py`](files/results/03-scaling-genealogy-943m/audit_checkpoint.py), [`audit_receipt_943m_round40.json`](files/results/03-scaling-genealogy-943m/audit_receipt_943m_round40.json)).

![Weight Scanner and 3D VRM Avatar Split View](files/results/images/02_ct_split_vrm_avatar.png)

---

## Reproducing Benchmarks & Running Locally

### 1. Run in Browser (No Install)
Open **[https://tjamescouch.github.io/kindera/](https://tjamescouch.github.io/kindera/)** (`8 GB+` system RAM recommended when loading multi-hundred-million-parameter `.npz` files; checked automatically on load).

### 2. Build, Test & Reproduce Benchmarks Locally
```bash
npm install
npm run build
npm run build:web                         # builds static browser bundle into web/
npm test                                  # runs all 27 Node/TypeScript test suites
node results/02-webgpu-engine-benchmarks/benchmark_web_engine.mjs  # reproduces web_engine_receipt.json
npx serve web                             # serves static browser build locally
```

### 3. Optional Local Server Mode (`:5174` + `emergent-inference` on `:8421`)
To pair the UI and Python WordNet/Z-machine referee with native Apple Metal or CUDA acceleration and live background DiLoCo checkpoint reloading via **[emergent-inference](https://github.com/tjamescouch/emergent-inference)**:

```bash
python3 /path/to/emergent-inference/scripts/kindera_server.py \
  --port 8421 \
  --npz /path/to/checkpoint.npz

node scripts/serve-voiced-zork.mjs 5174
```

## License

MIT.
