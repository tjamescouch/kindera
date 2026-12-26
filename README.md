# Kindera

### **A Transformer You Can Actually *Train*—Not Just Run—Directly Inside a Web Browser.**

> [!TIP]
> ### 👉 **[Click Here to Launch the Kindera App in Your Browser — `https://tjamescouch.github.io/kindera/`](https://tjamescouch.github.io/kindera/)**
> **No download, no `git clone`, no Python, and no API keys required.** Just click the link above (or click the dashboard preview below) to open the full 3D VRM avatar, 35-game Arena, live `ΔW` gradient training, Sleep Consolidation, and Tri-Planar Neural CT Scanner directly in your browser tab via pure `sel2metal` WebGPU.

[![Click to Launch Kindera Live in Your Browser](docs/images/kindera-dashboard.png)](https://tjamescouch.github.io/kindera/)

Running frozen LLM weights in a browser is old news. **Kindera runs *and continuously trains* a live Selection Calculus BPE Transformer inside a single static browser tab**—complete with online policy-gradient plasticity (`ΔW`), multi-window **Associative Sleep Consolidation** that distills waking KV-cache memories permanently into synaptic weights, an embodied **3D VRM humanoid body** wired to proprioceptive motor games, and a real-time **Tri-Planar Neural CT Workstation** where you can watch weights evolve, trace multi-hop synapse constellations (**Connect-the-Dots**), and perform live excitatory/inhibitory weight surgery at 60 FPS.

No backend server. No Python runtime. No PyTorch, ONNX, or WebLLM black boxes. Every compute kernel is compiled directly from closed algebraic **Selection Calculus (`.sel`)** expressions via `sel2metal emit --target wgsl` into standalone IEEE-754 `float32` **WebGPU WGSL** shaders—and persists your evolved checkpoints locally in **IndexedDB** or exports them back to `.npz` in one click.

---

## Why Kindera Is Not Normal

| Capability | Typical Browser AI Demos | **Kindera (`web/` & `:5174`)** |
| :--- | :--- | :--- |
| **Forward Inference** | Frozen quantized weights | **Exact `float32` Selection Calculus (`sel2metal` WGSL + KV Cache)** across `1.87M` → `23M` → `84M` → `202M` → `382M+` |
| **In-Browser Training** | ❌ None (read-only weights) | **✅ Live Online REINFORCE (`ΔW`)** on every chat turn, Arena match, `⚡ Zip` batch, and timed study corpus |
| **Memory Consolidation** | ❌ Context lost when window fills | **✅ Associative Sleep Consolidation**—evicted KV dialogue is distilled via analytical multi-window gradient descent into `ffn.W2` & `out0.Wo`, then verified from weights alone at `T = 0` |
| **Mechanistic Radiology** | ❌ Opaque black box | **✅ Live Tri-Planar Neural CT (`Axial / Coronal / Sagittal`)**, **🕸️ Connect-the-Dots** 2-hop circuit tracer, **Excite/Inhibit Neural Brush**, & Running Spectral Energy (`‖ΔW‖_F`, `∑‖δW‖²`) |
| **Embodied 3D Motor Loop** | ❌ Static text box | **✅ Smooth Matte 3D VRM Avatar** (Cubic PN-Triangle subdivision, 85mm studio rig, viscous kinematics, WebSpeech lip-sync, & **`🫡 Simon Says Body`** proprioceptive training) |
| **Checkpoint Portability** | ❌ Locked proprietary shards | **✅ Background WebWorker `.npz` Drag-and-Drop** (`p::*` NumPy archives up to `1.5+ GB` without blocking the UI), **IndexedDB** persistence, & **`💾 Save .npz`** export |

> [!NOTE]
> **Two Ways to Run — Zero Weights Stored on GitHub:**
> 1. **100% Serverless Pure-Browser Mode ([`https://tjamescouch.github.io/kindera/`](https://tjamescouch.github.io/kindera/) or `http://localhost:5174/web/`):** Boots an instant `1.87M` scratch transformer in browser RAM so you can train, play games, consolidate sleep, and explore the Neural CT Scanner immediately—or drag-and-drop any trained [BigBabyTalk](https://github.com/tjamescouch/bigbabytalk) `.npz` checkpoint (`23M`, `84.29M`, `202M`, `381.52M`) straight into the window (`8 GB+` system RAM recommended; procedurally checked on startup).
> 2. **Local Dual-Server Mode (`http://localhost:5174` + `kindera_server.py` on `:8421`):** Pairs the Node dashboard and Python Arena referee (backed by Princeton WordNet + system dictionary + 8,112 Faker names) with **[emergent-inference](https://github.com/tjamescouch/emergent-inference)** Metal/CUDA acceleration and live background **DiLoCo** checkpoint hot-swapping (`23M` → `943.41M`).

---

## Tri-Planar Neural CT Workstation & `🕸️ Connect-the-Dots` Circuit Surgery (`/weights`)

Switch to **`Scanner`** inside the split-screen workspace (or open `/weights` full-page) to inspect and edit every parameter tensor, live forward activation, and `ΔW` plasticity buffer in real time:

![Kindera In-Page Weight Viewer alongside Lily's 3D VRM Avatar](results/images/02_ct_split_vrm_avatar.png)

- **`🕸️ Connect-the-Dots` Multi-Hop Circuit Tracer**: Click any weight cell (or press **`C`** to scrub live across a matrix) to illuminate glowing curved synapse arcs linking your anchor weight to its **Top-$K$ fan-in input channels**, **Top-$K$ fan-out output neurons** (emerald $+W$, crimson $-W$), **2nd-hop cross-synapse bridges**, and **cosine-twin neurons** with correlated receptive fields. Click any connected node to hop through the circuit across layers.
- **Live Neural Brush (`➕ Excite` / `➖ Inhibit` / `↺ Revert`)**: Paint smooth-dome or hard-disc perturbations (`±σ`) directly onto live weights and test causal behavioral shifts on the very next utterance.
- **Synchronized Tri-Planar MPR (`Axial XY` · `Coronal ZY` · `Sagittal ZX`)**: Scrub across transformer depth (`[` / `]` or mouse wheel) and individual attention heads (`1:1` float32 resolution or multi-head mosaic) with radiology Window Width / Window Level (`WW` / `WL`), 4 transfer LUTs, a `15×15` float32 voxel loupe, and a 1D row oscilloscope.
- **Toggleable Running Training Impact & Lichess-Style RL Eval Bar**: Track cumulative `‖ΔW‖_F`, total weight norm shift (`ppm`), net vs. path plasticity energy (`∑‖δW‖²`), `ΔWo` stable rank, and a split emerald/crimson reinforcement advantage trajectory across every turn.

---

## 35-Mode Multi-Game Menagerie, Proprioception & Sliding-Scale Elo

![Live Stag Hunt Game Theory Arena and 4-Panel Mechanistic Strip](results/images/01_arena_stag_hunt_plasticity.png)

Press **`/`** anywhere on the dashboard to instant-search all **35 interactive games and study corpora**, run voiced turns, fire headless **`⚡ Zip`** batches (up to `1,000,000` episodes), or click **`🚀 Train All`**:

1. **Embodied Proprioception (`🫡 Simon Says Body`)**: Trains Lily's neural network to map verbal motor commands onto her 3D VRM humanoid skeleton (`leftUpperArm`, `rightUpperArm`, `leftLowerArm`, `rightLowerArm`, `head` pitch/roll/yaw, and facial morphs) while enforcing motor inhibition whenever `"Simon says"` is omitted and feeding her current physical posture back into context.
2. **Foundational 2-Choice Game-Theory Ladder**: `🎯 Pure Coordination`, `🚪 Anti-Coordination`, `🦌 Stag Hunt`, `🤝 Iterated Share vs Keep` (3-round Prisoner's Dilemma with Same-Weights Twin equilibrium), and `🪙 4-Coin Ultimatum Split`.
3. **Associative Memory, Lexical & Preschool Curriculum**: `🌙 Define & Recall` (teaches novel definitions before an automatic KV-flushed **Force Sleep** cycle so post-sleep recall comes strictly from consolidated weights at `T = 0`), `🔁 Repeat First / Last / Any Word`, `🧩 Vocabulary Puzzle`, `🔀 Synonyms & Antonyms`, `🧺 Preschool Sets`, `🔢 Counting`, `🧮 Math`, `📞 Telephone`, and face-to-face `💬 Sam & Lily`.
4. **Classic Worlds & Timed Study Corpora**: `🧭 Charades Nav`, `⚖️ Courtroom`, `🔎 Clue & Stack`, `🕵️ Deception`, `🤝 Negotiation`, `♟️ Whisper Chess`, `🗡 MIT Zork I`, and **8 Timed Study Corpora**—with **sliding-scale Elo scaffolding** (0% spoken penalties up to the `1050` Elo midpoint, ramping linearly to 100% strict penalties at `1300` Mastery), extra-word verbosity trimming, and right-count / right-POS consolation credit.

---

## Pure-Browser `sel2metal` WebGPU Architecture (`web/`)

- **[`web/sel/bpe_step.sel`](web/sel/bpe_step.sel) → [`web/shaders/sel2metal-bpe-wgsl.mjs`](web/shaders/sel2metal-bpe-wgsl.mjs)**: Closed Selection Calculus programs compiled via `sel2metal emit --target wgsl` into `@compute @workgroup_size(64)` WebGPU pipelines (`qkv_proj`, `attn_resid`, `ffn_out`, `ffn_resid`, `logits_out`) across `23M`, `84M`, `202M`, and `382M` geometries, with automatic `Float32Array` CPU fallback.
- **[`web/webgpu-bpe-engine.mjs`](web/webgpu-bpe-engine.mjs)**: Incremental prefix KV cache, `T = 0` greedy + top-$p$ BPE decoding, online REINFORCE `ΔW`, multi-window Associative Sleep Consolidation, `0.04 ms` slab-norm positional horizon calibration, and 195-tensor Neural CT server emulation.
- **[`web/npz.mjs`](web/npz.mjs) & [`web/idb-store.mjs`](web/idb-store.mjs)**: Zero-copy ZIP32/ZIP64 `.npz` / `.npy` (`<f4`, `<f2`, `<f8`) streaming reader offloaded to a background **Web Worker** with transferable `ArrayBuffer`s (loading `1.5+ GB` checkpoints without locking the browser UI), IndexedDB persistence, and `.npz` export.

---

## Checkpoint Audit & Scaling Diagnostics ([`results/`](results/README.md))

See **[`results/README.md`](results/README.md)** (and standalone verifier [`results/audit_checkpoint_claims.py`](results/audit_checkpoint_claims.py)) for the 18-plate mechanistic audit comparing Step-0 upscaling against DiLoCo training, counterfactual `act0.attn` decomposition, `[A B … A] → B` induction-head emergence, and null channel-knockout controls:

![24-Layer Output Scale Genealogy and Empirical Twin-Subspace Activation Divergence](results/images/15_genealogy_and_twin_divergence.png)

![Held-Out Prose Loss Trajectory vs 202M Parent and Causal Channel-Knockout Null Distribution](results/images/16_heldout_loss_and_channel_ablation.png)

---

## Use Instantly in Browser or Build Locally

### Option 1 — Instant One-Click Browser App (Zero Install)
Just click **[https://tjamescouch.github.io/kindera/](https://tjamescouch.github.io/kindera/)** to start using and training Kindera immediately in your browser—no terminal or setup required.

### Option 2 — Build & Serve `web/` Locally
```bash
npm install
npm run build
npm run build:web   # builds self-contained pure-browser bundle into web/
npm test
npx serve web       # or open http://localhost:5174/web/
```

### Option 3 — Local `:5174` Dashboard + `:8421` `emergent-inference` Backend
Pair the dashboard with **[emergent-inference](https://github.com/tjamescouch/emergent-inference)** (`kindera_server.py`) for native Metal/CUDA serving and live background **[BigBabyTalk](https://github.com/tjamescouch/bigbabytalk)** DiLoCo checkpoint hot-reloading:

```bash
# 1. Serve your trained BigBabyTalk .npz checkpoint on 127.0.0.1:8421
python3 /path/to/emergent-inference/scripts/kindera_server.py \
  --port 8421 \
  --npz /path/to/hypercloned_lily_382m_L512.npz

# 2. Launch live 3D avatar + 35-mode Arena + Neural CT dashboard on http://localhost:5174
node scripts/serve-voiced-zork.mjs 5174
```

## License

MIT.
