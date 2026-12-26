# Kindera

**The zero-API, local 3D companion, multi-game arena, and Neural CT mechanistic-interpretability harness for [BigBabyTalk](https://github.com/tjamescouch/bigbabytalk) (`Lily-23M` → `Big-Lily-104M` → `Bigger-Lily-202M` → `Biggest-Lily-943.41M`).**

![Kindera Live Split-Screen 3D VRM Avatar, Courtroom Trial & Mechanistic Interpretability](docs/images/kindera-dashboard.png)

Kindera pairs a local Three.js / VRM 3D human avatar (with overdamped Stokes-viscosity kinematics and zero-API local macOS neural speech lip-sync) with live multi-agent game-theory arenas, classic interactive fiction, online reward-modulated policy-gradient plasticity (`ΔW`), and an in-page **195-tensor full-resolution Neural CT Scanner**.

It speaks **exclusively** to local Selection Calculus (`sel` / `sel2metal`) `BigBabyTalk` models over loopback HTTP (`http://127.0.0.1:8421`), with zero external LLM APIs, zero OS credential stores, and a default 31-character runtime prompt (`"You are Lily, you like to play."`).

> [!IMPORTANT]
> **Trained Tensors Required:** Kindera is the 3D avatar, multi-game arena, and Neural CT harness—it does **not** ship trained model weights in this repository. To run live dialogue, game arenas, online `ΔW` plasticity, sleep consolidation, and the 195-tensor Neural CT Scanner, you must supply a trained `.npz` tensor checkpoint (`Lily-23M`, `Big-Lily-104M`, `Bigger-Lily-202M`, or `Biggest-Lily-943.41M`) trained via **[bigbabytalk](https://github.com/tjamescouch/bigbabytalk)** and served locally on `:8421` by **[emergent-inference](https://github.com/tjamescouch/emergent-inference)** (`scripts/kindera_server.py --port 8421 --npz /path/to/trained_lily.npz`). Without trained tensors mounted on `:8421`, Kindera runs only in offline test/fallback mode.

---

## Neural CT Scanner · Full-Resolution Weight Workstation

Switch directly to the **`Scanner`** view inside the dashboard (or open **`http://localhost:5174/weights`** full-page) to inspect all **195 parameter tensors** (`943,409,152` IEEE-754 `float32` weights across `embed0.Em`, `posenc0.P`, 24 transformer blocks × 32 Twin-Cloned attention heads, `1792 × 7168` FFN matrices, biases, `out0.Wo`, plus live activation and `ΔW` plasticity buffers) streamed at native `float32` precision:

![Kindera In-Page Neural CT Scanner alongside Lily's 3D VRM Avatar](results/images/02_ct_split_vrm_avatar.png)

- **Radiology Window Width (`WW`) & Window Level (`WL`)**: Interactive `WL` / `WW` sliders, exact numeric inputs, right-drag / `Shift+drag` PACS windowing (horizontal = `WW`, vertical = `WL`), sticky clinical presets (`Standard ±3σ`, `Soft Core ±1σ`, `Micro ±0.15σ`, `Outliers ±Max`, `Excitatory`, `Inhibitory`), `W (Weights)` vs. `ΔW (Plasticity)` signal toggle, and 4 transfer LUTs (`CT Grayscale`, `Diverging Cyan–Black–Amber`, `Plasticity Crimson–Black–Emerald`, `Thermal Magma`).
- **Axial Layer Z-Slice & `1:1` Single-Head Scrubbing**: Scroll slice-by-slice with the mouse wheel (`L0 → L23`) and step across individual attention heads (`H0 → H31` at `1:1` `[56 × 1792]` resolution or `All 32 Heads Mosaic`), revealing Step-0 zero-residual HyperClone slices (`L5, L11, L17, L23`), Twin-Clone head symmetry breaking (`H0` vs. `H16`), and live `ΔW` plasticity updates.
- **Weight Intensity Histogram, 15×15 Voxel Loupe & Row Oscilloscope**: Live log-compressed weight histogram with shaded `[WL − WW/2, WL + WW/2]` transfer ramp, pixel-exact `15×15` voxel magnifier showing exact `float32` values and `z`-scores, and a 1D horizontal row cross-section waveform (`W[row, :]`).

---

## Mechanistic Interpretability Findings & 14-Plate Visual Atlas ([`results/`](results/README.md))

> [!TIP]
> **Full 14-Plate Radiology Atlas & Quantitative Tables:** See **[`results/README.md`](results/README.md)** (and [`results/images/`](results/images/)) for the complete mechanistic interpretability write-up, 34-tensor layer-by-layer measurement table, linear-algebra vs. gradient-learning derivation of HyperClone & Twin-Clone scaling, and all 14 annotated high-resolution plates.

Inspecting `Biggest-Lily-943.41M` under `Soft Core ±1σ` and `Micro ±0.15σ` radiology windows reveals crisp **geometric streaks, orthogonal quadrant seams, and low-rank outer-product plaids** caused directly by its mathematical up-projection and online plasticity rules:

1. **Cartesian `2×2` Quadrant Seams & `+896` Twin-Clone Lattice (`DM: 896 → 1792`, `L: 1024 → 2048`)**:
   - At Step 0, `Bigger-Lily-202M` is function-preservingly embedded into `943.41M` (`max |Δlogit| = 2.29 × 10⁻¹⁴` in `float64`) via `1/2`-scaled `2×2` Twin-Head/Twin-FFN block linear algebra with antisymmetric `±εU` perturbations so twin heads (`H_k` and `H_{k+16}`) cancel at Step 0 yet diverge under gradient learning. In `posenc0.P [2048 × 1792]`, this forms an exact cross-hair seam at sequence row `1024` (context extension boundary) and residual column `896` (twin width boundary), with a **`6.0×` column-norm autocorrelation spike at lag `+896`** (`r = 0.4922`).

![Positional Encodings posenc0.P showing r=1024 context seam and c=896 Twin-Clone seam](results/images/03_ct_posenc_2048_quadrant_seams.png)

2. **HyperClone Zero-Residual Expansion Blocks (`L5, L11, L17, L23`) & Twin-Paired Residual Buses**:
   - Interleaved blocks `L5, L11, L17, L23` start with live input projections (`Wq, Wk, Wv, ffn.W1`, `σ ≈ 0.0120`) and strictly zero residual outputs (`attn.Wo = 0, ffn.W2 = 0`), growing purely through post-upscale DiLoCo and Arena updates (`attn5.Wo` `σ = 0.00011` → `attn11.Wo` `0.00012` → `attn17.Wo` `0.00017` → `attn23.Wo` `0.00020`). Continuous cross-layer streaks align with `+896`-paired outlier residual bus channels: `(152, 1048)` at `+2.75σ / +2.84σ` and `(584, 1480)` at `+2.47σ / +2.31σ`.

![Final-Layer FFN Output ffn23.W2 under Plasticity Crimson-Black-Emerald and Micro 0.15 sigma](results/images/11_ct_ffn23_w2_twin_seams_plasticity.png)

3. **Rank-1 Outer-Product Plaid in Live Readout Plasticity (`out0.Wo ΔW`)**:
   - Online reward-modulated REINFORCE and Force Sleep consolidation write outer products $\Delta W = \eta R (e_{\text{tok}} - p) h_{\text{last}}^\top$ onto `out0.Wo [4096 × 1792]` (**effective stable rank `1.804`**, with **`70.32%` of total energy in the top 5 singular values**) and `ffn23.W2 [1792 × 7168]` (**effective stable rank `12.363`**). Switching the CT Scanner to `ΔW (Plasticity)` exposes razor-sharp horizontal token-row lines (rewarded strategic/dictionary words vs. inhibited out-of-dictionary tokens and premature-newline silence fouls) crossed by vertical active feature columns (`c = 1714`).

![Live Readout Plasticity out0.Wo Delta W showing Rank-1 Outer-Product Plaid](results/images/13_ct_out0_wo_delta_rank1_plaid.png)

---

## Live Multi-Game Menagerie, Foundational Game Theory & Timed Corpora

![Live Stag Hunt Game Theory Arena and 4-Panel Mechanistic Strip](results/images/01_arena_stag_hunt_plasticity.png)

Kindera pairs **voiced real-time showcase** (`Ava` for Lily, `Reed` for Sam, `Daniel` for Referee / Zork Dungeon Master, with one-click `⚖️ Silence Referee`), **scrollable cross-match dialogue history**, and **headless `⚡ Zip` batch execution** (`500` games default, or wall-clock seconds for timed corpus study) across:

1. **Foundational 2-Choice Game-Theory Ladder**: `🎯 Pure Coordination`, `🚪 Anti-Coordination`, `🦌 Stag Hunt`, `🤝 Iterated Share vs Keep` (3-round Prisoner's Dilemma with shared-brain accountability), and `🪙 4-Coin Ultimatum Split`.
2. **Lexical, Memory & Preschool Curriculum**: `🧩 Vocabulary Puzzle` (reverse dictionary backed by Princeton WordNet + system dictionary + 8,112 Faker names), `🌙 Define & Recall` (teaching across a KV-flushed Force Sleep cycle so recall comes strictly from weights), `🔀 Synonyms & Antonyms`, `🧺 Preschool Sets`, `🔢 Counting`, `📞 Telephone`, and face-to-face `💬 Sam & Lily`.
3. **Classic & Multi-Agent Worlds**: `🧭 Charades Nav`, `⚖️ Courtroom`, `🔎 Clue & Stack`, `🕵️ Deception`, `🤝 Negotiation`, `♟️ Chess` (with Sam chess-terminology and coordinate move bonuses), `🗡 Zork I` (MIT Infocom ZIL + `xyppy`), and **8 Local Study Corpora** (with `Include Code` off by default and an End-of-Run Trace Summary).

---

## Core Architecture

1. **Full `2,048`-Token (`~8,200`-Character) Incremental KV Window + Separate `Force Sleep` / `Flush KV`**:
   - Threads up to 180 waking exchanges continuously into a 3-slot zero-copy prefix-cached BPE KV buffer (`L = 2,048`), with a live-editable System Prompt and independent **`🌙 Force Sleep`** (weight consolidation to disk without losing active KV context) and **`🧹 Flush KV`** controls.
2. **Overdamped Viscous 3D VRM Harness**:
   - Continuous phase-integrated breathing, natural eye saccades, Stokes viscous-drag head/gaze kinematics (`ζ ≈ 2.47`, max `1.26°/s`), high-drag Verlet hair spring-bones, and WebAudio RMS syllable lip-sync.
3. **Bounded Online Policy-Gradient Plasticity (`ΔW`) & Unclamped Signed Scoring**:
   - Applies live reward-modulated REINFORCE updates on `out0.Wo` and `ffn{NL-1}.W2` with unclamped hybrid signed + multiplicative scoring, dictionary + Faker lexical validation, and zero-penalty GPU timeout retries.
4. **Workspace-Scoped Coding Tools (`BigBabyCode`)**:
   - `list_files`, `read_file`, `write_file`, `edit_file`, and `check_sel` (Selection Calculus `.sel` syntax & pipeline validator).

---

## Build & Run

```bash
npm install
npm run build
npm test
```

Start the local `BigBabyTalk` / `emergent-inference` loopback server with your **trained `.npz` tensor checkpoint** (`943.41M` `Biggest-Lily`, `201.94M` `Bigger-Lily`, `104M` `Big-Lily`, or `23M` `Lily`) and launch the live split-screen dashboard:

```bash
# 1. Serve your trained BigBabyTalk .npz tensors on 127.0.0.1:8421 (from emergent-inference)
python3 /path/to/emergent-inference/scripts/kindera_server.py \
  --port 8421 \
  --npz /path/to/trained_biggest_lily_943m.npz

# 2. Launch live 3D avatar + multi-game + Neural CT dashboard on http://localhost:5174
node scripts/serve-voiced-zork.mjs 5174

# 3. Optional terminal chat session (setting body port 0 so port 5174 stays untouched)
KALDERA_BODY_PORT=0 node dist/main.js --new -i
```

## License

MIT.
