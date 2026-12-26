# Kindera

**The zero-API, local 3D companion, multi-game arena, and Neural CT mechanistic-interpretability harness for [BigBabyTalk](https://github.com/tjamescouch/bigbabytalk) (`Lily-23M` → `Big-Lily-104M` → `Bigger-Lily-202M` → `Biggest-Lily-943.41M`).**

![Kindera Live Split-Screen 3D VRM Avatar, Courtroom Trial & Mechanistic Interpretability](docs/images/kindera-dashboard.png)

Kindera pairs a local Three.js / VRM 3D avatar (with overdamped Stokes-viscosity kinematics and local macOS speech lip-sync) with multi-agent game-theory and vocabulary environments, online policy-gradient plasticity (`ΔW`), and an in-page **Weight & Activation Viewer** (`/weights`).

It speaks **exclusively** to local Selection Calculus (`sel` / `sel2metal`) `BigBabyTalk` models over loopback HTTP (`http://127.0.0.1:8421`), with zero external LLM APIs, zero OS credential stores, and a default 31-character runtime prompt (`"You are Lily, you like to play."`).

> [!IMPORTANT]
> **Trained Tensors Required:** Kindera is the 3D avatar, multi-game arena, and Neural CT harness—it does **not** ship trained model weights in this repository. To run live dialogue, game arenas, online `ΔW` plasticity, sleep consolidation, and the 195-tensor Neural CT Scanner, you must supply a trained `.npz` tensor checkpoint (`Lily-23M`, `Big-Lily-104M`, `Bigger-Lily-202M`, or `Biggest-Lily-943.41M`) trained via **[bigbabytalk](https://github.com/tjamescouch/bigbabytalk)** and served locally on `:8421` by **[emergent-inference](https://github.com/tjamescouch/emergent-inference)** (`scripts/kindera_server.py --port 8421 --npz /path/to/trained_lily.npz`). Without trained tensors mounted on `:8421`, Kindera runs only in offline test/fallback mode.

---

## Weight & Activation Viewer (`/weights`)

Switch to the **`Scanner`** view inside the dashboard (or open **`http://localhost:5174/weights`** full-page) to inspect parameter tensors, live activations, and `ΔW` plasticity buffers (`embed0.Em`, `posenc0.P`, `24` transformer blocks × `32` attention heads, `1792 × 7168` FFN matrices, biases, and `out0.Wo`):

![Kindera In-Page Weight Viewer alongside Lily's 3D VRM Avatar](results/images/02_ct_split_vrm_avatar.png)

- **Window Width (`WW`) & Window Level (`WL`)**: Interactive `WL` / `WW` sliders, numeric inputs, right-drag / `Shift+drag` contrast windowing, sticky range presets (`±3σ`, `±1σ`, `±0.15σ`, `±Max`, positive-only, negative-only), `W (Weights)` vs. `ΔW (Plasticity)` signal toggle, and 4 colormaps (`Grayscale`, `Diverging Cyan–Black–Amber`, `Crimson–Black–Emerald`, `Magma`).
- **Layer & `1:1` Single-Head Scrubbing**: Step across layers (`L0 → L23`) and individual attention heads (`H0 → H31` at `1:1` `[56 × 1792]` resolution or strided `32`-head mosaic), plus an interactive **Excite / Inhibit** brush for direct weight-perturbation tests.
- **Histogram, `15×15` Voxel Magnifier & Row Trace**: Live weight histogram, `15×15` local `float32` / `z`-score readout, and 1D row cross-section trace (`W[row, :]`).

---

## Checkpoint Audit & Scaling Diagnostics ([`results/`](results/README.md))

See **[`results/README.md`](results/README.md)** for the full 18-plate checkpoint audit comparing Step-0 `202M → 943M` upscaling against DiLoCo Round 39–40 (`~640k` tokens), counterfactual `act0.attn` decomposition, 24-layer `[A B … A] → B` induction-head measurements, and online `ΔW` plasticity:

![24-Layer Output Scale Genealogy and Empirical Twin-Subspace Activation Divergence](results/images/15_genealogy_and_twin_divergence.png)

- **4-Rung Layer Genealogy & Modest Twin Divergence**: Step-0 upscaling matches the `202M` parent's `float64` logits to `2.29 × 10⁻¹⁴` (`‖h[:896] − h[896:]‖₂ / ‖h‖₂ = 0.00%`). After 39 DiLoCo rounds (`639k` tokens at `batch = 1`), all four historical scaling rungs (`23M` base, `23M→104M`, `104M→202M` including `L22`, and `202M→943M` zero-init blocks `L5, 11, 17, 23`) remain clearly stratified by output norm; final-layer twin activation divergence has reached `8.53%`, Rung-4 blocks sit at `~1%–1.6%` of Rung-1 output norm, and held-out prose cross-entropy (`0.3764` vs. `0.3626` nats/char at Step 0) has not yet overtaken the `202M` parent.
- **Online `ΔW` & Null Channel-Knockout Control**: Online REINFORCE + sleep updates on `out0.Wo` (`stable rank = 1.80`, `70.3%` top-5 singular-value energy) are dominated by `token_id = 10` (`'\n'`, `1.75×` any word token), reflecting premature-stop/silence shaping rather than strategic game equilibrium; causal knockout of the highest-norm twin channel pair `(152, 1048)` produces `KL = 0.00250` nats vs. `0.00247 ± 0.00196` nats across 24 random twin pairs (`z = +0.014σ`, null result).

![Held-Out Prose Loss Trajectory vs 202M Parent and Causal Channel-Knockout Null Distribution](results/images/16_heldout_loss_and_channel_ablation.png)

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
