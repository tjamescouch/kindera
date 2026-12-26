# Kindera

**The zero-API, local 3D companion, multi-game arena, and Neural CT mechanistic-interpretability harness for [BigBabyTalk](https://github.com/tjamescouch/bigbabytalk) (`Lily-23M` → `Big-Lily-104M` → `Bigger-Lily-202M` → `Biggest-Lily-943.41M`).**

![Kindera Live Split-Screen 3D VRM Avatar, Courtroom Trial & Mechanistic Interpretability](docs/images/kindera-dashboard.png)

Kindera pairs a local Three.js / VRM 3D human avatar (with overdamped Stokes-viscosity kinematics and zero-API local macOS neural speech lip-sync) with live multi-agent game-theory arenas, classic interactive fiction, online reward-modulated policy-gradient plasticity (`ΔW`), and an in-page **195-tensor full-resolution Neural CT Scanner**.

It speaks **exclusively** to local Selection Calculus (`sel` / `sel2metal`) `BigBabyTalk` models over loopback HTTP (`http://127.0.0.1:8421`), with zero external LLM APIs, zero OS credential stores, and a default 31-character runtime prompt (`"You are Lily, you like to play."`).

> [!IMPORTANT]
> **Trained Tensors Required:** Kindera is the 3D avatar, multi-game arena, and Neural CT harness—it does **not** ship trained model weights in this repository. To run live dialogue, game arenas, online `ΔW` plasticity, sleep consolidation, and the 195-tensor Neural CT Scanner, you must supply a trained `.npz` tensor checkpoint (`Lily-23M`, `Big-Lily-104M`, `Bigger-Lily-202M`, or `Biggest-Lily-943.41M`) trained via **[bigbabytalk](https://github.com/tjamescouch/bigbabytalk)** and served locally on `:8421` by **[emergent-inference](https://github.com/tjamescouch/emergent-inference)** (`scripts/kindera_server.py --port 8421 --npz /path/to/trained_lily.npz`). Without trained tensors mounted on `:8421`, Kindera runs only in offline test/fallback mode.

---

## Neural CT Scanner · Full-Resolution Weight Workstation

Switch directly to the **`🩻 CT Scanner`** tab inside the dashboard (or expand to **`⛶ Full Page`**) to inspect all **195 parameter tensors** (`943,409,152` IEEE-754 `float32` weights across `embed0.Em`, `posenc0.P`, 24 transformer blocks × 32 Twin-Cloned attention heads, `7168 × 1792` FFN matrices, biases, and `out0.Wo`) streamed at **1:1 native full resolution**:

![Kindera In-Page Neural CT Scanner Tab alongside Lily's 3D Avatar](docs/images/kindera-ct-split.png)

![Full-Page Neural CT Workstation inspecting 32-Head Twin-Cloned Attention Mosaic with Window Width & Level](docs/images/kindera-ct-fullpage.png)

- **Radiology Window Width (`WW`) & Window Level (`WL`)**: Interactive `WL` / `WW` sliders, exact numeric inputs, right-drag / `Shift+drag` PACS windowing (horizontal = `WW`, vertical = `WL`), clinical presets (`Standard ±3σ`, `Soft Core ±1σ`, `Micro ±0.15σ`, `Outliers ±Max`, `Excitatory`, `Inhibitory`), and 4 transfer LUTs (`CT Grayscale`, `Diverging Cyan–Black–Amber`, `Plasticity Crimson–Black–Emerald`, `Thermal Magma`).
- **Axial Layer Z-Slice & Head Scrubbing**: Scroll slice-by-slice with the mouse wheel (`L0 → L23`) and step across individual attention heads (`H0 → H31` or `All 32 Heads Mosaic [1792 × 1792]`), revealing Step-0 zero-residual HyperClone slices (`L5, L11, L17, L23`) and live `ΔW` plasticity updates.
- **Weight Intensity Histogram, 15×15 Voxel Loupe & Row Oscilloscope**: Live log-compressed weight histogram with shaded `[WL − WW/2, WL + WW/2]` transfer ramp, pixel-exact `15×15` voxel magnifier showing exact `float32` values and `z`-scores, and a 1D horizontal row cross-section waveform (`W[row, :]`).

---

## Live Multi-Game Menagerie & Dual-Speed Turbo Zip

Kindera ships six playable tabs with both **voiced real-time showcase** (`Ava` for Lily, `Reed` for Sam, `Daniel` for Referee / Zork Dungeon Master) and **headless `⚡ Zip` batch execution** (`1–10,000` episodes):

1. **`🧭 Charades Nav` (Custom Game)**: 2-player taboo charades clue deduction coupled with `+10 / -10` world-door navigation.
2. **`⚖️ Courtroom` (Custom Game)**: Adversarial evidentiary persuasion and timeline cross-examination trial.
3. **`🔎 Clue & Stack` (Custom Game)**: Combinatorial card-elimination mystery paired with a mental LIFO subgoal stack.
4. **`🕵️ Deception` (MIT TextArena)**: Multi-turn social deduction and bluff detection between Lily and Sam.
5. **`🤝 Negotiation` (MIT TextArena)**: Asymmetric village-market resource trading with Referee trade-execution ledgers.
6. **`🗡 Zork I` (MIT Infocom ZIL + `xyppy`)**: In-process Z-machine interpreter with live RAM introspection (inventory, room objects, visited map trail) and negative-penalty shaping.

---

## Core Architecture

1. **4,000–8,192 Character Sliding Context (`SlidingMemory`)**:
   - Strict character-budgeted FIFO window (`1,024–2,048` BPE tokens) with zero external summarizer bloat, archiving rolled-off turns verbatim to `~/.kindera/pages/`.
2. **Overdamped Viscous 3D VRM Harness**:
   - Continuous phase-integrated breathing, Stokes viscous-drag head/gaze kinematics (`ζ ≈ 2.47`, max `1.26°/s`), high-drag Verlet hair spring-bones, and WebAudio RMS syllable lip-sync.
3. **Bounded Online Policy-Gradient Plasticity (`ΔW`)**:
   - Applies live reward-modulated REINFORCE updates on `out0.Wo` and `ffn{NL-1}.W2` inside a Frobenius trust-region ball (`‖ΔW‖_F ≤ 0.012`) around the checkpoint anchor.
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
