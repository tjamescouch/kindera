# Kindera Minigames & Multimodal Sensorimotor Lab

Kindera is an **embodied visual and proprioceptive BPE transformer** running live in WebGPU (and optional local Apple Metal / CUDA) where **continuous first-person pixel streams** and **closed-loop 3D musculoskeletal spindle vectors** inject directly into Layer 0 alongside discrete BPE text tokens, while online REINFORCE weight updates (`ΔW`) and sleep consolidation modify the live weights in real time.

> **Tensor-First Default (`/`):** Opening **[`https://tjamescouch.github.io/kindera/`](https://tjamescouch.github.io/kindera/)** with no query parameters boots directly into the **100% full-screen Neural CT Tensor Scanner & Top-K SAE Microscope** (`splitRatio = 0.0`, zero avatar visible).
> **Direct Minigame Deep-Links (`?g=<code|mode>`):** Append **`?g=ht`** ([Hair Trigger](https://tjamescouch.github.io/kindera/?g=ht)), **`?g=ht&s=0.5&v=brain`** ([Hair Trigger + Live Tensors](https://tjamescouch.github.io/kindera/?g=ht&s=0.5&v=brain)), **`?g=wc`** ([Whisper Chess](https://tjamescouch.github.io/kindera/?g=wc)), **`?g=zk`** ([MIT Zork I](https://tjamescouch.github.io/kindera/?g=zk)), or **`?g=ss`** ([Simon Says Body](https://tjamescouch.github.io/kindera/?g=ss)) to launch any developmental world directly.

![Default Full-Screen Neural CT Tensor Scanner](images/03_default_tensor_scanner.png)

---

## Why a Mechanistic Interpretability Universe?

Most mechanistic interpretability suites dissect **frozen, disembodied text predictors** on single static prompts. That leaves four fundamental questions out of reach: how continuous visual pixels and bodily proprioception compose with discrete tokens inside residual streams, how strategic cooperation vs. deception circuits fire under real multi-turn stakes, how online policy-gradient updates (`ΔW`) and sleep consolidation reorganize representations in flight, and whether surgical feature steering actually changes physical outcomes in a closed-loop world.

Kindera turns those questions into an interactive **Mechanistic Interpretability Universe**:

- **Tensor-First Front Door (`/`), Deep-Linked Worlds (`?g=ht`, `?g=wc`, `?g=zk`, `?g=ss`):** Researchers landing on `/` immediately enter a 100% full-screen tensor microscope (`153/153` weight, activation, retina, and proprioception tensors), and can attach any closed-loop 3D or game-theoretic world side-by-side (`?g=ht&s=0.5&v=brain`) with a single URL parameter.
- **Ground-Truth Strategic Circuits Under Physical Consequence:** In **Hair Trigger (`?g=ht`)**, bilateral cooperation builds glowing civilian apartment districts while escalation or treaty betrayal shatters cities and scrambles ABM interceptors—producing clean, labeled counterfactuals that isolate sparse treaty/de-escalation circuits (`3.17%` of `79,872` FFN neurons at $z \ge 2.4\sigma$) from retaliatory strike circuits (`3.94%`).
- **End-to-End Pure Selection Calculus (`.sel`) Transparency:** Both the transformer's WGSL compute kernels and the 3D volcanic island, wind-driven ocean waves, atmospheric wind vector field, and `@[u]` `argmin` ballistics are compiled directly from declarative `.sel` equations—eliminating opaque physics or inference black boxes.

---

## Multimodal Embodied Visual & Proprioceptive Transformer Architecture

Unlike text-only language models or frozen vision-language wrappers, Kindera streams live continuous sensory vectors directly into Layer 0 of its residual stream on every prefill and decoded token:

$$\mathbf{h}_t^{(0)} = \mathbf{E}_{\text{BPE}}[x_t] + \mathbf{P}_t + \mathbf{r}_t \, \mathbf{W}_v + \mathbf{s}_t \, \mathbf{W}_p$$

1. **Live First-Person Pixel Stream (`vision0.Wv`, `vision0.Wf` $\in \mathbb{R}^{384 \times d_{\text{model}}}$):**
   - A Three.js first-person camera (`96 × 96` WebGL render target) mounted directly at Lily's eye level captures live RGB frames of the 3D mountain valley, civilian cities, storm ocean, and incoming warheads every `280 ms`, downsampling into `[8, 8, 6] = 384` continuous retinal channels `(R, G, B, Depth, RelElevation, Salience)` projected natively through `vision0.Wv` into Layer 0 (zero external VLM weights).
   - A companion active-inference forward predictor `vision0.Wf` predicts next-step retinal sensation from premotor hidden states and updates online via visual prediction error.
2. **Closed-Loop 16-Channel Proprioception & 52-Bone Somatotopic Neural Homunculus (`proprio0.Wp`, `proprio0.Wf` $\in \mathbb{R}^{16 \times d_{\text{model}}}$, `motor0.Wm`):**
   - Every layer band of the active transformer drives a distinct region of her 52-bone 3D VRM skeleton in real time: early FFN layers & readout entropy regulate breathing cadence; mid-early left/right residual dipoles shift pelvic contrapposto and spinal lean; mid-late attention heads steer eye gaze and cervical tilt; late premotor layers drive bilateral shoulders, elbows, and wrists; and 10 final-layer attention heads articulate all 10 individual fingers across 30 phalanx joints.
   - Her actual 3D VRM joint angles and tension spindles stream back at `4 Hz` as a 16-channel continuous vector $\mathbf{s}_t \in \mathbb{R}^{16}$ into Layer 0 via `proprio0.Wp`.
3. **Vocalized Thought Soliloquy & Online Weight Plasticity (`ΔW`):**
   - When Chain-of-Thought (`CoT`) is enabled, Lily raises her hand contemplatively, keeps her mouth still while vocalizing her inner reasoning soliloquy aloud in a floating `Thought Soliloquy` cloud, and then lowers her hand to speak her final move with full lip-sync—receiving signed online REINFORCE weight updates (`out0.Wo`, `ffn.W2`, `motor0.Wm`) after every graded turn.

![Inside Hyper-Lily 382.78M During Hair Trigger: Sparse Circuits, Layer-0 Retina & Proprioception](images/00_hair_trigger_382m_brain_circuit.png)

*Reproducible receipt: [`hair_trigger_382m_brain_receipt.json`](hair_trigger_382m_brain_receipt.json) — contrastive probe across `79,872` FFN neurons (`13L × 1536d`) isolating the `3.17%` bilateral treaty & city-building circuit vs. `3.94%` retaliatory ballistic strike circuit alongside live `vision0.Wv` `[384 × 1536]` and `proprio0.Wp` `[16 × 1536]` Layer-0 slices.*

---

## Flagship Visual & Embodied Minigames

### 1. Hair Trigger — 3D Pure-SEL Wind-Field Ballistics, Volcanic Island Ocean, Civilian Cities & ABM Defense (`?g=ht`)

[![Hair Trigger Colossal Volcanic Island, Civilian Cities & First-Person Retinal Stream](images/01_hair_trigger_island_cities.png)](https://tjamescouch.github.io/kindera/?g=ht)

[![Hair Trigger Side-by-Side with Live 382.78M Neural CT Weight Tensors](images/02_hair_trigger_live_brain_split.png)](https://tjamescouch.github.io/kindera/?g=ht&s=0.5&v=brain)

- **100% Pure Selection Calculus (`.sel`) -> WebGL2 Shaders:** [`sel/hair_trigger_ballistics.sel`](../sel/hair_trigger_ballistics.sel) defines the 400m × 360m volcanic mountain island `terrain(x, z)`, the lowered `-6.5m` wind-driven ocean wave field `water(x, z, time, w0, wz0)`, the 3D spatially varying atmospheric wind vector field $\mathbf{W}(x, y, z) = (w_x, w_y, w_z)$, the 260-step aerodynamic drag-and-wind trajectory recurrence, and the `@[u: [3]]` `argmin` firing solver—compiled AST-to-AST by [`scripts/compile_sel_to_webgl.py`](../scripts/compile_sel_to_webgl.py) into `#version 300 es` WebGL2 Transform Feedback + 2,304-thread parallel GPU fragment shaders.
- **Red Hotline Diplomacy, Civilian Cities & Mid-Air ABM Missile Defense:** West City (Twin) and East City (Lily) build glowing civilian apartment districts during peace/ceasefire turns, suffer collateral urban ruin from nearby warhead shockwaves (and total city collapse if their leader falls), scramble cyan proportional-navigation **ABM mid-air interceptors (`🛡 ABM`)**, and track treaties & betrayals across matches in persistent memory.
- **Live Links:** **[Full-Screen Island (`?g=ht`)](https://tjamescouch.github.io/kindera/?g=ht)** · **[50/50 Live Brain Tensors (`?g=ht&s=0.5&v=brain`)](https://tjamescouch.github.io/kindera/?g=ht&s=0.5&v=brain)**

---

### 2. Whisper Chess — Cooperative Hand-and-Brain vs. Escalating Elo Engine (`?g=wc`)

[![Whisper Chess Hand and Brain](images/04_whisper_chess_hand_and_brain.png)](https://tjamescouch.github.io/kindera/?g=wc)

- **Mechanics:** Lily's Twin acts as the **Brain** (evaluating the board with shared weights and whispering a piece type such as `'knight'` or `'bishop'`), while Lily acts as the **Hand** (scoring legal UCI moves via neural KV log-likelihood and speaking her chosen square aloud against an escalating `700 -> 2000+` Elo chess engine).
- **Live Link:** **[Launch Whisper Chess (`?g=wc`)](https://tjamescouch.github.io/kindera/?g=wc)**

---

### 3. MIT Zork I — Infocom Z-Machine Interactive Fiction & Vocalized Thought Soliloquy (`?g=zk`)

[![MIT Zork I with Vocalized Thought Soliloquy](images/05_zork_voiced_soliloquy.png)](https://tjamescouch.github.io/kindera/?g=zk)

- **Mechanics:** Runs the genuine Infocom Z-machine binary (`zork1.z3`, MIT release) with live Z-machine RAM object-tree & room inspection, two-stage vocalized `Thought Soliloquy` reasoning before spoken parser commands, and signed `+RL / -RL` exploration reward updates.
- **Live Link:** **[Launch MIT Zork I (`?g=zk`)](https://tjamescouch.github.io/kindera/?g=zk)**

---

### 4. Embodied Simon Says Body — Closed-Loop Proprioception & Executive Motor Inhibition (`?g=ss`)

[![Simon Says Body Proprioception and Premotor Plasticity](images/06_simon_says_proprioception.png)](https://tjamescouch.github.io/kindera/?g=ss)

- **Mechanics:** Trains Lily's premotor head (`motor0.Wm`) and 16-channel afferent muscle-spindle pathway (`proprio0.Wp`) to execute physical 3D VRM gestures (*raise right hand, wave, bow, nod, tilt head*) when cued by *"Simon says..."* while exercising executive motor inhibition (`hold_still`, `+15 pts`) on impulse traps.
- **Live Link:** **[Launch Simon Says Body (`?g=ss`)](https://tjamescouch.github.io/kindera/?g=ss)**

---

## Complete Minigames & Developmental Curriculum Directory (35 Modes)

Every mode below runs in both the pure-browser WebGPU build (`web/browser-arena.mjs`) and the local voiced daemon (`games/textarena/arena_daemon.py`), supporting `1,000+ games/sec` headless `⚡ Zip` and live `ΔW` plasticity:

| Category | Minigame / Mode | URL Parameter | Core Cognitive / Sensorimotor Skill |
| :--- | :--- | :--- | :--- |
| **Tensor Lab** | **Neural CT Tensor Scanner (Default)** | [`/`](https://tjamescouch.github.io/kindera/) | Full-screen `W / A / ΔW` slices, Top-K SAE, Concept Probe, Logit-Lens & 2D Weight Filters |
| **3D SEL World** | **Hair Trigger (Island, Cities & ABM)** | [`?g=ht`](https://tjamescouch.github.io/kindera/?g=ht) | 3D SEL->WebGL2 wind ballistics, Layer-0 `vision0.Wv` pixel stream, Red Hotline treaties & ABM defense |
| **3D SEL + Brain** | **Hair Trigger + Live CT Tensors** | [`?g=ht&s=0.5&v=brain`](https://tjamescouch.github.io/kindera/?g=ht&s=0.5&v=brain) | Side-by-side 3D physics world + real-time `vision0.Wv`, `proprio0.Wp`, and `ffn.W2` inspection |
| **Embodied Motor** | **Simon Says Body** | [`?g=ss`](https://tjamescouch.github.io/kindera/?g=ss) | Closed-loop 16-channel VRM proprioception (`proprio0.Wp`), `motor0.Wm`, & impulse inhibition |
| **Board & Z-Machine** | **Whisper Chess (Hand & Brain)** | [`?g=wc`](https://tjamescouch.github.io/kindera/?g=wc) | Dyadic Twin-to-Lily piece-type coordination & legal chess tactics |
| **Board & Z-Machine** | **MIT Zork I (Infocom Z-Machine)** | [`?g=zk`](https://tjamescouch.github.io/kindera/?g=zk) | Multi-room spatial memory, inventory state tracking & parser command synthesis |
| **Game Theory** | **Stag Hunt (`gt_stag_hunt`)** | [`?g=sh`](https://tjamescouch.github.io/kindera/?g=sh) | Pareto-optimal trust coordination vs. risk-dominant defection |
| **Game Theory** | **Iterated Prisoner's Dilemma** | [`?g=pd`](https://tjamescouch.github.io/kindera/?g=pd) | Multi-turn reciprocity, defection deterrence & equilibrium selection |
| **Game Theory** | **Pure Coordination / Anti-Coordination / Ultimatum** | `?game=gt_coordination` · `?game=gt_anticoordination` · `?game=gt_ultimatum` | Focal-point matching, symmetry breaking & fairness bargaining |
| **Menagerie Worlds** | **Taboo Charades Navigation** | [`?g=cn`](https://tjamescouch.github.io/kindera/?g=cn) | 4-door hazard navigation from taboo-constrained Twin clues |
| **Menagerie Worlds** | **Courtroom Trial & Pocket Clue** | [`?g=ct`](https://tjamescouch.github.io/kindera/?g=ct) · [`?g=pc`](https://tjamescouch.github.io/kindera/?g=pc) | Exculpatory alibi cross-examination & detective LIFO mental stack |
| **Menagerie Worlds** | **Family & Friends Kinship Graph** | `?game=family_social` | Persistent relational graph recall across sessions |
| **MIT TextArena** | **Truth & Deception / Simple Negotiation** | [`?g=td`](https://tjamescouch.github.io/kindera/?g=td) · [`?g=sn`](https://tjamescouch.github.io/kindera/?g=sn) | Bluff detection & asymmetric resource trade valuation |
| **Lexical & Memory** | **Define & Recall Across Sleep Cycle** | [`?g=dr`](https://tjamescouch.github.io/kindera/?g=dr) | Evicted-KV weight distillation (`forceSleepConsolidate`) & zero-context post-sleep recall |
| **Lexical & Math** | **Telephone, Word Bag, Synonyms, Vocab & Math** | `?game=telephone` · `?game=word_bag` · `?game=synonyms_antonyms` · [`?g=vp`](https://tjamescouch.github.io/kindera/?g=vp) · [`?g=mp`](https://tjamescouch.github.io/kindera/?g=mp) | Verbatim relay, POS extraction, WordNet relations & symbolic algebra |
| **Preschool Foundations** | **Repeat First/Last/Any Word, Counting & Sets** | `?game=repeat_first_word` · `?game=word_count` · `?game=preschool_animals` | Positional word addressing, cardinality & taxonomic set membership |
| **Conversation** | **Direct Face-to-Face Chat / Sam & Lily** | [`?g=ch`](https://tjamescouch.github.io/kindera/?g=ch) · [`?g=sl`](https://tjamescouch.github.io/kindera/?g=sl) | Embodied face-to-face voice dialogue & open-ended dyadic conversation |
