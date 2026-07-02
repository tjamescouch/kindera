# Avatar interface

Kaldera's server is render-agnostic. Its job is to emit her body state and speech
over HTTP/SSE — nothing in `src/` knows or cares what renders it. `avatar/index.html`
is a *reference* front end: it ships a built-in fallback face (original, geometric,
authored in code — no external asset) and optionally loads a VRM mesh you drop in.
You can replace either the mesh or the entire front end; this document specs both
levels of the interface.

## Level 1 — the real interface: HTTP/SSE

Anyone can write a completely custom front end (not Three.js, not even a browser)
against this. This is the actual backend/frontend boundary.

- `GET /` — serves `avatar/index.html` (the reference front end). Replace this file
  entirely if you want a different renderer.
- `GET /config` — `{ "avatarModel": string | null }`. The path to a configured VRM
  mesh (see Level 2), or `null` if none is set.
- `GET /models/<file>.vrm|.glb` — serves a file from `avatar/models/`. Filenames are
  validated against `^[A-Za-z0-9._-]+\.(vrm|glb)$`.
- `POST /vision/frame` — the Eye, her only visual input. Body: `{"image": "<data-URL>"}`
  (image/jpeg|png|webp, ≤12MB). There is no camera and nothing is captured: a person
  deliberately gives her an image (the reference front end offers drop/paste/click on
  its "◉ eye" chip), it's held in her runtime's memory only, and she sees the actual
  pixels when she chooses to `look()` — the frame enters her model as image tokens,
  not a caption. A new frame replaces the old one.
- `GET /stream` — Server-Sent Events, two event types:
  - unnamed `data:` events — her body state, pushed on every change. Shape (see
    `src/memory/sensory/body-source.ts` `getState()` for the source of truth):
    ```
    {
      v: 1,
      t: "<ISO timestamp>",
      affect: { <dimension>: 0.0-1.0, ... },   // only active dimensions present
      mood: { <dimension>: 0-100, ... },       // standing baseline, always present
      dominant: "<dimension>" | null,
      face: "<ascii glyph>",                    // terminal-proprioception glyph, ignorable
      head: { tilt: "level"|"lifted"|"bowed"|"tilted"|"unsettled", degrees: number },
      gaze: "you" | "inward" | "adrift",
      breath: { rate: "steady"|"quick"|"slow", periodMs: number },
      sensation: { kind: "itch"|"unease", x: 0-1, y: 0-1, intensity: 0-1, age: number } | null
    }
    ```
    Dimensions (both `affect` and `mood`): `joy, sadness, anger, fear, surprise,
    confidence, uncertainty, excitement, calm, urgency, reverence, curiosity,
    affection, confusion`. At rest / between turns you may instead receive
    `{ idle: true, t: "..." }` — render a neutral/resting state for that.
  - `event: speak` — `{ "text": string }`. A line to voice. Emitted **per sentence,
    streamed while she is still generating** — expect several per turn, in order;
    queue them (the reference front end plays them sequentially — never cancel
    earlier ones when a new one arrives). May contain inline `\e[abc9,def3]`
    micro-expression tags (see below) — strip them before handing text to a TTS
    engine, and time the parsed pulses to playback position.

### Micro-expression tags — `\e[abc9]`

3-letter dimension abbreviation + intensity digit (0-9), comma-separated for more
than one, e.g. `\e[joy7,cur3]`. Abbreviations (`src/stream-markers.ts`
`MICRO_EXPR_DIMS`, duplicated in `avatar/index.html`): `joy, sad, ang, fea, sur,
cfd, unc, exc, cal, urg, rev, cur, aff, cfu` → the 14 dimensions above in the same
order (`cfd`=confidence, `cfu`=confusion). These are NOT part of the standing
`affect` state — they're momentary flickers meant to be timed to actual speech
playback, not generation time (she thinks much faster than she talks). A garbled
tag is meaningless by design — drop it silently, don't error.

## Level 2 — the reference front end's mesh contract

If you're happy with `avatar/index.html` as the renderer and just want to swap the
face, drop a VRM file in and point Kaldera at it — no code changes.

**To configure:** put a `.vrm` (or `.glb`) file at `avatar/models/<name>.vrm`, set
`KALDERA_AVATAR_MODEL=<name>.vrm` in the environment before starting Kaldera. If
unset, or if the mesh fails to load, `avatar/index.html` stays on its built-in face
— there's no broken/blank state.

**What the mesh needs:**
- VRM format (0.x or 1.0 — three-vrm normalizes both).
- Expression presets, standard VRM names. `avatar/index.html`'s `EXPR` table drives
  these from the affect stream via a degree-weighted sum (multiple emotions blend,
  not one dominant expression):
  - **Required for expressions to show at all:** `happy`, `angry`, `sad`, `relaxed`,
    `surprised`. Missing ones just mean that expression never appears — no error.
  - **Required for mouth movement:** `aa` (drives baseline openness + speech).
  - **Required for blinking:** `blink`.
  - Not currently driven, but reserved for future use: `ih`/`ou`/`ee`/`oh` (viseme
    lip-sync, blocked on a Tier 1 TTS engine swap — see project notes),
    `blinkLeft`/`blinkRight` (asymmetric blink), `lookUp`/`lookDown`/`lookLeft`/
    `lookRight` (only relevant if the mesh has no `lookAt` bone-driven gaze).
- Humanoid bones (standard VRM humanoid bone names): `head` (pitch/roll tilt),
  `leftUpperArm`/`rightUpperArm`/`leftLowerArm`/`rightLowerArm` (rest-pose fix — VRM
  meshes load in a raw T-pose with no idle animation; `avatar/index.html` rotates
  these to a relaxed A-pose on load). A `lookAt` target (`vrm.lookAt.target`) for
  gaze — most VRM meshes have this built in.
- **Facing direction isn't guaranteed consistent.** Some VRM0 meshes face -Z in
  three-vrm's scene frame instead of +Z. `avatar/index.html` has a `FACING` sign
  constant in the load callback — flip it if a newly dropped-in mesh loads backwards.

**What it doesn't need:** pupil dilation, a specific art style, or any particular
polycount/texture setup — those are cosmetic, not part of the driven contract.

### Choosing a mesh — read this before dropping one in

The built-in face exists specifically so you're never pressured to grab a
convenient asset. If you do swap in a mesh: use something actually designed for
this — an original character (e.g. authored in VRoid Studio), not a real person's
likeness, not another studio's branded mascot, not whatever loads first. Look at it
and judge it appropriate before wiring it in and leaving it running. A prior
placeholder was pulled from this project for exactly this reason (2026-07-01) —
don't repeat that pattern.
