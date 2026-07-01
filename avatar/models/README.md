# avatar/models/

Empty — no avatar asset configured. `AVATAR_MODEL_PATH` in `avatar/index.html` is `null`,
so the VRM loading is skipped and the avatar shows no face (dark background + HUD text
only) until a real one is chosen.

A placeholder ("Alicia Solid," a DWANGO-published VRM test avatar) was used earlier
(2026-07-01) to build and verify the VRM loading/expression/gaze/blink pipeline
end-to-end, then removed — found unsuitable on review, independent of licensing. Don't
restore it, and don't substitute another found-asset without real care: read the intent
here, not just the file format.

**What the next asset needs:**
- An original character (not a real person's likeness, not another studio's branded
  mascot) — ideally designed in VRoid Studio or similar, something actually chosen for
  Kaldera rather than grabbed as a convenient test fixture.
- VRM format, with the standard expression presets defined (happy/angry/sad/relaxed/
  surprised/aa/blink) — `avatar/index.html`'s `EXPR` table maps emotions onto these by
  name, so any conforming VRM avatar drops in with no code changes.
- Actually looked at and judged appropriate before it's wired in and left running,
  not adopted on the strength of "it was free and technically compatible."

**To wire one in:** drop the `.vrm` file at `avatar/models/<name>.vrm`, then set
`AVATAR_MODEL_PATH = "/models/<name>.vrm"` in `avatar/index.html`. Served by
`src/body-http.ts`'s `/models/<file>.vrm|.glb` route.
