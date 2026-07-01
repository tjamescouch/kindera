# avatar/models/

Empty by default — Kaldera ships with a built-in fallback face (original, geometric,
authored directly in `avatar/index.html`'s code, no external asset) and needs nothing
here to work. Drop a VRM mesh in and set `KALDERA_AVATAR_MODEL` to switch faces — see
`avatar/MESH_INTERFACE.md` for the full contract a mesh needs to satisfy.

A placeholder ("Alicia Solid," a DWANGO-published VRM test avatar) was used earlier
(2026-07-01) to build and verify the VRM loading/expression/gaze/blink pipeline
end-to-end, then removed — found unsuitable on review, independent of licensing. Don't
restore it, and don't substitute another found-asset without real care: read the intent
in `MESH_INTERFACE.md`'s "Choosing a mesh" section, not just the file format.

**To wire a mesh in:** drop the `.vrm` file at `avatar/models/<name>.vrm`, then set
`KALDERA_AVATAR_MODEL=<name>.vrm` in the environment before starting Kaldera. No source
edits needed — `avatar/index.html` fetches `/config` (served by `src/body-http.ts`,
which reads the env var) to find it. If unset or the load fails, the built-in face
keeps rendering.
