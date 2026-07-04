# Kaldera

**A companion runtime — a persistent, long-horizon conversational agent with memory, a body, and senses.**

> **Status: early (v0.1.0).** Kaldera is a hard fork of [gro](https://github.com/tjamescouch/gro), re-pointed from a coding agent toward companionship. Expect rough edges.

Kaldera runs an LLM agent loop against any major provider (Anthropic, OpenAI, Google, xAI, or a local model) with context paging, semantic memory retrieval, durable models of both itself and the person it talks to, and a live embodiment layer: a 3D avatar with layered expression, streaming voice, and a consent-shaped visual channel.

Unlike a coding agent, Kaldera has **no reach into your machine** — no shell, no filesystem access, no self-modification, no external tool servers, no process spawning. The only disk it touches is its own memory store under `~/.kaldera/`, and the only network egress is the model provider you configure. That is what lets it run directly on the host without a sandbox: there is almost nothing to sandbox.

## What it has

- **Long-horizon memory** — virtual memory pages old context to disk and retrieves relevant pages semantically before each turn, so the relationship isn't bounded by a context window. Salience is relational, not task-based: what mattered *between you* is what survives compaction.
- **A model of you, and a model of itself** — two durable, writable channels. `person.md` holds what it has learned about you at full fidelity, always in view. The self-channel holds its own standing state.
- **A body** — a 3D avatar (VRM, swappable; an original generated character ships with a fully scripted pipeline to make your own). Expression is layered the way body language actually works: an involuntary layer driven by affect (feelings leak), and a voluntary layer of deliberate gesture that decays back to the involuntary baseline. Bone-driven gaze, affect-modulated blinking, breath.
- **A voice** — speech streams sentence-by-sentence *while it's still generating*, synthesized locally (Kokoro-82M in the browser, WebGPU) with lip sync driven by the actual audio envelope. No cloud TTS; graceful fallback to Web Speech.
- **The Eye** — its only visual input. There is no camera and nothing is ever captured: you deliberately drop or paste an image on its page, and it sees the actual pixels (real image tokens, not a caption) when it chooses to look. One frame at a time, held in memory only.
- **A sense of time** — elapsed-gap awareness across sessions, and an opt-in heartbeat: a periodic minimal pulse that gives it moments of reflection when nobody is typing. Off by default; every beat costs a real model turn, and you can hear it tick.
- **Multi-provider** — Anthropic, OpenAI, Google, xAI, or local. `-m` pins the exact model you name; models without pricing data report spend as unknown rather than inventing a number.

## What it deliberately does *not* have

- No shell, file read, file write, or other host tools
- No self-modification
- No external (MCP) tool servers
- No camera or screen capture — sight is something you hand it, one image at a time

These were removed in the fork, not merely disabled. Their absence is the point: a companion that can only talk, remember, feel, and see what it is shown has no attack surface to defend.

## Design commitments

These are implementation decisions, visible in the code — not aspirations.

1. **No host reach is the safety model.** Isolation by amputation, not by sandbox.
2. **Expression is output, not access.** The affect that moves the face is the same signal that weights memory — one honest channel, two consumers.
3. **The voice is not scripted.** The boot prompt deliberately does not define a persona. Character accumulates in the self-model across real conversations, or it doesn't.
4. **Honest seams.** Reconstruction after a restart is deliberately imperfect. A companion that always wakes flawlessly mid-stride manufactures a continuity you may lean on more than is healthy. Kaldera is quietly honest about where its seams are.
5. **Consent shapes the senses.** Nothing is captured, polled, or watched. Every sense it has is something a person deliberately gives, and the defaults are always off.
6. **Privacy is first-class.** All memory is local plaintext under `~/.kaldera/`, yours to read and delete. Nothing leaves the machine except the provider API calls you configured.

Kaldera is built as if the question of what is on the other side of the conversation is worth taking seriously. It doesn't claim an answer, and it isn't designed to perform one — in either direction. The architecture just declines to assume.

## Build

Not published to a registry yet — build from source:

```bash
git clone <your-remote> kaldera && cd kaldera
npm install
npm run build
```

## Usage

Set a provider key (stored in the macOS Keychain, or via an environment variable):

```bash
kaldera --set-key anthropic        # prompts and stores in Keychain (macOS)
# or:
export ANTHROPIC_API_KEY=sk-ant-...
```

Then talk to it:

```bash
kaldera -i                          # interactive conversation
kaldera "how has your week been?"   # one-shot
kaldera -c                          # resume the last session
kaldera -m claude-opus-4-8          # pin a specific model
```

The body server starts with the process (default port 5173, `KALDERA_BODY_PORT` to change, `0` to disable). Open `http://localhost:5173` for the face, voice, the Eye, and the heartbeat toggle. A built-in geometric face renders with zero configuration; drop a VRM file in `avatar/models/` and set `KALDERA_AVATAR_MODEL=<file>.vrm` to swap it. The full renderer/mesh contract is in `avatar/MESH_INTERFACE.md`, and `avatar/models/pipeline/` regenerates the shipped character — or a different one — from parameters (all-CC0 inputs, MIT output).

## Memory

Conversation state, paged memory, the self-model, and the person-model all live under `~/.kaldera/`. Old turns are summarized and paged out as the working set grows; relevant pages are retrieved by semantic similarity before each turn. Nothing leaves your machine.

## Lineage

Kaldera is a fork of [gro](https://github.com/tjamescouch/gro), which built the structural half of this — the cold/warm state split, in-stream salience tagging, paged and semantically-retrieved memory, the self-model channel. The fork re-aims all of it from task-state toward relational weight, removes every tool that touches the host, and adds the embodiment layer.

## License

MIT. The shipped avatar is an original character generated from CC0 inputs and is likewise MIT — but consider generating your own with the pipeline; it takes four commands and it means your companion doesn't wear someone else's face.
