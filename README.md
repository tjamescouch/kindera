# Kaldera

**A companion runtime — a persistent, long-horizon conversational agent with a memory that survives across sessions.**

> **Status: early (v0.1.0).** Kaldera is a hard fork of [gro](https://github.com/tjamescouch/gro), re-pointed from a coding agent toward companionship. Expect rough edges.

Kaldera runs an LLM agent loop against any major provider (Anthropic, OpenAI, Google, xAI, or a local model) with automatic context paging, semantic memory retrieval, a self-model channel, and avatar/affect output markers.

Unlike a coding agent, Kaldera has **no reach into your machine** — no shell, no filesystem access, no self-modification, no external tool servers. The only disk it touches is its own memory store under `~/.kaldera/`. That is what lets it run directly on the host without a sandbox: there is almost nothing to sandbox.

## What it has

- **Long-horizon memory** — virtual memory pages old context to disk and retrieves the relevant pages semantically before each turn, so conversation isn't bounded by the context window.
- **A self-model** — a writable channel where Kaldera maintains its own standing state.
- **Affect & avatar markers** — emits emotion/expression signals in-stream (drives an animated avatar; the same signal is meant to weight what it remembers).
- **Multi-provider** — Anthropic (default), OpenAI, Google, xAI, or local.

## What it deliberately does *not* have

- No shell, file read, file write, or other host tools
- No self-modification
- No external (MCP) tool servers

These were removed in the fork. Their absence is the whole point: a companion that can only talk, remember, and feel has no attack surface to defend.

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
kaldera -m claude-opus-4-8          # pick a specific model
```

## Memory

Conversation state, paged memory, and the self-model all live under `~/.kaldera/`. Old turns are summarized and paged out as the working set grows; relevant pages are retrieved by semantic similarity before each turn. Nothing leaves your machine.

## Lineage

Kaldera keeps gro's memory engine, provider drivers, sensory sources, warm-state handoff, and TUI, and removes the entire code-agent tool surface. The conversion is less "add features" than "re-aim the salience objective" from task-state toward relational weight — that work is ongoing.

## License

MIT
