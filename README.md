# Kindera

**The exclusive, 4,000-character-native local coding & companion harness for [BigBabyTalk](https://github.com/tjamescouch/bigbabytalk) (`BigBabyTalk` → `BigBabyCode`).**

Kindera is forked from [Kaldera](https://github.com/tjamescouch/kaldera) and stripped of every external API integration, OS credential store, and multi-kilobyte prompt/summarizer layer. It speaks **exclusively** to local Selection Calculus (`sel` / `sel2metal`) `BigBabyTalk` models (`lily-23m`, `big-lily-104m`, `bigger-lily-202m`, `bigbabycode`) over loopback HTTP (`http://127.0.0.1:8421`).

## Built for 4,000–8,000 Character Context Windows

1. **Zero Summarizer Bloat by Default (`SlidingMemory`)**:
   - Because `BigBabyTalk` operates without external APIs inside a `1,024–2,048` BPE-token (`~4,000–8,000` character) window, Kindera disables LLM summarization by default.
   - `SlidingMemory` maintains a strict character-budgeted FIFO window (`4,000` chars default), preserving atomic `assistant` + `tool` pairs in active context while archiving rolled-off turns verbatim to `~/.kindera/pages/` on disk.
   - An opt-in `--self-summarize` flag is reserved for when `BigBabyTalk` matures to summarize its own evicted pages.
2. **Ultra-Lean Boot (`< 220` chars, Sensory HUD Off by Default)**:
   - Layer-1 `src/boot/runtime.md` is under `220` characters (`~55` BPE tokens), and the box-drawn Sensory HUD is off by default (`--sensory-hud` to enable), leaving **>93% of the 4,000-character window** free for code and dialogue.
3. **Workspace-Scoped Coding Tools (`BigBabyCode`)**:
   - `list_files`, `read_file`, `write_file`, `edit_file`, and `check_sel` (Selection Calculus `.sel` syntax & pipeline validator), all strictly confined inside `--workspace <dir>` with path-traversal protection and 4K-safe tool-output truncation.
4. **Exclusive `bigbabytalk` Provider**:
   - Any attempt to pass an external provider or non-`BigBabyTalk` model ID throws immediately at configuration/driver resolution time.

## Build & Test

```bash
npm install
npm test
npm run build
```

## Usage

Start the local `BigBabyTalk` loopback server (`python -m bigbabytalk.kindera_server --port 8421`), then launch Kindera:

```bash
kindera -i -w ./my-sel-project               # interactive coding & chat with bigger-lily-202m
kindera -m big-lily "check main.sel"         # one-shot prompt on big-lily-104m (4,000-char window)
kindera --context-tokens 2048 -i             # expand sliding window to 8,192 chars for bigger-lily-202m
```

## License

MIT.
