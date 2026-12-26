/**
 * Live Wall-Clock Timed Multi-Corpus Trainer for Biggest-Lily (`src/games/corpus-player.ts`).
 *
 * Exposes all 8 local zero-API training corpora inside Kindera's Game selector so the user
 * can train Lily strictly by **wall-clock duration** (e.g. `15s`, `30s`, `1m`, `2m`, `5m`,
 * or any custom number of seconds — never fixed iteration counts!), streaming live countdown
 * remaining time, live passage previews, next-token cross-entropy NLL & perplexity trends,
 * CT Scanner activation/ΔW updates, and automatic Force Sleep disk consolidation on completion.
 */

import { bodyStream } from "../body-stream.js";
import { fetchAndBroadcastMechInterp } from "./mech-bridge.js";
import { getAutoFlushKvOnSleep } from "./sleep-settings.js";

export type CorpusModeKey =
  | "corpus_blended"
  | "corpus_tinystories"
  | "corpus_plays"
  | "corpus_preschool"
  | "corpus_schoolhouse"
  | "corpus_tom"
  | "corpus_lexicon"
  | "corpus_instruct"
  | "corpus_simplewiki"
  | "corpus_chess"
  | "corpus_sel_code";

export const VALID_CORPUS_MODES = new Set<CorpusModeKey>([
  "corpus_blended",
  "corpus_tinystories",
  "corpus_plays",
  "corpus_preschool",
  "corpus_schoolhouse",
  "corpus_tom",
  "corpus_lexicon",
  "corpus_instruct",
  "corpus_simplewiki",
  "corpus_chess",
  "corpus_sel_code",
]);

export const CORPUS_META: Record<
  CorpusModeKey,
  { title: string; icon: string; badge: string; provenance: string }
> = {
  corpus_blended: {
    title: "ALL CORPORA · BALANCED TIMED CURRICULUM",
    icon: "🌈",
    badge: "7-Corpus Anti-Forgetting Blend",
    provenance:
      "Interleaves TinyStories + Modern Plays + Preschool + Schoolhouse + WordNet/Dictionary + Dialogue + SimpleWiki (SEL/Code excluded by default)",
  },
  corpus_tinystories: {
    title: "STORYBOOKS & NURSERY TALES CORPUS",
    icon: "📖",
    badge: "Core BPE Story Shards (2.23 GB)",
    provenance: "~/.cache/sel/tinystories_train.txt · Fluent narrative & everyday children's stories",
  },
  corpus_plays: {
    title: "MODERN PROSE PLAYS CORPUS",
    icon: "🎭",
    badge: "Standard Ebooks Drama (CC0)",
    provenance: "~/.cache/sel/standard_ebooks_drama_v1.jsonl · Multi-speaker conversational prose scenes",
  },
  corpus_preschool: {
    title: "PRESCHOOL BENCHMARKS CORPUS",
    icon: "🧩",
    badge: "bAbI + ARC-Easy (Train Split)",
    provenance: "~/.cache/sel/benchmarks · Early object tracking, science, & reading Q&A (zero test leakage)",
  },
  corpus_schoolhouse: {
    title: "PROCEDURAL SCHOOLHOUSE CORPUS",
    icon: "🏫",
    badge: "12+ Subjects + Games + Faker",
    provenance:
      "Math, Spatial, Science, History, English, ToM, Clue, Stack, Courtroom, Charades, Telephone, Word Bag, Synonyms & Counting",
  },
  corpus_tom: {
    title: "THEORY OF MIND & NATURAL EMPATHY CORPUS",
    icon: "🧠",
    badge: "Perspective, False Belief & Empathy",
    provenance:
      "First- & second-order false belief, hidden motives, indirect requests, dyadic I/you tracking, and natural empathetic dialogue",
  },
  corpus_lexicon: {
    title: "DICTIONARY & THESAURUS CORPUS",
    icon: "📕",
    badge: "Princeton WordNet 3.1 + /usr/share/dict",
    provenance:
      "117,659 WordNet synsets + 235,886 macOS Webster dictionary words: definitions, POS, synonyms, & antonyms",
  },
  corpus_instruct: {
    title: "OPEN DIALOGUE & INSTRUCTIONS CORPUS",
    icon: "💬",
    badge: "Dolly-15k Human Q&A (CC-BY-SA)",
    provenance: "~/.cache/sel/databricks-dolly-15k.jsonl · Grounded multi-domain questions & answers",
  },
  corpus_simplewiki: {
    title: "SIMPLE ENGLISH WIKIPEDIA CORPUS",
    icon: "🌐",
    badge: "Encyclopedic Articles (362 MB)",
    provenance: "~/.cache/sel/simplewiki-latest-pages-articles.xml.bz2 · Clear factual Simple English knowledge",
  },
  corpus_chess: {
    title: "CHESS FUNDAMENTALS, OPENINGS & TACTICS CORPUS",
    icon: "♟️",
    badge: "Legal Board Rules & Tactical Solver",
    provenance:
      "Piece movement rules (pawn, knight, bishop, rook, queen, king), center control, forks, pins, check evasion, & checkmates",
  },
  corpus_sel_code: {
    title: "SEL & CODE COMPILER CORPUS (OPTIONAL)",
    icon: "💻",
    badge: "Selection Calculus AST & Widths",
    provenance:
      "bigbabytalk.procedural_subjects (sel_code) · Optional Selection Calculus & code compilation diagnostics (excluded from default blends unless Code is enabled)",
  },
};

export interface CorpusLogEntry {
  idx: number;
  sourceBadge: string;
  passage: string;
  nll: number;
  emaNll: number;
  perplexity: number | null;
  tokensInSlice: number;
  tokensPerSec: number;
  elapsedTotalSec: number;
}

export interface CorpusTraceSummary {
  completedAt: string;
  durationSec: number;
  passagesStudied: number;
  tokensStudied: number;
  tokensPerSec: number;
  startNll: number | null;
  endNll: number | null;
  endPerplexity: number | null;
  deltaWFrobenius: number;
  lilyProbePrompt: string;
  lilyProbeReply: string;
  sampleTraces: Array<{
    role: string;
    idx: number;
    sourceBadge: string;
    nll: number;
    excerpt: string;
  }>;
}

export interface CorpusTrainerState {
  gameKind: "corpus";
  corpusKey: CorpusModeKey;
  active: boolean;
  training: boolean;
  title: string;
  icon: string;
  badge: string;
  provenance: string;
  targetDurationSec: number;
  remainingSec: number;
  elapsedRunSec: number;
  totalSecondsTrained: number;
  totalPassagesTrained: number;
  totalTokensTrained: number;
  tokensPerSec: number;
  initialNll: number | null;
  emaNll: number | null;
  lastNll: number | null;
  perplexity: number | null;
  updateCount: number;
  deltaWFrobenius: number;
  includeCode: boolean;
  lastSummary?: string;
  traceSummary?: CorpusTraceSummary;
  entries: CorpusLogEntry[];
}

class TimedCorpusController {
  private training = false;
  private stopRequested = false;
  private includeCode = false; // SEL / code corpora excluded by default!
  private state: CorpusTrainerState = this.buildInitialState("corpus_blended");

  private buildInitialState(key: CorpusModeKey): CorpusTrainerState {
    const meta = CORPUS_META[key] || CORPUS_META.corpus_blended;
    return {
      gameKind: "corpus",
      corpusKey: key,
      active: true,
      training: false,
      title: meta.title,
      icon: meta.icon,
      badge: meta.badge,
      provenance: meta.provenance,
      targetDurationSec: 30,
      remainingSec: 0,
      elapsedRunSec: 0,
      totalSecondsTrained: 0,
      totalPassagesTrained: 0,
      totalTokensTrained: 0,
      tokensPerSec: 0,
      initialNll: null,
      emaNll: null,
      lastNll: null,
      perplexity: null,
      updateCount: 0,
      deltaWFrobenius: 0,
      includeCode: this.includeCode ?? false,
      entries: [],
    };
  }

  async setIncludeCode(enabled: boolean): Promise<CorpusTrainerState> {
    this.includeCode = !!enabled;
    this.state.includeCode = this.includeCode;
    const baseUrl = (process.env.KINDERA_BIGBABYTALK_URL || "http://127.0.0.1:8421/v1").replace(/\/+$/, "");
    try {
      await fetch(`${baseUrl}/corpora/settings`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ include_code: this.includeCode }),
        signal: AbortSignal.timeout(1800),
      });
    } catch {
      // ignore if backend warming
    }
    this.state.lastSummary = this.includeCode
      ? "💻 Code & SEL corpora INCLUDED in training blends."
      : "🚫 Code & SEL corpora EXCLUDED (natural language & reasoning only).";
    this.emitState();
    return this.state;
  }

  getState(): CorpusTrainerState {
    return this.state;
  }

  private emitState(): void {
    bodyStream.publishGame({ ...this.state, entries: this.state.entries.slice(-18) });
  }

  stop(): CorpusTrainerState {
    if (this.training) {
      this.stopRequested = true;
    } else {
      this.state.training = false;
      this.state.remainingSec = 0;
      this.emitState();
    }
    return this.state;
  }

  async selectCorpus(key: CorpusModeKey): Promise<CorpusTrainerState> {
    if (this.training) {
      this.stopRequested = true;
      await new Promise((r) => setTimeout(r, 80));
    }
    const keepDur = this.state.targetDurationSec || 30;
    const prevEntries = this.state.corpusKey === key ? this.state.entries : [];
    const prevSummary = this.state.corpusKey === key ? this.state.traceSummary : undefined;
    this.state = {
      ...this.buildInitialState(key),
      targetDurationSec: keepDur,
      traceSummary: prevSummary,
      entries: prevEntries,
    };
    await this.refreshStatsFromBackend(key);
    this.emitState();
    return this.state;
  }

  private async refreshStatsFromBackend(key: CorpusModeKey): Promise<void> {
    const baseUrl = (process.env.KINDERA_BIGBABYTALK_URL || "http://127.0.0.1:8421/v1").replace(/\/+$/, "");
    try {
      const resp = await fetch(`${baseUrl}/corpora`, { signal: AbortSignal.timeout(1800) });
      if (!resp.ok) return;
      const data = (await resp.json()) as any;
      const found = (data?.corpora || []).find((c: any) => c.key === key);
      if (found) {
        this.state.totalSecondsTrained = Number(found.seconds_trained || 0);
        this.state.totalPassagesTrained = Number(found.passages_trained || 0);
        this.state.totalTokensTrained = Number(found.tokens_trained || 0);
        this.state.initialNll = found.initial_nll ?? this.state.initialNll;
        this.state.emaNll = found.ema_nll ?? this.state.emaNll;
        this.state.lastNll = found.last_nll ?? this.state.lastNll;
      }
    } catch {
      // ignore if backend warming
    }
  }

  /** Step one quick ~0.3s study passage (when user clicks `⏭ Study Passage`). */
  async stepOnePassage(key?: CorpusModeKey): Promise<CorpusTrainerState> {
    if (key && key !== this.state.corpusKey) {
      await this.selectCorpus(key);
    }
    if (this.training) return this.state;
    await this.runSingleSlice(240, true);
    this.emitState();
    return this.state;
  }

  /**
   * Train strictly for `durationSec` wall-clock seconds (`1s` .. `3600s`) — never by iteration count!
   * Streams live SSE countdown frames (`remainingSec`) 3–4x/sec while updating weights & CT Scanner.
   */
  async trainForDuration(durationSec: number, key?: CorpusModeKey): Promise<CorpusTrainerState> {
    if (key && key !== this.state.corpusKey) {
      await this.selectCorpus(key);
    }
    const clampedSec = Math.max(1, Math.min(3600, Number.isFinite(durationSec) ? Number(durationSec) : 30));
    this.state.targetDurationSec = clampedSec;

    if (this.training) {
      // Extend/reset the active timer cleanly if already running
      this.stopRequested = false;
      return this.state;
    }

    this.training = true;
    this.stopRequested = false;
    const startWall = Date.now();
    const endWall = startWall + clampedSec * 1000;
    this.state.training = true;
    this.state.elapsedRunSec = 0;
    this.state.remainingSec = clampedSec;
    this.state.lastSummary = `${this.state.icon} Training on ${this.state.badge} for ${clampedSec}s…`;
    this.emitState();

    // Gentle focused reading posture on 3D Lily while she studies the corpus
    bodyStream.publish({
      t: Date.now(),
      idle: false,
      dominant: "curiosity",
      gaze: "inward",
      affect: { curiosity: 0.78, calm: 0.52 },
      head: { tilt: "tilted", degrees: 7 },
      breath: { periodMs: 3600 },
    });

    // Run non-blocking background wall-clock loop so HTTP `/game/action` returns immediately and Stop works live!
    void (async () => {
      let runPassages = 0;
      let runTokens = 0;
      const runTraces: CorpusLogEntry[] = [];
      const runStartNll = this.state.emaNll ?? this.state.lastNll;
      const CORPUS_STEP_INTERVAL_MS = 4000; // Calm 1-passage-every-4.0s cadence so CT Scanner, UI, & voices stay 100% fluid!
      const uiCountdownTicker = setInterval(() => {
        if (!this.training || this.stopRequested) return;
        const nowTick = Date.now();
        this.state.elapsedRunSec = Math.min(clampedSec, Number(((nowTick - startWall) / 1000).toFixed(1)));
        this.state.remainingSec = Math.max(0, Number(((endWall - nowTick) / 1000).toFixed(1)));
        this.emitState();
      }, 500);
      try {
        while (!this.stopRequested) {
          const stepStart = Date.now();
          const remMs = endWall - stepStart;
          if (remMs <= 0) break;
          const sliceMs = Math.min(120, Math.max(50, remMs));
          const isLast = remMs <= CORPUS_STEP_INTERVAL_MS;
          const prevLen = this.state.entries.length;
          const res = await this.runSingleSlice(sliceMs, isLast);
          if (this.state.entries.length > prevLen) {
            for (const added of this.state.entries.slice(prevLen)) {
              runTraces.push(added);
            }
          } else if (this.state.entries.length > 0 && runTraces.length === 0) {
            runTraces.push(this.state.entries[this.state.entries.length - 1]!);
          }
          runPassages += res.passages;
          runTokens += res.tokens;
          const afterNow = Date.now();
          this.state.elapsedRunSec = Math.min(clampedSec, Number(((afterNow - startWall) / 1000).toFixed(1)));
          this.state.remainingSec = Math.max(0, Number(((endWall - afterNow) / 1000).toFixed(1)));
          this.emitState();
          if (afterNow >= endWall) break;
          // Rest between training batches (~1.85s unlocked) so Timed Corpus Study runs calmly without flooding :8421
          const spentMs = afterNow - stepStart;
          const waitMs = Math.min(Math.max(0, endWall - afterNow), Math.max(250, CORPUS_STEP_INTERVAL_MS - spentMs));
          if (waitMs > 0) {
            const waitUntil = Date.now() + waitMs;
            while (!this.stopRequested && Date.now() < waitUntil) {
              await new Promise((r) => setTimeout(r, Math.min(150, waitUntil - Date.now())));
            }
          }
        }
      } finally {
        clearInterval(uiCountdownTicker);
        const totalRunS = Math.max(0.1, (Date.now() - startWall) / 1000);
        const baseUrl = (process.env.KINDERA_BIGBABYTALK_URL || "http://127.0.0.1:8421/v1").replace(/\/+$/, "");

        // Probe Lily's post-run neural completion trace on this corpus!
        const probePrompts: Record<CorpusModeKey, string> = {
          corpus_blended: "Tell me one clear sentence about what we learned today!",
          corpus_tinystories: "Tell me a short cheerful story sentence about a sunny garden!",
          corpus_plays: "What would you say next to a friend arriving at the harbor?",
          corpus_preschool: "Name an animal and a color you know!",
          corpus_schoolhouse: "How many words are in 'Warm lanterns glowed beside the harbor'?",
          corpus_tom: "Sam put his key in the basket and left; Noah moved it to the drawer. Where does Sam think his key is?",
          corpus_lexicon: "What is a synonym and an antonym for 'brave'?",
          corpus_instruct: "Explain in one clear sentence why lanterns are useful at night.",
          corpus_simplewiki: "Share one clear fact about rivers or oceans.",
          corpus_chess: "In chess, how does a pawn move and capture, and where should we develop our knight from g1?",
          corpus_sel_code: "Does `net = embed(V, 64) >> ffn(64, 128) >> out(64, V)` compile?",
        };
        const probeQ = probePrompts[this.state.corpusKey] || probePrompts.corpus_blended;
        let probeReply = "";
        try {
          const pr = await fetch(`${baseUrl}/chat/completions`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              model: "biggest-lily-943m",
              stream: false,
              temperature: 0.24,
              max_tokens: 28,
              messages: [
                { role: "user", content: "What is a synonym and an antonym for 'happy'?" },
                { role: "assistant", content: "For happy, a synonym is joyful and an antonym is sad!" },
                { role: "user", content: "Tell me a short cheerful sentence about a lantern." },
                { role: "assistant", content: "A warm lantern glowed beside the quiet garden path." },
                { role: "user", content: probeQ },
              ],
            }),
            signal: AbortSignal.timeout(8000),
          });
          if (pr.ok) {
            const pj = (await pr.json()) as any;
            probeReply = String(pj?.choices?.[0]?.message?.content || "").trim();
          }
        } catch {
          // ignore
        }

        // Build representative end-of-run sample traces (Opening, Lowest-Loss, Highest-Surprise, Closing)
        const pickedTraces: CorpusTraceSummary["sampleTraces"] = [];
        const seenIdx = new Set<number>();
        const pushTrace = (role: string, item?: CorpusLogEntry) => {
          if (!item || seenIdx.has(item.idx)) return;
          seenIdx.add(item.idx);
          pickedTraces.push({
            role,
            idx: item.idx,
            sourceBadge: item.sourceBadge,
            nll: item.nll,
            excerpt: item.passage.slice(0, 240),
          });
        };
        if (runTraces.length > 0) {
          pushTrace("1 · Opening Trace", runTraces[0]);
          const bestT = [...runTraces].sort((a, b) => a.nll - b.nll)[0];
          pushTrace("2 · Lowest-NLL Trace (Strongest Fit)", bestT);
          const hardestT = [...runTraces].sort((a, b) => b.nll - a.nll)[0];
          pushTrace("3 · Highest-Surprise Trace (Steepest Gradient)", hardestT);
          pushTrace("4 · Final Closing Trace", runTraces[runTraces.length - 1]);
        }

        this.state.traceSummary = {
          completedAt: new Date().toLocaleTimeString(),
          durationSec: Number(totalRunS.toFixed(1)),
          passagesStudied: runPassages,
          tokensStudied: runTokens,
          tokensPerSec: Math.round(runTokens / totalRunS),
          startNll: runStartNll ?? runTraces[0]?.nll ?? this.state.initialNll,
          endNll: this.state.emaNll ?? this.state.lastNll,
          endPerplexity: this.state.perplexity,
          deltaWFrobenius: this.state.deltaWFrobenius,
          lilyProbePrompt: probeQ,
          lilyProbeReply: probeReply || "(consolidated to disk)",
          sampleTraces: pickedTraces,
        };

        // Trigger brief consolidation sleep snapshot at end of timed run so all learned deltas persist on disk!
        bodyStream.publish({
          type: "sleep",
          sleeping: true,
          auto: true,
          reason: "timed_corpus_consolidation",
          ts: new Date().toISOString(),
        } as any);
        try {
          await fetch(`${baseUrl}/sleep`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              sleep: true,
              auto: true,
              reason: `timed_${this.state.corpusKey}_complete`,
              flush_kv: getAutoFlushKvOnSleep(),
            }),
            signal: AbortSignal.timeout(2500),
          });
        } catch {
          // ignore
        }
        setTimeout(() => {
          bodyStream.publish({
            type: "sleep",
            sleeping: false,
            auto: true,
            reason: "timed_corpus_consolidated",
            ts: new Date().toISOString(),
          } as any);
        }, 650);

        this.training = false;
        const wasStopped = this.stopRequested;
        this.stopRequested = false;
        this.state.training = false;
        this.state.remainingSec = 0;
        this.state.elapsedRunSec = Number(totalRunS.toFixed(1));
        const nllInfo =
          this.state.initialNll !== null && this.state.emaNll !== null
            ? ` · NLL ${this.state.initialNll.toFixed(3)} → ${this.state.emaNll.toFixed(3)}`
            : "";
        this.state.lastSummary = `${wasStopped ? "⏹ Stopped" : "✓ Completed"} ${totalRunS.toFixed(1)}s on ${this.state.badge}: ${runPassages} passages (${runTokens.toLocaleString()} BPE tokens, ~${Math.round(runTokens / totalRunS)} tok/s)${nllInfo} · consolidated to disk!`;
        this.emitState();
        void fetchAndBroadcastMechInterp();
      }
    })();

    return this.state;
  }

  private async runSingleSlice(
    sliceMs: number,
    finalize: boolean,
  ): Promise<{ passages: number; tokens: number }> {
    const baseUrl = (process.env.KINDERA_BIGBABYTALK_URL || "http://127.0.0.1:8421/v1").replace(/\/+$/, "");
    try {
      const resp = await fetch(`${baseUrl}/corpora/train_slice`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          corpus: this.state.corpusKey,
          slice_ms: sliceMs,
          max_passages: 1,
          lr: 1.6e-4,
          finalize,
          include_code: this.includeCode,
        }),
        signal: AbortSignal.timeout(15000),
      });
      if (!resp.ok) return { passages: 0, tokens: 0 };
      const out = (await resp.json()) as any;
      this.state.totalSecondsTrained = Number(out.total_seconds_trained ?? this.state.totalSecondsTrained);
      this.state.totalPassagesTrained = Number(out.total_passages_trained ?? this.state.totalPassagesTrained);
      this.state.totalTokensTrained = Number(out.total_tokens_trained ?? this.state.totalTokensTrained);
      this.state.tokensPerSec = Number(out.tokens_per_sec ?? this.state.tokensPerSec);
      this.state.initialNll = out.initial_nll ?? this.state.initialNll;
      this.state.emaNll = out.ema_nll ?? this.state.emaNll;
      this.state.lastNll = out.last_nll ?? this.state.lastNll;
      this.state.perplexity = out.perplexity ?? this.state.perplexity;
      this.state.updateCount = Number(out.update_count ?? this.state.updateCount);
      this.state.deltaWFrobenius = Number(out.delta_w_frobenius ?? this.state.deltaWFrobenius);
      const rawTraces = Array.isArray(out.slice_traces) && out.slice_traces.length
        ? out.slice_traces
        : (out.last_passage ? [{ source_badge: out.source_badge, passage: out.last_passage, nll: out.last_nll, ema_nll: out.ema_nll, tokens: out.tokens_in_slice }] : []);
      if (rawTraces.length) {
        let nextIdx = this.state.entries[this.state.entries.length - 1]?.idx ?? 0;
        const additions: CorpusLogEntry[] = rawTraces.map((tr: any) => {
          nextIdx += 1;
          return {
            idx: nextIdx,
            sourceBadge: String(tr.source_badge || out.source_badge || this.state.badge),
            passage: String(tr.passage || out.last_passage),
            nll: Number(tr.nll ?? out.last_nll ?? 0),
            emaNll: Number(tr.ema_nll ?? out.ema_nll ?? out.last_nll ?? 0),
            perplexity: out.perplexity ?? null,
            tokensInSlice: Number(tr.tokens ?? out.tokens_in_slice ?? 0),
            tokensPerSec: Number(out.tokens_per_sec || 0),
            elapsedTotalSec: Number(out.total_seconds_trained || 0),
          };
        });
        this.state.entries = [...this.state.entries, ...additions].slice(-24);
      }
      void fetchAndBroadcastMechInterp();
      return {
        passages: Number(out.passages_in_slice || 0),
        tokens: Number(out.tokens_in_slice || 0),
      };
    } catch {
      return { passages: 0, tokens: 0 };
    }
  }
}

export const corpusPlayer = new TimedCorpusController();
