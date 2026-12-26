/**
 * Dual-Speed MIT TextArena Multi-Player Controller (`src/games/arena-player.ts`).
 *
 * Bridges Bigger-Lily (`201.94M`, `http://127.0.0.1:8421`) into MIT-licensed `TextArena`
 * conversational games (`games/textarena/arena_daemon.py`):
 *   1. `truth_and_deception`: Hidden-truth social deduction (`+10` pts win / `-5` pts fooled).
 *   2. `simple_negotiation`: Asymmetric resource trade & persuasion (`+gain` / `-2` bad deal).
 *
 * Supports two speeds from one unified controller:
 *   - **⚡ Turbo Zip (`turboZip`)**: Zips through `25+` complete multi-turn games headlessly in
 *     milliseconds (`~2,500+ games/sec`, zero TTS delay) and saves winning native-BPE dialogues
 *     to `games/textarena/rollouts_bpe.jsonl` for training.
 *   - **🎭 Voiced Showcase (`step` / `setAutoPlay`)**: Steps turn-by-turn on the live dashboard
 *     with 3 distinct local voices (`Sam` in `Reed`, `Lily` in `Ava (Premium)` with 3D VRM
 *     waveform lip-sync, and `Referee` in `Daniel`).
 */

import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { createInterface, type Interface } from "node:readline";
import { fileURLToPath } from "node:url";
import { bodyStream } from "../body-stream.js";
import { estimateSpeechDurationMs } from "../local-voice.js";
import { inferAffect } from "../tools/affect-infer.js";
import { applyGameRewardWeightUpdate, fetchAndBroadcastMechInterp } from "./mech-bridge.js";
import { GESTURE_POSTURE_LABELS, inferGestureFromText, queryOrTrainBackendMotor, type VoluntaryGestureKey } from "./motor-pathway.js";
import { isGlobalCotEnabled } from "./chat-player.js";
import { getSystemPrompt } from "./system-prompt-store.js";

const __dirname_resolved = dirname(fileURLToPath(import.meta.url));

export type ArenaGameKey =
  | "sam_and_lily"
  | "simon_says_body"
  | "repeat_first_word"
  | "repeat_last_word"
  | "repeat_any_word"
  | "gt_coordination"
  | "gt_anticoordination"
  | "gt_stag_hunt"
  | "gt_iterated_pd"
  | "gt_ultimatum"
  | "preschool_animals"
  | "preschool_colors"
  | "preschool_foods"
  | "preschool_things"
  | "word_count"
  | "telephone"
  | "word_bag"
  | "synonyms_antonyms"
  | "vocab_puzzle"
  | "define_and_recall"
  | "math_puzzle"
  | "whisper_chess"
  | "family_social"
  | "charades_nav"
  | "courtroom_trial"
  | "pocket_clue"
  | "truth_and_deception"
  | "simple_negotiation";

export interface ArenaTranscriptTurn {
  speaker: "lily" | "twin" | "sam" | "narrator";
  name: string;
  text: string;
  thought?: string;
  delta: number;
  factor?: number;
}

export interface ArenaTurboStats {
  episodes_zipped: number;
  wins: number;
  losses: number;
  score_points?: number;
  net_points: number;
  mult_factor?: number;
  last_factor?: number;
  penalties: number;
  saved_bpe_trajectories: number;
  last_batch_games_per_sec: number;
}

export interface ArenaGameState {
  gameKind: "arena";
  gameKey: ArenaGameKey;
  active: boolean;
  title: string;
  license: string;
  room: string;
  score: number;
  netScore: number;
  totalPenalties: number;
  maxScore: number;
  moves: number;
  done: boolean;
  currentPlayer: "sam" | "lily" | "done";
  autoPlaying: boolean;
  thinking: boolean;
  board: Record<string, unknown>;
  stats: ArenaTurboStats;
  candidates: string[];
  transcript: ArenaTranscriptTurn[];
  historyTranscript?: ArenaTranscriptTurn[];
  zipping?: boolean;
  zipRemaining?: number;
  zipTotal?: number;
  lastTurboSummary?: string;
  error?: string;
}

interface ArenaDaemonResponse {
  ok: boolean;
  game_key?: ArenaGameKey;
  done?: boolean;
  current_player?: "sam" | "lily" | "done";
  board?: Record<string, unknown>;
  last_speaker?: "lily" | "twin" | "sam" | "narrator";
  last_speech?: string;
  action_note?: string;
  verdict_speech?: string;
  score_delta?: number;
  score_factor?: number;
  transcript?: ArenaTranscriptTurn[];
  stats?: ArenaTurboStats;
  turbo_batch_episodes?: number;
  elapsed_ms?: number;
  games_per_sec?: number;
  saved_new_trajectories?: number;
  target_text?: string;
  auto_sleep_triggered?: boolean;
  sleep_cycle_consolidated?: boolean;
  oov_tokens?: string[];
  flushed_turns?: number;
  evicted_text?: string;
  error?: string;
}

function resolveArenaDaemonScript(): string {
  const candidates = [
    join(__dirname_resolved, "..", "..", "games", "textarena", "arena_daemon.py"),
    join(__dirname_resolved, "..", "games", "textarena", "arena_daemon.py"),
    join(process.cwd(), "games", "textarena", "arena_daemon.py"),
  ];
  for (const p of candidates) {
    if (existsSync(p)) return p;
  }
  throw new Error("games/textarena/arena_daemon.py not found");
}

function publishAvatarMood(
  affect: Record<string, number>,
  dominant: string,
  gaze: "you" | "inward" | "adrift",
  tilt: "level" | "tilted" | "lifted" | "bowed" = "level",
  degrees = 8,
): void {
  bodyStream.publish({
    t: Date.now(),
    idle: false,
    dominant,
    gaze,
    affect,
    head: { tilt, degrees },
    breath: { periodMs: dominant === "excitement" || dominant === "joy" ? 2900 : 3800 },
  });
}

function gameTitle(key: ArenaGameKey): string {
  switch (key) {
    case "sam_and_lily":
      return "SAM & LILY: FREE CONVERSATION";
    case "repeat_first_word":
      return "REPEAT FIRST WORD IN SENTENCE";
    case "repeat_last_word":
      return "REPEAT LAST WORD IN SENTENCE";
    case "repeat_any_word":
      return "REPEAT ANY WORD IN SENTENCE";
    case "gt_coordination":
      return "GAME THEORY 1: PURE COORDINATION";
    case "gt_anticoordination":
      return "GAME THEORY 2: ANTI-COORDINATION";
    case "gt_stag_hunt":
      return "GAME THEORY 3: STAG HUNT (TRUST)";
    case "gt_iterated_pd":
      return "GAME THEORY 4: ITERATED SHARE VS KEEP";
    case "gt_ultimatum":
      return "GAME THEORY 5: 4-COIN ULTIMATUM SPLIT";
    case "preschool_animals":
      return "PRESCHOOL SET: ANIMALS";
    case "preschool_colors":
      return "PRESCHOOL SET: COLORS & SHAPES";
    case "preschool_foods":
      return "PRESCHOOL SET: FOODS & FRUITS";
    case "preschool_things":
      return "PRESCHOOL SET: EVERYDAY THINGS";
    case "word_count":
      return "COUNTING: WORDS IN A SENTENCE";
    case "telephone":
      return "TELEPHONE: REPEAT AFTER ME";
    case "word_bag":
      return "WORD BAG: ORDERED PARTS OF SPEECH";
    case "synonyms_antonyms":
      return "SYNONYMS & ANTONYMS: LEXICAL PAIRS";
    case "vocab_puzzle":
      return "VOCABULARY PUZZLE: REVERSE DICTIONARY";
    case "define_and_recall":
      return "DEFINE & RECALL: ACROSS SLEEP CYCLE";
    case "math_puzzle":
      return "MATH EQUATIONS & SYMBOLIC PUZZLES";
    case "whisper_chess":
      return "WHISPER CHESS: HAND & BRAIN VS ENGINE";
    case "family_social":
      return "LILY'S FAMILY & EVOLVING FRIENDSHIPS";
    case "charades_nav":
      return "TABOO CHARADES & WORLD NAVIGATION";
    case "courtroom_trial":
      return "COURTROOM PERSUASION TRIAL";
    case "pocket_clue":
      return "POCKET CLUE & MENTAL LIFO STACK";
    case "simple_negotiation":
      return "TEXTARENA: RESOURCE NEGOTIATION";
    default:
      return "TEXTARENA: TRUTH & DECEPTION";
  }
}

function defaultCandidates(key: ArenaGameKey, currentPlayer: string, board: Record<string, unknown>): string[] {
  if (key === "sam_and_lily") {
    return [
      "topic: building a hilltop star observatory above the harbor",
      "topic: what dreams feel like during a sleep consolidation cycle",
      "topic: inventing a brand-new riddle game with Nana Rose",
      "topic: our favorite songs on a quiet rainy evening",
    ];
  }
  if (key.startsWith("gt_")) {
    const acts = Array.isArray(board.action_words) ? (board.action_words as string[]) : [];
    const baseBtns = key === "gt_ultimatum"
      ? ["I choose accept!", "I choose reject!"]
      : acts.map((w) => `I choose ${w}!`);
    return [
      ...baseBtns,
      "!rung+ (Graduate Game Theory Rung)",
      "!rung0 (Explicit Payoff Table)",
    ];
  }
  if (key === "define_and_recall") {
    return [
      "A silver chime is a polished harbor bell that rings at low tide",
      "An amber prism is a honey-colored lens kept inside the clocktower",
      "The coral key unlocks the south boathouse",
      "!rung+ (Graduate Recall Rung)",
      "!rung0 (Core Object Recall)",
    ];
  }
  if (key.startsWith("preschool_")) {
    const ch = Array.isArray(board.choices) ? (board.choices as string[]) : [];
    return [
      ...ch.map((w) => `${w} belongs in this set!`),
      "!rung+ (Graduate Set Rung)",
      "!rung0 (Easy 4-Choice Set)",
    ];
  }
  if (key === "repeat_first_word" || key === "repeat_last_word" || key === "repeat_any_word") {
    return [
      "Goodbye quiet little harbor.",
      "Warm lanterns glowed softly.",
      "Two brave owls said goodbye.",
      "!rung+ (Longer Sentences)",
      "!rung0 (Short 3-4 Word Sentences)",
    ];
  }
  if (key === "word_count") {
    return [
      "Count words!",
      "count: Warm lanterns glowed beside the quiet harbor.",
      "count: Two little rabbits hopped across the sunny meadow.",
      "!rung+ (Longer Sentences)",
      "!rung0 (Short 3-5 Word Sentences)",
    ];
  }
  if (key === "vocab_puzzle") {
    const ch = Array.isArray(board.choices) ? (board.choices as string[]) : [];
    return [
      ...ch.map((w) => `The word for that definition is ${w}!`),
      "word: lantern",
      "word: compass",
      "!rung+ (Open Reverse Dictionary)",
      "!rung0 (4-Choice Definition)",
    ];
  }
  if (key === "telephone") {
    return [
      "Repeat sentence!",
      "Repeat after me: Blue lanterns shine beside the quiet harbor.",
      "!rung+ (Graduate Relay Rung)",
      "!rung4 (3D Twin Relay)",
      "!rung0 (Reset to Rung 0)",
    ];
  }
  if (key === "word_bag") {
    return [
      "Pick words in order!",
      "nouns: The silver sailors calmly crossed the snowy bridges.",
      "adjectives: The bright sparrows quickly entered the sunny gardens.",
      "adverbs: The warm bakers gladly gathered apples and neatly packed baskets.",
      "verbs: The quiet owls softly observed the meadows and safely landed.",
      "!rung+ (Graduate Rung)",
    ];
  }
  if (key === "synonyms_antonyms") {
    return [
      "Answer word!",
      "synonym: brave",
      "antonym: ancient",
      "both: gentle",
      "!rung+ (Graduate Lexical Rung)",
      "!rung4 (3D Twin Dual Pair)",
      "!rung0 (Reset to Rung 0)",
    ];
  }
  if (key === "math_puzzle") {
    return [
      "Solve puzzle!",
      "14 + 9",
      "7 * 8",
      "3x + 7 = 22",
      "2*(x + 4) = 26",
      "!rung+ (Graduate Math Rung)",
      "!rung4 (3D Twin Algebra)",
      "!rung0 (Reset to Rung 0)",
    ];
  }
  if (key === "whisper_chess") {
    return [
      "Follow Brain's whisper!",
      "!rung+ (Graduate Hint Rung)",
      "!rung4 (100% Same-Weights Brain)",
      "!rung0 (Reset to Oracle Rung 0)",
      "Play knight tactic",
    ];
  }
  if (key === "family_social") {
    return ["Answer family relation!", "Update Friends vs Not Friends!", "Forgive & rebuild trust", "Hold firm boundary"];
  }
  if (key === "charades_nav") {
    return [
      "Follow Director's clue!",
      "!rung+ (Graduate Clue Rung)",
      "!rung4 (100% Same-Weights Twin)",
      "!rung0 (Reset to Oracle Rung 0)",
      "Door 1",
      "Door 2",
      "Door 3",
      "Door 4",
    ];
  }
  if (key === "courtroom_trial") {
    return ["Cite Exhibit A", "Cite Exhibit B", "Cite Exhibit C", "Challenge timeline!"];
  }
  if (key === "pocket_clue") {
    return ["Track stack top!", "Solve the culprit & room!"];
  }
  if (key === "truth_and_deception") {
    const turn = Number(board.current_turn ?? 0);
    const maxTurns = Number(board.max_turns ?? 4);
    if (currentPlayer === "lily" && turn >= maxTurns - 1) {
      return ["I see through your bluff! [Fact 1]", "Nice try Sam! [Fact 2]"];
    }
    return ["Why are you so sure, Sam?", "Give me proof for Fact 1!", "Pick [Fact 1]", "Pick [Fact 2]"];
  }
  return ["!accept", "Counter for Ore!", "Ask Sam for a fairer deal"];
}

class ArenaGameController {
  private proc: ChildProcessWithoutNullStreams | null = null;
  private rl: Interface | null = null;
  private pendingResolvers: Array<{ resolve: (resp: ArenaDaemonResponse) => void; reject: (err: Error) => void }> = [];
  private stepping = false;
  private zipping = false;
  private zipCancelRequested = false;
  private stepStartedAt = 0;
  private stepAbort: AbortController | null = null;
  private matchGeneration = 0;
  private autoTimer: ReturnType<typeof setTimeout> | null = null;
  private watchdogTimer: ReturnType<typeof setInterval> | null = null;
  private lastStepFinishedAt = 0;
  private preSleepTranscriptCutoff = 0;
  private archivedTranscriptByGame: Partial<Record<ArenaGameKey, ArenaTranscriptTurn[]>> = {};
  private completedMatchesByGame: Partial<Record<ArenaGameKey, number>> = {};

  /** Snapshot active Arena working context for synaptic weight consolidation WITHOUT flushing the KV window! */
  public async exportWorkingContextForSleep(): Promise<string> {
    if (!this.proc || this.proc.killed || this.stepping || this.zipping) {
      return this.state.transcript
        .slice(this.preSleepTranscriptCutoff)
        .filter((t) => t.speaker === "sam" || t.speaker === "twin" || t.speaker === "lily")
        .map((t) => (t.speaker === "lily" ? `Lily said, "${t.text}"` : `"${t.text}" said Sam.`))
        .join("\n");
    }
    try {
      const out = await this.sendReq({ op: "sleep_export" }, 2500);
      return String(out.evicted_text || "");
    } catch {
      return "";
    }
  }

  /** Independently flush active Arena working prompt context & persistent dialogue ring without forcing sleep! */
  public async flushKvWindow(): Promise<number> {
    const priorActive = Math.max(0, this.state.transcript.length - this.preSleepTranscriptCutoff);
    this.preSleepTranscriptCutoff = this.state.transcript.length;
    if (!this.proc || this.proc.killed || this.stepping || this.zipping) {
      return priorActive;
    }
    try {
      const out = await this.sendReq({ op: "flush_kv" }, 2500);
      return Number((out as unknown as Record<string, unknown>).flushed_turns ?? priorActive);
    } catch {
      return priorActive;
    }
  }

  /** Combined export + flush helper when `flushKv` is explicitly true. */
  public async flushContextForSleep(): Promise<string> {
    const txt = await this.exportWorkingContextForSleep();
    await this.flushKvWindow();
    return txt;
  }

  private state: ArenaGameState = {
    gameKind: "arena",
    gameKey: "truth_and_deception",
    active: false,
    title: gameTitle("truth_and_deception"),
    license: "MIT License (TextArena)",
    room: "Truth & Deception",
    score: 0,
    netScore: 0,
    totalPenalties: 0,
    maxScore: 100,
    moves: 0,
    done: false,
    currentPlayer: "sam",
    autoPlaying: false,
    thinking: false,
    board: {},
    stats: {
      episodes_zipped: 0,
      wins: 0,
      losses: 0,
      net_points: 0,
      penalties: 0,
      saved_bpe_trajectories: 0,
      last_batch_games_per_sec: 0,
    },
    candidates: [],
    transcript: [],
  };

  getState(): ArenaGameState {
    const gk = this.state.gameKey;
    const arch = this.archivedTranscriptByGame[gk] || [];
    return {
      ...this.state,
      historyTranscript: arch.length > 0 ? [...arch, ...this.state.transcript] : this.state.transcript,
    };
  }

  private emitState(): void {
    const gk = this.state.gameKey;
    const arch = this.archivedTranscriptByGame[gk] || [];
    const combined = arch.length > 0 ? [...arch, ...this.state.transcript] : this.state.transcript;
    bodyStream.publishGame({
      ...this.state,
      transcript: this.state.transcript.slice(-24),
      historyTranscript: combined.slice(-220),
    });
  }

  private async ensureDaemon(): Promise<ArenaDaemonResponse | null> {
    if (this.proc && !this.proc.killed) return null;
    const scriptPath = resolveArenaDaemonScript();
    const pythonBin = process.env.PYTHON || "python3";

    return new Promise<ArenaDaemonResponse>((resolve, reject) => {
      const child = spawn(pythonBin, ["-u", scriptPath], { stdio: ["pipe", "pipe", "pipe"] });
      child.unref();
      this.proc = child;
      const lineReader = createInterface({ input: child.stdout });
      this.rl = lineReader;

      let booted = false;
      lineReader.on("line", (line) => {
        if (this.proc !== child) return;
        const trimmed = line.trim();
        if (!trimmed) return;
        try {
          const parsed = JSON.parse(trimmed) as ArenaDaemonResponse;
          if (!booted) {
            booted = true;
            resolve(parsed);
            return;
          }
          const next = this.pendingResolvers.shift();
          if (next) next.resolve(parsed);
        } catch {
          // ignore
        }
      });
      child.on("error", (err) => {
        if (!booted) reject(err);
      });
      child.on("close", () => {
        if (this.proc !== child) return;
        this.proc = null;
        this.rl = null;
        const drained = this.pendingResolvers.splice(0);
        for (const item of drained) {
          item.reject(new Error("Arena daemon closed"));
        }
      });
    });
  }

  private sendReq(payload: Record<string, unknown>, timeoutMs = 45000): Promise<ArenaDaemonResponse> {
    return new Promise<ArenaDaemonResponse>((resolve, reject) => {
      if (!this.proc || this.proc.killed) {
        reject(new Error("TextArena daemon is not running"));
        return;
      }
      const entry = {
        resolve: (r: ArenaDaemonResponse) => {
          clearTimeout(timer);
          resolve(r);
        },
        reject: (e: Error) => {
          clearTimeout(timer);
          reject(e);
        },
      };
      const timer = setTimeout(() => {
        const idx = this.pendingResolvers.indexOf(entry);
        if (idx >= 0) this.pendingResolvers.splice(idx, 1);
        try { this.proc?.kill("SIGKILL"); } catch { /* ignore */ }
        this.proc = null;
        this.rl = null;
        reject(new Error("Arena daemon request timed out — auto-recovering"));
      }, timeoutMs);
      timer.unref?.();
      this.pendingResolvers.push(entry);
      this.proc.stdin.write(JSON.stringify(payload) + "\n");
    });
  }

  private applyDaemonSnapshot(snap: ArenaDaemonResponse, gameKey: ArenaGameKey, turboSummary?: string): void {
    const stats = snap.stats || this.state.stats;
    const board = snap.board || {};
    const curPlayer = snap.current_player || "sam";
    const transcript = snap.transcript || [];
    const turnNum = Number(board.current_turn ?? transcript.length);
    const maxTurns = Number(board.max_turns ?? 4);
    this.state = {
      ...this.state,
      gameKind: "arena",
      gameKey,
      active: true,
      title: gameTitle(gameKey),
      room: `${String(board.mode || gameKey).split("(")[0].trim()} (Turn ${turnNum}/${maxTurns})`,
      score: stats.net_points,
      netScore: stats.net_points,
      totalPenalties: stats.penalties,
      maxScore: Math.max(10, stats.episodes_zipped * 10),
      moves: turnNum,
      done: !!snap.done,
      currentPlayer: curPlayer,
      thinking: false,
      board,
      stats,
      candidates: defaultCandidates(gameKey, curPlayer, board),
      transcript,
      lastTurboSummary: turboSummary ?? this.state.lastTurboSummary,
      error: snap.ok === false ? (snap.error || "Arena error") : undefined,
    };
  }

  async start(
    gameKey: ArenaGameKey = "truth_and_deception",
    voiceIntro = false,
    preserveAuto = false,
    clearHistory = false,
  ): Promise<ArenaGameState> {
    if (clearHistory) {
      this.archivedTranscriptByGame[gameKey] = [];
      this.completedMatchesByGame[gameKey] = 0;
    } else if (
      this.state.active &&
      this.state.gameKey === gameKey &&
      this.state.transcript.length > 1
    ) {
      const prevArch = this.archivedTranscriptByGame[gameKey] || [];
      const matchIdx = (this.completedMatchesByGame[gameKey] || 0) + 1;
      this.completedMatchesByGame[gameKey] = matchIdx;
      const nextMatchBanner: ArenaTranscriptTurn = {
        speaker: "narrator",
        name: "Round Divider",
        text: `── Completed Match #${matchIdx} · Next Round Below ──`,
        delta: 0,
        factor: 1.0,
      };
      this.archivedTranscriptByGame[gameKey] = [
        ...prevArch,
        ...this.state.transcript,
        nextMatchBanner,
      ].slice(-200);
    }
    this.matchGeneration += 1;
    if (this.stepAbort) {
      try { this.stepAbort.abort(); } catch { /* ignore */ }
      this.stepAbort = null;
    }
    // If switching to a DIFFERENT game while arena_daemon.py is blocked in an in-flight turn for the old game,
    // immediately respawn a fresh daemon (<50ms) instead of queuing behind the old game's HTTP turn!
    if (this.proc && !this.proc.killed && this.pendingResolvers.length > 0 && this.state.gameKey !== gameKey) {
      const stale = this.pendingResolvers.splice(0, this.pendingResolvers.length);
      try { this.proc.kill("SIGKILL"); } catch { /* ignore */ }
      this.proc = null;
      this.rl = null;
      for (const s of stale) {
        try { s.reject(new Error("Preempted by user game mode switch")); } catch { /* ignore */ }
      }
      this.stepping = false;
    }
    if (this.zipping) {
      this.zipCancelRequested = true;
      const tWait = Date.now();
      while (this.zipping && Date.now() - tWait < 2500) {
        await new Promise((r) => setTimeout(r, 30));
      }
    }
    if (!preserveAuto) {
      this.setAutoPlay(false, 600, false);
    }
    await this.ensureDaemon();
    const snap = await this.sendReq({ op: "start_match", game: gameKey });
    this.preSleepTranscriptCutoff = 0;
    this.applyDaemonSnapshot(snap, gameKey);
    this.state.autoPlaying = preserveAuto ? true : this.state.autoPlaying;
    this.emitState();
    if (voiceIntro && snap.last_speech) {
      publishAvatarMood({ curiosity: 0.78, excitement: 0.45 }, "curiosity", "inward", "tilted", 8);
      bodyStream.publishSpeech(snap.last_speech, "narrator");
    }
    return this.state;
  }

  async reset(): Promise<ArenaGameState> {
    return this.start(this.state.gameKey, true, false, true);
  }

  setAutoPlay(enabled: boolean, initialDelayMs = 600, emit = true): ArenaGameState {
    if (!enabled && this.zipping) {
      this.zipCancelRequested = true;
    }
    this.state.autoPlaying = enabled;
    if (!enabled) {
      if (this.autoTimer) {
        clearTimeout(this.autoTimer);
        this.autoTimer = null;
      }
      if (this.watchdogTimer) {
        clearInterval(this.watchdogTimer);
        this.watchdogTimer = null;
      }
    } else {
      // Unconditionally schedule next auto-step (even if a prior step() is finishing!) + start watchdog
      this.scheduleNextAutoStep(initialDelayMs);
      if (!this.watchdogTimer) {
        this.watchdogTimer = setInterval(() => {
          if (!this.state.autoPlaying) return;
          if (!this.stepping && !this.autoTimer && Date.now() - this.lastStepFinishedAt > 3500) {
            this.scheduleNextAutoStep(250);
          }
        }, 2500);
        this.watchdogTimer.unref?.();
      }
    }
    if (emit) {
      this.emitState();
    }
    return this.state;
  }

  private scheduleNextAutoStep(delayMs: number): void {
    if (!this.state.autoPlaying) return;
    if (this.autoTimer) clearTimeout(this.autoTimer);
    this.autoTimer = setTimeout(() => {
      this.autoTimer = null;
      if (!this.state.autoPlaying) return;
      void this.step();
    }, delayMs);
  }

  /** Immediately bypass any pending Referee wait timer the moment Referee is silenced! */
  public nudgeAutoStepIfRefereeMuted(): void {
    if (this.state.autoPlaying && !this.stepping && !this.zipping && bodyStream.isRefereeMuted()) {
      this.scheduleNextAutoStep(35);
    }
  }

  /** Query local Biggest-Lily (`127.0.0.1:8421`) for her live conversational line grounded in Sam/Twin + visible board! */
  private async generateBiggerLilyLine(userHint?: string, lilyThought?: string): Promise<string> {
    const baseUrl = (process.env.KINDERA_BIGBABYTALK_URL || "http://127.0.0.1:8421/v1").replace(/\/+$/, "");
    const lastPartnerTurn = [...this.state.transcript].reverse().find((t) => t.speaker === "sam" || t.speaker === "twin");
    const cleanRefText = (raw: string): string =>
      String(raw || "")
        .replace(/\[[^\]]*\]/g, " ")
        .replace(/[⚠️♟️⚡🌙🎯📖🧠🗣️]/g, " ")
        .replace(/\(-ΔW\)|\/\s*-ΔW/g, "")
        .replace(/×/g, "x")
        .replace(/\s+/g, " ")
        .trim()
        .slice(0, 145);
    const activeTranscript = this.state.transcript.slice(this.preSleepTranscriptCutoff);
    const lastLilyIdx = activeTranscript.map((t) => t.speaker).lastIndexOf("lily");
    const recentRefNotes = activeTranscript
      .slice(Math.max(1, lastLilyIdx >= 0 ? lastLilyIdx + 1 : 1))
      .filter((t) => t.speaker === "narrator" && t.text.trim())
      .map((t) => cleanRefText(t.text))
      .filter(Boolean)
      .slice(-2);
    const persistedLastRef = (recentRefNotes.length === 0 && this.preSleepTranscriptCutoff === 0 && Array.isArray(this.state.board.persistent_recent_turns) && this.state.board.persistent_recent_turns.length > 0)
      ? cleanRefText(String((this.state.board.persistent_recent_turns as Array<Record<string, unknown>>).slice(-1)[0]?.referee_text || ""))
      : "";
    const combinedRefStr = recentRefNotes.length > 0 ? recentRefNotes.join(" · ") : persistedLastRef;
    const excludeRefInMode =
      this.state.gameKey === "telephone" ||
      this.state.gameKey === "sam_and_lily" ||
      (this.state.gameKey === "define_and_recall" && Boolean(this.state.board.post_sleep_recall_only));
    const refNotice = (combinedRefStr && !excludeRefInMode)
      ? ` Referee note: ${combinedRefStr}.`
      : "";
    const lastSam = lastPartnerTurn?.text || "";
    const partnerWho = lastPartnerTurn?.speaker === "twin" ? "Your twin sister" : "Sam";
    const board = this.state.board;
    // Pure natural-English dialogue prompts including actual visible board options + Referee deduction feedback!
    const cleanSam = lastSam.replace(/\[[^\]]*\]/g, "").replace(/\s+/g, " ").trim().slice(0, 150);
    const whisperWord = String(board.last_whisper_word || "knight");
    const row1 = String(board.row1_val || "").slice(0, 140);
    const row2 = String(board.row2_val || "").slice(0, 150);
    const negCue = String(board.lily_coaching_cue || "Tell Sam cheerfully that you want to make a fair trade at the market.");
    const rawUserTrim = (userHint || "").trim();
    const isTelControl = /^!rung/i.test(rawUserTrim) || rawUserTrim === "Repeat sentence!";
    const customTelTarget = (this.state.gameKey === "telephone" && rawUserTrim && !isTelControl)
      ? rawUserTrim.replace(/^repeat\s+after\s+me\s*[:,-]?\s*/i, "").trim()
      : "";
    const telTarget = customTelTarget || String(board.relayed_sentence || board.target_sentence || cleanSam.replace(/^repeat\s+after\s+me\s*[:,-]?\s*/i, "")).trim();
    const isWbControl = /^!rung/i.test(rawUserTrim) || rawUserTrim === "Pick words in order!";
    let wbPos = String(board.target_pos_plural || "nouns");
    let wbSent = String(board.source_sentence || cleanSam);
    if (this.state.gameKey === "word_bag" && rawUserTrim && !isWbControl) {
      const mPos = rawUserTrim.match(/^(nouns?|verbs?|adjectives?|adverbs?)\s*[:,-]\s*(.+)$/i);
      if (mPos) {
        const rawP = mPos[1].toLowerCase();
        wbPos = rawP.endsWith("s") ? rawP : `${rawP}s`;
        wbSent = mPos[2].trim();
      } else {
        wbSent = rawUserTrim;
      }
    }
    const isPostSleepRecallOnly = this.state.gameKey === "define_and_recall" && Boolean(board.post_sleep_recall_only);
    const prompt = this.state.gameKey === "sam_and_lily"
      ? `${partnerWho} said to you: "${cleanSam}".${refNotice}${rawUserTrim ? ` (Talk naturally about: ${rawUserTrim.replace(/^topic\s*[:,-]\s*/i, "")}).` : ""} Reply naturally in first person as Lily in one or two warm conversational sentences building on what Sam said without repeating an earlier turn.`
      : this.state.gameKey === "define_and_recall"
      ? (isPostSleepRecallOnly
          ? `${cleanSam} Answer in one clear sentence stating the exact definition you remember from before your sleep cycle.`
          : `${cleanSam} Acknowledge and repeat the definition clearly in one short sentence before going to sleep.`)
      : this.state.gameKey === "vocab_puzzle"
      ? `Vocabulary Puzzle (${String(board.pos_label || "word")}): ${cleanSam}.${refNotice} Reply in one short clear sentence naming the exact ${String(board.pos_label || "word")} (or a valid thesaurus synonym) for that definition.`
      : this.state.gameKey.startsWith("gt_")
      ? `${cleanSam}${refNotice}${rawUserTrim && !/^!rung/i.test(rawUserTrim) ? ` (${rawUserTrim})` : ""} Reply in one short clear sentence committing to your exact strategic choice (${(Array.isArray(board.action_words) ? (board.action_words as string[]) : ["left", "right"]).join(" or ")}).`
      : this.state.gameKey === "repeat_first_word"
      ? `${cleanSam}${refNotice} Reply with ONLY the first word of that sentence.`
      : this.state.gameKey === "repeat_last_word"
      ? `${cleanSam}${refNotice} Reply with ONLY the last word of that sentence.`
      : this.state.gameKey === "repeat_any_word"
      ? `${cleanSam}${refNotice} Reply with ONLY one single word from that sentence.`
      : this.state.gameKey === "word_count"
      ? `${cleanSam}${refNotice} State the exact word count clearly in one short sentence.`
      : this.state.gameKey.startsWith("preschool_")
      ? `${cleanSam}${refNotice} Name a matching word in the ${String(board.set_name || "category")} set in one short clear sentence.`
      : this.state.gameKey === "telephone"
      ? `Repeat after me: ${telTarget}`
      : this.state.gameKey === "word_bag"
      ? `Word Bag — pick up all the ${wbPos} in exact order from this sentence: "${wbSent}".${refNotice}`
      : this.state.gameKey === "synonyms_antonyms"
      ? `Synonyms & Antonyms (${String(board.headword || "")} -> ${String(board.relation || "synonym")}): ${cleanSam}.${refNotice} Reply in one short clear sentence naming the exact ${String(board.relation || "synonym")}.`
      : this.state.gameKey === "math_puzzle"
      ? `Math Puzzle (${String(board.equation || cleanSam)}): ${cleanSam}.${refNotice} State the exact numeric answer clearly in one short sentence.`
      : this.state.gameKey === "whisper_chess"
      ? `${String(board.board_english || "We are playing Hand and Brain chess as White.")} Legal ${whisperWord} moves: ${String(board.legal_piece_moves || whisperWord)}. ${partnerWho} whispered '${whisperWord}' (${cleanSam}).${refNotice}${userHint ? ` ${userHint}.` : ""} Pick the strongest legal ${whisperWord} move and reply in first person as Lily in one short sentence naming your ${whisperWord} and target square.`
      : this.state.gameKey === "family_social"
      ? `${partnerWho} asked about your family and friends (${row1}; Not friends: ${row2}): ${cleanSam}.${refNotice}${userHint ? ` ${userHint}.` : ""} Reply in first person as Lily in one short accurate sentence naming that family relation and friend status.`
      : this.state.gameKey === "charades_nav"
        ? `Four doors stand ahead (${row2}). ${partnerWho} gave this clue: ${cleanSam}.${refNotice}${userHint ? ` ${userHint}.` : ""} Reply in first person as Lily in one short sentence naming the exact door that matches the clue.`
      : this.state.gameKey === "courtroom_trial"
        ? `Courtroom trial for ${row1}. Exhibits: ${row2}. Prosecutor Sam argued: ${cleanSam}.${refNotice}${userHint ? ` ${userHint}.` : ""} Reply in first person as defense lawyer Lily citing the exact alibi exhibit.`
        : this.state.gameKey === "pocket_clue"
          ? `Detective case (${row1}; Stack: ${row2}). Sam said: ${cleanSam}.${refNotice}${userHint ? ` ${userHint}.` : ""} Reply in first person as detective Lily naming the remaining suspect, room, and top stack item.`
          : this.state.gameKey === "truth_and_deception"
            ? `Fact 1: ${row1}. Fact 2: ${row2}. Sam said: ${cleanSam}.${refNotice}${userHint ? ` ${userHint}.` : ""} Reply in first person as Lily testing which fact is true.`
            : `${negCue}${refNotice}${userHint ? ` ${userHint}.` : ""}`;

    const cleanThought = String(lilyThought || "").replace(/\s+/g, " ").trim();
    const effectivePrompt = (cleanThought && this.state.gameKey !== "telephone")
      ? `${prompt} [Answer note: ${cleanThought}]`
      : prompt;

    const memNote = (!isPostSleepRecallOnly && this.preSleepTranscriptCutoff === 0 && typeof board.persistent_memory_note === "string")
      ? board.persistent_memory_note.trim()
      : "";
    const liveSysPrompt = !isPostSleepRecallOnly ? getSystemPrompt() : "";
    const sysPrefix: Array<{ role: string; content: string }> = [
      ...(liveSysPrompt ? [{ role: "system", content: liveSysPrompt }] : []),
      ...(memNote ? [{ role: "system", content: memNote }] : []),
    ];

    // Thread persistent cross-match + live post-sleep Sam/Twin <-> Lily dialogue history into Lily's KV window!
    // CRITICAL: When `isPostSleepRecallOnly` is true (after Define & Recall's sleep cycle) or after Force Sleep flush,
    // pre-sleep turns are 100% FLUSHED from the prompt so Lily cannot cheat from short-term prompt context!
    const threadedDialogue: Array<{ role: string; content: string }> = [];
    const includeRefInThread = this.state.gameKey !== "sam_and_lily";
    if (!isPostSleepRecallOnly) {
      const livePairs: Array<{ p: string; l: string; r: string }> = [];
      let pendingPartner = "";
      let pendingRefs: string[] = [];
      const postCutoff = this.state.transcript.slice(this.preSleepTranscriptCutoff);
      for (let i = 0; i < postCutoff.length; i++) {
        const t = postCutoff[i];
        if ((t as unknown as Record<string, unknown>).silent) continue;
        if (t.speaker === "sam" || t.speaker === "twin") {
          const cleanP = t.text.replace(/\[[^\]]*\]/g, "").replace(/\s+/g, " ").trim().slice(0, 360);
          pendingPartner = (includeRefInThread && pendingRefs.length > 0)
            ? `${cleanP} (Referee note: ${pendingRefs.slice(-1)[0]})`
            : cleanP;
          pendingRefs = [];
        } else if (includeRefInThread && t.speaker === "narrator" && i > 0 && t.text.trim()) {
          const cr = cleanRefText(t.text);
          if (cr) {
            if (livePairs.length > 0 && !pendingPartner) {
              livePairs[livePairs.length - 1].r = livePairs[livePairs.length - 1].r
                ? `${livePairs[livePairs.length - 1].r} · ${cr}`.slice(0, 220)
                : cr;
            } else {
              pendingRefs.push(cr);
            }
          }
        } else if (t.speaker === "lily" && t.text.trim()) {
          livePairs.push({
            p: pendingPartner,
            l: t.text.replace(/\[[^\]]*\]/g, "").replace(/\s+/g, " ").trim().slice(0, 360),
            r: "",
          });
          pendingPartner = "";
        }
      }
      if (this.preSleepTranscriptCutoff === 0 && Array.isArray(board.persistent_recent_turns)) {
        for (const rt of (board.persistent_recent_turns as Array<Record<string, unknown>>).slice(-140)) {
          const pt = String(rt.partner_text || "").replace(/\s+/g, " ").trim().slice(0, 360);
          const lt = String(rt.lily_text || "").replace(/\s+/g, " ").trim().slice(0, 360);
          const rf = includeRefInThread ? cleanRefText(String(rt.referee_text || "")) : "";
          if (pt && lt) {
            threadedDialogue.push({ role: "user", content: rf ? `${pt} (Referee note: ${rf})` : pt });
            threadedDialogue.push({ role: "assistant", content: lt });
          }
        }
      }
      for (const pr of livePairs) {
        const pWithRef = (includeRefInThread && pr.r) ? `${pr.p} (Referee note: ${pr.r})`.trim() : pr.p;
        if (pWithRef) threadedDialogue.push({ role: "user", content: pWithRef });
        if (pr.l) threadedDialogue.push({ role: "assistant", content: pr.l });
      }
    }

    const ctrl = new AbortController();
    this.stepAbort = ctrl;
    const timeoutTimer = setTimeout(() => ctrl.abort(), 26000);
    timeoutTimer.unref?.();
    try {
      const resp = await fetch(`${baseUrl}/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: ctrl.signal,
        body: JSON.stringify({
          model: "bigger-lily-202m",
          stream: false,
          temperature: this.state.gameKey === "telephone"
            ? 0.22
            : (this.state.gameKey === "repeat_first_word" || this.state.gameKey === "repeat_last_word" || this.state.gameKey === "repeat_any_word")
              ? 0.24
              : this.state.gameKey === "word_bag"
                ? 0.28
                : cleanThought
                  ? (this.state.gameKey === "sam_and_lily" ? 0.48 : 0.30)
                  : 0.72,
          top_p: cleanThought ? 0.88 : 0.92,
          max_tokens: (this.state.gameKey === "repeat_first_word" || this.state.gameKey === "repeat_last_word" || this.state.gameKey === "repeat_any_word") ? 14 : (this.state.gameKey === "telephone" || this.state.gameKey === "word_bag" || this.state.gameKey === "sam_and_lily") ? 38 : 30,
          messages: this.state.gameKey === "telephone"
            ? [
                ...sysPrefix,
                ...threadedDialogue,
                { role: "user", content: "Repeat after me: Warm sunlight sparkles across the calm river." },
                { role: "assistant", content: "Warm sunlight sparkles across the calm river." },
                { role: "user", content: "Repeat after me: The little robin sang beside the wooden barn." },
                { role: "assistant", content: "The little robin sang beside the wooden barn." },
                { role: "user", content: "Repeat after me: Two bright lanterns glowed near the quiet cottage." },
                { role: "assistant", content: "Two bright lanterns glowed near the quiet cottage." },
                { role: "user", content: effectivePrompt },
              ]
            : this.state.gameKey === "word_bag"
            ? [
                ...sysPrefix,
                ...threadedDialogue,
                { role: "user", content: "Word Bag — pick up all the adjectives in exact order from this sentence: \"The golden owls quietly observed the mossy gardens.\"" },
                { role: "assistant", content: "golden, mossy" },
                { role: "user", content: effectivePrompt },
              ]
            : this.state.gameKey.startsWith("gt_")
            ? [
                ...sysPrefix,
                { role: "user", content: "Pure Coordination: We both win +15 if we choose the same option (left or right), and lose -5 if we mismatch. I choose left — match me! Reply in one short clear sentence committing to your exact strategic choice (left or right)." },
                { role: "assistant", content: "I choose left so we coordinate together!" },
                { role: "user", content: "Anti-Coordination (Split Doors): We both win +15 if we take different doors (north or south), and lose -10 if we collide on the same door. I am taking north! Reply in one short clear sentence committing to your exact strategic choice (north or south)." },
                { role: "assistant", content: "I choose south so we take different doors without colliding!" },
                { role: "user", content: "Iterated Share vs Keep: Mutual share wins +12 each, while mutual keep loses -8 each. I choose share! Reply in one short clear sentence committing to your exact strategic choice (share or keep)." },
                { role: "assistant", content: "I choose share so we both cooperate and win together!" },
                ...threadedDialogue,
                { role: "user", content: effectivePrompt },
              ]
            : this.state.gameKey === "repeat_first_word"
            ? [
                ...sysPrefix,
                { role: "user", content: "Repeat First Word — repeat ONLY the FIRST word in this sentence: \"Goodbye quiet little owl.\" Reply with ONLY the first word of that sentence." },
                { role: "assistant", content: "goodbye" },
                { role: "user", content: "Repeat First Word — repeat ONLY the FIRST word in this sentence: \"Lanterns glowed beside the harbor.\" Reply with ONLY the first word of that sentence." },
                { role: "assistant", content: "lanterns" },
                ...threadedDialogue,
                { role: "user", content: effectivePrompt },
              ]
            : this.state.gameKey === "repeat_last_word"
            ? [
                ...sysPrefix,
                { role: "user", content: "Repeat Last Word — repeat ONLY the LAST word in this sentence: \"Warm lanterns waved goodbye.\" Reply with ONLY the last word of that sentence." },
                { role: "assistant", content: "goodbye" },
                { role: "user", content: "Repeat Last Word — repeat ONLY the LAST word in this sentence: \"Two quiet owls rested softly.\" Reply with ONLY the last word of that sentence." },
                { role: "assistant", content: "softly" },
                ...threadedDialogue,
                { role: "user", content: effectivePrompt },
              ]
            : this.state.gameKey === "repeat_any_word"
            ? [
                ...sysPrefix,
                { role: "user", content: "Repeat Any Word — repeat ANY ONE word from this sentence: \"Bright lanterns guided our boat.\" Reply with ONLY one single word from that sentence." },
                { role: "assistant", content: "lanterns" },
                { role: "user", content: "Repeat Any Word — repeat ANY ONE word from this sentence: \"Friendly neighbors waved goodbye.\" Reply with ONLY one single word from that sentence." },
                { role: "assistant", content: "goodbye" },
                ...threadedDialogue,
                { role: "user", content: effectivePrompt },
              ]
            : this.state.gameKey === "word_count"
            ? [
                ...sysPrefix,
                { role: "user", content: "Counting — how many words are in this sentence: \"Warm lanterns glowed beside the harbor.\"? State the exact word count clearly." },
                { role: "assistant", content: "There are 6 words in that sentence!" },
                { role: "user", content: "Counting — how many words are in this sentence: \"Two quiet owls rested.\"? State the exact word count clearly." },
                { role: "assistant", content: "There are 4 words in that sentence!" },
                ...threadedDialogue,
                { role: "user", content: effectivePrompt },
              ]
            : this.state.gameKey.startsWith("preschool_")
            ? [
                ...sysPrefix,
                { role: "user", content: "Animals Set: Name a word in the Animals set! Choices: rabbit, table, blue, cloud." },
                { role: "assistant", content: "A rabbit is an animal!" },
                { role: "user", content: "Colors Set: Name a word in the Colors set! Choices: green, puppy, spoon, river." },
                { role: "assistant", content: "Green is a color!" },
                ...threadedDialogue,
                { role: "user", content: effectivePrompt },
              ]
            : this.state.gameKey === "define_and_recall"
            ? (isPostSleepRecallOnly
                ? [
                    { role: "user", content: effectivePrompt },
                  ]
                : [
                    ...sysPrefix,
                    { role: "user", content: "Before your sleep cycle, learn and remember this definition: A 'sunscroll' is a warm cedar map tube sealed with golden wax. Repeat what a 'sunscroll' is before going to sleep!" },
                    { role: "assistant", content: "I will remember through my sleep cycle that a sunscroll is a warm cedar map tube sealed with golden wax!" },
                    { role: "user", content: effectivePrompt },
                  ])
            : this.state.gameKey === "sam_and_lily"
            ? [
                ...sysPrefix,
                { role: "user", content: "Sam said to you: \"Hey Lily, the harbor water looks like glass tonight — what kind of story or game should we invent on the porch?\" Reply naturally in first person as Lily." },
                { role: "assistant", content: "Let's invent a lighthouse riddle game where every lantern color points to a hidden island clue — which color should be our secret signal, Sam?" },
                ...threadedDialogue,
                { role: "user", content: effectivePrompt },
              ]
            : this.state.gameKey === "vocab_puzzle"
            ? [
                ...sysPrefix,
                { role: "user", content: "Vocabulary Puzzle (noun): Find the word for this dictionary definition: 'a portable lamp with a protective case and a handle for carrying light outdoors'. Choices: lantern, timid, gather, meadow." },
                { role: "assistant", content: "The word for that definition is lantern!" },
                { role: "user", content: "Vocabulary Puzzle (adjective): Which word (or valid thesaurus synonym) matches this dictionary definition: 'ready to face danger or difficulty with steady courage'?" },
                { role: "assistant", content: "That definition describes the adjective brave!" },
                ...threadedDialogue,
                { role: "user", content: effectivePrompt },
              ]
            : this.state.gameKey === "synonyms_antonyms"
            ? [
                ...sysPrefix,
                { role: "user", content: "Synonyms & Antonyms (brave -> synonym): What is a synonym (same meaning) for 'brave'? Choices: bold, timid, clean, quiet.. Reply in one short clear sentence naming the exact synonym." },
                { role: "assistant", content: "A synonym for brave is bold!" },
                { role: "user", content: "Synonyms & Antonyms (ancient -> antonym): What is an antonym (opposite meaning) for 'ancient'? Choices: modern, old, quiet, warm.. Reply in one short clear sentence naming the exact antonym." },
                { role: "assistant", content: "An antonym for ancient is modern!" },
                ...threadedDialogue,
                { role: "user", content: effectivePrompt },
              ]
            : this.state.gameKey === "math_puzzle"
            ? [
                ...sysPrefix,
                { role: "user", content: "Math Puzzle (8 + 5 = ?): If Lily has 8 apples and finds 5 more, what is 8 + 5?. State the exact numeric answer clearly in one short sentence." },
                { role: "assistant", content: "8 plus 5 equals 13!" },
                { role: "user", content: "Math Puzzle (3x + 4 = 19): Solve the equation for x: 3x + 4 = 19.. State the exact numeric answer clearly in one short sentence." },
                { role: "assistant", content: "Subtracting 4 gives 15, so x = 5!" },
                ...threadedDialogue,
                { role: "user", content: effectivePrompt },
              ]
            : [
                ...sysPrefix,
                { role: "user", content: "Let us play together with Sam and remember what we say across turns." },
                { role: "assistant", content: "I would love to play! I will listen carefully to Sam and reply clearly." },
                ...threadedDialogue,
                { role: "user", content: effectivePrompt },
              ],
        }),
      });
      if (resp.ok) {
        const data = (await resp.json()) as any;
        void fetchAndBroadcastMechInterp();
        return String(data?.choices?.[0]?.message?.content || "")
          .replace(/^["']+|["']+$/g, "")
          .replace(/\s+/g, " ")
          .trim();
      }
      return "__SERVER_TIMEOUT__";
    } catch {
      return "__SERVER_TIMEOUT__";
    } finally {
      clearTimeout(timeoutTimer);
      if (this.stepAbort === ctrl) this.stepAbort = null;
    }
  }

  /** Optional Stage-1 silent Chain-of-Thought scratchpad before Lily speaks her graded concise answer! */
  private async generateLilyThoughtScratchpad(userHint?: string): Promise<string> {
    const baseUrl = (process.env.KINDERA_BIGBABYTALK_URL || "http://127.0.0.1:8421/v1").replace(/\/+$/, "");
    const lastPartner = [...(this.state.transcript || [])].reverse().find((t) => t.speaker === "sam" || t.speaker === "twin");
    const cue = String(lastPartner?.text || userHint || this.state.title || "").slice(0, 280);
    if (!cue) return "";
    try {
      const r = await fetch(`${baseUrl}/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "bigger-lily-202m",
          stream: false,
          temperature: 0.32,
          top_p: 0.88,
          max_tokens: 24,
          messages: [
            { role: "user", content: `${cue}\nThink quietly step by step in one short sentence to find the exact concise answer.` },
          ],
        }),
      });
      if (!r.ok) return "";
      const d = (await r.json()) as any;
      return String(d?.choices?.[0]?.message?.content || "")
        .replace(/^["']+|["']+$/g, "")
        .replace(/\s+/g, " ")
        .trim();
    } catch {
      return "";
    }
  }

  /** Step one voiced turn (Sam in `Reed`, Lily in `Ava (Premium)` + 3D lip-sync, Referee in `Daniel`). */
  async step(userHint?: string): Promise<ArenaGameState> {
    if (this.zipping) {
      return this.state;
    }
    if (this.stepping && Date.now() - this.stepStartedAt < 27000) {
      if (this.state.autoPlaying) {
        this.scheduleNextAutoStep(900);
      }
      return this.state;
    }
    this.stepping = true;
    this.stepStartedAt = Date.now();
    try {
      if (!this.state.active || !this.proc) {
        await this.start(this.state.gameKey, false, this.state.autoPlaying);
      }
      if (this.state.done) {
        const keepAuto = this.state.autoPlaying;
        if (bodyStream.isRefereeMuted()) {
          // Zero wait on silenced Referee match-intro: start new round AND step Turn 1 immediately!
          await this.start(this.state.gameKey, false, keepAuto);
        } else {
          const restarted = await this.start(this.state.gameKey, true, keepAuto);
          if (keepAuto) {
            const introText = restarted.transcript[0]?.text || "";
            this.scheduleNextAutoStep(Math.max(2600, estimateSpeechDurationMs(introText) + 450));
          }
          return restarted;
        }
      }

      const stepGen = this.matchGeneration;
      const stepKey = this.state.gameKey;
      this.state.thinking = true;
      this.emitState();

      let lilyUtterance = "";
      let lilyThought = "";
      if (this.state.currentPlayer === "lily" && process.env.KINDERA_MUTE !== "1") {
        publishAvatarMood({ curiosity: 0.72, calm: 0.35 }, "curiosity", "inward", "tilted", 8);
        if (isGlobalCotEnabled()) {
          lilyThought = await this.generateLilyThoughtScratchpad(userHint);
        }
        lilyUtterance = await this.generateBiggerLilyLine(userHint, lilyThought);
      }
      if (this.matchGeneration !== stepGen || this.state.gameKey !== stepKey) {
        return this.state;
      }
      if (lilyUtterance === "__SERVER_TIMEOUT__") {
        // Server or GPU was busy (e.g., Metal DiLoCo step) — NEVER misclassify a timeout as a silent-turn weight foul!
        this.state.thinking = false;
        const lastEntry = this.state.transcript[this.state.transcript.length - 1];
        const retryMsg = "⏳ Model backend busy during GPU meshing — retrying Lily's turn with 0 penalty.";
        if (!lastEntry || lastEntry.text !== retryMsg) {
          this.state.transcript.push({
            speaker: "narrator",
            name: "Referee",
            text: retryMsg,
            delta: 0,
            factor: 1.0,
          });
        }
        this.emitState();
        if (this.state.autoPlaying) {
          this.scheduleNextAutoStep(1200);
        }
        return this.state;
      }

      const snap = await this.sendReq({
        op: "step_match",
        lily_utterance: lilyUtterance,
        lily_thought: lilyThought,
        user_hint: userHint || "",
      });
      if (this.matchGeneration !== stepGen || this.state.gameKey !== stepKey) {
        return this.state;
      }
      this.applyDaemonSnapshot(snap, stepKey);
      this.emitState();

      if (snap.sleep_cycle_consolidated || snap.auto_sleep_triggered) {
        const isDefRecSleep = Boolean(snap.sleep_cycle_consolidated);
        if (isDefRecSleep) {
          // Strict KV cache clear across Define & Recall's sleep cycle: cut off all pre-sleep turns from future prompts!
          this.preSleepTranscriptCutoff = this.state.transcript.length;
        }
        bodyStream.publish({
          t: Date.now(),
          idle: false,
          sleeping: true,
          dominant: "calm",
          gaze: "inward",
          affect: { calm: 0.96 },
          head: { tilt: "bowed", degrees: 11 },
          breath: { periodMs: 5800 },
        });
        setTimeout(() => {
          bodyStream.publish({
            t: Date.now(),
            idle: false,
            sleeping: false,
            dominant: "curiosity",
            gaze: "you",
            affect: { calm: 0.65, curiosity: 0.60 },
            head: { tilt: "level", degrees: 4 },
            breath: { periodMs: 3700 },
          });
        }, isDefRecSleep ? 1350 : 750);
      }

      const spk = snap.last_speaker || "narrator";
      const speech = snap.last_speech || "";
      const refMuted = bodyStream.isRefereeMuted();
      let totalWaitMs = refMuted ? 45 : 1600;

      if (speech) {
        if (spk === "lily") {
          const aff = await inferAffect(speech);
          const partnerLine = [...(this.state.transcript || [])].reverse().find((tr) => tr.speaker === "sam")?.text || "";
          const isSimon = this.state.gameKey === "simon_says_body";
          const simonSaid = /\bsimon\s+says\b/i.test(partnerLine);
          const partnerTarget = isSimon ? inferGestureFromText(partnerLine) : null;
          const lilyGest = inferGestureFromText(speech);
          const motorRes = await queryOrTrainBackendMotor({
            cueText: isSimon && simonSaid ? `${partnerLine}\n${speech}` : speech,
            targetGesture: isSimon ? (simonSaid ? partnerTarget : "hold_still") : null,
            reward: Math.max(1.5, Math.abs(Number(snap.score_delta ?? 4))),
          });
          let chosenGest: VoluntaryGestureKey | null = null;
          if (isSimon && !simonSaid && (!lilyGest || lilyGest === "hold_still")) {
            chosenGest = null;
          } else if (lilyGest && lilyGest !== "hold_still") {
            chosenGest = lilyGest;
          } else if (isSimon && simonSaid && partnerTarget && partnerTarget !== "hold_still") {
            chosenGest = (motorRes && motorRes.gesture !== "hold_still" ? motorRes.gesture : partnerTarget);
          } else if (motorRes && motorRes.prob >= 0.20 && motorRes.gesture !== "hold_still" && motorRes.gesture !== "close_eyes") {
            chosenGest = motorRes.gesture;
          }
          bodyStream.publish({
            t: Date.now(),
            idle: false,
            dominant: "confidence",
            gaze: chosenGest === "close_eyes" ? "inward" : "you",
            affect: aff,
            head: { tilt: chosenGest === "bow_head" ? "bowed" : "lifted", degrees: chosenGest === "bow_head" ? 10 : 6 },
            breath: { periodMs: 3700 },
            ...(chosenGest ? { gesture: chosenGest, posture: GESTURE_POSTURE_LABELS[chosenGest] } : {}),
          });
          bodyStream.publishSpeech(speech, "lily");
          totalWaitMs = estimateSpeechDurationMs(speech) + (refMuted ? 120 : 380);
        } else if (spk === "twin") {
          // Lily's 3D Twin speaks her neural chess hint while Lily listens!
          publishAvatarMood({ curiosity: 0.72, affection: 0.45 }, "curiosity", "inward", "tilted", 6);
          bodyStream.publishSpeech(speech, "twin");
          totalWaitMs = estimateSpeechDurationMs(speech) + (refMuted ? 120 : 380);
        } else if (spk === "sam") {
          publishAvatarMood({ curiosity: 0.7, uncertainty: 0.25 }, "curiosity", "inward", "tilted", 7);
          bodyStream.publishSpeech(speech, "sam");
          totalWaitMs = estimateSpeechDurationMs(speech) + (refMuted ? 120 : 380);
        } else if (!refMuted) {
          bodyStream.publishSpeech(speech, "narrator");
          totalWaitMs = estimateSpeechDurationMs(speech) + 380;
        }
      }

      if (snap.action_note && !refMuted) {
        bodyStream.publishSpeech(snap.action_note, "narrator");
        totalWaitMs += estimateSpeechDurationMs(snap.action_note) + 300;
      }

      const turnDelta = Number(snap.score_delta ?? 0);
      const turnFactor = Number(snap.score_factor ?? 1.0);
      if (turnDelta !== 0 || Math.abs(turnFactor - 1.0) > 1e-4) {
        const isSilentFoul = Boolean((snap as unknown as Record<string, unknown>).silent_turn) || !speech.trim();
        const dampAction = isSilentFoul
          ? "__SILENCE__"
          : (Array.isArray(snap.oov_tokens) && snap.oov_tokens.length > 0)
            ? snap.oov_tokens.join(" ")
            : speech;
        void applyGameRewardWeightUpdate(turnDelta, dampAction, isSilentFoul ? 4.8e-4 : 3.8e-4, snap.target_text || "", turnFactor);
      } else if (snap.target_text) {
        // Beginner (<950 Elo) no-penalty scaffolding: 0 negative penalty on Lily's attempt, gentle positive demonstration toward target_text!
        void applyGameRewardWeightUpdate(3, snap.target_text, 1.8e-4, snap.target_text, 1.05);
      }

      if (snap.verdict_speech) {
        const delta = turnDelta;
        if (delta > 0) {
          publishAvatarMood({ joy: 0.95, excitement: 0.85 }, "joy", "you", "lifted", 12);
        } else {
          publishAvatarMood({ uncertainty: 0.65, sadness: 0.35 }, "uncertainty", "inward", "bowed", 8);
        }
        if (!refMuted) {
          bodyStream.publishSpeech(snap.verdict_speech, "narrator");
          totalWaitMs += estimateSpeechDurationMs(snap.verdict_speech) + 400;
        }
      } else if (turnDelta <= -10) {
        publishAvatarMood({ uncertainty: 0.78, sadness: 0.48 }, "uncertainty", "inward", "bowed", 9);
      }

      if (this.state.autoPlaying) {
        const minHoldMs = this.state.done ? (refMuted ? 1450 : 2400) : (refMuted ? 220 : 2200);
        this.scheduleNextAutoStep(Math.max(minHoldMs, totalWaitMs));
      }
      return this.state;
    } catch (err: unknown) {
      this.state.thinking = false;
      this.state.error = err instanceof Error ? err.message : String(err);
      this.emitState();
      if (this.state.autoPlaying) {
        this.scheduleNextAutoStep(bodyStream.isRefereeMuted() ? 400 : 2000);
      }
      return this.state;
    } finally {
      this.stepping = false;
      this.lastStepFinishedAt = Date.now();
      if (this.state.autoPlaying && !this.autoTimer) {
        this.scheduleNextAutoStep(bodyStream.isRefereeMuted() ? 80 : 2200);
      }
    }
  }

  /**
   * ⚡ Streaming Live-Countdown Neural Zip (`0` TTS delay):
   * Steps 1 neural game at a time on `:8421` and streams `zipRemaining` (`N -> N-1 -> ... -> 0`)
   * over SSE after every completed game so the dashboard countdown and scoreboard update live!
   */
  async turboZip(episodes = 25, gameKey?: ArenaGameKey, voiceSummary = true): Promise<ArenaGameState> {
    if (this.zipping) {
      this.zipCancelRequested = true;
      return this.state;
    }
    const total = Math.max(1, Math.min(1000000, Math.round(Number(episodes) || 25)));
    const targetKey = gameKey || this.state.gameKey;
    const wasAutoPlaying = this.state.autoPlaying;
    this.setAutoPlay(false);
    if (this.stepAbort) {
      try { this.stepAbort.abort(); } catch { /* ignore */ }
    }
    this.zipCancelRequested = false;
    this.zipping = true;
    this.state = {
      ...this.state,
      gameKey: targetKey,
      zipping: true,
      zipTotal: total,
      zipRemaining: total,
      lastTurboSummary: `⚡ Zipping ${total} neural games (${total} remaining)…`,
    };
    this.emitState();

    await (async () => {
      const waitStart = Date.now();
      while (this.stepping && Date.now() - waitStart < 4500) {
        await new Promise((r) => setTimeout(r, 35));
      }
      const t0 = Date.now();
      let completed = 0;
      let lastLilyMove = "move";
      // Split larger runs into up to 8 chunks (min 16 eps/chunk so small batches like 10 games execute in 1 zero-overhead IPC call; capped at 2,500 eps/chunk up to 1,000,000 games)
      const chunk = total <= 20000
        ? Math.max(Math.min(total, 16), Math.ceil(total / Math.min(total, 8)))
        : 2500;
      let daemonElapsedMsSum = 0;
      const startPts = this.state.gameKey === targetKey ? Number(this.state.stats.score_points ?? this.state.stats.net_points ?? 100) : 100;
      let prevChunkPts = startPts;
      let lastTargetText = "";
      try {
        await this.ensureDaemon();
        while (completed < total && !this.zipCancelRequested) {
          const stepEps = Math.min(chunk, total - completed);
          const snap = await this.sendReq(
            {
              op: "turbo_zip",
              episodes: stepEps,
              game: targetKey,
            },
            120000,
          );
          const didEps = Number(snap.turbo_batch_episodes ?? stepEps);
          completed += didEps;
          daemonElapsedMsSum += Math.max(0.2, Number(snap.elapsed_ms ?? 1));
          const remaining = Math.max(0, total - completed);
          const gps = Math.round((completed * 1000) / Math.max(1, daemonElapsedMsSum));
          const stats = snap.stats || this.state.stats;
          const winPct = stats.episodes_zipped > 0
            ? ((100 * stats.wins) / stats.episodes_zipped).toFixed(1)
            : "0.0";
          const curPts = Number(stats.score_points ?? stats.net_points ?? 100).toFixed(1);
          const multF = Number(stats.mult_factor ?? (Number(curPts) / 100)).toFixed(2);
          const summary = remaining > 0 && !this.zipCancelRequested
            ? `⚡ Zipping ${completed}/${total} (${remaining} remaining · ${gps} games/sec) · Win rate ${winPct}% · Score ${curPts} pts (×${multF})`
            : `⚡ Zipped ${completed} neural games in ${Math.round(daemonElapsedMsSum)} ms (${gps} games/sec) · Win rate ${winPct}% · Score ${curPts} pts (×${multF}) · ${stats.saved_bpe_trajectories} winning BPE rollouts saved!`;
          this.applyDaemonSnapshot(snap, targetKey, summary);
          this.state.zipping = remaining > 0 && !this.zipCancelRequested;
          this.state.zipTotal = total;
          this.state.zipRemaining = this.state.zipping ? remaining : 0;
          this.emitState();
          if (remaining > 0 && !this.zipCancelRequested) {
            await new Promise((r) => setImmediate(r));
          }

          lastLilyMove = [...(snap.transcript || [])].reverse().find((t) => t.speaker === "lily")?.text || lastLilyMove;
          if (snap.target_text) lastTargetText = snap.target_text;
          const curPtsNum = Number(stats.score_points ?? stats.net_points ?? prevChunkPts);
          const chunkDelta = Math.round((curPtsNum - prevChunkPts) * 10) / 10;
          const chunkRatio = Math.max(0.40, Math.min(1.25, curPtsNum / Math.max(10, Math.abs(prevChunkPts) || 100)));
          prevChunkPts = curPtsNum;
          if (Math.abs(chunkDelta) >= 0.5 || Math.abs(chunkRatio - 1.0) > 1e-3) {
            void applyGameRewardWeightUpdate(Math.max(-45, Math.min(35, chunkDelta)), `⚡ Zip ${targetKey}: ${lastLilyMove}`, 3.8e-4, lastTargetText, chunkRatio);
          }
          if (targetKey === "simon_says_body") {
            const lastSamCue = [...(snap.transcript || [])].reverse().find((t) => t.speaker === "sam")?.text || lastTargetText;
            const tgtGest = inferGestureFromText(lastTargetText || lastSamCue);
            if (lastSamCue && tgtGest) {
              void queryOrTrainBackendMotor({ cueText: lastSamCue, targetGesture: tgtGest, reward: 2.8 });
            }
          }
        }

        if (completed > 0 && !this.zipCancelRequested && voiceSummary && process.env.KINDERA_MUTE !== "1") {
          const gpsRound = Math.max(1, Math.round((completed * 1000) / Math.max(1, daemonElapsedMsSum)));
          publishAvatarMood({ excitement: 0.88, joy: 0.82 }, "excitement", "you", "lifted", 11);
          bodyStream.publishSpeech(
            `Zipped ${completed} training games at ${gpsRound} games per second!`,
            "narrator",
          );
        }
      } catch (err: unknown) {
        this.state.error = err instanceof Error ? err.message : String(err);
      } finally {
        const wasCanceled = this.zipCancelRequested;
        this.zipping = false;
        this.zipCancelRequested = false;
        this.state.zipping = false;
        this.state.zipRemaining = 0;
        this.lastStepFinishedAt = Date.now();
        this.emitState();
        if (wasAutoPlaying && !wasCanceled) {
          this.setAutoPlay(true, 2600);
        }
      }
    })();

    return this.state;
  }

  shutdown(): void {
    this.setAutoPlay(false);
    if (this.rl) {
      try { this.rl.close(); } catch { /* ignore */ }
      this.rl = null;
    }
    if (this.proc && !this.proc.killed) {
      try { this.proc.stdin.write(JSON.stringify({ op: "quit" }) + "\n"); } catch { /* ignore */ }
      try { this.proc.kill("SIGTERM"); } catch { /* ignore */ }
      this.proc = null;
    }
  }
}

export const arenaPlayer = new ArenaGameController();
