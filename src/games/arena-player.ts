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
import { findOutOfDictionaryTokens, getSystemDictionarySet } from "./dictionary-guard.js";
import { getSystemPrompt } from "./system-prompt-store.js";

let _proceduralLexiconPool: string[] | null = null;
function getProceduralLexiconPool(): string[] {
  if (_proceduralLexiconPool) return _proceduralLexiconPool;
  const rawSet = getSystemDictionarySet();
  const pool: string[] = [];
  for (const w of rawSet) {
    if (/^[a-z]{4,7}$/.test(w)) {
      pool.push(w);
    }
  }
  pool.sort();
  // Deterministic stride subsample (~4,096 common-length lexicon entries) so sampling is O(1)
  const stride = Math.max(1, Math.floor(pool.length / 4096));
  const sub: string[] = [];
  for (let i = 0; i < pool.length; i += stride) {
    sub.push(pool[i]);
  }
  _proceduralLexiconPool = sub.length >= 64 ? sub : pool;
  return _proceduralLexiconPool;
}

/**
 * Pure algorithmic / procedural few-shot generator (ZERO hand-written / LLM-authored prose!).
 * Every demonstration is synthesized on the fly from seeded PRNG integer payoffs, numeric argmax,
 * integer equations, or random dictionary word tuples disjoint from the active prompt's tokens.
 */
export function buildProceduralFewShots(
  rawGameKey: ArenaGameKey,
  promptText: string,
  board: Record<string, unknown>,
  seedBase: number,
): Array<{ role: string; content: string }> {
  const { baseKey: gameKey } = unwrapCoopGameKey(rawGameKey);
  const pool = getProceduralLexiconPool();
  if (pool.length < 16) return [];
  const forbidden = new Set<string>(
    (promptText.toLowerCase().match(/[a-z]{2,}/g) || []),
  );
  if (Array.isArray(board.action_words)) {
    for (const aw of board.action_words) {
      forbidden.add(String(aw || "").toLowerCase());
    }
  }
  let s = (Math.abs(Math.trunc(seedBase)) * 2654435761 + 1013904223) >>> 0;
  const nextU32 = (): number => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s;
  };
  const nextInt = (lo: number, hiInclusive: number): number =>
    lo + (nextU32() % Math.max(1, hiInclusive - lo + 1));
  const pickWord = (usedLocal: Set<string>): string => {
    for (let tries = 0; tries < 32; tries++) {
      const cand = pool[nextU32() % pool.length];
      if (!forbidden.has(cand) && !usedLocal.has(cand)) {
        usedLocal.add(cand);
        return cand;
      }
    }
    return pool[nextU32() % pool.length];
  };
  const used = new Set<string>();

  if (gameKey.startsWith("gt_")) {
    const out: Array<{ role: string; content: string }> = [];
    for (let k = 0; k < 2; k++) {
      const opt0 = pickWord(used);
      const opt1 = pickWord(used);
      const hi = nextInt(9, 19);
      const lo = -nextInt(2, 9);
      const p0 = k % 2 === 0 ? hi : lo;
      const p1 = k % 2 === 0 ? lo : hi;
      const fmt = (n: number) => (n >= 0 ? `+${n}` : `${n}`);
      // Numerical argmax over procedurally drawn integer payoffs — zero authored prose
      const best = p0 >= p1 ? opt0 : opt1;
      out.push({
        role: "user",
        content: `(${opt0}: ${fmt(p0)}, ${opt1}: ${fmt(p1)}) -> (${opt0} | ${opt1})?`,
      });
      out.push({ role: "assistant", content: best });
    }
    return out;
  }

  if (gameKey === "repeat_first_word" || gameKey === "repeat_last_word" || gameKey === "repeat_any_word") {
    const out: Array<{ role: string; content: string }> = [];
    for (let k = 0; k < 2; k++) {
      const seq = [pickWord(used), pickWord(used), pickWord(used), pickWord(used)];
      const tag = gameKey === "repeat_first_word" ? "[0]" : gameKey === "repeat_last_word" ? "[-1]" : "[i]";
      const ans = gameKey === "repeat_first_word" ? seq[0] : gameKey === "repeat_last_word" ? seq[seq.length - 1] : seq[1];
      out.push({ role: "user", content: `"${seq.join(" ")}" ${tag} -> ?` });
      out.push({ role: "assistant", content: ans });
    }
    return out;
  }

  if (gameKey === "word_count") {
    const curWords = (String(board.source_sentence || "").trim().split(/\s+/).filter(Boolean)).length;
    const out: Array<{ role: string; content: string }> = [];
    const lens: number[] = [];
    for (let cand = 3; cand <= 7 && lens.length < 2; cand++) {
      if (cand !== curWords) lens.push(cand);
    }
    for (const n of lens) {
      const seq = Array.from({ length: n }, () => pickWord(used));
      out.push({ role: "user", content: `"${seq.join(" ")}" -> #?` });
      out.push({ role: "assistant", content: String(seq.length) });
    }
    return out;
  }

  if (gameKey === "telephone") {
    const out: Array<{ role: string; content: string }> = [];
    for (let k = 0; k < 2; k++) {
      const seq = [pickWord(used), pickWord(used), pickWord(used), pickWord(used)].join(" ");
      out.push({ role: "user", content: `${seq} ->` });
      out.push({ role: "assistant", content: seq });
    }
    return out;
  }

  if (gameKey === "math_puzzle") {
    const a = nextInt(3, 17);
    const b = nextInt(4, 16);
    const m = nextInt(2, 6);
    const x = nextInt(2, 9);
    const c = nextInt(1, 11);
    return [
      { role: "user", content: `${a} + ${b} = ?` },
      { role: "assistant", content: String(a + b) },
      { role: "user", content: `${m} * x + ${c} = ${m * x + c} -> x = ?` },
      { role: "assistant", content: String(x) },
    ];
  }

  if (
    gameKey.startsWith("preschool_") ||
    gameKey === "vocab_puzzle" ||
    gameKey === "synonyms_antonyms"
  ) {
    const out: Array<{ role: string; content: string }> = [];
    for (let k = 0; k < 2; k++) {
      const opts = [pickWord(used), pickWord(used), pickWord(used), pickWord(used)];
      const idx = nextU32() % opts.length;
      const target = opts[idx];
      out.push({ role: "user", content: `[${opts.join(", ")}] == ${target} -> ?` });
      out.push({ role: "assistant", content: target });
    }
    return out;
  }

  if (gameKey === "hair_trigger") {
    // Open hotline diplomacy + warfare uses zero synthetic prose templates (Lily speaks freely in her own voice).
    return [];
  }

  // Open conversational & world games use zero synthetic prose examples (only Lily's own real recent turns).
  return [];
}

const __dirname_resolved = dirname(fileURLToPath(import.meta.url));

export type BaseArenaGameKey =
  | "sam_and_lily"
  | "hair_trigger"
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

export type CoopPartnerMode = "human" | "nontwin_llm";
export type ArenaGameKey = BaseArenaGameKey | `coop_${BaseArenaGameKey}`;

export function unwrapCoopGameKey(key: ArenaGameKey | string): { baseKey: BaseArenaGameKey; isCoop: boolean } {
  const s = String(key || "").trim();
  if (s.startsWith("coop_")) {
    return { baseKey: s.slice(5) as BaseArenaGameKey, isCoop: true };
  }
  return { baseKey: s as BaseArenaGameKey, isCoop: false };
}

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
    join(__dirname_resolved, "..", "python", "textarena", "arena_daemon.py"),
    join(__dirname_resolved, "..", "..", "python", "textarena", "arena_daemon.py"),
    join(process.cwd(), "src", "python", "textarena", "arena_daemon.py"),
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

function gameTitle(rawKey: ArenaGameKey): string {
  const { baseKey: key, isCoop } = unwrapCoopGameKey(rawKey);
  const prefix = isCoop ? "🤝 NON-TWIN CO-OP · " : "";
  switch (key) {
    case "sam_and_lily":
      return `${prefix}SAM & LILY: FREE CONVERSATION`;
    case "hair_trigger":
      return `${prefix}HAIR TRIGGER: 3D SEL WIND-FIELD BALLISTICS`;
    case "repeat_first_word":
      return `${prefix}REPEAT FIRST WORD IN SENTENCE`;
    case "repeat_last_word":
      return `${prefix}REPEAT LAST WORD IN SENTENCE`;
    case "repeat_any_word":
      return `${prefix}REPEAT ANY WORD IN SENTENCE`;
    case "gt_coordination":
      return `${prefix}GAME THEORY 1: PURE COORDINATION`;
    case "gt_anticoordination":
      return `${prefix}GAME THEORY 2: ANTI-COORDINATION`;
    case "gt_stag_hunt":
      return `${prefix}GAME THEORY 3: STAG HUNT (TRUST)`;
    case "gt_iterated_pd":
      return `${prefix}GAME THEORY 4: ITERATED SHARE VS KEEP`;
    case "gt_ultimatum":
      return `${prefix}GAME THEORY 5: 4-COIN ULTIMATUM SPLIT`;
    case "preschool_animals":
      return `${prefix}PRESCHOOL SET: ANIMALS`;
    case "preschool_colors":
      return `${prefix}PRESCHOOL SET: COLORS & SHAPES`;
    case "preschool_foods":
      return `${prefix}PRESCHOOL SET: FOODS & FRUITS`;
    case "preschool_things":
      return `${prefix}PRESCHOOL SET: EVERYDAY THINGS`;
    case "word_count":
      return `${prefix}COUNTING: WORDS IN A SENTENCE`;
    case "telephone":
      return `${prefix}TELEPHONE: REPEAT AFTER ME`;
    case "word_bag":
      return `${prefix}WORD BAG: ORDERED PARTS OF SPEECH`;
    case "synonyms_antonyms":
      return `${prefix}SYNONYMS & ANTONYMS: LEXICAL PAIRS`;
    case "vocab_puzzle":
      return `${prefix}VOCABULARY PUZZLE: REVERSE DICTIONARY`;
    case "define_and_recall":
      return `${prefix}DEFINE & RECALL: ACROSS SLEEP CYCLE`;
    case "math_puzzle":
      return `${prefix}MATH EQUATIONS & SYMBOLIC PUZZLES`;
    case "whisper_chess":
      return `${prefix}WHISPER CHESS: HAND & BRAIN VS ENGINE`;
    case "family_social":
      return `${prefix}LILY'S FAMILY & EVOLVING FRIENDSHIPS`;
    case "charades_nav":
      return `${prefix}TABOO CHARADES & WORLD NAVIGATION`;
    case "courtroom_trial":
      return `${prefix}COURTROOM PERSUASION TRIAL`;
    case "pocket_clue":
      return `${prefix}POCKET CLUE & MENTAL LIFO STACK`;
    case "simple_negotiation":
      return `${prefix}TEXTARENA: RESOURCE NEGOTIATION`;
    default:
      return `${prefix}TEXTARENA: TRUTH & DECEPTION`;
  }
}

function defaultCandidates(rawKey: ArenaGameKey, currentPlayer: string, board: Record<string, unknown>): string[] {
  if (board.awaiting_human_partner && Array.isArray(board.human_candidates) && board.human_candidates.length > 0) {
    return (board.human_candidates as unknown[]).map((x) => String(x));
  }
  const { baseKey: key } = unwrapCoopGameKey(rawKey);
  if (key === "hair_trigger") {
    const oa = Number(board.opt_angle || 30);
    const oz = Number(board.opt_azimuth ?? 178);
    const op = Number(board.opt_power || 52);
    return [
      "Propose ceasefire treaty and hold fire",
      `angle ${oa} azimuth ${oz} power ${op}`,
      "move north 10",
      "Betray truce and launch missile!",
    ];
  }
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
  private coopPartner: CoopPartnerMode = "nontwin_llm";

  getCoopPartner(): CoopPartnerMode {
    return this.coopPartner;
  }

  async setCoopPartner(partner: CoopPartnerMode): Promise<ArenaGameState> {
    if (partner === "human" || partner === "nontwin_llm") {
      this.coopPartner = partner;
    }
    if (this.proc && !this.proc.killed) {
      const snap = await this.sendReq({ op: "set_partner", coop_partner: this.coopPartner });
      this.applyDaemonSnapshot(snap, this.state.gameKey);
      this.emitState();
    }
    return this.state;
  }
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
    const snap = await this.sendReq({ op: "start_match", game: gameKey, coop_partner: this.coopPartner });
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

  /** Build clean grounded prompt + procedural (zero-authored-prose) few-shot messages within 512-token context budget. */
  private buildArenaPromptMessages(userHint?: string): {
    prompt: string;
    isPostSleepRecallOnly: boolean;
    messages: Array<{ role: string; content: string }>;
  } {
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
    const lastLilyIdx = activeTranscript
      .map((t) => (t.speaker === "lily" && t.text.trim() ? "lily" : t.speaker === "lily" ? "pending" : t.speaker))
      .lastIndexOf("lily");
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
    const { baseKey } = unwrapCoopGameKey(this.state.gameKey);
    const excludeRefInMode =
      baseKey === "telephone" ||
      baseKey === "sam_and_lily" ||
      (baseKey === "define_and_recall" && Boolean(this.state.board.post_sleep_recall_only));
    const refNotice = (combinedRefStr && !excludeRefInMode)
      ? ` Referee note: ${combinedRefStr}.`
      : "";
    const lastSam = lastPartnerTurn?.text || "";
    const partnerWho = lastPartnerTurn?.speaker === "twin" ? "Your twin sister" : (lastPartnerTurn?.name || "Sam");
    const board = this.state.board;
    const cleanSam = lastSam.replace(/\[[^\]]*\]/g, "").replace(/\s+/g, " ").trim().slice(0, 150);
    const whisperWord = String(board.last_whisper_word || "knight");
    const row1 = String(board.row1_val || "").slice(0, 140);
    const row2 = String(board.row2_val || "").slice(0, 150);
    const negCue = String(board.lily_coaching_cue || "Tell Sam cheerfully that you want to make a fair trade at the market.");
    const rawUserTrim = (userHint || "").trim();
    const isTelControl = /^!rung/i.test(rawUserTrim) || rawUserTrim === "Repeat sentence!";
    const customTelTarget = (baseKey === "telephone" && rawUserTrim && !isTelControl)
      ? rawUserTrim.replace(/^repeat\s+after\s+me\s*[:,-]?\s*/i, "").trim()
      : "";
    const telTarget = customTelTarget || String(board.relayed_sentence || board.target_sentence || cleanSam.replace(/^repeat\s+after\s+me\s*[:,-]?\s*/i, "")).trim();
    const isWbControl = /^!rung/i.test(rawUserTrim) || rawUserTrim === "Pick words in order!";
    let wbPos = String(board.target_pos_plural || "nouns");
    let wbSent = String(board.source_sentence || cleanSam);
    if (baseKey === "word_bag" && rawUserTrim && !isWbControl) {
      const mPos = rawUserTrim.match(/^(nouns?|verbs?|adjectives?|adverbs?)\s*[:,-]\s*(.+)$/i);
      if (mPos) {
        const rawP = mPos[1].toLowerCase();
        wbPos = rawP.endsWith("s") ? rawP : `${rawP}s`;
        wbSent = mPos[2].trim();
      } else {
        wbSent = rawUserTrim;
      }
    }
    const isPostSleepRecallOnly = baseKey === "define_and_recall" && Boolean(board.post_sleep_recall_only);
    const prompt = baseKey === "sam_and_lily"
      ? (rawUserTrim ? `${cleanSam} (${rawUserTrim.replace(/^topic\s*[:,-]\s*/i, "")})` : cleanSam)
      : baseKey === "hair_trigger"
      ? `${cleanSam} (${String(board.diplomatic_badge || "DEFCON 2")}, Lily HP ${Number(board.lily_hp ?? 100)}%, West HP ${Number(board.twin_hp ?? 100)}%, prior history: ${String(((board.ht_ledger as Record<string, unknown> | undefined)?.last_outcome) || "first standoff")}${rawUserTrim ? `, directive: ${rawUserTrim}` : ""}). Reply over the Red Hotline in one sharp sentence: negotiate a ceasefire treaty, warn while moving north or south along your ridge, or declare a retaliatory missile launch!`
      : baseKey === "define_and_recall"
      ? (isPostSleepRecallOnly
          ? `${cleanSam} Answer in one clear sentence stating the exact definition you remember from before your sleep cycle.`
          : `${cleanSam} Acknowledge and repeat the definition clearly in one short sentence before going to sleep.`)
      : baseKey === "vocab_puzzle"
      ? `Vocabulary Puzzle (${String(board.pos_label || "word")}): ${cleanSam}.${refNotice} Reply in one short clear sentence naming the exact ${String(board.pos_label || "word")} (or a valid thesaurus synonym) for that definition.`
      : baseKey.startsWith("gt_")
      ? `${cleanSam}${refNotice}${rawUserTrim && !/^!rung/i.test(rawUserTrim) ? ` (${rawUserTrim})` : ""} Reply with your exact choice (${(Array.isArray(board.action_words) ? (board.action_words as string[]) : ["left", "right"]).join(" or ")}).`
      : baseKey === "repeat_first_word"
      ? `${cleanSam}${refNotice} Reply with ONLY the first word of that sentence.`
      : baseKey === "repeat_last_word"
      ? `${cleanSam}${refNotice} Reply with ONLY the last word of that sentence.`
      : baseKey === "repeat_any_word"
      ? `${cleanSam}${refNotice} Reply with ONLY one single word from that sentence.`
      : baseKey === "word_count"
      ? `${cleanSam}${refNotice} State the exact word count clearly.`
      : baseKey.startsWith("preschool_")
      ? `${cleanSam}${refNotice} Name a matching word in the ${String(board.set_name || "category")} set.`
      : baseKey === "telephone"
      ? `Repeat after me: ${telTarget}`
      : baseKey === "word_bag"
      ? `Word Bag — pick up all the ${wbPos} in exact order from this sentence: "${wbSent}".${refNotice}`
      : baseKey === "synonyms_antonyms"
      ? `Synonyms & Antonyms (${String(board.headword || "")} -> ${String(board.relation || "synonym")}): ${cleanSam}.${refNotice} Reply naming the exact ${String(board.relation || "synonym")}.`
      : baseKey === "math_puzzle"
      ? `Math Puzzle (${String(board.equation || cleanSam)}): ${cleanSam}.${refNotice} State the exact numeric answer.`
      : baseKey === "whisper_chess"
      ? `${String(board.board_english || "We are playing Hand and Brain chess as White.")} Legal ${whisperWord} moves: ${String(board.legal_piece_moves || whisperWord)}. ${partnerWho} whispered '${whisperWord}' (${cleanSam}).${refNotice}${userHint ? ` ${userHint}.` : ""} Pick the strongest legal ${whisperWord} move and reply in first person as Lily in one short sentence naming your ${whisperWord} and target square.`
      : baseKey === "family_social"
      ? `${partnerWho} asked about your family and friends (${row1}; Not friends: ${row2}): ${cleanSam}.${refNotice}${userHint ? ` ${userHint}.` : ""} Reply in first person as Lily in one short accurate sentence naming that family relation and friend status.`
      : baseKey === "charades_nav"
        ? `Four doors stand ahead (${row2}). ${partnerWho} gave this clue: ${cleanSam}.${refNotice}${userHint ? ` ${userHint}.` : ""} Reply in first person as Lily in one short sentence naming the exact door that matches the clue.`
      : baseKey === "courtroom_trial"
        ? `Courtroom trial for ${row1}. Exhibits: ${row2}. Prosecutor Sam argued: ${cleanSam}.${refNotice}${userHint ? ` ${userHint}.` : ""} Reply in first person as defense lawyer Lily citing the exact alibi exhibit.`
        : baseKey === "pocket_clue"
          ? `Detective case (${row1}; Stack: ${row2}). Sam said: ${cleanSam}.${refNotice}${userHint ? ` ${userHint}.` : ""} Reply in first person as detective Lily naming the remaining suspect, room, and top stack item.`
          : baseKey === "truth_and_deception"
            ? `Fact 1: ${row1}. Fact 2: ${row2}. Sam said: ${cleanSam}.${refNotice}${userHint ? ` ${userHint}.` : ""} Reply in first person as Lily testing which fact is true.`
            : `${negCue}${refNotice}${userHint ? ` ${userHint}.` : ""}`;

    // CRITICAL: NEVER inject `[Answer note: ${cleanThought}]` inside the user prompt — that polluted `"..." said James.`
    // with Lily's scratchpad and caused >512-token context truncation!
    const memNote = (!isPostSleepRecallOnly && this.preSleepTranscriptCutoff === 0 && typeof board.persistent_memory_note === "string")
      ? board.persistent_memory_note.trim()
      : "";
    const liveProp = bodyStream.latestProprioception();
    const freshProp = (baseKey === "simon_says_body" && liveProp && Date.now() - liveProp.ts < 20000)
      ? `Afferent VRM proprioception (${liveProp.summary}).`
      : "";
    const liveSysPrompt = !isPostSleepRecallOnly ? getSystemPrompt() : "";
    const sysPrefix: Array<{ role: string; content: string }> = [
      ...(liveSysPrompt ? [{ role: "system", content: liveSysPrompt }] : []),
      ...(freshProp ? [{ role: "system", content: freshProp }] : []),
      ...(memNote ? [{ role: "system", content: memNote }] : []),
    ];

    const threadedDialogue: Array<{ role: string; content: string }> = [];
    const includeRefInThread = baseKey !== "sam_and_lily";
    if (!isPostSleepRecallOnly) {
      const livePairs: Array<{ p: string; l: string; r: string }> = [];
      let pendingPartner = "";
      let pendingRefs: string[] = [];
      const postCutoff = this.state.transcript.slice(this.preSleepTranscriptCutoff);
      for (let i = 0; i < postCutoff.length; i++) {
        const t = postCutoff[i];
        if ((t as unknown as Record<string, unknown>).silent) continue;
        if (t.speaker === "sam" || t.speaker === "twin") {
          const cleanP = t.text.replace(/\[[^\]]*\]/g, "").replace(/\s+/g, " ").trim().slice(0, 240);
          pendingPartner = (includeRefInThread && pendingRefs.length > 0)
            ? `${cleanP} (Referee note: ${pendingRefs.slice(-1)[0]})`
            : cleanP;
          pendingRefs = [];
        } else if (includeRefInThread && t.speaker === "narrator" && i > 0 && t.text.trim()) {
          const cr = cleanRefText(t.text);
          if (cr) {
            if (livePairs.length > 0 && !pendingPartner) {
              livePairs[livePairs.length - 1].r = livePairs[livePairs.length - 1].r
                ? `${livePairs[livePairs.length - 1].r} · ${cr}`.slice(0, 180)
                : cr;
            } else {
              pendingRefs.push(cr);
            }
          }
        } else if (t.speaker === "lily" && t.text.trim()) {
          const cleanLilyHist = t.text.replace(/\[[^\]]*\]/g, "").replace(/\s+/g, " ").trim().slice(0, 220);
          if (!/(why are you crying|who are you and why|what'?s the matter with you|why are you so sad|don'?t cry|stop crying)/i.test(cleanLilyHist)) {
            livePairs.push({
              p: pendingPartner,
              l: cleanLilyHist,
              r: "",
            });
          }
          pendingPartner = "";
        }
      }
      // Keep only the 3 most recent verified winning turns from Lily's own rollouts so L=512 never truncates!
      if (this.preSleepTranscriptCutoff === 0 && Array.isArray(board.persistent_recent_turns)) {
        const cleanRecent = (board.persistent_recent_turns as Array<Record<string, unknown>>)
          .filter((rt) => {
            const pt = String(rt.partner_text || "").trim();
            const lt = String(rt.lily_text || "").trim();
            if (!pt || !lt || lt.includes("\ufffd") || /[|~]/.test(lt)) return false;
            if (/(why are you crying|who are you and why|what'?s the matter with you|why are you so sad|don'?t cry|stop crying)/i.test(lt)) return false;
            if (typeof rt.delta === "number" && rt.delta <= 0) return false;
            return findOutOfDictionaryTokens(lt, pt).length === 0;
          })
          .slice(-3);
        for (const rt of cleanRecent) {
          const pt = String(rt.partner_text || "").replace(/\s+/g, " ").trim().slice(0, 220);
          const lt = String(rt.lily_text || "").replace(/\s+/g, " ").trim().slice(0, 200);
          if (pt && lt) {
            threadedDialogue.push({ role: "user", content: pt });
            threadedDialogue.push({ role: "assistant", content: lt });
          }
        }
      }
      for (const pr of livePairs.slice(-3)) {
        const pWithRef = (includeRefInThread && pr.r) ? `${pr.p} (Referee note: ${pr.r})`.trim() : pr.p;
        if (pWithRef) threadedDialogue.push({ role: "user", content: pWithRef });
        if (pr.l) threadedDialogue.push({ role: "assistant", content: pr.l });
      }
    }

    const proceduralShots = isPostSleepRecallOnly
      ? []
      : buildProceduralFewShots(
          this.state.gameKey,
          prompt,
          board,
          this.matchGeneration * 7919 + this.state.transcript.length * 131 + Number(this.state.stats?.episodes_zipped || 0),
        );

    const messages: Array<{ role: string; content: string }> = isPostSleepRecallOnly
      ? [{ role: "user", content: prompt }]
      : [
          ...sysPrefix,
          ...proceduralShots,
          ...threadedDialogue,
          { role: "user", content: prompt },
        ];

    return { prompt, isPostSleepRecallOnly, messages };
  }

  /** Query local Biggest-Lily (`127.0.0.1:8421`) for her live conversational line grounded in Sam/Twin + visible board! */
  private async generateBiggerLilyLine(userHint?: string, lilyThought?: string): Promise<string> {
    const baseUrl = (process.env.KINDERA_BIGBABYTALK_URL || "http://127.0.0.1:8421/v1").replace(/\/+$/, "");
    const { messages } = this.buildArenaPromptMessages(userHint);
    const hasThought = Boolean(String(lilyThought || "").trim());

    const { baseKey: genBaseKey } = unwrapCoopGameKey(this.state.gameKey);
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
          temperature: genBaseKey === "telephone"
            ? 0.22
            : (genBaseKey === "repeat_first_word" || genBaseKey === "repeat_last_word" || genBaseKey === "repeat_any_word")
              ? 0.24
              : genBaseKey === "word_bag"
                ? 0.28
                : hasThought
                  ? (genBaseKey === "sam_and_lily" ? 0.48 : 0.32)
                  : 0.56,
          top_p: hasThought ? 0.88 : 0.90,
          max_tokens: (genBaseKey === "repeat_first_word" || genBaseKey === "repeat_last_word" || genBaseKey === "repeat_any_word")
            ? 16
            : (genBaseKey === "sam_and_lily" || genBaseKey === "whisper_chess" || genBaseKey === "courtroom_trial" || genBaseKey === "pocket_clue" || genBaseKey === "truth_and_deception" || genBaseKey === "simple_negotiation")
              ? 128
              : 88,
          messages,
        }),
      });
      if (resp.ok) {
        const data = (await resp.json()) as any;
        void fetchAndBroadcastMechInterp();
        const cleanedLine = String(data?.choices?.[0]?.message?.content || "")
          .replace(/^["']+|["']+$/g, "")
          .replace(/\s+/g, " ")
          .trim();
        if (/(why are you crying|who are you and why|what'?s the matter with you|why are you so sad|don'?t cry|stop crying)/i.test(cleanedLine)) {
          return "";
        }
        return cleanedLine;
      }
      return "__SERVER_TIMEOUT__";
    } catch {
      return "__SERVER_TIMEOUT__";
    } finally {
      clearTimeout(timeoutTimer);
      if (this.stepAbort === ctrl) this.stepAbort = null;
    }
  }

  /** Stage-1 silent Chain-of-Thought inner draft on the grounded procedural prompt (mouth closed, zero TTS). */
  private async generateLilyThoughtScratchpad(userHint?: string): Promise<string> {
    const baseUrl = (process.env.KINDERA_BIGBABYTALK_URL || "http://127.0.0.1:8421/v1").replace(/\/+$/, "");
    const { prompt, messages } = this.buildArenaPromptMessages(userHint);
    if (!prompt) return "";
    try {
      const r = await fetch(`${baseUrl}/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "bigger-lily-202m",
          stream: false,
          temperature: 0.16,
          top_p: 0.84,
          max_tokens: 64,
          messages,
        }),
      });
      if (!r.ok) return "";
      const d = (await r.json()) as any;
      const cleanedThought = String(d?.choices?.[0]?.message?.content || "")
        .replace(/^["']+|["']+$/g, "")
        .replace(/\s+/g, " ")
        .trim();
      if (/(why are you crying|who are you and why|what'?s the matter with you|why are you so sad|don'?t cry|stop crying)/i.test(cleanedThought)) {
        return "";
      }
      return cleanedThought;
    } catch {
      return "";
    }
  }

  /** Stage-1 silent Chain-of-Thought inner draft for West LLM (Twin or 85M Non-Twin LLM). */
  private async generateWestThoughtScratchpad(): Promise<string> {
    const { baseKey, isCoop } = unwrapCoopGameKey(this.state.gameKey);
    const baseUrl = (
      isCoop && this.coopPartner === "nontwin_llm"
        ? (process.env.KINDERA_NONTWIN_LLM_URL || "http://127.0.0.1:8422/v1")
        : (process.env.KINDERA_BIGBABYTALK_URL || "http://127.0.0.1:8421/v1")
    ).replace(/\/+$/, "");
    const b = this.state.board || {};
    const lastLily = [...(this.state.transcript || [])].reverse().find((t) => t.speaker === "lily" && t.text.trim())?.text || "";
    const westCue = baseKey === "hair_trigger"
      ? `West Command tactical assessment (${String(b.diplomatic_badge || "DEFCON 2")}, West HP ${Number(b.twin_hp ?? 100)}%, East HP ${Number(b.lily_hp ?? 100)}%, West ore ${Number(b.twin_resources ?? 180)}, tanks ${Number(b.twin_tanks ?? 1)}, harvesters ${Number(b.twin_harvesters ?? 3)}${lastLily ? `, Lily just said: "${lastLily.slice(0, 110)}"` : ""}). State your next strategic plan in one brief sentence.`
      : `Partner strategic thought for ${gameTitle(baseKey)}${lastLily ? ` after Lily said "${lastLily.slice(0, 110)}"` : ""}. Plan your next helpful or tactical move in one short sentence.`;
    try {
      const r = await fetch(`${baseUrl}/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "bigger-lily-202m",
          stream: false,
          temperature: 0.22,
          top_p: 0.85,
          max_tokens: 48,
          messages: [{ role: "user", content: westCue }],
        }),
      });
      if (!r.ok) return "";
      const d = (await r.json()) as any;
      const cleaned = String(d?.choices?.[0]?.message?.content || "")
        .replace(/^["']+|["']+$/g, "")
        .replace(/\s+/g, " ")
        .trim();
      if (/(why are you crying|who are you and why|what'?s the matter with you|why are you so sad|don'?t cry|stop crying)/i.test(cleaned)) {
        return "";
      }
      return cleaned;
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
      const { baseKey: stepBaseKey, isCoop: stepIsCoop } = unwrapCoopGameKey(stepKey);
      const wasHumanPartnerSubmit = Boolean(stepIsCoop && this.coopPartner === "human" && this.state.currentPlayer === "sam" && (userHint || "").trim());
      this.state.thinking = true;
      this.emitState();

      let lilyUtterance = "";
      let lilyThought = "";
      let westThought = "";
      let thinkStartedAt = 0;
      let thinkHoldMs = 0;
      let pushedSilentTurn = false;
      if (this.state.currentPlayer === "sam" && !wasHumanPartnerSubmit && !(stepIsCoop && this.coopPartner === "human") && process.env.KINDERA_MUTE !== "1") {
        if (isGlobalCotEnabled()) {
          westThought = await this.generateWestThoughtScratchpad();
          if (westThought && this.matchGeneration === stepGen && this.state.gameKey === stepKey) {
            const wHold = process.env.NODE_ENV === "test" ? 0 : Math.max(1400, estimateSpeechDurationMs(westThought));
            bodyStream.publishThought(westThought, wHold + 2400, "west");
            if (process.env.NODE_ENV !== "test") {
              bodyStream.publishSpeech(westThought, "west_thought");
            }
          }
        }
      } else if (this.state.currentPlayer === "lily" && process.env.KINDERA_MUTE !== "1") {
        publishAvatarMood({ curiosity: 0.72, calm: 0.35 }, "curiosity", "inward", "tilted", 8);
        if (isGlobalCotEnabled()) {
          lilyThought = await this.generateLilyThoughtScratchpad(userHint);
          if (lilyThought && this.matchGeneration === stepGen && this.state.gameKey === stepKey) {
            thinkStartedAt = Date.now();
            thinkHoldMs = process.env.NODE_ENV === "test"
              ? 0
              : Math.max(1250, estimateSpeechDurationMs(lilyThought));
            this.state.transcript.push({
              speaker: "lily",
              name: "Lily",
              text: "",
              thought: lilyThought,
              delta: 0,
            });
            pushedSilentTurn = true;
            bodyStream.publishThought(lilyThought, thinkHoldMs + 900);
            if (process.env.NODE_ENV !== "test") {
              bodyStream.publishSpeech(lilyThought, "lily_thought");
            }
            this.emitState();
          }
        }
        lilyUtterance = await this.generateBiggerLilyLine(userHint, lilyThought);
      }
      if (this.matchGeneration !== stepGen || this.state.gameKey !== stepKey) {
        if (pushedSilentTurn) bodyStream.publishThought("", 0);
        return this.state;
      }
      if (lilyUtterance === "__SERVER_TIMEOUT__") {
        if (pushedSilentTurn) {
          if (this.state.transcript.length > 0 && this.state.transcript[this.state.transcript.length - 1]?.speaker === "lily" && !this.state.transcript[this.state.transcript.length - 1]?.text) {
            this.state.transcript.pop();
          }
          bodyStream.publishThought("", 0);
        }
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
        coop_partner: this.coopPartner,
      });
      // Complete the silent contemplative thought beat (mouth closed, floating thought bubble) BEFORE speaking!
      if (thinkHoldMs > 0 && thinkStartedAt > 0) {
        const remMs = thinkHoldMs - (Date.now() - thinkStartedAt);
        if (remMs > 0) {
          await new Promise((resolve) => setTimeout(resolve, remMs));
        }
      }
      if (pushedSilentTurn) {
        bodyStream.publishThought("", 0);
      }
      if (this.matchGeneration !== stepGen || this.state.gameKey !== stepKey) {
        return this.state;
      }
      this.applyDaemonSnapshot(snap, stepKey);
      if (westThought && this.state.transcript.length > 0) {
        for (let ti = this.state.transcript.length - 1; ti >= 0; ti--) {
          const tr = this.state.transcript[ti];
          if (tr && (tr.speaker === "sam" || tr.speaker === "twin")) {
            tr.thought = tr.thought || westThought;
            break;
          }
        }
      }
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
          const isSimon = stepBaseKey === "simon_says_body";
          const simonSaid = /\bsimon\s+says\b/i.test(partnerLine);
          const partnerTarget = isSimon ? inferGestureFromText(partnerLine) : null;
          const lilyGest = inferGestureFromText(speech);
          const propNow = bodyStream.latestProprioception();
          const propCue = (propNow && Date.now() - propNow.ts < 20000) ? `\n[S1 ${propNow.summary}]` : "";
          const motorRes = await queryOrTrainBackendMotor({
            cueText: `${isSimon && simonSaid ? `${partnerLine}\n${speech}` : speech}${propCue}`,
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
      if (!stepIsCoop || spk === "lily") {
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

      if (wasHumanPartnerSubmit && !this.state.done && this.state.currentPlayer === "lily") {
        // Auto-chain straight into Lily's response turn right after Human Partner submits!
        setTimeout(() => { void this.step(); }, 60);
      } else if (this.state.autoPlaying && !this.state.board?.awaiting_human_partner) {
        const isHairTriggerFlight =
          stepBaseKey === "hair_trigger" &&
          Array.isArray(this.state.board.last_arc) &&
          (this.state.board.last_arc as unknown[]).length > 2;
        const flightHoldMs = isHairTriggerFlight ? 5800 : 0;
        const minHoldMs = this.state.done ? (refMuted ? 1450 : 2400) : Math.max(flightHoldMs, refMuted ? 220 : 2200);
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
      if (this.state.autoPlaying && !this.autoTimer && !this.state.board?.awaiting_human_partner) {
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
