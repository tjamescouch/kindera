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

const __dirname_resolved = dirname(fileURLToPath(import.meta.url));

export type ArenaGameKey =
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
  delta: number;
}

export interface ArenaTurboStats {
  episodes_zipped: number;
  wins: number;
  losses: number;
  net_points: number;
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
  transcript?: ArenaTranscriptTurn[];
  stats?: ArenaTurboStats;
  turbo_batch_episodes?: number;
  elapsed_ms?: number;
  games_per_sec?: number;
  saved_new_trajectories?: number;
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
  private stepStartedAt = 0;
  private stepAbort: AbortController | null = null;
  private autoTimer: ReturnType<typeof setTimeout> | null = null;
  private watchdogTimer: ReturnType<typeof setInterval> | null = null;
  private lastStepFinishedAt = 0;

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
    return this.state;
  }

  private emitState(): void {
    bodyStream.publishGame({ ...this.state, transcript: this.state.transcript.slice(-20) });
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
        this.proc = null;
        this.rl = null;
        const drained = this.pendingResolvers.splice(0);
        for (const item of drained) {
          item.reject(new Error("Arena daemon closed"));
        }
      });
    });
  }

  private sendReq(payload: Record<string, unknown>, timeoutMs = 8500): Promise<ArenaDaemonResponse> {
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
      score: Math.max(0, stats.net_points - stats.penalties),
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
  ): Promise<ArenaGameState> {
    if (!preserveAuto) {
      this.setAutoPlay(false);
    }
    await this.ensureDaemon();
    const snap = await this.sendReq({ op: "start_match", game: gameKey });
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
    return this.start(this.state.gameKey, true);
  }

  setAutoPlay(enabled: boolean, initialDelayMs = 600): ArenaGameState {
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
    this.emitState();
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

  /** Query local Biggest-Lily (`127.0.0.1:8421`) for her live conversational line grounded in Sam/Twin + visible board! */
  private async generateBiggerLilyLine(userHint?: string): Promise<string> {
    const baseUrl = (process.env.KINDERA_BIGBABYTALK_URL || "http://127.0.0.1:8421/v1").replace(/\/+$/, "");
    const lastPartnerTurn = [...this.state.transcript].reverse().find((t) => t.speaker === "sam" || t.speaker === "twin");
    const lastLilyIdx = [...this.state.transcript].map((t) => t.speaker).lastIndexOf("lily");
    const recentRefPenalty = [...this.state.transcript.slice(Math.max(0, lastLilyIdx))]
      .reverse()
      .find((t) => t.speaker === "narrator" && ((t.delta ?? 0) < 0 || /points lost|point deduction|penalty|⚠️/i.test(t.text)));
    const refNotice = recentRefPenalty
      ? ` Referee deduction on your last turn: ${recentRefPenalty.text.replace(/[⚠️]/g, "").replace(/\s+/g, " ").trim().slice(0, 130)} (points lost is a point deduction lowering your score — match your words to your exact move!).`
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
    const prompt = this.state.gameKey === "whisper_chess"
      ? `We are playing Hand and Brain chess. ${partnerWho} whispered '${whisperWord}' (${cleanSam}).${refNotice}${userHint ? ` ${userHint}.` : ""} Reply in first person as Lily in one short sentence naming your ${whisperWord} move.`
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

    const ctrl = new AbortController();
    this.stepAbort = ctrl;
    const timeoutTimer = setTimeout(() => ctrl.abort(), 5500);
    timeoutTimer.unref?.();
    try {
      const resp = await fetch(`${baseUrl}/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: ctrl.signal,
        body: JSON.stringify({
          model: "bigger-lily-202m",
          stream: false,
          temperature: 0.34,
          max_tokens: 28,
          messages: [
            { role: "user", content: "Let us play a friendly trading and guessing game with Sam." },
            { role: "assistant", content: "I would love to play! I will listen carefully to Sam and reply clearly." },
            { role: "user", content: prompt },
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
    } catch {
      // Fallback to daemon's pragmatic line if server is offline or aborted by turboZip
    } finally {
      clearTimeout(timeoutTimer);
      if (this.stepAbort === ctrl) this.stepAbort = null;
    }
    return "";
  }

  /** Step one voiced turn (Sam in `Reed`, Lily in `Ava (Premium)` + 3D lip-sync, Referee in `Daniel`). */
  async step(userHint?: string): Promise<ArenaGameState> {
    if (this.zipping) {
      return this.state;
    }
    if (this.stepping && Date.now() - this.stepStartedAt < 10000) {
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
        const restarted = await this.start(this.state.gameKey, true, keepAuto);
        if (keepAuto) {
          const introText = restarted.transcript[0]?.text || "";
          this.scheduleNextAutoStep(Math.max(3200, estimateSpeechDurationMs(introText) + 700));
        }
        return restarted;
      }

      this.state.thinking = true;
      this.emitState();

      let lilyUtterance = "";
      if (this.state.currentPlayer === "lily" && process.env.KINDERA_MUTE !== "1") {
        publishAvatarMood({ curiosity: 0.72, calm: 0.35 }, "curiosity", "inward", "tilted", 8);
        lilyUtterance = await this.generateBiggerLilyLine(userHint);
      }

      const snap = await this.sendReq({
        op: "step_match",
        lily_utterance: lilyUtterance,
        user_hint: userHint || "",
      });
      this.applyDaemonSnapshot(snap, this.state.gameKey);
      this.emitState();

      const spk = snap.last_speaker || "narrator";
      const speech = snap.last_speech || "";
      let totalWaitMs = 1800;

      if (speech) {
        if (spk === "lily") {
          const aff = await inferAffect(speech);
          publishAvatarMood(aff, "confidence", "you", "lifted", 9);
          bodyStream.publishSpeech(speech, "lily");
        } else if (spk === "twin") {
          // Lily's 3D Twin speaks her neural chess hint while Lily listens!
          publishAvatarMood({ curiosity: 0.72, affection: 0.45 }, "curiosity", "inward", "tilted", 6);
          bodyStream.publishSpeech(speech, "twin");
        } else if (spk === "sam") {
          publishAvatarMood({ curiosity: 0.7, uncertainty: 0.25 }, "curiosity", "inward", "tilted", 7);
          bodyStream.publishSpeech(speech, "sam");
        } else {
          bodyStream.publishSpeech(speech, "narrator");
        }
        totalWaitMs = estimateSpeechDurationMs(speech) + 450;
      }

      if (snap.action_note) {
        bodyStream.publishSpeech(snap.action_note, "narrator");
        totalWaitMs += estimateSpeechDurationMs(snap.action_note) + 350;
      }

      const turnDelta = Number(snap.score_delta ?? 0);
      if (turnDelta !== 0) {
        void applyGameRewardWeightUpdate(turnDelta, speech || snap.action_note || "turn");
      }

      if (snap.verdict_speech) {
        const delta = turnDelta;
        if (delta > 0) {
          publishAvatarMood({ joy: 0.95, excitement: 0.85 }, "joy", "you", "lifted", 12);
        } else {
          publishAvatarMood({ uncertainty: 0.65, sadness: 0.35 }, "uncertainty", "inward", "bowed", 8);
        }
        bodyStream.publishSpeech(snap.verdict_speech, "narrator");
        totalWaitMs += estimateSpeechDurationMs(snap.verdict_speech) + 500;
      } else if (turnDelta <= -10) {
        publishAvatarMood({ uncertainty: 0.78, sadness: 0.48 }, "uncertainty", "inward", "bowed", 9);
      }

      if (this.state.autoPlaying) {
        this.scheduleNextAutoStep(Math.max(2600, totalWaitMs));
      }
      return this.state;
    } catch (err: unknown) {
      this.state.thinking = false;
      this.state.error = err instanceof Error ? err.message : String(err);
      this.emitState();
      if (this.state.autoPlaying) {
        this.scheduleNextAutoStep(2000);
      }
      return this.state;
    } finally {
      this.stepping = false;
      this.lastStepFinishedAt = Date.now();
      if (this.state.autoPlaying && !this.autoTimer) {
        this.scheduleNextAutoStep(2200);
      }
    }
  }

  /**
   * ⚡ Fast Headless Zip for Training (`0` UI/TTS delay):
   * Zips through `episodes` complete games in milliseconds, records win rate & signed points,
   * saves winning native-BPE dialogues to `rollouts_bpe.jsonl`, and updates the dashboard!
   */
  async turboZip(episodes = 25, gameKey?: ArenaGameKey, voiceSummary = true): Promise<ArenaGameState> {
    const wasAutoPlaying = this.state.autoPlaying;
    this.setAutoPlay(false);
    // Abort any slow in-flight LLM generation and wait cleanly for any in-flight daemon line to drain (zero FIFO race!)
    if (this.stepAbort) {
      try { this.stepAbort.abort(); } catch { /* ignore */ }
    }
    const waitStart = Date.now();
    while ((this.stepping || this.zipping) && Date.now() - waitStart < 4500) {
      await new Promise((r) => setTimeout(r, 40));
    }
    this.zipping = true;
    try {
      await this.ensureDaemon();
      const targetKey = gameKey || this.state.gameKey;
      const snap = await this.sendReq(
        {
          op: "turbo_zip",
          episodes,
          game: targetKey,
        },
        30000,
      );
      const stats = snap.stats || this.state.stats;
      const winPct = stats.episodes_zipped > 0
        ? ((100 * stats.wins) / stats.episodes_zipped).toFixed(1)
        : "0.0";
      const summary = `⚡ Zipped ${snap.turbo_batch_episodes ?? episodes} games in ${snap.elapsed_ms ?? 0} ms (${snap.games_per_sec ?? 0} games/sec) · Win rate ${winPct}% · Net ${stats.net_points >= 0 ? "+" + stats.net_points : stats.net_points} pts · ${stats.saved_bpe_trajectories} BPE training rollouts saved!`;
      this.applyDaemonSnapshot(snap, targetKey, summary);
      this.emitState();

      const lastLilyMove = [...(snap.transcript || [])].reverse().find((t) => t.speaker === "lily")?.text || "move";
      const batchSignal = Math.max(-5, Math.min(12, (Number(snap.saved_new_trajectories ?? 1) > 0 ? 8 : -3)));
      void applyGameRewardWeightUpdate(batchSignal, lastLilyMove, 5.0e-4);

      if (voiceSummary && process.env.KINDERA_MUTE !== "1") {
        publishAvatarMood({ excitement: 0.88, joy: 0.82 }, "excitement", "you", "lifted", 11);
        bodyStream.publishSpeech(
          `Zipped ${snap.turbo_batch_episodes ?? episodes} training games at ${Math.round(Number(snap.games_per_sec ?? 1000))} games per second!`,
          "narrator",
        );
      }
      return this.state;
    } finally {
      this.zipping = false;
      this.lastStepFinishedAt = Date.now();
      // Always bring Lily right back into live play if Auto-Play was running when Zip was clicked!
      if (wasAutoPlaying) {
        this.setAutoPlay(true, 2600);
      }
    }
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
