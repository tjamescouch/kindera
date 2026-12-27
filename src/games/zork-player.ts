/**
 * Live Voiced MIT-Licensed Zork I (`zork1.z3` + `xyppy`) Player for Bigger-Lily (`src/games/zork-player.ts`).
 *
 * Connects Bigger-Lily (`201.94M`, `http://127.0.0.1:8421`) to the real Infocom Zork I Z-machine
 * (`games/zork1/zork_daemon.py`, 100% MIT licensed) and synchronizes:
 *   1. Split-screen Zork CRT transcript + room/score/moves HUD on `http://localhost:5173`,
 *   2. Bigger-Lily's live spoken reaction (`bodyStream.publishSpeech`) voiced out loud via local
 *      zero-API TTS (`Ava (Premium)` / WebAudio waveform lip-sync),
 *   3. 3D VRM facial affect & gaze transitions (inward gaze while reading Zork, looking at you
 *      while speaking her plan, joy/excitement spikes on `+points`, startle/curiosity in dark caves).
 */

import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { createInterface, type Interface } from "node:readline";
import { fileURLToPath } from "node:url";
import { bodyStream } from "../body-stream.js";
import { estimateSpeechDurationMs } from "../local-voice.js";
import { inferAffect } from "../tools/affect-infer.js";
import { findOutOfDictionaryTokens } from "./dictionary-guard.js";
import { applyGameRewardWeightUpdate, fetchAndBroadcastMechInterp } from "./mech-bridge.js";
import { isGlobalCotEnabled } from "./chat-player.js";
import { getSystemPrompt } from "./system-prompt-store.js";

const __dirname_resolved = dirname(fileURLToPath(import.meta.url));

export interface ZorkTurnEntry {
  turn: number;
  room: string;
  score: number;
  netScore: number;
  moves: number;
  scoreDelta: number;
  penaltyDelta: number;
  penaltyReason?: string;
  zorkText: string;
  lilySpeech?: string;
  thought?: string;
  command?: string;
  userHint?: string;
}

export interface ZorkGameState {
  gameKind?: "zork";
  active: boolean;
  title: string;
  license: string;
  room: string;
  score: number;
  netScore: number;
  totalPenalties: number;
  maxScore: number;
  moves: number;
  autoPlaying: boolean;
  thinking: boolean;
  inventory: string[];
  roomObjects: string[];
  visitedRooms: string[];
  candidates: string[];
  entries: ZorkTurnEntry[];
  zipping?: boolean;
  zipRemaining?: number;
  zipTotal?: number;
  lastTurboSummary?: string;
  error?: string;
}

interface DaemonResponse {
  ok: boolean;
  halted?: boolean;
  command?: string;
  prev_room?: string;
  room: string;
  score: number;
  max_score: number;
  score_delta: number;
  moves: number;
  text: string;
  inventory?: string[];
  room_objects?: string[];
  candidates: string[];
  turbo_steps?: number;
  elapsed_ms?: number;
  steps_per_sec?: number;
  score_gained?: number;
  penalties?: number;
  rooms_discovered?: string[];
  history_tail?: Array<{
    room: string;
    score: number;
    moves: number;
    score_delta: number;
    penalty_delta: number;
    command: string;
    text: string;
  }>;
  error?: string;
}

/** Format Zork's raw Z-machine output into concise spoken Dungeon Master narration. */
function formatZorkForNarratorSpeech(zorkText: string, command?: string): string {
  const stripped = String(zorkText || "")
    .replace(/ZORK I:[\s\S]*?Serial number \d+\s*/i, "")
    .replace(/\s+/g, " ")
    .trim();
  if (!stripped) return command ? `Zork executes ${command}.` : "";
  // Keep Dungeon Master narration crisp (up to ~240 chars / 2 sentences) so turns flow briskly
  const sentences = stripped.match(/[^.!?]+[.!?]+/g) || [stripped];
  let out = "";
  for (const s of sentences) {
    if ((out + " " + s).trim().length > 230 && out.length > 30) break;
    out = (out + " " + s).trim();
  }
  const chosen = out || stripped.slice(0, 220);
  return command ? `Command: ${command}. ${chosen}` : chosen;
}

/** Evaluate small negative penalties (`-1` to `-3` pts) for bad, blocked, repetitive, or reckless Zork moves. */
export function evaluateBadPlayPenalty(opts: {
  command: string;
  zorkText: string;
  prevRoom: string;
  newRoom: string;
  prevInventory: string[];
  newInventory: string[];
  recentCommands: string[];
  recentRooms: string[];
}): { penalty: number; reason?: string } {
  const txt = (opts.zorkText || "").toLowerCase();
  const cmd = (opts.command || "").trim().toLowerCase();

  if (/you have died|eaten by a grue|killed you/i.test(txt)) {
    return { penalty: -10, reason: "walked into a lethal hazard" };
  }
  if (/i don't know the word|that sentence isn't one i recognize|there was no verb/i.test(txt)) {
    return { penalty: -2, reason: "invalid parser phrasing" };
  }
  if (
    /you can't go that way|can't see any such thing|it is securely fastened|the window is closed|already open|already have that|nothing happens|you don't have|not open|boarded and you can't/i.test(
      txt,
    )
  ) {
    return { penalty: -2, reason: "blocked or impossible action" };
  }
  // Repeating the exact same command inside the last 3 turns
  if (opts.recentCommands.slice(-3).includes(cmd)) {
    return { penalty: -2, reason: `repeated '${cmd}'` };
  }
  // Ping-ponging A -> B -> A with zero inventory change
  const rLen = opts.recentRooms.length;
  if (
    opts.newRoom !== opts.prevRoom &&
    rLen >= 2 &&
    opts.recentRooms[rLen - 2] === opts.newRoom &&
    opts.newInventory.join("|") === opts.prevInventory.join("|")
  ) {
    return { penalty: -2, reason: `aimless backtracking to ${opts.newRoom}` };
  }
  return { penalty: 0 };
}

function resolveDaemonScript(): string {
  const candidates = [
    join(__dirname_resolved, "..", "python", "zork1", "zork_daemon.py"),
    join(__dirname_resolved, "..", "..", "python", "zork1", "zork_daemon.py"),
    join(process.cwd(), "src", "python", "zork1", "zork_daemon.py"),
  ];
  for (const p of candidates) {
    if (existsSync(p)) return p;
  }
  throw new Error("games/zork1/zork_daemon.py not found");
}

function sleep(ms: number): Promise<void> {
  if (process.env.KINDERA_MUTE === "1") return Promise.resolve();
  return new Promise((r) => setTimeout(r, ms));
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

class ZorkGameController {
  private proc: ChildProcessWithoutNullStreams | null = null;
  private rl: Interface | null = null;
  private pendingResolvers: Array<(resp: DaemonResponse) => void> = [];
  private stepping = false;
  private autoTimer: ReturnType<typeof setTimeout> | null = null;
  private zipping = false;
  private zipCancelRequested = false;
  private recentCommands: string[] = [];
  private roomHistory: string[] = [];
  private lastPenaltyNote = "";

  private async autoSleepBeforeEviction(evictedEntries: ZorkTurnEntry[], reason: string): Promise<void> {
    if (!evictedEntries.length) return;
    const evictedText = evictedEntries
      .map((e) => {
        const parts = [`[Zork Room: ${e.room}] ${e.zorkText || ""}`];
        if (e.command) parts.push(`> ${e.command}`);
        if (e.lilySpeech) parts.push(`Lily: ${e.lilySpeech}`);
        return parts.join("\n");
      })
      .join("\n")
      .trim();
    if (!evictedText) return;
    const baseUrl = (process.env.KINDERA_LLM_URL || "http://127.0.0.1:8421/v1").replace(/\/+$/, "");
    bodyStream.publish({
      type: "sleep",
      sleeping: true,
      auto: true,
      reason,
      ts: new Date().toISOString(),
    } as any);
    try {
      await fetch(`${baseUrl}/sleep`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sleep: true,
          auto: true,
          reason,
          evicted_text: evictedText,
        }),
        signal: AbortSignal.timeout(1800),
      });
    } catch {
      // Non-fatal during unit tests or offline daemon
    } finally {
      setTimeout(() => {
        bodyStream.publish({
          type: "sleep",
          sleeping: false,
          auto: true,
          reason: `${reason}_consolidated`,
          ts: new Date().toISOString(),
        } as any);
      }, 650);
    }
  }

  private state: ZorkGameState = {
    gameKind: "zork",
    active: false,
    title: "ZORK I: The Great Underground Empire",
    license: "MIT License (Infocom / Microsoft + xyppy)",
    room: "West of House",
    score: 0,
    netScore: 0,
    totalPenalties: 0,
    maxScore: 350,
    moves: 0,
    autoPlaying: false,
    thinking: false,
    inventory: [],
    roomObjects: [],
    visitedRooms: ["West of House"],
    candidates: [],
    entries: [],
  };

  private preSleepCutoffIdx = 0;

  getState(): ZorkGameState {
    return this.state;
  }

  public flushKvWindow(): number {
    const flushed = Math.max(0, this.state.entries.length - this.preSleepCutoffIdx);
    this.preSleepCutoffIdx = this.state.entries.length;
    return flushed;
  }

  private emitState(): void {
    bodyStream.publishGame({ ...this.state, entries: this.state.entries.slice(-120) });
  }

  private async ensureDaemon(): Promise<DaemonResponse | null> {
    if (this.proc && !this.proc.killed) return null;
    const scriptPath = resolveDaemonScript();
    const pythonBin = process.env.PYTHON || "python3";

    return new Promise<DaemonResponse>((resolve, reject) => {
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
          const parsed = JSON.parse(trimmed) as DaemonResponse;
          if (!booted) {
            booted = true;
            resolve(parsed);
            return;
          }
          const next = this.pendingResolvers.shift();
          if (next) next(parsed);
        } catch {
          // ignore non-JSON stderr/debug
        }
      });

      child.on("error", (err) => {
        if (!booted) reject(err);
      });
      child.on("close", () => {
        this.proc = null;
        this.rl = null;
      });
    });
  }

  private sendDaemonReq(payload: Record<string, unknown>): Promise<DaemonResponse> {
    return new Promise<DaemonResponse>((resolve, reject) => {
      if (!this.proc || this.proc.killed) {
        reject(new Error("Zork daemon is not running"));
        return;
      }
      this.pendingResolvers.push(resolve);
      this.proc.stdin.write(JSON.stringify(payload) + "\n");
    });
  }

  async start(voiceIntro = true): Promise<ZorkGameState> {
    if (!this.state.active || !this.proc) {
      const boot = await this.ensureDaemon();
      if (boot) {
        this.recentCommands = [];
        this.roomHistory = [boot.room];
        this.lastPenaltyNote = "";
        const narratorOpening = formatZorkForNarratorSpeech(boot.text);
        const introSpeech = "Ooh, Zork! There is a small mailbox right outside the white house!";
        this.state = {
          ...this.state,
          active: true,
          room: boot.room,
          score: boot.score,
          netScore: boot.score,
          totalPenalties: 0,
          maxScore: boot.max_score || 350,
          moves: boot.moves,
          inventory: boot.inventory || [],
          roomObjects: boot.room_objects || [],
          visitedRooms: [boot.room],
          candidates: boot.candidates || [],
          thinking: false,
          error: undefined,
          entries: [
            {
              turn: 0,
              room: boot.room,
              score: boot.score,
              netScore: boot.score,
              moves: boot.moves,
              scoreDelta: 0,
              penaltyDelta: 0,
              zorkText: boot.text,
              lilySpeech: voiceIntro ? introSpeech : undefined,
            },
          ],
        };
        this.emitState();
        if (voiceIntro) {
          publishAvatarMood({ curiosity: 0.75, calm: 0.45 }, "curiosity", "inward", "tilted", 8);
          if (narratorOpening) bodyStream.publishSpeech(narratorOpening, "narrator");
          bodyStream.publishSpeech(introSpeech, "lily");
        }
      }
    } else {
      this.emitState();
    }
    return this.state;
  }

  async reset(): Promise<ZorkGameState> {
    this.setAutoPlay(false);
    if (this.state.entries.length > 1) {
      await this.autoSleepBeforeEviction(this.state.entries, "zork_reset_eviction");
    }
    await this.ensureDaemon();
    const boot = await this.sendDaemonReq({ op: "reset" });
    this.recentCommands = [];
    this.roomHistory = [boot.room];
    this.lastPenaltyNote = "";
    this.preSleepCutoffIdx = 0;
    const narratorOpening = formatZorkForNarratorSpeech(boot.text);
    const introSpeech = "Fresh adventure! Let's see what is inside that mailbox.";
    this.state = {
      ...this.state,
      active: true,
      room: boot.room,
      score: boot.score,
      netScore: boot.score,
      totalPenalties: 0,
      maxScore: boot.max_score || 350,
      moves: boot.moves,
      inventory: boot.inventory || [],
      roomObjects: boot.room_objects || [],
      visitedRooms: [boot.room],
      candidates: boot.candidates || [],
      thinking: false,
      error: undefined,
      entries: [
        {
          turn: 0,
          room: boot.room,
          score: boot.score,
          netScore: boot.score,
          moves: boot.moves,
          scoreDelta: 0,
          penaltyDelta: 0,
          zorkText: boot.text,
          lilySpeech: introSpeech,
        },
      ],
    };
    this.emitState();
    publishAvatarMood({ joy: 0.65, curiosity: 0.6 }, "curiosity", "inward", "lifted", 9);
    if (narratorOpening) bodyStream.publishSpeech(narratorOpening, "narrator");
    bodyStream.publishSpeech(introSpeech, "lily");
    return this.state;
  }

  setAutoPlay(enabled: boolean, emit = true): ZorkGameState {
    if (!enabled && this.zipping) {
      this.zipCancelRequested = true;
    }
    this.state.autoPlaying = enabled;
    if (!enabled && this.autoTimer) {
      clearTimeout(this.autoTimer);
      this.autoTimer = null;
    }
    if (emit) {
      this.emitState();
    }
    if (enabled) {
      this.scheduleNextAutoStep(400);
    }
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

  private scheduleNextAutoStep(delayMs: number): void {
    if (!this.state.autoPlaying) return;
    if (this.autoTimer) clearTimeout(this.autoTimer);
    this.autoTimer = setTimeout(() => {
      this.autoTimer = null;
      if (!this.state.autoPlaying) return;
      void this.step();
    }, delayMs);
  }

  /** Query local Bigger-Lily (`127.0.0.1:8421`) to choose a Zork move and speak her thought out loud! */
  private async decideMoveWithBiggerLily(
    room: string,
    latestZorkText: string,
    candidates: string[],
    userHint?: string,
  ): Promise<{ command: string; lilySpeech: string; lilyThought: string }> {
    const baseUrl = (process.env.KINDERA_BIGBABYTALK_URL || "http://127.0.0.1:8421/v1").replace(/\/+$/, "");
    const trimmedHint = (userHint || "").trim();

    // Check if the user directly typed a concise Zork command (e.g. "open mailbox" or "!take sword")
    const forcedCmd = trimmedHint.startsWith("!")
      ? trimmedHint.slice(1).trim().toLowerCase()
      : (/^[a-z]+(\s+[a-z]+){0,3}$/i.test(trimmedHint) &&
         (candidates.includes(trimmedHint.toLowerCase()) || /^(go|open|take|read|enter|climb|move|turn|attack|look|inventory|north|south|east|west|up|down)\b/i.test(trimmedHint)))
        ? trimmedHint.toLowerCase()
        : "";

    const pool = candidates.filter((c) => !this.recentCommands.slice(-3).includes(c));
    const effectiveCandidates = pool.length > 0 ? pool : (candidates.length > 0 ? candidates : ["look"]);
    let chosenCommand = forcedCmd || effectiveCandidates[0];

    // Compact scene snippet so Bigger-Lily stays squarely inside her native story/play register
    const cleanScene = latestZorkText
      .replace(/ZORK I:[\s\S]*?Serial number \d+\s*/i, "")
      .replace(/\s+/g, " ")
      .trim()
      .slice(0, 320);

    const optionsPreview = effectiveCandidates.slice(0, 4).join(", ");
    const penaltyCaution = this.lastPenaltyNote ? ` (${this.lastPenaltyNote})` : "";
    const promptForLily = forcedCmd
      ? `We are playing Zork together in ${room}! The game says: '${cleanScene}'.${penaltyCaution} You suggested we '${forcedCmd}'! Tell me one cheerful sentence before we try '${forcedCmd}'!`
      : trimmedHint
        ? `We are playing Zork together in ${room}! The game says: '${cleanScene}'.${penaltyCaution} My hint is: '${trimmedHint}'. Our best moves are ${optionsPreview}. Tell me what we should try next!`
        : `We are exploring ${room} in our Zork adventure! '${cleanScene}'${penaltyCaution} Should we ${chosenCommand}, or try ${optionsPreview}? Tell me what you notice and want to do!`;

    const liveSys = getSystemPrompt();
    const zorkHistoryMsgs: Array<{ role: string; content: string }> = [
      ...(liveSys ? [{ role: "system", content: liveSys }] : []),
    ];
    for (const en of this.state.entries.slice(this.preSleepCutoffIdx).slice(-4)) {
      const zTxt = String(en.zorkText || "").replace(/ZORK I:[\s\S]*?Serial number \d+\s*/i, "").replace(/\s+/g, " ").trim().slice(0, 220);
      const lTxt = String(en.lilySpeech || "").replace(/\s+/g, " ").trim().slice(0, 220);
      const cTxt = String(en.command || "").trim();
      if (zTxt) {
        zorkHistoryMsgs.push({ role: "user", content: `Room: ${en.room}. Zork says: "${zTxt}"` });
        zorkHistoryMsgs.push({ role: "assistant", content: lTxt ? `${lTxt}${cTxt ? ` (move: ${cTxt})` : ""}` : (cTxt || "look") });
      }
    }
    zorkHistoryMsgs.push({ role: "user", content: promptForLily });

    let lilyThought = "";
    let thinkStartedAt = 0;
    let thinkHoldMs = 0;
    if (isGlobalCotEnabled()) {
      try {
        const cotResp = await fetch(`${baseUrl}/chat/completions`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          signal: AbortSignal.timeout(18000),
          body: JSON.stringify({
            model: "bigger-lily-202m",
            stream: false,
            temperature: 0.18,
            top_p: 0.84,
            max_tokens: 72,
            messages: zorkHistoryMsgs,
          }),
        });
        if (cotResp.ok) {
          const cotData = (await cotResp.json()) as any;
          lilyThought = String(cotData?.choices?.[0]?.message?.content || "")
            .replace(/^["']+|["']+$/g, "")
            .replace(/\s+/g, " ")
            .trim();
          if (lilyThought && process.env.KINDERA_MUTE !== "1" && process.env.NODE_ENV !== "test") {
            thinkStartedAt = Date.now();
            thinkHoldMs = Math.max(1250, estimateSpeechDurationMs(lilyThought));
            bodyStream.publishThought(lilyThought, thinkHoldMs + 900);
            bodyStream.publishSpeech(lilyThought, "lily_thought");
          }
        }
      } catch {
        // Fallback to direct reply if busy
      }
    }

    const finalZorkMsgs = zorkHistoryMsgs;

    let rawReply = "";
    try {
      const resp = await fetch(`${baseUrl}/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: AbortSignal.timeout(24000),
        body: JSON.stringify({
          model: "bigger-lily-202m",
          stream: false,
          temperature: lilyThought ? 0.36 : 0.62,
          top_p: lilyThought ? 0.88 : 0.90,
          max_tokens: 128,
          messages: finalZorkMsgs,
        }),
      });
      if (resp.ok) {
        const data = (await resp.json()) as any;
        rawReply = String(data?.choices?.[0]?.message?.content || "").trim();
        void fetchAndBroadcastMechInterp();
      }
    } catch {
      // Fallback if loopback server is temporarily busy
    }

    // Score candidate Zork commands by alignment with userHint + Bigger-Lily's generated utterance
    if (!forcedCmd) {
      const combinedSignal = `${trimmedHint} ${rawReply}`.toLowerCase();
      let bestScore = -1e9;
      for (let i = 0; i < effectiveCandidates.length; i++) {
        const cand = effectiveCandidates[i];
        const words = cand.split(/\s+/).filter((w) => w !== "go" && w.length >= 2);
        // Priority bonus + exploratory temperature jitter so Lily explores varied Zork actions instead of locking onto one loop
        let sc = (effectiveCandidates.length - i) * 0.28 + (Math.random() * 0.85);
        for (const w of words) {
          if (trimmedHint.toLowerCase().includes(w)) sc += 6.0;
          if (combinedSignal.includes(w)) sc += 2.4;
        }
        if (cand === "inventory" || cand === "look") sc -= 1.5;
        if (sc > bestScore) {
          bestScore = sc;
          chosenCommand = cand;
        }
      }
    }

    // Clean Bigger-Lily's spoken sentence & bind her spoken action clearly so watching + listening match 1-to-1!
    const cleanedLily = rawReply
      .replace(/^["']+|["']+$/g, "")
      .replace(/\s+/g, " ")
      .trim();

    // Strictly emit ONLY the exact tokens generated by Lily's neural network — never append synthetic templates!
    const finalSpeech = cleanedLily;

    // Finish vocalized thought soliloquy (mouth still) before unveiling and speaking Zork move!
    if (thinkHoldMs > 0 && thinkStartedAt > 0) {
      const remMs = thinkHoldMs - (Date.now() - thinkStartedAt);
      if (remMs > 0) {
        await new Promise((r) => setTimeout(r, remMs));
      }
      bodyStream.publishThought("", 0);
    }

    return { command: chosenCommand, lilySpeech: finalSpeech, lilyThought };
  }

  async step(userHint?: string): Promise<ZorkGameState> {
    if (this.stepping) {
      if (this.state.autoPlaying) this.scheduleNextAutoStep(900);
      return this.state;
    }
    this.stepping = true;
    try {
      if (!this.state.active || !this.proc) {
        await this.start(false);
      }
      this.state.thinking = true;
      this.emitState();

      // Lily looks inward toward the Zork CRT screen while deciding her move
      publishAvatarMood({ curiosity: 0.7, calm: 0.4 }, "curiosity", "inward", "tilted", 7);

      const lastEntry = this.state.entries[this.state.entries.length - 1];
      const latestText = lastEntry ? lastEntry.zorkText : this.state.room;
      const { command, lilySpeech, lilyThought } = await this.decideMoveWithBiggerLily(
        this.state.room,
        latestText,
        this.state.candidates,
        userHint,
      );

      // 1. Lily turns to you and speaks ONLY if her neural model actually generated tokens
      if (lilySpeech) {
        const affectDims = await inferAffect(lilySpeech);
        const topEntry = Object.entries(affectDims).sort((a, b) => b[1] - a[1])[0];
        const domName = topEntry ? topEntry[0] : "curiosity";
        const tiltDir: "level" | "tilted" | "lifted" | "bowed" =
          domName === "joy" || domName === "excitement" ? "lifted" : "tilted";
        publishAvatarMood(affectDims, domName, "you", tiltDir, 9);
        bodyStream.publishSpeech(lilySpeech, "lily");
      }

      const lilyDurMs = lilySpeech ? estimateSpeechDurationMs(lilySpeech) : 0;
      if (lilyDurMs > 0) {
        await sleep(Math.min(2200, Math.round(lilyDurMs * 0.45)));
      }

      // 2. Execute the command inside the MIT Zork I Z-machine!
      const prevInv = this.state.inventory;
      const prevRoom = this.state.room;
      const priorCmds = [...this.recentCommands];
      const res = await this.sendDaemonReq({ op: "cmd", command });
      const newInv = res.inventory || [];

      let { penalty, reason: penaltyReason } = evaluateBadPlayPenalty({
        command,
        zorkText: res.text,
        prevRoom,
        newRoom: res.room,
        prevInventory: prevInv,
        newInventory: newInv,
        recentCommands: priorCmds,
        recentRooms: this.roomHistory,
      });

      // Strict Speech-Command Double-Check: penalize if Lily's spoken sentence contradicts her Zork command or drifts into 3rd-person story!
      const lowSpeech = (lilySpeech || "").toLowerCase().trim();
      const oppositeDirs: Record<string, string> = { north: "south", south: "north", east: "west", west: "east", up: "down", down: "up" };
      const cmdWords = command.toLowerCase().split(/\s+/).filter((w) => w.length >= 2 && w !== "go" && w !== "the");
      const roomWords = `${prevRoom} ${res.room} ${(res.room_objects || []).join(" ")}`
        .toLowerCase()
        .split(/[^a-z]+/)
        .filter((w) => w.length >= 4);
      let speechMismatchReason = "";
      if (lowSpeech.length < 4) {
        speechMismatchReason = "empty/silent speech";
      } else if (/\b(once upon a time|one day,|said lily|lily said|lily walked|her mom|little girl)\b/i.test(lowSpeech)) {
        speechMismatchReason = "3rd-person storybook drift";
      } else {
        for (const cw of cmdWords) {
          const opp = oppositeDirs[cw];
          if (opp && new RegExp(`\\b${opp}\\b`).test(lowSpeech) && !new RegExp(`\\b${cw}\\b`).test(lowSpeech)) {
            speechMismatchReason = `spoke '${opp}' while moving '${cw}'`;
            break;
          }
        }
        if (!speechMismatchReason) {
          const hasOverlap = [...cmdWords, ...roomWords, "door", "room", "look", "open", "take", "explore", "path", "house", "lamp", "sword", "trap"].some(
            (w) => w.length >= 3 && lowSpeech.includes(w.slice(0, Math.min(w.length, 5))),
          );
          if (!hasOverlap) {
            speechMismatchReason = `off-topic speech unmatched to '${command}'`;
          }
        }
      }
      const isSilentZorkSpeech = !lilySpeech || !/[A-Za-z]{2,}/.test(lilySpeech);
      const nonDictZork = (!isSilentZorkSpeech && lilySpeech) ? findOutOfDictionaryTokens(lilySpeech, `${res.text} ${userHint || ""} ${command}`) : [];
      if (isSilentZorkSpeech && process.env.KINDERA_MUTE !== "1") {
        penalty = Math.min(penalty, -25 - Math.max(0, res.score_delta));
        penaltyReason = penaltyReason ? `${penaltyReason} + silent turn foul` : "silent turn foul";
        void applyGameRewardWeightUpdate(-25, "__SILENCE__", 4.0e-4, `I will ${command} carefully!`, 0.35);
      } else if (nonDictZork.length > 0) {
        const oovPen = nonDictZork.length >= 2 ? -22 : -18;
        penalty = Math.min(penalty, oovPen - Math.max(0, res.score_delta));
        const oovMsg = `out-of-dictionary foul (${nonDictZork.map((w) => `'${w}'`).join(", ")})`;
        penaltyReason = penaltyReason ? `${penaltyReason} + ${oovMsg}` : oovMsg;
        void applyGameRewardWeightUpdate(oovPen, nonDictZork.join(" "), 3.8e-4, "", nonDictZork.length >= 2 ? 0.42 : 0.52);
      } else if (speechMismatchReason) {
        // Harsher -18 speech-action contradiction foul (×0.52 factor)
        penalty = -18 - Math.max(0, res.score_delta);
        penaltyReason = penaltyReason ? `${penaltyReason} + ${speechMismatchReason}` : speechMismatchReason;
      }

      this.recentCommands.push(command);
      if (this.recentCommands.length > 12) this.recentCommands.shift();
      this.roomHistory.push(res.room);
      if (this.roomHistory.length > 16) this.roomHistory.shift();

      const updatedPenalties = this.state.totalPenalties + penalty; // negative cumulative sum
      const netScore = res.score + updatedPenalties;
      const absPen = Math.abs(penalty);
      this.lastPenaltyNote = penalty < 0
        ? `Referee deduction: ${absPen} points lost (point deduction) on '${command}' for ${penaltyReason} — match your spoken words to your exact move!`
        : "";

      // Symmetric Zork turn reward: +10 milestone vs -10 major penalty, and +2 clean room/item discovery vs -2 minor stall!
      const noveltyReward = (res.score_delta === 0 && penalty === 0 && (res.room !== prevRoom || newInv.length > prevInv.length))
        ? 2
        : 0;
      const milestoneBenefit = res.score_delta > 0 ? Math.max(10, res.score_delta) : 0;
      const effectiveTurnReward = speechMismatchReason
        ? -10
        : (milestoneBenefit > 0 && penalty === 0 ? milestoneBenefit : (milestoneBenefit + penalty + noveltyReward));
      if (effectiveTurnReward !== 0) {
        void applyGameRewardWeightUpdate(effectiveTurnReward, speechMismatchReason && lilySpeech ? lilySpeech : command);
      }

      // 3. Zork Dungeon Master (`Daniel` narrator voice) reads Zork's response out loud while Lily listens!
      const refMuted = bodyStream.isRefereeMuted();
      const penaltySuffix = penalty < 0 ? ` Penalty: ${absPen} points lost (point deduction) for ${penaltyReason}.` : "";
      const narratorLine = formatZorkForNarratorSpeech(res.text, command) + penaltySuffix;
      if (narratorLine.trim() && !refMuted) {
        bodyStream.publishSpeech(narratorLine, "narrator");
      }
      const narrDurMs = refMuted ? 0 : estimateSpeechDurationMs(narratorLine);

      const fullLilySpeech = lilySpeech;
      let cheerDurMs = 0;
      if (res.score_delta > 0) {
        const scoreNote = `Scored ${res.score_delta} points in ${res.room}!`;
        publishAvatarMood({ joy: 0.95, excitement: 0.85 }, "joy", "you", "lifted", 13);
        if (!refMuted) {
          bodyStream.publishSpeech(scoreNote, "narrator");
          cheerDurMs = estimateSpeechDurationMs(scoreNote);
        }
      } else if (penalty < 0) {
        publishAvatarMood({ uncertainty: 0.65, sadness: 0.35, surprise: 0.25 }, "uncertainty", "inward", "bowed", 8);
      } else if (/troll|grue|cyclops|thief|sword glows/i.test(res.text)) {
        publishAvatarMood({ surprise: 0.8, fear: 0.45, excitement: 0.4 }, "surprise", "inward", "tilted", 12);
      }

      const visited = [...this.state.visitedRooms];
      if (visited[visited.length - 1] !== res.room) {
        visited.push(res.room);
      }

      const nextTurn = (lastEntry?.turn ?? 0) + 1;
      if (this.state.entries.length >= 140) {
        const evictedZork = this.state.entries.slice(0, this.state.entries.length - 139);
        this.preSleepCutoffIdx = Math.max(0, this.preSleepCutoffIdx - evictedZork.length);
        await this.autoSleepBeforeEviction(evictedZork, "zork_window_slide_eviction");
      }
      this.state = {
        ...this.state,
        active: true,
        room: res.room,
        score: res.score,
        netScore,
        totalPenalties: updatedPenalties,
        maxScore: res.max_score || 350,
        moves: res.moves,
        thinking: false,
        inventory: newInv,
        roomObjects: res.room_objects || [],
        visitedRooms: visited.slice(-16),
        candidates: res.candidates || [],
        entries: [
          ...this.state.entries.slice(-139),
          {
            turn: nextTurn,
            room: res.room,
            score: res.score,
            netScore,
            moves: res.moves,
            scoreDelta: res.score_delta,
            penaltyDelta: penalty,
            penaltyReason,
            zorkText: res.text,
            lilySpeech: fullLilySpeech,
            thought: lilyThought || undefined,
            command,
            userHint: userHint?.trim() || undefined,
          },
        ],
      };
      this.emitState();

      if (this.state.autoPlaying && !res.halted) {
        if (refMuted) {
          this.scheduleNextAutoStep(Math.max(300, lilyDurMs + 120));
        } else {
          // Wait for both Lily's sentence AND the Dungeon Master's Zork narration to finish voicing!
          const totalTurnAudioMs = Math.round(lilyDurMs * 0.65) + narrDurMs + cheerDurMs + 700;
          this.scheduleNextAutoStep(Math.max(2600, totalTurnAudioMs));
        }
      }
      return this.state;
    } catch (err: unknown) {
      this.state.thinking = false;
      this.state.error = err instanceof Error ? err.message : String(err);
      this.emitState();
      if (this.state.autoPlaying) this.scheduleNextAutoStep(bodyStream.isRefereeMuted() ? 400 : 2000);
      return this.state;
    } finally {
      this.stepping = false;
      if (this.state.autoPlaying && !this.autoTimer) {
        this.scheduleNextAutoStep(bodyStream.isRefereeMuted() ? 100 : 2500);
      }
    }
  }

  public nudgeAutoStepIfRefereeMuted(): void {
    if (this.state.autoPlaying && !this.stepping && !this.zipping && bodyStream.isRefereeMuted()) {
      this.scheduleNextAutoStep(35);
    }
  }

  /** ⚡ Headless Zork I Z-machine Turbo Zip with live SSE countdown (`N -> N-1 -> ... -> 0`)! */
  async turboZip(steps = 25, voiceSummary = true): Promise<ZorkGameState> {
    if (this.zipping) {
      this.zipCancelRequested = true;
      return this.state;
    }
    const total = Math.max(1, Math.min(1000000, Math.round(Number(steps) || 25)));
    const wasAutoPlaying = this.state.autoPlaying;
    this.setAutoPlay(false);
    this.zipCancelRequested = false;
    this.zipping = true;
    this.state = {
      ...this.state,
      zipping: true,
      zipTotal: total,
      zipRemaining: total,
      lastTurboSummary: `⚡ Zipping ${total} Zork moves (${total} remaining)…`,
    };
    this.emitState();

    await (async () => {
      const waitStart = Date.now();
      while (this.stepping && Date.now() - waitStart < 4500) {
        await new Promise((r) => setTimeout(r, 35));
      }
      const t0 = Date.now();
      let completed = 0;
      let totalGained = 0;
      let totalPens = 0;
      const allDiscovered = new Set<string>([this.state.room]);
      let lastCmd = "open window";
      const chunk = total <= 40 ? 1 : Math.ceil(total / 40);
      try {
        if (!this.state.active || !this.proc) {
          await this.start(false);
        }
        while (completed < total && !this.zipCancelRequested) {
          const stepChunk = Math.min(chunk, total - completed);
          const res = await this.sendDaemonReq({ op: "turbo_zip", steps: stepChunk });
          completed += Number(res.turbo_steps ?? stepChunk);
          const remaining = Math.max(0, total - completed);
          const gained = Number(res.score_gained ?? 0);
          const pens = Number(res.penalties ?? 0);
          totalGained += gained;
          totalPens += pens;
          const updatedPenalties = this.state.totalPenalties + pens;
          const netScore = res.score + updatedPenalties;
          const discovered = res.rooms_discovered || [res.room];
          const mergedVisited = [...this.state.visitedRooms];
          for (const r of discovered) {
            allDiscovered.add(r);
            if (!mergedVisited.includes(r)) mergedVisited.push(r);
          }
          const tail = res.history_tail || [];
          if (tail.length) lastCmd = tail[tail.length - 1].command;
          const baseTurn = (this.state.entries[this.state.entries.length - 1]?.turn ?? 0);
          const newEntries: ZorkTurnEntry[] = tail.map((h, i) => ({
            turn: baseTurn + i + 1,
            room: h.room,
            score: h.score,
            netScore: h.score + updatedPenalties,
            moves: h.moves,
            scoreDelta: h.score_delta,
            penaltyDelta: h.penalty_delta,
            penaltyReason: h.penalty_delta < 0 ? "blocked/hazard during zip" : undefined,
            zorkText: h.text,
            command: h.command,
          }));
          const elapsedMs = Math.max(1, Date.now() - t0);
          const sps = Math.round((completed * 1000) / elapsedMs);
          const summary = remaining > 0 && !this.zipCancelRequested
            ? `⚡ Zipping ${completed}/${total} Zork moves (${remaining} remaining · ${sps} moves/sec) · Score ${res.score}/350`
            : `⚡ Zipped ${completed} Zork moves in ${elapsedMs} ms (${sps} moves/sec) · Score ${res.score}/350 (+${totalGained} pts, ${totalPens} pen) · ${allDiscovered.size} rooms explored!`;
          this.state = {
            ...this.state,
            active: true,
            room: res.room,
            score: res.score,
            netScore,
            totalPenalties: updatedPenalties,
            moves: res.moves,
            thinking: false,
            zipping: remaining > 0 && !this.zipCancelRequested,
            zipTotal: total,
            zipRemaining: remaining > 0 && !this.zipCancelRequested ? remaining : 0,
            inventory: res.inventory || [],
            roomObjects: res.room_objects || [],
            visitedRooms: mergedVisited.slice(-12),
            candidates: res.candidates || [],
            lastTurboSummary: summary,
            entries: [...this.state.entries.slice(-10), ...newEntries].slice(-24),
          };
          this.emitState();
          if (remaining > 0 && !this.zipCancelRequested) {
            if (voiceSummary && process.env.KINDERA_MUTE !== "1") {
              await new Promise((r) => setTimeout(r, 25));
            } else {
              await new Promise((r) => setImmediate(r));
            }
          }
        }

        const netBatchSignal = totalGained + totalPens * 0.25;
        if (netBatchSignal !== 0) {
          void applyGameRewardWeightUpdate(Math.max(-10, Math.min(10, netBatchSignal)), lastCmd, 4.5e-4);
        }

        if (completed > 0 && !this.zipCancelRequested && voiceSummary && process.env.KINDERA_MUTE !== "1") {
          const sps = Math.max(1, Math.round((completed * 1000) / Math.max(1, Date.now() - t0)));
          publishAvatarMood({ excitement: 0.88, joy: 0.8 }, "excitement", "you", "lifted", 11);
          bodyStream.publishSpeech(
            `Zipped ${completed} Zork moves into ${this.state.room} at ${sps} moves per second!`,
            "narrator",
          );
        }
      } finally {
        const wasCanceled = this.zipCancelRequested;
        this.zipping = false;
        this.zipCancelRequested = false;
        this.state.zipping = false;
        this.state.zipRemaining = 0;
        this.emitState();
        if (wasAutoPlaying && !wasCanceled) {
          this.setAutoPlay(true);
        }
      }
    })();

    return this.state;
  }
}

export const zorkPlayer = new ZorkGameController();
