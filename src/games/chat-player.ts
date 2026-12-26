/**
 * Direct Face-to-Face Voiced Chat Controller (`src/games/chat-player.ts`).
 *
 * Lets the user talk directly with Biggest-Lily / Bigger-Lily inside the Kindera web
 * dashboard (`💬 Chat` tab) while watching her 3D VRM face react emotionally with live
 * lip-sync, eye contact (`gaze: "you"`), online `ΔW` reinforcement buttons, and
 * full-resolution `W · A · ΔW` + Neural CT activation streaming.
 */

import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { bodyStream } from "../body-stream.js";
import { inferAffect } from "../tools/affect-infer.js";
import { findOutOfDictionaryTokens } from "./dictionary-guard.js";
import { applyGameRewardWeightUpdate, fetchAndBroadcastMechInterp } from "./mech-bridge.js";
import { GESTURE_POSTURE_LABELS, inferGestureFromText, queryOrTrainBackendMotor, type VoluntaryGestureKey } from "./motor-pathway.js";
import { getSystemPrompt } from "./system-prompt-store.js";

const __dirname_resolved = dirname(fileURLToPath(import.meta.url));
const MAX_CHAT_WINDOW_CHARS = 10000;

interface SocialCircleSnapshot {
  friends: string[];
  not_friends: string[];
  peers: Record<string, { role: string; bond: number; last_event: string }>;
}

function readLiveSocialSnapshot(): SocialCircleSnapshot {
  const candidates = [
    join(__dirname_resolved, "..", "..", "games", "textarena", "lily_social_state.json"),
    join(__dirname_resolved, "..", "games", "textarena", "lily_social_state.json"),
    join(process.cwd(), "games", "textarena", "lily_social_state.json"),
  ];
  for (const p of candidates) {
    if (existsSync(p)) {
      try {
        const obj = JSON.parse(readFileSync(p, "utf-8"));
        if (obj && obj.peers) {
          return {
            friends: Array.isArray(obj.friends) ? obj.friends : [],
            not_friends: Array.isArray(obj.not_friends) ? obj.not_friends : [],
            peers: obj.peers,
          };
        }
      } catch {
        // fallback below
      }
    }
  }
  return {
    friends: ["Iris", "Noah", "Hannah"],
    not_friends: ["Chloe", "Devon"],
    peers: {
      Iris: { role: "baker's apprentice", bond: 3, last_event: "shared warm cinnamon rolls" },
      Noah: { role: "astronomy classmate", bond: 2, last_event: "lent Lily his star chart" },
      Hannah: { role: "violin neighbor", bond: 2, last_event: "played duets on the porch" },
      Chloe: { role: "schoolmate", bond: 0, last_event: "just moved onto the street" },
      Devon: { role: "rival gadget tinkerer", bond: -2, last_event: "hid Lily's brass compass" },
    },
  };
}

export interface DirectChatTurn {
  speaker: "user" | "lily" | "system";
  text: string;
  thought?: string;
  ts: number;
  delta?: number;
}

let globalCotEnabled = true;
export function setGlobalCotEnabled(enabled: boolean): void {
  globalCotEnabled = Boolean(enabled);
}
export function isGlobalCotEnabled(): boolean {
  return globalCotEnabled;
}

export interface DirectChatState {
  gameKind: "chat";
  active: boolean;
  thinking: boolean;
  turns: DirectChatTurn[];
  charCount: number;
  maxChars: number;
  feedbackScore: number;
  systemPrompt: string;
  modelLabel: string;
  lastReply: string;
}

function bbtBaseUrl(): string {
  return (process.env.KINDERA_BIGBABYTALK_URL || "http://127.0.0.1:8421/v1").replace(/\/+$/, "");
}

function dominantFromAffect(affect: Record<string, number>): string {
  let best = "calm";
  let bestVal = -1;
  for (const [k, v] of Object.entries(affect)) {
    if (v > bestVal) {
      bestVal = v;
      best = k;
    }
  }
  return best;
}

class DirectChatController {
  private turns: DirectChatTurn[] = [
    {
      speaker: "system",
      text: "Connected directly to Lily's live neural checkpoint — every reply and spoken word comes 100% from her live neural weights.",
      ts: Date.now(),
    },
  ];
  private thinking = false;
  private feedbackScore = 0;
  private modelLabel = "Active Lily Checkpoint";
  private preSleepCutoffIdx = 0;

  /** Snapshot active working chat turns for synaptic consolidation into weights (optionally flushing the KV window). */
  public exportWorkingContextForSleep(flushingKv = false): string {
    const activeSlice = this.turns.slice(this.preSleepCutoffIdx).filter((t) => t.speaker === "user" || t.speaker === "lily");
    const workingText = activeSlice
      .map((t) => (t.speaker === "lily" ? `Lily said, "${t.text}"` : `"${t.text}" said James.`))
      .join("\n");
    this.turns.push({
      speaker: "system",
      text: flushingKv
        ? "🌙🧹 Sleep Cycle Consolidated & KV Flushed — working context distilled into weights & disk and active KV window cleared."
        : "🌙 Sleep Cycle Consolidated — pre-sleep working context saved into weights & disk (active KV window preserved).",
      ts: Date.now(),
    });
    bodyStream.publishGame(this.getState());
    return workingText;
  }

  /** Independently flush active working chat turns from future KV prompts without forcing sleep! */
  public flushKvWindow(): number {
    const activeCount = this.turns.slice(this.preSleepCutoffIdx).filter((t) => t.speaker === "user" || t.speaker === "lily").length;
    this.turns.push({
      speaker: "system",
      text: "🧹 KV Window Flushed — short-term working prompt context cleared while weights remain intact.",
      ts: Date.now(),
    });
    this.preSleepCutoffIdx = this.turns.length;
    bodyStream.publishGame(this.getState());
    return activeCount;
  }

  /** Distill active chat turns for sleep AND advance `preSleepCutoffIdx` so post-sleep turns start with a clean KV window. */
  public flushContextForSleep(): string {
    const txt = this.exportWorkingContextForSleep(true);
    this.preSleepCutoffIdx = this.turns.length;
    bodyStream.publishGame(this.getState());
    return txt;
  }

  public getState(): DirectChatState {
    const charCount = this.turns.reduce((acc, t) => acc + t.text.length, 0);
    const lastLily = [...this.turns].reverse().find((t) => t.speaker === "lily");
    return {
      gameKind: "chat",
      active: true,
      thinking: this.thinking,
      turns: [...this.turns],
      charCount,
      maxChars: MAX_CHAT_WINDOW_CHARS,
      feedbackScore: this.feedbackScore,
      systemPrompt: getSystemPrompt(),
      modelLabel: this.modelLabel,
      lastReply: lastLily ? lastLily.text : "",
    };
  }

  public clear(_speakGreeting = false): DirectChatState {
    // Automatically Force Sleep & consolidate active chat turns to weights & disk before clearing context!
    const liveTurns = this.turns.filter((t) => t.speaker === "user" || t.speaker === "lily");
    if (liveTurns.length > 0) {
      const evictedText = liveTurns.map((t) => `${t.speaker === "lily" ? "Lily" : "James"}: ${t.text}`).join("\n");
      this.autoSleepBeforeEviction(evictedText, "chat_clear");
    }
    this.turns = [
      {
        speaker: "system",
        text: "Connected directly to Lily's live neural checkpoint — every reply and spoken word comes 100% from her live neural weights (auto-sleep consolidation saved prior context to disk).",
        ts: Date.now(),
      },
    ];
    this.thinking = false;
    this.feedbackScore = 0;
    this.preSleepCutoffIdx = 0;
    const st = this.getState();
    bodyStream.publishGame(st);
    return st;
  }

  public async applyFeedback(reward: number): Promise<DirectChatState> {
    const lastLily = [...this.turns].reverse().find((t) => t.speaker === "lily");
    const targetText = lastLily ? lastLily.text : "Okay!";
    this.feedbackScore = Math.round((this.feedbackScore + reward) * 10) / 10;
    if (lastLily) {
      lastLily.delta = Math.round(((lastLily.delta || 0) + reward) * 10) / 10;
    }
    await applyGameRewardWeightUpdate(reward, targetText);
    const mood = reward >= 0
      ? { joy: 0.78, affection: 0.62, confidence: 0.55 }
      : { uncertainty: 0.62, curiosity: 0.48 };
    bodyStream.publish({
      t: Date.now(),
      idle: false,
      dominant: reward >= 0 ? "joy" : "uncertainty",
      gaze: "you",
      affect: mood,
      head: { tilt: reward >= 0 ? "lifted" : "tilted", degrees: 3 },
      breath: { periodMs: 4600 },
    });
    const st = this.getState();
    bodyStream.publishGame(st);
    return st;
  }

  public async send(rawUserText: string): Promise<DirectChatState> {
    const cleanUser = String(rawUserText || "").replace(/\s+/g, " ").trim();
    if (!cleanUser || this.thinking) {
      return this.getState();
    }

    this.turns.push({ speaker: "user", text: cleanUser, ts: Date.now() });
    this.trimWindow();
    this.thinking = true;

    // Gentle listening posture looking directly at the user
    bodyStream.publish({
      t: Date.now(),
      idle: false,
      dominant: "curiosity",
      gaze: "you",
      affect: { curiosity: 0.68, affection: 0.42, calm: 0.45 },
      head: { tilt: "tilted", degrees: 2.5 },
      breath: { periodMs: 4500 },
    });
    bodyStream.publishGame(this.getState());

    try {
      const socialSnap = readLiveSocialSnapshot();
      const friendsLine = `My family is Mom Clara, Dad Arthur, twin Sam, Nana Rose, Aunt Evelyn, Uncle Marcus, Cousins Maya and Leo, and Great-Uncle Tobias. Today my friends are ${socialSnap.friends.join(", ") || "Sam"}, and I am not friends with ${socialSnap.not_friends.join(", ") || "nobody"}.`;
      const asksAboutSocialOrFamily = /\b(family|friends?|mom|mother|dad|father|sister|brother|twin|uncle|aunt|cousins?|nana|grandma|tobias|clara|arthur|sam|maya|leo|evelyn|marcus|rose)\b/i.test(cleanUser);

      const sysPromptNow = getSystemPrompt();
      const apiMessages: Array<{ role: string; content: string }> = [
        ...(sysPromptNow ? [{ role: "system", content: sysPromptNow }] : []),
        ...(asksAboutSocialOrFamily
          ? [
              { role: "user", content: "Hi Lily! Remind me briefly about your family and friends today." },
              { role: "assistant", content: friendsLine },
            ]
          : []),
      ];
      // Only include post-sleep user->lily pairs (pre-sleep working context was flushed during Sleep Consolidation!)
      const startIdx = Math.max(this.preSleepCutoffIdx, this.turns[0]?.speaker === "lily" ? 1 : 0);
      for (let i = startIdx; i < this.turns.length; i++) {
        const t = this.turns[i];
        if (t.speaker === "user") apiMessages.push({ role: "user", content: t.text });
        else if (t.speaker === "lily") apiMessages.push({ role: "assistant", content: t.text });
      }

      let lilyThought = "";
      if (globalCotEnabled) {
        try {
          // Sample an uncorrupted low-temperature inner perspective draft on clean `apiMessages` for the UI thought bubble.
          // NEVER inject out-of-distribution `(Think step by step...)` or `[Answer note: ...]` inside the user's quote,
          // which previously placed Lily's first-person draft inside the user's utterance and inverted I/you Theory of Mind!
          const cotResp = await fetch(`${bbtBaseUrl()}/chat/completions`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              model: "bigger-lily-202m",
              messages: apiMessages,
              temperature: 0.16,
              top_p: 0.84,
              max_tokens: 28,
              stream: false,
            }),
          });
          if (cotResp.ok) {
            const cotData = (await cotResp.json()) as { choices?: Array<{ message?: { content?: string } }> };
            lilyThought = String(cotData.choices?.[0]?.message?.content || "").replace(/\s+/g, " ").trim();
          }
        } catch { /* fallback to direct reply */ }
      }

      const finalMessages = apiMessages;

      const resp = await fetch(`${bbtBaseUrl()}/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "bigger-lily-202m",
          messages: finalMessages,
          temperature: 0.34,
          top_p: 0.88,
          max_tokens: 56,
          stream: false,
        }),
      });
      if (!resp.ok) {
        throw new Error(`Model server HTTP ${resp.status}`);
      }
      const payload = (await resp.json()) as {
        model?: string;
        choices?: Array<{ message?: { content?: string } }>;
      };
      if (payload.model) {
        this.modelLabel = payload.model.includes("943m")
          ? "Biggest-Lily 943.41M"
          : payload.model;
      }
      const rawModelReply = (payload.choices?.[0]?.message?.content || "").replace(/\s+/g, " ").trim();
      if (!rawModelReply || !/[A-Za-z0-9]/.test(rawModelReply)) {
        this.thinking = false;
        this.feedbackScore = Math.round((this.feedbackScore - 45) * 10) / 10;
        void applyGameRewardWeightUpdate(-45, "__SILENCE__", 4.6e-4, "Hello! I am right here — let's talk and play together!", 0.25);
        this.turns.push({
          speaker: "system",
          text: "⚠️ Silence foul (-45 pts / ×0.25 factor): 0 spoken words emitted — applied strong negative stop-token penalty to weights.",
          ts: Date.now(),
          delta: -45,
        });
        const stEmpty = this.getState();
        bodyStream.publishGame(stEmpty);
        return stEmpty;
      }
      const reply = rawModelReply;
      // Cross-turn self-repetition check across prior Lily chat turns: penalize & dampen ΔW if she repeats herself across turns!
      const normForRep = (s: string) => s.toLowerCase().replace(/[^a-z0-9\s]/g, "").replace(/\s+/g, " ").trim();
      const normReply = normForRep(reply);
      const priorLilyTurns = this.turns
        .filter((t) => t.speaker === "lily")
        .slice(-5)
        .map((t) => normForRep(t.text))
        .filter((s) => s.length >= 4);
      let repeatMatches = 0;
      for (const prevNorm of priorLilyTurns) {
        if (prevNorm === normReply) {
          repeatMatches += 1;
        } else {
          const wA = new Set(normReply.split(" ").filter((w) => w.length >= 3));
          const wB = new Set(prevNorm.split(" ").filter((w) => w.length >= 3));
          if (wA.size >= 3 && wB.size >= 3) {
            let inter = 0;
            for (const w of wA) if (wB.has(w)) inter += 1;
            const jacc = inter / Math.max(1, wA.size + wB.size - inter);
            if (jacc >= 0.84) repeatMatches += 1;
          }
        }
      }
      let repDelta: number | undefined;
      let oovNote = "";
      const hasWords = /[A-Za-z]{2,}/.test(reply || "");
      const nonDictWords = hasWords ? findOutOfDictionaryTokens(reply, cleanUser) : [];
      if (!hasWords) {
        repDelta = -45;
        this.feedbackScore = Math.round((this.feedbackScore - 45) * 10) / 10;
        oovNote = "⚠️ Silence foul (-45 pts / ×0.25 factor): empty or silent response penalized.";
        void applyGameRewardWeightUpdate(-45, "__SILENCE__", 4.6e-4, "Hello! Let's talk and play together.", 0.25);
      } else if (nonDictWords.length > 0) {
        const oovDelta = nonDictWords.length >= 2 ? -22 : -18;
        const oovFactor = nonDictWords.length >= 2 ? 0.42 : 0.52;
        repDelta = repDelta !== undefined ? Math.min(repDelta, oovDelta) : oovDelta;
        this.feedbackScore = Math.round((this.feedbackScore + oovDelta) * 10) / 10;
        oovNote = `⚠️ Out-of-dictionary foul (${oovDelta} pts / ×${oovFactor.toFixed(2)} factor): ${nonDictWords.map((w) => `'${w}'`).join(", ")} not in dictionary or Faker names.`;
        void applyGameRewardWeightUpdate(oovDelta, nonDictWords.join(" "), 3.8e-4, "", oovFactor);
      }
      if (hasWords && repeatMatches > 0) {
        const rPen = repeatMatches >= 2 ? -22 : -18;
        const repFactor = repeatMatches >= 2 ? 0.42 : 0.52;
        repDelta = repDelta !== undefined ? Math.min(repDelta, rPen) : rPen;
        this.feedbackScore = Math.round((this.feedbackScore + rPen) * 10) / 10;
        void applyGameRewardWeightUpdate(rPen, reply, 3.8e-4, "", repFactor);
      }

      this.turns.push({ speaker: "lily", text: reply, thought: lilyThought || undefined, ts: Date.now(), delta: repDelta });
      if (oovNote) {
        this.turns.push({ speaker: "system", text: oovNote, ts: Date.now() });
      }
      this.trimWindow();
      this.thinking = false;

      const affect = await inferAffect(reply);
      const dom = dominantFromAffect(affect);
      const userGest = inferGestureFromText(cleanUser);
      const lilyGest = inferGestureFromText(reply);
      const motorRes = await queryOrTrainBackendMotor({
        cueText: userGest ? cleanUser : `${cleanUser}\n${reply}`,
        targetGesture: userGest && userGest !== "hold_still" ? userGest : null,
        reward: 2.6,
      });
      let chosenGest: VoluntaryGestureKey | null = null;
      if (userGest === "hold_still") {
        chosenGest = null;
      } else if (userGest) {
        chosenGest = userGest;
      } else if (lilyGest && lilyGest !== "hold_still") {
        chosenGest = lilyGest;
      } else if (motorRes && motorRes.prob >= 0.16 && motorRes.gesture !== "hold_still") {
        chosenGest = motorRes.gesture;
      }
      bodyStream.publish({
        t: Date.now(),
        idle: false,
        dominant: dom,
        gaze: chosenGest === "close_eyes" ? "inward" : "you",
        affect,
        head: {
          tilt: chosenGest === "bow_head" ? "bowed" : (dom === "joy" || dom === "excitement" ? "lifted" : dom === "curiosity" ? "tilted" : "level"),
          degrees: chosenGest === "bow_head" ? 10 : 3,
        },
        breath: { periodMs: 4600 },
        ...(chosenGest ? { gesture: chosenGest, posture: GESTURE_POSTURE_LABELS[chosenGest] } : {}),
      });

      const st = this.getState();
      bodyStream.publishGame(st);
      bodyStream.publishSpeech(reply, "lily");
      void fetchAndBroadcastMechInterp();
      return st;
    } catch (err) {
      this.thinking = false;
      this.turns.push({
        speaker: "system",
        text: `Connection note: ${err instanceof Error ? err.message : String(err)}`,
        ts: Date.now(),
      });
      const st = this.getState();
      bodyStream.publishGame(st);
      return st;
    }
  }

  private autoSleepBeforeEviction(evictedText: string, reason: string): void {
    const clean = evictedText.trim();
    if (!clean || process.env.NODE_ENV === "test") return;
    // Brief consolidation micro-sleep (eyes close smoothly while weights & disk snapshot persist, then reopen)
    bodyStream.publish({
      t: Date.now(),
      idle: false,
      sleeping: true,
      dominant: "calm",
      gaze: "inward",
      affect: { calm: 0.92 },
      head: { tilt: "bowed", degrees: 9 },
      breath: { periodMs: 5600 },
    });
    const reopenTimer = setTimeout(() => {
      bodyStream.publish({
        t: Date.now(),
        idle: false,
        sleeping: false,
        dominant: "curiosity",
        gaze: "you",
        affect: { calm: 0.65, curiosity: 0.50 },
        head: { tilt: "level", degrees: 3 },
        breath: { periodMs: 3800 },
      });
    }, 2400);
    reopenTimer.unref?.();
    void fetch(`${bbtBaseUrl()}/sleep`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sleep: true, evicted_text: clean, reason }),
    }).catch(() => {});
  }

  private trimWindow(): void {
    const evicted: DirectChatTurn[] = [];
    while (
      this.turns.length > 4 &&
      this.turns.reduce((acc, t) => acc + t.text.length, 0) > MAX_CHAT_WINDOW_CHARS
    ) {
      const shifted = this.turns.shift();
      if ( shifted ) {
        if (this.preSleepCutoffIdx > 0) this.preSleepCutoffIdx -= 1;
        if (shifted.speaker === "user" || shifted.speaker === "lily") {
          evicted.push(shifted);
        }
      }
    }
    if (evicted.length > 0) {
      const evictedText = evicted.map((t) => `${t.speaker === "lily" ? "Lily" : "James"}: ${t.text}`).join("\n");
      this.autoSleepBeforeEviction(evictedText, "chat_sliding_window");
      this.turns.unshift({
        speaker: "system",
        text: `🌙 Auto-Sleep consolidated ${evicted.length} sliding turn(s) into Lily's weights & disk before shifting context.`,
        ts: Date.now(),
      });
    }
  }
}

export const chatPlayer = new DirectChatController();
