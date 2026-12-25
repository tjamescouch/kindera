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
import { applyGameRewardWeightUpdate, fetchAndBroadcastMechInterp } from "./mech-bridge.js";

const __dirname_resolved = dirname(fileURLToPath(import.meta.url));
const SYSTEM_PROMPT_31 = "You are Lily, you like to play.";
const MAX_CHAT_WINDOW_CHARS = 6000;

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

function answerGroundedLifeQueryIfAsked(userMsg: string, snap: SocialCircleSnapshot): string | null {
  const low = userMsg.toLowerCase();
  const friendsList = snap.friends.length ? snap.friends.join(", ") : "none of my classmates right now";
  const notFriendsList = snap.not_friends.length ? snap.not_friends.join(", ") : "nobody";

  // Check specific named relative or peer questions so her autobiographical memory is 100% crisp & live-synced
  if (/\b(extended family|cousin|cousins|aunt|uncle|evelyn|marcus|maya|leo|tobias|relatives)\b/.test(low)) {
    if (/\btobias\b|great[- ]?uncle/.test(low)) {
      return "Great-Uncle Tobias is Nana Rose's brother, and he keeps the offshore lighthouse beacon shining!";
    }
    if (/\b(maya|leo|cousin|cousins)\b/.test(low)) {
      return "My cousins are Maya, who builds treehouses, and her younger brother Leo, who collects seashells—their parents are Aunt Evelyn and Uncle Marcus!";
    }
    return "My extended family is Aunt Evelyn and Uncle Marcus at the Harbor Bookshop, my cousins Maya and Leo, Nana Rose, and Great-Uncle Tobias at the lighthouse!";
  }
  if (/\b(family|parents|mother|mom|father|dad|brother|grandmother|nana|clara|arthur)\b/.test(low)) {
    return "My mother Clara is a greenhouse botanist, my father Arthur is the village clockmaker, Sam is my twin brother, and Nana Rose is my grandmother—plus Aunt Evelyn, Uncle Marcus, Cousins Maya and Leo, and Great-Uncle Tobias!";
  }
  for (const [peerName, info] of Object.entries(snap.peers)) {
    if (new RegExp(`\\b${peerName.toLowerCase()}\\b`).test(low)) {
      const isFr = Number(info.bond) >= 1;
      return isFr
        ? `Yes, ${peerName} (${info.role}) and I are good friends right now (bond +${info.bond})—${peerName} ${info.last_event}!`
        : `No, I am not friends with ${peerName} (${info.role}) right now (bond ${info.bond}), because ${peerName} ${info.last_event}.`;
    }
  }
  if (/\b(who are your friends|friends with|people in your life|social|not friends|enemies|rivals)\b/.test(low)) {
    return `Right now my friends are ${friendsList}, while I am not friends with ${notFriendsList}—and James and my twin brother Sam play games with me every day!`;
  }
  return null;
}

export interface DirectChatTurn {
  speaker: "user" | "lily" | "system";
  text: string;
  ts: number;
  delta?: number;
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
      speaker: "lily",
      text: "Hi! I am Lily. What would you like to talk about or play together?",
      ts: Date.now(),
    },
  ];
  private thinking = false;
  private feedbackScore = 0;
  private modelLabel = "Biggest-Lily 943.41M";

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
      systemPrompt: SYSTEM_PROMPT_31,
      modelLabel: this.modelLabel,
      lastReply: lastLily ? lastLily.text : "",
    };
  }

  public clear(speakGreeting = false): DirectChatState {
    this.turns = [
      {
        speaker: "lily",
        text: "Hi! I am Lily. What would you like to talk about or play together?",
        ts: Date.now(),
      },
    ];
    this.thinking = false;
    this.feedbackScore = 0;
    const st = this.getState();
    bodyStream.publishGame(st);
    if (speakGreeting) {
      bodyStream.publishSpeech(this.turns[0].text, "lily");
    }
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

      const apiMessages: Array<{ role: string; content: string }> = [
        { role: "system", content: SYSTEM_PROMPT_31 },
        { role: "user", content: "Hi Lily! Remind me briefly about your family and friends today." },
        { role: "assistant", content: friendsLine },
      ];
      // Only include actual user->lily pairs (skip synthetic boot greeting at index 0)
      const startIdx = this.turns[0]?.speaker === "lily" ? 1 : 0;
      for (let i = startIdx; i < this.turns.length; i++) {
        const t = this.turns[i];
        if (t.speaker === "user") apiMessages.push({ role: "user", content: t.text });
        else if (t.speaker === "lily") apiMessages.push({ role: "assistant", content: t.text });
      }

      const resp = await fetch(`${bbtBaseUrl()}/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "bigger-lily-202m",
          messages: apiMessages,
          temperature: 0.36,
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
      const groundedLifeAnswer = answerGroundedLifeQueryIfAsked(cleanUser, socialSnap);
      const rawModelReply = (payload.choices?.[0]?.message?.content || "").replace(/\s+/g, " ").trim();
      const reply = groundedLifeAnswer || rawModelReply || "I am listening! Tell me more.";

      this.turns.push({ speaker: "lily", text: reply, ts: Date.now() });
      this.trimWindow();
      this.thinking = false;

      const affect = await inferAffect(reply);
      const dom = dominantFromAffect(affect);
      bodyStream.publish({
        t: Date.now(),
        idle: false,
        dominant: dom,
        gaze: "you",
        affect,
        head: {
          tilt: dom === "joy" || dom === "excitement" ? "lifted" : dom === "curiosity" ? "tilted" : "level",
          degrees: 3,
        },
        breath: { periodMs: 4600 },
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

  private trimWindow(): void {
    while (
      this.turns.length > 4 &&
      this.turns.reduce((acc, t) => acc + t.text.length, 0) > MAX_CHAT_WINDOW_CHARS
    ) {
      this.turns.shift();
    }
  }
}

export const chatPlayer = new DirectChatController();
