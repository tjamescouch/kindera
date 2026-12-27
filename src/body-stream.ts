/**
 * bodyStream — in-process pub/sub for Kindera's live body, speech, and MIT game screen state.
 */

export type VoiceSpeaker = "lily" | "lily_thought" | "west_thought" | "twin" | "narrator" | "sam";

export interface SpeechEventPayload {
  text: string;
  speaker: VoiceSpeaker;
}

export interface ThoughtEventPayload {
  text: string;
  durationMs: number;
  active: boolean;
  side?: "west" | "lily";
}

export interface ProprioceptiveSpindleState {
  ts: number;
  posture: string;
  gesture: string;
  breathsPerMin: number;
  spineLeanDeg: number;
  hipShiftDeg: number;
  headPitchDeg: number;
  headRollDeg: number;
  headYawDeg: number;
  gazeHorizDeg: number;
  gazeVertDeg: number;
  leftElbowDeg: number;
  rightElbowDeg: number;
  leftHandOpenPct: number;
  rightHandOpenPct: number;
  mouthOpenPct: number;
  predictionErrorDeg: number;
  spindleVector: number[];
  summary: string;
}

type Listener = (state: unknown) => void;
type SpeechListener = (payload: SpeechEventPayload) => void;
type ThoughtListener = (payload: ThoughtEventPayload) => void;
type GameListener = (gameState: unknown) => void;
type MechListener = (mechState: unknown) => void;

const listeners = new Set<Listener>();
const speechListeners = new Set<SpeechListener>();
const thoughtListeners = new Set<ThoughtListener>();
const gameListeners = new Set<GameListener>();
const mechListeners = new Set<MechListener>();
let last: unknown = null;
let lastGame: unknown = null;
let lastMech: unknown = null;
let lastProprioception: ProprioceptiveSpindleState | null = null;
let refereeMuted = false;
let activeAllowedMode: string | null = null;

function extractGamePacketMode(gameState: unknown): string | null {
  if (!gameState || typeof gameState !== "object") return null;
  const st = gameState as Record<string, unknown>;
  if (st.gameKind === "chat") return "chat";
  if (st.gameKind === "corpus") return String(st.corpusKey || "corpus_blended");
  if (st.gameKind === "arena") return String(st.gameKey || "");
  if ("entries" in st && "room" in st) return "zork";
  return null;
}

export const bodyStream = {
  setActiveModeFilter(mode: string | null): void {
    activeAllowedMode = mode;
  },
  isRefereeMuted(): boolean {
    return refereeMuted;
  },

  setRefereeMuted(muted: boolean): void {
    refereeMuted = !!muted;
  },
  /** Publish a new body state to all subscribers. */
  publish(state: unknown): void {
    last = state;
    for (const l of listeners) {
      try { l(state); } catch { /* a bad listener shouldn't break the body */ }
    }
  },

  /** Subscribe to body updates; immediately receive the latest. Returns an unsubscribe fn. */
  subscribe(l: Listener): () => void {
    listeners.add(l);
    if (last !== null) { try { l(last); } catch { /* ignore */ } }
    return () => { listeners.delete(l); };
  },

  latest(): unknown {
    return last;
  },

  subscriberCount(): number {
    return listeners.size;
  },

  /**
   * Publish a line of speech (`speaker: "lily"` drives 3D VRM lip-sync in `Ava (Premium)`;
   * `speaker: "narrator"` voices the Zork Dungeon Master in `Daniel` while Lily listens!).
   */
  publishSpeech(text: string, speaker: VoiceSpeaker = "lily"): void {
    if (speaker === "narrator" && refereeMuted) return;
    const payload: SpeechEventPayload = { text, speaker };
    for (const l of speechListeners) {
      try { l(payload); } catch { /* a bad listener shouldn't break the body */ }
    }
  },

  /** Subscribe to speech events. Returns an unsubscribe fn. */
  subscribeSpeech(l: SpeechListener): () => void {
    speechListeners.add(l);
    return () => { speechListeners.delete(l); };
  },

  /** Publish a silent internal Chain-of-Thought phase (mouth closed, floating thought bubble, contemplative gaze). */
  publishThought(text: string, durationMs = 1400, side: "west" | "lily" = "lily"): void {
    const clean = (text || "").trim();
    const payload: ThoughtEventPayload = {
      text: clean,
      durationMs: clean ? Math.max(400, durationMs) : 0,
      active: Boolean(clean) && durationMs > 0,
      side,
    };
    for (const l of thoughtListeners) {
      try { l(payload); } catch { /* ignore */ }
    }
  },

  subscribeThought(l: ThoughtListener): () => void {
    thoughtListeners.add(l);
    return () => { thoughtListeners.delete(l); };
  },

  /** Publish live MIT game state (e.g. Zork I room, score, transcript, Lily's spoken move). */
  publishGame(gameState: unknown): void {
    const pktMode = extractGamePacketMode(gameState);
    if (activeAllowedMode && pktMode && pktMode !== activeAllowedMode) {
      return; // drop stale SSE frames from any previously active game mode!
    }
    lastGame = gameState;
    for (const l of gameListeners) {
      try { l(gameState); } catch { /* ignore */ }
    }
  },

  /** Subscribe to live game updates; immediately receive latest game snapshot if active. */
  subscribeGame(l: GameListener): () => void {
    gameListeners.add(l);
    if (lastGame !== null) { try { l(lastGame); } catch { /* ignore */ } }
    return () => { gameListeners.delete(l); };
  },

  latestGame(): unknown {
    return lastGame;
  },

  /** Publish live mechanistic interpretability snapshot (`W`, `A`, `Attn`, `ΔW`). */
  publishMech(mechState: unknown): void {
    lastMech = mechState;
    for (const l of mechListeners) {
      try { l(mechState); } catch { /* ignore */ }
    }
  },

  subscribeMech(l: MechListener): () => void {
    mechListeners.add(l);
    if (lastMech !== null) { try { l(lastMech); } catch { /* ignore */ } }
    return () => { mechListeners.delete(l); };
  },

  latestMech(): unknown {
    return lastMech;
  },

  publishProprioception(state: ProprioceptiveSpindleState): void {
    lastProprioception = state;
  },

  latestProprioception(): ProprioceptiveSpindleState | null {
    return lastProprioception;
  },
};
