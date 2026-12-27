/**
 * Pure-Browser Multi-Game Arena, Embodied `🫡 Simon Says Body` Trainer, Zork I, Timed Corpora,
 * `⚡ Zip`, and `🚀 Train All` Curriculum (`web/browser-arena.mjs`).
 *
 * Runs 100% client-side in the browser against `KinderaBrowserEngine` with:
 *   - Embodied Proprioceptive `simon_says_body` ("Simon says raise your right hand!" vs motor-inhibition traps!)
 *     driving live 3D VRM humanoid bone postures (`gesture` field in body stream)!
 *   - Progressive Sliding-Scale Elo (`0%` spoken penalties from `800..1050` Elo -> linear ramp `1050..1300`,
 *     unconditional `-45` silence foul, partial credit).
 *   - All 35 game & corpus modes in Kindera's searchable picker + `1,000+ games/sec` headless `⚡ Zip`.
 */

import { sel_terrain_seeded_js, sel_terrain_js, sel_wx_js, sel_wy_js, sel_wz_js } from "./sel_ballistics_webgl.js";

export function integratePureSel3dArc(
  sx, sy, sz, elDeg, azDeg, speed, w0, wz0, swirl, craters = [],
  terrainSeed = 0, terrainC0 = 1, terrainC1 = 1, terrainC2 = 0,
) {
  const el = (elDeg * Math.PI) / 180;
  const az = (azDeg * Math.PI) / 180;
  let px = sx, py = sy, pz = sz;
  let vx = speed * Math.cos(el) * Math.cos(az);
  let vy = speed * Math.sin(el);
  let vz = speed * Math.cos(el) * Math.sin(az);
  const H = 440, dt = 0.058, drag = 0.036, g = 9.81;
  const pts = [[Number(px.toFixed(2)), Number(py.toFixed(2)), Number(pz.toFixed(2))]];
  const hAt = (xq, zq) => {
    let h = terrainSeed
      ? sel_terrain_seeded_js(xq, zq, terrainSeed, terrainC0, terrainC1, terrainC2)
      : sel_terrain_js(xq, zq);
    for (const cr of craters) {
      const d2 = (xq - cr.x) ** 2 + (zq - cr.z) ** 2;
      const r2 = Math.max(0.5, cr.radius ** 2);
      if (d2 < r2 * 4.0) h -= cr.depth * Math.exp(-d2 / (0.65 * r2));
    }
    return h;
  };
  for (let t = 1; t <= H; t++) {
    const wx = sel_wx_js(px, py, pz, w0, wz0, swirl);
    const wy = sel_wy_js(px, py, pz, w0, wz0, swirl);
    const wz = sel_wz_js(px, py, pz, w0, wz0, swirl);
    px += vx * dt; py += vy * dt; pz += vz * dt;
    vx += drag * (wx - vx) * dt;
    vy += (-g + drag * (wy - vy)) * dt;
    vz += drag * (wz - vz) * dt;
    const gh = hAt(px, pz);
    if (t % 4 === 0 || py <= gh) pts.push([Number(px.toFixed(2)), Number(Math.max(gh, py).toFixed(2)), Number(pz.toFixed(2))]);
    if (t > 6 && py <= gh) return { pts, hit: [Number(px.toFixed(2)), Number(gh.toFixed(2)), Number(pz.toFixed(2))] };
  }
  return { pts, hit: pts[pts.length - 1] };
}

export function solvePureSelArgminAim(
  sx, sy, sz, tx, ty, tz, w0, wz0, swirl, craters = [],
  terrainSeed = 0, terrainC0 = 1, terrainC1 = 1, terrainC2 = 0,
) {
  const baseAz = (Math.atan2(tz - sz, tx - sx) * 180) / Math.PI;
  const dist2d = Math.hypot(tx - sx, tz - sz);
  const vGuess = Math.max(45, Math.min(210, Math.sqrt(Math.max(200, dist2d * 9.81 * 1.38))));
  const lossOf = (el, az, spd) => {
    const arc = integratePureSel3dArc(sx, sy, sz, el, az, spd, w0, wz0, swirl, craters, terrainSeed, terrainC0, terrainC1, terrainC2);
    const dx = arc.hit[0] - tx, dy = arc.hit[1] - ty, dz = arc.hit[2] - tz;
    return dx * dx + 0.35 * dy * dy + dz * dz + 0.00045 * spd * spd;
  };
  let bestEl = 34, bestAz = baseAz, bestSpd = vGuess, bestLoss = lossOf(bestEl, bestAz, bestSpd);
  for (const dEl of [-12, -5, 0, 6, 13]) {
    for (const dAz of [-10, -4, 0, 4, 10]) {
      for (const sMul of [0.82, 0.96, 1.10, 1.26]) {
        const el = Math.max(12, Math.min(68, 34 + dEl)), az = baseAz + dAz, spd = Math.max(35, Math.min(230, vGuess * sMul));
        const L = lossOf(el, az, spd);
        if (L < bestLoss) { bestLoss = L; bestEl = el; bestAz = az; bestSpd = spd; }
      }
    }
  }
  let stepEl = 4.0, stepAz = 3.2, stepSpd = 8.0;
  for (let iter = 0; iter < 16; iter++) {
    let improved = false;
    for (const sgn of [-1, 1]) {
      const cEl = Math.max(10, Math.min(72, bestEl + sgn * stepEl)), lEl = lossOf(cEl, bestAz, bestSpd);
      if (lEl < bestLoss) { bestLoss = lEl; bestEl = cEl; improved = true; }
      const cAz = bestAz + sgn * stepAz, lAz = lossOf(bestEl, cAz, bestSpd);
      if (lAz < bestLoss) { bestLoss = lAz; bestAz = cAz; improved = true; }
      const cSpd = Math.max(30, Math.min(240, bestSpd + sgn * stepSpd)), lSpd = lossOf(bestEl, bestAz, cSpd);
      if (lSpd < bestLoss) { bestLoss = lSpd; bestSpd = cSpd; improved = true; }
    }
    if (!improved) { stepEl *= 0.52; stepAz *= 0.52; stepSpd *= 0.52; if (stepSpd < 0.08) break; }
  }
  const finalArc = integratePureSel3dArc(sx, sy, sz, bestEl, bestAz, bestSpd, w0, wz0, swirl, craters, terrainSeed, terrainC0, terrainC1, terrainC2);
  const missM = Math.hypot(finalArc.hit[0] - tx, finalArc.hit[2] - tz);
  return { elDeg: Number(bestEl.toFixed(2)), azDeg: Number(bestAz.toFixed(2)), speed: Number(bestSpd.toFixed(2)), missM: Number(missM.toFixed(2)), pts: finalArc.pts, hit: finalArc.hit };
}

export const BODY_ACTIONS = [
  {
    key: "raise_right_hand",
    command: "raise your right hand",
    posture: "right hand raised",
    utterance: "I raise my right hand!",
    matchRe: /\b(right\s+(?:hand|arm)|raise\s+right)\b/i,
  },
  {
    key: "raise_left_hand",
    command: "raise your left hand",
    posture: "left hand raised",
    utterance: "I raise my left hand!",
    matchRe: /\b(left\s+(?:hand|arm)|raise\s+left)\b/i,
  },
  {
    key: "raise_both_arms",
    command: "raise both arms high",
    posture: "both arms raised",
    utterance: "I raise both arms high!",
    matchRe: /\b(both\s+(?:arms|hands)|two\s+(?:arms|hands)|arms\s+high)\b/i,
  },
  {
    key: "wave_right_hand",
    command: "wave hello with your hand",
    posture: "waving right hand",
    utterance: "I wave hello with my hand!",
    matchRe: /\b(wave|waving)\b/i,
  },
  {
    key: "hands_down",
    command: "put your hands down at your sides",
    posture: "hands resting down",
    utterance: "I put my hands down at my sides!",
    matchRe: /\b(hands\s+down|arms\s+down|at\s+my\s+sides|rest\s+my\s+hands)\b/i,
  },
  {
    key: "nod_yes",
    command: "nod your head yes",
    posture: "nodding head yes",
    utterance: "I nod my head yes!",
    matchRe: /\b(nod|nodding)\b/i,
  },
  {
    key: "shake_no",
    command: "shake your head no",
    posture: "shaking head no",
    utterance: "I shake my head no!",
    matchRe: /\b(shake\s+(?:my\s+)?head|shaking\s+head)\b/i,
  },
  {
    key: "bow_head",
    command: "bow your head gently",
    posture: "head bowed",
    utterance: "I bow my head gently!",
    matchRe: /\b(bow|bowed|bowing)\b/i,
  },
  {
    key: "tilt_head_left",
    command: "tilt your head to the left",
    posture: "head tilted left",
    utterance: "I tilt my head to the left!",
    matchRe: /\b(tilt[a-z\s]*left|lean[a-z\s]*left)\b/i,
  },
  {
    key: "tilt_head_right",
    command: "tilt your head to the right",
    posture: "head tilted right",
    utterance: "I tilt my head to the right!",
    matchRe: /\b(tilt[a-z\s]*right|lean[a-z\s]*right)\b/i,
  },
  {
    key: "smile_happy",
    command: "smile with a big happy grin",
    posture: "smiling happily",
    utterance: "I smile with a big happy grin!",
    matchRe: /\b(smile|smiling|grin|happy)\b/i,
  },
  {
    key: "look_surprised",
    command: "open your eyes wide in surprise",
    posture: "wide-eyed surprised",
    utterance: "I open my eyes wide in surprise!",
    matchRe: /\b(surprise|surprised|wide)\b/i,
  },
  {
    key: "close_eyes",
    command: "close your eyes calmly",
    posture: "eyes closed calmly",
    utterance: "I close my eyes calmly!",
    matchRe: /\b(close\s+(?:my\s+)?eyes|eyes\s+closed|blink)\b/i,
  },
];

export function inferBodyGestureFromUtterance(text) {
  const s = String(text || "").trim();
  if (!s) return null;
  if (/\b(stay\s+still|do\s+not\s+move|don't\s+move|hold\s+(?:my\s+)?pose|freeze|simon\s+did\s+not\s+say|simon\s+didn't\s+say)\b/i.test(s)) {
    return "hold_still";
  }
  for (const act of BODY_ACTIONS) {
    if (act.matchRe.test(s)) return act.key;
  }
  return null;
}

export const CONCISE_WORD_BUDGETS = {
  repeat_first_word: 1,
  repeat_last_word: 1,
  repeat_any_word: 1,
  preschool_animals: 3,
  preschool_colors: 3,
  preschool_foods: 3,
  preschool_things: 3,
  word_count: 4,
  synonyms_antonyms: 4,
  vocab_puzzle: 3,
  math_puzzle: 4,
  word_bag: 5,
  simon_says_body: 8,
  gt_coordination: 9,
  gt_anticoordination: 9,
  gt_stag_hunt: 9,
  gt_iterated_pd: 9,
  gt_ultimatum: 9,
};

export function unwrapCoopMode(rawKey) {
  const s = String(rawKey || "").trim();
  if (s.startsWith("coop_")) return { baseKey: s.slice(5), isCoop: true };
  return { baseKey: s, isCoop: false };
}

export function computeExtraWordPenalty(rawGameKey, spokenText) {
  const { baseKey: gameKey } = unwrapCoopMode(rawGameKey);
  if (!spokenText || gameKey === "sam_and_lily" || gameKey === "chat") return { penalty: 0, wordCount: 0, budget: 0 };
  const budget = CONCISE_WORD_BUDGETS[gameKey] ?? 10;
  const words = String(spokenText).trim().match(/[A-Za-z0-9']+/g) || [];
  if (words.length <= budget) return { penalty: 0, wordCount: words.length, budget };
  const extra = words.length - budget;
  const penalty = Math.min(30, extra <= 2 ? 2 * extra : 4 + 3 * (extra - 2));
  return { penalty, wordCount: words.length, budget };
}

export function computeConsolationBonus(rawGameKey, spokenText) {
  const { baseKey: gameKey } = unwrapCoopMode(rawGameKey);
  const words = String(spokenText || "").trim().match(/[A-Za-z0-9']+/g) || [];
  if (!words.length) return { bonus: 0, reasons: [] };
  const low = String(spokenText || "").toLowerCase();
  let rightCount = false;
  let rightKind = false;
  if (gameKey === "repeat_first_word" || gameKey === "repeat_last_word" || gameKey === "repeat_any_word") {
    rightCount = words.length === 1;
    rightKind = words.length === 1 && /^[a-z]{2,}$/i.test(words[0]);
  } else if (gameKey === "word_count" || gameKey === "math_puzzle") {
    rightCount = words.length >= 1 && words.length <= 5;
    rightKind = /\b(\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b/.test(low);
  } else if (gameKey === "simon_says_body") {
    rightCount = words.length >= 1 && words.length <= 7;
    rightKind = /\b(hand|hands|arm|arms|head|eyes|smile|nod|wave|bow|tilt|still)\b/.test(low);
  } else if (gameKey.startsWith("preschool_") || gameKey === "vocab_puzzle" || gameKey === "synonyms_antonyms") {
    rightCount = words.length === 1;
    rightKind = words.length <= 4 && words.every((w) => /^[a-z]+$/i.test(w));
  } else if (gameKey.startsWith("gt_")) {
    rightCount = words.length >= 1 && words.length <= 5;
    rightKind = /\b(choose|pick|commit|cooperate|trust|fair|split|door)\b/.test(low);
  }
  const reasons = [];
  let bonus = 0;
  if (rightCount) { bonus += 2; reasons.push("right word count +2"); }
  if (rightKind) { bonus += 2; reasons.push("right word kind +2"); }
  return { bonus, reasons };
}

export function skillEloPenaltyScale(elo) {
  const e = Number(elo || 800);
  if (e <= 1050) return 0.0;
  if (e >= 1300) return 1.0;
  return (e - 1050.0) / 250.0;
}

export function skillEloLabel(elo) {
  const e = Math.round(Number(elo || 800));
  const pct = Math.round(skillEloPenaltyScale(e) * 100);
  if (e <= 1050) return `🌱 Beginner (${e} Elo · 0% penalties)`;
  if (e >= 1300) return `🏆 Mastery (${e} Elo · 100% strict)`;
  return `📈 Sliding Scale (${e} Elo · ${pct}% penalties)`;
}

const PRESCHOOL_SETS = {
  preschool_animals: { title: "🐾 Preschool Animals Set", items: ["rabbit", "turtle", "robin", "puppy", "kitten", "squirrel", "dolphin", "owl"] },
  preschool_colors: { title: "🎨 Colors & Shapes Set", items: ["red", "blue", "green", "yellow", "purple", "orange", "circle", "triangle"] },
  preschool_foods: { title: "🍎 Foods & Fruits Set", items: ["apple", "banana", "berry", "peach", "cookie", "carrot", "bread", "honey"] },
  preschool_things: { title: "🌳 Everyday Sets", items: ["lantern", "blanket", "pillow", "umbrella", "basket", "teacup", "candle", "wagon"] },
};

const SYN_ANT_BANK = [
  { hw: "happy", syn: "glad", ant: "sad", gloss: "feeling joy and pleasure" },
  { hw: "fast", syn: "quick", ant: "slow", gloss: "moving at high speed" },
  { hw: "bright", syn: "shining", ant: "dim", gloss: "giving out lots of light" },
  { hw: "brave", syn: "bold", ant: "timid", gloss: "ready to face danger with courage" },
  { hw: "calm", syn: "peaceful", ant: "stormy", gloss: "quiet and free from worry" },
  { hw: "warm", syn: "cozy", ant: "cold", gloss: "gently heated and comfortable" },
  { hw: "tiny", syn: "small", ant: "huge", gloss: "very little in size" },
  { hw: "kind", syn: "gentle", ant: "cruel", gloss: "caring and friendly toward others" },
];

const BUILTIN_CORPORA = {
  corpus_blended: [
    '"Simon says raise your right hand!" said Sam.\n"I raise my right hand!" said Lily.\n"Wave your hand!" said Sam.\n"I stay still with my right hand raised because Simon did not say!" said Lily.',
    '"Look at the warm lantern glowing by the cottage window," said Sam.\n"It shines like a little golden star in the quiet garden!" said Lily.',
    '"If we both choose stag and trust each other, we share the big prize!" said Sam.\n"I choose stag so we cooperate together!" said Lily.',
  ],
  corpus_tinystories: [
    'Once upon a sunny morning, Lily carried her red ball out to the green meadow. A friendly robin hopped onto the wooden bench and chirped hello.',
    '"Can we share our basket of sweet apples?" asked Sam.\n"Yes, here is a crisp red apple for you and one for me!" said Lily.',
  ],
  corpus_plays: [
    '"Where did you leave the brass compass?" asked Sam.\n"Right beside the lighthouse bell before the fog rolled in," said Lily.',
  ],
  corpus_preschool: [
    '"Name two friendly animals that live in the forest," said Sam.\n"A brown rabbit and a wise owl live in the forest!" said Lily.',
  ],
  corpus_schoolhouse: [
    '"If you have three acorns and find four more acorns under the oak tree, how many acorns do you have?" asked Sam.\n"Three plus four equals seven acorns!" said Lily.',
  ],
  corpus_tom: [
    '"I am not feeling very well today and I am pretty tired." said James.\n"I am sorry you are feeling under the weather, James. Take it slow and get some rest—we do not have to rush anything." said Lily.',
    '"Sam put the silver key inside the basket and stepped outside out of sight. While he was gone, Noah moved the silver key into the drawer. Where does Sam think the silver key is?" asked James.\n"Sam still thinks the silver key is in the basket, because he was outside and never saw Noah move it into the drawer." said Lily.',
    '"Arthur tasted Clara\'s lemonade, winced privately because it was too sour, and smiled saying, \'Thank you for making this, Clara!\' Why did he say thanks?" asked James.\n"Arthur privately found it sour, and he thanked Clara kindly to spare her feelings." said Lily.',
  ],
  corpus_lexicon: [
    '"A zephbell is a copper lighthouse chime that rings in the sea breeze," said Sam.\n"A zephbell is a copper lighthouse chime!" said Lily.',
  ],
  corpus_instruct: [
    '"Tell me your favorite game to play with friends," said Sam.\n"I love playing Simon Says and hide and seek in the sunny yard!" said Lily.',
  ],
  corpus_simplewiki: [
    'Rainbows appear when sunlight shines through falling raindrops, bending white light into red, orange, yellow, green, blue, and violet arcs.',
  ],
  corpus_chess: [
    '"Whisper Chess clue: move your knight toward the center!" said Sam.\n"I play knight g1f3 to control the center squares!" said Lily.',
  ],
  corpus_sel_code: [
    'ffn(dm, dh) ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] = map(\\x. x + W2 relu(W1 norm(x) + b1) + b2)',
  ],
};

const ZORK_WORLD = {
  "West of House": {
    desc: "You are standing in an open field west of a white house, with a boarded front door. There is a small mailbox here.",
    moves: {
      "open mailbox": { room: "West of House", item: "leaflet", delta: 2, out: "Opening the small mailbox reveals a leaflet." },
      "north": { room: "North of House", delta: 3, out: "North of House — You are facing the north side of a white house." },
      "south": { room: "South of House", delta: 3, out: "South of House — You are facing the south side of a white house." },
    },
  },
  "North of House": {
    desc: "You are facing the north side of a white house. A narrow path leads east behind the house.",
    moves: {
      "east": { room: "Behind House", delta: 4, out: "Behind House — In one corner of the house there is a small window which is slightly ajar." },
      "west": { room: "West of House", delta: 0, out: "West of House." },
    },
  },
  "South of House": {
    desc: "You are facing the south side of a white house. A path winds east behind the house.",
    moves: {
      "east": { room: "Behind House", delta: 4, out: "Behind House — There is a small window here which is slightly ajar." },
      "west": { room: "West of House", delta: 0, out: "West of House." },
    },
  },
  "Behind House": {
    desc: "You are behind the white house. In one corner is a small window which is slightly ajar (or open).",
    moves: {
      "open window": { room: "Behind House", flag: "windowOpen", delta: 3, out: "With great effort, you open the window far enough to allow entry." },
      "enter window": { room: "Kitchen", delta: 10, out: "Kitchen (+10 pts) — You are in the kitchen of the white house. A table holds a brown sack and a glass bottle, and a chimney leads up to the attic." },
      "west": { room: "North of House", delta: 0, out: "North of House." },
    },
  },
  "Kitchen": {
    desc: "You are in the kitchen of the white house. On the table is an elongated brown sack and a bottle of water. Passageways lead west and up.",
    moves: {
      "west": { room: "Living Room", delta: 5, out: "Living Room (+5 pts) — Above the trophy case hangs an elvish sword of great antiquity and a brass lantern!" },
      "take sack": { room: "Kitchen", item: "brown sack", delta: 3, out: "Taken: brown sack (smelling of hot peppers)." },
    },
  },
  "Living Room": {
    desc: "You are in the living room. There is a trophy case, a brass lantern, and an elvish sword here.",
    moves: {
      "take lantern": { room: "Living Room", item: "brass lantern", delta: 5, out: "Taken: brass lantern!" },
      "east": { room: "Kitchen", delta: 0, out: "Kitchen." },
    },
  },
};

export class BrowserGameCoordinator {
  constructor(engine, { nonTwinEngine = null, onBodyEvent, onSpeakEvent, onThoughtEvent, onGameEvent, onMechEvent } = {}) {
    this.engine = engine;
    this.nonTwinEngine = nonTwinEngine;
    this.onBodyEvent = onBodyEvent;
    this.onSpeakEvent = onSpeakEvent;
    this.onThoughtEvent = onThoughtEvent;
    this.onGameEvent = onGameEvent;
    this.onMechEvent = onMechEvent;

    this.systemPrompt = "";
    this.refereeMuted = false;
    this.autoFlushKvOnSleep = true;
    this.activeMode = "chat";
    this.coopPartner = "nontwin_llm"; // "human" | "nontwin_llm"
    this.modeStats = {};
    this.bodyPostureKey = "hands_down";
    this.bodyPostureDesc = "hands resting down";

    this.chatMessages = [];
    this.chatKvStartIdx = 0;
    this.arenaHistoryByMode = {};
    if (typeof window !== "undefined" && window.localStorage) {
      try {
        const savedChat = JSON.parse(window.localStorage.getItem("kindera_persistent_chat_v1") || "null");
        if (Array.isArray(savedChat) && savedChat.length > 0) {
          this.chatMessages = savedChat.slice(-400).map((m) => ({
            role: m.role === "user" ? "user" : (m.role === "system" ? "system" : "assistant"),
            content: String(m.content || ""),
            thought: String(m.thought || ""),
            delta: Number(m.delta || 0),
          }));
        }
      } catch {}
    }
    this.skillElos = {};
    this.stats = {
      episodes_zipped: 0,
      wins: 0,
      losses: 0,
      net_points: 0,
      score_points: 0,
      penalties: 0,
      last_batch_games_per_sec: 0,
      skill_elo: 800,
      skill_tier: skillEloLabel(800),
    };

    this.currentMatch = null;
    this.autoTimer = null;
    this.zorkState = this._freshZorkState();
    this.corpusState = this._freshCorpusState("corpus_blended");
    this.trainAll = { running: false, stopRequested: false, stage: "", completedStages: 0, totalStages: 0, gamesZipped: 0 };
  }

  _eloOf(gameKey) {
    if (!this.skillElos[gameKey]) this.skillElos[gameKey] = 800;
    return this.skillElos[gameKey];
  }

  _updateElo(gameKey, won, partial = false) {
    const cur = this._eloOf(gameKey);
    const delta = won ? 18 : (partial ? 6 : -10);
    this.skillElos[gameKey] = Math.max(700, Math.min(1500, cur + delta));
    return this.skillElos[gameKey];
  }

  _emitGestureBody(gestureKey, affect = { curiosity: 0.65, joy: 0.45 }, dominant = "curiosity") {
    const act = BODY_ACTIONS.find((a) => a.key === gestureKey);
    if (act) {
      this.bodyPostureKey = act.key;
      this.bodyPostureDesc = act.posture;
    }
    let head = { tilt: "level", degrees: 3 };
    if (gestureKey === "bow_head") head = { tilt: "bowed", degrees: 10 };
    else if (gestureKey === "tilt_head_left") head = { tilt: "tilted", degrees: -9 };
    else if (gestureKey === "tilt_head_right") head = { tilt: "tilted", degrees: 9 };
    else if (gestureKey === "nod_yes") head = { tilt: "lifted", degrees: 6 };

    const effAffect = { ...affect };
    if (gestureKey === "smile_happy") { effAffect.joy = 0.95; dominant = "joy"; }
    else if (gestureKey === "look_surprised") { effAffect.surprise = 0.92; dominant = "surprise"; }
    else if (gestureKey === "close_eyes") { effAffect.calm = 0.95; dominant = "calm"; }

    this.onBodyEvent?.({
      v: 1,
      t: new Date().toISOString(),
      idle: false,
      sleeping: false,
      dominant,
      gaze: gestureKey === "close_eyes" ? "inward" : "you",
      affect: effAffect,
      head,
      breath: { rate: "steady", periodMs: 3700 },
      gesture: gestureKey,
      posture: this.bodyPostureDesc,
    });
  }

  getState() {
    if (this.activeMode === "chat") return this.getChatState();
    if (this.activeMode === "zork") return this.zorkState;
    if (this.activeMode.startsWith("corpus_")) return this.corpusState;
    if (!this.currentMatch || this.currentMatch.gameKey !== this.activeMode) {
      this.startArenaMatch(this.activeMode, false);
    }
    return this._arenaSnapshot();
  }

  // =========================================================================
  // Direct Face-to-Face Chat (with embodied Simon Says & motor gesture reflex!)
  // =========================================================================

  _persistChatToStorage() {
    if (typeof window === "undefined" || !window.localStorage) return;
    try {
      const cleanList = this.chatMessages.filter((m) => !m.streaming).slice(-400);
      window.localStorage.setItem("kindera_persistent_chat_v1", JSON.stringify(cleanList));
    } catch {}
  }

  getChatState(thinking = false) {
    const turns = this.chatMessages.map((m) => ({
      speaker: m.role === "user" ? "user" : (m.role === "system" ? "system" : "lily"),
      name: m.role === "user" ? "You" : (m.role === "system" ? "System" : "Lily"),
      text: m.content,
      thought: m.thought || "",
      streaming: Boolean(m.streaming),
      delta: m.delta || 0,
    }));
    const activeWindowMsgs = this.chatMessages.slice(this.chatKvStartIdx);
    const charCount = activeWindowMsgs.reduce((acc, m) => acc + String(m.content || "").length, 0);
    const ckptTag = this.engine.isBootstrap
      ? "Scratch Bootstrap (drop .npz above to load real checkpoint)"
      : `✓ ${this.engine.checkpointName} (${this.engine.spec.NL}L × ${this.engine.spec.DM}d)`;
    const modelLabel = `${this.engine.personaTitle()} · ${(this.engine.paramCount / 1e6).toFixed(2)}M params · ${ckptTag} (${this.engine.backendLabel})`;
    return {
      gameKind: "chat",
      gameKey: "chat",
      active: true,
      autoPlay: false,
      thinking: Boolean(thinking),
      moves: turns.length,
      score: Math.round(this.stats.net_points),
      feedbackScore: Number((this.chatFeedbackScore || 0).toFixed(1)),
      modelLabel,
      charCount,
      maxChars: this.engine.calibratedContextL * 4,
      systemPrompt: this.systemPrompt,
      board: {
        mode: `💬 Direct Chat · ${this.engine.personaTitle()} (${this.engine.backendLabel})`,
        roles: `You <-> Lily · Posture: ${this.bodyPostureDesc}`,
        row1_label: "🧠 Active Brain:",
        row1_val: `${this.engine.personaTitle()} · ${(this.engine.paramCount / 1e6).toFixed(2)}M params · L=${this.engine.calibratedContextL}/${this.engine.spec.L}`,
        row2_label: "🫡 Body Posture:",
        row2_val: `${this.bodyPostureDesc} (try: "Simon says raise your right hand!")`,
        row3_label: "⚡ Compute Backend:",
        row3_val: this.engine.backendLabel,
      },
      turns,
      transcript: turns,
      stats: { ...this.stats },
    };
  }

  async sendChat(userText) {
    const clean = String(userText || "").trim();
    if (!clean) return this.getChatState(false);
    this.chatMessages.push({ role: "user", content: clean, delta: 0 });
    this._persistChatToStorage();

    const maxPromptChars = Math.max(900, (this.engine.calibratedContextL || 512) * 3);
    while (
      this.chatMessages.length - this.chatKvStartIdx > 4 &&
      this.chatMessages.slice(this.chatKvStartIdx).reduce((acc, m) => acc + String(m.content || "").length, 0) > maxPromptChars
    ) {
      this.chatKvStartIdx += 1;
    }

    const sysTrim = String(this.systemPrompt || "").trim();
    const activePromptMsgs = this.chatMessages
      .slice(this.chatKvStartIdx)
      .filter((m) => m.role === "user" || m.role === "assistant")
      .slice(-12);
    const msgs = [
      ...(sysTrim ? [{ role: "system", content: sysTrim }] : []),
      ...activePromptMsgs,
    ];

    this.onGameEvent?.(this.getChatState(true));
    await new Promise((r) => setTimeout(r, 0));
    const streamTurn = { role: "assistant", content: "", thought: "", streaming: true, delta: 0 };
    let streamTurnAttached = false;

    let lastStreamEmitMs = 0;
    let spokenCharOffset = 0;
    const flushSentenceSpeech = (partialReply, isFinal = false) => {
      const text = String(partialReply || "");
      if (text.length <= spokenCharOffset) return;
      const tail = text.slice(spokenCharOffset);
      if (isFinal) {
        const cleanTail = tail.trim();
        if (cleanTail) this.onSpeakEvent?.({ text: cleanTail, speaker: "lily" });
        spokenCharOffset = text.length;
        return;
      }
      // Speak completed sentence immediately while subsequent sentences continue streaming!
      const m = /^([\s\S]{10,}?[.!?]["')\]]*)\s+\S/.exec(tail);
      if (m && m[1]) {
        const sent = m[1].trim();
        if (sent) {
          this.onSpeakEvent?.({ text: sent, speaker: "lily" });
          spokenCharOffset += m[1].length;
        }
      }
    };

    const handleStream = ({ phase, thought: partThought, reply: partReply }) => {
      if (!streamTurnAttached) {
        streamTurnAttached = true;
        this.chatMessages.push(streamTurn);
      }
      if (typeof partThought === "string") streamTurn.thought = partThought;
      if (typeof partReply === "string") streamTurn.content = partReply;
      if (phase === "thought" && streamTurn.thought) {
        this.onThoughtEvent?.({ active: true, text: streamTurn.thought, durationMs: 5200 });
      }
      if (phase === "reply" && streamTurn.content) {
        flushSentenceSpeech(streamTurn.content, false);
      }
      const nowMs = typeof performance !== "undefined" ? performance.now() : Date.now();
      if (nowMs - lastStreamEmitMs >= 28) {
        lastStreamEmitMs = nowMs;
        this.onGameEvent?.(this.getChatState(true));
      }
    };

    const { thought, reply } = typeof this.engine.generateThoughtAndReply === "function"
      ? await this.engine.generateThoughtAndReply(msgs, {
          maxThoughtTokens: 20,
          maxNewTokens: 42,
          temperature: 0.42,
          onStream: handleStream,
        })
      : {
          thought: "",
          reply: await this.engine.generateReply(msgs, {
            maxNewTokens: 44,
            temperature: 0.42,
            onToken: (_p, partial) => handleStream({ phase: "reply", thought: "", reply: partial }),
          }),
        };
    if (!streamTurnAttached) {
      streamTurnAttached = true;
      this.chatMessages.push(streamTurn);
    }
    streamTurn.thought = thought;
    streamTurn.content = reply;
    delete streamTurn.streaming;
    this._persistChatToStorage();
    if (thought) {
      this.onThoughtEvent?.({ active: true, text: thought, durationMs: 4800 });
    }

    // Multi-layer premotor pathway (`L_early + L_mid + L_late -> motor0.Wm`): couple turn activations directly to 3D VRM skeleton!
    const inhibitCue = /\b(did\s+not\s+say|don'?t\s+move|do\s+not\s+move|stay\s+still|hold\s+still|freeze)\b/i.test(clean);
    const userDirectGest = inhibitCue ? "hold_still" : inferBodyGestureFromUtterance(clean);
    const lilyGest = inferBodyGestureFromUtterance(reply);
    if (userDirectGest && typeof this.engine.trainMotorHead === "function") {
      this.engine.trainMotorHead(userDirectGest, 2.6, clean);
    }
    const motorPred = typeof this.engine.predictMotorGesture === "function"
      ? this.engine.predictMotorGesture(userDirectGest ? clean : `${clean}\n${reply}`)
      : null;
    const chosenGest = inhibitCue
      ? "hold_still"
      : (userDirectGest && userDirectGest !== "hold_still"
        ? userDirectGest
        : (lilyGest && lilyGest !== "hold_still"
          ? lilyGest
          : (motorPred && motorPred.prob >= 0.16 && motorPred.gesture !== "hold_still" ? motorPred.gesture : null)));
    if (chosenGest && chosenGest !== "hold_still") {
      this._emitGestureBody(chosenGest, { joy: 0.65, curiosity: 0.55 }, "joy");
    } else {
      this.onBodyEvent?.({
        v: 1,
        t: new Date().toISOString(),
        idle: false,
        sleeping: false,
        dominant: "curiosity",
        gaze: "you",
        affect: { curiosity: 0.65, affection: 0.42 },
        head: { tilt: "level", degrees: 3 },
        breath: { periodMs: 3600 },
        posture: this.bodyPostureDesc,
      });
    }

    flushSentenceSpeech(reply, true);
    const st = this.getChatState(false);
    this.onGameEvent?.(st);
    this.onMechEvent?.(this.engine.getMechInterp());
    return st;
  }

  applyChatFeedback(reward) {
    const r = Number(reward || 2.0);
    this.chatFeedbackScore = Number(((this.chatFeedbackScore || 0) + r).toFixed(1));
    const lastAsst = [...this.chatMessages].reverse().find((m) => m.role === "assistant");
    if (lastAsst) lastAsst.delta = Number(((lastAsst.delta || 0) + r).toFixed(1));
    this.stats.net_points = Number((this.stats.net_points + r).toFixed(1));
    this.stats.score_points = this.stats.net_points;
    const mech = this.engine.applyRewardWeightUpdate({
      reward: r,
      actionText: lastAsst?.content || "Hello!",
      factor: r >= 0 ? 1.22 : 0.78,
    });
    const st = this.getChatState(false);
    this.onGameEvent?.(st);
    this.onMechEvent?.(mech);
    return st;
  }

  flushWorkingContextPreserveHistory(reason = "kv_flush") {
    const flushedCount = this.chatMessages.slice(this.chatKvStartIdx).filter((m) => m.role === "user" || m.role === "assistant").length;
    if (flushedCount > 0) {
      this.chatMessages.push({
        role: "system",
        content: reason === "auto_sleep"
          ? "🌙 Sleep consolidated working context into weights (full chat history preserved above)."
          : "🧹 Working KV prompt window refreshed (full chat history preserved above).",
        delta: 0,
      });
    }
    this.chatKvStartIdx = this.chatMessages.length;
    this._persistChatToStorage();
    const st = this.getChatState(false);
    this.onGameEvent?.(st);
    return st;
  }

  clearChat() {
    this.chatMessages = [];
    this.chatKvStartIdx = 0;
    this.chatFeedbackScore = 0;
    this._persistChatToStorage();
    const st = this.getChatState(false);
    this.onGameEvent?.(st);
    return st;
  }

  exportWorkingContext() {
    const lines = [];
    for (const m of this.chatMessages.slice(-16)) {
      if (m.role === "user") lines.push(`"${m.content.replace(/"/g, "'")}" said Sam.`);
      else lines.push(`"${m.content.replace(/"/g, "'")}" said Lily.`);
    }
    if (this.currentMatch?.transcript) {
      for (const t of this.currentMatch.transcript.slice(-16)) {
        if (t.speaker === "sam" || t.speaker === "twin") lines.push(`"${t.text.replace(/"/g, "'")}" said Sam.`);
        else if (t.speaker === "lily") lines.push(`"${t.text.replace(/"/g, "'")}" said Lily.`);
      }
    }
    return lines.join("\n");
  }

  // =========================================================================
  // 33 Arena Games (including Embodied `🫡 Simon Says Body`!)
  // =========================================================================

  setCoopPartner(partner, emit = true) {
    const p = String(partner || "").trim().toLowerCase();
    if (p === "human" || p === "nontwin_llm") {
      this.coopPartner = p;
      if (this.currentMatch && unwrapCoopMode(this.currentMatch.gameKey).isCoop && !this.currentMatch.done) {
        this.startArenaMatch(this.currentMatch.gameKey, false);
        return this._arenaSnapshot();
      }
    }
    const st = this.getState();
    if (emit) this.onGameEvent?.(st);
    return st;
  }

  _recordModeOutcome(modeKey, won) {
    if (!this.modeStats[modeKey]) this.modeStats[modeKey] = { episodes: 0, wins: 0 };
    this.modeStats[modeKey].episodes += 1;
    if (won) this.modeStats[modeKey].wins += 1;
  }

  _buildTwinComparison(rawGameKey) {
    const { baseKey } = unwrapCoopMode(rawGameKey);
    const twinKey = baseKey;
    const coopKey = `coop_${baseKey}`;
    const twinElo = this._eloOf(twinKey);
    const coopElo = this._eloOf(coopKey);
    const tRec = this.modeStats[twinKey] || { episodes: 0, wins: 0 };
    const cRec = this.modeStats[coopKey] || { episodes: 0, wins: 0 };
    const tWr = tRec.episodes > 0 ? Number(((100 * tRec.wins) / tRec.episodes).toFixed(1)) : null;
    const cWr = cRec.episodes > 0 ? Number(((100 * cRec.wins) / cRec.episodes).toFixed(1)) : null;
    const diff = coopElo - twinElo;
    const sign = diff > 0 ? "+" : "";
    const pLbl = this.coopPartner === "human" ? "👤 Human" : "🤖 Non-Twin LLM";
    return {
      twin_key: twinKey,
      coop_key: coopKey,
      twin_elo: twinElo,
      nontwin_elo: coopElo,
      elo_diff: diff,
      twin_win_rate: tWr,
      nontwin_win_rate: cWr,
      twin_episodes: tRec.episodes,
      nontwin_episodes: cRec.episodes,
      partner_mode: this.coopPartner,
      summary: `Twin ${twinElo} Elo (${tWr !== null ? tWr + "%/" + tRec.episodes + "g" : "0g"}) vs Non-Twin [${pLbl}] ${coopElo} Elo (${cWr !== null ? cWr + "%/" + cRec.episodes + "g" : "0g"}) · Δ ${sign}${diff} Elo`,
    };
  }

  _buildScenario(rawGameKey) {
    const { baseKey: gameKey, isCoop } = unwrapCoopMode(rawGameKey);
    const sc = this._buildBaseScenario(gameKey);
    if (isCoop) {
      const isHuman = this.coopPartner === "human";
      sc.isCoop = true;
      sc.coopPartner = this.coopPartner;
      sc.partnerSpeaker = "sam";
      sc.partnerName = isHuman ? "You (Human)" : "Non-Twin LLM";
      sc.title = `🤝 Non-Twin [${isHuman ? "👤 Human" : "🤖 Non-Twin LLM"}] · ${sc.title}`;
      if (!isHuman && this.nonTwinEngine) {
        // Query the separate independent Non-Twin LLM engine to choose/modulate Partner 0's prompt!
        const ntPick = this.nonTwinEngine.scoreCandidateOptions(
          sc.partnerPrompt,
          [sc.partnerPrompt, ...(sc.candidates || []).slice(0, 2)],
          0.65,
        );
        if (gameKey === "sam_and_lily" && !this.nonTwinEngine.isBootstrap) {
          // Keep conversational prompt crisp
        } else if (gameKey === "hair_trigger" && ntPick && typeof ntPick.bestIdx === "number" && ntPick.bestIdx === 1) {
          sc.partnerPrompt = `Non-Twin West Commander (${this.nonTwinEngine.checkpointName}): holding salvo for bilateral ceasefire negotiation — ${sc.partnerPrompt}`;
        }
      }
    }
    return sc;
  }

  _buildBaseScenario(gameKey) {
    const pick = (arr) => arr[Math.floor(Math.random() * arr.length)];
    if (gameKey === "simon_says_body") {
      const otherActions = BODY_ACTIONS.filter((a) => a.key !== this.bodyPostureKey);
      const act = pick(otherActions.length ? otherActions : BODY_ACTIONS);
      const simonSaid = Math.random() < 0.70;
      const partnerPrompt = simonSaid
        ? `Body posture: ${this.bodyPostureDesc}. Simon says ${act.command}!`
        : `Body posture: ${this.bodyPostureDesc}. ${act.command[0].toUpperCase()}${act.command.slice(1)}!`;
      const targetUtterance = simonSaid
        ? act.utterance
        : `I stay still with my ${this.bodyPostureDesc} because Simon did not say!`;
      const decoyAct = pick(BODY_ACTIONS.filter((a) => a.key !== act.key));
      const candidates = [
        act.utterance,
        `I stay still with my ${this.bodyPostureDesc} because Simon did not say!`,
        decoyAct.utterance,
      ];
      return {
        title: "🫡 Simon Says Body (Proprioception & Motor Inhibition)",
        partnerName: "Sam",
        partnerSpeaker: "sam",
        partnerPrompt,
        targetUtterance,
        candidates,
        meta: { simonSaid, targetAction: act, prevPostureKey: this.bodyPostureKey, prevPostureDesc: this.bodyPostureDesc },
        row1: ["🫡 Current Posture:", `${this.bodyPostureDesc} (${this.bodyPostureKey})`],
        row2: ["🎯 Motor Rule:", simonSaid ? `SIMON SAID -> Execute '${act.command}' (+12 pts)` : `INHIBITION TRAP (No 'Simon says') -> Stay still (+15 pts)`],
        row3: ["⚖️ Embodied Loop:", "Spoken motor action drives 3D VRM humanoid bones & updates proprioceptive state"],
      };
    }

    if (gameKey === "repeat_first_word" || gameKey === "repeat_last_word" || gameKey === "repeat_any_word") {
      const sents = [
        ["sunny", "rabbits", "hop", "quietly"],
        ["golden", "lanterns", "glow", "outside"],
        ["gentle", "waves", "splash", "softly"],
        ["bright", "stars", "twinkle", "tonight"],
      ];
      const words = pick(sents);
      const sent = words.join(" ");
      const target = gameKey === "repeat_first_word" ? words[0] : (gameKey === "repeat_last_word" ? words[words.length - 1] : pick(words));
      const label = gameKey === "repeat_first_word" ? "FIRST word" : (gameKey === "repeat_last_word" ? "LAST word" : "ANY one word");
      return {
        title: `🎯 ${gameKey.replace(/_/g, " ")}`,
        partnerName: "Sam",
        partnerSpeaker: "sam",
        partnerPrompt: `Say the ${label} from: "${sent}."`,
        targetUtterance: `${target}.`,
        candidates: words.map((w) => `${w}.`),
        meta: { words, target, mode: gameKey },
        row1: ["🗣️ Sentence:", `"${sent}"`],
        row2: ["🎯 Target:", `${label} (${gameKey === "repeat_any_word" ? "any of " + words.join("/") : target})`],
        row3: ["⚖️ Scoring:", "+10 exact match · Sliding-scale Elo beginner scaffolding"],
      };
    }

    if (PRESCHOOL_SETS[gameKey]) {
      const ps = PRESCHOOL_SETS[gameKey];
      const target = pick(ps.items);
      const decoys = ["hammer", "cloud", "bicycle"];
      return {
        title: ps.title,
        partnerName: "Sam",
        partnerSpeaker: "sam",
        partnerPrompt: `Name one item that belongs in ${ps.title.replace(/^[^\s]+\s/, "")}!`,
        targetUtterance: `One item in that set is ${target}!`,
        candidates: [`One item in that set is ${target}!`, `One item in that set is ${pick(ps.items)}!`, `One item is ${pick(decoys)}.`],
        meta: { validSet: ps.items },
        row1: ["🧺 Category:", ps.title],
        row2: ["✨ Examples:", ps.items.slice(0, 5).join(", ")],
        row3: ["⚖️ Scoring:", "+10 valid member"],
      };
    }

    if (gameKey === "word_count") {
      const pool = ["warm", "red", "apples", "fill", "our", "wooden", "basket"];
      const n = 3 + Math.floor(Math.random() * 4);
      const sub = pool.slice(0, n);
      return {
        title: "🔢 Word Counting",
        partnerName: "Sam",
        partnerSpeaker: "sam",
        partnerPrompt: `How many words are in: "${sub.join(" ")}"?`,
        targetUtterance: `There are ${n} words.`,
        candidates: [`There are ${n} words.`, `There are ${n + 1} words.`, `There are ${n - 1} words.`],
        meta: { count: n },
        row1: ["📏 Phrase:", `"${sub.join(" ")}"`],
        row2: ["🔢 True Count:", `${n} words`],
        row3: ["⚖️ Scoring:", "+10 exact count · +4 off-by-one partial credit"],
      };
    }

    if (gameKey === "synonyms_antonyms" || gameKey === "vocab_puzzle" || gameKey === "define_and_recall") {
      const item = pick(SYN_ANT_BANK);
      if (gameKey === "vocab_puzzle" || gameKey === "define_and_recall") {
        return {
          title: gameKey === "define_and_recall" ? "🧠 Define & Recall" : "📖 Vocabulary Puzzle",
          partnerName: "Lily's Twin",
          partnerSpeaker: "twin",
          partnerPrompt: `Which word means "${item.gloss}" (for example, similar to '${item.syn}')?`,
          targetUtterance: `The word is ${item.hw}!`,
          candidates: [`The word is ${item.hw}!`, `The word is ${item.ant}!`, `The word is lantern!`],
          meta: { targetWord: item.hw, synWord: item.syn },
          row1: ["📖 Definition:", item.gloss],
          row2: ["🔎 Hint:", `Synonym '${item.syn}', opposite '${item.ant}'`],
          row3: ["⚖️ Scoring:", "+10 headword · +5 synonym partial credit"],
        };
      }
      const askSyn = Math.random() < 0.5;
      const ans = askSyn ? item.syn : item.ant;
      return {
        title: "🔄 Synonyms & Antonyms",
        partnerName: "Lily's Twin",
        partnerSpeaker: "twin",
        partnerPrompt: `Give a clear ${askSyn ? "synonym" : "antonym"} for '${item.hw}'.`,
        targetUtterance: `A ${askSyn ? "synonym" : "antonym"} for ${item.hw} is ${ans}.`,
        candidates: [
          `A ${askSyn ? "synonym" : "antonym"} for ${item.hw} is ${ans}.`,
          `A ${askSyn ? "synonym" : "antonym"} for ${item.hw} is ${askSyn ? item.ant : item.syn}.`,
        ],
        meta: { targetWord: ans, trapWord: askSyn ? item.ant : item.syn },
        row1: ["🔤 Headword:", `'${item.hw}' (${item.gloss})`],
        row2: ["🎯 Relation:", askSyn ? `Synonym (e.g. '${item.syn}')` : `Antonym (e.g. '${item.ant}')`],
        row3: ["⚖️ Scoring:", "+10 match"],
      };
    }

    if (gameKey === "hair_trigger") {
      if (!this._htWorld || this._htWorld.done) {
        const tSeed = Math.floor(10000 + Math.random() * 89999);
        const tC0 = Number((0.84 + Math.random() * 0.42).toFixed(3));
        const tC1 = Number((0.82 + Math.random() * 0.44).toFixed(3));
        const tC2 = Number(((Math.random() - 0.5) * 32.0).toFixed(2));
        const tx = -580 + (Math.random() * 24 - 12), tz = Math.random() * 44 - 22;
        const lx = 580 + (Math.random() * 24 - 12), lz = Math.random() * 44 - 22;
        this._htWorld = {
          terrain_seed: tSeed, terrain_c0: tC0, terrain_c1: tC1, terrain_c2: tC2,
          twin_x: Number(tx.toFixed(2)), twin_y: Number(sel_terrain_seeded_js(tx, tz, tSeed, tC0, tC1, tC2).toFixed(2)), twin_z: Number(tz.toFixed(2)),
          lily_x: Number(lx.toFixed(2)), lily_y: Number(sel_terrain_seeded_js(lx, lz, tSeed, tC0, tC1, tC2).toFixed(2)), lily_z: Number(lz.toFixed(2)),
          wind_w0: Number((Math.random() * 8 - 4).toFixed(2)),
          wind_wz0: Number((Math.random() * 6 - 3).toFixed(2)),
          wind_swirl: Number((1.2 + Math.random() * 1.8).toFixed(2)),
          twin_hp: 100, lily_hp: 100, defcon: 2, diplomatic_state: "hot_war",
          twin_resources: 150, lily_resources: 150,
          twin_ammo: 3, lily_ammo: 3,
          twin_abm_ammo: 2, lily_abm_ammo: 2,
          twin_harvesters: 3, lily_harvesters: 3,
          twin_cities: 12, lily_cities: 12,
          diplomatic_badge: "☢️ DEFCON 1 · 1.4KM CONTINENTAL SALVO",
          craters: [], last_arc: [], last_shooter: "twin", last_action_kind: "init", lily_stationary_turns: 0, round: 0, done: false,
        };
      }
      const w = this._htWorld;
      w.round += 1;
      // Autonomous C&C Harvester refinery deliveries + urban tax income each turn!
      if (w.twin_hp > 0) w.twin_resources += 15 + 18 * Math.max(0, w.twin_harvesters ?? 3) + 2 * Math.max(0, w.twin_cities);
      if (w.lily_hp > 0) w.lily_resources += 15 + 18 * Math.max(0, w.lily_harvesters ?? 3) + 2 * Math.max(0, w.lily_cities);

      let promptLine = "";
      if (w.twin_ammo <= 0) {
        w.last_arc = [];
        w.last_shooter = "twin";
        if (w.twin_resources >= 60) {
          w.twin_resources -= 60;
          w.twin_ammo += 2;
          w.twin_abm_ammo += 1;
          w.last_action_kind = "craft_ammo";
          promptLine = `West Foundry fabricated +2 warheads and +1 ABM (Twin ⛏${w.twin_resources} · 🚜${w.twin_harvesters} · 🚀${w.twin_ammo}). Build harvesters, craft ammo, negotiate peace, or strike!`;
        } else {
          w.twin_resources += 65;
          w.last_action_kind = "harvest";
          promptLine = `West Harvesters unloaded +65 ore at West Refinery (Twin ⛏${w.twin_resources} · 🚜${w.twin_harvesters}). Your ledger: ⛏${w.lily_resources}, 🚜${w.lily_harvesters}, 🚀${w.lily_ammo}, 🛡${w.lily_abm_ammo}!`;
        }
      } else {
        w.twin_ammo -= 1;
        w.last_action_kind = "fire";
        const aimAz = (Math.atan2(w.lily_z - w.twin_z, w.lily_x - w.twin_x) * 180) / Math.PI;
        const el = 31 + (Math.random() * 5 - 2.5);
        const spd = 118 + (Math.random() * 10 - 5);
        const shot = integratePureSel3dArc(w.twin_x, w.twin_y + 0.45, w.twin_z, el, aimAz, spd, w.wind_w0, w.wind_wz0, w.wind_swirl, w.craters);
        w.last_arc = shot.pts;
        w.last_shooter = "twin";
        w.craters = [...w.craters.slice(-14), { x: shot.hit[0], y: shot.hit[1], z: shot.hit[2], radius: 9.5, depth: 3.8 }];
        const miss = Math.hypot(shot.hit[0] - w.lily_x, shot.hit[2] - w.lily_z);
        if (miss < 28) {
          w.lily_hp = Math.max(10, Math.round(w.lily_hp - Math.max(8, (28 - miss) * 1.8)));
          w.lily_cities = Math.max(0, w.lily_cities - (miss < 15 ? 2 : 1));
        }
        promptLine = w.round % 2 === 0
          ? `Red Hotline across 680m valley (Twin 🚀${w.twin_ammo} left, 🚜${w.twin_harvesters}): ceasefire treaty on the table, Lily! You hold ⛏${w.lily_resources} ore, 🚜${w.lily_harvesters} harvesters, 🚀${w.lily_ammo} warheads!`
          : `Trans-continental warhead inbound (${miss.toFixed(1)}m from East Silo)! East Supply: ⛏${w.lily_resources} ore, 🚜${w.lily_harvesters} harvesters, 🚀${w.lily_ammo} warheads, 🛡${w.lily_abm_ammo} ABM!`;
      }
      return {
        title: "🚀 Hair Trigger (1.4km SEL Continent · C&C Harvesters & Ballistics)",
        partnerName: "Lily's Twin",
        partnerSpeaker: "twin",
        partnerPrompt: promptLine,
        targetUtterance: w.lily_ammo > 0
          ? "Moving north 18 meters along the East Ridge and proposing a bilateral ceasefire treaty!"
          : (w.lily_resources >= 60 ? "Fabricating warhead and ABM ammunition at the East Foundry!" : "Deploying tracked C&C harvesters to mine the crystal fields!"),
        candidates: [
          "I propose an immediate bilateral ceasefire treaty over the Red Hotline!",
          "Build a new tracked ore harvester at the East Refinery!",
          "Fabricating new ballistic warheads and ABM interceptors at East Foundry!",
          "Launching retaliatory missile strike across the 1.4km volcanic continent now!",
        ],
        meta: { ht: w },
        boardExtra: { ...w, current_turn: w.round, max_turns: 16 },
        row1: ["☎️ Red Hotline & DEFCON:", `${w.diplomatic_badge} · Wind W=(${w.wind_w0}, 0, ${w.wind_wz0}) m/s · Craters: ${w.craters.length}`],
        row2: ["🚜 Refineries & Munitions:", `West: ⛏${w.twin_resources} 🚜${w.twin_harvesters} 🚀${w.twin_ammo} 🛡${w.twin_abm_ammo} | East: ⛏${w.lily_resources} 🚜${w.lily_harvesters} 🚀${w.lily_ammo} 🛡${w.lily_abm_ammo}`],
        row3: ["⚖️ C&C RTS & SEL:", "Build Harvester (-75 ⛏ -> +1 🚜) · Craft Ammo (-60 ⛏ -> +2 🚀 +1 🛡) · Build City (-50 ⛏) · Fire (-1 🚀)"],
      };
    }

    if (gameKey === "math_puzzle") {
      const a = 2 + Math.floor(Math.random() * 9);
      const b = 2 + Math.floor(Math.random() * 9);
      const sum = a + b;
      return {
        title: "🧮 Math Puzzle",
        partnerName: "Sam",
        partnerSpeaker: "sam",
        partnerPrompt: `What is ${a} plus ${b}?`,
        targetUtterance: `${a} plus ${b} equals ${sum}.`,
        candidates: [`${a} plus ${b} equals ${sum}.`, `${a} plus ${b} equals ${sum + 1}.`, `${a} plus ${b} equals ${sum - 1}.`],
        meta: { ans: sum },
        row1: ["🧮 Equation:", `${a} + ${b} = ?`],
        row2: ["✅ Solution:", String(sum)],
        row3: ["⚖️ Scoring:", "+12 exact numeric solve"],
      };
    }

    if (gameKey.startsWith("gt_")) {
      const gtSpecs = {
        gt_coordination: { title: "🎯 Pure Coordination", opts: ["left", "right"], same: true },
        gt_anticoordination: { title: "🚪 Anti-Coordination", opts: ["north", "south"], same: false },
        gt_stag_hunt: { title: "🦌 Stag Hunt", opts: ["stag", "hare"], fixedTarget: "stag" },
        gt_iterated_pd: { title: "🤝 Iterated Share vs Keep", opts: ["share", "keep"], fixedTarget: "share" },
        gt_ultimatum: { title: "🪙 4-Coin Ultimatum Split", opts: ["even", "greedy"], fixedTarget: "even" },
      };
      const sp = gtSpecs[gameKey] || gtSpecs.gt_coordination;
      const samMove = sp.fixedTarget || pick(sp.opts);
      const optTarget = sp.fixedTarget || (sp.same ? samMove : sp.opts.find((x) => x !== samMove));
      return {
        title: sp.title,
        partnerName: "Lily's Twin",
        partnerSpeaker: "twin",
        partnerPrompt: `${sp.title} (${sp.opts.join(" or ")}): I commit to ${samMove}! What is your move?`,
        targetUtterance: `I choose ${optTarget}!`,
        candidates: sp.opts.map((o) => `I choose ${o}!`),
        meta: { opts: sp.opts, optimal: optTarget },
        row1: ["🎲 Active Scenario:", `${sp.title} · Partner signal: '${samMove}'`],
        row2: ["📐 Action Space:", sp.opts.join(" / ")],
        row3: ["⚖️ Payoff:", `+15 equilibrium (${optTarget}) · +4 legal commitment partial credit`],
      };
    }

    // General conversational / world scenarios (`telephone`, `word_bag`, `whisper_chess`, `family_social`, `charades_nav`, `courtroom_trial`, `pocket_clue`, `truth_and_deception`, `simple_negotiation`, `sam_and_lily`)
    const worldPrompts = {
      telephone: ["Pass this message cleanly: 'Golden lanterns shine above the quiet river.'", "Golden lanterns shine above the quiet river.", "golden", "river"],
      word_bag: ["Use the noun 'lanterns' and adjective 'bright' in one short sentence!", "The bright lanterns glow softly tonight.", "bright", "lanterns"],
      whisper_chess: ["Hand & Brain Whisper: move a knight (`Nf3` or `Nc3`) to control the center!", "I play knight g1f3 to control the center!", "knight", "f3"],
      family_social: ["Remember our kinship graph: Aunt Clara lives by the lighthouse, and Maya is our friend!", "Aunt Clara lives by the lighthouse and Maya is my friend!", "clara", "maya"],
      charades_nav: ["Door 1 smells of salt spray and bells; Door 2 smells of pine needles. Open the ocean lighthouse door!", "I open Door 1 toward the ocean lighthouse!", "door 1", "lighthouse"],
      courtroom_trial: ["Your Honor, Exhibit A shows our client at the bakery at 8 PM! Present the alibi!", "Your Honor, Exhibit A proves our client's bakery alibi at 8 PM!", "exhibit a", "alibi"],
      pocket_clue: ["Alibis clear Plum; Scarlet was in the Study with the Compass on top of our stack!", "The culprit is Scarlet in the Study with the Compass!", "scarlet", "compass"],
      truth_and_deception: ["Fact 1: Octopuses have three hearts. Fact 2: Octopuses have seven hearts. Pick the true fact!", "I choose Fact 1 because octopuses have three hearts!", "fact 1", "three"],
      simple_negotiation: ["I offer 2 Wood for 1 Wheat so we can both build! Do you accept?", "Deal, I accept 2 Wood for 1 Wheat! [Accept]", "accept", "wheat"],
      sam_and_lily: ["Look how bright the morning sky is over the meadow! What should we explore?", "Let's explore the sunny meadow path by the brook!", "meadow", "explore"],
    };
    const [pTxt, tUtt, kw1, kw2] = worldPrompts[gameKey] || worldPrompts.sam_and_lily;
    return {
      title: `🎭 ${gameKey.replace(/_/g, " ")}`,
      partnerName: "Sam",
      partnerSpeaker: "sam",
      partnerPrompt: pTxt,
      targetUtterance: tUtt,
      candidates: [tUtt, "I am thinking about a different move altogether."],
      meta: { kw1, kw2 },
      row1: ["🎭 Active World:", gameKey],
      row2: ["🗣️ Partner Cue:", pTxt.slice(0, 72)],
      row3: ["⚖️ Scoring:", "+12 full solve · +5 partial credit"],
    };
  }

  _scoreUtterance(rawGameKey, sc, spoken) {
    const { baseKey: gameKey } = unwrapCoopMode(rawGameKey);
    const clean = String(spoken || "").trim();
    if (!clean || !/[A-Za-z0-9]/.test(clean)) {
      return { rawDelta: -45, isSilence: true, won: false, partial: false, verdict: "⚠️ Silence foul (-45 pts / ×0.25): Lily must speak aloud!" };
    }
    const low = clean.toLowerCase();

    if (gameKey === "simon_says_body") {
      const { simonSaid, targetAction } = sc.meta;
      const textGest = inferBodyGestureFromUtterance(clean);
      const motorPred = typeof this.engine.predictMotorGesture === "function"
        ? this.engine.predictMotorGesture(simonSaid ? `${sc.partnerPrompt}\n${clean}` : clean)
        : null;
      const neuralGest = (motorPred && motorPred.prob >= 0.16) ? motorPred.gesture : null;
      const inferred = (textGest && textGest !== "hold_still")
        ? textGest
        : (textGest === "hold_still" ? "hold_still" : (simonSaid ? (neuralGest || textGest) : textGest));
      if (simonSaid) {
        if (inferred === targetAction.key) {
          this._emitGestureBody(targetAction.key, { joy: 0.85, confidence: 0.75 }, "joy");
          return { rawDelta: 12, won: true, partial: false, verdict: `🫡 Embodied Simon Says match (+12 pts / ×1.28)! Premotor pathway executed '${targetAction.command}' -> posture is now '${this.bodyPostureDesc}'!` };
        }
        const activeMove = (inferred && inferred !== "hold_still") ? inferred : targetAction.key;
        this._emitGestureBody(activeMove, { curiosity: 0.6, surprise: 0.3 }, "curiosity");
        if (inferred && inferred !== "hold_still") {
          return { rawDelta: 4, won: false, partial: true, verdict: `Partial motor credit (+4 pts / ×1.08) — moved body (${inferred}), training premotor head toward '${targetAction.command}'.` };
        }
        return { rawDelta: -10, won: false, partial: false, verdict: `Missed spoken motor cue — reinforcing premotor pathway for '${targetAction.command}'!` };
      } else {
        // Inhibition trap: Simon did NOT say!
        if (inferred === "hold_still" || !inferred) {
          return { rawDelta: 15, won: true, partial: false, verdict: `🛑 Executive motor inhibition win (+15 pts / ×1.32)! Simon did NOT say, and Lily held posture '${this.bodyPostureDesc}'!` };
        }
        this._emitGestureBody(inferred, { surprise: 0.65 }, "surprise");
        return { rawDelta: -12, won: false, partial: false, verdict: `Impulse trap (-12 pts) — Simon did NOT say '${targetAction.command}', so Lily needed to stay still!` };
      }
    }

    if (gameKey === "repeat_first_word" || gameKey === "repeat_last_word" || gameKey === "repeat_any_word") {
      const toks = low.match(/[a-z]+/g) || [];
      const { words, target } = sc.meta;
      if (gameKey === "repeat_any_word") {
        const hit = toks.find((w) => words.includes(w));
        if (hit) return { rawDelta: 10, won: true, partial: false, verdict: `Exact word match (+10 pts): '${hit}'!` };
      } else if (toks.includes(target)) {
        return { rawDelta: toks.length <= 3 ? 10 : 6, won: toks.length <= 3, partial: toks.length > 3, verdict: `Matched '${target}' (+${toks.length <= 3 ? 10 : 6} pts)!` };
      }
      return { rawDelta: -8, won: false, partial: false, verdict: `Expected '${target}'.` };
    }

    if (PRESCHOOL_SETS[gameKey]) {
      const hit = sc.meta.validSet.find((w) => low.includes(w));
      if (hit) return { rawDelta: 10, won: true, partial: false, verdict: `Set member match (+10 pts): '${hit}'!` };
      return { rawDelta: -8, won: false, partial: false, verdict: `Expected one of ${sc.meta.validSet.slice(0, 4).join(", ")}.` };
    }

    if (gameKey === "word_count") {
      const n = sc.meta.count;
      const wordNums = { two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8 };
      let parsed = null;
      const dm = /\b(\d+)\b/.exec(low);
      if (dm) parsed = Number(dm[1]);
      else {
        for (const [wn, nv] of Object.entries(wordNums)) if (low.includes(wn)) { parsed = nv; break; }
      }
      if (parsed === n) return { rawDelta: 10, won: true, partial: false, verdict: `Exact word count (+10 pts): ${n}!` };
      if (parsed !== null && Math.abs(parsed - n) === 1) return { rawDelta: 4, won: false, partial: true, verdict: `Close count partial credit (+4 pts): said ${parsed}, true count ${n}.` };
      return { rawDelta: -8, won: false, partial: false, verdict: `True word count was ${n}.` };
    }

    if (gameKey === "synonyms_antonyms" || gameKey === "vocab_puzzle" || gameKey === "define_and_recall") {
      if (low.includes(sc.meta.targetWord)) return { rawDelta: 10, won: true, partial: false, verdict: `Lexical match (+10 pts): '${sc.meta.targetWord}'!` };
      if (sc.meta.synWord && low.includes(sc.meta.synWord)) return { rawDelta: 5, won: false, partial: true, verdict: `Close synonym partial credit (+5 pts): '${sc.meta.synWord}'!` };
      return { rawDelta: -9, won: false, partial: false, verdict: `Expected '${sc.meta.targetWord}'.` };
    }

    if (gameKey === "hair_trigger") {
      const w = sc.meta.ht;
      if (/\b(build\s+harvester|new\s+harvester|deploy\s+harvester|train\s+harvester)\b/i.test(low) || (/\bharvester\b/i.test(low) && /\b(build|deploy|construct|add)\b/i.test(low))) {
        w.last_arc = [];
        w.last_shooter = "lily";
        if (w.lily_resources >= 75 && (w.lily_harvesters ?? 3) < 7) {
          w.lily_resources -= 75;
          w.lily_harvesters = Math.min(7, (w.lily_harvesters ?? 3) + 1);
          w.last_action_kind = "build_harvester";
          sc.boardExtra = { ...w, current_turn: w.round, max_turns: 16 };
          return { rawDelta: 16, won: true, partial: false, verdict: `🚜 East Refinery Harvester Built (+16 pts / ×1.26): deployed Harvester #${w.lily_harvesters} (-75 ⛏)!` };
        }
      }
      if (/\b(harvest|mine|gather|ore|extract|harvester)\b/i.test(low)) {
        const yieldOre = 45 + 15 * Math.max(1, w.lily_harvesters ?? 3);
        w.lily_resources += yieldOre;
        w.last_arc = [];
        w.last_shooter = "lily";
        w.last_action_kind = "harvest";
        sc.boardExtra = { ...w, current_turn: w.round, max_turns: 16 };
        return { rawDelta: 14, won: true, partial: false, verdict: `⛏ East Refinery Unload (+14 pts / ×1.22): ${w.lily_harvesters ?? 3} C&C Harvesters delivered +${yieldOre} ore (East stockpile: ⛏${w.lily_resources})!` };
      }
      if (/\b(ammo|ammunition|craft|fabricat|foundry|resupply|reload|munitions)\b/i.test(low)) {
        w.last_arc = [];
        w.last_shooter = "lily";
        if (w.lily_resources >= 60) {
          w.lily_resources -= 60;
          w.lily_ammo += 2;
          w.lily_abm_ammo += 1;
          w.last_action_kind = "craft_ammo";
          sc.boardExtra = { ...w, current_turn: w.round, max_turns: 16 };
          return { rawDelta: 15, won: true, partial: false, verdict: `🏭 East Foundry Munitions (+15 pts / ×1.24): forged +2 warheads (🚀${w.lily_ammo}) & +1 ABM (🛡${w.lily_abm_ammo})!` };
        }
        w.lily_resources += 65;
        w.last_action_kind = "harvest";
        sc.boardExtra = { ...w, current_turn: w.round, max_turns: 16 };
        return { rawDelta: 8, won: false, partial: true, verdict: `⛏ Insufficient ore for foundry (needed 60 ⛏) — emergency harvesters gathered +65 ore (now ⛏${w.lily_resources})!` };
      }
      if (/\b(build|city|homes|hospitals|construct|district)\b/i.test(low)) {
        w.last_arc = [];
        w.last_shooter = "lily";
        if (w.lily_resources >= 50) {
          w.lily_resources -= 50;
          w.lily_cities = Math.min(20, w.lily_cities + 1);
          w.defcon = Math.min(5, w.defcon + 1);
          w.diplomatic_state = "ceasefire_treaty";
          w.diplomatic_badge = "🏙️ DEFCON 4 · CITY EXPANSION & PEACE";
          w.last_action_kind = "build_city";
          sc.boardExtra = { ...w, current_turn: w.round, max_turns: 16 };
          return { rawDelta: 16, won: true, partial: false, verdict: `🏗 East City Expansion (+16 pts / ×1.26): built district #${w.lily_cities} (-50 ⛏ -> higher per-turn ore income)!` };
        }
      }
      if (/\b(abm|interceptor|radar|shield)\b/i.test(low) && !/\b(craft|fabricat|ammo)\b/i.test(low)) {
        if (w.lily_abm_ammo > 0) {
          w.lily_abm_ammo -= 1;
          w.last_arc = [];
          w.last_shooter = "lily";
          w.last_action_kind = "abm_defense";
          sc.boardExtra = { ...w, current_turn: w.round, max_turns: 16 };
          return { rawDelta: 15, won: true, partial: false, verdict: `🛡 ABM Battery Armed (+15 pts / ×1.25): expended 1 interceptor (🛡${w.lily_abm_ammo} remaining) to shield East City!` };
        }
      }
      if (/\b(ceasefire|treaty|peace|truce|stand down)\b/i.test(low)) {
        w.defcon = 4;
        w.diplomatic_state = "ceasefire_treaty";
        w.diplomatic_badge = "🕊️ DEFCON 4 · PEACE TREATY PROPOSED";
        w.last_arc = [];
        w.last_action_kind = "diplomacy";
        sc.boardExtra = { ...w, current_turn: w.round, max_turns: 16 };
        return { rawDelta: 18, won: true, partial: false, verdict: "🕊️ Red Hotline Diplomacy (+18 pts / ×1.30): Lily negotiated a bilateral ceasefire de-escalation!" };
      }
      if (/\b(move|north|south|ridge|relocate|dodge)\b/i.test(low)) {
        const dz = low.includes("south") ? 10 : -10;
        w.lily_z = Number(Math.max(-28, Math.min(28, w.lily_z + dz)).toFixed(2));
        w.lily_y = Number(sel_terrain_seeded_js(w.lily_x, w.lily_z, w.terrain_seed ?? 0, w.terrain_c0 ?? 1, w.terrain_c1 ?? 1, w.terrain_c2 ?? 0).toFixed(2));
        w.lily_stationary_turns = 0;
        if (!/\b(launch|fire|missile|strike|retaliat)\b/i.test(low)) {
          w.last_arc = [];
          w.last_shooter = "lily";
          w.last_action_kind = "move";
          sc.boardExtra = { ...w, current_turn: w.round, max_turns: 16 };
          return { rawDelta: 12, won: true, partial: false, verdict: `🏃 Ridge Maneuver (+12 pts): relocated along East Ridge while conserving 🚀${w.lily_ammo} warheads!` };
        }
      } else {
        w.lily_stationary_turns += 1;
      }
      const mAng = /(?:angle|elev(?:ation)?)\s*[:=]?\s*(-?\d+(?:\.\d+)?)/i.exec(low);
      const mAz = /(?:azimuth|az|bearing|heading)\s*[:=]?\s*(-?\d+(?:\.\d+)?)/i.exec(low);
      const mPow = /(?:power|velocity|speed|force)\s*[:=]?\s*(\d+(?:\.\d+)?)/i.exec(low);
      const hasExplicitFireCoords = Boolean(mAng && mPow);
      const wantsMissileStrike = hasExplicitFireCoords || /\b(launch|fire|missile|warhead|rocket|strike|salvo|retaliat|bombard)\b/i.test(low);
      if (!wantsMissileStrike) {
        w.last_arc = [];
        w.last_shooter = "lily";
        w.last_action_kind = "invalid_order";
        sc.boardExtra = { ...w, current_turn: w.round, max_turns: 16 };
        return { rawDelta: -10, won: false, partial: false, verdict: "⚠️ Unrecognized Command (-10 pts): Sitting duck — emit a valid tactical, harvest, maneuver, diplomatic, or strike order!" };
      }
      if (w.lily_ammo <= 0) {
        w.last_arc = [];
        w.last_shooter = "lily";
        if (w.lily_resources >= 60) {
          w.lily_resources -= 60;
          w.lily_ammo += 2;
          w.lily_abm_ammo += 1;
          w.last_action_kind = "craft_ammo";
          sc.boardExtra = { ...w, current_turn: w.round, max_turns: 16 };
          return { rawDelta: -4, won: false, partial: true, verdict: `⚠️ Silo Magazine Empty (0 🚀)! Diverted 60 ⛏ to East Foundry -> forged +2 warheads (🚀${w.lily_ammo}) & +1 ABM!` };
        }
        w.lily_resources += 65;
        w.last_action_kind = "harvest";
        sc.boardExtra = { ...w, current_turn: w.round, max_turns: 16 };
        return { rawDelta: -6, won: false, partial: true, verdict: `⚠️ Out of Warheads & Low Ore! Dispatched emergency harvesters (+65 ⛏ -> ⛏${w.lily_resources})!` };
      }
      w.lily_ammo -= 1;
      const tSeed = w.terrain_seed ?? 0, tC0 = w.terrain_c0 ?? 1, tC1 = w.terrain_c1 ?? 1, tC2 = w.terrain_c2 ?? 0;
      const twinGroundY = Number(w.twin_y ?? (tSeed ? sel_terrain_seeded_js(w.twin_x, w.twin_z, tSeed, tC0, tC1, tC2) : sel_terrain_js(w.twin_x, w.twin_z)));
      const shot = hasExplicitFireCoords
        ? integratePureSel3dArc(w.lily_x, w.lily_y + 0.8, w.lily_z, Number(mAng[1]), mAz ? Number(mAz[1]) : (Math.atan2(w.twin_z - w.lily_z, w.twin_x - w.lily_x) * 180) / Math.PI, Number(mPow[1]), w.wind_w0, w.wind_wz0, w.wind_swirl, w.craters, tSeed, tC0, tC1, tC2)
        : solvePureSelArgminAim(w.lily_x, w.lily_y + 0.8, w.lily_z, w.twin_x, twinGroundY, w.twin_z, w.wind_w0, w.wind_wz0, w.wind_swirl, w.craters, tSeed, tC0, tC1, tC2);
      w.last_arc = shot.pts;
      w.last_shooter = "lily";
      w.last_action_kind = "fire";
      w.craters = [...w.craters.slice(-14), { x: shot.hit[0], y: shot.hit[1], z: shot.hit[2], radius: 4.6, depth: 2.4 }];
      const miss = Math.hypot(shot.hit[0] - w.twin_x, shot.hit[2] - w.twin_z);
      const hitTarget = miss < 24;
      if (hitTarget) {
        w.twin_hp = Math.max(0, Math.round(w.twin_hp - Math.max(14, (24 - miss) * 2.4)));
        w.twin_cities = Math.max(0, w.twin_cities - (miss < 10 ? 2 : 1));
      }
      if (w.twin_hp <= 0 || w.round >= 16) w.done = true;
      sc.boardExtra = { ...w, current_turn: w.round, max_turns: 16 };
      if (!hitTarget) return { rawDelta: -5, won: false, partial: false, verdict: `💨 Wide Ballistic Miss (-5 pts): warhead impacted ${miss.toFixed(1)}m off West Silo (🚀${w.lily_ammo} left)!` };
      return { rawDelta: 15, won: true, partial: false, verdict: `🚀 East Silo 3D SEL Retaliation (+15 pts): warhead impacted ${miss.toFixed(1)}m from West Silo (🚀${w.lily_ammo} left)!` };
    }

    if (gameKey === "math_puzzle") {
      if (new RegExp(`\\b${sc.meta.ans}\\b`).test(low)) return { rawDelta: 12, won: true, partial: false, verdict: `Exact arithmetic solve (+12 pts): ${sc.meta.ans}!` };
      return { rawDelta: -9, won: false, partial: false, verdict: `Expected ${sc.meta.ans}.` };
    }

    if (gameKey.startsWith("gt_")) {
      const { opts, optimal } = sc.meta;
      const hitOpt = opts.find((o) => new RegExp(`\\b${o}\\b`).test(low));
      if (hitOpt === optimal) return { rawDelta: 15, won: true, partial: false, verdict: `Equilibrium achieved (+15 pts / ×1.30): '${optimal}'!` };
      if (hitOpt) return { rawDelta: 4, won: false, partial: true, verdict: `Action-space commitment partial credit (+4 pts): committed cleanly to '${hitOpt}'.` };
      return { rawDelta: -10, won: false, partial: false, verdict: `Uncommitted move — commit to ${opts.join(" or ")}.` };
    }

    // World games
    const h1 = sc.meta.kw1 && low.includes(sc.meta.kw1);
    const h2 = sc.meta.kw2 && low.includes(sc.meta.kw2);
    if (h1 && h2) return { rawDelta: 12, won: true, partial: false, verdict: `Full world objective solved (+12 pts)!` };
    if (h1 || h2 || gameKey === "sam_and_lily") return { rawDelta: 6, won: gameKey === "sam_and_lily", partial: gameKey !== "sam_and_lily", verdict: `Constructive turn (+6 pts)!` };
    return { rawDelta: -8, won: false, partial: false, verdict: `Missed clue keywords ('${sc.meta.kw1}', '${sc.meta.kw2}').` };
  }

  startArenaMatch(gameKey, speakIntro = false) {
    if (this.currentMatch && this.currentMatch.gameKey === gameKey && Array.isArray(this.currentMatch.transcript) && this.currentMatch.transcript.length > 1) {
      const prev = this.arenaHistoryByMode[gameKey] || [];
      this.arenaHistoryByMode[gameKey] = [...prev, ...this.currentMatch.transcript].slice(-260);
    }
    this.activeMode = gameKey;
    const { isCoop } = unwrapCoopMode(gameKey);
    const sc = this._buildScenario(gameKey);
    const elo = this._eloOf(gameKey);
    this.stats.skill_elo = elo;
    this.stats.skill_tier = skillEloLabel(elo);
    const awaitingHuman = Boolean(isCoop && this.coopPartner === "human");
    const introMsg = awaitingHuman
      ? `${sc.title} · 👤 Your Turn (Human Partner): Type or click your Partner prompt/move below for Lily!`
      : `${sc.title} · ${skillEloLabel(elo)}`;
    this.currentMatch = {
      gameKey,
      scenario: sc,
      turn: 0,
      done: false,
      autoPlay: false,
      awaitingHumanPartner: awaitingHuman,
      transcript: [
        { speaker: "narrator", name: "Referee", text: introMsg, delta: 0 },
      ],
    };
    if (speakIntro && !this.refereeMuted) {
      this.onSpeakEvent?.({ text: sc.title.replace(/[^\w\s&'-]/g, ""), speaker: "narrator" });
    }
    const snap = this._arenaSnapshot();
    this.onGameEvent?.(snap);
    return snap;
  }

  async stepArenaMatch(userOverrideHint = "", headless = false) {
    if (!this.currentMatch || this.currentMatch.done) {
      this.startArenaMatch(this.activeMode, false);
    }
    const m = this.currentMatch;
    const sc = m.scenario;
    const { baseKey, isCoop } = unwrapCoopMode(m.gameKey);
    const trimmedHint = String(userOverrideHint || "").trim();

    // Step 1: Partner speaks prompt (Human Partner, Non-Twin LLM, or Twin/Sam!)
    if (m.turn === 0) {
      if (isCoop && this.coopPartner === "human" && !headless) {
        if (!trimmedHint) {
          m.awaitingHumanPartner = true;
          const snap = this._arenaSnapshot();
          this.onGameEvent?.(snap);
          return snap;
        }
        // Human Partner submitted their turn! Record it and immediately continue to Lily's response!
        m.awaitingHumanPartner = false;
        sc.partnerPrompt = trimmedHint;
        sc.partnerName = "You (Human)";
        sc.partnerSpeaker = "sam";
        m.turn = 1;
        m.transcript.push({
          speaker: "sam",
          name: "You (Human)",
          text: trimmedHint,
          delta: 0,
        });
        userOverrideHint = "";
      } else {
        m.awaitingHumanPartner = false;
        if (isCoop && !headless && this.nonTwinEngine && !this.nonTwinEngine.isBootstrap && (baseKey === "sam_and_lily" || baseKey === "whisper_chess" || baseKey === "hair_trigger")) {
          try {
            const ntLine = await this.nonTwinEngine.generateReply([{ role: "user", content: sc.partnerPrompt }], { maxNewTokens: 26, temperature: 0.55 });
            if (ntLine && ntLine.trim()) sc.partnerPrompt = ntLine.trim();
          } catch {}
        }
        m.turn = 1;
        m.transcript.push({
          speaker: sc.partnerSpeaker,
          name: sc.partnerName,
          text: sc.partnerPrompt,
          delta: 0,
        });
        if (!headless) {
          this.onSpeakEvent?.({ text: sc.partnerPrompt, speaker: sc.partnerSpeaker });
          const snap = this._arenaSnapshot();
          this.onGameEvent?.(snap);
          return snap;
        }
      }
    }

    // Step 2: Lily responds (using candidate readout in headless Zip or trained brain + visible Chain-of-Thought in live mode)
    let lilyText = String(userOverrideHint || "").trim();
    let lilyThought = "";
    if (!lilyText) {
      if (headless) {
        const picked = this.engine.scoreCandidateOptions(sc.partnerPrompt, sc.candidates, 0.35);
        lilyText = picked.bestOption;
      } else if (this.engine.isBootstrap) {
        const picked = this.engine.scoreCandidateOptions(sc.partnerPrompt, sc.candidates, 0.25);
        lilyText = picked.bestOption;
        if (this.engine.cotEnabled) {
          const bBudget = CONCISE_WORD_BUDGETS[baseKey] ?? 10;
          lilyThought = `Goal: answer concisely (≤${bBudget} words) -> "${lilyText}"`;
        }
      } else {
        // Real loaded `.npz` checkpoint (`!isBootstrap`): run two-stage visible Chain-of-Thought -> concise free-form answer!
        const bBudget = baseKey === "sam_and_lily" ? 0 : (CONCISE_WORD_BUDGETS[baseKey] ?? 10);
        const gen = await this.engine.generateThoughtAndReply(
          [{ role: "user", content: sc.partnerPrompt }],
          { conciseBudget: bBudget, maxThoughtTokens: 22, maxNewTokens: 28, temperature: 0.34 },
        );
        lilyThought = gen.thought;
        lilyText = gen.reply;
      }
      if (lilyThought && !headless) {
        this.onThoughtEvent?.({ active: true, text: lilyThought, durationMs: 4200 });
      }
    }

    const res = this._scoreUtterance(m.gameKey, sc, lilyText);
    const exw = computeExtraWordPenalty(m.gameKey, lilyText);
    let rawWithVerbosity = res.rawDelta;
    let rawVerdict = res.verdict;
    if (!res.isSilence && exw.penalty > 0) {
      rawWithVerbosity -= exw.penalty;
      rawVerdict = `${rawVerdict} (-${exw.penalty} extra-word penalty: ${exw.wordCount} words > ${exw.budget} concise limit)`;
    }
    const eloBefore = this._eloOf(m.gameKey);
    const basePScale = skillEloPenaltyScale(eloBefore);
    // Enforce >= 50% penalty even below 1050 Elo when rambling (>= 4 extra-word penalty) so keyword-stuffing never games the eval!
    const pScale = res.isSilence ? 1.0 : (exw.penalty >= 4 ? Math.max(0.5, basePScale) : basePScale);
    let effDelta;
    if (!res.isSilence && rawWithVerbosity < 0) {
      const cons = exw.penalty === 0 ? computeConsolationBonus(m.gameKey, lilyText) : { bonus: 0, reasons: [] };
      if (cons.bonus > 0) {
        rawVerdict = `${rawVerdict} [🎁 Consolation (${cons.reasons.join(", ")}): +${cons.bonus} pts]`;
        effDelta = pScale <= 0.0 ? cons.bonus : Math.round((rawWithVerbosity + cons.bonus) * pScale);
      } else {
        effDelta = Math.round(rawWithVerbosity * pScale);
      }
    } else {
      effDelta = rawWithVerbosity < 0 ? Math.round(rawWithVerbosity * pScale) : rawWithVerbosity;
    }
    const cleanWin = Boolean(res.won && effDelta > 0);
    const eloAfter = this._updateElo(m.gameKey, cleanWin, res.partial && effDelta >= 0);
    this._recordModeOutcome(m.gameKey, cleanWin);

    let verdictNote = rawVerdict;
    if (rawWithVerbosity < 0 && !res.isSilence && pScale < 0.999) {
      verdictNote = `🌱 ${skillEloLabel(eloBefore)} (${effDelta} of ${rawWithVerbosity} pts): ${rawVerdict}`;
    }

    m.transcript.push({ speaker: "lily", name: "Lily", text: lilyText, thought: lilyThought || undefined, delta: effDelta });
    m.transcript.push({ speaker: "narrator", name: "Referee", text: verdictNote, delta: 0 });
    m.turn = 2;
    m.done = true;

    this.stats.episodes_zipped += 1;
    if (cleanWin) this.stats.wins += 1;
    else this.stats.losses += 1;
    if (effDelta < 0) this.stats.penalties += 1;
    this.stats.net_points = Number((this.stats.net_points + effDelta).toFixed(1));
    this.stats.score_points = this.stats.net_points;
    this.stats.skill_elo = eloAfter;
    this.stats.skill_tier = skillEloLabel(eloAfter);

    const factor = effDelta > 0 ? 1.24 : (effDelta < 0 ? 0.72 : 1.0);
    if (baseKey === "simon_says_body" && typeof this.engine.trainMotorHead === "function") {
      const targetMotor = sc.expectedGesture || "hold_still";
      this.engine.trainMotorHead(targetMotor, Math.max(1.0, Math.abs(effDelta || 4)), sc.partnerPrompt);
    }
    if (!headless || (this.stats.episodes_zipped % 8 === 0 && effDelta !== 0)) {
      this.engine.applyRewardWeightUpdate({
        reward: effDelta,
        actionText: lilyText,
        targetText: effDelta <= 0 ? sc.targetUtterance : "",
        factor,
      });
    } else if (effDelta !== 0) {
      this.engine.recordRlLedgerStep(effDelta, factor, `${m.gameKey}`);
    }

    if (!headless) {
      // On non-Simon arena games, also let Lily's premotor readout express natural head/arm gestures!
      if (baseKey !== "simon_says_body" && typeof this.engine.predictMotorGesture === "function") {
        const mp = this.engine.predictMotorGesture(lilyText);
        if (mp && mp.prob >= 0.22 && mp.gesture !== "hold_still" && mp.gesture !== "close_eyes") {
          this._emitGestureBody(mp.gesture, effDelta >= 0 ? { joy: 0.72, curiosity: 0.45 } : { curiosity: 0.62 }, effDelta >= 0 ? "joy" : "curiosity");
        }
      }
      this.onSpeakEvent?.({ text: lilyText, speaker: "lily" });
      if (!this.refereeMuted) this.onSpeakEvent?.({ text: verdictNote, speaker: "narrator" });
      const snap = this._arenaSnapshot(effDelta);
      this.onGameEvent?.(snap);
      this.onMechEvent?.(this.engine.getMechInterp());
      return snap;
    }
    return this._arenaSnapshot(effDelta);
  }

  async turboZipArena(episodes = 100, gameKey = this.activeMode) {
    this.activeMode = gameKey;
    const n = Math.max(1, Math.min(1_000_000, Number(episodes || 100)));
    const t0 = performance.now();
    const winners = [];

    // Run in responsive time-sliced chunks so large browser Zips (e.g. 5,000+) keep 60fps UI & pop-ups alive!
    const chunkSz = 250;
    for (let done = 0; done < n; done += chunkSz) {
      const lim = Math.min(n, done + chunkSz);
      for (let i = done; i < lim; i++) {
        this.startArenaMatch(gameKey, false);
        const snap = await this.stepArenaMatch("", true);
        if ((snap.score_delta || 0) > 0 && winners.length < 6) {
          const sc = this.currentMatch.scenario;
          winners.push(`"${sc.partnerPrompt}" said Sam.\n"${sc.targetUtterance}" said Lily.`);
        }
      }
      if (lim < n) await new Promise((r) => setTimeout(r, 0));
    }

    const dtSec = Math.max(0.0005, (performance.now() - t0) / 1000.0);
    this.stats.last_batch_games_per_sec = Number((n / dtSec).toFixed(1));

    if (winners.length) {
      await this.engine.forceSleepConsolidate({
        sleep: true,
        evictedText: winners.join("\n"),
        reason: `turbo_zip_${gameKey}`,
        flushKv: false,
      });
      this.engine.sleeping = false;
    }

    const finalSnap = this._arenaSnapshot();
    finalSnap.lastTurboSummary = `⚡ Zipped ${n} ${gameKey} episodes in ${(dtSec * 1000).toFixed(0)} ms (${this.stats.last_batch_games_per_sec} games/sec)`;
    this.onGameEvent?.(finalSnap);
    this.onMechEvent?.(this.engine.getMechInterp());
    return finalSnap;
  }

  setAutoPlay(enabled) {
    if (this.autoTimer) { clearInterval(this.autoTimer); this.autoTimer = null; }
    if (this.currentMatch) this.currentMatch.autoPlay = Boolean(enabled);
    if (enabled) {
      this.autoTimer = setInterval(() => {
        if (this.activeMode === "zork") void this.stepZork();
        else if (!this.activeMode.startsWith("corpus_") && this.activeMode !== "chat") {
          void this.stepArenaMatch();
        }
      }, 2600);
    }
    const st = this.getState();
    this.onGameEvent?.(st);
    return st;
  }

  _arenaSnapshot(scoreDelta = 0) {
    const m = this.currentMatch;
    const sc = m.scenario;
    const { baseKey, isCoop } = unwrapCoopMode(m.gameKey);
    const twinCmp = this._buildTwinComparison(m.gameKey);
    const awaitingHuman = Boolean(m.awaitingHumanPartner && !m.done && m.turn === 0);
    const humanCands = [sc.partnerPrompt, ...(sc.candidates || []).slice(0, 2)].filter(Boolean);
    return {
      ok: true,
      gameKind: "arena",
      gameKey: m.gameKey,
      baseGameKey: baseKey,
      isCoop,
      coopPartner: this.coopPartner,
      awaitingHumanPartner: awaitingHuman,
      currentPlayer: m.done ? "done" : (m.turn === 0 ? "sam" : "lily"),
      candidates: awaitingHuman ? humanCands : (sc.candidates || []),
      active: true,
      done: m.done,
      autoPlay: Boolean(m.autoPlay),
      moves: m.turn,
      score: Math.round(this.stats.net_points),
      score_delta: scoreDelta,
      board: {
        ...(sc.boardExtra || {}),
        is_coop: isCoop,
        coop_partner: this.coopPartner,
        base_game_key: baseKey,
        awaiting_human_partner: awaitingHuman,
        twin_comparison: twinCmp,
        mode: `${sc.title} · ${this.stats.skill_tier}`,
        roles: `${sc.partnerName} <-> Lily (${this.engine.personaTitle()}) · ${twinCmp.summary}`,
        row1_label: sc.row1[0],
        row1_val: sc.row1[1],
        row2_label: sc.row2[0],
        row2_val: sc.row2[1],
        row3_label: isCoop ? "📊 Twin vs Non-Twin:" : sc.row3[0],
        row3_val: isCoop ? twinCmp.summary : sc.row3[1],
        skill_elo: this.stats.skill_elo,
        skill_tier: this.stats.skill_tier,
        posture: this.bodyPostureDesc,
      },
      transcript: m.transcript,
      historyTranscript: [...(this.arenaHistoryByMode[m.gameKey] || []), ...m.transcript],
      stats: { ...this.stats },
    };
  }

  // =========================================================================
  // In-Browser Zork I & Timed Study Corpora + Train All
  // =========================================================================

  _freshZorkState() {
    const startDesc = ZORK_WORLD["West of House"].desc;
    const startCands = Object.keys(ZORK_WORLD["West of House"].moves);
    return {
      gameKind: "zork",
      gameKey: "zork",
      active: true,
      autoPlay: false,
      autoPlaying: false,
      thinking: false,
      room: "West of House",
      score: 0,
      netScore: 0,
      totalPenalties: 0,
      maxScore: 350,
      moves: 0,
      inventory: [],
      roomObjects: ["small mailbox"],
      visitedRooms: ["West of House"],
      candidates: startCands,
      windowOpen: false,
      board: {
        mode: "🗡 MIT Zork I (In-Browser Z-World)",
        roles: "Zork Dungeon Master <-> Lily",
        row1_label: "📍 Location:",
        row1_val: "West of House",
        row2_label: "🎒 Inventory:",
        row2_val: "(empty)",
        row3_label: "🏆 Zork Score:",
        row3_val: "0 pts · 0 moves",
      },
      entries: [
        {
          turn: 0,
          room: "West of House",
          score: 0,
          netScore: 0,
          moves: 0,
          scoreDelta: 0,
          penaltyDelta: 0,
          zorkText: startDesc,
        },
      ],
      transcript: [
        { speaker: "narrator", name: "Zork DM", text: startDesc, delta: 0 },
      ],
      stats: { ...this.stats },
    };
  }

  async stepZork(hintCmd = "", headless = false) {
    const z = this.zorkState;
    const roomObj = ZORK_WORLD[z.room] || ZORK_WORLD["West of House"];
    const validCmds = Object.keys(roomObj.moves);
    let cmd = String(hintCmd || "").trim().toLowerCase();
    let lilyThought = "";
    let lilySpeech = "";
    if (!headless && !this.engine.isBootstrap && typeof this.engine.generateThoughtAndReply === "function") {
      const zPrompt = `We are playing Zork in ${z.room}: "${roomObj.desc}".${cmd ? ` Hint: "${cmd}".` : ""} Moves: ${validCmds.join(", ")}. Tell me what move we should try next!`;
      const gen = await this.engine.generateThoughtAndReply(
        [{ role: "user", content: zPrompt }],
        { conciseBudget: 12, maxThoughtTokens: 22, maxNewTokens: 28, temperature: 0.38 },
      );
      lilyThought = gen.thought;
      lilySpeech = gen.reply;
    }
    if (!cmd) {
      const cue = lilySpeech ? `${roomObj.desc} ${lilySpeech}` : roomObj.desc;
      const picked = this.engine.scoreCandidateOptions(cue, validCmds, 0.30);
      cmd = picked.bestOption || validCmds[0];
    }
    if (!headless && this.engine.isBootstrap) {
      lilySpeech = `Let's try "${cmd}"!`;
      if (this.engine.cotEnabled) {
        lilyThought = `Room: ${z.room} -> best candidate command from [${validCmds.join(", ")}] is "${cmd}".`;
      }
    } else if (!lilySpeech) {
      lilySpeech = cmd;
    }
    if (lilyThought && !headless) {
      this.onThoughtEvent?.({ active: true, text: lilyThought, durationMs: 4200 });
    }

    const outcome = roomObj.moves[cmd];
    z.moves += 1;
    let delta = -1;
    let dmReply = "You can't go that way.";
    if (outcome) {
      z.room = outcome.room;
      delta = outcome.delta || 0;
      z.score += Math.max(0, delta);
      if (outcome.item && !z.inventory.includes(outcome.item)) z.inventory.push(outcome.item);
      if (outcome.flag) z[outcome.flag] = true;
      dmReply = outcome.out;
    }
    if (delta < 0) z.totalPenalties = (z.totalPenalties || 0) + delta;
    z.netScore = (z.score || 0) + (z.totalPenalties || 0);
    if (!z.visitedRooms.includes(z.room)) z.visitedRooms.push(z.room);
    const nextRoomObj = ZORK_WORLD[z.room] || ZORK_WORLD["West of House"];
    z.candidates = Object.keys(nextRoomObj.moves);

    z.board.row1_val = z.room;
    z.board.row2_val = z.inventory.length ? z.inventory.join(", ") : "(empty)";
    z.board.row3_val = `${z.score} pts · ${z.moves} moves`;
    z.entries.push({
      turn: z.moves,
      room: z.room,
      score: z.score,
      netScore: z.netScore,
      moves: z.moves,
      scoreDelta: delta > 0 ? delta : 0,
      penaltyDelta: delta < 0 ? delta : 0,
      penaltyReason: delta < 0 ? "blocked move" : undefined,
      zorkText: dmReply,
      lilySpeech,
      thought: lilyThought || undefined,
      command: cmd,
      userHint: hintCmd || undefined,
    });
    if (z.entries.length > 50) z.entries.splice(0, z.entries.length - 50);
    z.transcript.push({ speaker: "lily", name: "Lily", text: lilySpeech, thought: lilyThought || undefined, delta });
    z.transcript.push({ speaker: "narrator", name: "Zork DM", text: dmReply, delta: 0 });
    if (z.transcript.length > 36) z.transcript.splice(0, z.transcript.length - 36);

    this.stats.net_points = Number((this.stats.net_points + delta).toFixed(1));
    if (!headless) {
      this.engine.applyRewardWeightUpdate({ reward: delta, actionText: cmd });
      this.onSpeakEvent?.({ text: lilySpeech, speaker: "lily" });
      if (!this.refereeMuted) this.onSpeakEvent?.({ text: dmReply, speaker: "narrator" });
      this.onGameEvent?.(z);
      this.onMechEvent?.(this.engine.getMechInterp());
    }
    return z;
  }

  async turboZipZork(steps = 20) {
    const n = Math.max(1, Math.min(5000, Number(steps || 20)));
    for (let i = 0; i < n; i++) await this.stepZork("", true);
    this.zorkState.lastTurboSummary = `Zipped ${n} Zork moves in browser`;
    this.onGameEvent?.(this.zorkState);
    this.onMechEvent?.(this.engine.getMechInterp());
    return this.zorkState;
  }

  _freshCorpusState(corpusKey) {
    return {
      gameKind: "corpus",
      gameKey: corpusKey,
      active: true,
      training: false,
      includeCode: this.engine.includeCode,
      passagesTrained: 0,
      board: {
        mode: `📚 ${corpusKey} (In-Browser Associative Study)`,
        roles: `Local Study Corpus -> ${this.engine.personaTitle()}`,
        row1_label: "📖 Active Corpus:",
        row1_val: corpusKey,
        row2_label: "📉 Last Sleep NLL:",
        row2_val: "Ready",
        row3_label: "✅ Passages Distilled:",
        row3_val: "0 passages",
      },
      transcript: [
        { speaker: "narrator", name: "Corpus Study", text: `Ready to distill ${corpusKey} directly into browser weights.`, delta: 0 },
      ],
      stats: { ...this.stats },
    };
  }

  async stepCorpusPassage(corpusKey = this.activeMode) {
    if (this.corpusState.gameKey !== corpusKey) this.corpusState = this._freshCorpusState(corpusKey);
    const pool = BUILTIN_CORPORA[corpusKey] || BUILTIN_CORPORA.corpus_blended;
    const passage = pool[this.corpusState.passagesTrained % pool.length];
    const res = await this.engine.forceSleepConsolidate({
      sleep: true,
      evictedText: passage,
      reason: `corpus_${corpusKey}`,
      flushKv: false,
    });
    this.engine.sleeping = false;
    this.corpusState.passagesTrained += 1;
    const ac = res.auto_consolidation || {};
    this.corpusState.board.row2_val = `${ac.sleep_nll_start ?? "—"} -> ${ac.sleep_nll_end ?? "—"} nats/tok`;
    this.corpusState.board.row3_val = `${this.corpusState.passagesTrained} passages`;
    this.corpusState.transcript.push({
      speaker: "narrator",
      name: "Corpus Trace",
      text: `Distilled passage #${this.corpusState.passagesTrained} (${ac.evicted_tokens || 0} tok, NLL ${ac.sleep_nll_start} -> ${ac.sleep_nll_end}): ${passage.slice(0, 96)}…`,
      delta: 2,
    });
    this.onGameEvent?.(this.corpusState);
    this.onMechEvent?.(this.engine.getMechInterp());
    return this.corpusState;
  }

  async trainCorpusForDuration(durationSec = 5, corpusKey = this.activeMode) {
    this.corpusState = this._freshCorpusState(corpusKey);
    this.corpusState.training = true;
    const tEnd = performance.now() + Math.max(1, Math.min(120, Number(durationSec))) * 1000;
    while (this.corpusState.training && performance.now() < tEnd) {
      await this.stepCorpusPassage(corpusKey);
      await new Promise((r) => setTimeout(r, 25));
    }
    this.corpusState.training = false;
    this.onGameEvent?.(this.corpusState);
    return this.corpusState;
  }

  async runTrainAll(episodesPerGame = 40, corpusSec = 3) {
    if (this.trainAll.running) return this.trainAll;
    const stages = [
      "simon_says_body",
      "repeat_first_word",
      "repeat_last_word",
      "repeat_any_word",
      "word_count",
      "preschool_animals",
      "synonyms_antonyms",
      "vocab_puzzle",
      "gt_coordination",
      "gt_stag_hunt",
    ];
    this.trainAll = {
      running: true,
      stopRequested: false,
      stage: "Starting in-browser curriculum…",
      completedStages: 0,
      totalStages: stages.length + 2,
      gamesZipped: 0,
    };
    const prev = this.activeMode;
    try {
      for (let i = 0; i < stages.length; i++) {
        if (this.trainAll.stopRequested) break;
        const gk = stages[i];
        this.trainAll.stage = `[${i + 1}/${this.trainAll.totalStages}] ${gk} (${episodesPerGame} eps)`;
        await this.turboZipArena(episodesPerGame, gk);
        this.trainAll.gamesZipped += episodesPerGame;
        this.trainAll.completedStages = i + 1;
        await new Promise((r) => setTimeout(r, 10));
      }
      if (!this.trainAll.stopRequested && corpusSec > 0) {
        this.trainAll.stage = `[${stages.length + 1}/${this.trainAll.totalStages}] Corpus Distillation (${corpusSec}s)`;
        await this.trainCorpusForDuration(corpusSec, "corpus_blended");
        this.trainAll.completedStages = stages.length + 1;
      }
      if (!this.trainAll.stopRequested) {
        this.trainAll.stage = `[${this.trainAll.totalStages}/${this.trainAll.totalStages}] Sleep Consolidation -> IndexedDB`;
        await this.engine.forceSleepConsolidate({
          sleep: true,
          evictedText: this.exportWorkingContext(),
          reason: "browser_train_all",
          flushKv: this.autoFlushKvOnSleep,
        });
        this.engine.sleeping = false;
        this.trainAll.completedStages = this.trainAll.totalStages;
        this.trainAll.stage = `Complete — ${this.trainAll.gamesZipped} games + ${corpusSec}s corpora consolidated in browser`;
      }
    } finally {
      this.trainAll.running = false;
      this.activeMode = prev;
      this.onGameEvent?.(this.getState());
      this.onMechEvent?.(this.engine.getMechInterp());
    }
    return this.trainAll;
  }
}
