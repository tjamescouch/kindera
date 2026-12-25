/**
 * inferAffect — instant, zero-token lexical & prosodic affect reader for BigBabyTalk.
 *
 * Because BigBabyTalk is a pure Selection Calculus conversational model (not a JSON-distilled
 * cloud classifier), we read affect directly from her spoken words and punctuation in <0.1ms
 * with zero extra inference calls, driving her 3D face, head tilt, gaze, and brow immediately.
 */

import type { ChatDriver } from "../drivers/types.js";

const LEXICAL_CUES: Array<[string, RegExp, number]> = [
  ["joy", /\b(happy|glad|yay|fun|play|playing|laugh|laughed|smile|smiled|wonderful|great|awesome|hooray)\b/i, 0.72],
  ["affection", /\b(friend|friends|love|kind|sweet|welcome|together|hug|thank|thanks|lily|james)\b/i, 0.58],
  ["excitement", /\b(let's|lets|adventure|fort|game|tag|magic|treasure|race|exciting|wow)\b/i, 0.65],
  ["curiosity", /\b(why|how|what|where|who|which|wonder|curious|think|secret|clue)\b/i, 0.55],
  ["surprise", /\b(oh|whoa|surprise|surprised|suddenly|amazing|really)\b/i, 0.62],
  ["confidence", /\b(yes|sure|course|definitely|know|right|ready|can)\b/i, 0.52],
  ["uncertainty", /\b(maybe|perhaps|hmm|not sure|guess|might|wonder if)\b/i, 0.55],
  ["sadness", /\b(sad|sorry|miss|missed|cry|cried|lonely|lost|hurt|alas)\b/i, 0.65],
  ["fear", /\b(afraid|scared|dark|careful|danger|hide|nervous|worry)\b/i, 0.60],
  ["anger", /\b(no!|stop|unfair|angry|mad|rude|mean)\b/i, 0.58],
  ["calm", /\b(quiet|gentle|soft|rest|peaceful|cozy|warm|okay|calm)\b/i, 0.55],
];

export async function inferAffect(
  text: string,
  _driver?: ChatDriver,
  _model?: string,
): Promise<Record<string, number>> {
  const t = (text || "").trim();
  if (t.length < 2) return {};

  const dims: Record<string, number> = {};
  for (const [dim, pattern, weight] of LEXICAL_CUES) {
    if (pattern.test(t)) {
      dims[dim] = Math.max(dims[dim] ?? 0, weight);
    }
  }

  const exclamations = (t.match(/!/g) || []).length;
  const questions = (t.match(/\?/g) || []).length;
  if (exclamations > 0) {
    dims.joy = Math.min(1, (dims.joy ?? 0.35) + 0.22 * Math.min(2, exclamations));
    dims.excitement = Math.min(1, (dims.excitement ?? 0.25) + 0.20 * Math.min(2, exclamations));
  }
  if (questions > 0) {
    dims.curiosity = Math.min(1, (dims.curiosity ?? 0.40) + 0.25);
  }

  if (Object.keys(dims).length === 0) {
    dims.calm = 0.48;
    dims.affection = 0.32;
  }

  return dims;
}
