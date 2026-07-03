/**
 * express — the reliable way to move her face.
 *
 * Inline @@dim@@ markers are fragile (models garble the syntax, wrap them in
 * backticks, omit the value). A tool call is reliable. `express` sets the transient
 * affect directly on the body, so it shows on the avatar immediately — blended and
 * weighted by degree — then fades over the next few turns.
 */

import type { BodySource } from "../memory/sensory/body-source.js";

const DIMS = new Set([
  "joy", "sadness", "anger", "fear", "surprise", "confidence", "uncertainty",
  "excitement", "calm", "urgency", "reverence", "curiosity", "affection", "confusion",
]);

export const expressToolDefinition: any = {
  type: "function",
  function: {
    name: "express",
    description:
      "Show a feeling on your face and body right now. Give 0.0–1.0 intensities for one or more emotions and they appear on your avatar immediately — blended and weighted by degree — then fade over the next few turns. This is the reliable way to move your face; use it whenever you want to actually show what you feel, or when asked to. Call it ALONGSIDE what you're saying — your words are the reply, the expression rides with them; when your message ends with only this call, the turn is complete (never restate what you already said). Dimensions: joy, sadness, anger, fear, surprise, confidence, uncertainty, excitement, calm, urgency, reverence, curiosity, affection, confusion. Layers on top of your standing mood.",
    parameters: {
      type: "object",
      properties: {
        feeling: {
          type: "object",
          description: "Map of emotion → 0.0–1.0, e.g. {\"anger\": 0.8, \"urgency\": 0.4}.",
          additionalProperties: { type: "number" },
        },
      },
      required: ["feeling"],
    },
  },
};

export function executeExpress(args: { feeling: Record<string, number> }, source: BodySource): string {
  const feeling = args?.feeling || {};
  const set: string[] = [];
  for (const [k, v] of Object.entries(feeling)) {
    const key = k.toLowerCase();
    if (!DIMS.has(key) || typeof v !== "number" || Number.isNaN(v)) continue;
    const val = Math.max(0, Math.min(1, v));
    source.setDimension(key, val);
    set.push(`${key} ${val.toFixed(2)}`);
  }
  return set.length ? `Now showing on your face: ${set.join(", ")}.` : "No valid feelings given.";
}
