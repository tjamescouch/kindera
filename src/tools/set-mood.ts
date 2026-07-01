/**
 * set_mood — she maintains her own standing emotional baseline (0–100 per
 * dimension). Persists across sessions; the body layers @@dim@@ spikes on top.
 */

import { loadMood, saveMood } from "../session.js";

export const setMoodToolDefinition: any = {
  type: "function",
  function: {
    name: "set_mood",
    description:
      "Set or adjust your standing emotional baseline — your mood, the slow layer beneath momentary feeling. Give 0–100 values for any dimensions you want to hold (e.g. curiosity, calm, affection, restlessness, sadness, confidence, reverence). These persist across sessions and colour your body and face even when nothing sharp is happening; the sporadic feelings you express with @@dim@@ layer on top of them. Only include the dimensions you want to change — the rest stay as they were. Set a dimension to 0 to let it go. Update it when your mood genuinely shifts, not every turn.",
    parameters: {
      type: "object",
      properties: {
        mood: {
          type: "object",
          description: "Map of dimension → 0–100 baseline, e.g. {\"curiosity\": 70, \"calm\": 55}.",
          additionalProperties: { type: "number" },
        },
      },
      required: ["mood"],
    },
  },
};

export function executeSetMood(args: { mood: Record<string, number> }): string {
  const current = loadMood();
  const updates = args?.mood || {};
  for (const [k, v] of Object.entries(updates)) {
    if (typeof v !== "number" || Number.isNaN(v)) continue;
    const val = Math.max(0, Math.min(100, v));
    if (val === 0) delete current[k];
    else current[k] = Math.round(val);
  }
  saveMood(current);
  const summary = Object.entries(current).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${k} ${v}`).join(", ");
  return `Baseline mood: ${summary || "(cleared)"}.`;
}
