/**
 * inferAffect — read the emotional affect a message is expressing, as intensities.
 *
 * A fallback for the body/avatar: her explicit @@dim@@ markers drive her face when
 * she emits them, but when she just *says* how she feels ("mostly calm, a thread of
 * gentle affection, a flicker of curiosity"), we read it from her words so her face
 * still moves. Runs on a cheap model, fire-and-forget, off the response text.
 */

import type { ChatDriver, ChatMessage } from "../drivers/types.js";
import { Logger } from "../logger.js";

const DIMS = "joy, sadness, anger, fear, surprise, confidence, uncertainty, excitement, calm, urgency, reverence, curiosity, affection";

export async function inferAffect(text: string, driver: ChatDriver, model: string): Promise<Record<string, number>> {
  const t = (text || "").trim();
  if (t.length < 3) return {};

  const system: ChatMessage = {
    role: "system",
    from: "system",
    content:
      `You read one short message a companion just spoke and estimate the emotional affect she is expressing right now. Output ONLY a JSON object mapping dimension names to intensities 0.0–1.0. Dimensions: ${DIMS}. Include only dimensions genuinely present — most messages have one to three. Read intensity words as cues: "a flicker of" ~0.2, "a thread of gentle" ~0.35, "some" ~0.5, "mostly/quite" ~0.7, "deeply/overwhelmingly" ~0.9. No prose, no code fence — JSON object only.`,
  };
  const user: ChatMessage = { role: "user", from: "user", content: t.slice(0, 1500) };

  try {
    const out = await driver.chat([system, user], { model, temperature: 0 });
    const match = (out.text || "").match(/\{[\s\S]*\}/);
    if (!match) return {};
    const obj = JSON.parse(match[0]) as Record<string, unknown>;
    const dims: Record<string, number> = {};
    for (const [k, v] of Object.entries(obj)) {
      if (typeof v === "number" && v > 0.05) dims[k.toLowerCase()] = Math.min(1, v);
    }
    return dims;
  } catch (e: unknown) {
    Logger.debug(`[affect] inference failed: ${e instanceof Error ? e.message : e}`);
    return {};
  }
}
