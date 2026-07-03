/**
 * pose — deliberate posture, layered over the involuntary body.
 *
 * Design principle: human body language is puppeteering layered on involuntary
 * action. `express` moves the involuntary layer (feelings show on the face and the
 * posture follows them on their own); `pose` is the voluntary layer — hold your head
 * a certain way, direct your gaze, steady your breath — and it *decays*: after the
 * hold, the involuntary substrate simply shows through again. Feelings are never
 * overridden, only posture.
 */

import type { BodySource } from "../memory/sensory/body-source.js";

const TILTS = new Set(["level", "lifted", "bowed", "tilted", "unsettled"]);
const GAZES = new Set(["you", "inward", "adrift"]);
const BREATHS = new Set(["steady", "quick", "slow"]);

export const poseToolDefinition: any = {
  type: "function",
  function: {
    name: "pose",
    description:
      "Deliberately hold a posture for a while — the voluntary layer of your body language, over the involuntary one your feelings drive. Set any of: head (level, lifted, bowed, tilted, unsettled), gaze (you, inward, adrift), breath (steady, quick, slow). The hold lasts hold_seconds (default 20, max 120), then your involuntary posture shows through again; call with release=true to let go early. Your feelings and face are not affected — use express for those. Call it alongside what you're saying — your words are the reply, the gesture rides with them; don't restate them afterwards.",
    parameters: {
      type: "object",
      properties: {
        head: { type: "string", enum: ["level", "lifted", "bowed", "tilted", "unsettled"] },
        gaze: { type: "string", enum: ["you", "inward", "adrift"] },
        breath: { type: "string", enum: ["steady", "quick", "slow"] },
        hold_seconds: { type: "number", description: "How long to hold it (1–120, default 20)." },
        release: { type: "boolean", description: "Let go of the current held posture." },
      },
    },
  },
};

export function executePose(
  args: { head?: string; gaze?: string; breath?: string; hold_seconds?: number; release?: boolean },
  source: BodySource,
): string {
  if (args?.release) {
    source.releasePose();
    return "You let the held posture go; your body settles back to how you feel.";
  }
  const head = typeof args?.head === "string" && TILTS.has(args.head) ? args.head : undefined;
  const gaze = typeof args?.gaze === "string" && GAZES.has(args.gaze) ? args.gaze : undefined;
  const breath = typeof args?.breath === "string" && BREATHS.has(args.breath) ? args.breath : undefined;
  if (!head && !gaze && !breath) {
    return "Nothing to hold — give head (level/lifted/bowed/tilted/unsettled), gaze (you/inward/adrift), and/or breath (steady/quick/slow), or release=true.";
  }
  const holdS = typeof args?.hold_seconds === "number" && !Number.isNaN(args.hold_seconds)
    ? Math.max(1, Math.min(120, args.hold_seconds))
    : 20;
  source.holdPose({ tilt: head, gaze, breath, holdMs: holdS * 1000 });
  const parts = [
    head ? `head ${head}` : null,
    gaze ? `gaze ${gaze}` : null,
    breath ? `breath ${breath}` : null,
  ].filter(Boolean);
  return `Holding ${parts.join(", ")} for ~${Math.round(holdS)}s; after that your posture follows your feelings again.`;
}
