/**
 * Shared Premotor Gesture Pathway (`src/games/motor-pathway.ts`).
 *
 * Couples live dialogue turns, `🫡 Simon Says Body` proprioceptive prompts, and `:8421`
 * early+mid+late layer neural `motor0.Wm` readouts directly into Kindera's 3D VRM skeleton (`bodyStream`).
 */

export type VoluntaryGestureKey =
  | "hold_still"
  | "raise_right_hand"
  | "raise_left_hand"
  | "raise_both_arms"
  | "wave_right_hand"
  | "hands_down"
  | "nod_yes"
  | "shake_no"
  | "bow_head"
  | "tilt_head_left"
  | "tilt_head_right"
  | "smile_happy"
  | "look_surprised"
  | "close_eyes";

export const GESTURE_POSTURE_LABELS: Record<VoluntaryGestureKey, string> = {
  hold_still: "holding steady",
  raise_right_hand: "right hand raised high",
  raise_left_hand: "left hand raised high",
  raise_both_arms: "both arms raised high",
  wave_right_hand: "waving right hand",
  hands_down: "hands relaxed at sides",
  nod_yes: "nodding yes",
  shake_no: "shaking head no",
  bow_head: "bowing gracefully",
  tilt_head_left: "head tilted left",
  tilt_head_right: "head tilted right",
  smile_happy: "smiling warmly",
  look_surprised: "eyes wide in surprise",
  close_eyes: "eyes gently closed",
};

export function inferGestureFromText(rawText: string): VoluntaryGestureKey | null {
  const s = String(rawText || "").trim();
  if (!s) return null;
  if (/\b(did\s+not\s+say|don'?t\s+move|do\s+not\s+move|stay\s+still|hold\s+still|freeze)\b/i.test(s)) {
    return "hold_still";
  }
  if (/\b(both\s+(?:arms|hands)|arms\s+high|hands\s+up\s+high|hooray|celebrate)\b/i.test(s)) return "raise_both_arms";
  if (/\b(wave|waving|hello|hi\s+there|goodbye|bye)\b/i.test(s)) return "wave_right_hand";
  if (/\b(right\s+(?:hand|arm))\b/i.test(s)) return "raise_right_hand";
  if (/\b(left\s+(?:hand|arm))\b/i.test(s)) return "raise_left_hand";
  if (/\b(hands\s+down|arms\s+down|at\s+(?:my|your)\s+sides|lower\s+(?:your|my)\s+(?:hands|arms))\b/i.test(s)) return "hands_down";
  if (/\b(nod|nodding|nodded)\b/i.test(s)) return "nod_yes";
  if (/\b(shake\s+(?:my|your\s+)?head|shaking\s+head|shook\s+(?:my|her)\s+head)\b/i.test(s)) return "shake_no";
  if (/\b(bow|bowed|bowing|curtsy)\b/i.test(s)) return "bow_head";
  if (/\b(tilt[a-z\s]*left)\b/i.test(s)) return "tilt_head_left";
  if (/\b(tilt[a-z\s]*right|tilt\s+(?:your|my)\s+head)\b/i.test(s)) return "tilt_head_right";
  if (/\b(close\s+(?:my|your\s+)?eyes|eyes\s+closed)\b/i.test(s)) return "close_eyes";
  if (/\b(surprise|surprised|whoa|gasp|amazed)\b/i.test(s)) return "look_surprised";
  if (/\b(smile|smiling|grin|beaming)\b/i.test(s)) return "smile_happy";
  return null;
}

export interface MotorStepResult {
  gesture: VoluntaryGestureKey;
  prob: number;
  layers?: number[];
  posture: string;
}

function serverBaseV1(): string {
  return (process.env.KINDERA_BIGBABYTALK_URL || "http://127.0.0.1:8421/v1").replace(/\/+$/, "");
}

export async function queryOrTrainBackendMotor(opts: {
  cueText: string;
  targetGesture?: VoluntaryGestureKey | null;
  reward?: number;
}): Promise<MotorStepResult | null> {
  if (process.env.KINDERA_MUTE === "1") return null;
  try {
    const resp = await fetch(`${serverBaseV1()}/motor/step`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        cue_text: opts.cueText,
        target_gesture: opts.targetGesture || "",
        reward: opts.reward ?? 2.5,
      }),
      signal: AbortSignal.timeout(2200),
    });
    if (!resp.ok) return null;
    const d = (await resp.json()) as {
      ok?: boolean;
      motor_readout?: { gesture?: VoluntaryGestureKey; prob?: number; layers?: number[] };
    };
    const mr = d?.motor_readout;
    if (!mr || !mr.gesture) return null;
    return {
      gesture: mr.gesture,
      prob: Number(mr.prob ?? 0),
      layers: mr.layers,
      posture: GESTURE_POSTURE_LABELS[mr.gesture] || mr.gesture.replace(/_/g, " "),
    };
  } catch {
    return null;
  }
}
