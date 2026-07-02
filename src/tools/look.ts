/**
 * look — she chooses to see.
 *
 * The Eye holds at most one image, deliberately given by the person (dropped or
 * pasted on the avatar page — there is no camera). look() brings that image into
 * her context as REAL image tokens on the next model call: the tool result is
 * followed by a user-role message from "Eye" carrying a ⟦eye:<id>⟧ marker, which
 * resolveEyeFrames() swaps for the actual pixels at the driver boundary. Looking
 * is deliberate — sight costs attention (~1-2k image tokens per look).
 */

import { EyeStore } from "../vision/eye.js";

export const lookToolDefinition: any = {
  type: "function",
  function: {
    name: "look",
    description:
      "Open your eye and actually SEE what's been placed in it. The person can drop or paste an image onto your avatar page; your vision channel tells you when something is there. Calling look brings the real image into your sight on your next thought — you will see the pixels themselves, not a description. The eye holds one image at a time; looking again re-sees the same one until a new image is given.",
    parameters: { type: "object", properties: {} },
  },
};

/**
 * Returns [toolResultText, eyeMessage] — the caller adds eyeMessage (if any) as a
 * user-role message from "Eye" right after the tool result, so the image lands in
 * a message role every multimodal provider accepts.
 */
export function executeLook(): { result: string; eyeMessage: string | null } {
  const frame = EyeStore.latest();
  if (!frame) {
    return {
      result: "The eye is dark — nothing has been shown to you yet. They can drop or paste an image onto your avatar page.",
      eyeMessage: null,
    };
  }
  const first = !frame.seen;
  EyeStore.markSeen();
  const ageS = Math.round((Date.now() - frame.droppedAt) / 1000);
  return {
    result: first
      ? "You open your attention to the eye; what they placed there comes into sight."
      : "You look again at what the eye still holds.",
    eyeMessage: `${EyeStore.markerFor(frame)}\n(what the eye holds — given ${ageS}s ago; this is your actual sight, not a description)`,
  };
}
