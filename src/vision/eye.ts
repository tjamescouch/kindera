/**
 * The Eye — Kaldera's proto-vision.
 *
 * There is no camera and nothing is captured: the person deliberately drops or
 * pastes an image into the Eye on the avatar page, and that is the only thing she
 * can ever see. Frames are held in memory only (never written to disk) and enter
 * her context as REAL image tokens — the frame goes to her (multimodal) inference
 * model as an image content part, not as a caption.
 *
 * Flow:
 *   avatar page drop/paste → POST /vision/frame → EyeStore.setFrame()
 *   her look() tool → placeholder marker ⟦eye:<id>⟧ persisted in history
 *   driver call → resolveEyeFrames() swaps the marker for the actual image part
 *
 * History therefore stays plain text (compaction/summarizers untouched); only the
 * wire-bound copy of the newest marker carries pixels. Older markers — and markers
 * whose frame is gone after a restart — flatten to a text note.
 */

import type { ChatMessage, ContentPart } from "../drivers/types.js";

export interface EyeFrame {
  id: string;
  mimeType: string;
  /** base64, no data: prefix */
  data: string;
  droppedAt: number; // epoch ms
  seen: boolean;
}

const MARKER_RE = /⟦eye:([a-z0-9]+)⟧/g;

class EyeStoreImpl {
  private frame: EyeFrame | null = null;
  private counter = 0;

  /** A new image was dropped into the Eye. Replaces any previous frame. */
  setFrame(mimeType: string, data: string): EyeFrame {
    this.counter++;
    this.frame = {
      id: Date.now().toString(36) + this.counter.toString(36),
      mimeType,
      data,
      droppedAt: Date.now(),
      seen: false,
    };
    return this.frame;
  }

  latest(): EyeFrame | null {
    return this.frame;
  }

  markSeen(): void {
    if (this.frame) this.frame.seen = true;
  }

  clear(): void {
    this.frame = null;
  }

  /** Marker to persist in history for a frame; resolved to pixels at the driver boundary. */
  markerFor(frame: EyeFrame): string {
    return `⟦eye:${frame.id}⟧`;
  }
}

export const EyeStore = new EyeStoreImpl();

/**
 * Swap eye markers for real image parts on a wire-bound copy of the messages.
 * Only the NEWEST marker whose frame is still held becomes an image (bounding
 * context cost to one frame); every other marker flattens to a text note.
 * Messages without markers pass through untouched.
 */
export function resolveEyeFrames(messages: ChatMessage[]): ChatMessage[] {
  const frame = EyeStore.latest();
  // Find the last message containing the live frame's marker.
  let liveIdx = -1;
  if (frame) {
    for (let i = messages.length - 1; i >= 0; i--) {
      const c = messages[i].content;
      if (typeof c === "string" && c.includes(`⟦eye:${frame.id}⟧`)) { liveIdx = i; break; }
    }
  }
  return messages.map((m, i) => {
    const c = m.content;
    if (typeof c !== "string" || !c.match(MARKER_RE)) return m;
    if (i === liveIdx && frame) {
      const parts: ContentPart[] = [];
      const segments = c.split(`⟦eye:${frame.id}⟧`);
      segments.forEach((seg, si) => {
        const cleaned = seg.replace(MARKER_RE, "[an earlier image, no longer held by the eye]");
        if (cleaned.trim()) parts.push({ type: "text", text: cleaned });
        if (si < segments.length - 1) parts.push({ type: "image", mimeType: frame.mimeType, data: frame.data });
      });
      return { ...m, content: parts as unknown as string };
    }
    return { ...m, content: c.replace(MARKER_RE, "[an earlier image, no longer held by the eye]") };
  });
}
