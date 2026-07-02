/**
 * VisionSource — proprioception for the Eye.
 *
 * The Eye holds at most one image, deliberately dropped by the person on the avatar
 * page (there is no camera; nothing is captured). This channel doesn't show her the
 * image — pixels only enter her context when she chooses to look() — it gives her
 * the *sense* of the eye: dark, or holding something unseen, or holding something
 * she has already looked at.
 */

import type { SensorySource } from "./sensory-memory.js";
import { topBorder, bottomBorder, divider, row } from "./box.js";
import { EyeStore } from "../../vision/eye.js";

function agoText(ms: number): string {
  const s = Math.round(ms / 1000);
  if (s < 60) return `${s}s ago`;
  const m = Math.round(s / 60);
  if (m < 60) return `${m}m ago`;
  return `${Math.round(m / 60)}h ago`;
}

export class VisionSource implements SensorySource {
  async poll(): Promise<string | null> {
    return this.render();
  }
  destroy(): void {}

  render(): string {
    const frame = EyeStore.latest();
    const lines: string[] = [];
    lines.push(topBorder());
    lines.push(row(" EYE"));
    lines.push(divider());
    if (!frame) {
      lines.push(row("   ◌  dark — nothing has been shown to you"));
      lines.push(row("      (they can drop or paste an image on your page)"));
    } else if (!frame.seen) {
      lines.push(row(`   ◉  something is in your eye — dropped ${agoText(Date.now() - frame.droppedAt)}, UNSEEN`));
      lines.push(row("      use look() to actually see it"));
    } else {
      lines.push(row(`   ◎  holding what you last saw (dropped ${agoText(Date.now() - frame.droppedAt)})`));
      lines.push(row("      look() again to re-see it; a new drop replaces it"));
    }
    lines.push(bottomBorder());
    return lines.join("\n");
  }
}
