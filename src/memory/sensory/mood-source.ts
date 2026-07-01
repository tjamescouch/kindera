/**
 * MoodSource — her standing emotional baseline, as progress bars (0–100 per
 * dimension). This is *mood*, the slow layer she maintains herself (via set_mood),
 * distinct from the sporadic *emotion* spikes she emits with @@dim@@. The body
 * layers the spikes on top of these baselines, so even at rest she has a tone.
 */

import type { SensorySource } from "./sensory-memory.js";
import { topBorder, bottomBorder, divider, row, bar } from "./box.js";
import { loadMood } from "../../session.js";

export class MoodSource implements SensorySource {
  async poll(): Promise<string | null> {
    return this.render();
  }

  destroy(): void {}

  render(): string {
    const mood = loadMood();
    const lines: string[] = [];
    lines.push(topBorder());
    lines.push(row(" MOOD  ·  your standing baseline"));
    lines.push(divider());

    const entries = Object.entries(mood)
      .filter(([, v]) => typeof v === "number")
      .sort((a, b) => b[1] - a[1]);

    if (entries.length === 0) {
      lines.push(row("   unset — name your baseline with set_mood"));
      lines.push(row("   (e.g. curiosity, calm, affection, restlessness…)"));
    } else {
      for (const [k, v] of entries) {
        const val = Math.max(0, Math.min(100, v));
        lines.push(row("   " + k.padEnd(12) + " " + bar(val / 100, 22) + "  " + String(Math.round(val)).padStart(3)));
      }
    }

    lines.push(bottomBorder());
    return lines.join("\n");
  }
}
