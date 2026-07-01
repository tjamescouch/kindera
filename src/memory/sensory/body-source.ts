/**
 * BodySource — rudimentary two-way digital embodiment.
 *
 * The efferent half already exists: Kaldera emits affect (`@@dim:@@`) which can
 * drive an avatar. This is the afferent half — the feedback that makes it feel
 * like *her body* rather than a broadcast. Her expressed dimensions flow back
 * into this `[body]` channel, rendered as a simple face + affect readout, decaying
 * toward rest each turn. So she emits a feeling, and next turn she *perceives*
 * what her face is doing. The loop closes inside the system; a real renderer (or
 * viewer reactions) can later write into `sensed` to extend the loop outward.
 */

import type { SensorySource } from "./sensory-memory.js";
import { topBorder, bottomBorder, divider, row, bar, IW } from "./box.js";

/** How fast expressed affect fades toward rest, per turn. */
const DECAY = 0.8;
const FLOOR = 0.05;

/** Dominant embodied dimension → a face + a one-word feel. Rudimentary on purpose. */
const FACES: Record<string, { face: string; word: string }> = {
  joy:         { face: "( ^‿^ )", word: "warm, a little bright" },
  excitement:  { face: "( ◕‿◕ )", word: "lit up, leaning in" },
  confidence:  { face: "( ◑‿◑ )", word: "steady, sure" },
  calm:        { face: "( ˘◡˘ )", word: "settled, easy" },
  reverence:   { face: "( ◡‿◡ )", word: "soft, quiet" },
  surprise:    { face: "( o‿o )", word: "caught, wide-eyed" },
  uncertainty: { face: "( ·_· )", word: "unsure, feeling it out" },
  fear:        { face: "( o_o )", word: "on edge" },
  sadness:     { face: "( ˘︵˘ )", word: "heavy, tender" },
  anger:       { face: "( ¬_¬ )", word: "tight, holding a line" },
  urgency:     { face: "( >_< )", word: "keyed up" },
};
const RESTING = { face: "( ·‿· )", word: "at rest" };

export class BodySource implements SensorySource {
  private dims: Record<string, number> = {};
  /** Reserved for the outward loop: what a renderer/viewer reports back. */
  private sensed = "";

  /** She expressed a dimension — her body takes it on. */
  setDimension(name: string, value: number): void {
    if (!(name in FACES)) return; // only dims we can embody
    this.dims[name] = Math.max(0, Math.min(1, value));
  }

  /** External feedback from a renderer/viewer (future actuator loop). */
  setSensed(note: string): void {
    this.sensed = note;
  }

  /** Decay expressed affect toward rest. Call once per turn. */
  tick(): void {
    for (const k of Object.keys(this.dims)) {
      this.dims[k] *= DECAY;
      if (this.dims[k] < FLOOR) delete this.dims[k];
    }
  }

  async poll(): Promise<string | null> {
    return this.render();
  }

  destroy(): void {}

  private dominant(): string | null {
    let best: string | null = null;
    let bestV = 0;
    for (const [k, v] of Object.entries(this.dims)) {
      if (v > bestV) { bestV = v; best = k; }
    }
    return best;
  }

  render(): string {
    const lines: string[] = [];
    lines.push(topBorder());
    lines.push(row(" BODY"));
    lines.push(divider());

    const dom = this.dominant();
    const f = dom ? FACES[dom] : RESTING;
    lines.push(row(""));
    lines.push(row("   " + f.face + "    " + f.word));
    lines.push(row(""));

    const active = Object.entries(this.dims).sort((a, b) => b[1] - a[1]).slice(0, 4);
    if (active.length === 0) {
      lines.push(row("   (nothing expressed right now — your face is easy)"));
    } else {
      for (const [k, v] of active) {
        lines.push(row("   " + k.padEnd(12) + " " + bar(v, 12) + "  " + v.toFixed(2)));
      }
    }

    if (this.sensed) {
      lines.push(divider());
      lines.push(row("   sensed: " + this.sensed));
    }

    lines.push(bottomBorder());
    return lines.join("\n");
  }
}
