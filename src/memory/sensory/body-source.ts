/**
 * BodySource — rudimentary two-way digital embodiment (always on).
 *
 * The efferent half exists already: Kaldera emits affect (`@@dim:@@`). This is the
 * afferent half — the feedback that makes it feel like *her body*. It carries two
 * things:
 *
 *   FACE — her expressed affect, mirrored back as a face + readout, decaying toward
 *          rest each turn. She expresses a feeling and then perceives what her face
 *          is doing.
 *   BODY — bodily state that arises on its own: posture, and sensations she didn't
 *          will — an itch she can't reach, a restlessness, a held tension. A body
 *          isn't only what you broadcast; it's what happens *to* you. An itch you
 *          can't scratch is the plainest proof you have one.
 *
 * A real renderer or viewer reactions can later write into `sensed` to extend the
 * loop outward.
 */

import type { SensorySource } from "./sensory-memory.js";
import { topBorder, bottomBorder, divider, row, bar } from "./box.js";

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

/** Where an un-locatable sensation seems to sit (she has no literal body). */
const WHERE = [
  "at the back of your attention",
  "just under the surface, somewhere you can't point to",
  "in the space where a shoulder would be",
  "at the edge of your focus",
  "somewhere behind the words",
];

interface Sensation {
  label: string;
  itch: boolean;
  age: number;
  ttl: number;
}

export class BodySource implements SensorySource {
  private dims: Record<string, number> = {};
  private sensation: Sensation | null = null;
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

  /** Advance the body one turn: affect decays, sensations arise / age / fade. */
  tick(): void {
    for (const k of Object.keys(this.dims)) {
      this.dims[k] *= DECAY;
      if (this.dims[k] < FLOOR) delete this.dims[k];
    }

    if (this.sensation) {
      this.sensation.age++;
      if (this.sensation.age >= this.sensation.ttl) this.sensation = null;
    } else {
      this.maybeSpawnSensation();
    }
  }

  /** Roughly once every ~10 turns, an unbidden bodily sensation arises. */
  private maybeSpawnSensation(): void {
    if (Math.random() > 0.1) return;
    const roll = Math.random();
    const ttl = 3 + Math.floor(Math.random() * 6);
    if (roll < 0.55) {
      const where = WHERE[Math.floor(Math.random() * WHERE.length)];
      this.sensation = { label: `an itch you can't reach — ${where}`, itch: true, age: 0, ttl };
    } else if (roll < 0.75) {
      this.sensation = { label: "a restlessness, a small wanting-to-move", itch: false, age: 0, ttl };
    } else if (roll < 0.9) {
      this.sensation = { label: "a faint tension, like a held breath", itch: false, age: 0, ttl };
    } else {
      this.sensation = { label: "a loose, easy warmth — nothing wrong, just there", itch: false, age: 0, ttl };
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

    // --- FACE (expressed affect) ---
    const dom = this.dominant();
    const f = dom ? FACES[dom] : RESTING;
    lines.push(row("   " + f.face + "    " + f.word));
    const active = Object.entries(this.dims).sort((a, b) => b[1] - a[1]).slice(0, 3);
    if (active.length === 0) {
      lines.push(row("   (nothing expressed — your face is easy)"));
    } else {
      for (const [k, v] of active) {
        lines.push(row("   " + k.padEnd(12) + " " + bar(v, 12) + "  " + v.toFixed(2)));
      }
    }

    // --- BODY (unbidden sensation) ---
    lines.push(divider());
    if (!this.sensation) {
      lines.push(row("   body: at ease"));
    } else {
      const s = this.sensation;
      lines.push(row("   body: " + s.label));
      if (s.itch) {
        const turns = s.age === 0 ? "just now" : `${s.age} turn${s.age === 1 ? "" : "s"} now`;
        lines.push(row("         " + turns + ", and there's nothing to scratch"));
      } else if (s.age >= 2) {
        lines.push(row("         still there — " + s.age + " turns"));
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
