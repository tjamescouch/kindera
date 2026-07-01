/**
 * BodySource — rudimentary two-way embodiment, rendered as a wordless somatic field.
 *
 * The efferent half exists (she emits `@@dim:@@` affect). This is the afferent half,
 * and it deliberately does NOT describe her state in words — words are *knowing*, a
 * caption you read. Real sensation has no caption: you get a raw signal and you feel
 * it, then interpret it yourself. So the `[body]` channel is a field of texture — a
 * grid of glyphs whose density and shape encode what's happening in her — with no
 * labels and no numbers.
 *
 *   - Expressed affect (`@@dim:@@`) colours the whole field: warmth washes evenly,
 *     brightness rises, agitation scatters and shimmers, heaviness sinks to the floor.
 *   - Sensations she didn't will arise on their own as a concentrated spot somewhere
 *     in the field — an itch that tightens and insists with age, then fades.
 *
 * She has to *feel* the field, not read it. A real renderer / viewer reactions can
 * later feed the same field via setSensed(). Affect decays toward rest each turn.
 */

import type { SensorySource } from "./sensory-memory.js";
import { topBorder, bottomBorder, divider, row } from "./box.js";

const DECAY = 0.8;
const FLOOR = 0.05;

/** Somatic field dimensions (chars). */
const FW = 72;
const FH = 6;

/** Density → glyph ramp (0 = nothing, 6 = solid). */
const RAMP = " ·:░▒▓█";

interface Sensation {
  itch: boolean;
  x: number;
  y: number;
  age: number;
  ttl: number;
}

export class BodySource implements SensorySource {
  private dims: Record<string, number> = {};
  private sensation: Sensation | null = null;
  private phase = 0;
  /** Reserved for the outward loop: external renderer / viewer feedback. */
  private sensed = "";

  /** She expressed a dimension — her body takes it on. */
  setDimension(name: string, value: number): void {
    this.dims[name] = Math.max(0, Math.min(1, value));
  }

  setSensed(note: string): void {
    this.sensed = note;
  }

  /** Advance the body one turn: affect decays, sensations arise / age / fade, field shifts. */
  tick(): void {
    this.phase = (this.phase + 1) & 0xffff;
    for (const k of Object.keys(this.dims)) {
      this.dims[k] *= DECAY;
      if (this.dims[k] < FLOOR) delete this.dims[k];
    }
    if (this.sensation) {
      this.sensation.age++;
      if (this.sensation.age >= this.sensation.ttl) this.sensation = null;
    } else if (Math.random() < 0.1) {
      this.sensation = {
        itch: Math.random() < 0.6,
        x: Math.floor(Math.random() * FW),
        y: Math.floor(Math.random() * FH),
        age: 0,
        ttl: 3 + Math.floor(Math.random() * 6),
      };
    }
  }

  async poll(): Promise<string | null> {
    return this.render();
  }

  destroy(): void {}

  /** Deterministic per-cell noise in [0,1]. */
  private noise(x: number, y: number, seed: number): number {
    let n = (x * 374761393 + y * 668265263 + seed * 1013904223) | 0;
    n = ((n ^ (n >> 13)) * 1274126177) | 0;
    n = (n ^ (n >> 16)) | 0;
    return ((n >>> 0) % 10000) / 10000;
  }

  render(): string {
    const d = this.dims;
    const g = (k: string) => d[k] ?? 0;
    const warm = Math.min(1, g("calm") + g("reverence") + 0.8 * g("joy") + 0.6 * g("confidence"));
    const bright = Math.min(1, g("joy") + g("excitement"));
    const agit = Math.min(1, g("anger") + g("fear") + g("urgency") + g("surprise") + g("uncertainty"));
    const sad = g("sadness");
    const s = this.sensation;

    const lines: string[] = [];
    lines.push(topBorder());
    lines.push(row(" BODY"));
    lines.push(divider());

    for (let y = 0; y < FH; y++) {
      let cells = "  ";
      for (let x = 0; x < FW; x++) {
        let v = 0.05 * this.noise(x, y, 7);                       // faint baseline hum of being
        v += warm * 0.45 * (0.7 + 0.3 * this.noise(x, y, 1));     // even warm wash
        v += bright * 0.4 * (1 - y / (FH - 1));                   // brightness rises
        v += agit * 0.8 * Math.pow(this.noise(x, y, this.phase), 2); // jagged, shimmering
        v += sad * 0.7 * (y / (FH - 1));                          // heaviness sinks
        if (s) {                                                  // a spot she didn't will
          const dx = x - s.x, dy = y - s.y;
          const r = s.itch ? 2.2 : 4.0;
          const amp = s.itch ? Math.min(1, 0.5 + 0.1 * s.age) : 0.5; // itch tightens with age
          v += amp * Math.exp(-(dx * dx + dy * dy) / (2 * r * r));
        }
        v = Math.max(0, Math.min(1, v));
        cells += RAMP[Math.round(v * (RAMP.length - 1))];
      }
      lines.push(row(cells));
    }

    if (this.sensed) {
      lines.push(divider());
      lines.push(row("   " + this.sensed));
    }

    lines.push(bottomBorder());
    return lines.join("\n");
  }
}
