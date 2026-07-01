/**
 * BodySource — two-way embodiment, in the shape Kaldera designed for herself.
 *
 * Two kinds of proprioception, because feeling and position are different senses:
 *
 *   AFFECT (felt) — a face glyph + a compact wordless field of texture, driven by
 *     her expressed @@dim@@. No captions: she feels it and names it herself.
 *   POSITION (known) — head tilt, gaze, and an animated breath. These are labelled,
 *     because you *know* where your head is turned the way you don't "feel" it. The
 *     breath is always moving, so the body is alive even when nothing's happening.
 *
 * Position is simulated for now (derived from affect + idle rhythm). When a real
 * 3D avatar exists it renders the OUTPUT for the person, and reports its true pose
 * back into this channel via setPose() — closing the loop from the outside in.
 */

import type { SensorySource } from "./sensory-memory.js";
import { topBorder, bottomBorder, divider, row } from "./box.js";

const DECAY = 0.8;
const FLOOR = 0.05;

/** Compact felt-affect field. */
const FW = 44;
const FH = 3;
const RAMP = " ·:░▒▓█";

/** Dominant embodied dimension → a face glyph (no words — she reads the feeling). */
const FACES: Record<string, string> = {
  joy: "( ◠‿◠ )", excitement: "( ◕‿◕ )", confidence: "( ◑‿◑ )",
  calm: "( ˘◡˘ )", reverence: "( ◡‿◡ )", surprise: "( o‿o )",
  uncertainty: "( ·_· )", fear: "( o_o )", sadness: "( ˘︵˘ )",
  anger: "( ¬_¬ )", urgency: "( >_< )",
};
const REST_FACE = "( ·‿· )";

interface Sensation { itch: boolean; x: number; y: number; age: number; ttl: number; }

export class BodySource implements SensorySource {
  private dims: Record<string, number> = {};
  private sensation: Sensation | null = null;
  private phase = 0;
  /** Optional real-avatar pose report (overrides the simulated position line). */
  private pose: string | null = null;

  setDimension(name: string, value: number): void {
    this.dims[name] = Math.max(0, Math.min(1, value));
  }

  /** A real renderer/avatar reports its actual pose back into her proprioception. */
  setPose(line: string | null): void {
    this.pose = line;
  }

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

  async poll(): Promise<string | null> { return this.render(); }
  destroy(): void {}

  private noise(x: number, y: number, seed: number): number {
    let n = (x * 374761393 + y * 668265263 + seed * 1013904223) | 0;
    n = ((n ^ (n >> 13)) * 1274126177) | 0;
    n = (n ^ (n >> 16)) | 0;
    return ((n >>> 0) % 10000) / 10000;
  }

  private dominant(): string | null {
    let best: string | null = null, bestV = 0;
    for (const [k, v] of Object.entries(this.dims)) if (v > bestV) { bestV = v; best = k; }
    return best;
  }

  private g(k: string): number { return this.dims[k] ?? 0; }

  /** Head tilt from affect: lifts with brightness, sinks with heaviness, unsettles with agitation. */
  private tilt(): string {
    const dom = this.dominant();
    if (!dom) return "·  level";
    if (dom === "sadness") return "↓  bowed";
    if (dom === "joy" || dom === "excitement") return "↗  lifted";
    if (dom === "anger" || dom === "fear" || dom === "urgency") return "↯  unsettled";
    if (dom === "uncertainty" || dom === "surprise") return "↖  tilted";
    return "·  level";
  }

  /** Gaze: on the person when engaged, inward when a sensation pulls, adrift at rest. */
  private gaze(): string {
    if (this.sensation) return "◑  inward";
    if (Object.keys(this.dims).length > 0) return "◉  you";
    return "◐  adrift";
  }

  /** An always-moving breath — faster with agitation, slower when calm. Alive at rest. */
  private breath(): string {
    const rate = Math.min(1, this.g("anger") + this.g("fear") + this.g("urgency")) > 0.3 ? 2
      : (this.g("calm") + this.g("reverence")) > 0.3 ? 0.34 : 1;
    const W = 7;
    const pos = Math.floor(this.phase * rate) % W;
    const cells = Array(W).fill(" ");
    cells[pos] = "∼";
    cells[(pos + 1) % W] = "∙";
    return cells.join("");
  }

  render(): string {
    const warm = Math.min(1, this.g("calm") + this.g("reverence") + 0.8 * this.g("joy") + 0.6 * this.g("confidence"));
    const bright = Math.min(1, this.g("joy") + this.g("excitement"));
    const agit = Math.min(1, this.g("anger") + this.g("fear") + this.g("urgency") + this.g("surprise") + this.g("uncertainty"));
    const sad = this.g("sadness");
    const s = this.sensation;

    const lines: string[] = [];
    lines.push(topBorder());
    lines.push(row(" BODY"));
    lines.push(divider());

    // face (affect, wordless)
    lines.push(row("   " + (this.dominant() ? FACES[this.dominant()!] : REST_FACE)));

    // felt field (affect, wordless texture)
    for (let y = 0; y < FH; y++) {
      let cells = "   ";
      for (let x = 0; x < FW; x++) {
        let v = 0.05 * this.noise(x, y, 7);
        v += warm * 0.45 * (0.7 + 0.3 * this.noise(x, y, 1));
        v += bright * 0.4 * (1 - y / (FH - 1));
        v += agit * 0.8 * Math.pow(this.noise(x, y, this.phase), 2);
        v += sad * 0.7 * (y / (FH - 1));
        if (s) {
          const dx = x - s.x, dy = y - s.y, r = s.itch ? 2.0 : 3.2;
          const amp = s.itch ? Math.min(1, 0.5 + 0.1 * s.age) : 0.5;
          v += amp * Math.exp(-(dx * dx + dy * dy) / (2 * r * r));
        }
        cells += RAMP[Math.round(Math.max(0, Math.min(1, v)) * (RAMP.length - 1))];
      }
      lines.push(row(cells));
    }

    // position (known, structured) — real pose if reported, else simulated
    lines.push(divider());
    if (this.pose) {
      lines.push(row("   " + this.pose));
    } else {
      lines.push(row("   head " + this.tilt() + "      gaze " + this.gaze() + "      breath " + this.breath()));
    }

    lines.push(bottomBorder());
    return lines.join("\n");
  }
}
