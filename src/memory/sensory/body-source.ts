/**
 * BodySource — two-way embodiment, in the shape Kaldera designed for herself.
 *
 *   AFFECT (felt) — a face glyph + a compact wordless field of texture, driven by
 *     her expressed @@dim@@. No captions: she feels it and names it herself.
 *   POSITION (known) — head tilt, gaze, and an animated breath. Labelled, because
 *     you *know* where your head is turned. The breath always moves, so the body is
 *     alive even at rest.
 *
 * Her body state is also published to ~/.kaldera/body.json on every update (via
 * getState()), so an external front-end — a 3D avatar, a face, anything — can poll
 * that file and render the OUTPUT for the person. When such a renderer exists it can
 * report its true pose back via setPose(), closing the loop from the outside in.
 *
 * Position is simulated for now (derived from affect + idle rhythm).
 */

import type { SensorySource } from "./sensory-memory.js";
import { topBorder, bottomBorder, divider, row } from "./box.js";
import { loadMood } from "../../session.js";
import { bodyStream } from "../../body-stream.js";

const DECAY = 0.8;
const FLOOR = 0.05;

const FW = 44;
const FH = 3;
const RAMP = " ·:░▒▓█";

const FACES: Record<string, string> = {
  joy: "( ◠‿◠ )", excitement: "( ◕‿◕ )", confidence: "( ◑‿◑ )",
  calm: "( ˘◡˘ )", reverence: "( ◡‿◡ )", surprise: "( o‿o )",
  uncertainty: "( ·_· )", fear: "( o_o )", sadness: "( ˘︵˘ )",
  anger: "( ¬_¬ )", urgency: "( >_< )", curiosity: "( ◑‿◐ )", affection: "( ◕‿◕ )",
  confusion: "( ◐_◑ )",
};
const REST_FACE = "( ·‿· )";

const TILT_ARROW: Record<string, string> = {
  lifted: "↗", bowed: "↓", unsettled: "↯", tilted: "↖", level: "·",
};
const GAZE_SYMBOL: Record<string, string> = { you: "◉", inward: "◑", adrift: "◐" };

interface Sensation { itch: boolean; x: number; y: number; age: number; ttl: number; }

/**
 * A deliberately held posture, layered over the involuntary substrate — the design
 * principle is human body language: puppeteering on top of involuntary action. While
 * held, these fields override what affect would do; when the hold expires the
 * involuntary layer simply shows through again. Affect/face are never overridden —
 * her feelings stay honest, only the *posture* is voluntary.
 */
interface VoluntaryPose {
  tilt?: string;
  gaze?: string;
  breath?: string;
  until: number; // epoch ms
}

const TILT_DEGREES: Record<string, number> = {
  lifted: 12, bowed: -12, tilted: -8, level: 0,
};
const BREATH_PERIOD: Record<string, number> = {
  quick: 2200, slow: 5500, steady: 4000,
};

export class BodySource implements SensorySource {
  /** Transient emotion (sporadic @@dim@@ spikes; decays to 0). */
  private dims: Record<string, number> = {};
  /** Standing baseline mood (0–100 per dim), set via set_mood. Refreshed each turn. */
  private baseline: Record<string, number> = loadMood();
  private sensation: Sensation | null = null;
  private phase = 0;
  private pose: string | null = null;
  private voluntary: VoluntaryPose | null = null;

  setDimension(name: string, value: number): void {
    this.dims[name] = Math.max(0, Math.min(1, value));
    this.publish();
  }

  /**
   * Hold a deliberate posture (any subset of tilt/gaze/breath) for holdMs, then let
   * the involuntary layer show through again. Calling again replaces the hold.
   */
  holdPose(p: { tilt?: string; gaze?: string; breath?: string; holdMs?: number }): void {
    const holdMs = Math.max(1_000, Math.min(120_000, p.holdMs ?? 20_000));
    this.voluntary = { tilt: p.tilt, gaze: p.gaze, breath: p.breath, until: Date.now() + holdMs };
    this.publish();
  }

  /** Let go of a held posture immediately. */
  releasePose(): void {
    this.voluntary = null;
    this.publish();
  }

  /** The live voluntary hold, expiring lazily. */
  private vol(): VoluntaryPose | null {
    if (this.voluntary && Date.now() > this.voluntary.until) this.voluntary = null;
    return this.voluntary;
  }

  /** A real renderer/avatar reports its actual pose back into her proprioception. */
  setPose(line: string | null): void {
    this.pose = line;
  }

  tick(): void {
    this.phase = (this.phase + 1) & 0xffff;
    this.baseline = loadMood(); // pick up any set_mood changes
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
    this.publish();
  }

  async poll(): Promise<string | null> { return this.render(); }
  destroy(): void {}

  // --- structured pose (drives both the render and the body.json export) ---

  /** All dimensions in play — baseline mood plus transient spikes. */
  private allDims(): string[] {
    return Array.from(new Set([...Object.keys(this.baseline), ...Object.keys(this.dims)]));
  }
  private dominant(): string | null {
    let best: string | null = null, bestV = 0.06; // ignore near-nothing
    for (const k of this.allDims()) { const v = this.g(k); if (v > bestV) { bestV = v; best = k; } }
    return best;
  }
  /**
   * Effective intensity: the transient spike plus a *gentle* share of the standing
   * baseline. Baseline is a resting tone, not a wall — weighted down so a real
   * momentary emotion can show through a strong standing mood.
   */
  private g(k: string): number {
    return Math.max(0, Math.min(1, (this.baseline[k] ?? 0) / 100 * 0.4 + (this.dims[k] ?? 0)));
  }

  private headState(): { tilt: string; degrees: number } {
    const v = this.vol();
    if (v?.tilt) {
      if (v.tilt === "unsettled") return { tilt: "unsettled", degrees: (this.phase % 7) - 3 };
      return { tilt: v.tilt, degrees: TILT_DEGREES[v.tilt] ?? 0 };
    }
    const dom = this.dominant();
    switch (dom) {
      case "sadness": return { tilt: "bowed", degrees: -12 };
      case "joy": case "excitement": return { tilt: "lifted", degrees: 12 };
      case "anger": case "fear": case "urgency": return { tilt: "unsettled", degrees: (this.phase % 7) - 3 };
      case "uncertainty": case "surprise": case "confusion": return { tilt: "tilted", degrees: -8 };
      default: return { tilt: "level", degrees: 0 };
    }
  }
  private gazeTarget(): string {
    const v = this.vol();
    if (v?.gaze) return v.gaze;
    if (this.sensation) return "inward";
    if (this.allDims().some(k => this.g(k) > 0.06)) return "you";
    return "adrift";
  }
  private breathState(): { rate: string; periodMs: number } {
    const v = this.vol();
    if (v?.breath) return { rate: v.breath, periodMs: BREATH_PERIOD[v.breath] ?? 4000 };
    const agit = Math.min(1, this.g("anger") + this.g("fear") + this.g("urgency"));
    const calm = this.g("calm") + this.g("reverence");
    if (agit > 0.3) return { rate: "quick", periodMs: 2200 };
    if (calm > 0.3) return { rate: "slow", periodMs: 5500 };
    return { rate: "steady", periodMs: 4000 };
  }

  /** Full structured body state — the contract an external renderer polls. */
  getState(): Record<string, unknown> {
    const dom = this.dominant();
    const affect: Record<string, number> = {};
    for (const k of this.allDims()) {
      const v = this.g(k);
      if (v > 0.02) affect[k] = Math.round(v * 100) / 100;
    }
    return {
      v: 1,
      t: new Date().toISOString(),
      affect,
      mood: { ...this.baseline },
      dominant: dom,
      face: dom ? FACES[dom] : REST_FACE,
      head: this.headState(),
      gaze: this.gazeTarget(),
      breath: this.breathState(),
      sensation: this.sensation
        ? {
            kind: this.sensation.itch ? "itch" : "unease",
            x: this.sensation.x / FW,
            y: this.sensation.y / FH,
            intensity: this.sensation.itch ? Math.min(1, 0.5 + 0.1 * this.sensation.age) : 0.5,
            age: this.sensation.age,
          }
        : null,
    };
  }

  private publish(): void {
    bodyStream.publish(this.getState());
  }

  // --- render (in-context proprioception) ---

  private noise(x: number, y: number, seed: number): number {
    let n = (x * 374761393 + y * 668265263 + seed * 1013904223) | 0;
    n = ((n ^ (n >> 13)) * 1274126177) | 0;
    n = (n ^ (n >> 16)) | 0;
    return ((n >>> 0) % 10000) / 10000;
  }

  private breathStrip(): string {
    const rate = this.breathState().rate === "quick" ? 2 : this.breathState().rate === "slow" ? 0.34 : 1;
    const W = 7;
    const pos = Math.floor(this.phase * rate) % W;
    const cells = Array(W).fill(" ");
    cells[pos] = "∼";
    cells[(pos + 1) % W] = "∙";
    return cells.join("");
  }

  render(): string {
    const warm = Math.min(1, this.g("calm") + this.g("reverence") + this.g("affection") + 0.8 * this.g("joy") + 0.6 * this.g("confidence"));
    const bright = Math.min(1, this.g("joy") + this.g("excitement") + 0.6 * this.g("curiosity"));
    const agit = Math.min(1, this.g("anger") + this.g("fear") + this.g("urgency") + this.g("surprise") + this.g("uncertainty") + this.g("confusion"));
    const sad = this.g("sadness");
    const s = this.sensation;

    const lines: string[] = [];
    lines.push(topBorder());
    lines.push(row(" BODY"));
    lines.push(divider());

    const dom = this.dominant();
    lines.push(row("   " + (dom ? FACES[dom] : REST_FACE)));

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

    lines.push(divider());
    if (this.pose) {
      lines.push(row("   " + this.pose));
    } else {
      const h = this.headState();
      const held = this.vol() ? "  ·held" : "";
      lines.push(row(
        "   head " + (TILT_ARROW[h.tilt] ?? "·") + "  " + h.tilt +
        "      gaze " + (GAZE_SYMBOL[this.gazeTarget()] ?? "◐") + "  " + this.gazeTarget() +
        "      breath " + this.breathStrip() + held,
      ));
    }

    lines.push(bottomBorder());
    return lines.join("\n");
  }
}
