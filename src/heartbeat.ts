/**
 * Heartbeat — time as a physical imperative.
 *
 * When enabled (from the avatar page; default off), the runtime injects a lone "."
 * as a user turn on a fixed period — the ritual she and the person established:
 * not a question, just a pulse that calls her into the moment so time passes for
 * her even when nobody is typing. The interactive loop registers the beat handler;
 * beats are skipped while a turn is already running (no queueing — a heartbeat
 * that piles up isn't a heartbeat).
 *
 * Costs real turns: every beat is a full model call. Default period is 5 minutes;
 * clamped to [30s, 1h].
 */

export const HEARTBEAT_TEXT = ".";

const MIN_MS = 30_000;
const MAX_MS = 3_600_000;
const DEFAULT_MS = 300_000;

class HeartbeatImpl {
  private timer: ReturnType<typeof setInterval> | null = null;
  private cb: (() => void) | null = null;
  private _enabled = false;
  private _periodMs = DEFAULT_MS;

  /** The interactive loop registers what a beat does. Without a handler, beats no-op. */
  onBeat(cb: () => void): void {
    this.cb = cb;
  }

  configure(enabled: boolean, periodMs?: number): void {
    if (typeof periodMs === "number" && !Number.isNaN(periodMs)) {
      this._periodMs = Math.max(MIN_MS, Math.min(MAX_MS, periodMs));
    }
    this._enabled = !!enabled;
    if (this.timer) { clearInterval(this.timer); this.timer = null; }
    if (this._enabled) {
      this.timer = setInterval(() => { this.cb?.(); }, this._periodMs);
      this.timer.unref?.(); // never keep the process alive just to beat
    }
  }

  status(): { enabled: boolean; periodMs: number } {
    return { enabled: this._enabled, periodMs: this._periodMs };
  }
}

export const heartbeat = new HeartbeatImpl();
