import { C, Logger } from "./logger.js";

// Local BigBabyTalk / sel2metal models — zero external cloud spend ($0.00/token)
const PRICING: Record<string, { in: number; out: number; cacheWrite?: number; cacheRead?: number }> = {
  "lily-23m":         { in: 0.00, out: 0.00 },
  "sam-23m":          { in: 0.00, out: 0.00 },
  "big-lily-104m":    { in: 0.00, out: 0.00 },
  "bigger-lily-202m": { in: 0.00, out: 0.00 },
  "bigbabycode":      { in: 0.00, out: 0.00 },
  "bbt-a0-1m4":       { in: 0.00, out: 0.00 },
  "bbt-a2-80m":       { in: 0.00, out: 0.00 },
  "bbt-a3-80m":       { in: 0.00, out: 0.00 },
};

function priceFor(model: string): { in: number; out: number; cacheWrite?: number; cacheRead?: number } | null {
  if (PRICING[model]) return PRICING[model];
  for (const [key, val] of Object.entries(PRICING)) {
    if (model.startsWith(key) || key.startsWith(model)) return val;
  }
  return null;
}

export class SpendMeter {
  private startMs: number | null = null;
  private totalIn  = 0;
  private totalOut = 0;
  private totalCacheWrite = 0;
  private totalCacheRead = 0;
  private _lastRequestCost = 0;
  private model    = "";

  // Turn timing
  private _turnStartMs = 0;
  private _lastTurnMs = 0;
  private _longestTurnMs = 0;
  private _totalTurnMs = 0;
  private _totalTurns = 0;

  // Tool horizon tracking
  private _turnToolCalls = 0;
  private _maxHorizon = 0;

  setModel(model: string) {
    if (model !== this.model) this._warnedUnknownPricing = false;
    this.model = model;
  }

  /** False when the active model has no entry in the static pricing table. */
  costKnown(): boolean { return priceFor(this.model) !== null; }
  private _warnedUnknownPricing = false;

  record(inputTokens: number, outputTokens: number, cacheWriteTokens?: number, cacheReadTokens?: number): void {
    if (this.startMs === null) this.startMs = Date.now();
    const prevCost = this.cost();
    this.totalIn  += inputTokens;
    this.totalOut += outputTokens;
    this.totalCacheWrite += cacheWriteTokens ?? 0;
    this.totalCacheRead += cacheReadTokens ?? 0;
    this._lastRequestCost = this.cost() - prevCost;
  }

  get lastRequestCost(): number { return this._lastRequestCost; }

  /** Check if cost exceeds a budget limit. Returns error message if exceeded, null if OK. */
  checkBudget(maxUsd: number | null): string | null {
    if (!maxUsd || maxUsd <= 0) return null;
    if (!this.costKnown()) {
      if (!this._warnedUnknownPricing) {
        this._warnedUnknownPricing = true;
        Logger.warn(`[spend] no pricing for model "${this.model}" — spend reports as unknown and --max-budget-usd is NOT enforced`);
      }
      return null;
    }
    const currentCost = this.cost();
    if (currentCost > maxUsd) {
      return `Budget exceeded: $${currentCost.toFixed(4)} > $${maxUsd.toFixed(4)}`;
    }
    return null;
  }

  cost(): number {
    const p = priceFor(this.model);
    if (!p) return 0; // unknown pricing — displays consult costKnown() and say so
    const nonCachedIn = this.totalIn - this.totalCacheRead;
    return (
      nonCachedIn * p.in +
      this.totalOut * p.out +
      this.totalCacheWrite * (p.cacheWrite ?? p.in) +
      this.totalCacheRead * (p.cacheRead ?? p.in)
    ) / 1_000_000;
  }

  private elapsedHours(): number {
    if (this.startMs === null) return 0;
    return (Date.now() - this.startMs) / 3_600_000;
  }

  /** Format a one-line spend summary for the status log. */
  format(): string {
    const cost     = this.cost();
    const hrs      = this.elapsedHours();
    const tokTotal = this.totalIn + this.totalOut;

    const costStr = this.costKnown() ? `$${cost.toFixed(4)}` : "$unknown";

    if (!this.costKnown()) {
      return C.gray(`[spend] ${costStr}  ${fmtK(tokTotal)} tok`);
    }

    // Suppress rate until at least 60 seconds have elapsed — avoids absurd $/hr on first call
    const minHrsForRate = 1 / 60;
    if (hrs < minHrsForRate) {
      return C.gray(`[spend] ${costStr}`);
    }

    const perHour  = cost / hrs;
    const tokPerHr = tokTotal / hrs;
    const rateStr  = `$${perHour.toFixed(2)}/hr`;
    const tokStr   = `${fmtK(tokPerHr)} tok/hr`;

    return C.gray(`[spend] ${costStr}  ${C.yellow(rateStr)}  ${tokStr}`);
  }

  formatBrief(): string {
    const tokOut = this.totalOut;
    const costStr = this.costKnown() ? `$${this.cost().toFixed(4)}` : "$unknown";
    return C.gray(`${costStr} · ${tokOut} tokens`);
  }

  // --- Turn timing ---

  startTurn(): void { this._turnStartMs = Date.now(); }

  recordToolCalls(count: number): void { this._turnToolCalls += count; }

  endTurn(): void {
    const elapsed = this._turnStartMs > 0 ? Date.now() - this._turnStartMs : 0;
    this._lastTurnMs = elapsed;
    if (elapsed > this._longestTurnMs) this._longestTurnMs = elapsed;
    this._totalTurnMs += elapsed;
    if (this._turnToolCalls > this._maxHorizon) this._maxHorizon = this._turnToolCalls;
    this._totalTurns++;
    this._turnToolCalls = 0;
    this._turnStartMs = 0;
  }

  get lastTurnMs(): number { return this._lastTurnMs; }
  get longestTurnMs(): number { return this._longestTurnMs; }
  get avgTurnMs(): number { return this._totalTurns > 0 ? this._totalTurnMs / this._totalTurns : 0; }
  get sessionMs(): number { return this.startMs ? Date.now() - this.startMs : 0; }
  get maxHorizon(): number { return this._maxHorizon; }
  get currentHorizon(): number { return this._turnToolCalls; }
  get totalTurns(): number { return this._totalTurns; }

  // --- Session summary ---

  formatSummary(): string {
    return `[Session] ${this._totalTurns} turns, ${this.fmtDuration(this.sessionMs)}, ` +
      `longest turn ${this.fmtDuration(this._longestTurnMs)}, max horizon ${this._maxHorizon}, ` +
      (this.costKnown() ? `$${this.cost().toFixed(4)} total` : "$unknown total (no pricing for model)");
  }

  private fmtDuration(ms: number): string {
    if (ms < 1000) return `${ms}ms`;
    const s = ms / 1000;
    if (s < 60) return `${s.toFixed(1)}s`;
    return `${Math.floor(s / 60)}m${Math.round(s % 60)}s`;
  }

  get tokens() { return { in: this.totalIn, out: this.totalOut }; }

  /** Capture all counters for warm state transfer. */
  snapshot(): SpendSnapshot {
    return {
      startMs: this.startMs,
      totalIn: this.totalIn,
      totalOut: this.totalOut,
      totalCacheWrite: this.totalCacheWrite,
      totalCacheRead: this.totalCacheRead,
      model: this.model,
      turnStartMs: this._turnStartMs,
      lastTurnMs: this._lastTurnMs,
      longestTurnMs: this._longestTurnMs,
      totalTurnMs: this._totalTurnMs,
      totalTurns: this._totalTurns,
      turnToolCalls: this._turnToolCalls,
      maxHorizon: this._maxHorizon,
    };
  }

  /** Restore counters from a warm state snapshot. */
  restore(snap: SpendSnapshot): void {
    this.startMs = snap.startMs;
    this.totalIn = snap.totalIn;
    this.totalOut = snap.totalOut;
    this.totalCacheWrite = snap.totalCacheWrite;
    this.totalCacheRead = snap.totalCacheRead;
    this.model = snap.model;
    this._turnStartMs = snap.turnStartMs;
    this._lastTurnMs = snap.lastTurnMs;
    this._longestTurnMs = snap.longestTurnMs;
    this._totalTurnMs = snap.totalTurnMs;
    this._totalTurns = snap.totalTurns;
    this._turnToolCalls = snap.turnToolCalls;
    this._maxHorizon = snap.maxHorizon;
  }
}

export interface SpendSnapshot {
  startMs: number | null;
  totalIn: number;
  totalOut: number;
  totalCacheWrite: number;
  totalCacheRead: number;
  model: string;
  turnStartMs: number;
  lastTurnMs: number;
  longestTurnMs: number;
  totalTurnMs: number;
  totalTurns: number;
  turnToolCalls: number;
  maxHorizon: number;
}

function fmtK(n: number): string {
  if (n >= 1_000_000) return (n / 1_000_000).toFixed(1) + "M";
  if (n >= 1_000)     return (n / 1_000).toFixed(1) + "K";
  return n.toFixed(0);
}

/** Singleton for the session. */
export const spendMeter = new SpendMeter();