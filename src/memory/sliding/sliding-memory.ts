/**
 * SlidingMemory — 4,000-character-native FIFO sliding context window for BigBabyTalk.
 *
 * Designed specifically for 1,024–2,048 BPE-token (~4,000–8,000 character) local
 * Selection Calculus models in Kindera:
 *   1. ZERO external or LLM summarizer calls by default ("no summaries" until
 *      BigBabyTalk is mature enough for opt-in `--self-summarize`).
 *   2. Exact character budget (`maxChars`, default `4000` chars ≈ `1000` BPE tokens)
 *      with tool-call / tool-result pair integrity (never orphans a `tool` message
 *      from its `assistant` `tool_calls`).
 *   3. Rolled-off turns are archived verbatim to `~/.kindera/pages/` on disk so full
 *      transcript history is preserved without consuming active context characters.
 */

import { createHash } from "node:crypto";
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import type { ChatDriver, ChatMessage } from "../../drivers/types.js";
import { ensureGroDir, loadSession, saveSession } from "../../session.js";
import { AgentMemory, type MemoryStats } from "../lib/agent-memory.js";
import { capSystemPrompt, MAX_SYSTEM_PROMPT_RATIO } from "../../boot/system-prompt.js";

export interface SlidingMemoryConfig {
  systemPrompt?: string;
  /** Maximum active window budget in characters (default: 4000 chars ≈ 1000 BPE tokens). */
  maxChars?: number;
  /** Characters per BigBabyTalk BPE token (empirical: ~4.0). */
  avgCharsPerToken?: number;
  /** Directory where rolled-off raw turn pages are archived on disk. */
  pagesDir?: string;
  sessionId?: string;
  /**
   * Future self-summarization hook (default: false).
   * When false, rolled-off turns archive cleanly to disk with zero summary messages
   * and zero summarizer inference calls.
   */
  selfSummarize?: boolean;
  driver?: ChatDriver | null;
  model?: string;
}

export interface SlidingMemoryStats extends MemoryStats {
  type: "sliding";
  maxChars: number;
  activeChars: number;
  systemChars: number;
  archivedPages: number;
  archivedMessages: number;
  selfSummarize: boolean;
}

function estimateMessageChars(m: ChatMessage): number {
  let chars = String(m.content ?? "").length + 16;
  if (Array.isArray(m.tool_calls)) {
    for (const tc of m.tool_calls) {
      chars += (tc.function?.name?.length ?? 0) + (tc.function?.arguments?.length ?? 0) + 24;
    }
  }
  return chars;
}

export class SlidingMemory extends AgentMemory {
  private readonly maxChars: number;
  private readonly avgCharsPerToken: number;
  private readonly pagesDir: string;
  private readonly selfSummarize: boolean;
  private readonly driver: ChatDriver | null;
  private provider = "bigbabytalk";
  private model = "bigger-lily-202m";
  private archivedPages = 0;
  private archivedMessages = 0;
  private protectedSet = new Set<ChatMessage>();

  constructor(cfg: SlidingMemoryConfig = {}) {
    const maxChars = Math.max(512, cfg.maxChars ?? 4000);
    const maxSysChars = Math.max(128, Math.floor(maxChars * MAX_SYSTEM_PROMPT_RATIO));
    const boundedSys = cfg.systemPrompt ? capSystemPrompt(cfg.systemPrompt, maxSysChars) : cfg.systemPrompt;
    super(boundedSys);
    this.avgCharsPerToken = cfg.avgCharsPerToken ?? 4.0;
    this.maxChars = maxChars;
    const basePages = cfg.pagesDir ?? join(homedir(), ".kindera", "pages");
    this.pagesDir = cfg.sessionId ? join(basePages, cfg.sessionId) : basePages;
    this.selfSummarize = cfg.selfSummarize ?? false;
    this.driver = cfg.driver ?? null;
    if (cfg.model) this.model = cfg.model;
  }

  override setProvider(provider: string): void {
    this.provider = provider;
  }

  override setModel(model: string): void {
    this.model = model;
  }

  override protectMessage(msg: ChatMessage): void {
    this.protectedSet.add(msg);
  }

  override clearProtectedMessages(): void {
    this.protectedSet.clear();
  }

  getMaxChars(): number {
    return this.maxChars;
  }

  getPagesDir(): string {
    return this.pagesDir;
  }

  getArchivedPageCount(): number {
    return this.archivedPages;
  }

  /** Group non-system messages into atomic units so assistant+tool_calls stay paired with tool results. */
  private groupAtomicUnits(nonSystem: ChatMessage[]): ChatMessage[][] {
    const groups: ChatMessage[][] = [];
    let i = 0;
    while (i < nonSystem.length) {
      const m = nonSystem[i];
      if (m.role === "assistant" && Array.isArray(m.tool_calls) && m.tool_calls.length > 0) {
        const group: ChatMessage[] = [m];
        i++;
        while (i < nonSystem.length && nonSystem[i].role === "tool") {
          group.push(nonSystem[i]);
          i++;
        }
        groups.push(group);
      } else {
        groups.push([m]);
        i++;
      }
    }
    return groups;
  }

  /** Return the active messages that fit strictly within `maxChars` without any summary bloat. */
  override messages(): ChatMessage[] {
    const sys = this.messagesBuffer.length > 0 && this.messagesBuffer[0].role === "system"
      ? this.messagesBuffer[0]
      : null;
    const sysChars = sys ? estimateMessageChars(sys) : 0;
    const availableChars = Math.max(256, this.maxChars - sysChars);

    const nonSys = sys ? this.messagesBuffer.slice(1) : [...this.messagesBuffer];
    const groups = this.groupAtomicUnits(nonSys);

    const keptGroups: ChatMessage[][] = [];
    let usedChars = 0;

    for (let g = groups.length - 1; g >= 0; g--) {
      const grp = groups[g];
      const grpChars = grp.reduce((acc, m) => acc + estimateMessageChars(m), 0);
      const isProtected = grp.some(m => this.protectedSet.has(m));
      // Always keep at least the newest atomic turn (or protected in-flight tool turn).
      if (keptGroups.length > 0 && !isProtected && usedChars + grpChars > availableChars) {
        break;
      }
      keptGroups.unshift(grp);
      usedChars += grpChars;
    }

    const out: ChatMessage[] = [];
    if (sys) out.push(sys);
    for (const grp of keptGroups) {
      out.push(...grp);
    }
    return out;
  }

  private archiveEvictedToDisk(evicted: ChatMessage[]): string {
    const raw = evicted
      .map(m => `[${m.role}${m.from ? ` (${m.from})` : ""}]: ${String(m.content ?? "")}`)
      .join("\n\n");
    const id = "pg_" + createHash("sha256").update(raw + Date.now()).digest("hex").slice(0, 12);
    try {
      if (!existsSync(this.pagesDir)) mkdirSync(this.pagesDir, { recursive: true });
      const page = {
        id,
        label: `evicted ${evicted.length} msg(s)`,
        content: raw,
        createdAt: new Date().toISOString(),
        messageCount: evicted.length,
        chars: raw.length,
      };
      writeFileSync(join(this.pagesDir, `${id}.json`), JSON.stringify(page, null, 2) + "\n", "utf-8");
    } catch {
      // Best-effort disk archive (e.g. read-only test sandbox)
    }
    this.archivedPages += 1;
    this.archivedMessages += evicted.length;
    return id;
  }

  protected async onAfterAdd(): Promise<void> {
    const sys = this.messagesBuffer.length > 0 && this.messagesBuffer[0].role === "system"
      ? this.messagesBuffer[0]
      : null;
    const sysChars = sys ? estimateMessageChars(sys) : 0;
    const availableChars = Math.max(256, this.maxChars - sysChars);

    const nonSys = sys ? this.messagesBuffer.slice(1) : [...this.messagesBuffer];
    const totalNonSysChars = nonSys.reduce((acc, m) => acc + estimateMessageChars(m), 0);
    if (totalNonSysChars <= availableChars) return;

    const groups = this.groupAtomicUnits(nonSys);
    const keepGroups: ChatMessage[][] = [];
    const evictGroups: ChatMessage[][] = [];
    let usedChars = 0;

    for (let g = groups.length - 1; g >= 0; g--) {
      const grp = groups[g];
      const grpChars = grp.reduce((acc, m) => acc + estimateMessageChars(m), 0);
      const isProtected = grp.some(m => this.protectedSet.has(m));
      if (keepGroups.length === 0 || isProtected || usedChars + grpChars <= availableChars) {
        keepGroups.unshift(grp);
        usedChars += grpChars;
      } else {
        evictGroups.unshift(grp);
      }
    }

    if (evictGroups.length === 0) return;

    const evicted = evictGroups.flat();
    this.archiveEvictedToDisk(evicted);

    const rebuilt: ChatMessage[] = [];
    if (sys) rebuilt.push(sys);

    // Optional future self-summarization hook (OFF by default — zero summaries today).
    if (this.selfSummarize && this.driver) {
      try {
        const snippet = evicted
          .map(m => `${m.role}: ${String(m.content ?? "").slice(0, 240)}`)
          .join("\n")
          .slice(0, 1200);
        const out = await this.driver.chat(
          [
            { role: "system", from: "System", content: "Write one short sentence remembering what happened." },
            { role: "user", from: "User", content: snippet },
          ],
          { model: this.model },
        );
        const selfNote = String(out.text ?? "").trim().slice(0, 180);
        if (selfNote) {
          rebuilt.push({ role: "system", from: "SelfSummary", content: `[Earlier: ${selfNote}]` });
        }
      } catch {
        // Never fail turn execution if experimental self-summary errors
      }
    }

    for (const grp of keepGroups) {
      rebuilt.push(...grp);
    }
    this.messagesBuffer = rebuilt;
  }

  async load(id: string): Promise<void> {
    const session = loadSession(id);
    if (session) {
      this.messagesBuffer = session.messages;
    }
  }

  async save(id: string): Promise<void> {
    ensureGroDir();
    saveSession(id, this.messagesBuffer, {
      id,
      provider: this.provider,
      model: this.model,
      createdAt: new Date().toISOString(),
    });
  }

  override getStats(): SlidingMemoryStats {
    const active = this.messages();
    const sys = active.length > 0 && active[0].role === "system" ? active[0] : null;
    const systemChars = sys ? estimateMessageChars(sys) : 0;
    const activeChars = active.reduce((acc, m) => acc + estimateMessageChars(m), 0);
    return {
      type: "sliding",
      totalMessages: active.length,
      bufferMessages: this.messagesBuffer.length,
      totalTokensEstimate: Math.ceil(activeChars / this.avgCharsPerToken),
      maxChars: this.maxChars,
      activeChars,
      systemChars,
      archivedPages: this.archivedPages,
      archivedMessages: this.archivedMessages,
      selfSummarize: this.selfSummarize,
    };
  }
}
