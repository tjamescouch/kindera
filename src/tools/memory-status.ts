/**
 * Built-in memory-status tool for Kindera — reports SlidingMemory / VirtualMemory statistics.
 */
import type { AgentMemory } from "../memory/lib/agent-memory.js";
import { SlidingMemory } from "../memory/sliding/sliding-memory.js";
import { VirtualMemory } from "../memory/virtual/virtual-memory.js";

export function memoryStatusToolDefinition(): any {
  return {
    type: "function",
    function: {
      name: "memory_status",
      description: "Get active memory window statistics (character usage, archived pages, message counts).",
      parameters: {
        type: "object",
        properties: {},
        required: [],
      },
    },
  };
}

export function executeMemoryStatus(_args: Record<string, any>, memory: AgentMemory): string {
  if (memory instanceof SlidingMemory) {
    const s = memory.getStats();
    return `SlidingMemory Status:
  Active Chars: ${s.activeChars} / ${s.maxChars} chars (~${s.totalTokensEstimate} tokens)
  System Chars: ${s.systemChars} chars
  Active Messages: ${s.totalMessages}
  Archived Pages: ${s.archivedPages} (${s.archivedMessages} msgs saved to disk, zero stream summaries)`;
  }

  if (!(memory instanceof VirtualMemory)) {
    return "Error: memory system is neither SlidingMemory nor VirtualMemory";
  }

  const vm = memory as VirtualMemory;
  const totalPages = vm.getPageCount();
  const activePages = vm.getActivePageIds();
  const pages = vm.getPages();

  const messages = vm.messages();
  const assistant = messages.filter(m => m.role === "assistant");
  const user = messages.filter(m => m.role === "user");
  const system = messages.filter(m => m.role === "system");
  const tool = messages.filter(m => m.role === "tool");

  const assistantTokens = estimateTokens(assistant);
  const userTokens = estimateTokens(user);
  const systemTokens = estimateTokens(system);
  const toolTokens = estimateTokens(tool);
  const totalTokens = assistantTokens + userTokens + systemTokens + toolTokens;

  const pageList = pages.length > 0
    ? pages.map(p => `  - ${p.id}: ${p.label} (${p.messageCount} msgs, ${p.tokens} tokens)`).join("\n")
    : "  (none)";

  const activeList = activePages.length > 0
    ? activePages.map(id => `  - ${id}`).join("\n")
    : "  (none)";

  return `${vm.constructor.name} Status:

Pages:
  Total: ${totalPages}
  Active (loaded): ${activePages.length}

Page Details:
${pageList}

Active Pages:
${activeList}

Token Usage (per lane):
  Assistant: ${assistantTokens} tokens (${assistant.length} msgs)
  User: ${userTokens} tokens (${user.length} msgs)
  System: ${systemTokens} tokens (${system.length} msgs)
  Tool: ${toolTokens} tokens (${tool.length} msgs)
  Total: ${totalTokens} tokens (${messages.length} msgs)`;
}

function estimateTokens(messages: any[]): number {
  const AVG_CHARS_PER_TOKEN = 4.0;
  let chars = 0;
  for (const m of messages) {
    const s = String(m.content ?? "");
    chars += (s.length > 24_000 ? 24_000 : s.length) + 16;
  }
  return Math.ceil(chars / AVG_CHARS_PER_TOKEN);
}
