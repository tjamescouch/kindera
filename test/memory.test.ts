/**
 * Tests for AgentMemory, SimpleMemory, SlidingMemory, and summary-free VirtualMemory.
 */

import { test, describe } from "node:test";
import assert from "node:assert";
import type { ChatDriver, ChatMessage, ChatOutput } from "../src/drivers/types.js";
import { SimpleMemory } from "../src/memory/simple/simple-memory.js";
import { SlidingMemory } from "../src/memory/sliding/sliding-memory.js";
import { VirtualMemory } from "../src/memory/virtual/virtual-memory.js";
import { tmpdir } from "node:os";
import { join } from "node:path";

/** Helper to build a message. */
function msg(role: string, content: string, from?: string): ChatMessage {
  return { role, content, from: from ?? role };
}

describe("SimpleMemory", () => {
  test("stores messages in order", async () => {
    const mem = new SimpleMemory();
    await mem.add(msg("user", "hello"));
    await mem.add(msg("assistant", "hi"));
    const msgs = mem.messages();
    assert.strictEqual(msgs.length, 2);
    assert.strictEqual(msgs[0].content, "hello");
    assert.strictEqual(msgs[1].content, "hi");
  });

  test("prepends system prompt", async () => {
    const mem = new SimpleMemory("You are helpful.");
    await mem.add(msg("user", "hello"));
    const msgs = mem.messages();
    assert.strictEqual(msgs.length, 2);
    assert.strictEqual(msgs[0].role, "system");
    assert.strictEqual(msgs[0].content, "You are helpful.");
    assert.strictEqual(msgs[1].content, "hello");
  });

  test("empty system prompt is not added", async () => {
    const mem = new SimpleMemory("   ");
    const msgs = mem.messages();
    assert.strictEqual(msgs.length, 0);
  });

  test("addIfNotExists deduplicates", async () => {
    const mem = new SimpleMemory();
    await mem.add(msg("user", "hello"));
    await mem.addIfNotExists(msg("user", "hello"));
    await mem.addIfNotExists(msg("user", "world"));
    const msgs = mem.messages();
    assert.strictEqual(msgs.length, 2);
    assert.strictEqual(msgs[1].content, "world");
  });

  test("messages() returns a copy", async () => {
    const mem = new SimpleMemory();
    await mem.add(msg("user", "hello"));
    const msgs = mem.messages();
    msgs.push(msg("user", "injected"));
    assert.strictEqual(mem.messages().length, 1);
  });

  test("load and save are no-ops when missing", async () => {
    const mem = new SimpleMemory();
    await mem.load("test-id");
    await mem.save("test-id");
  });
});

describe("Summary-Free VirtualMemory & SlidingMemory", () => {
  test("VirtualMemory pages out older turns to disk with ZERO stream summaries in context", async () => {
    const pagesDir = join(tmpdir(), `vm-nosum-${Date.now()}`);
    let summaryCalls = 0;

    const driver: ChatDriver = {
      async chat(_msgs: ChatMessage[], _opts?: any): Promise<ChatOutput> {
        summaryCalls++;
        return { text: "SHOULD NEVER BE CALLED", toolCalls: [] };
      },
    };

    const mem = new VirtualMemory({
      pagesDir,
      driver,
      workingMemoryTokens: 800,
      pageSlotTokens: 256,
      avgCharsPerToken: 4,
      minRecentPerLane: 2,
      highRatio: 0.65,
      lowRatio: 0.50,
      systemPrompt: "You are Lily.",
    });

    for (let i = 0; i < 20; i++) {
      await mem.add(msg("user", `User request ${i}: please inspect this Selection Calculus module carefully.`));
      await mem.add(msg("assistant", `Assistant reply ${i}: checked the module dimensions and confirmed alignment.`));
    }

    const msgs = mem.messages();
    const hasStreamSummaries = msgs.some(m =>
      typeof m.content === "string" && m.content.includes("LANE SUMMARY")
    );

    assert.strictEqual(summaryCalls, 0, "VirtualMemory must NEVER call driver for stream summaries");
    assert.strictEqual(hasStreamSummaries, false, "Zero LANE SUMMARY blocks may flood the context");
    assert.ok(msgs.length < 40, `Expected compaction to evict older turns, got ${msgs.length}`);
    assert.ok(msgs.some(m => m.role === "system" && m.content === "You are Lily."));
    assert.ok(mem.getPageCount() > 0, "Evicted turns must be archived to disk pages");
  });

  test("SlidingMemory strictly respects 4,000-character window without summary messages", async () => {
    const mem = new SlidingMemory({
      systemPrompt: "You are Lily.",
      maxChars: 4000,
      pagesDir: join(tmpdir(), `sliding-4k-${Date.now()}`),
    });

    for (let i = 0; i < 30; i++) {
      await mem.add(msg("user", `Turn ${i}: ` + "a".repeat(160)));
      await mem.add(msg("assistant", `Reply ${i}: ` + "b".repeat(160)));
    }

    const stats = mem.getStats();
    assert.ok(stats.activeChars <= 4000, `Expected <= 4000 chars, got ${stats.activeChars}`);
    assert.ok(stats.archivedPages > 0);
  });
});
