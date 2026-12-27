/**
 * End-to-end invariant tests for Kindera:
 * 1. Strict BigBabyTalk exclusivity (external providers/models throw immediately).
 * 2. 4,000-character-native SlidingMemory with ZERO summarizer calls and atomic tool-pair preservation.
 * 3. Compact Layer-1 runtime boot (< 280 chars) so >90% of a 4,000-char window belongs to code & chat.
 * 4. Workspace-scoped coding tools (list_files, read_file, write_file, edit_file, check_sel) + path-traversal blocking.
 */

import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { inferProvider, resolveModelAlias } from "../src/model-config.js";
import { createDriverForModel } from "../src/drivers/driver-factory.js";
import { loadRuntimeBoot, assembleSystemPrompt } from "../src/boot/system-prompt.js";
import { loadConfig } from "../src/cli/config.js";
import { SlidingMemory } from "../src/memory/sliding/sliding-memory.js";
import {
  executeListFiles,
  executeReadFile,
  executeWriteFile,
  executeEditFile,
  executeCheckSel,
} from "../src/tools/workspace-coding.js";

describe("Kindera BigBabyTalk exclusivity", () => {
  it("accepts bigbabytalk models and rejects external providers or models", () => {
    assert.equal(inferProvider("bigbabytalk", "bigger-lily-202m"), "bigbabytalk");
    assert.equal(resolveModelAlias("bigbabycode"), "bigger-lily-202m");

    assert.throws(() => inferProvider("external-cloud", "bigger-lily-202m"), /exclusively with BigBabyTalk/);
    assert.throws(() => resolveModelAlias("unknown-cloud-llm-70b"), /only supports BigBabyTalk/);
    assert.throws(() => createDriverForModel("external-cloud", "lily-23m", ""), /exclusively|only supports/);
  });
});

describe("Kindera 4,000-character memory & boot density", () => {
  it("keeps Layer-1 runtime boot under 280 characters", () => {
    const boot = loadRuntimeBoot();
    assert.ok(boot.length > 20, "runtime.md must load");
    assert.ok(boot.length <= 280, `runtime.md too dense for 4K window: ${boot.length} chars`);
  });

  it("hard-caps oversized multi-layer system prompts to <= 20% of the 4,000-character budget", () => {
    const hugePrompt = assembleSystemPrompt(
      {
        runtime: loadRuntimeBoot(),
        extensions: ["SKILL DOC: " + "A".repeat(6000), "LEARNED: " + "B".repeat(3000)],
        role: ["WAKE NOTES: " + "C".repeat(4000)],
      },
      800, // 20% of 4,000 chars
    );
    assert.ok(hugePrompt.length <= 800, `System prompt flooded 4K budget: ${hugePrompt.length} chars > 800`);

    // Verify loadConfig() enforces <= 20% system prompt budget even when passed a 10,000-char --system-prompt!
    const origArgv = process.argv;
    process.argv = ["node", "main.js", "--system-prompt", "Z".repeat(10_000), "-p", "hello"];
    try {
      const cfg = loadConfig();
      const maxAllowed = Math.floor(cfg.contextTokens * 4 * 0.20);
      assert.ok(
        cfg.systemPrompt.length <= maxAllowed,
        `loadConfig systemPrompt (${cfg.systemPrompt.length}) exceeded 20% cap (${maxAllowed})`,
      );
    } finally {
      process.argv = origArgv;
    }

    // Verify SlidingMemory itself clamps direct giant system prompts to <= 20% of maxChars!
    const mem = new SlidingMemory({
      systemPrompt: "S".repeat(9000),
      maxChars: 4000,
    });
    const sysMsg = mem.messages()[0];
    assert.equal(sysMsg.role, "system");
    assert.ok(
      String(sysMsg.content).length <= 800,
      `SlidingMemory system prompt (${String(sysMsg.content).length}) exceeded 800-char (20%) cap!`,
    );
  });

  it("evicts old turns cleanly within 4,000 chars with ZERO summarizer calls and preserves tool pairs", async () => {
    const tmpPages = mkdtempSync(join(tmpdir(), "kindera-pages-"));
    let driverCalls = 0;
    const forbiddenDriver = {
      async chat() {
        driverCalls += 1;
        return { text: "SHOULD NEVER BE CALLED", toolCalls: [] };
      },
    };

    try {
      const mem = new SlidingMemory({
        systemPrompt: loadRuntimeBoot(),
        maxChars: 1200, // tight 1,200-char window to force rapid roll-off
        pagesDir: tmpPages,
        selfSummarize: false,
        driver: forbiddenDriver as any,
      });

      for (let t = 0; t < 8; t++) {
        await mem.add({ role: "user", from: "User", content: `Turn ${t}: ` + "x".repeat(180) });
        await mem.add({
          role: "assistant",
          from: "Assistant",
          content: "",
          tool_calls: [{ id: `call_${t}`, type: "function", function: { name: "read_file", arguments: "{\"path\":\"a.sel\"}" } }],
        });
        await mem.add({
          role: "tool",
          from: "read_file",
          tool_call_id: `call_${t}`,
          name: "read_file",
          content: `model_${t} = linear[8] >> relu`,
        });
        await mem.add({ role: "assistant", from: "Assistant", content: `Checked model_${t}.` });
      }

      assert.equal(driverCalls, 0, "Summarizer must NEVER be called when selfSummarize is false");
      const stats = mem.getStats();
      assert.ok(stats.activeChars <= 1200, `Active window ${stats.activeChars} exceeded 1200-char budget`);
      assert.ok(stats.archivedPages > 0, "Evicted turns must archive to disk pages");

      const active = mem.messages();
      assert.equal(active[0].role, "system");
      // First non-system message must never be an orphaned tool result
      assert.notEqual(active[1]?.role, "tool", "Sliding window must never orphan a tool result at window start");
      assert.ok(!active.some(m => String(m.content ?? "").includes("SUMMARY")), "Zero summary stubs in active window");
    } finally {
      rmSync(tmpPages, { recursive: true, force: true });
    }
  });
});

describe("Kindera workspace coding tools", () => {
  it("writes, reads, edits, lists, checks .sel syntax, and blocks path traversal", () => {
    const ws = mkdtempSync(join(tmpdir(), "kindera-ws-"));
    try {
      const wRes = executeWriteFile({ path: "src/tiny.sel", content: "net = linear[16] >> gelu\n" }, ws);
      assert.ok(wRes.includes("wrote"));

      const listing = executeListFiles({}, ws);
      assert.ok(listing.includes("src/"));

      const eRes = executeEditFile(
        { path: "src/tiny.sel", target: "linear[16]", replacement: "linear[32]" },
        ws,
      );
      assert.ok(eRes.includes("updated"));

      const content = executeReadFile({ path: "src/tiny.sel" }, ws);
      assert.equal(content, "net = linear[32] >> gelu\n");

      assert.ok(executeCheckSel({ code: content }).includes("OK"));
      assert.ok(executeCheckSel({ code: "net = linear[32 >> gelu" }).includes("syntax error"));

      assert.throws(() => executeReadFile({ path: "../outside.txt" }, ws), /escapes workspace/);
    } finally {
      rmSync(ws, { recursive: true, force: true });
    }
  });
});
