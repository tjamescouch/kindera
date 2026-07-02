/**
 * Regression test: -m/--model must resolve short aliases (e.g. "grok4") to their
 * canonical model ID at load time. Previously cfg.model stayed as the raw alias
 * string, which silently broke thinkingTierModel()'s "respect an explicit -m as a
 * floor" logic in main.ts — inferModelTier() checks against resolved model IDs, so
 * it never recognized the raw alias, the floor never engaged, and the thinking-tier
 * ladder could override the model the user explicitly asked for (e.g. `-m grok4`
 * silently running grok-4-fast-reasoning instead of grok-4-0709).
 */

import { describe, it } from "node:test";
import assert from "node:assert/strict";

async function loadConfigWithArgv(argv: string[]) {
  const original = process.argv;
  process.argv = ["node", "main.js", ...argv];
  try {
    // Fresh import each call would hit the module cache — loadConfig() reads
    // process.argv live on every call (not cached at import time), so a single
    // shared import is fine.
    const { loadConfig } = await import("../src/cli/config.js");
    return loadConfig();
  } finally {
    process.argv = original;
  }
}

describe("model alias resolution (-m flag)", () => {
  it("resolves a short alias to its canonical model ID", async () => {
    const cfg = await loadConfigWithArgv(["-P", "xai", "-m", "grok4", "-p", "hi"]);
    assert.equal(cfg.model, "grok-4-0709", "grok4 must resolve, not stay a raw alias");
  });

  it("leaves an already-canonical model ID unchanged", async () => {
    const cfg = await loadConfigWithArgv(["-P", "xai", "-m", "grok-4-fast-reasoning", "-p", "hi"]);
    assert.equal(cfg.model, "grok-4-fast-reasoning");
  });

  it("resolves aliases case-insensitively", async () => {
    const cfg = await loadConfigWithArgv(["-P", "xai", "-m", "GROK4", "-p", "hi"]);
    assert.equal(cfg.model, "grok-4-0709");
  });

  it("falls back to the resolved provider default when no -m is given", async () => {
    const cfg = await loadConfigWithArgv(["-P", "xai", "-p", "hi"]);
    assert.equal(cfg.model, "grok-4-fast-reasoning");
  });
});
