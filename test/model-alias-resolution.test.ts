/**
 * Regression test: -m/--model must resolve short BigBabyTalk aliases (e.g. "lily",
 * "bigger-lily") to their canonical model ID at load time, and reject non-BigBabyTalk models.
 */

import { describe, it } from "node:test";
import assert from "node:assert/strict";

async function loadConfigWithArgv(argv: string[]) {
  const original = process.argv;
  process.argv = ["node", "main.js", ...argv];
  try {
    const { loadConfig } = await import("../src/cli/config.js");
    return loadConfig();
  } finally {
    process.argv = original;
  }
}

describe("BigBabyTalk model alias resolution (-m flag)", () => {
  it("resolves a short alias to its canonical BigBabyTalk model ID", async () => {
    const cfg = await loadConfigWithArgv(["-m", "lily", "-p", "hi"]);
    assert.equal(cfg.provider, "bigbabytalk");
    assert.equal(cfg.model, "lily-23m");
  });

  it("leaves an already-canonical BigBabyTalk model ID unchanged", async () => {
    const cfg = await loadConfigWithArgv(["-m", "big-lily-104m", "-p", "hi"]);
    assert.equal(cfg.model, "big-lily-104m");
  });

  it("resolves aliases case-insensitively", async () => {
    const cfg = await loadConfigWithArgv(["-m", "BIGGERLILY", "-p", "hi"]);
    assert.equal(cfg.model, "bigger-lily-202m");
  });

  it("falls back to bigger-lily-202m with 1024-token (~4,000-char) context budget when no -m is given", async () => {
    const cfg = await loadConfigWithArgv(["-p", "hi"]);
    assert.equal(cfg.provider, "bigbabytalk");
    assert.equal(cfg.model, "bigger-lily-202m");
    assert.equal(cfg.contextTokens, 1024);
    assert.equal(cfg.selfSummarize, false);
  });
});
