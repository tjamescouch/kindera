/**
 * Regression tests for the _learn.md save/load path mismatch: @@learn facts were
 * saved to ~/.kaldera/_learn.md (config-manager.ts) but boot/system-prompt.ts read
 * them back from process.cwd()/_learn.md — a different file in practice, so learned
 * facts silently never reappeared in a new session. Fixed by routing both sides
 * through session.ts's learnFilePath(), the single source of truth for the path.
 */

import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, rmSync, existsSync, readFileSync } from "node:fs";
import { tmpdir, homedir } from "node:os";
import { join } from "node:path";

describe("_learn.md path", () => {
  it("learnFilePath() is anchored to the home directory, not process.cwd()", async () => {
    const { learnFilePath } = await import("../src/session.js");
    const pathFromHere = learnFilePath();

    const originalCwd = process.cwd();
    const tmpCwd = mkdtempSync(join(tmpdir(), "kaldera-cwd-test-"));
    try {
      process.chdir(tmpCwd);
      const pathFromElsewhere = learnFilePath();
      assert.equal(pathFromElsewhere, pathFromHere, "must not depend on cwd — this was the exact bug");
      assert.equal(pathFromHere, join(homedir(), ".kindera", "_learn.md"));
    } finally {
      process.chdir(originalCwd);
      rmSync(tmpCwd, { recursive: true, force: true });
    }
  });

  it("RuntimeConfigurationManager.learn() saves to the same path session.ts's " +
     "learnFilePath() resolves — the regression: these used to disagree", async () => {
    const tmpHome = mkdtempSync(join(tmpdir(), "kaldera-home-test-"));
    const originalHome = process.env.HOME;
    process.env.HOME = tmpHome; // os.homedir() reads this live, not cached at import time
    try {
      const { learnFilePath } = await import("../src/session.js");
      const { RuntimeConfigurationManager } = await import("../src/runtime/config-manager.js");

      const mgr = new RuntimeConfigurationManager();
      await mgr.learn("regression check: save and load must agree");

      const expectedPath = learnFilePath();
      assert.ok(existsSync(expectedPath), "learn() must save to session.ts's canonical learnFilePath()");
      const saved = readFileSync(expectedPath, "utf-8");
      assert.ok(saved.includes("regression check: save and load must agree"));
    } finally {
      if (originalHome === undefined) delete process.env.HOME; else process.env.HOME = originalHome;
      rmSync(tmpHome, { recursive: true, force: true });
    }
  });
});
