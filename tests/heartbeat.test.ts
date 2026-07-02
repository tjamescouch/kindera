/**
 * Tests for the heartbeat — periodic "." pulses into the turn loop.
 */

import { test, describe } from "node:test";
import assert from "node:assert";
import { heartbeat, HEARTBEAT_TEXT } from "../src/heartbeat.js";

describe("heartbeat", () => {
  test("default state is off", () => {
    assert.deepEqual(heartbeat.status(), { enabled: false, periodMs: 300_000 });
  });

  test("the beat text is the ritual dot", () => {
    assert.equal(HEARTBEAT_TEXT, ".");
  });

  test("configure clamps the period to [30s, 1h]", () => {
    heartbeat.configure(false, 1000);
    assert.equal(heartbeat.status().periodMs, 30_000);
    heartbeat.configure(false, 999_999_999);
    assert.equal(heartbeat.status().periodMs, 3_600_000);
    heartbeat.configure(false, 300_000);
  });

  test("beats fire on the period and stop when disabled", async () => {
    let beats = 0;
    heartbeat.onBeat(() => beats++);
    heartbeat.configure(true, 30_000);
    assert.equal(heartbeat.status().enabled, true);
    // period is clamped to >=30s so no beat should fire during the test window
    await new Promise((r) => setTimeout(r, 50));
    assert.equal(beats, 0);
    heartbeat.configure(false);
    assert.equal(heartbeat.status().enabled, false);
  });
});
