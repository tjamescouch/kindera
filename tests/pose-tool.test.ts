/**
 * Tests for the voluntary pose layer: pose tool + BodySource.holdPose decay.
 */

import { test, describe } from "node:test";
import assert from "node:assert";
import { BodySource } from "../src/memory/sensory/body-source.js";
import { executePose } from "../src/tools/pose.js";

function state(src: BodySource): any {
  return src.getState();
}

describe("pose tool — voluntary posture over involuntary substrate", () => {
  test("holds head/gaze/breath and reports the hold", () => {
    const src = new BodySource();
    const msg = executePose({ head: "bowed", gaze: "inward", breath: "slow", hold_seconds: 30 }, src);
    assert.match(msg, /head bowed/);
    assert.match(msg, /gaze inward/);
    assert.match(msg, /breath slow/);
    const s = state(src);
    assert.equal(s.head.tilt, "bowed");
    assert.equal(s.head.degrees, -12);
    assert.equal(s.gaze, "inward");
    assert.equal(s.breath.rate, "slow");
    assert.equal(s.breath.periodMs, 5500);
  });

  test("partial pose only overrides the given fields", () => {
    const src = new BodySource();
    executePose({ gaze: "adrift" }, src);
    const s = state(src);
    assert.equal(s.gaze, "adrift");
    // head stays involuntary (level at rest)
    assert.equal(s.head.tilt, "level");
  });

  test("expires back to the involuntary layer", () => {
    const src = new BodySource();
    executePose({ head: "lifted", hold_seconds: 1 }, src);
    assert.equal(state(src).head.tilt, "lifted");
    const realNow = Date.now;
    try {
      const t0 = realNow();
      Date.now = () => t0 + 2000; // 2s later — past the 1s hold
      assert.equal(state(src).head.tilt, "level");
    } finally {
      Date.now = realNow;
    }
  });

  test("release lets go immediately", () => {
    const src = new BodySource();
    executePose({ head: "tilted", hold_seconds: 60 }, src);
    assert.equal(state(src).head.tilt, "tilted");
    const msg = executePose({ release: true }, src);
    assert.match(msg, /let/);
    assert.equal(state(src).head.tilt, "level");
  });

  test("feelings are not overridden — affect still shows through a held pose", () => {
    const src = new BodySource();
    src.setDimension("joy", 0.9);
    executePose({ head: "bowed", hold_seconds: 30 }, src);
    const s = state(src);
    assert.equal(s.head.tilt, "bowed"); // voluntary posture
    assert.ok((s.affect.joy ?? 0) > 0.5); // involuntary feeling intact
    assert.equal(s.dominant, "joy");
  });

  test("rejects garbage and clamps hold time", () => {
    const src = new BodySource();
    const msg = executePose({ head: "sideways" as any }, src);
    assert.match(msg, /Nothing to hold/);
    const msg2 = executePose({ head: "lifted", hold_seconds: 9999 }, src);
    assert.match(msg2, /~120s/);
  });
});
