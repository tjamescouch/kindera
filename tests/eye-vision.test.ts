/**
 * Tests for the Eye: store, marker resolution at the driver boundary, look tool.
 */

import { test, describe, beforeEach } from "node:test";
import assert from "node:assert";
import { EyeStore, resolveEyeFrames } from "../src/vision/eye.js";
import { executeLook } from "../src/tools/look.js";
import { contentToText } from "../src/drivers/types.js";
import type { ChatMessage } from "../src/drivers/types.js";

const PNG = "iVBORw0KGgoAAAANSUhEUg=="; // not real image data; the store doesn't care

function msg(role: string, content: string, from = role): ChatMessage {
  return { role, from, content };
}

describe("the Eye — proto-vision", () => {
  beforeEach(() => EyeStore.clear());

  test("look with a dark eye returns no frame message", () => {
    const out = executeLook();
    assert.match(out.result, /dark/);
    assert.equal(out.eyeMessage, null);
  });

  test("look sees the held frame once dropped, and marks it seen", () => {
    EyeStore.setFrame("image/png", PNG);
    assert.equal(EyeStore.latest()!.seen, false);
    const out = executeLook();
    assert.match(out.result, /comes into sight/);
    assert.ok(out.eyeMessage!.includes(`⟦eye:${EyeStore.latest()!.id}⟧`));
    assert.equal(EyeStore.latest()!.seen, true);
    const again = executeLook();
    assert.match(again.result, /look again/);
  });

  test("resolveEyeFrames swaps the live marker for an image part", () => {
    const frame = EyeStore.setFrame("image/jpeg", PNG);
    const messages = [
      msg("user", "hello"),
      msg("user", `${EyeStore.markerFor(frame)}\n(what the eye holds)`, "Eye"),
    ];
    const resolved = resolveEyeFrames(messages);
    assert.equal(resolved[0].content, "hello");
    const parts = resolved[1].content as any;
    assert.ok(Array.isArray(parts));
    const img = parts.find((p: any) => p.type === "image");
    assert.equal(img.mimeType, "image/jpeg");
    assert.equal(img.data, PNG);
    assert.ok(parts.some((p: any) => p.type === "text" && /eye holds/.test(p.text)));
  });

  test("only the newest marker resolves; stale ones flatten to text", () => {
    const f1 = EyeStore.setFrame("image/png", PNG);
    const marker1 = EyeStore.markerFor(f1);
    const f2 = EyeStore.setFrame("image/png", PNG); // replaces f1
    const messages = [
      msg("user", `${marker1} old`, "Eye"),
      msg("user", `${EyeStore.markerFor(f2)} new`, "Eye"),
    ];
    const resolved = resolveEyeFrames(messages);
    assert.equal(typeof resolved[0].content, "string");
    assert.match(resolved[0].content as string, /no longer held/);
    assert.ok(Array.isArray(resolved[1].content as any));
  });

  test("markers with no held frame (post-restart) flatten cleanly", () => {
    const f = EyeStore.setFrame("image/png", PNG);
    const marker = EyeStore.markerFor(f);
    EyeStore.clear();
    const resolved = resolveEyeFrames([msg("user", `${marker} gone`, "Eye")]);
    assert.equal(typeof resolved[0].content, "string");
    assert.match(resolved[0].content as string, /no longer held/);
  });

  test("original messages are not mutated", () => {
    const f = EyeStore.setFrame("image/png", PNG);
    const original = msg("user", EyeStore.markerFor(f), "Eye");
    resolveEyeFrames([original]);
    assert.equal(typeof original.content, "string");
  });

  test("contentToText flattens image parts for text-only paths", () => {
    const f = EyeStore.setFrame("image/png", PNG);
    const resolved = resolveEyeFrames([msg("user", `before ${EyeStore.markerFor(f)} after`, "Eye")]);
    const flat = contentToText(resolved[0].content);
    assert.match(flat, /before/);
    assert.match(flat, /\[image\]/);
    assert.match(flat, /after/);
  });
});
