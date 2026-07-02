/**
 * Anthropic driver readiness for the Eye: image content parts must map to
 * Anthropic base64 image blocks, and the look() flow (tool_use → tool_result →
 * user "Eye" image message) must survive the driver's validation passes.
 */

import { test, describe } from "node:test";
import assert from "node:assert";
import { convertMessages } from "../src/drivers/anthropic.js";
import { EyeStore, resolveEyeFrames } from "../src/vision/eye.js";
import type { ChatMessage } from "../src/drivers/types.js";

const PNG = "iVBORw0KGgoAAAANSUhEUg==";

describe("anthropic driver — the Eye", () => {
  test("image content parts become Anthropic base64 image blocks", () => {
    const frame = EyeStore.setFrame("image/jpeg", PNG);
    const messages: ChatMessage[] = [
      { role: "user", from: "you", content: "look at this" },
      { role: "user", from: "Eye", content: `${EyeStore.markerFor(frame)}\n(what the eye holds)` },
    ];
    const { apiMessages } = convertMessages(resolveEyeFrames(messages));
    assert.equal(apiMessages.length, 2);
    const blocks = apiMessages[1].content;
    assert.ok(Array.isArray(blocks));
    const img = blocks.find((b: any) => b.type === "image");
    assert.deepEqual(img.source, { type: "base64", media_type: "image/jpeg", data: PNG });
    assert.ok(blocks.some((b: any) => b.type === "text" && /eye holds/.test(b.text)));
    EyeStore.clear();
  });

  test("full look() flow survives tool_use/tool_result validation", () => {
    const frame = EyeStore.setFrame("image/png", PNG);
    const messages: ChatMessage[] = [
      { role: "user", from: "you", content: "can you see it?" },
      {
        role: "assistant", from: "Assistant", content: "I'll look.",
        tool_calls: [{ id: "call_1", type: "function", function: { name: "look", arguments: "{}" } }],
      },
      { role: "tool", from: "look", content: "You open your attention to the eye.", tool_call_id: "call_1", name: "look" },
      { role: "user", from: "Eye", content: `${EyeStore.markerFor(frame)}\n(your actual sight)` },
    ];
    const { apiMessages } = convertMessages(resolveEyeFrames(messages));
    // user → assistant(tool_use) → user(tool_result) → user(image)
    assert.equal(apiMessages.length, 4);
    assert.ok(apiMessages[1].content.some((b: any) => b.type === "tool_use" && b.name === "look"));
    assert.ok(apiMessages[2].content.some((b: any) => b.type === "tool_result" && b.tool_use_id === "call_1"));
    assert.ok(apiMessages[3].content.some((b: any) => b.type === "image"));
    EyeStore.clear();
  });

  test("stale marker (post-restart) flattens to a text-only user message", () => {
    const f = EyeStore.setFrame("image/png", PNG);
    const marker = EyeStore.markerFor(f);
    EyeStore.clear();
    const { apiMessages } = convertMessages(resolveEyeFrames([
      { role: "user", from: "Eye", content: marker },
    ]));
    assert.equal(typeof apiMessages[0].content, "string");
    assert.match(apiMessages[0].content, /no longer held/);
  });
});
