/**
 * Tests for SpeechStreamer — sentence-level speech during generation.
 */

import { test, describe } from "node:test";
import assert from "node:assert";
import { SpeechStreamer } from "../src/speech-stream.js";

function collect(): { lines: string[]; s: SpeechStreamer } {
  const lines: string[] = [];
  const s = new SpeechStreamer((l) => lines.push(l));
  s.beginRound(() => []);
  return { lines, s };
}

describe("SpeechStreamer", () => {
  test("publishes each sentence as soon as it completes", () => {
    const { lines, s } = collect();
    s.feed("Hello there. How are");
    assert.deepEqual(lines, ["Hello there."]);
    s.feed(" you today? I wonder");
    assert.deepEqual(lines, ["Hello there.", "How are you today?"]);
    s.flush();
    assert.deepEqual(lines, ["Hello there.", "How are you today?", "I wonder"]);
  });

  test("token-by-token feeding works", () => {
    const { lines, s } = collect();
    for (const t of ["It", " lands", " at", " once", ".", " Then", " more", "."]) s.feed(t);
    // trailing "." with no following whitespace can't be known complete ("more.js")
    assert.deepEqual(lines, ["It lands at once."]);
    s.flush();
    assert.deepEqual(lines, ["It lands at once.", "Then more."]);
  });

  test("newline ends an utterance without punctuation", () => {
    const { lines, s } = collect();
    s.feed("First thought\nSecond thought continues");
    assert.deepEqual(lines, ["First thought"]);
    s.flush();
    assert.deepEqual(lines, ["First thought", "Second thought continues"]);
  });

  test("does not split list markers or bare numbers", () => {
    const { lines, s } = collect();
    s.feed("1. first item is long enough. And then more text follows here. ");
    assert.ok(lines[0].startsWith("1. first item"));
  });

  test("re-inserts micro-expression tags at sentence-relative offsets", () => {
    const lines: string[] = [];
    const s = new SpeechStreamer((l) => lines.push(l));
    const tags = [{ offset: 6, raw: "\\e[joy7]" }];
    s.beginRound(() => tags);
    s.feed("I see now. And it feels bright. ");
    assert.equal(lines[0], "I see \\e[joy7]now.");
    assert.equal(lines[1], "And it feels bright.");
  });

  test("beginRound flushes the previous round's remainder", () => {
    const { lines, s } = collect();
    s.feed("Unfinished thought");
    s.beginRound(() => []);
    assert.deepEqual(lines, ["Unfinished thought"]);
    s.feed("New round sentence. ");
    assert.deepEqual(lines, ["Unfinished thought", "New round sentence."]);
  });

  test("whitespace-only remainder is not published", () => {
    const { lines, s } = collect();
    s.feed("Done here.   ");
    s.flush();
    assert.deepEqual(lines, ["Done here."]);
  });
});
