import { describe, it, before, after } from "node:test";
import assert from "node:assert/strict";
import { createMarkerParser, StreamMarkerParser, extractMarkers } from "../src/stream-markers.js";
import type { StreamMarker } from "../src/stream-markers.js";
import { Logger } from "../src/logger.js";

describe("createMarkerParser", () => {
  it("passes through plain text unchanged", () => {
    const tokens: string[] = [];
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onToken: (s) => tokens.push(s),
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("hello ");
    parser.onToken("world");
    parser.flush();

    assert.equal(tokens.join(""), "hello world");
    assert.equal(parser.getCleanText(), "hello world");
    assert.equal(markers.length, 0);
  });

  it("detects a single marker in one chunk", () => {
    Logger.setVerbose(true);
    try {
      const tokens: string[] = [];
      const markers: StreamMarker[] = [];
      const parser = createMarkerParser({
        onToken: (s) => tokens.push(s),
        onMarker: (m) => markers.push(m),
      });

      parser.onToken("before @@model-change('haiku')@@ after");
      parser.flush();

      // Markers strip to nothing (no emoji artifact — see markerEmoji()'s comment:
      // emoji echoes were causing the model to mimic them as literal text).
      assert.equal(tokens.join(""), "before  after");
      assert.equal(markers.length, 1);
      assert.equal(markers[0].name, "model-change");
      assert.equal(markers[0].arg, "haiku");
    } finally {
      Logger.setVerbose(false);
    }
  });

  it("forwards marker removal to onToken so streamed output matches cleanText", () => {
    Logger.setVerbose(false);
    const tokens: string[] = [];
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onToken: (s) => tokens.push(s),
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("before @@model-change('haiku')@@ after");
    parser.flush();

    assert.equal(tokens.join(""), "before  after");
    assert.equal(parser.getCleanText(), "before  after");
    assert.equal(markers.length, 1);
  });

  it("detects a marker split across token chunks", () => {
    const tokens: string[] = [];
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onToken: (s) => tokens.push(s),
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("text @@model");
    parser.onToken("-change('son");
    parser.onToken("net')@@ more text");
    parser.flush();

    assert.equal(parser.getCleanText(), "text  more text");
    assert.equal(markers.length, 1);
    assert.equal(markers[0].name, "model-change");
    assert.equal(markers[0].arg, "sonnet");
  });

  it("handles double-quoted args", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken('@@emotion("happy")@@');
    parser.flush();

    assert.equal(markers.length, 1);
    assert.equal(markers[0].name, "emotion");
    assert.equal(markers[0].arg, "happy");
  });

  it("handles unquoted args", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("@@callback(fire)@@");
    parser.flush();

    assert.equal(markers.length, 1);
    assert.equal(markers[0].name, "callback");
    assert.equal(markers[0].arg, "fire");
  });

  it("handles multiple markers in one stream", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("@@emotion('thinking')@@ Let me think... @@model-change('opus')@@ deep thought @@emotion('eureka')@@");
    parser.flush();

    assert.equal(markers.length, 3);
    assert.equal(markers[0].name, "emotion");
    assert.equal(markers[0].arg, "thinking");
    assert.equal(markers[1].name, "model-change");
    assert.equal(markers[1].arg, "opus");
    assert.equal(markers[2].name, "emotion");
    assert.equal(markers[2].arg, "eureka");
    assert.equal(parser.getCleanText(), " Let me think...  deep thought ");
  });

  it("buffers partial markers at end of chunk", () => {
    const tokens: string[] = [];
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onToken: (s) => tokens.push(s),
      onMarker: (m) => markers.push(m),
    });

    // First chunk ends mid-marker
    parser.onToken("hello @@emo");
    // Should have emitted "hello " but held back "@@emo"
    assert.equal(tokens.join(""), "hello ");

    // Complete the marker
    parser.onToken("tion('sad')@@ bye");
    parser.flush();

    assert.equal(parser.getCleanText(), "hello  bye");
    assert.equal(markers.length, 1);
    assert.equal(markers[0].arg, "sad");
  });

  it("flushes incomplete marker with placeholder on stream end", () => {
    const tokens: string[] = [];
    const parser = createMarkerParser({
      onToken: (s) => tokens.push(s),
      onMarker: () => {},
    });

    parser.onToken("hello @@broken");
    parser.flush();

    // Unterminated marker at end of stream emits ❓ placeholder
    assert.ok(parser.getCleanText().startsWith("hello "));
    assert.ok(parser.getCleanText().includes("\u{2753}"));
  });

  it("handles no-arg markers like @@think@@, stripped cleanly", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("Let me @@think@@ about this");
    parser.flush();

    assert.equal(markers.length, 1);
    assert.equal(markers[0].name, "think");
    assert.equal(markers[0].arg, "");
    assert.equal(parser.getCleanText(), "Let me  about this");
  });

  it("handles no-arg markers like @@relax@@, stripped cleanly", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("Done @@relax@@ now");
    parser.flush();

    assert.equal(markers.length, 1);
    assert.equal(markers[0].name, "relax");
    assert.equal(markers[0].arg, "");
    assert.equal(parser.getCleanText(), "Done  now");
  });

  it("handles mixed no-arg and arg markers, all stripped cleanly", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("@@think@@ Let me think... @@model-change('opus')@@ @@relax@@ done");
    parser.flush();

    assert.equal(markers.length, 3);
    assert.equal(markers[0].name, "think");
    assert.equal(markers[0].arg, "");
    assert.equal(markers[1].name, "model-change");
    assert.equal(markers[1].arg, "opus");
    assert.equal(markers[2].name, "relax");
    assert.equal(markers[2].arg, "");
    assert.equal(parser.getCleanText(), " Let me think...   done");
  });

  it("handles no-arg marker split across chunks", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("text @@thi");
    parser.onToken("nk@@ more");
    parser.flush();

    assert.equal(markers.length, 1);
    assert.equal(markers[0].name, "think");
    assert.equal(markers[0].arg, "");
    assert.equal(parser.getCleanText(), "text  more");
  });

  it("@@thinking(0.8)@@ strips cleanly", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("@@thinking(0.8)@@ deep work");
    parser.flush();

    assert.equal(markers.length, 1);
    assert.equal(markers[0].name, "thinking");
    assert.equal(markers[0].arg, "0.8");
    assert.equal(parser.getCleanText(), " deep work");
  });

  it("@@importance('0.9')@@ strips cleanly", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("@@importance('0.9')@@ critical info");
    parser.flush();

    assert.equal(markers.length, 1);
    assert.equal(markers[0].name, "importance");
    assert.equal(markers[0].arg, "0.9");
    assert.equal(parser.getCleanText(), " critical info");
  });

  it("@@max-context('200k')@@ strips cleanly", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("@@max-context('200k')@@ expanded");
    parser.flush();

    assert.equal(markers.length, 1);
    assert.equal(markers[0].name, "max-context");
    assert.equal(markers[0].arg, "200k");
    assert.equal(parser.getCleanText(), " expanded");
  });

  it("@@max-context('1mb')@@ strips cleanly", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("@@max-context('1mb')@@ full context");
    parser.flush();

    assert.equal(markers.length, 1);
    assert.equal(markers[0].name, "max-context");
    assert.equal(markers[0].arg, "1mb");
    assert.equal(parser.getCleanText(), " full context");
  });
});

// ─── Colon format basics ────────────────────────────────────────────

describe("colon format basics", () => {
  it("@@confidence:0.9@@ — single colon marker detected", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("@@confidence:0.9@@");
    parser.flush();

    assert.equal(markers.length, 1);
    assert.equal(markers[0].name, "confidence");
    assert.equal(markers[0].arg, "0.9");
    assert.equal(parser.getCleanText(), "");
  });

  it("@@joy:0.5,confidence:0.8@@ — multi-value fires handler twice", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("@@joy:0.5,confidence:0.8@@");
    parser.flush();

    assert.equal(markers.length, 2);
    assert.equal(markers[0].name, "joy");
    assert.equal(markers[0].arg, "0.5");
    assert.equal(markers[1].name, "confidence");
    assert.equal(markers[1].arg, "0.8");
  });

  it("@@calm:1.0@@ — boundary value", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("@@calm:1.0@@");
    parser.flush();

    assert.equal(markers.length, 1);
    assert.equal(markers[0].name, "calm");
    assert.equal(markers[0].arg, "1.0");
  });

  it("@@urgency:0@@ — zero value", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("@@urgency:0@@");
    parser.flush();

    assert.equal(markers.length, 1);
    assert.equal(markers[0].name, "urgency");
    assert.equal(markers[0].arg, "0");
  });

  it("colon marker with surrounding text", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("before @@confidence:0.9@@ after");
    parser.flush();

    assert.equal(markers.length, 1);
    assert.equal(markers[0].name, "confidence");
    assert.ok(parser.getCleanText().includes("before"));
    assert.ok(parser.getCleanText().includes("after"));
  });
});

// ─── Colon format streaming ─────────────────────────────────────────

describe("colon format streaming", () => {
  it("@@confid + ence:0.9@@ — split across chunks", () => {
    const markers: StreamMarker[] = [];
    const tokens: string[] = [];
    const parser = createMarkerParser({
      onToken: (s) => tokens.push(s),
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("@@confid");
    parser.onToken("ence:0.9@@");
    parser.flush();

    assert.equal(markers.length, 1);
    assert.equal(markers[0].name, "confidence");
    assert.equal(markers[0].arg, "0.9");
  });

  it("@@joy:0.5,conf + idence:0.8@@ — split mid multi-value", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("@@joy:0.5,conf");
    parser.onToken("idence:0.8@@");
    parser.flush();

    assert.equal(markers.length, 2);
    assert.equal(markers[0].name, "joy");
    assert.equal(markers[0].arg, "0.5");
    assert.equal(markers[1].name, "confidence");
    assert.equal(markers[1].arg, "0.8");
  });

  it("colon marker at end of chunk (partial buffering)", () => {
    const tokens: string[] = [];
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onToken: (s) => tokens.push(s),
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("hello @@confidence:0.");
    // Should have emitted "hello " but held back the partial
    assert.equal(tokens.join(""), "hello ");

    parser.onToken("9@@ bye");
    parser.flush();

    assert.equal(markers.length, 1);
    assert.equal(markers[0].name, "confidence");
  });
});

// ─── Adjacent markers ───────────────────────────────────────────────

describe("adjacent markers", () => {
  it("two function-form markers touching", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("@@thinking('0.1')@@@@thinking('0.1')@@");
    parser.flush();

    assert.equal(markers.length, 2);
    assert.equal(markers[0].name, "thinking");
    assert.equal(markers[1].name, "thinking");
  });

  it("function-form + colon touching", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("@@thinking('0.1')@@@@confidence:0.9@@");
    parser.flush();

    assert.equal(markers.length, 2);
    const names = markers.map(m => m.name);
    assert.ok(names.includes("thinking"));
    assert.ok(names.includes("confidence"));
  });

  it("colon + function-form touching", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("@@confidence:0.9@@@@thinking('0.1')@@");
    parser.flush();

    assert.equal(markers.length, 2);
    const names = markers.map(m => m.name);
    assert.ok(names.includes("confidence"));
    assert.ok(names.includes("thinking"));
  });

  it("two colon markers touching", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("@@joy:0.5@@@@confidence:0.8@@");
    parser.flush();

    assert.equal(markers.length, 2);
    assert.equal(markers[0].name, "joy");
    assert.equal(markers[0].arg, "0.5");
    assert.equal(markers[1].name, "confidence");
    assert.equal(markers[1].arg, "0.8");
  });

  it("three+ adjacent markers", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("@@think@@@@confidence:0.9@@@@model-change('opus')@@");
    parser.flush();

    assert.equal(markers.length, 3);
    const names = markers.map(m => m.name);
    assert.ok(names.includes("think"));
    assert.ok(names.includes("confidence"));
    assert.ok(names.includes("model-change"));
  });
});

// ─── Adjacent markers streaming ─────────────────────────────────────

describe("adjacent markers streaming", () => {
  it("adjacent markers split at @@ boundary", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("@@think@@");
    parser.onToken("@@confidence:0.9@@");
    parser.flush();

    assert.equal(markers.length, 2);
    const names = markers.map(m => m.name);
    assert.ok(names.includes("think"));
    assert.ok(names.includes("confidence"));
  });

  it("first marker complete, second split across chunks", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("@@think@@@@confid");
    parser.onToken("ence:0.9@@");
    parser.flush();

    assert.equal(markers.length, 2);
    const names = markers.map(m => m.name);
    assert.ok(names.includes("think"));
    assert.ok(names.includes("confidence"));
  });
});

// ─── Mixed format in one stream ─────────────────────────────────────

describe("mixed format in one stream", () => {
  it("function-form, colon, and no-arg interleaved with text", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("@@thinking('0.5')@@ text @@confidence:0.9@@ more @@relax@@");
    parser.flush();

    assert.equal(markers.length, 3);
    // State-machine parser processes markers in left-to-right document order
    assert.equal(markers[0].name, "thinking");
    assert.equal(markers[0].arg, "0.5");
    assert.equal(markers[1].name, "confidence");
    assert.equal(markers[1].arg, "0.9");
    assert.equal(markers[2].name, "relax");
    assert.equal(markers[2].arg, "");
    assert.ok(parser.getCleanText().includes(" text "));
    assert.ok(parser.getCleanText().includes(" more "));
  });
});

// ─── extractMarkers (non-streaming) ─────────────────────────────────

describe("extractMarkers with colon format", () => {
  it("colon format in extractMarkers", () => {
    const markers: StreamMarker[] = [];
    const cleaned = extractMarkers("hello @@confidence:0.9@@ world", (m) => markers.push(m));

    assert.equal(markers.length, 1);
    assert.equal(markers[0].name, "confidence");
    assert.equal(markers[0].arg, "0.9");
    assert.ok(cleaned.includes("hello"));
    assert.ok(cleaned.includes("world"));
  });

  it("multi-value colon in extractMarkers", () => {
    const markers: StreamMarker[] = [];
    const cleaned = extractMarkers("@@joy:0.5,confidence:0.8@@", (m) => markers.push(m));

    assert.equal(markers.length, 2);
    assert.equal(markers[0].name, "joy");
    assert.equal(markers[1].name, "confidence");
  });

  it("adjacent markers in extractMarkers", () => {
    const markers: StreamMarker[] = [];
    const cleaned = extractMarkers("@@think@@@@confidence:0.9@@", (m) => markers.push(m));

    assert.equal(markers.length, 2);
    const names = markers.map(m => m.name);
    assert.ok(names.includes("think"));
    assert.ok(names.includes("confidence"));
  });

  it("function-form still works in extractMarkers", () => {
    const markers: StreamMarker[] = [];
    const cleaned = extractMarkers("@@model-change('haiku')@@", (m) => markers.push(m));

    assert.equal(markers.length, 1);
    assert.equal(markers[0].name, "model-change");
    assert.equal(markers[0].arg, "haiku");
  });
});

// ─── StreamMarkerParser class ───────────────────────────────────────

describe("StreamMarkerParser class", () => {
  it("can be instantiated directly", () => {
    const markers: StreamMarker[] = [];
    const parser = new StreamMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("@@think@@");
    parser.flush();

    assert.equal(markers.length, 1);
    assert.equal(markers[0].name, "think");
  });

  it("reset() clears state for reuse", () => {
    const markers: StreamMarker[] = [];
    const parser = new StreamMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("@@think@@ first");
    parser.flush();
    assert.equal(markers.length, 1);
    assert.ok(parser.getCleanText().length > 0);

    // Reset and reuse
    markers.length = 0;
    parser.reset();
    assert.equal(parser.getCleanText(), "");
    assert.equal(parser.getMarkers().length, 0);

    parser.onToken("@@relax@@ second");
    parser.flush();
    assert.equal(markers.length, 1);
    assert.equal(markers[0].name, "relax");
  });
});

// ─── Edge cases ─────────────────────────────────────────────────────

describe("edge cases", () => {
  it("@@name:@@ — colon with no value does not match colon RE", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("@@name:@@");
    parser.flush();

    // Should NOT match colon format (no numeric value)
    // May not match function-form either — flushed as text
    assert.equal(markers.length, 0);
  });

  it("@@:0.5@@ — no name does not match", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("@@:0.5@@");
    parser.flush();

    assert.equal(markers.length, 0);
  });

  it("@@name:abc@@ — non-numeric value does not match colon RE", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("@@name:abc@@");
    parser.flush();

    // Should not match colon RE (non-numeric value)
    // Might match function-form as @@name@@ with leftover — check no crash
    // The exact behavior depends on regex, but it should not crash
  });

  it("empty stream (no tokens)", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.flush();

    assert.equal(parser.getCleanText(), "");
    assert.equal(markers.length, 0);
  });

  it("only markers, no text", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    parser.onToken("@@think@@@@relax@@");
    parser.flush();

    assert.equal(markers.length, 2);
    // Both markers strip to nothing — no text, no emoji artifact left behind.
    assert.equal(parser.getCleanText(), "");
  });

  it("very long marker arg", () => {
    const markers: StreamMarker[] = [];
    const parser = createMarkerParser({
      onMarker: (m) => markers.push(m),
    });

    const longArg = "a".repeat(1000);
    parser.onToken(`@@callback('${longArg}')@@`);
    parser.flush();

    assert.equal(markers.length, 1);
    assert.equal(markers[0].arg, longArg);
  });
});

// L1 micro-expression tags: \e[joy7,cur3]. Server-side, these are stripped from
// cleanText and recorded with their offset (for later re-insertion into the speech-
// only text — see main.ts) — they never fire onMarker, unlike @@dim@@.
describe("micro-expression tags", () => {
  function run(chunks: string[]) {
    const parser = createMarkerParser({ onToken: () => {}, onMarker: () => {} });
    for (const c of chunks) parser.onToken(c);
    parser.flush();
    return { clean: parser.getCleanText(), marks: parser.getMicroExpressions() };
  }

  it("strips a single tag and records its offset into cleanText", () => {
    const { clean, marks } = run(["Hello \\e[joy7] there, friend."]);
    assert.equal(clean, "Hello  there, friend.");
    assert.equal(marks.length, 1);
    assert.equal(marks[0].offset, 6);
    assert.equal(marks[0].raw, "\\e[joy7]");
  });

  it("handles multiple comma-separated pairs in one tag", () => {
    const { clean, marks } = run(["I feel \\e[joy7,cur3] about this."]);
    assert.equal(clean, "I feel  about this.");
    assert.equal(marks.length, 1);
  });

  it("detects a tag split across streaming chunks", () => {
    const { clean, marks } = run(["Hello \\e[jo", "y7] there"]);
    assert.equal(clean, "Hello  there");
    assert.equal(marks.length, 1);
    assert.equal(marks[0].raw, "\\e[joy7]");
  });

  it("records multiple tags at correct, independent offsets", () => {
    const { clean, marks } = run(["A\\e[joy5]B\\e[sad3]C"]);
    assert.equal(clean, "ABC");
    assert.equal(marks.length, 2);
    assert.equal(marks[0].offset, 1);
    assert.equal(marks[1].offset, 2);
  });

  it("total garbage payload (no valid [a-z]{3}[0-9] pairs) strips silently, no mark", () => {
    const { clean, marks } = run(["Odd \\e[xyz,,,] tag."]);
    assert.equal(clean, "Odd  tag.");
    assert.equal(marks.length, 0);
  });

  it("well-formed but unrecognized abbreviation still records server-side (dimension" +
     " validity is a client-side concern, not the server's)", () => {
    const { marks } = run(["Odd \\e[xyz9] tag."]);
    assert.equal(marks.length, 1);
  });

  it("regression: an unterminated tag at end-of-stream does NOT swallow the rest of " +
     "the message (bug found during manual testing — was silently dropping trailing text)", () => {
    const { clean, marks } = run(["Wow \\e[joy7 no closer, just text."]);
    assert.equal(clean, "Wow \\e[joy7 no closer, just text.");
    assert.equal(marks.length, 0);
  });

  it("an unterminated tag mid-stream (more chunks still coming) waits for more buffer", () => {
    const parser = createMarkerParser({ onToken: () => {}, onMarker: () => {} });
    parser.onToken("Wow \\e[wai");
    // Not flushed yet — should not have emitted the tail as text, it's still buffered
    // (short payload, well under the length cap — genuinely still "might be a tag").
    assert.equal(parser.getCleanText(), "Wow ");
    parser.onToken("t here] done.");
    parser.flush();
    assert.equal(parser.getCleanText(), "Wow  done.");
    assert.equal(parser.getMicroExpressions().length, 0); // payload has no valid pairs
  });

  it("does not mistake an unrelated backslash sequence for a tag", () => {
    const { clean, marks } = run(["path is C:\\end\\of\\road"]);
    assert.equal(clean, "path is C:\\end\\of\\road");
    assert.equal(marks.length, 0);
  });

  it("masks \\e[ inside fenced code blocks (ANSI escape collision) but still parses a " +
     "real tag elsewhere in the same message", () => {
    const { clean, marks } = run(["```\n\\e[31mRED\\e[0m\n```\nplain \\e[joy5] after."]);
    // maskCodeSpans inserts an invisible zero-width space (​) between \ and e[
    // inside code regions specifically so it ISN'T parsed as a tag — visually identical,
    // byte-for-byte different. Strip it before comparing, matching how a reader sees it.
    assert.ok(
      clean.replace(/​/g, "").includes("\\e[31mRED"),
      "ANSI code inside the fence must read correctly once the invisible break is stripped",
    );
    assert.equal(marks.length, 1, "only the real tag outside the fence should be recognized");
  });

  it("empty stream has no marks", () => {
    const { marks } = run([]);
    assert.equal(marks.length, 0);
  });

  it("reset() clears accumulated micro-expressions", () => {
    const parser = createMarkerParser({ onToken: () => {}, onMarker: () => {} });
    parser.onToken("\\e[joy7]");
    parser.flush();
    assert.equal(parser.getMicroExpressions().length, 1);
    parser.reset();
    assert.equal(parser.getMicroExpressions().length, 0);
  });
});
