/**
 * SpeechStreamer — sentence-level speech, published while she's still generating.
 *
 * Feeds on the marker parser's clean token stream; whenever a complete sentence
 * lands in the buffer it's published immediately (bodyStream `speak` events), so
 * the avatar can start voicing sentence 1 while sentence 2 is still streaming from
 * the model. Micro-expression tags (\e[...]) are re-inserted into each sentence at
 * their original offsets so the front end can time face flickers to playback.
 *
 * The old behavior — one bulk publish of the whole turn's text at the end — made
 * her voice lag her thought by the full generation time.
 */

import type { MicroExpression } from "./stream-markers.js";

const MAX_BUFFER = 4000; // runaway guard: force-flush if a "sentence" never ends

export class SpeechStreamer {
  private fed = "";        // clean text fed this round
  private consumed = 0;    // chars already published this round
  private getTags: () => MicroExpression[] = () => [];

  constructor(private publish: (line: string) => void) {}

  /** New round: flush any remainder from the previous one, rebind tag source. */
  beginRound(getTags: () => MicroExpression[]): void {
    this.flush();
    this.fed = "";
    this.consumed = 0;
    this.getTags = getTags;
  }

  feed(t: string): void {
    this.fed += t;
    this.drain();
  }

  /** Force out whatever remains (end of round / end of turn). */
  flush(): void {
    const rest = this.fed.slice(this.consumed);
    if (rest.trim()) this.emit(this.consumed + rest.length);
    this.consumed = this.fed.length;
  }

  private drain(): void {
    for (;;) {
      const buf = this.fed.slice(this.consumed);
      const end = this.sentenceEnd(buf);
      if (end === -1) {
        if (buf.length > MAX_BUFFER) this.flush();
        return;
      }
      this.emit(this.consumed + end);
    }
  }

  /** Index just past a completed sentence in buf, or -1 if none yet. */
  private sentenceEnd(buf: string): number {
    const nl = buf.indexOf("\n");
    const re = /[.!?…]+["')\]]*\s/g;
    let m: RegExpExecArray | null;
    while ((m = re.exec(buf))) {
      const end = m.index + m[0].length;
      const sentence = buf.slice(0, end);
      // don't split list markers / bare numbers ("1. foo", "v2. ...")
      if (!/[a-zA-Z]{2,}/.test(sentence)) continue;
      if (nl !== -1 && nl < end) break; // newline comes first
      return end;
    }
    if (nl !== -1) return nl + 1; // a line break always ends the utterance
    return -1;
  }

  /** Publish fed[consumed..endAbs) with micro-expr tags re-inserted. */
  private emit(endAbs: number): void {
    const start = this.consumed;
    let line = this.fed.slice(start, endAbs);
    const tags = this.getTags()
      .filter(t => t.offset >= start && t.offset < endAbs)
      .sort((a, b) => b.offset - a.offset);
    for (const t of tags) {
      const rel = t.offset - start;
      line = line.slice(0, rel) + t.raw + line.slice(rel);
    }
    this.consumed = endAbs;
    if (line.trim()) this.publish(line.trim());
  }
}
