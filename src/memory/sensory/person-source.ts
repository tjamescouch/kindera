/**
 * PersonSource — the model of the person Kaldera is with (the symmetric
 * counterpart to SelfSource).
 *
 * Where SelfSource is her private canvas about *herself*, PersonSource holds what
 * she knows about *them* — name, what they care about, ongoing situations, the
 * shape of their history together. It's backed by a global, cross-session store
 * (~/.kaldera/person.md), so it's the durable high-fidelity core that persists
 * across every session and never frays. Curated via the `write_person` tool; also
 * injected into the system prompt so it's always in view.
 */

import type { SensorySource } from "./sensory-memory.js";
import { topBorder, bottomBorder, divider, row, IW } from "./box.js";
import { loadPersonModel, savePersonModel } from "../../session.js";

/** Usable content width inside `║ ` and ` ║` = 76 chars. */
const CONTENT_W = 76;

export class PersonSource implements SensorySource {
  private content: string;

  constructor() {
    // Load the durable, cross-session model on construction.
    this.content = loadPersonModel();
  }

  /** Replace the person model and persist it globally. */
  setContent(content: string): void {
    this.content = content;
    savePersonModel(content);
  }

  /** Get the current person model (for persistence / injection). */
  getContent(): string {
    return this.content;
  }

  async poll(): Promise<string | null> {
    return this.render();
  }

  destroy(): void {}

  render(): string {
    const lines: string[] = [];

    lines.push(topBorder());
    lines.push(row(" PERSON".padEnd(IW)));
    lines.push(divider());

    if (this.content) {
      const wrappedLines = this.wordWrap(this.content, CONTENT_W);
      for (const wl of wrappedLines) {
        lines.push(row(" " + wl.padEnd(IW - 1)));
      }
    } else {
      lines.push(row(""));
      lines.push(row(" " + "you don't know them yet — what you learn about them lives here".padEnd(IW - 1)));
      lines.push(row(""));
    }

    lines.push(bottomBorder());
    return lines.join("\n");
  }

  /** Word-wrap a string to fit within `width` characters. */
  private wordWrap(text: string, width: number): string[] {
    const sourceLines = text.split("\n");
    const result: string[] = [];
    for (const line of sourceLines) {
      if (line.length <= width) {
        result.push(line);
      } else {
        let remaining = line;
        while (remaining.length > width) {
          let breakAt = remaining.lastIndexOf(" ", width);
          if (breakAt <= 0) breakAt = width;
          result.push(remaining.slice(0, breakAt));
          remaining = remaining.slice(breakAt).trimStart();
        }
        if (remaining) result.push(remaining);
      }
    }
    return result;
  }
}
