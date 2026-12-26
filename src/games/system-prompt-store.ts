/**
 * Live-editable, persisted System Prompt store (`src/games/system-prompt-store.ts`).
 *
 * Shared by Direct Chat (`chat-player.ts`), Arena (`arena-player.ts`), and the
 * HTTP Context Inspector (`body-http.ts`), defaulting to `"You are Lily, you like to play."`
 * and persisting edits across server restarts.
 */

import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname_resolved = dirname(fileURLToPath(import.meta.url));
export const DEFAULT_SYSTEM_PROMPT = "You are Lily, you like to play.";

function resolveStorePath(): string {
  const candidates = [
    join(__dirname_resolved, "..", "..", "games", "textarena", "system_prompt_state.json"),
    join(__dirname_resolved, "..", "games", "textarena", "system_prompt_state.json"),
    join(process.cwd(), "games", "textarena", "system_prompt_state.json"),
  ];
  for (const p of candidates) {
    if (existsSync(dirname(p))) {
      return p;
    }
  }
  return candidates[0];
}

let cachedPrompt: string | null = null;

export function getSystemPrompt(): string {
  if (cachedPrompt !== null) {
    return cachedPrompt;
  }
  const storePath = resolveStorePath();
  if (existsSync(storePath)) {
    try {
      const parsed = JSON.parse(readFileSync(storePath, "utf-8")) as { systemPrompt?: unknown };
      if (typeof parsed?.systemPrompt === "string") {
        cachedPrompt = parsed.systemPrompt.trim();
        return cachedPrompt;
      }
    } catch {
      // fall through to default
    }
  }
  cachedPrompt = DEFAULT_SYSTEM_PROMPT;
  return cachedPrompt;
}

export function setSystemPrompt(nextPrompt: string): string {
  const cleaned = String(nextPrompt ?? "").replace(/\s+/g, " ").trim().slice(0, 600);
  cachedPrompt = cleaned;
  const storePath = resolveStorePath();
  try {
    mkdirSync(dirname(storePath), { recursive: true });
    writeFileSync(
      storePath,
      JSON.stringify({ systemPrompt: cleaned, updatedAt: Date.now() }, null, 2),
      "utf-8",
    );
  } catch {
    // non-fatal in read-only test containers
  }
  return cachedPrompt;
}

export function resetSystemPrompt(): string {
  return setSystemPrompt(DEFAULT_SYSTEM_PROMPT);
}
