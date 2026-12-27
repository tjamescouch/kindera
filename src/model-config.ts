import { readFileSync, existsSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { Logger } from "./logger.js";
import type { Provider } from "./gro-types.js";

export interface ModelConfig {
  aliases: Record<string, string>;
  defaults: Record<string, string>;
  providerPrefixes: Record<string, string[]>;
}

let cached: ModelConfig | null = null;

/** Load models.json from project root (lazy, cached). */
export function loadModelConfig(): ModelConfig {
  if (cached) return cached;

  const __dirname = dirname(fileURLToPath(import.meta.url));
  const candidates = [
    join(__dirname, "..", "files", "configs", "models.json"),
    join(__dirname, "..", "..", "files", "configs", "models.json"),
    join(__dirname, "models.json"),
  ];

  for (const configPath of candidates) {
    if (existsSync(configPath)) {
      try {
        cached = JSON.parse(readFileSync(configPath, "utf-8")) as ModelConfig;
        Logger.debug(`Loaded BigBabyTalk model config: ${Object.keys(cached.aliases).length} aliases`);
        return cached;
      } catch (e: unknown) {
        Logger.warn(`Failed to parse ${configPath}: ${(e as Error).message}`);
      }
    }
  }

  Logger.warn(`models.json not found — using built-in BigBabyTalk config`);
  cached = {
    aliases: { "lily": "lily-23m", "big-lily": "big-lily-104m", "bigger-lily": "bigger-lily-202m" },
    defaults: { bigbabytalk: "bigger-lily-202m" },
    providerPrefixes: { bigbabytalk: ["lily-", "sam-", "big-lily", "bigger-lily", "bigbaby", "bbt-"] },
  };
  return cached;
}

/** Resolve a short alias to its canonical BigBabyTalk model identifier (rejecting external models). */
export function resolveModelAlias(alias: string): string {
  const { aliases } = loadModelConfig();
  const trimmed = alias.trim();
  const lower = trimmed.toLowerCase();
  const resolved = aliases[lower] ?? trimmed;
  if (!modelIdPrefixPattern().test(resolved)) {
    throw new Error(
      `Kindera only supports BigBabyTalk models (rejected unknown model "${alias}").`,
    );
  }
  return resolved;
}

/** Check whether a string is a known BigBabyTalk alias. */
export function isKnownAlias(alias: string): boolean {
  const { aliases } = loadModelConfig();
  return Object.prototype.hasOwnProperty.call(aliases, alias.trim().toLowerCase());
}

/** Get the default BigBabyTalk model. */
export function defaultModel(provider: string = "bigbabytalk"): string {
  const { defaults } = loadModelConfig();
  return defaults[provider] ?? defaults["bigbabytalk"] ?? "bigger-lily-202m";
}

/** Build a RegExp that matches recognized BigBabyTalk model ID prefixes. */
export function modelIdPrefixPattern(): RegExp {
  const { providerPrefixes } = loadModelConfig();
  const allPrefixes = Object.values(providerPrefixes).flat();
  const escaped = allPrefixes
    .sort((a, b) => b.length - a.length)
    .map(p => p.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  return new RegExp(`^(${escaped.join("|")})`);
}

/** Check if a model ID or alias belongs to BigBabyTalk. */
export function isBigBabyTalkModel(model: string): boolean {
  const trimmed = model.trim();
  if (!trimmed) return false;
  if (isKnownAlias(trimmed)) return true;
  return modelIdPrefixPattern().test(trimmed);
}

/**
 * Enforce that Kindera runs EXCLUSIVELY on BigBabyTalk models.
 * Any attempt to select an external provider or non-BigBabyTalk model throws immediately.
 */
export function inferProvider(explicit?: string, model?: string): Provider {
  if (explicit) {
    const norm = explicit.trim().toLowerCase();
    if (norm !== "bigbabytalk") {
      throw new Error(
        `Kindera works exclusively with BigBabyTalk (rejected external provider "${explicit}").`
      );
    }
  }
  if (model && !isBigBabyTalkModel(model)) {
    throw new Error(
      `Kindera works exclusively with BigBabyTalk models (rejected unknown model "${model}").`
    );
  }
  return "bigbabytalk";
}
