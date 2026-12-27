import { readFileSync, existsSync, readdirSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { Logger } from "./logger.js";
import { asError } from "./errors.js";

/** Provider tier configuration schema */
interface ProviderTierConfig {
  provider: string;
  tiers: {
    low: string | null;
    mid: string | null;
    high: string | null;
  };
  thresholds: {
    low: number;
    mid: number;
  };
  notes?: string;
}

/** Lazy-loaded tier configs cache */
let tierConfigCache: Map<string, ProviderTierConfig> | null = null;

/** Load all provider tier configs from providers/*.json */
export function loadTierConfigs(): Map<string, ProviderTierConfig> {
  if (tierConfigCache) return tierConfigCache;
  
  const cache = new Map<string, ProviderTierConfig>();
  const __dirname = dirname(fileURLToPath(import.meta.url));
  const candDirs = [join(__dirname, "..", "files", "configs", "providers"), join(__dirname, "..", "..", "files", "configs", "providers")];
  const providersDir = candDirs.find((d) => existsSync(d)) || candDirs[0];
  
  if (!existsSync(providersDir)) {
    Logger.warn("providers/ directory not found — tier ladders unavailable");
    tierConfigCache = cache;
    return cache;
  }
  
  try {
    const files = readdirSync(providersDir);
    for (const file of files) {
      if (!file.endsWith(".json")) continue;
      const path = join(providersDir, file);
      const data = JSON.parse(readFileSync(path, "utf-8")) as ProviderTierConfig;
      cache.set(data.provider, data);
    }
    Logger.debug(`Loaded ${cache.size} provider tier configs`);
  } catch (e: unknown) {
    Logger.warn(`Failed to load tier configs: ${asError(e).message}`);
  }
  
  tierConfigCache = cache;
  return cache;
}

/** Tier rank for clamping */
const TIER_RANK: Record<string, number> = { low: 0, mid: 1, high: 2 };

/** Select model tier based on thinking budget and provider config.
 *  maxTier ("low" | "mid" | "high") caps the tier selection (ceiling).
 *  minTier ("low" | "mid" | "high") floors the tier selection — the ladder
 *  can promote above this but never demote below it. Used when -m is
 *  explicitly passed so the user's model choice is respected as a floor.
 */
export function thinkingTierModel(
  budget: number,
  provider: string,
  fallbackModel: string,
  modelAliases: Record<string, string>,
  maxTier?: "low" | "mid" | "high",
  minTier?: "low" | "mid" | "high"
): string {
  const tierConfigs = loadTierConfigs();
  const tierConfig = tierConfigs.get(provider);

  // Determine the raw tier from budget
  let selectedTier: "low" | "mid" | "high";

  if (!tierConfig) {
    if (budget < 0.25) selectedTier = "low";
    else if (budget < 0.65) selectedTier = "mid";
    else selectedTier = "high";
  } else {
    const { thresholds } = tierConfig;
    if (budget < thresholds.low) selectedTier = "low";
    else if (budget < thresholds.mid) selectedTier = "mid";
    else selectedTier = "high";
  }

  // Clamp to maxTier ceiling if specified
  if (maxTier && TIER_RANK[selectedTier] > TIER_RANK[maxTier]) {
    selectedTier = maxTier;
  }

  // Clamp to minTier floor if specified (user's explicit -m choice)
  if (minTier && TIER_RANK[selectedTier] < TIER_RANK[minTier]) {
    selectedTier = minTier;
  }

  // Resolve model from tier
  if (!tierConfig) {
    const aliasMap: Record<string, string> = { low: "low", mid: "mid", high: "high" };
    return modelAliases[aliasMap[selectedTier]] ?? fallbackModel;
  }

  return tierConfig.tiers[selectedTier] ?? fallbackModel;
}

/**
 * Infer the tier of a BigBabyTalk model name by checking which tier slot it occupies.
 */
export function inferModelTier(model: string, provider: string, modelAliases: Record<string, string>): "low" | "mid" | "high" | null {
  const tierConfigs = loadTierConfigs();
  const tierConfig = tierConfigs.get(provider);

  if (tierConfig) {
    for (const tier of ["high", "mid", "low"] as const) {
      if (tierConfig.tiers[tier] === model) return tier;
    }
  }

  const aliasToTier: Record<string, "low" | "mid" | "high"> = { low: "low", mid: "mid", high: "high" };
  for (const [alias, tier] of Object.entries(aliasToTier)) {
    if (modelAliases[alias] === model) return tier;
  }

  const m = model.toLowerCase();
  if (/bigger-lily|202m|bigbabycode/.test(m)) return "high";
  if (/big-lily|104m|80m/.test(m)) return "mid";
  if (/lily-23m|sam-23m|a0/.test(m)) return "low";

  return null;
}

/** Result of multi-provider tier selection — includes which provider was chosen. */
export interface TierSelection {
  provider: string;
  model: string;
}

/**
 * Select model tier across multiple providers.
 * Iterates providers in preference order, returning the first that has a
 * non-null model at the computed tier level. Falls back to the first
 * provider's default model if nothing matches.
 */
export function selectMultiProviderTierModel(
  budget: number,
  providers: string[],
  fallbackModel: string,
  modelAliases: Record<string, string>,
  maxTier?: "low" | "mid" | "high",
  minTier?: "low" | "mid" | "high"
): TierSelection {
  const tierConfigs = loadTierConfigs();

  // Determine the raw tier from budget (use default thresholds)
  let selectedTier: "low" | "mid" | "high";
  // Use first provider's config for thresholds if available, else defaults
  const firstConfig = tierConfigs.get(providers[0]);
  if (!firstConfig) {
    if (budget < 0.25) selectedTier = "low";
    else if (budget < 0.65) selectedTier = "mid";
    else selectedTier = "high";
  } else {
    const { thresholds } = firstConfig;
    if (budget < thresholds.low) selectedTier = "low";
    else if (budget < thresholds.mid) selectedTier = "mid";
    else selectedTier = "high";
  }

  // Clamp to maxTier ceiling if specified
  if (maxTier && TIER_RANK[selectedTier] > TIER_RANK[maxTier]) {
    selectedTier = maxTier;
  }

  // Clamp to minTier floor if specified
  if (minTier && TIER_RANK[selectedTier] < TIER_RANK[minTier]) {
    selectedTier = minTier;
  }

  // Iterate providers in preference order — first with a non-null model wins
  for (const provider of providers) {
    const config = tierConfigs.get(provider);
    if (!config) {
      const aliasMap: Record<string, string> = { low: "low", mid: "mid", high: "high" };
      const model = modelAliases[aliasMap[selectedTier]];
      if (model) return { provider, model };
      continue;
    }
    const model = config.tiers[selectedTier];
    if (model) return { provider, model };
  }

  // Nothing matched — fall back to first provider with the fallback model
  return { provider: providers[0], model: fallbackModel };
}
