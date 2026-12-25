/**
 * Driver factory — exclusively creates the local BigBabyTalk / sel2metal chat driver.
 * Zero external APIs, zero cloud credentials, zero third-party model providers.
 */

import { makeBigBabyTalkDriver } from "./bigbabytalk.js";
import { isBigBabyTalkModel, resolveModelAlias } from "../model-config.js";
import type { ChatDriver } from "./types.js";
import type { Provider, GroConfig } from "../gro-types.js";

export const DEFAULT_BIGBABYTALK_URL = "http://127.0.0.1:8421";

export function defaultBaseUrl(provider: string = "bigbabytalk"): string {
  if (provider !== "bigbabytalk") {
    throw new Error(`Kindera works exclusively with BigBabyTalk (rejected provider "${provider}").`);
  }
  return process.env.KINDERA_BBT_URL || process.env.BIGBABYTALK_URL || DEFAULT_BIGBABYTALK_URL;
}

export function resolveApiKey(_provider: string = "bigbabytalk"): string {
  return "";
}

export function createDriverForModel(
  provider: Provider,
  model: string,
  _apiKey: string,
  baseUrl: string,
  _maxTokens?: number,
  _enablePromptCaching?: boolean,
): ChatDriver {
  if (provider !== "bigbabytalk") {
    throw new Error(`Kindera works exclusively with BigBabyTalk (rejected provider "${provider}").`);
  }
  const resolved = resolveModelAlias(model);
  if (!isBigBabyTalkModel(resolved)) {
    throw new Error(`Kindera works exclusively with BigBabyTalk models (rejected model "${model}").`);
  }
  return makeBigBabyTalkDriver({
    baseUrl: baseUrl || defaultBaseUrl("bigbabytalk"),
    model: resolved,
  });
}

export function createDriver(cfg: GroConfig): ChatDriver {
  return createDriverForModel(cfg.provider, cfg.model, "", cfg.baseUrl, cfg.maxTokens, false);
}
