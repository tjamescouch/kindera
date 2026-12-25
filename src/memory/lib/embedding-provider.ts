/**
 * EmbeddingProvider — local-only BigBabyTalk / deterministic subword embedding client.
 * Zero external cloud APIs or keys.
 */

import { timedFetch } from "../../utils/timed-fetch.js";
import { Logger } from "../../logger.js";
import { DEFAULT_BIGBABYTALK_URL } from "../../drivers/driver-factory.js";

export interface EmbeddingProviderConfig {
  provider?: "bigbabytalk";
  model?: string;
  baseUrl?: string;
  dimension?: number;
  timeoutMs?: number;
}

export interface EmbeddingProvider {
  embed(texts: string[]): Promise<number[][]>;
  readonly dimension: number;
  readonly model: string;
  readonly provider: string;
}

const BBT_EMBED_DEFAULTS = {
  model: "bigger-lily-202m-embed",
  baseUrl: DEFAULT_BIGBABYTALK_URL,
  dimension: 256,
};

const DEFAULT_TIMEOUT_MS = 10_000;
const BATCH_SIZE = 64;

/** Deterministic local character-3gram hashing fallback when the HTTP embed endpoint is offline. */
export function embedDeterministicNgrams(text: string, dimension: number = 256): number[] {
  const vec = new Array<number>(dimension).fill(0);
  const clean = ` ${text.toLowerCase().trim()} `;
  for (let i = 0; i <= clean.length - 3; i++) {
    const h =
      ((clean.charCodeAt(i) * 31 + clean.charCodeAt(i + 1)) * 31 + clean.charCodeAt(i + 2)) >>> 0;
    const slot = h % dimension;
    const sign = (h & 0x10000) ? -1 : 1;
    vec[slot] += sign;
  }
  const norm = Math.sqrt(vec.reduce((acc, v) => acc + v * v, 0));
  return norm > 0 ? vec.map(v => v / norm) : vec;
}

async function embedBigBabyTalk(
  texts: string[],
  model: string,
  baseUrl: string,
  dimension: number,
  timeoutMs: number,
): Promise<number[][]> {
  const results: number[][] = [];
  for (let i = 0; i < texts.length; i += BATCH_SIZE) {
    const batch = texts.slice(i, i + BATCH_SIZE);
    try {
      const res = await timedFetch(`${baseUrl.replace(/\/+$/, "")}/v1/embeddings`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model, input: batch }),
        timeoutMs,
        where: "EmbeddingProvider/bigbabytalk",
      });
      if (!res.ok) {
        results.push(...batch.map(t => embedDeterministicNgrams(t, dimension)));
        continue;
      }
      const json = (await res.json()) as { data: Array<{ embedding: number[]; index: number }> };
      const sorted = json.data.sort((a, b) => a.index - b.index);
      results.push(...sorted.map(d => d.embedding));
    } catch {
      results.push(...batch.map(t => embedDeterministicNgrams(t, dimension)));
    }
  }
  return results;
}

export function createEmbeddingProvider(config: EmbeddingProviderConfig = {}): EmbeddingProvider {
  if (config.provider && config.provider !== "bigbabytalk") {
    throw new Error(`Kindera embeddings support only bigbabytalk (rejected "${config.provider}")`);
  }
  const model = config.model ?? BBT_EMBED_DEFAULTS.model;
  const baseUrl = config.baseUrl ?? process.env.KINDERA_BBT_URL ?? BBT_EMBED_DEFAULTS.baseUrl;
  const dimension = config.dimension ?? BBT_EMBED_DEFAULTS.dimension;
  const timeoutMs = config.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  return {
    embed: (texts) => embedBigBabyTalk(texts, model, baseUrl, dimension, timeoutMs),
    dimension,
    model,
    provider: "bigbabytalk",
  };
}

export async function tryCreateEmbeddingProvider(): Promise<EmbeddingProvider | null> {
  Logger.telemetry("[Embedding] Using local BigBabyTalk / n-gram semantic memory embeddings");
  return createEmbeddingProvider({ provider: "bigbabytalk" });
}
