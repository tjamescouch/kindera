import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { loadTierConfigs, thinkingTierModel } from "../src/tier-loader.js";

describe("loadTierConfigs", () => {
  it("loads exclusively the bigbabytalk tier config", () => {
    const configs = loadTierConfigs();
    assert.ok(configs instanceof Map, "Returns a Map");
    assert.strictEqual(configs.size, 1, "Only bigbabytalk provider config exists");
    const bbt = configs.get("bigbabytalk");
    assert.ok(bbt, "BigBabyTalk config exists");
    assert.strictEqual(bbt.provider, "bigbabytalk");
    assert.strictEqual(bbt.tiers.low, "lily-23m");
    assert.strictEqual(bbt.tiers.mid, "big-lily-104m");
    assert.strictEqual(bbt.tiers.high, "bigger-lily-202m");
  });

  it("caches tier configs on repeated calls", () => {
    const first = loadTierConfigs();
    const second = loadTierConfigs();
    assert.strictEqual(first, second, "Returns same cached instance");
  });
});

describe("thinkingTierModel (BigBabyTalk ladder)", () => {
  const configs = loadTierConfigs();
  const bbtCfg = configs.get("bigbabytalk")!;
  const bbtLow = bbtCfg.tiers.low!;
  const bbtMid = bbtCfg.tiers.mid!;
  const bbtHigh = bbtCfg.tiers.high!;

  const modelAliases = {
    low: bbtLow,
    mid: bbtMid,
    high: bbtHigh,
  };

  it("selects lily-23m (low tier) for budget < 0.25", () => {
    const model = thinkingTierModel(0.1, "bigbabytalk", "bigger-lily-202m", modelAliases);
    assert.strictEqual(model, bbtLow);
  });

  it("selects big-lily-104m (mid tier) for budget 0.25-0.64", () => {
    const model = thinkingTierModel(0.5, "bigbabytalk", "bigger-lily-202m", modelAliases);
    assert.strictEqual(model, bbtMid);
  });

  it("selects bigger-lily-202m (high tier) for budget >= 0.65", () => {
    const model = thinkingTierModel(0.8, "bigbabytalk", "bigger-lily-202m", modelAliases);
    assert.strictEqual(model, bbtHigh);
  });

  it("maxTier=low caps budget 0.5 to lily-23m", () => {
    const model = thinkingTierModel(0.5, "bigbabytalk", "bigger-lily-202m", modelAliases, "low");
    assert.strictEqual(model, bbtLow);
  });

  it("maxTier=mid caps budget 0.8 to big-lily-104m", () => {
    const model = thinkingTierModel(0.8, "bigbabytalk", "bigger-lily-202m", modelAliases, "mid");
    assert.strictEqual(model, bbtMid);
  });

  it("maxTier=high allows bigger-lily-202m", () => {
    const model = thinkingTierModel(0.8, "bigbabytalk", "bigger-lily-202m", modelAliases, "high");
    assert.strictEqual(model, bbtHigh);
  });
});
