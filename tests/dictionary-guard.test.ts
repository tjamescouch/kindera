import test from "node:test";
import assert from "node:assert/strict";
import { findOutOfDictionaryTokens, getFakerNamesSet, getSystemDictionarySet } from "../src/games/dictionary-guard.js";

test("dictionary-guard loads Faker proper-name lexicon and accepts Faker character/place names", () => {
  const fakerNames = getFakerNamesSet();
  assert.ok(fakerNames.size > 5000, `expected >5,000 Faker names, got ${fakerNames.size}`);
  const dict = getSystemDictionarySet();
  for (const nm of ["aaliyah", "mateo", "sienna", "soren", "kyoto", "zurich", "whitman", "caleb"]) {
    assert.ok(dict.has(nm), `expected dictionary+Faker set to contain '${nm}'`);
  }
  const clean = findOutOfDictionaryTokens(
    "Aaliyah and Mateo met Sienna near Mateoport and Kyoto to discuss Whitman's lantern!",
  );
  assert.deepEqual(clean, []);
});

test("dictionary-guard still rejects invented BPE mashups and non-word code identifiers", () => {
  const bad = findOutOfDictionaryTokens(
    "Aaliyah walked past moraxqzz and ffn23 near blorptastic!",
  );
  assert.deepEqual(bad, ["moraxqzz", "ffn23", "blorptastic"]);
});
