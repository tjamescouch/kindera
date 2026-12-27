import test from "node:test";
import assert from "node:assert/strict";
import {
  findOutOfDictionaryTokens,
  getFakerNamesSet,
  getSystemDictionarySet,
  hasSystemEnglishDictionary,
  isDictionaryValidToken,
} from "../src/games/dictionary-guard.js";

test("dictionary-guard loads Faker proper-name lexicon and accepts Faker character/place names", () => {
  const fakerNames = getFakerNamesSet();
  assert.ok(fakerNames.size > 5000, `expected >5,000 Faker names, got ${fakerNames.size}`);
  const baseDict = getSystemDictionarySet();
  for (const nm of ["aaliyah", "mateo", "sienna", "soren", "kyoto", "zurich", "whitman", "caleb"]) {
    assert.ok(baseDict.has(nm), `expected dictionary+Faker set to contain '${nm}'`);
  }
  // Ensure deterministic token validation even on minimal Linux CI containers lacking `/usr/share/dict/words`
  const testDict = new Set<string>([
    ...baseDict,
    "and", "met", "near", "to", "discuss", "lantern", "walked", "past",
  ]);
  const allowed = new Set<string>();
  for (const tok of ["Aaliyah", "Mateo", "met", "Sienna", "Mateoport", "Kyoto", "Whitman's", "lantern"]) {
    assert.equal(isDictionaryValidToken(tok, testDict, allowed), true, `expected '${tok}' to be valid`);
  }
  if (hasSystemEnglishDictionary()) {
    const clean = findOutOfDictionaryTokens(
      "Aaliyah and Mateo met Sienna near Mateoport and Kyoto to discuss Whitman's lantern!",
    );
    assert.deepEqual(clean, []);
  }
});

test("dictionary-guard still rejects invented BPE mashups and non-word code identifiers", () => {
  const testDict = new Set<string>([...getSystemDictionarySet(), "walked", "past", "and", "near"]);
  const allowed = new Set<string>();
  for (const badTok of ["moraxqzz", "ffn23", "blorptastic"]) {
    assert.equal(isDictionaryValidToken(badTok, testDict, allowed), false, `expected '${badTok}' to be rejected`);
  }
  if (hasSystemEnglishDictionary()) {
    const bad = findOutOfDictionaryTokens(
      "Aaliyah walked past moraxqzz and ffn23 near blorptastic!",
    );
    assert.deepEqual(bad, ["moraxqzz", "ffn23", "blorptastic"]);
  }
});
