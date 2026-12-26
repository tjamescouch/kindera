/**
 * System Dictionary & Morphological Validator (`src/games/dictionary-guard.ts`).
 *
 * Tokenizes every word spoken by Lily and checks each token against macOS
 * `/usr/share/dict/words` (`234,456+` English headwords) + `/usr/share/dict/connectives`
 * + standard English inflections & contractions, returning any out-of-dictionary
 * tokens so non-words / BPE mashups / code identifiers are immediately penalized!
 */

import { existsSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

let cachedDict: Set<string> | null = null;
let cachedFakerNames: Set<string> | null = null;
let cachedHasSystemLexicon = false;

const FAKER_CITY_SUFFIXES = [
  "borough", "chester", "burgh", "ville", "shire", "mouth", "haven",
  "town", "land", "berg", "bury", "view", "port", "stad", "furt", "fort", "side", "ton",
] as const;

const KNOWN_PROPER_AND_CONTRACTIONS = new Set([
  "lily", "sam", "clara", "arthur", "nana", "rose", "evelyn", "marcus", "maya", "leo",
  "tobias", "iris", "noah", "hannah", "chloe", "devon", "james", "scarlet", "mustard",
  "plum", "orion", "zork", "grue", "frobozz", "elvish", "ok", "okay", "yay", "hmm",
  "im", "ive", "id", "ill", "youre", "youve", "youd", "youll", "hes", "shes", "its",
  "were", "weve", "wed", "well", "theyre", "theyve", "theyd", "theyll", "thats",
  "whats", "whos", "wheres", "heres", "theres", "lets", "dont", "doesnt", "didnt",
  "cant", "couldnt", "wouldnt", "shouldnt", "wont", "isnt", "arent", "wasnt", "werent",
  "hasnt", "havent", "hadnt",
]);

export function getFakerNamesSet(): Set<string> {
  if (cachedFakerNames) return cachedFakerNames;
  const names = new Set<string>();
  const here = dirname(fileURLToPath(import.meta.url));
  const candidatePaths = [
    resolve(here, "faker-names.txt"),
    resolve(here, "../../src/games/faker-names.txt"),
  ];
  for (const p of candidatePaths) {
    if (existsSync(p)) {
      try {
        for (const line of readFileSync(p, "utf-8").split(/\r?\n/)) {
          const w = line.trim().toLowerCase();
          if (w) names.add(w);
        }
        if (names.size > 0) break;
      } catch {
        // ignore
      }
    }
  }
  cachedFakerNames = names;
  return names;
}

export function hasSystemEnglishDictionary(): boolean {
  getSystemDictionarySet();
  return cachedHasSystemLexicon;
}

export function getSystemDictionarySet(): Set<string> {
  if (cachedDict) return cachedDict;
  const words = new Set<string>(KNOWN_PROPER_AND_CONTRACTIONS);
  let sysCount = 0;
  for (const p of ["/usr/share/dict/words", "/usr/share/dict/web2", "/usr/share/dict/connectives"]) {
    if (existsSync(p)) {
      try {
        const raw = readFileSync(p, "utf-8");
        for (const line of raw.split(/\r?\n/)) {
          const w = line.trim().toLowerCase();
          if (w) {
            words.add(w);
            sysCount += 1;
          }
        }
      } catch {
        // ignore
      }
    }
  }
  cachedHasSystemLexicon = sysCount >= 5000;
  for (const nm of getFakerNamesSet()) {
    words.add(nm);
  }
  cachedDict = words;
  return words;
}

export function isDictionaryValidToken(
  rawTok: string,
  dict: Set<string>,
  allowedExtra: Set<string>,
): boolean {
  const clean = rawTok.replace(/^'+|'+$/g, "").toLowerCase();
  if (!clean) return true;
  if (/^\d+$/.test(clean)) return true; // pure integers
  if (allowedExtra.has(clean) || dict.has(clean)) return true;
  const noApos = clean.replace(/'/g, "");
  if (dict.has(noApos) || KNOWN_PROPER_AND_CONTRACTIONS.has(noApos)) return true;

  // Possessive / contraction suffixes ('s, n't, 're, 've, 'll, 'd, 'm)
  for (const suf of ["'s", "'re", "'ve", "'ll", "'d", "'m"]) {
    if (clean.endsWith(suf)) {
      const stem = clean.slice(0, -suf.length);
      if (stem && (dict.has(stem) || allowedExtra.has(stem))) return true;
    }
  }
  if (clean.endsWith("n't")) {
    const stem = clean.slice(0, -3);
    if (dict.has(stem) || stem === "ca" || stem === "wo" || stem === "sha") return true;
  }

  // Regular English plural / past / progressive / comparative inflections
  if (!/^[a-z]+$/.test(clean)) return false; // mixed digit+alpha like `ffn23` or `embed0` -> invalid!
  if (clean.endsWith("ies") && clean.length > 4 && dict.has(clean.slice(0, -3) + "y")) return true;
  if (clean.endsWith("es") && clean.length > 3 && (dict.has(clean.slice(0, -2)) || dict.has(clean.slice(0, -1)))) return true;
  if (clean.endsWith("s") && clean.length > 2 && dict.has(clean.slice(0, -1))) return true;
  if (clean.endsWith("ied") && clean.length > 4 && dict.has(clean.slice(0, -3) + "y")) return true;
  if (clean.endsWith("ed") && clean.length > 3) {
    const s2 = clean.slice(0, -2);
    if (dict.has(s2) || dict.has(clean.slice(0, -1))) return true;
    if (s2.length >= 3 && s2[s2.length - 1] === s2[s2.length - 2] && dict.has(s2.slice(0, -1))) return true;
  }
  if (clean.endsWith("ing") && clean.length > 4) {
    const s3 = clean.slice(0, -3);
    if (dict.has(s3) || dict.has(s3 + "e")) return true;
    if (s3.length >= 3 && s3[s3.length - 1] === s3[s3.length - 2] && dict.has(s3.slice(0, -1))) return true;
  }
  if (clean.endsWith("er") && clean.length > 3 && (dict.has(clean.slice(0, -2)) || dict.has(clean.slice(0, -1)))) return true;
  if (clean.endsWith("est") && clean.length > 4 && (dict.has(clean.slice(0, -3)) || dict.has(clean.slice(0, -2)))) return true;
  if (clean.endsWith("ly") && clean.length > 3 && dict.has(clean.slice(0, -2))) return true;
  // Faker synthetic city compounds (<faker_name> + <city_suffix>, e.g. `mateoport`, `siennaville`)
  const fakerSet = getFakerNamesSet();
  for (const csuf of FAKER_CITY_SUFFIXES) {
    if (clean.endsWith(csuf) && clean.length > csuf.length + 2) {
      const stem = clean.slice(0, -csuf.length);
      if (fakerSet.has(stem) || dict.has(stem)) return true;
    }
  }
  return false;
}

export function findOutOfDictionaryTokens(
  utterance: string,
  allowedContextText = "",
): string[] {
  const dict = getSystemDictionarySet();
  if (!cachedHasSystemLexicon) return []; // graceful fallback if `/usr/share/dict/words` is absent in minimal Linux CI container
  const allowed = new Set<string>();
  for (const m of (allowedContextText || "").match(/[A-Za-z0-9']+/g) || []) {
    const cl = m.replace(/^'+|'+$/g, "").toLowerCase();
    if (cl.length >= 2) allowed.add(cl);
  }
  const bad: string[] = [];
  const rawTokens = (utterance || "").replace(/\\e\[[^\]]*\]/g, " ").match(/[A-Za-z0-9']+/g) || [];
  for (const tok of rawTokens) {
    if (!isDictionaryValidToken(tok, dict, allowed)) {
      const norm = tok.replace(/^'+|'+$/g, "");
      if (norm && !bad.includes(norm)) bad.push(norm);
    }
  }
  return bad;
}
