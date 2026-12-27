/**
 * Encapsulated English Dictionary Wrapper & Morphological Validator (`src/games/dictionary-guard.ts`).
 *
 * Wraps all dictionary access in Kindera behind `EnglishDictionary`, combining:
 *   1. Supplemental everyday vocabulary (`supplemental-dictionary.txt`, including `goodbye`, `okay`, etc.)
 *   2. System lexicons (`/usr/share/dict/words`, `/usr/share/dict/web2`, `/usr/share/dict/connectives`)
 *   3. Faker proper names & place compounds (`faker-names.txt`)
 *   4. Standard English contractions & regular morphological inflections
 */

import { existsSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const SYSTEM_DICTIONARY_PATHS = [
  "/usr/share/dict/words",
  "/usr/share/dict/web2",
  "/usr/dict/words",
] as const;

const SYSTEM_CONNECTIVES_PATHS = [
  "/usr/share/dict/connectives",
] as const;

const FAKER_CITY_SUFFIXES = [
  "borough", "chester", "burgh", "ville", "shire", "mouth", "haven",
  "town", "land", "berg", "bury", "view", "port", "stad", "furt", "fort", "side", "ton",
] as const;

const BUILTIN_SUPPLEMENTAL_WORDS = [
  "goodbye", "goodbyes", "goodnight", "goodnights", "hello", "hellos", "hi", "hey",
  "bye", "byes", "okay", "ok", "yeah", "yep", "nope", "yay", "hooray", "whoops",
  "oops", "aha", "hmm", "mhm", "uh", "um", "online", "offline", "website", "websites",
  "webpage", "webpages", "email", "emails", "feedback", "dataset", "datasets",
  "chatbot", "chatbots", "app", "apps", "laptop", "laptops", "smartphone", "smartphones",
  "internet", "wifi", "math", "maths", "mom", "moms", "dad", "dads", "grandma",
  "grandmas", "grandpa", "grandpas", "kiddo", "kids", "pizza", "pizzas", "pasta",
  "taco", "tacos", "veggie", "veggies", "fridge", "tv", "undo", "redo", "login",
  "logout", "signup", "setup", "setups", "update", "updates", "updated", "updating",
  "upgrade", "upgrades", "upgraded", "reset", "resets", "resetting", "replay", "replays",
  "multiplayer", "scoreboard", "scoreboards", "leaderboard", "leaderboards", "playoff",
  "playoffs", "rematch", "tiebreaker", "checkmate", "stalemate", "castling", "enpassant",
  "weekend", "weekends", "bedtime", "storytime", "playtime", "daytime", "nighttime",
  "lunchtime", "dinnertime", "teammate", "teammates", "classmate", "classmates",
  "playmate", "playmates", "roommate", "roommates", "backyard", "treehouse", "boathouse",
  "lighthouse", "clocktower", "campsite", "campfire", "backpack", "backpacks",
  "notebook", "notebooks", "storybook", "storybooks", "crossword", "crosswords",
  "flashcard", "flashcards", "bookmark", "bookmarks",
] as const;

const KNOWN_PROPER_AND_CONTRACTIONS = new Set<string>([
  ...BUILTIN_SUPPLEMENTAL_WORDS,
  "lily", "sam", "clara", "arthur", "nana", "rose", "evelyn", "marcus", "maya", "leo",
  "tobias", "iris", "noah", "hannah", "chloe", "devon", "james", "scarlet", "mustard",
  "plum", "orion", "zork", "grue", "frobozz", "elvish",
  "im", "ive", "id", "ill", "youre", "youve", "youd", "youll", "hes", "shes", "its",
  "were", "weve", "wed", "well", "theyre", "theyve", "theyd", "theyll", "thats",
  "whats", "whos", "wheres", "heres", "theres", "lets", "dont", "doesnt", "didnt",
  "cant", "couldnt", "wouldnt", "shouldnt", "wont", "isnt", "arent", "wasnt", "werent",
  "hasnt", "havent", "hadnt",
]);

function readWordListAsset(filename: string): string[] {
  const here = dirname(fileURLToPath(import.meta.url));
  const candidatePaths = [
    resolve(here, filename),
    resolve(here, `../../games/${filename}`),
    resolve(here, `../../src/games/${filename}`),
  ];
  for (const p of candidatePaths) {
    if (existsSync(p)) {
      try {
        const out: string[] = [];
        for (const line of readFileSync(p, "utf-8").split(/\r?\n/)) {
          const w = line.trim().toLowerCase();
          if (w && !w.startsWith("#")) out.push(w);
        }
        if (out.length > 0) return out;
      } catch {
        // ignore
      }
    }
  }
  return [];
}

export class EnglishDictionary {
  private dictSet: Set<string> | null = null;
  private supplementalSet: Set<string> | null = null;
  private fakerSet: Set<string> | null = null;
  private runtimeExtras = new Set<string>();
  private hasSystemLexiconFlag = false;

  getSupplementalWords(): Set<string> {
    if (!this.supplementalSet) {
      const s = new Set<string>(BUILTIN_SUPPLEMENTAL_WORDS);
      for (const w of readWordListAsset("supplemental-dictionary.txt")) {
        s.add(w);
      }
      for (const w of this.runtimeExtras) {
        s.add(w);
      }
      this.supplementalSet = s;
    }
    return this.supplementalSet;
  }

  getFakerNames(): Set<string> {
    if (!this.fakerSet) {
      this.fakerSet = new Set<string>(readWordListAsset("faker-names.txt"));
    }
    return this.fakerSet;
  }

  addWords(words: Iterable<string>): void {
    for (const raw of words) {
      const w = String(raw || "").trim().toLowerCase();
      if (!w) continue;
      this.runtimeExtras.add(w);
      this.supplementalSet?.add(w);
      this.dictSet?.add(w);
    }
  }

  getWordsSet(): Set<string> {
    if (this.dictSet) return this.dictSet;
    const words = new Set<string>(KNOWN_PROPER_AND_CONTRACTIONS);
    for (const w of this.getSupplementalWords()) {
      words.add(w);
    }
    let sysCount = 0;
    for (const p of [...SYSTEM_DICTIONARY_PATHS, ...SYSTEM_CONNECTIVES_PATHS]) {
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
    this.hasSystemLexiconFlag = sysCount >= 5000;
    for (const nm of this.getFakerNames()) {
      words.add(nm);
    }
    this.dictSet = words;
    return words;
  }

  hasSystemLexicon(): boolean {
    this.getWordsSet();
    return this.hasSystemLexiconFlag;
  }

  isValidToken(rawTok: string, allowedExtra: Set<string> = new Set(), customDict?: Set<string>): boolean {
    const dict = customDict ?? this.getWordsSet();
    const supp = this.getSupplementalWords();
    const clean = rawTok.replace(/^'+|'+$/g, "").toLowerCase();
    if (!clean) return true;
    if (/^\d+$/.test(clean)) return true;
    if (allowedExtra.has(clean) || dict.has(clean) || supp.has(clean)) return true;
    const noApos = clean.replace(/'/g, "");
    if (dict.has(noApos) || supp.has(noApos) || KNOWN_PROPER_AND_CONTRACTIONS.has(noApos)) return true;

    for (const suf of ["'s", "'re", "'ve", "'ll", "'d", "'m"]) {
      if (clean.endsWith(suf)) {
        const stem = clean.slice(0, -suf.length);
        if (stem && (dict.has(stem) || supp.has(stem) || allowedExtra.has(stem))) return true;
      }
    }
    if (clean.endsWith("n't")) {
      const stem = clean.slice(0, -3);
      if (dict.has(stem) || supp.has(stem) || stem === "ca" || stem === "wo" || stem === "sha") return true;
    }

    if (!/^[a-z]+$/.test(clean)) return false;
    const hasWord = (w: string) => dict.has(w) || supp.has(w);
    if (clean.endsWith("ies") && clean.length > 4 && hasWord(clean.slice(0, -3) + "y")) return true;
    if (clean.endsWith("es") && clean.length > 3 && (hasWord(clean.slice(0, -2)) || hasWord(clean.slice(0, -1)))) return true;
    if (clean.endsWith("s") && clean.length > 2 && hasWord(clean.slice(0, -1))) return true;
    if (clean.endsWith("ied") && clean.length > 4 && hasWord(clean.slice(0, -3) + "y")) return true;
    if (clean.endsWith("ed") && clean.length > 3) {
      const s2 = clean.slice(0, -2);
      if (hasWord(s2) || hasWord(clean.slice(0, -1))) return true;
      if (s2.length >= 3 && s2[s2.length - 1] === s2[s2.length - 2] && hasWord(s2.slice(0, -1))) return true;
    }
    if (clean.endsWith("ing") && clean.length > 4) {
      const s3 = clean.slice(0, -3);
      if (hasWord(s3) || hasWord(s3 + "e")) return true;
      if (s3.length >= 3 && s3[s3.length - 1] === s3[s3.length - 2] && hasWord(s3.slice(0, -1))) return true;
    }
    if (clean.endsWith("er") && clean.length > 3 && (hasWord(clean.slice(0, -2)) || hasWord(clean.slice(0, -1)))) return true;
    if (clean.endsWith("est") && clean.length > 4 && (hasWord(clean.slice(0, -3)) || hasWord(clean.slice(0, -2)))) return true;
    if (clean.endsWith("ly") && clean.length > 3 && hasWord(clean.slice(0, -2))) return true;

    const fakerSet = this.getFakerNames();
    for (const csuf of FAKER_CITY_SUFFIXES) {
      if (clean.endsWith(csuf) && clean.length > csuf.length + 2) {
        const stem = clean.slice(0, -csuf.length);
        if (fakerSet.has(stem) || hasWord(stem)) return true;
      }
    }
    return false;
  }

  findOutOfDictionaryTokens(utterance: string, allowedContextText = ""): string[] {
    const dict = this.getWordsSet();
    if (!this.hasSystemLexiconFlag) return [];
    const allowed = new Set<string>();
    for (const m of (allowedContextText || "").match(/[A-Za-z0-9']+/g) || []) {
      const cl = m.replace(/^'+|'+$/g, "").toLowerCase();
      if (cl.length >= 2) allowed.add(cl);
    }
    const bad: string[] = [];
    const rawTokens = (utterance || "").replace(/\\e\[[^\]]*\]/g, " ").match(/[A-Za-z0-9']+/g) || [];
    for (const tok of rawTokens) {
      if (!this.isValidToken(tok, allowed, dict)) {
        const norm = tok.replace(/^'+|'+$/g, "");
        if (norm && !bad.includes(norm)) bad.push(norm);
      }
    }
    return bad;
  }
}

export const englishDictionary = new EnglishDictionary();

export function getSupplementalWordsSet(): Set<string> {
  return englishDictionary.getSupplementalWords();
}

export function addSupplementalWords(words: Iterable<string>): void {
  englishDictionary.addWords(words);
}

export function getFakerNamesSet(): Set<string> {
  return englishDictionary.getFakerNames();
}

export function hasSystemEnglishDictionary(): boolean {
  return englishDictionary.hasSystemLexicon();
}

export function getSystemDictionarySet(): Set<string> {
  return englishDictionary.getWordsSet();
}

export function isDictionaryValidToken(
  rawTok: string,
  dict: Set<string>,
  allowedExtra: Set<string>,
): boolean {
  return englishDictionary.isValidToken(rawTok, allowedExtra, dict);
}

export function findOutOfDictionaryTokens(
  utterance: string,
  allowedContextText = "",
): string[] {
  return englishDictionary.findOutOfDictionaryTokens(utterance, allowedContextText);
}
