import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import {
  addSupplementalWords,
  findOutOfDictionaryTokens,
  getSupplementalWordsSet,
  getSystemDictionarySet,
  hasSystemEnglishDictionary,
  isDictionaryValidToken,
} from "../src/games/dictionary-guard.js";

const __dirname_resolved = dirname(fileURLToPath(import.meta.url));
const daemonPy = join(__dirname_resolved, "..", "src", "python", "textarena", "arena_daemon.py");

test("encapsulated EnglishDictionary wrapper includes 'goodbye' and runtime additions", () => {
  const supp = getSupplementalWordsSet();
  assert.ok(supp.has("goodbye"), "expected supplemental dictionary to include 'goodbye'");
  assert.ok(supp.has("goodbyes"), "expected supplemental dictionary to include 'goodbyes'");
  const baseDict = getSystemDictionarySet();
  assert.ok(baseDict.has("goodbye"), "expected full dictionary set to include 'goodbye'");

  const allowed = new Set<string>();
  assert.equal(isDictionaryValidToken("Goodbye", baseDict, allowed), true);
  assert.equal(isDictionaryValidToken("goodbyes", baseDict, allowed), true);

  addSupplementalWords(["glintlantern"]);
  assert.equal(isDictionaryValidToken("Glintlantern", getSystemDictionarySet(), allowed), true);

  if (hasSystemEnglishDictionary()) {
    assert.deepEqual(findOutOfDictionaryTokens("Goodbye my friend, goodbyes are hard!"), []);
  }
});

test("Python dictionary_wrapper and Repeat First/Last/Any Word games grade single words accurately", () => {
  const pyScript = `
import importlib.util, os, sys, tempfile
os.environ["KINDERA_MUTE"] = "1"
elo_tf = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
elo_tf.close()
os.environ["KINDERA_SKILL_ELO_PATH"] = elo_tf.name
sys.path.insert(0, ${JSON.stringify(join(__dirname_resolved, "..", "src", "python", "textarena"))})
from dictionary_wrapper import english_dictionary

assert "goodbye" in english_dictionary.get_supplemental_words()
assert "goodbye" in english_dictionary.get_headwords()
assert english_dictionary.is_valid_token("Goodbye") is True
assert english_dictionary.is_valid_token("goodbyes") is True
assert english_dictionary.find_non_dictionary_tokens("Goodbye dear friend!") == []

spec = importlib.util.spec_from_file_location("arena_daemon", ${JSON.stringify(daemonPy)})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

sess = mod.LiveArenaSession()

# 0. Beginner Elo (<= 1050, default 800) waives negative penalties and awards +4 consolation prize on single valid English word ("pebble" = right count +2, right kind +2) while STILL enforcing -45 / ×0.25 on silence!
sess.start_match("repeat_any_word")
sess.step_match(user_hint="Bright lanterns guided our boat.")
beg_miss = sess.step_match(lily_utterance="pebble")
assert beg_miss["score_delta"] == 4 and beg_miss["score_factor"] > 1.0, f"expected +4 single-word consolation prize below 1050 Elo, got {beg_miss}"
assert beg_miss.get("target_text"), f"expected positive teacher target_text on consolation turn, got {beg_miss}"

sess.start_match("repeat_any_word")
sess.step_match(user_hint="Bright lanterns guided our boat.")
beg_sil = sess.step_match(lily_utterance="")
assert beg_sil["score_delta"] == -45 and abs(beg_sil["score_factor"] - 0.25) < 1e-4, f"expected -45 / ×0.25 silence foul even at Beginner Elo, got {beg_sil}"

# Raise Elo to Mastery (>= 1250) to verify progressive graduation turns full strict penalties back on (with +4 consolation cushioning on single valid English words!)
for gk_m in ("repeat_first_word", "repeat_last_word", "repeat_any_word"):
    mod.set_game_skill_elo(gk_m, 1300)

# 1. Repeat First Word (at Mastery 1300 Elo)
sess.start_match("repeat_first_word")
sess.step_match(user_hint="Goodbye quiet little harbor.")
w_ok = sess.step_match(lily_utterance="goodbye")
assert w_ok["done"] is True and w_ok["score_delta"] == 12, f"expected +12 on exact first word, got {w_ok}"

sess.start_match("repeat_first_word")
sess.step_match(user_hint="Goodbye quiet little harbor.")
w_pos = sess.step_match(lily_utterance="harbor")
assert w_pos["score_delta"] == -4, f"expected -4 (-8 cushioned by +4 single-word consolation) wrong position at Mastery Elo, got {w_pos}"

sess.start_match("repeat_first_word")
sess.step_match(user_hint="Goodbye quiet little harbor.")
w_parrot = sess.step_match(lily_utterance="Goodbye quiet little harbor.")
assert w_parrot["score_delta"] == -8, f"expected -8 whole-sentence parrot penalty at Mastery Elo, got {w_parrot}"

# 2. Repeat Last Word (at Mastery 1300 Elo)
sess.start_match("repeat_last_word")
sess.step_match(user_hint="Two brave owls said goodbye.")
l_ok = sess.step_match(lily_utterance="goodbye")
assert l_ok["done"] is True and l_ok["score_delta"] == 12, f"expected +12 on exact last word, got {l_ok}"

sess.start_match("repeat_last_word")
sess.step_match(user_hint="Two brave owls said goodbye.")
l_wrong = sess.step_match(lily_utterance="Two")
assert l_wrong["score_delta"] == -4, f"expected -4 (-8 cushioned by +4 single-word consolation) wrong position on last word at Mastery Elo, got {l_wrong}"

# 3. Repeat Any Word (at Mastery 1300 Elo)
sess.start_match("repeat_any_word")
sess.step_match(user_hint="Bright lanterns guided our boat.")
a_ok = sess.step_match(lily_utterance="guided")
assert a_ok["done"] is True and a_ok["score_delta"] == 12, f"expected +12 on valid any word, got {a_ok}"

sess.start_match("repeat_any_word")
sess.step_match(user_hint="Bright lanterns guided our boat.")
a_miss = sess.step_match(lily_utterance="compass")
assert a_miss["score_delta"] == -8, f"expected -8 (-12 cushioned by +4 single-word consolation) outside sentence at Mastery Elo, got {a_miss}"

# 4. Turbo Zip across all 3 new simple games
for gk in ("repeat_first_word", "repeat_last_word", "repeat_any_word"):
    sess.start_match(gk)
    z = sess.turbo_zip(10)
    assert z["stats"]["episodes_zipped"] >= 10, f"zip failed for {gk}: {z}"

os.unlink(elo_tf.name)
print("REPEAT_WORDS_AND_DICT_OK")
`;
  const out = execFileSync("python3", ["-c", pyScript], { encoding: "utf-8" });
  assert.match(out, /REPEAT_WORDS_AND_DICT_OK/);
});
