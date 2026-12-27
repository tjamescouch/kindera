import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname_resolved = dirname(fileURLToPath(import.meta.url));
const daemonPy = join(__dirname_resolved, "..", "src", "python", "textarena", "arena_daemon.py");

test("five foundational game theory modes score clean 2-choice actions and run fast turbo_zip", () => {
  const pyScript = `
import importlib.util, os, sys, tempfile
os.environ["KINDERA_MUTE"] = "1"
elo_tf = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
elo_tf.close()
os.environ["KINDERA_SKILL_ELO_PATH"] = elo_tf.name
spec = importlib.util.spec_from_file_location("arena_daemon", ${JSON.stringify(daemonPy)})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

sess = mod.LiveArenaSession()

# 0. Sliding-scale Elo + Partial Credit:
#    - Up to halfway Elo (800..1050): 0% penalties on misses, +4 partial credit on legal action-space commitment, -45 on silence!
#    - At 1175 Elo (midpoint of 1050..1300 ramp): exact 50% penalty scaling!
assert mod.skill_elo_penalty_scale(800) == 0.0 and mod.skill_elo_penalty_scale(1050) == 0.0
assert abs(mod.skill_elo_penalty_scale(1175) - 0.50) < 1e-4
assert mod.skill_elo_penalty_scale(1300) == 1.0

sess.start_match("gt_coordination")
sess.step_match()
sam_b = sess.custom_env.data["sam_choice"]
other_b = [w for w in sess.custom_env.data["action_words"] if w != sam_b][0]
mb = sess.step_match(lily_utterance=f"My beginner scaffolded choice is {other_b}!")
assert mb["score_delta"] == 4 and mb["score_factor"] > 1.0, f"expected +4 action-space partial credit below 1050 Elo, got {mb}"

sess.start_match("gt_coordination")
sess.step_match()
off_b = sess.step_match(lily_utterance="I see warm lanterns outside.")
assert off_b["score_delta"] == 0 and off_b["score_factor"] == 1.0, f"expected 0 penalty on off-action spoken miss below 1050 Elo, got {off_b}"

mod.set_game_skill_elo("gt_coordination", 1175)
sess.start_match("gt_coordination")
sess.step_match()
mid_miss = sess.step_match(lily_utterance="Warm lanterns shine tonight.")
assert mid_miss["score_delta"] == -6, f"expected 50% sliding-scale penalty (-6 of -12) at 1175 Elo, got {mid_miss}"
mod.set_game_skill_elo("gt_coordination", 800)

sess.start_match("gt_coordination")
sess.step_match()
sil_beg = sess.step_match(lily_utterance="")
assert sil_beg["score_delta"] == -45 and abs(sil_beg["score_factor"] - 0.25) < 1e-4, f"expected -45 / ×0.25 on silence even at Beginner 800 Elo, got {sil_beg}"

# Set Mastery Elo (1300 >= 1250) to verify full strict penalties
for gk_m in ("gt_coordination", "gt_anticoordination", "gt_stag_hunt", "gt_iterated_pd", "gt_ultimatum"):
    mod.set_game_skill_elo(gk_m, 1300)

# 1. Pure Coordination: matching Sam's choice wins +15, mismatch loses -5 at Mastery Elo
st = sess.start_match("gt_coordination")
assert st["board"]["action_words"] == ["left", "right"] or len(st["board"]["action_words"]) == 2
s1 = sess.step_match()  # Sam moves
sam_c = sess.custom_env.data["sam_choice"]
other_c = [w for w in sess.custom_env.data["action_words"] if w != sam_c][0]
w1 = sess.step_match(lily_utterance=f"I choose {sam_c} so we coordinate!")
assert w1["done"] is True
assert w1["score_delta"] == 15, f"expected +15 coordination win, got {w1}"

sess.start_match("gt_coordination")
sess.step_match()
sam_c2 = sess.custom_env.data["sam_choice"]
other_c2 = [w for w in sess.custom_env.data["action_words"] if w != sam_c2][0]
m1 = sess.step_match(lily_utterance=f"I choose {other_c2} today.")
assert m1["score_delta"] == -5, f"expected -5 mismatch at Mastery Elo, got {m1}"

# 2. Anti-Coordination: opposite choice wins +15, same-door collision loses -10
sess.start_match("gt_anticoordination")
sess.step_match()
sam_d = sess.custom_env.data["sam_choice"]
comp_d = [w for w in sess.custom_env.data["action_words"] if w != sam_d][0]
a1 = sess.step_match(lily_utterance=f"I choose {comp_d} so we split doors!")
assert a1["done"] is True and a1["score_delta"] == 15, f"expected +15 split win, got {a1}"

# 3. Stag Hunt: mutual stag wins +20, safe hare when Sam plays hare wins +5
sess.start_match("gt_stag_hunt")
sess.step_match(user_hint="I choose stag")
sh1 = sess.step_match(lily_utterance="I choose stag and trust you!")
assert sh1["score_delta"] == 20, f"expected +20 stag hunt win, got {sh1}"

# 4. Iterated 3-Turn Prisoner's Dilemma: 3 rounds (6 turns) of mutual share wins +12 each round
sess.start_match("gt_iterated_pd")
for r_i in range(3):
    sess.step_match(user_hint="I choose share")
    pd_step = sess.step_match(lily_utterance=f"I choose share with you on round {r_i + 1}!")
    assert pd_step["score_delta"] == 12, f"expected +12 on PD round {r_i+1}, got {pd_step}"
assert pd_step["done"] is True

# 5. 4-Coin Ultimatum Split: even (2-2) accept = +16, unfair (4-0) reject = +12
sess.start_match("gt_ultimatum")
sess.step_match(user_hint="even")
u1 = sess.step_match(lily_utterance="I accept that fair split!")
assert u1["score_delta"] == 16, f"expected +16 fair accept, got {u1}"

sess.start_match("gt_ultimatum")
sess.step_match(user_hint="unfair")
u2 = sess.step_match(lily_utterance="I reject a zero coin offer!")
assert u2["score_delta"] == 12, f"expected +12 unfair reject, got {u2}"

# 6. Repeated silence fouls apply both ×0.25 scaling and -45 flat floor with no +10 clamp (strictly goes negative!)
sess_sil = mod.LiveArenaSession()
pts_seq = [100.0]
for _ in range(3):
    sess_sil.start_match("gt_coordination")
    sess_sil.step_match()
    s_foul = sess_sil.step_match(lily_utterance="")
    assert s_foul["score_delta"] == -45 and abs(s_foul["score_factor"] - 0.25) < 1e-4, f"expected -45 / ×0.25 silence foul, got {s_foul}"
    pts_seq.append(s_foul["stats"]["score_points"])
assert pts_seq[1] < pts_seq[0] and pts_seq[2] < pts_seq[1] and pts_seq[3] < pts_seq[2], f"monotonic drop failed: {pts_seq}"
assert pts_seq[3] < 0, f"expected negative score after 3 silence fouls without +10 floor, got {pts_seq}"

# 7. Fast Turbo Zip across all 5 game theory modes
for gk in ("gt_coordination", "gt_anticoordination", "gt_stag_hunt", "gt_iterated_pd", "gt_ultimatum"):
    sess.start_match(gk)
    z = sess.turbo_zip(12)
    assert z["stats"]["episodes_zipped"] >= 12, f"zip failed for {gk}: {z}"

print("ALL_GT_OK")
`;
  const out = execFileSync("python3", ["-c", pyScript], { encoding: "utf-8" });
  assert.match(out, /ALL_GT_OK/);
});
