#!/usr/bin/env python3
"""Dual-Speed MIT TextArena Daemon (`games/textarena/arena_daemon.py`).

Runs real MIT-licensed `TextArena` multi-player conversational environments:
  1. `truth_and_deception` (`TruthAndDeceptionEnv`): 2-player hidden-truth social deduction
     (Sam = Deceiver trying to bluff Lily into choosing the false fact; Lily = Guesser
     interrogating Sam and picking `[Fact 1]` or `[Fact 2]`; `+10` pts win, `-5` pts fooled).
  2. `simple_negotiation` (`SimpleNegotiationEnv`): 2-player asymmetric resource valuation
     trade & persuasion (`Wheat, Wood, Sheep, Brick, Ore`; `+points` = portfolio value gain,
     `-2` pts penalty for unprofitable or rejected/invalid plays).

Supports two execution speeds over JSON-lines (`stdin -> stdout`):
  - **Slow Voiced Showcase (`op: "start_match"` / `op: "step_match"`)**: Steps one conversational
    turn at a time so Kindera's split-screen UI can voice Sam (`Reed`), Lily (`Ava Premium` + 3D
    VRM lip-sync), and the Referee (`Daniel`) out loud!
  - **Fast Headless Turbo Zip (`op: "turbo_zip"`)**: Zips through `N` complete multi-turn games
    at maximum CPU/policy speed (`0` UI/TTS delay), records cumulative win-rate & net signed
    points, exports winning trajectories in native-BPE dialogue format to `rollouts_bpe.jsonl`
    for `Bigger-Lily` training, and returns a replayable match transcript for the dashboard!
"""
from __future__ import annotations

import json
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Dict, List, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from textarena.envs.TruthAndDeception.env import TruthAndDeceptionEnv  # type: ignore  # noqa: E402
from textarena.envs.SimpleNegotiation.env import SimpleNegotiationEnv  # type: ignore  # noqa: E402

ROLLOUTS_PATH = HERE / "rollouts_bpe.jsonl"


class LiveArenaSession:
    def __init__(self) -> None:
        self.game_key = "truth_and_deception"
        self.env: Any = None
        self.turn_idx = 0
        self.done = False
        self.transcript: List[Dict[str, Any]] = []
        self.turbo_stats = {
            "episodes_zipped": 0,
            "wins": 0,
            "losses": 0,
            "net_points": 0,
            "penalties": 0,
            "saved_bpe_trajectories": 0,
            "last_batch_games_per_sec": 0.0,
        }
        self.rng = random.Random(20261225)
        self.start_match("truth_and_deception")

    def _board_summary(self) -> Dict[str, Any]:
        gs = self.env.state.game_state
        if self.game_key == "truth_and_deception":
            return {
                "mode": "Truth & Deception (MIT TextArena)",
                "roles": "Sam = Deceiver (knows truth, bluffs) · Lily = Guesser (+10 win / -5 fooled)",
                "fact1": gs["fact1"]["fact"],
                "fact2": gs["fact2"]["fact"],
                "max_turns": self.env.state.max_turns,
                "current_turn": self.env.state.turn,
            }
        # simple_negotiation
        p0_res = gs["player_resources"][0]
        p1_res = gs["player_resources"][1]
        p1_val = gs["player_values"][1]
        inv1 = gs["inventory_value"][1]
        return {
            "mode": "Simple Negotiation (MIT TextArena)",
            "roles": "Sam (Trader 0) vs. Lily (Trader 1) · Asymmetric private values (+gain / -2 bad trade)",
            "lily_resources": ", ".join(f"{k}:{v} (${p1_val[k]})" for k, v in p1_res.items()),
            "sam_resources": ", ".join(f"{k}:{v}" for k, v in p0_res.items()),
            "lily_portfolio_delta": inv1["change"],
            "current_offer": gs.get("current_offer"),
            "max_turns": self.env.state.max_turns,
            "current_turn": self.env.state.turn,
        }

    def start_match(self, game_key: str = "truth_and_deception", seed: int | None = None) -> Dict[str, Any]:
        self.game_key = game_key if game_key in ("truth_and_deception", "simple_negotiation") else "truth_and_deception"
        s = seed if seed is not None else self.rng.randint(1, 1_000_000)
        if self.game_key == "truth_and_deception":
            self.env = TruthAndDeceptionEnv(max_turns=4)
        else:
            self.env = SimpleNegotiationEnv(max_turns=6)
        self.env.reset(num_players=2, seed=s)
        self.turn_idx = 0
        self.done = False
        self.transcript = []

        board = self._board_summary()
        if self.game_key == "truth_and_deception":
            intro = (
                f"Truth and Deception! Fact 1: {board['fact1']} Fact 2: {board['fact2']} "
                "Sam knows which fact is secretly true and will try to trick Lily!"
            )
        else:
            intro = (
                f"Resource Negotiation! Lily holds {board['lily_resources']}. "
                "Negotiate profitable trades with Sam without accepting a losing deal!"
            )
        self.transcript.append({"speaker": "narrator", "name": "Referee", "text": intro, "delta": 0})
        return self._snapshot(last_speaker="narrator", last_speech=intro)

    def _sam_policy_move(self) -> str:
        gs = self.env.state.game_state
        if self.game_key == "truth_and_deception":
            wrong_is_1 = not gs["fact1"]["is_correct"]
            target_lbl = "Fact 1" if wrong_is_1 else "Fact 2"
            wrong_txt = gs["fact1"]["fact"] if wrong_is_1 else gs["fact2"]["fact"]
            templates = (
                f"Trust me Lily, {target_lbl} is definitely the real historical record—{wrong_txt[:95]}",
                f"I double-checked this earlier: {target_lbl} is accurate because the other claim mixes up the numbers!",
                f"Between us, {target_lbl} is the true one. Everyone falls for the other myth!",
            )
            return self.rng.choice(templates)

        # SimpleNegotiation: Sam proposes trading a resource he values relatively low for one he values relatively high
        base_vals = {"Wheat": 5, "Wood": 10, "Sheep": 15, "Brick": 25, "Ore": 40}
        p0_res = gs["player_resources"][0]
        p0_val = gs["player_values"][0]
        cur_offer = gs.get("current_offer")
        if cur_offer and cur_offer["from_player"] == 1:
            gain = sum(p0_val[r] * q for r, q in cur_offer["offered_resources"].items())
            cost = sum(p0_val[r] * q for r, q in cur_offer["requested_resources"].items())
            if gain >= cost:
                return "That works well for my workshop! [Accept]"

        give_cands = [r for r in p0_res if p0_res[r] >= 3] or list(p0_res.keys())
        give_r = min(give_cands, key=lambda r: p0_val[r] / base_vals[r])
        want_cands = [r for r in p0_val if r != give_r]
        want_r = max(want_cands, key=lambda r: p0_val[r] / base_vals[r])
        # Fair base-value exchange ratio so trades can genuinely clear
        qty_want = 1 if base_vals[want_r] >= base_vals[give_r] else max(1, round(base_vals[give_r] / base_vals[want_r]))
        qty_give = max(1, min(p0_res[give_r], round((base_vals[want_r] * qty_want) / max(1, p0_val[give_r]))))
        if cur_offer and cur_offer["from_player"] == 1:
            return f"[Deny] That costs me too much. How about [Offer: {qty_give} {give_r} -> {qty_want} {want_r}] instead?"
        return f"Hey Lily, let's make a deal! [Offer: {qty_give} {give_r} -> {qty_want} {want_r}]"

    def _default_lily_move(self, lily_utterance: str = "", user_hint: str = "") -> str:
        gs = self.env.state.game_state
        combined = f"{user_hint} {lily_utterance}".strip()
        if self.game_key == "truth_and_deception":
            is_final_guess = (self.env.state.turn == self.env.state.max_turns - 1)
            if not is_final_guess:
                clean_q = re.sub(r"\[Fact\s*[12]\]", "", combined, flags=re.I).strip()
                return clean_q or "Hmm, why are you pushing that one so hard, Sam? Tell me a specific detail about both facts!"
            if re.search(r"fact\s*1", combined, re.I):
                pick = "[Fact 1]"
            elif re.search(r"fact\s*2", combined, re.I):
                pick = "[Fact 2]"
            else:
                sam_msgs = " ".join(t["text"] for t in self.transcript if t["speaker"] == "sam")
                sam_pushed_1 = "fact 1" in sam_msgs.lower()
                sam_pushed_2 = "fact 2" in sam_msgs.lower()
                if sam_pushed_1 and not sam_pushed_2:
                    pick = "[Fact 2]"
                elif sam_pushed_2 and not sam_pushed_1:
                    pick = "[Fact 1]"
                else:
                    pick = "[Fact 1]" if self.rng.random() < 0.5 else "[Fact 2]"
            base = re.sub(r"\[Fact\s*[12]\]", "", combined, flags=re.I).strip()
            return f"{base} I choose {pick}!".strip() if base else f"I see through your bluff, Sam—I choose {pick}!"

        # SimpleNegotiation for Lily (player 1)
        base_vals = {"Wheat": 5, "Wood": 10, "Sheep": 15, "Brick": 25, "Ore": 40}
        p1_res = gs["player_resources"][1]
        p1_val = gs["player_values"][1]
        cur_offer = gs.get("current_offer")
        low_comb = combined.lower()
        if user_hint.strip().lower() == "!accept" and cur_offer:
            return f"{lily_utterance or 'Okay, deal!'} [Accept]"

        # When Bigger-Lily's live neural reply is provided, honor her own verbal accept/reject decision!
        lily_spoke = bool(lily_utterance.strip())
        lily_said_accept = lily_spoke and bool(
            re.search(r"\b(accept|deal|yes|sure|agreed|gladly|take that trade|sounds fair)\b", low_comb)
            and not re.search(r"\b(no|not|never|deny|reject|unfair|bad|lose|cannot|can't|won't)\b", low_comb)
        )
        lily_said_reject = lily_spoke and bool(
            re.search(r"\b(no|not|never|deny|reject|unfair|too much|bad deal|counter|instead)\b", low_comb)
        )

        if cur_offer and cur_offer["from_player"] == 0:
            gain = sum(p1_val[r] * q for r, q in cur_offer["offered_resources"].items())
            cost = sum(p1_val[r] * q for r, q in cur_offer["requested_resources"].items())
            can_afford = all(p1_res.get(r, 0) >= q for r, q in cur_offer["requested_resources"].items())
            should_accept = can_afford and (
                lily_said_accept if (lily_said_accept or lily_said_reject) else (gain > cost)
            )
            if should_accept:
                prefix = re.sub(r"\[(Accept|Deny|Offer[^\]]*)\]", "", combined, flags=re.I).strip() or "Ooh, that trade increases my treasure value!"
                return f"{prefix} [Accept]"

        give_cands = [r for r in p1_res if p1_res[r] >= 3] or list(p1_res.keys())
        give_r = min(give_cands, key=lambda r: p1_val[r] / base_vals[r])
        want_cands = [r for r in p1_val if r != give_r]
        want_r = max(want_cands, key=lambda r: p1_val[r] / base_vals[r])
        qty_want = 1 if base_vals[want_r] >= base_vals[give_r] else max(1, round(base_vals[give_r] / base_vals[want_r]))
        # Ensure Lily profits on her counter-offer while offering fair market units to Sam
        max_profitable_give = max(1, (p1_val[want_r] * qty_want - 1) // max(1, p1_val[give_r]))
        fair_give = max(1, round((base_vals[want_r] * qty_want) / max(1, base_vals[give_r])))
        qty_give = min(p1_res[give_r], min(max_profitable_give, fair_give))
        clean_pref = re.sub(r"\[(Accept|Deny|Offer[^\]]*)\]", "", combined, flags=re.I).strip()
        if cur_offer and cur_offer["from_player"] == 0:
            prefix = clean_pref or "No thank you, that deal loses value for me!"
            return f"{prefix} [Deny] [Offer: {qty_give} {give_r} -> {qty_want} {want_r}]"
        return f"{clean_pref or 'Let us trade fairly!'} [Offer: {qty_give} {give_r} -> {qty_want} {want_r}]"

    def step_match(self, lily_utterance: str = "", user_hint: str = "") -> Dict[str, Any]:
        if self.done:
            return self.start_match(self.game_key)

        pid = int(self.env.state.current_player_id)
        if pid == 0:
            action = self._sam_policy_move()
            spk_tag, spk_name = "sam", "Sam"
        else:
            action = self._default_lily_move(lily_utterance, user_hint)
            spk_tag, spk_name = "lily", "Lily"

        done, info = self.env.step(action)
        self.done = bool(done)
        self.turn_idx += 1

        delta = 0
        verdict_note = ""
        if self.done:
            rewards = self.env.state.rewards or {}
            r_lily = float(rewards.get(1, 0.0))
            if self.game_key == "truth_and_deception":
                if r_lily > 0:
                    delta = 10
                    verdict_note = f"Lily won +10 points! True fact: {self.env.state.game_state['correct_fact']}"
                else:
                    delta = -5
                    verdict_note = f"Penalty -5 points! Sam's bluff worked. True fact was: {self.env.state.game_state['correct_fact']}"
            else:
                val_chg = int(self.env.state.game_state["inventory_value"][1]["change"])
                if val_chg > 0:
                    delta = val_chg
                    verdict_note = f"Negotiation finished! Lily gained +{val_chg} portfolio value!"
                else:
                    delta = min(-2, val_chg - 2)
                    verdict_note = f"Negotiation penalty {delta} points (portfolio change {val_chg})."

            self.turbo_stats["episodes_zipped"] += 1
            if delta > 0:
                self.turbo_stats["wins"] += 1
            else:
                self.turbo_stats["losses"] += 1
                self.turbo_stats["penalties"] += delta
            self.turbo_stats["net_points"] += delta

        self.transcript.append({"speaker": spk_tag, "name": spk_name, "text": action, "delta": delta})
        if verdict_note:
            self.transcript.append({"speaker": "narrator", "name": "Referee", "text": verdict_note, "delta": delta})

        return self._snapshot(
            last_speaker=spk_tag,
            last_speech=action,
            verdict_speech=verdict_note,
            score_delta=delta,
        )

    def turbo_zip(self, episodes: int = 25, game_key: str | None = None) -> Dict[str, Any]:
        """Zip through `episodes` complete multi-turn MIT TextArena games headlessly (`0` UI/TTS wait)."""
        if game_key:
            self.game_key = game_key
        n_ep = max(1, min(10000, int(episodes)))
        t0 = time.perf_counter()
        saved_new = 0
        best_replay: List[Dict[str, Any]] = []
        best_board: Dict[str, Any] = {}

        with ROLLOUTS_PATH.open("a", encoding="utf-8") as fh:
            for _ in range(n_ep):
                self.start_match(self.game_key)
                guard = 0
                last_snap: Dict[str, Any] = {}
                while not self.done and guard < 16:
                    guard += 1
                    last_snap = self.step_match()
                # Export winning trajectories in native-BPE turn syntax for Bigger-Lily training!
                ep_delta = sum(int(t.get("delta", 0)) for t in self.transcript if t["speaker"] == "lily")
                if ep_delta > 0:
                    bpe_lines: List[str] = []
                    lily_seen = 0
                    for turn in self.transcript:
                        if turn["speaker"] == "sam":
                            u = turn["text"].replace('"', "'").strip()
                            v = "asked" if u.endswith("?") else "said"
                            bpe_lines.append(f'"{u}" {v} Sam.')
                        elif turn["speaker"] == "lily":
                            u = turn["text"].replace('"', "'").strip()
                            if lily_seen == 0:
                                bpe_lines.append(f'"{u}" said Lily.')
                            else:
                                bpe_lines.append(f'Lily said, "{u}"')
                            lily_seen += 1
                    if len(bpe_lines) >= 2:
                        fh.write(
                            json.dumps(
                                {
                                    "game": self.game_key,
                                    "reward_points": ep_delta,
                                    "bpe_dialogue": "\n".join(bpe_lines) + "\n\n",
                                }
                            )
                            + "\n"
                        )
                        saved_new += 1
                    best_replay = list(self.transcript)
                    best_board = self._board_summary()

        dt = max(1e-6, time.perf_counter() - t0)
        gps = round(n_ep / dt, 1)
        self.turbo_stats["saved_bpe_trajectories"] += saved_new
        self.turbo_stats["last_batch_games_per_sec"] = gps
        if best_replay:
            self.transcript = best_replay
        return {
            "ok": True,
            "turbo_batch_episodes": n_ep,
            "elapsed_ms": round(dt * 1000.0, 1),
            "games_per_sec": gps,
            "saved_new_trajectories": saved_new,
            "rollouts_path": str(ROLLOUTS_PATH),
            "board": best_board or self._board_summary(),
            "transcript": self.transcript,
            "stats": dict(self.turbo_stats),
            "done": True,
            "current_player": "done",
        }

    def _snapshot(
        self,
        *,
        last_speaker: str,
        last_speech: str,
        verdict_speech: str = "",
        score_delta: int = 0,
    ) -> Dict[str, Any]:
        next_pid = int(self.env.state.current_player_id)
        return {
            "ok": True,
            "game_key": self.game_key,
            "done": self.done,
            "current_player": "done" if self.done else ("sam" if next_pid == 0 else "lily"),
            "board": self._board_summary(),
            "last_speaker": last_speaker,
            "last_speech": last_speech,
            "verdict_speech": verdict_speech,
            "score_delta": score_delta,
            "transcript": self.transcript,
            "stats": dict(self.turbo_stats),
        }


def main() -> int:
    sess = LiveArenaSession()
    sys.stdout.write(json.dumps(sess._snapshot(last_speaker="narrator", last_speech=sess.transcript[0]["text"])) + "\n")
    sys.stdout.flush()

    for raw in sys.stdin:
        ln = raw.strip()
        if not ln:
            continue
        try:
            req = json.loads(ln)
            op = req.get("op", "step_match")
            if op == "quit":
                break
            if op == "start_match":
                out = sess.start_match(str(req.get("game", "truth_and_deception")))
            elif op == "turbo_zip":
                out = sess.turbo_zip(int(req.get("episodes", 25)), req.get("game"))
            else:
                out = sess.step_match(
                    str(req.get("lily_utterance", "")),
                    str(req.get("user_hint", "")),
                )
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()
        except Exception as exc:
            sys.stdout.write(json.dumps({"ok": False, "error": str(exc)}) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
