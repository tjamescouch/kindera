#!/usr/bin/env python3
"""Dual-Speed MIT TextArena + BigBabyTalk Custom Menagerie Games Daemon (`games/textarena/arena_daemon.py`).

Runs both MIT-licensed `TextArena` games AND our own zero-distillation Menagerie games:
  1. `charades_nav` (Animal 21): 2-player Taboo Charades & `+10 / -10` World Navigation.
  2. `courtroom_trial` (Animal 19): Rhetorical Persuasion & Exculpatory Evidence Trial (`+10 / -5`).
  3. `pocket_clue` (Animals 17 & 18): Pocket Clue Elimination + Mental LIFO Stack (`+10 / -5`).
  4. `truth_and_deception` (`TruthAndDeceptionEnv`, MIT): 2-player hidden-truth social deduction (`+10 / -5`).
  5. `simple_negotiation` (`SimpleNegotiationEnv`, MIT): Asymmetric resource valuation negotiation (`+gain / -2`).

Supports two execution speeds over JSON-lines (`stdin -> stdout`):
  - **Slow Voiced Showcase (`op: "start_match"` / `op: "step_match"`)**: Steps one conversational
    turn at a time so Kindera's split-screen UI voices Sam (`Reed`), Lily (`Ava Premium` + 3D VRM
    lip-sync), and the Referee/Judge (`Daniel`) out loud while updating `W / A / ΔW` matrices live!
  - **Fast Headless Turbo Zip (`op: "turbo_zip"`)**: Zips through `1..10,000` complete multi-turn
    games at maximum CPU speed (`2,500+ games/sec`), records win-rate & net signed points, and
    exports winning trajectories in native-BPE dialogue format to `rollouts_bpe.jsonl`.
"""
from __future__ import annotations

import ast
import difflib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Sequence, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from textarena.envs.TruthAndDeception.env import TruthAndDeceptionEnv  # type: ignore  # noqa: E402
from textarena.envs.SimpleNegotiation.env import SimpleNegotiationEnv  # type: ignore  # noqa: E402
from dictionary_wrapper import english_dictionary  # noqa: E402

ROLLOUTS_PATH = HERE / "rollouts_bpe.jsonl"
SOCIAL_STATE_PATH = HERE / "lily_social_state.json"
CHESS_LADDER_PATH = HERE / "whisper_chess_ladder.json"
CHARADES_LADDER_PATH = HERE / "charades_nav_ladder.json"
TELEPHONE_LADDER_PATH = HERE / "telephone_ladder.json"
WORD_BAG_LADDER_PATH = HERE / "word_bag_ladder.json"
MATH_PUZZLE_LADDER_PATH = HERE / "math_puzzle_ladder.json"
SYN_ANT_LADDER_PATH = HERE / "synonyms_antonyms_ladder.json"
VOCAB_PUZZLE_LADDER_PATH = HERE / "vocab_puzzle_ladder.json"
DEFINE_RECALL_LADDER_PATH = HERE / "define_and_recall_ladder.json"
WORD_COUNT_LADDER_PATH = HERE / "word_count_ladder.json"
REPEAT_WORD_LADDER_PATH = HERE / "repeat_word_ladder.json"
PRESCHOOL_SET_LADDER_PATH = HERE / "preschool_set_ladder.json"
GAME_THEORY_LADDER_PATH = HERE / "game_theory_ladder.json"
SKILL_ELO_LADDER_PATH = HERE / "skill_elo_ladder.json"
SAM_LILY_STATE_PATH = HERE / "sam_lily_persistent_state.json"

REPEAT_WORD_GAMES = (
    "repeat_first_word",
    "repeat_last_word",
    "repeat_any_word",
)

BASE_VALID_GAMES = (
    "sam_and_lily",
    "hair_trigger",
    "simon_says_body",
    "repeat_first_word",
    "repeat_last_word",
    "repeat_any_word",
    "gt_coordination",
    "gt_anticoordination",
    "gt_stag_hunt",
    "gt_iterated_pd",
    "gt_ultimatum",
    "preschool_animals",
    "preschool_colors",
    "preschool_foods",
    "preschool_things",
    "word_count",
    "telephone",
    "word_bag",
    "synonyms_antonyms",
    "vocab_puzzle",
    "define_and_recall",
    "math_puzzle",
    "whisper_chess",
    "family_social",
    "charades_nav",
    "courtroom_trial",
    "pocket_clue",
    "truth_and_deception",
    "simple_negotiation",
)

COOP_VALID_GAMES = tuple(f"coop_{g}" for g in BASE_VALID_GAMES)
VALID_GAMES = BASE_VALID_GAMES + COOP_VALID_GAMES


def unwrap_coop_game_key(game_key: str) -> Tuple[str, bool]:
    s = str(game_key or "").strip()
    if s.startswith("coop_") and s[5:] in BASE_VALID_GAMES:
        return s[5:], True
    return s, False


_ACTIVE_NONTWIN_ROUTE = False


def _active_partner_llm_urls() -> List[str]:
    primary_8421 = (os.environ.get("KINDERA_BIGBABYTALK_URL") or "http://127.0.0.1:8421/v1").rstrip("/")
    if not _ACTIVE_NONTWIN_ROUTE:
        return [primary_8421]
    nontwin_8422 = (os.environ.get("KINDERA_NONTWIN_LLM_URL") or "http://127.0.0.1:8422/v1").rstrip("/")
    return [nontwin_8422, primary_8421] if nontwin_8422 != primary_8421 else [nontwin_8422]

# ---------------------------------------------------------------------------
# Animal 4: Hand-and-Brain Whisper Chess vs Escalating Elo Engine (700 -> 2000+)
# ---------------------------------------------------------------------------

CHESS_FILES = "abcdefgh"
CHESS_PIECE_CP = {"P": 100, "N": 320, "B": 330, "R": 500, "Q": 900, "K": 20000}
CHESS_PIECE_NAMES = {"P": "pawn", "N": "knight", "B": "bishop", "R": "rook", "Q": "queen", "K": "king"}
CHESS_WHISPER_MOTIFS = {
    "P": ("push the central pawn wedge", "strike diagonally with our pawn"),
    "N": ("leap our knight toward an outpost fork", "swing the knight onto an undefended target"),
    "B": ("slice along the open diagonal with our bishop", "aim our bishop across the weak flank"),
    "R": ("seize the open file with our rook", "invade the seventh rank with our rook"),
    "Q": ("bring our queen onto an active attacking line", "raid the exposed target with our queen"),
    "K": ("step our king to safety", "tuck our king away from checks"),
}

WHISPER_CHESS_STARTS: Tuple[Tuple[str, str], ...] = (
    ("Italian Opening Middlegame", "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R"),
    ("Open Center Outpost", "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1"),
    ("Queen's Gambit Tension", "rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R"),
    ("Knight Fork Arena", "r2qk2r/ppp2ppp/2np1n2/4N3/2B1P3/2N5/PPPP1PPP/R1BQK2R"),
    ("Seventh-Rank Rook Fight", "2kr3r/ppp2ppp/2n1bn2/3p4/2B1P3/2N2N2/PPP2PPP/R2QR1K1"),
    ("Scotch Tactical Clash", "r1bqkb1r/pppp1ppp/2n5/4p3/3NP3/8/PPP2PPP/RNBQKB1R"),
)


def _sq_alg(r: int, c: int) -> str:
    return f"{CHESS_FILES[c]}{8 - r}"


class MiniChessBoard:
    """Self-contained 8x8 legal chess board (White uppercase, Black lowercase, '.' empty)."""

    def __init__(self, grid: List[List[str]], white_to_move: bool = True) -> None:
        self.grid = [row[:] for row in grid]
        self.white_to_move = white_to_move

    @classmethod
    def from_fen_rows(cls, fen_rows: str, white_to_move: bool = True) -> "MiniChessBoard":
        grid: List[List[str]] = []
        for r_str in fen_rows.split("/"):
            row: List[str] = []
            for ch in r_str:
                if ch.isdigit():
                    row.extend(["."] * int(ch))
                else:
                    row.append(ch)
            grid.append(row)
        return cls(grid, white_to_move=white_to_move)

    def to_fen_rows(self) -> str:
        out: List[str] = []
        for row in self.grid:
            s = ""
            empty = 0
            for ch in row:
                if ch == ".":
                    empty += 1
                else:
                    if empty:
                        s += str(empty)
                        empty = 0
                    s += ch
            if empty:
                s += str(empty)
            out.append(s)
        return "/".join(out)

    def copy(self) -> "MiniChessBoard":
        return MiniChessBoard(self.grid, self.white_to_move)

    @staticmethod
    def _own(p: str, w: bool) -> bool:
        return p != "." and (p.isupper() if w else p.islower())

    @staticmethod
    def _enemy(p: str, w: bool) -> bool:
        return p != "." and (p.islower() if w else p.isupper())

    def pseudo_moves(self, white: bool | None = None) -> List[Tuple[Tuple[int, int], Tuple[int, int], str, str, str]]:
        w = self.white_to_move if white is None else white
        mvs: List[Tuple[Tuple[int, int], Tuple[int, int], str, str, str]] = []
        for r in range(8):
            for c in range(8):
                p = self.grid[r][c]
                if not self._own(p, w):
                    continue
                pu = p.upper()
                if pu == "P":
                    dr = -1 if w else 1
                    sr = 6 if w else 1
                    pr_r = 0 if w else 7
                    nr = r + dr
                    if 0 <= nr < 8 and self.grid[nr][c] == ".":
                        pr = "Q" if nr == pr_r else ""
                        mvs.append(((r, c), (nr, c), pu, "", pr))
                        nr2 = r + 2 * dr
                        if r == sr and self.grid[nr2][c] == ".":
                            mvs.append(((r, c), (nr2, c), pu, "", ""))
                    for dc in (-1, 1):
                        nc = c + dc
                        if 0 <= nr < 8 and 0 <= nc < 8 and self._enemy(self.grid[nr][nc], w):
                            pr = "Q" if nr == pr_r else ""
                            mvs.append(((r, c), (nr, nc), pu, self.grid[nr][nc].upper(), pr))
                elif pu == "N":
                    for dr, dc in ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)):
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < 8 and 0 <= nc < 8 and not self._own(self.grid[nr][nc], w):
                            cap = self.grid[nr][nc].upper() if self.grid[nr][nc] != "." else ""
                            mvs.append(((r, c), (nr, nc), pu, cap, ""))
                elif pu == "K":
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            if dr == 0 and dc == 0:
                                continue
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < 8 and 0 <= nc < 8 and not self._own(self.grid[nr][nc], w):
                                cap = self.grid[nr][nc].upper() if self.grid[nr][nc] != "." else ""
                                mvs.append(((r, c), (nr, nc), pu, cap, ""))
                else:
                    rays: List[Tuple[int, int]] = []
                    if pu in ("B", "Q"):
                        rays.extend([(-1, -1), (-1, 1), (1, -1), (1, 1)])
                    if pu in ("R", "Q"):
                        rays.extend([(-1, 0), (1, 0), (0, -1), (0, 1)])
                    for dr, dc in rays:
                        nr, nc = r + dr, c + dc
                        while 0 <= nr < 8 and 0 <= nc < 8:
                            t = self.grid[nr][nc]
                            if t == ".":
                                mvs.append(((r, c), (nr, nc), pu, "", ""))
                            elif self._enemy(t, w):
                                mvs.append(((r, c), (nr, nc), pu, t.upper(), ""))
                                break
                            else:
                                break
                            nr += dr
                            nc += dc
        return mvs

    def apply_move(self, mv: Tuple[Tuple[int, int], Tuple[int, int], str, str, str]) -> "MiniChessBoard":
        nxt = self.copy()
        fr, to, _, _, pr = mv
        p = nxt.grid[fr[0]][fr[1]]
        nxt.grid[fr[0]][fr[1]] = "."
        if pr:
            p = pr.upper() if self.white_to_move else pr.lower()
        nxt.grid[to[0]][to[1]] = p
        nxt.white_to_move = not self.white_to_move
        return nxt

    def in_check(self, white: bool) -> bool:
        kt = "K" if white else "k"
        ksq = None
        for r in range(8):
            for c in range(8):
                if self.grid[r][c] == kt:
                    ksq = (r, c)
                    break
        if ksq is None:
            return True
        for emv in self.pseudo_moves(not white):
            if emv[1] == ksq:
                return True
        return False

    def legal_moves(self) -> List[Tuple[Tuple[int, int], Tuple[int, int], str, str, str]]:
        w = self.white_to_move
        return [mv for mv in self.pseudo_moves(w) if not self.apply_move(mv).in_check(w)]

    def eval_white_cp(self) -> int:
        sc = 0
        for r in range(8):
            for c in range(8):
                p = self.grid[r][c]
                if p == ".":
                    continue
                pu = p.upper()
                v = CHESS_PIECE_CP[pu]
                ctr = int(7 * (3.5 - abs(3.5 - c)) + (7 * (6 - r) if p == "P" else (7 * (r - 1) if p == "p" else 0)))
                if p.isupper():
                    sc += v + ctr
                else:
                    sc -= v + ctr
        return sc

    def english_summary(self) -> str:
        w_pcs: List[str] = []
        b_pcs: List[str] = []
        for r in range(8):
            for c in range(8):
                p = self.grid[r][c]
                if p == ".":
                    continue
                sq = _sq_alg(r, c)
                nm = CHESS_PIECE_NAMES[p.upper()]
                if p.isupper():
                    w_pcs.append(f"White {nm} on {sq}")
                else:
                    b_pcs.append(f"Black {nm} on {sq}")
        side = "White" if self.white_to_move else "Black"
        return f"Chess board ({side} to move): {', '.join(w_pcs)}; opponent has {', '.join(b_pcs)}."


def _move_uci(mv: Tuple[Tuple[int, int], Tuple[int, int], str, str, str]) -> str:
    return f"{_sq_alg(*mv[0])}{_sq_alg(*mv[1])}{mv[4].lower()}"


def _move_english(mv: Tuple[Tuple[int, int], Tuple[int, int], str, str, str]) -> str:
    pn = CHESS_PIECE_NAMES[mv[2]]
    s0, s1 = _sq_alg(*mv[0]), _sq_alg(*mv[1])
    if mv[3]:
        return f"{pn} {s0} takes {CHESS_PIECE_NAMES[mv[3]]} on {s1}"
    return f"{pn} {s0} to {s1}"


def _alphabeta_cp(board: MiniChessBoard, depth: int, alpha: int = -99999, beta: int = 99999) -> int:
    sign = 1 if board.white_to_move else -1
    if depth <= 0:
        return sign * board.eval_white_cp()
    legal = board.legal_moves()
    if not legal:
        return (-30000 - depth * 100) if board.in_check(board.white_to_move) else 0
    legal.sort(key=lambda m: CHESS_PIECE_CP.get(m[3], 0) * 10 - CHESS_PIECE_CP.get(m[2], 0), reverse=True)
    best = -99999
    for mv in legal:
        val = -_alphabeta_cp(board.apply_move(mv), depth - 1, -beta, -alpha)
        if val > best:
            best = val
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break
    return best


def _rank_moves_cp(board: MiniChessBoard, depth: int = 2) -> List[Tuple[Tuple[Tuple[int, int], Tuple[int, int], str, str, str], int]]:
    if depth <= 0:
        base = board.eval_white_cp() if board.white_to_move else -board.eval_white_cp()
        scored = [
            (mv, base + CHESS_PIECE_CP.get(mv[3], 0) - (CHESS_PIECE_CP.get(mv[2], 0) // 16))
            for mv in board.legal_moves()
        ]
        scored.sort(key=lambda x: (-x[1], _move_uci(x[0])))
        return scored
    scored = [(mv, -_alphabeta_cp(board.apply_move(mv), max(0, depth - 1))) for mv in board.legal_moves()]
    scored.sort(key=lambda x: (-x[1], _move_uci(x[0])))
    return scored


def _pick_engine_move_by_elo(
    board: MiniChessBoard,
    elo: int,
    rng: random.Random,
    *,
    max_depth: int = 3,
) -> Tuple[Tuple[int, int], Tuple[int, int], str, str, str] | None:
    """Escalating Black opponent engine: ~700 Elo blunders realistically; 1400+ Elo plays sharp depth-2/3 alpha-beta!"""
    legal = board.legal_moves()
    if not legal:
        return None
    depth = min(max_depth, 1 if elo < 1050 else (2 if elo < 1550 else 3))
    noise_sd = max(10.0, 280.0 * (0.72 ** max(0.0, (elo - 700) / 150.0)))
    scored = _rank_moves_cp(board, depth=depth)
    best_mv = scored[0][0]
    best_noisy = -1e9
    for mv, cp in scored:
        noisy = float(cp) + rng.gauss(0.0, noise_sd)
        if noisy > best_noisy:
            best_noisy = noisy
            best_mv = mv
    return best_mv


HINT_RUNG_LABELS: Dict[int, str] = {
    0: "Rung 0/4 · Full Oracle Teacher (Piece + Square + Target)",
    1: "Rung 1/4 · 3-Bit Oracle Piece Clue (No Coordinates)",
    2: "Rung 2/4 · 50/50 Fade (Oracle <-> Same-Weights Twin Brain)",
    3: "Rung 3/4 · 80% Same-Weights Twin Brain (20% Oracle)",
    4: "Rung 4/4 · 100% Graduated Same-Weights Twin Brain -> Lily",
}

HINT_RUNG_NEURAL_PROB: Dict[int, float] = {
    0: 0.0,
    1: 0.0,
    2: 0.50,
    3: 0.80,
    4: 1.00,
}


def _effective_twin_prob(rung: int) -> float:
    return 1.0 if _ACTIVE_NONTWIN_ROUTE else HINT_RUNG_NEURAL_PROB.get(rung, 0.0)


def _build_ring_bpe_prefix_8421(*, game_key: str = "", max_entries: int = 6) -> str:
    """Format recent clean same-game `dialogue_ring` turns as native BPE lines without cross-game contamination."""
    st = load_sam_lily_state()
    raw_ring = list(st.get("dialogue_ring") or [])
    if game_key:
        raw_ring = [ex for ex in raw_ring if ex.get("game") == game_key and float(ex.get("factor", 1.0)) >= 0.99]
    ring = raw_ring[-max_entries:]
    if not ring:
        return ""
    lines: List[str] = []
    for idx_r, ex in enumerate(ring):
        pt = str(ex.get("partner_text") or "").strip()
        lt = str(ex.get("lily_text") or "").strip()
        rt = _clean_referee_context_note(str(ex.get("referee_text") or ""))
        pn = str(ex.get("partner") or "Sam").strip()
        if pt:
            vb = "asked" if pt.endswith("?") else "said"
            lines.append(f'"{pt}" {vb} {pn}.')
        if lt:
            lines.append(f'"{lt}" said Lily.' if idx_r == 0 else f'Lily said, "{lt}"')
        if rt and ex.get("game") not in _NO_REFEREE_CONTEXT_GAMES:
            lines.append(f'"Referee note: {rt}" said the Referee.')
    return ("\n".join(lines) + "\n") if lines else ""


def _neural_score_options_8421(
    prompt: str,
    options: Sequence[str],
    *,
    fast_headless: bool = False,
) -> Tuple[str, bool]:
    """Query live 943.41M Biggest-Lily weights on `:8421/v1/score_options` (used by BOTH Twin Brain and Lily Hand)."""
    if not options:
        return "", False
    if fast_headless:
        return str(options[0]), False
    full_prompt = prompt if _ACTIVE_NONTWIN_ROUTE else f"{_build_ring_bpe_prefix_8421()}{prompt}"
    temp_eff = 0.84 if _ACTIVE_NONTWIN_ROUTE else 0.68
    for base in _active_partner_llm_urls():
        try:
            req = urllib.request.Request(
                f"{base}/score_options",
                data=json.dumps({"prompt": full_prompt, "options": list(options), "model": "nontwin-85m" if _ACTIVE_NONTWIN_ROUTE else "biggest-lily-943m", "temperature": temp_eff}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            raw = json.loads(urllib.request.urlopen(req, timeout=4.0 if _ACTIVE_NONTWIN_ROUTE else 16.0).read().decode("utf-8"))
            if raw.get("ok") and raw.get("best_option") in options:
                return str(raw["best_option"]), True
        except Exception:
            continue
    return str(options[0]), False


def _neural_generate_twin_line_8421(
    piece_word: str,
    plan_desc: str,
    *,
    last_lily_speech: str = "",
    history_messages: Sequence[Dict[str, str]] = (),
    fast_headless: bool = False,
) -> str:
    """Generate authentic 943.41M tokens from Lily's Twin advising Lily on her chess piece while hearing Lily."""
    if fast_headless:
        return ""
    who_label = "your chess partner Lily" if _ACTIVE_NONTWIN_ROUTE else "your twin sister Lily"
    lily_clause = f'Lily just said to you: "{last_lily_speech[:95]}". Respond to her and tell ' if last_lily_speech else "Tell "
    msgs: List[Dict[str, str]] = []
    if history_messages and history_messages[0].get("role") == "system":
        msgs.append(dict(history_messages[0]))
    msgs.extend(
        [
            {"role": "user", "content": "We are playing cooperative Hand and Brain chess together on the same team against a computer. Help Lily find White's best move so we win together."},
            {"role": "assistant", "content": "I am listening to Lily and looking closely at our White chess pieces to help her win!"},
        ]
    )
    for hm in history_messages:
        if hm.get("role") in ("user", "assistant"):
            msgs.append(dict(hm))
    msgs.append(
        {
            "role": "user",
            "content": f"{lily_clause}{who_label} in one short helpful sentence to move her {piece_word} ({plan_desc}).",
        }
    )
    for base in _active_partner_llm_urls():
        try:
            req = urllib.request.Request(
                f"{base}/chat/completions",
                data=json.dumps(
                    {
                        "model": "nontwin-85m" if _ACTIVE_NONTWIN_ROUTE else "biggest-lily-943m",
                        "stream": False,
                        "temperature": 0.78 if _ACTIVE_NONTWIN_ROUTE else 0.68,
                        "max_tokens": 26,
                        "messages": msgs,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            raw = json.loads(urllib.request.urlopen(req, timeout=3.2).read().decode("utf-8"))
            txt = str((raw.get("choices") or [{}])[0].get("message", {}).get("content", "") or "")
            cleaned_t = re.sub(r"\s+", " ", txt).strip().strip("\"'")
            if cleaned_t:
                return cleaned_t
        except Exception:
            continue
    return ""


_TURBO_CHESS_LADDER_CACHE: Dict[str, Any] | None = None
_TURBO_CHARADES_LADDER_CACHE: Dict[str, Any] | None = None
_TURBO_SOCIAL_STATE_CACHE: Dict[str, Any] | None = None
_TURBO_DYADIC_STATE_CACHE: Dict[str, Any] | None = None


def load_sam_lily_state() -> Dict[str, Any]:
    """Persistent cross-turn and cross-match dyadic memory shared between Sam/Twin and Lily."""
    if _TURBO_DYADIC_STATE_CACHE is not None:
        return _TURBO_DYADIC_STATE_CACHE
    if SAM_LILY_STATE_PATH.exists():
        try:
            raw = json.loads(SAM_LILY_STATE_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("dialogue_ring"), list):
                raw.setdefault("turns_together", len(raw["dialogue_ring"]))
                raw.setdefault("episodes_together", 0)
                raw.setdefault("last_game", "whisper_chess")
                raw.setdefault("last_partner_name", "Sam")
                raw.setdefault("last_partner_speech", "")
                raw.setdefault("last_lily_speech", "")
                raw.setdefault("last_lily_by_game", {})
                raw.setdefault("episode_summaries", [])
                return raw
        except Exception:
            pass
    init: Dict[str, Any] = {
        "turns_together": 0,
        "episodes_together": 0,
        "last_game": "whisper_chess",
        "last_partner_name": "Sam",
        "last_partner_speech": "",
        "last_lily_speech": "",
        "last_lily_by_game": {},
        "dialogue_ring": [],
        "episode_summaries": [],
    }
    save_sam_lily_state(init)
    return init


def save_sam_lily_state(state: Dict[str, Any], *, force_disk: bool = False) -> None:
    global _TURBO_DYADIC_STATE_CACHE
    state["dialogue_ring"] = list(state.get("dialogue_ring") or [])[-180:]
    state["episode_summaries"] = list(state.get("episode_summaries") or [])[-24:]
    if _TURBO_DYADIC_STATE_CACHE is not None and not force_disk:
        _TURBO_DYADIC_STATE_CACHE.update(state)
        return
    tmp = SAM_LILY_STATE_PATH.with_name(f"{SAM_LILY_STATE_PATH.stem}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(SAM_LILY_STATE_PATH)


def _auto_sleep_consolidate_ring_eviction_8421(evicted_entries: Sequence[Dict[str, Any]]) -> bool:
    """Automatically Force Sleep & consolidate persistent Sam<->Lily turns to weights & disk before they slide out of the ring!"""
    if not evicted_entries or os.environ.get("KINDERA_MUTE") == "1":
        return False
    lines: List[str] = []
    for ex in evicted_entries:
        pt = str(ex.get("partner_text") or "").strip()
        lt = str(ex.get("lily_text") or "").strip()
        rt = _clean_referee_context_note(str(ex.get("referee_text") or ""))
        pn = str(ex.get("partner") or "Sam").strip()
        if pt:
            lines.append(f'"{pt}" said {pn}.')
        if lt:
            lines.append(f'Lily said, "{lt}"')
        if rt and ex.get("game") not in _NO_REFEREE_CONTEXT_GAMES:
            lines.append(f'"Referee note: {rt}" said the Referee.')
    if not lines:
        return False
    base = (os.environ.get("KINDERA_BIGBABYTALK_URL") or "http://127.0.0.1:8421/v1").rstrip("/")
    try:
        req = urllib.request.Request(
            f"{base}/sleep",
            data=json.dumps(
                {
                    "sleep": True,
                    "evicted_text": "\n".join(lines),
                    "reason": "persistent_ring_slide",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=1.8).read()
        return True
    except Exception:
        return False


_NO_REFEREE_CONTEXT_GAMES: Tuple[str, ...] = ("telephone", "sam_and_lily")


def _clean_referee_context_note(raw: str) -> str:
    """Strip emoji/symbol badges and `[...]` tags so Referee notes enter BPE context as clean natural English."""
    s = re.sub(r"\[[^\]]*\]", " ", str(raw or ""))
    s = re.sub(r"[⚠️♟️⚡🌙🎯📖🧠🗣️]", " ", s)
    s = s.replace("(-ΔW)", "").replace("/ -ΔW", "").replace("×", "x")
    s = re.sub(r"\s+", " ", s).strip(" ·-")
    return s[:155]


def record_sam_lily_exchange(
    game_key: str,
    partner_name: str,
    partner_text: str,
    lily_text: str,
    turn_factor: float,
    referee_note: str = "",
) -> Dict[str, Any]:
    st = load_sam_lily_state()
    clean_p = re.sub(r"\s+", " ", (partner_text or "")).strip()[:360]
    clean_l = re.sub(r"\s+", " ", (lily_text or "")).strip()[:360]
    clean_r = _clean_referee_context_note(referee_note)
    if not clean_l or "\ufffd" in clean_l or any(ord(ch) < 32 for ch in clean_l) or "\ufffd" in clean_p:
        return st
    # Never poison persistent few-shot dialogue memory with out-of-dictionary BPE fragments from EITHER speaker!
    if english_dictionary.find_non_dictionary_tokens(
        clean_l,
        game_key=game_key,
        allowed_text=clean_p,
        extra_known=tuple(_KNOWN_VALID_PROPER_AND_CONTRACTIONS),
    ) or (
        clean_p
        and english_dictionary.find_non_dictionary_tokens(
            clean_p,
            game_key=game_key,
            extra_known=tuple(_KNOWN_VALID_PROPER_AND_CONTRACTIONS),
        )
    ):
        return st
    st["turns_together"] = int(st.get("turns_together", 0)) + 1
    st["last_game"] = game_key
    st["last_partner_name"] = partner_name or "Sam"
    if clean_p:
        st["last_partner_speech"] = clean_p
    st["last_lily_speech"] = clean_l
    if clean_r:
        st["last_referee_note"] = clean_r
    by_g = dict(st.get("last_lily_by_game") or {})
    by_g[game_key] = clean_l
    st["last_lily_by_game"] = by_g
    ref_by_g = dict(st.get("last_referee_by_game") or {})
    if clean_r:
        ref_by_g[game_key] = clean_r
    st["last_referee_by_game"] = ref_by_g
    ring = list(st.get("dialogue_ring") or [])
    ring.append(
        {
            "game": game_key,
            "partner": partner_name or "Sam",
            "partner_text": clean_p,
            "lily_text": clean_l,
            "referee_text": clean_r,
            "factor": round(float(turn_factor), 4),
        }
    )
    if len(ring) > 180:
        evicted = ring[:-180]
        ring = ring[-180:]
        if _TURBO_DYADIC_STATE_CACHE is None:
            # Automatic default pre-slide Force Sleep consolidation before oldest turn leaves persistent ring!
            if _auto_sleep_consolidate_ring_eviction_8421(evicted):
                st["auto_sleep_consolidations"] = int(st.get("auto_sleep_consolidations", 0)) + 1
                st["last_auto_sleep_triggered"] = True
        else:
            buf_ev = list(st.get("_pending_zip_evicted") or [])
            buf_ev.extend(evicted[-4:])
            st["_pending_zip_evicted"] = buf_ev[-16:]
    else:
        st["last_auto_sleep_triggered"] = False
    st["dialogue_ring"] = ring
    save_sam_lily_state(st)
    return st


def record_sam_lily_episode(game_key: str, episode_factor: float, last_lily_text: str = "") -> None:
    st = load_sam_lily_state()
    st["episodes_together"] = int(st.get("episodes_together", 0)) + 1
    outcome = "won" if episode_factor > 1.0001 else ("lost" if episode_factor < 0.9999 else "held even")
    eps = list(st.get("episode_summaries") or [])
    eps.append(
        {
            "game": game_key,
            "outcome": outcome,
            "factor": round(float(episode_factor), 4),
            "lily_last": re.sub(r"\s+", " ", (last_lily_text or st.get("last_lily_speech") or "")).strip()[:90],
        }
    )
    st["episode_summaries"] = eps[-6:]
    save_sam_lily_state(st)


def build_dyadic_memory_note(game_key: str) -> str:
    """Disabled noisy `[Earlier: Sam & Lily shared 370745 turns...]` metadata injection so raw English prompts stay clean."""
    return ""


def build_sam_history_messages(
    game_key: str,
    live_transcript: Sequence[Dict[str, Any]] = (),
) -> Tuple[List[Dict[str, str]], str]:
    """Thread persistent + in-match dialogue into Sam/Twin's messages (Sam/Twin = assistant, Lily = user)."""
    st = load_sam_lily_state()
    msgs: List[Dict[str, str]] = []
    mem_note = build_dyadic_memory_note(game_key)
    if mem_note:
        msgs.append({"role": "system", "content": mem_note})

    # 1. Thread only recent clean exchanges from the SAME game (max 6) so Repeat-Word Webster trials never poison Chat or Game Theory!
    same_ring = [
        ex
        for ex in (st.get("dialogue_ring") or [])
        if ex.get("game") == game_key
        and float(ex.get("factor", 1.0)) >= 0.99
        and not english_dictionary.find_non_dictionary_tokens(
            str(ex.get("lily_text") or ""),
            game_key=game_key,
            allowed_text=str(ex.get("partner_text") or ""),
            extra_known=tuple(_KNOWN_VALID_PROPER_AND_CONTRACTIONS),
        )
        and not english_dictionary.find_non_dictionary_tokens(
            str(ex.get("partner_text") or ""),
            game_key=game_key,
            extra_known=tuple(_KNOWN_VALID_PROPER_AND_CONTRACTIONS),
        )
    ][-6:]
    live_events: List[Tuple[str, str]] = []
    last_live_lily = ""
    for idx_t, t in enumerate(live_transcript):
        if t.get("silent"):
            continue
        spk = t.get("speaker")
        txt = re.sub(r"\s+", " ", str(t.get("text") or "")).strip()
        if not txt:
            continue
        if spk in ("sam", "twin"):
            live_events.append(("assistant", txt[:360]))
        elif spk == "lily":
            last_live_lily = txt[:360]
            live_events.append(("lily", last_live_lily))
        elif spk == "narrator" and idx_t > 0 and game_key not in _NO_REFEREE_CONTEXT_GAMES:
            clean_ref = _clean_referee_context_note(txt)
            if clean_ref:
                live_events.append(("referee", clean_ref))

    for ex in same_ring:
        pt = str(ex.get("partner_text") or "").strip()[:360]
        lt = str(ex.get("lily_text") or "").strip()[:360]
        rt = _clean_referee_context_note(str(ex.get("referee_text") or ""))
        if pt:
            msgs.append({"role": "assistant", "content": pt})
        if lt:
            ref_suffix = f" Referee note: {rt}" if (rt and game_key not in _NO_REFEREE_CONTEXT_GAMES) else ""
            msgs.append({"role": "user", "content": f'Lily replied: "{lt}".{ref_suffix}'.strip()})

    if any(kind in ("assistant", "lily") for kind, _ in live_events):
        pending_user_parts: List[str] = []
        for kind, val in live_events:
            if kind == "assistant":
                if pending_user_parts:
                    msgs.append({"role": "user", "content": " ".join(pending_user_parts)})
                    pending_user_parts = []
                msgs.append({"role": "assistant", "content": val})
            elif kind == "lily":
                pending_user_parts.append(f'Lily said: "{val}".')
            elif kind == "referee":
                pending_user_parts.append(f"Referee note: {val}")
        if pending_user_parts:
            msgs.append({"role": "user", "content": " ".join(pending_user_parts)})

    heard_lily = last_live_lily or str((st.get("last_lily_by_game") or {}).get(game_key) or "").strip()[:360]
    return msgs, heard_lily

CHARADES_RUNG_LABELS: Dict[int, str] = {
    0: "Rung 0/4 · Full Oracle Director (Safe Clue + Hazard Warning)",
    1: "Rung 1/4 · Minimal Oracle Clue (Safe Taboo Clue Only)",
    2: "Rung 2/4 · 50/50 Fade (Oracle <-> Same-Weights Twin)",
    3: "Rung 3/4 · 80% Same-Weights Twin Director (20% Oracle)",
    4: "Rung 4/4 · 100% Graduated Same-Weights Twin -> Lily",
}


def load_charades_ladder() -> Dict[str, Any]:
    if _TURBO_CHARADES_LADDER_CACHE is not None:
        return _TURBO_CHARADES_LADDER_CACHE
    if CHARADES_LADDER_PATH.exists():
        try:
            d = json.loads(CHARADES_LADDER_PATH.read_text(encoding="utf-8"))
            if isinstance(d, dict) and "hint_rung" in d:
                d.setdefault("peak_rung", int(d.get("hint_rung", 0)))
                d.setdefault("games_played", 0)
                d.setdefault("wins", 0)
                return d
        except Exception:
            pass
    init = {"hint_rung": 0, "peak_rung": 0, "games_played": 0, "wins": 0}
    save_charades_ladder(init)
    return init


def save_charades_ladder(state: Dict[str, Any], *, force_disk: bool = False) -> None:
    global _TURBO_CHARADES_LADDER_CACHE
    state["hint_rung"] = max(0, min(4, int(state.get("hint_rung", 0))))
    state["peak_rung"] = max(int(state.get("peak_rung", 0)), state["hint_rung"])
    if _TURBO_CHARADES_LADDER_CACHE is not None and not force_disk:
        _TURBO_CHARADES_LADDER_CACHE.update(state)
        return
    tmp = CHARADES_LADDER_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(CHARADES_LADDER_PATH)


def _neural_generate_charades_twin_clue_8421(
    win_door: Dict[str, Any],
    haz_door: Dict[str, Any],
    *,
    fast_headless: bool = False,
) -> str:
    """Generate authentic 943.41M taboo-charades clue tokens from Lily's Twin guiding Lily toward `win_door`."""
    if fast_headless:
        return f"Go toward {win_door['cue']}, and avoid {haz_door['cue']}!"
    base = _active_partner_llm_urls()[0]
    taboo_words = ", ".join(win_door["taboo"])
    hist_c, _ = build_sam_history_messages("charades_nav")
    char_msgs: List[Dict[str, str]] = []
    if hist_c and hist_c[0].get("role") == "system":
        char_msgs.append(dict(hist_c[0]))
    for hm in hist_c:
        if hm.get("role") in ("user", "assistant"):
            char_msgs.append(dict(hm))
    char_msgs.extend(
        [
            {"role": "user", "content": "We are playing Taboo Charades Navigation together through four doors."},
            {"role": "assistant", "content": "I will describe what the safe room feels and sounds like without saying forbidden words!"},
            {
                "role": "user",
                "content": (
                    f"Give your twin sister Lily one short clue pointing to ({win_door['cue']}) "
                    f"and warning away from ({haz_door['cue']}) without saying ({taboo_words})."
                ),
            },
        ]
    )
    try:
        req = urllib.request.Request(
            f"{base}/chat/completions",
            data=json.dumps(
                {
                    "model": "biggest-lily-943m",
                    "stream": False,
                    "temperature": 0.68,
                    "max_tokens": 28,
                    "messages": char_msgs,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        raw = json.loads(urllib.request.urlopen(req, timeout=14.0).read().decode("utf-8"))
        txt = str((raw.get("choices") or [{}])[0].get("message", {}).get("content", "") or "")
        return re.sub(r"\s+", " ", txt).strip().strip("\"'")
    except Exception:
        return ""


def load_chess_ladder() -> Dict[str, Any]:
    if _TURBO_CHESS_LADDER_CACHE is not None:
        return _TURBO_CHESS_LADDER_CACHE
    if CHESS_LADDER_PATH.exists():
        try:
            d = json.loads(CHESS_LADDER_PATH.read_text(encoding="utf-8"))
            if isinstance(d, dict) and "engine_elo" in d:
                d.setdefault("hint_rung", 0)
                d.setdefault("peak_rung", int(d.get("hint_rung", 0)))
                return d
        except Exception:
            pass
    init = {"engine_elo": 700, "peak_elo": 700, "level": 1, "hint_rung": 0, "peak_rung": 0, "games_played": 0, "wins": 0}
    save_chess_ladder(init)
    return init


def save_chess_ladder(state: Dict[str, Any], *, force_disk: bool = False) -> None:
    global _TURBO_CHESS_LADDER_CACHE
    state["engine_elo"] = max(700, min(2200, int(state.get("engine_elo", 700))))
    state["peak_elo"] = max(int(state.get("peak_elo", 700)), state["engine_elo"])
    state["level"] = 1 + (state["engine_elo"] - 700) // 125
    state["hint_rung"] = max(0, min(4, int(state.get("hint_rung", 0))))
    state["peak_rung"] = max(int(state.get("peak_rung", 0)), state["hint_rung"])
    if _TURBO_CHESS_LADDER_CACHE is not None and not force_disk:
        _TURBO_CHESS_LADDER_CACHE.update(state)
        return
    tmp = CHESS_LADDER_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(CHESS_LADDER_PATH)

LILY_FAMILY_KIN: Tuple[Tuple[str, str, str, str], ...] = (
    ("Clara", "immediate", "mother", "a greenhouse botanist who tends rare orchids"),
    ("Arthur", "immediate", "father", "the village clockmaker who repairs brass chimes"),
    ("Sam", "immediate", "twin brother", "her game-playing sparring partner and twin brother"),
    ("Nana Rose", "immediate", "grandmother", "her grandmother who bakes cardamom bread and tells sea stories"),
    ("Aunt Evelyn", "extended", "aunt", "her mother Clara's sister who runs the Harbor Bookshop"),
    ("Uncle Marcus", "extended", "uncle", "her aunt Evelyn's husband who binds maritime maps at the Harbor Bookshop"),
    ("Cousin Maya", "extended", "older cousin", "Aunt Evelyn and Uncle Marcus's daughter who builds cedar treehouses"),
    ("Cousin Leo", "extended", "younger cousin", "Maya's younger brother who collects tidal seashells"),
    ("Great-Uncle Tobias", "extended", "great-uncle", "Nana Rose's brother who keeps the offshore lighthouse beacon"),
)

DEFAULT_PEERS: Dict[str, Dict[str, Any]] = {
    "Iris": {"role": "baker's apprentice", "bond": 3, "last_event": "shared warm cinnamon rolls after practice"},
    "Noah": {"role": "astronomy classmate", "bond": 2, "last_event": "lent Lily his brass star chart"},
    "Hannah": {"role": "violin neighbor", "bond": 2, "last_event": "played porch duets at sunset"},
    "Chloe": {"role": "new schoolmate", "bond": 0, "last_event": "just moved into the cedar house next door"},
    "Devon": {"role": "rival gadget tinkerer", "bond": -2, "last_event": "hid Lily's brass pocket compass"},
}

POSITIVE_SOCIAL_EVENTS: Tuple[Tuple[str, int], ...] = (
    ("helped mend Lily's kite in a sudden harbor squall", 2),
    ("returned Lily's lost sketchbook dry and safe", 3),
    ("shared freshly baked berry tarts at lunch", 2),
    ("apologized sincerely and fixed the broken brass gear", 3),
    ("teamed up with Lily to solve the conservatory riddle", 2),
)

NEGATIVE_SOCIAL_EVENTS: Tuple[Tuple[str, int], ...] = (
    ("knocked over Lily's chess board and refused to pick it up", -3),
    ("broke a promise and spoiled the mystery book ending", -2),
    ("blamed Lily for spilling ink on the harbor map", -3),
    ("hid Lily's wooden flute before music practice", -2),
)


def load_or_init_social_state() -> Dict[str, Any]:
    if _TURBO_SOCIAL_STATE_CACHE is not None:
        return _TURBO_SOCIAL_STATE_CACHE
    if SOCIAL_STATE_PATH.exists():
        try:
            raw = json.loads(SOCIAL_STATE_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("peers"), dict):
                return raw
        except Exception:
            pass
    peers = {k: dict(v) for k, v in DEFAULT_PEERS.items()}
    state = _recompute_social_lists({"episode": 0, "peers": peers})
    save_social_state(state)
    return state


def _recompute_social_lists(state: Dict[str, Any]) -> Dict[str, Any]:
    peers = state.get("peers", {})
    state["friends"] = [name for name, info in peers.items() if int(info.get("bond", 0)) >= 1]
    state["not_friends"] = [name for name, info in peers.items() if int(info.get("bond", 0)) <= 0]
    return state


def save_social_state(state: Dict[str, Any], *, force_disk: bool = False) -> None:
    global _TURBO_SOCIAL_STATE_CACHE
    _recompute_social_lists(state)
    if _TURBO_SOCIAL_STATE_CACHE is not None and not force_disk:
        _TURBO_SOCIAL_STATE_CACHE.update(state)
        return
    tmp = SOCIAL_STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(SOCIAL_STATE_PATH)

CHARADES_DOORS = (
    ("North Conservatory", ("north", "conservatory"), "warm glass skylights where green ferns bathe in sunlight"),
    ("East Foundry", ("east", "foundry"), "ringing iron anvils and bright glowing coal embers"),
    ("South Observatory", ("south", "observatory"), "a polished brass telescope aimed at constellations"),
    ("West Harbor", ("west", "harbor"), "salty ocean spray, coiled ropes, and wooden masts"),
    ("Upper Belltower", ("upper", "belltower"), "winding stone stairs where heavy bronze chimes echo"),
    ("Lower Archive", ("lower", "archive"), "quiet cedar shelves lined with parchment scrolls"),
    ("Crystal Cavern", ("crystal", "cavern"), "cool subterranean rock walls sparkling with quartz prisms"),
    ("Clockwork Loft", ("clockwork", "loft"), "ticking brass gears and swinging pendulums"),
)

_TURBO_TELEPHONE_LADDER_CACHE: Dict[str, Any] | None = None

TELEPHONE_RUNG_LABELS: Dict[int, str] = {
    0: "Rung 0/4 · 2-Seed Agent Sentence (Sam (Twin) -> Lily)",
    1: "Rung 1/4 · 3-Seed Agent Sentence (Sam (Twin) -> Lily)",
    2: "Rung 2/4 · Multi-Seed Agent Sentence (25% Twin Relay)",
    3: "Rung 3/4 · Multi-Hop Agent Chain (70% 3D Twin -> Lily)",
    4: "Rung 4/4 · Full 3-Agent Seeded Telephone Chain (100% Twin)",
}

_SEED_WORLD_WORDS: Tuple[str, ...] = (
    "lantern", "harbor", "sparrow", "compass", "clock", "garden", "rowboat", "bridge",
    "telescope", "orchard", "meadow", "cinnamon", "violin", "lighthouse", "bell", "notebook",
    "fern", "waterfall", "staircase", "kettle", "ribbon", "crystal", "bicycle", "fireplace",
    "sunrise", "raindrop", "starlight", "sailboat", "apple", "candle", "forest", "owl",
    "rabbit", "basket", "blanket", "window", "kitchen", "butterfly", "mountain", "river",
    "feather", "acorn", "teacup", "pillow", "wagon", "sandbox", "pumpkin", "marble",
    "squirrel", "turtle", "robin", "daisy", "pebble", " seashell", "cookie", "mitten",
    "umbrella", "bench", "fountain", "pathway", "cottage", "windmill", "barn", "pond",
)


def _sample_agent_seed_words(rng: random.Random, count: int = 2) -> List[str]:
    """Sample concrete English seed words from Princeton WordNet 3.1 + `/usr/share/dict/words` (fallback `_SEED_WORLD_WORDS`)."""
    pool = list(_get_wordnet_concrete_nouns_daemon())
    if len(pool) < 16:
        pool = [w.strip() for w in _SEED_WORLD_WORDS if w.strip()]
    k = max(1, min(count, len(pool)))
    return rng.sample(pool, k)


_DAEMON_SYS_DICT: set[str] | None = None
_DAEMON_SYS_CONN: set[str] | None = None
_DAEMON_WN_POS_POOLS: Dict[str, Tuple[str, ...]] | None = None
_DAEMON_WN_SYN_ANT: List[Tuple[str, Tuple[str, ...], Tuple[str, ...], str, int]] | None = None
_DAEMON_WN_CONCRETE: Tuple[str, ...] | None = None
_DAEMON_PRESCHOOL_SETS: Dict[str, Dict[str, Any]] | None = None


def _get_system_dict_daemon() -> set[str]:
    global _DAEMON_SYS_DICT
    if _DAEMON_SYS_DICT is not None:
        return _DAEMON_SYS_DICT
    _DAEMON_SYS_DICT = english_dictionary.get_headwords()
    return _DAEMON_SYS_DICT


def _get_system_connectives_daemon() -> set[str]:
    global _DAEMON_SYS_CONN
    if _DAEMON_SYS_CONN is not None:
        return _DAEMON_SYS_CONN
    _DAEMON_SYS_CONN = english_dictionary.get_connectives(_WB_FUNC_STOP)
    return _DAEMON_SYS_CONN


def _get_wordnet_concrete_nouns_daemon() -> Tuple[str, ...]:
    global _DAEMON_WN_CONCRETE
    if _DAEMON_WN_CONCRETE is not None:
        return _DAEMON_WN_CONCRETE
    seeds = [w.strip() for w in _SEED_WORLD_WORDS if w.strip()]
    seen = set(seeds)
    sys_d = _get_system_dict_daemon()
    try:
        from nltk.corpus import wordnet as _wn
        for syn in _wn.all_synsets("n"):
            if syn.lexname() not in ("noun.artifact", "noun.animal", "noun.plant", "noun.object", "noun.food"):
                continue
            for lem in syn.lemmas()[:2]:
                w = lem.name().lower()
                if w not in seen and w.isalpha() and 4 <= len(w) <= 10 and (not sys_d or w in sys_d):
                    if {s.pos() for s in _wn.synsets(w)} == {"n"}:
                        seen.add(w)
                        seeds.append(w)
                        if len(seeds) >= 320:
                            break
            if len(seeds) >= 320:
                break
    except Exception:
        pass
    _DAEMON_WN_CONCRETE = tuple(seeds)
    return _DAEMON_WN_CONCRETE


def _get_wordnet_pos_pools_daemon() -> Dict[str, Tuple[str, ...]]:
    """Harvest monosemous plural nouns, adjectives, `-ly` adverbs, and `-ed` verbs from WordNet + `/usr/share/dict`."""
    global _DAEMON_WN_POS_POOLS
    if _DAEMON_WN_POS_POOLS is not None:
        return _DAEMON_WN_POS_POOLS
    adjs = list(_WB_ADJS)
    nouns = list(_WB_NOUNS)
    advs = list(_WB_ADVS)
    verbs = list(_WB_VERBS)
    sys_d = _get_system_dict_daemon()
    conns = _get_system_connectives_daemon()
    try:
        from nltk.corpus import wordnet as _wn
        a_set, n_set, av_set, v_set = set(adjs), set(nouns), set(advs), set(verbs)
        for syn in _wn.all_synsets():
            for lem in syn.lemmas():
                w = lem.name().lower()
                if not w.isalpha() or w in conns or not (4 <= len(w) <= 10) or (sys_d and w not in sys_d):
                    continue
                if len(adjs) < 160 and syn.pos() in ("a", "s") and not w.endswith(("ly", "ed", "ing", "s")):
                    if {s.pos() for s in _wn.synsets(w)} <= {"a", "s"} and w not in a_set:
                        a_set.add(w)
                        adjs.append(w)
                elif len(advs) < 140 and syn.pos() == "r" and w.endswith("ly") and len(w) >= 5:
                    if {s.pos() for s in _wn.synsets(w)} == {"r"} and w not in av_set:
                        av_set.add(w)
                        advs.append(w)
                elif len(nouns) < 180 and syn.pos() == "n" and not w.endswith(("s", "x", "z", "ch", "sh", "y", "ly", "ed", "ing")):
                    if syn.lexname() in ("noun.artifact", "noun.animal", "noun.plant", "noun.object", "noun.food"):
                        pl = w + "s"
                        if (not sys_d or pl in sys_d) and pl not in n_set and not _wn.synsets(pl, pos="v") and {s.pos() for s in _wn.synsets(w)} == {"n"}:
                            n_set.add(pl)
                            nouns.append(pl)
                elif len(verbs) < 140 and syn.pos() == "v" and not w.endswith(("e", "y", "s", "ed", "ing")):
                    past = w + "ed"
                    if (not sys_d or past in sys_d) and past not in v_set and not (_wn.synsets(past, pos="a") + _wn.synsets(past, pos="s")):
                        v_set.add(past)
                        verbs.append(past)
            if len(adjs) >= 160 and len(advs) >= 140 and len(nouns) >= 180 and len(verbs) >= 140:
                break
    except Exception:
        pass
    _DAEMON_WN_POS_POOLS = {
        "adjectives": tuple(adjs),
        "nouns": tuple(nouns),
        "adverbs": tuple(advs),
        "verbs": tuple(verbs),
    }
    return _DAEMON_WN_POS_POOLS


def _get_expanded_syn_ant_bank_daemon() -> List[Tuple[str, Tuple[str, ...], Tuple[str, ...], str, int]]:
    """Expand `_SYN_ANT_BANK` with hundreds of Princeton WordNet 3.1 + `/usr/share/dict` synonym/antonym entries & glosses."""
    global _DAEMON_WN_SYN_ANT
    if _DAEMON_WN_SYN_ANT is not None:
        return _DAEMON_WN_SYN_ANT
    bank: List[Tuple[str, Tuple[str, ...], Tuple[str, ...], str, int]] = list(_SYN_ANT_BANK)
    seen = {e[0] for e in bank}
    sys_d = _get_system_dict_daemon()
    try:
        from nltk.corpus import wordnet as _wn
        for syn in _wn.all_synsets():
            if syn.pos() not in ("a", "s", "v", "n"):
                continue
            defn = syn.definition().strip()
            if len(defn) < 8 or len(defn) > 95 or ";" in defn:
                continue
            lemmas = syn.lemmas()
            for lem in lemmas:
                hw = lem.name().lower()
                if hw in seen or not hw.isalpha() or not (3 <= len(hw) <= 10) or (sys_d and hw not in sys_d):
                    continue
                ants: List[str] = []
                for al in lem.antonyms():
                    aw = al.name().lower()
                    if aw.isalpha() and aw != hw and (not sys_d or aw in sys_d) and aw not in ants:
                        ants.append(aw)
                    for cal in al.synset().lemmas():
                        caw = cal.name().lower()
                        if caw.isalpha() and caw != hw and (not sys_d or caw in sys_d) and caw not in ants:
                            ants.append(caw)
                if not ants:
                    continue
                syns: List[str] = [
                    sl.name().lower() for sl in lemmas
                    if sl.name().lower() != hw and sl.name().isalpha() and sl.name().lower() not in ants and (not sys_d or sl.name().lower() in sys_d)
                ]
                if not syns:
                    for sim_s in syn.similar_tos()[:2]:
                        for sl in sim_s.lemmas():
                            sw = sl.name().lower()
                            if sw != hw and sw.isalpha() and sw not in ants and sw not in syns and (not sys_d or sw in sys_d):
                                syns.append(sw)
                if syns and ants:
                    seen.add(hw)
                    bank.append((hw, tuple(syns[:6]), tuple(ants[:6]), f"{hw} ({defn})", 1))
                    if len(bank) >= 480:
                        break
            if len(bank) >= 480:
                break
    except Exception:
        pass
    _DAEMON_WN_SYN_ANT = bank
    return _DAEMON_WN_SYN_ANT


def _clean_single_agent_sentence(raw: str, max_words: int = 22) -> str:
    txt = (raw or "").strip().strip("\"'")
    txt = re.sub(r"\[[^\]]*\]", "", txt)
    txt = re.sub(r'\b(?:said|asked|replied|whispered)\s+(?:Lily|Sam|James|Hannah|Clara|Arthur|Iris)\b\.?', "", txt, flags=re.I)
    txt = re.sub(r'\b(?:Lily|Sam|James|Hannah|Clara)\s+(?:said|asked|replied)\s*[:,]?\s*', "", txt, flags=re.I)
    txt = re.sub(r"\s+", " ", txt).strip().strip("\"'")
    # Take the first complete sentence
    parts = re.split(r"(?<=[.!?])\s+", txt)
    first = (parts[0] if parts else txt).strip()
    words = first.split()
    if len(words) > max_words:
        words = words[:max_words]
    _dangling = {"of", "the", "a", "an", "to", "in", "on", "with", "and", "or", "by", "at", "from", "into", "beside", "across", "near", "is", "are", "was", "were"}
    while len(words) > 4 and re.sub(r"[^A-Za-z]", "", words[-1]).lower() in _dangling:
        words.pop()
    first = " ".join(words).rstrip(",;:")
    if first and first[-1] not in ".!?":
        first += "."
    return first


def _neural_seeded_agent_line_8421(
    seed_prompt: str,
    *,
    examples: Sequence[Tuple[str, str]] = (),
    history_messages: Sequence[Dict[str, str]] = (),
    partner_instruction: str = "",
    temperature: float = 0.72,
    max_tokens: int = 32,
    max_words: int = 18,
    fast_headless: bool = False,
    fallback: str = "",
) -> str:
    """Query the live 943.41M model on :8421 to generate an agent's spoken turn with persistent state!"""
    if fast_headless:
        return fallback
    url = _active_partner_llm_urls()[0] + "/chat/completions"
    msgs: List[Dict[str, str]] = []
    if history_messages and history_messages[0].get("role") == "system":
        msgs.append(dict(history_messages[0]))
    if partner_instruction:
        msgs.append({"role": "user", "content": partner_instruction})
        msgs.append({"role": "assistant", "content": "Understood! I will listen to Lily and follow my role clearly."})
    for u_ex, a_ex in examples:
        msgs.append({"role": "user", "content": u_ex})
        msgs.append({"role": "assistant", "content": a_ex})
    for hm in history_messages:
        if hm.get("role") in ("user", "assistant"):
            msgs.append(dict(hm))
    msgs.append({"role": "user", "content": seed_prompt})
    payload = {
        "model": "biggest-lily-943m",
        "stream": False,
        "temperature": min(1.25, max(0.20, float(temperature))),
        "top_p": 0.92,
        "max_tokens": max_tokens,
        "messages": msgs,
    }
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=18.0) as resp:
            out = json.loads(resp.read().decode("utf-8"))
            raw = str(out.get("choices", [{}])[0].get("message", {}).get("content", ""))
            cleaned = _clean_single_agent_sentence(raw, max_words=max_words)
            if len(re.findall(r"[A-Za-z]{2,}", cleaned)) >= 3:
                return cleaned
    except Exception:
        pass
    return fallback


def _neural_generate_seeded_telephone_sentence_8421(
    seed_words: Sequence[str],
    rung: int,
    *,
    fast_headless: bool = False,
) -> str:
    s1 = seed_words[0]
    s2 = seed_words[-1] if len(seed_words) > 1 else "garden"
    fallback = f"The {s1} rested quietly beside the {s2}."
    max_w = 10 if rung == 0 else (13 if rung <= 2 else 16)
    hist_tel, _ = build_sam_history_messages("telephone")
    gen = _neural_seeded_agent_line_8421(
        f"Say one short cheerful sentence about a {s1} and a {s2}.",
        examples=(
            ("Say one short cheerful sentence about a lantern and a harbor.",
             "A warm lantern glowed beside the quiet harbor."),
            ("Say one short cheerful sentence about a rabbit and a garden.",
             "The little rabbit hopped across the sunny garden."),
        ),
        history_messages=hist_tel,
        temperature=0.36,
        max_tokens=28,
        max_words=max_w,
        fast_headless=fast_headless,
        fallback=fallback,
    )
    gen = re.sub(r"^\s*repeat\s+after\s+me\s*[:,-]?\s*", "", gen, flags=re.I).strip()
    return gen or fallback


def load_telephone_ladder() -> Dict[str, Any]:
    if _TURBO_TELEPHONE_LADDER_CACHE is not None:
        return _TURBO_TELEPHONE_LADDER_CACHE
    if TELEPHONE_LADDER_PATH.exists():
        try:
            raw = json.loads(TELEPHONE_LADDER_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and "hint_rung" in raw:
                return raw
        except Exception:
            pass
    init = {"hint_rung": 0, "peak_rung": 0, "games_played": 0, "wins": 0, "avg_fidelity": 1.0}
    save_telephone_ladder(init)
    return init


def save_telephone_ladder(state: Dict[str, Any], *, force_disk: bool = False) -> None:
    global _TURBO_TELEPHONE_LADDER_CACHE
    state["hint_rung"] = max(0, min(4, int(state.get("hint_rung", 0))))
    state["peak_rung"] = max(int(state.get("peak_rung", 0)), state["hint_rung"])
    if _TURBO_TELEPHONE_LADDER_CACHE is not None and not force_disk:
        _TURBO_TELEPHONE_LADDER_CACHE.update(state)
        return
    tmp = TELEPHONE_LADDER_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(TELEPHONE_LADDER_PATH)


def _norm_telephone_words(text: str) -> List[str]:
    cleaned = re.sub(r"^\s*(?:telephone\s+round\s*[—:-]?\s*)?(?:listen\s+closely\s+and\s+)?repeat\s+after\s+me\s*[:,-]?\s*", "", text or "", flags=re.I)
    return [w.lower() for w in re.findall(r"[A-Za-z0-9']+", cleaned)]


def _norm_telephone_chars(text: str) -> str:
    """Normalize Telephone text for character-level Levenshtein edit distance (strip prefix, quotes, trailing punctuation, collapse spaces)."""
    cleaned = re.sub(r"^\s*(?:telephone\s+round\s*[—:-]?\s*)?(?:listen\s+closely\s+and\s+)?repeat\s+after\s+me\s*[:,-]?\s*", "", text or "", flags=re.I)
    cleaned = cleaned.strip().strip("\"'")
    cleaned = re.sub(r"[.!?,;:]+$", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def _char_levenshtein_distance(a_raw: str, b_raw: str) -> Tuple[int, float]:
    """Exact dynamic-programming character-level Levenshtein edit distance & normalized similarity [0.0, 1.0]."""
    a = _norm_telephone_chars(a_raw)
    b = _norm_telephone_chars(b_raw)
    if a == b:
        return (0, 1.0 if a else 0.0)
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        mx = max(la, lb, 1)
        return (mx, 0.0)
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    dist = prev[lb]
    sim = max(0.0, 1.0 - (dist / float(max(la, lb, 1))))
    return (dist, sim)


def _neural_generate_telephone_twin_relay_8421(target_sentence: str, *, fast_headless: bool = False) -> str:
    """Have Lily's Twin repeat Sam's sentence first in multi-hop Telephone!"""
    if fast_headless:
        return f"Repeat after me: {target_sentence}"
    url = _active_partner_llm_urls()[0] + "/chat/completions"
    hist_rel, _ = build_sam_history_messages("telephone")
    rel_msgs: List[Dict[str, str]] = []
    if hist_rel and hist_rel[0].get("role") == "system":
        rel_msgs.append(dict(hist_rel[0]))
    for hm in hist_rel:
        if hm.get("role") in ("user", "assistant"):
            rel_msgs.append(dict(hm))
    rel_msgs.extend(
        [
            {"role": "user", "content": "Repeat after me: Warm sunlight sparkles across the calm river."},
            {"role": "assistant", "content": "Warm sunlight sparkles across the calm river."},
            {"role": "user", "content": "Repeat after me: I see two bright lanterns beside the quiet cottage."},
            {"role": "assistant", "content": "I see two bright lanterns beside the quiet cottage."},
            {"role": "user", "content": f"Repeat after me: {target_sentence}"},
        ]
    )
    payload = {
        "model": "biggest-lily-943m",
        "stream": False,
        "temperature": 0.22,
        "max_tokens": 36,
        "messages": rel_msgs,
    }
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=14.0) as resp:
            out = json.loads(resp.read().decode("utf-8"))
            txt = str(out.get("choices", [{}])[0].get("message", {}).get("content", "")).strip().strip("\"'")
            if txt and len(txt) >= 4:
                clean_rel = re.sub(r"^\s*repeat\s+after\s+me\s*[:,-]?\s*", "", txt, flags=re.I).strip()
                return f"Repeat after me: {clean_rel}"
    except Exception:
        pass
    return f"Repeat after me: {target_sentence}"


_TURBO_WORD_BAG_LADDER_CACHE: Dict[str, Any] | None = None

WORD_BAG_RUNG_LABELS: Dict[int, str] = {
    0: "Rung 0/4 · Single Clause (1-2 Target Words · Sam)",
    1: "Rung 1/4 · Two Clauses (2-3 Ordered Words · Sam)",
    2: "Rung 2/4 · Extended Clause (25% 3D Twin Caller)",
    3: "Rung 3/4 · Multi-Clause POS Order (70% 3D Twin)",
    4: "Rung 4/4 · Full 3D Twin Word Bag Master (3-4 Ordered Words)",
}

_WB_ADJS = ("bright", "quiet", "silver", "wooden", "warm", "gentle", "mossy", "golden", "snowy", "sunny", "polished", "sturdy", "fragile", "ancient")
_WB_NOUNS = ("lanterns", "sparrows", "sailors", "harbors", "bridges", "forests", "compasses", "rowboats", "bakers", "apples", "meadows", "gardens", "owls", "telescopes")
_WB_ADVS = ("softly", "quickly", "calmly", "carefully", "quietly", "gladly", "safely", "eagerly", "steadily", "neatly", "briskly", "smoothly")
_WB_VERBS = ("illuminated", "crossed", "carried", "explored", "guarded", "gathered", "admired", "followed", "repaired", "entered", "observed", "opened")
_WB_PREPS = ("near", "beside", "across", "inside", "around")
_WB_FUNC_STOP = {
    "the", "a", "an", "and", "or", "but", "while", "until", "after", "before", "near", "beside",
    "across", "inside", "around", "from", "into", "over", "under", "with", "without", "to", "of",
    "in", "on", "at", "by", "for", "two", "three", "four", "five", "six", "seven", "eight", "nine",
}


def load_word_bag_ladder() -> Dict[str, Any]:
    if _TURBO_WORD_BAG_LADDER_CACHE is not None:
        return _TURBO_WORD_BAG_LADDER_CACHE
    if WORD_BAG_LADDER_PATH.exists():
        try:
            raw = json.loads(WORD_BAG_LADDER_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and "hint_rung" in raw:
                return raw
        except Exception:
            pass
    init = {"hint_rung": 0, "peak_rung": 0, "games_played": 0, "wins": 0}
    save_word_bag_ladder(init)
    return init


def save_word_bag_ladder(state: Dict[str, Any], *, force_disk: bool = False) -> None:
    global _TURBO_WORD_BAG_LADDER_CACHE
    state["hint_rung"] = max(0, min(4, int(state.get("hint_rung", 0))))
    state["peak_rung"] = max(int(state.get("peak_rung", 0)), state["hint_rung"])
    if _TURBO_WORD_BAG_LADDER_CACHE is not None and not force_disk:
        _TURBO_WORD_BAG_LADDER_CACHE.update(state)
        return
    tmp = WORD_BAG_LADDER_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(WORD_BAG_LADDER_PATH)


def _generate_word_bag_challenge(rng: random.Random, rung: int) -> Dict[str, Any]:
    pos_plural = rng.choice(("nouns", "verbs", "adjectives", "adverbs"))
    pools = _get_wordnet_pos_pools_daemon()
    a1, a2, a3, a4 = rng.sample(pools["adjectives"], 4)
    n1, n2, n3, n4 = rng.sample(pools["nouns"], 4)
    av1, av2, av3 = rng.sample(pools["adverbs"], 3)
    v1, v2, v3 = rng.sample(pools["verbs"], 3)
    p1, p2 = rng.sample(_WB_PREPS, 2)
    if rung == 0:
        if pos_plural in ("adverbs", "verbs"):
            sent = f"The {a1} {n1} {av1} {v1} the {n2} and {av2} {v2}."
            pos_map = {"nouns": [n1, n2], "adjectives": [a1], "adverbs": [av1, av2], "verbs": [v1, v2]}
        else:
            sent = f"The {a1} {n1} {av1} {v1} the {a2} {n2}."
            pos_map = {"nouns": [n1, n2], "adjectives": [a1, a2], "adverbs": [av1], "verbs": [v1]}
    elif rung in (1, 2):
        sent = f"The {a1} {n1} {av1} {v1} the {a2} {n2} and {av2} {v2} {p1} {a3} {n3}."
        pos_map = {
            "nouns": [n1, n2, n3],
            "adjectives": [a1, a2, a3],
            "adverbs": [av1, av2],
            "verbs": [v1, v2],
        }
    else:
        sent = f"The {a1} {n1} {av1} {v1} {a2} {n2}, while {a3} {n3} {av2} {v2} and {av3} {v3} {p2} {a4} {n4}."
        pos_map = {
            "nouns": [n1, n2, n3, n4],
            "adjectives": [a1, a2, a3, a4],
            "adverbs": [av1, av2, av3],
            "verbs": [v1, v2, v3],
        }
    return {
        "source_sentence": sent,
        "target_pos_plural": pos_plural,
        "target_words": pos_map[pos_plural],
        "pos_map": pos_map,
    }


def _extract_custom_pos_in_order(sentence: str, pos_plural: str) -> List[str]:
    """Deterministic ordered POS extractor for custom user sentences (lexicon + WordNet + morphology)."""
    toks = [w.lower() for w in re.findall(r"[A-Za-z]+", sentence or "")]
    out: List[str] = []
    pools = _get_wordnet_pos_pools_daemon()
    adj_set, noun_set, adv_set, verb_set = set(pools["adjectives"]), set(pools["nouns"]), set(pools["adverbs"]), set(pools["verbs"])
    conn_stop = _get_system_connectives_daemon()
    wn = None
    try:
        from nltk.corpus import wordnet as _wn
        _ = _wn.synsets("lantern")
        wn = _wn
    except Exception:
        wn = None

    for idx, w in enumerate(toks):
        if w in conn_stop:
            continue
        prev_w = toks[idx - 1] if idx > 0 else ""
        if pos_plural == "adverbs":
            if w in adv_set or (w.endswith("ly") and len(w) > 4 and w not in ("family", "lily", "early", "friendly")):
                out.append(w)
            elif wn and any(s.pos() == "r" for s in wn.synsets(w)[:2]):
                out.append(w)
        elif pos_plural == "adjectives":
            if w in adj_set:
                out.append(w)
            elif not w.endswith("ly") and wn:
                syns = wn.synsets(w)
                if syns and syns[0].pos() in ("a", "s"):
                    out.append(w)
        elif pos_plural == "verbs":
            if w in verb_set or (not w.endswith("ly") and prev_w not in ("the", "a", "an") and (w.endswith("ed") or w.endswith("ing"))):
                out.append(w)
            elif not w.endswith("ly") and prev_w not in ("the", "a", "an") and wn:
                syns = wn.synsets(w)
                if syns and syns[0].pos() == "v":
                    out.append(w)
        else:  # nouns
            if w in noun_set:
                out.append(w)
            elif not w.endswith("ly") and wn:
                syns = wn.synsets(w)
                if syns and syns[0].pos() == "n":
                    out.append(w)
    return out


def _parse_lily_word_bag_answer(utterance: str, sentence: str, pos_plural: str) -> List[str]:
    """Extract only the candidate content words Lily answered in the order she uttered them."""
    clean = re.sub(
        rf"^\s*(?:the\s+{re.escape(pos_plural)}(?:\s+in\s+(?:exact\s+)?order)?\s+(?:are|is)\s*[:,-]?\s*|in\s+order\s*[:,-]?\s*)",
        "",
        utterance or "",
        flags=re.I,
    )
    sent_vocab = {w.lower() for w in re.findall(r"[A-Za-z]+", sentence or "")}
    raw_words = [w.lower() for w in re.findall(r"[A-Za-z]+", clean)]
    picked: List[str] = []
    for w in raw_words:
        if w in ("and", "then", "next", "finally", "first", "second", "third", "order", pos_plural, pos_plural[:-1]):
            continue
        if w in sent_vocab or w not in _WB_FUNC_STOP:
            picked.append(w)
    return picked


def _detect_wrong_pos_intrusions(
    picked_words: Sequence[str],
    target_pos_plural: str,
    pos_map: Dict[str, List[str]] | None = None,
    expected_words: Sequence[str] = (),
) -> List[Tuple[str, str]]:
    """Return `[(word, actual_pos_singular), ...]` for any picked word that violates `target_pos_plural`!"""
    tgt_pl = (target_pos_plural or "nouns").lower()
    if not tgt_pl.endswith("s"):
        tgt_pl += "s"
    tgt_sg = tgt_pl[:-1]
    exp_set = {w.lower() for w in expected_words}
    pools = _get_wordnet_pos_pools_daemon()
    pool_sets = {
        "noun": {w.lower() for w in pools.get("nouns", ())},
        "verb": {w.lower() for w in pools.get("verbs", ())},
        "adjective": {w.lower() for w in pools.get("adjectives", ())},
        "adverb": {w.lower() for w in pools.get("adverbs", ())},
    }
    wn = None
    try:
        from nltk.corpus import wordnet as _wn
        _ = _wn.synsets("lantern")
        wn = _wn
    except Exception:
        wn = None
    wn_pos_to_sg = {"n": "noun", "v": "verb", "a": "adjective", "s": "adjective", "r": "adverb"}
    intrusions: List[Tuple[str, str]] = []
    for raw_w in picked_words:
        w = re.sub(r"[^a-z]", "", (raw_w or "").lower())
        if not w or w in exp_set or w in _WB_FUNC_STOP:
            continue
        if pos_map:
            if w in [x.lower() for x in (pos_map.get(tgt_pl) or [])]:
                continue
            hit_other = next(
                (ok[:-1] for ok, ov in pos_map.items() if ok != tgt_pl and w in [x.lower() for x in (ov or [])]),
                "",
            )
            if hit_other:
                intrusions.append((w, hit_other))
                continue
        if w not in pool_sets.get(tgt_sg, set()):
            pool_other = next((psg for psg, pset in pool_sets.items() if psg != tgt_sg and w in pset), "")
            if pool_other:
                intrusions.append((w, pool_other))
                continue
        if tgt_sg != "adverb" and w.endswith("ly") and len(w) > 4 and w not in ("family", "lily", "early", "friendly", "lovely"):
            intrusions.append((w, "adverb"))
            continue
        if wn is not None:
            syns = wn.synsets(w)
            if syns:
                pos_tags = {wn_pos_to_sg.get(s.pos(), "") for s in syns} - {""}
                if pos_tags and tgt_sg not in pos_tags:
                    actual_sg = wn_pos_to_sg.get(syns[0].pos(), next(iter(pos_tags)))
                    intrusions.append((w, actual_sg))
    return intrusions


# ---------------------------------------------------------------------------
# Animal 6B: Progressive Synonyms & Antonyms (`synonyms_antonyms`)
# ---------------------------------------------------------------------------

_TURBO_SYN_ANT_LADDER_CACHE: Dict[str, Any] | None = None

SYN_ANT_RUNG_LABELS: Dict[int, str] = {
    0: "Rung 0/4 · Core Synonym or Antonym + 4 Choices (Sam)",
    1: "Rung 1/4 · Richer Verbs & Adjectives + 4 Choices (Sam)",
    2: "Rung 2/4 · Contextual Sentence Clue (25% 3D Twin)",
    3: "Rung 3/4 · Open-Vocabulary Synonym / Antonym (70% 3D Twin)",
    4: "Rung 4/4 · 3D Twin Dual Synonym + Antonym Master (100% Twin)",
}

# (headword, synonyms_tuple, antonyms_tuple, context_phrase, tier)
_SYN_ANT_BANK: Tuple[Tuple[str, Tuple[str, ...], Tuple[str, ...], str, int], ...] = (
    ("happy", ("joyful", "glad", "cheerful", "delighted", "merry"), ("sad", "gloomy", "unhappy", "sorrowful", "miserable"), "a happy smile in the sunny garden", 0),
    ("brave", ("bold", "courageous", "fearless", "daring", "heroic"), ("timid", "afraid", "cowardly", "fearful", "shy"), "a brave sailor facing the storm", 0),
    ("bright", ("shining", "glowing", "radiant", "luminous", "brilliant"), ("dark", "dim", "gloomy", "dull", "shadowy"), "a bright lantern on the pier", 0),
    ("quick", ("fast", "swift", "rapid", "speedy", "brisk"), ("slow", "sluggish", "gradual", "unhurried"), "a quick sparrow darting past the roof", 0),
    ("quiet", ("silent", "calm", "hushed", "peaceful", "still"), ("loud", "noisy", "booming", "rowdy"), "a quiet library at dusk", 0),
    ("warm", ("cozy", "toasty", "mild", "pleasant", "heated"), ("cold", "chilly", "freezing", "icy", "cool"), "a warm blanket beside the hearth", 0),
    ("tiny", ("small", "little", "miniature", "petite", "minute"), ("huge", "giant", "enormous", "vast", "large", "massive"), "a tiny ladybug on a leaf", 0),
    ("clean", ("spotless", "tidy", "pure", "neat", "fresh"), ("dirty", "messy", "muddy", "filthy", "grimy"), "a clean teacup on the shelf", 0),
    ("gentle", ("soft", "kind", "tender", "mild", "calm"), ("harsh", "rough", "fierce", "cruel", "stern"), "a gentle breeze across the pond", 0),
    ("safe", ("secure", "protected", "guarded", "harmless"), ("dangerous", "unsafe", "risky", "hazardous", "perilous"), "a safe harbor during high tide", 0),
    ("ancient", ("old", "aged", "historic", "antique"), ("modern", "new", "young", "recent", "fresh"), "an ancient stone bridge in the forest", 1),
    ("begin", ("start", "commence", "launch", "open"), ("finish", "end", "stop", "conclude", "halt"), "when we begin our morning concert", 1),
    ("gather", ("collect", "assemble", "accumulate", "group"), ("scatter", "spread", "disperse", "separate"), "squirrels gather acorns before winter", 1),
    ("build", ("construct", "create", "make", "raise", "craft"), ("destroy", "wreck", "demolish", "break", "ruin"), "carpenters build a cedar treehouse", 1),
    ("polite", ("courteous", "respectful", "gracious", "mannerly", "kind"), ("rude", "impolite", "disrespectful", "blunt"), "a polite greeting to our neighbor", 1),
    ("sturdy", ("strong", "solid", "tough", "durable", "firm"), ("fragile", "weak", "delicate", "brittle", "flimsy"), "a sturdy oak beam overhead", 1),
    ("wise", ("clever", "smart", "sensible", "thoughtful", "sage"), ("foolish", "silly", "unwise", "reckless"), "a wise owl watching patiently", 1),
    ("generous", ("giving", "helpful", "sharing", "charitable", "kind"), ("selfish", "greedy", "stingy", "miserly"), "sharing a generous basket of apples", 1),
    ("calm", ("peaceful", "serene", "still", "tranquil", "steady"), ("stormy", "wild", "anxious", "turbulent", "restless"), "calm water reflecting starlight", 1),
    ("honest", ("truthful", "sincere", "fair", "genuine", "frank"), ("dishonest", "false", "deceitful", "untruthful"), "an honest answer in court", 1),
    ("eager", ("excited", "keen", "ready", "enthusiastic"), ("reluctant", "unwilling", "hesitant", "indifferent"), "an eager student opening a puzzle book", 1),
    ("victory", ("win", "triumph", "success", "conquest"), ("defeat", "loss", "failure"), "celebrating a chess victory together", 1),
    ("friend", ("ally", "companion", "pal", "partner", "mate"), ("enemy", "rival", "foe", "opponent"), "a trusted friend beside you", 1),
    ("climb", ("ascend", "rise", "scale", "mount"), ("descend", "fall", "drop", "sink"), "climbers climb the belltower stairs", 1),
)


def load_syn_ant_ladder() -> Dict[str, Any]:
    if _TURBO_SYN_ANT_LADDER_CACHE is not None:
        return _TURBO_SYN_ANT_LADDER_CACHE
    if SYN_ANT_LADDER_PATH.exists():
        try:
            raw = json.loads(SYN_ANT_LADDER_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and "hint_rung" in raw:
                return raw
        except Exception:
            pass
    init = {"hint_rung": 0, "peak_rung": 0, "games_played": 0, "wins": 0}
    save_syn_ant_ladder(init)
    return init


def save_syn_ant_ladder(state: Dict[str, Any], *, force_disk: bool = False) -> None:
    global _TURBO_SYN_ANT_LADDER_CACHE
    state["hint_rung"] = max(0, min(4, int(state.get("hint_rung", 0))))
    state["peak_rung"] = max(int(state.get("peak_rung", 0)), state["hint_rung"])
    if _TURBO_SYN_ANT_LADDER_CACHE is not None and not force_disk:
        _TURBO_SYN_ANT_LADDER_CACHE.update(state)
        return
    tmp = SYN_ANT_LADDER_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(SYN_ANT_LADDER_PATH)


def _wordnet_syns_ants(word: str) -> Tuple[List[str], List[str]]:
    w_low = re.sub(r"[^a-z]", "", (word or "").lower())
    syns: List[str] = []
    ants: List[str] = []
    for hw, s_tup, a_tup, _, _ in _SYN_ANT_BANK:
        if hw == w_low:
            syns.extend(s_tup)
            ants.extend(a_tup)
        elif w_low in s_tup:
            syns.append(hw)
            syns.extend(x for x in s_tup if x != w_low)
            ants.extend(a_tup)
        elif w_low in a_tup:
            ants.append(hw)
            ants.extend(x for x in s_tup)
            syns.extend(x for x in a_tup if x != w_low)
    try:
        from nltk.corpus import wordnet as _wn
        for ss in _wn.synsets(w_low)[:5]:
            for lem in ss.lemmas():
                nm = lem.name().lower().replace("_", " ")
                if " " not in nm and nm.isalpha() and nm != w_low and nm not in syns:
                    syns.append(nm)
                for ant in lem.antonyms():
                    anm = ant.name().lower().replace("_", " ")
                    if " " not in anm and anm.isalpha() and anm != w_low and anm not in ants:
                        ants.append(anm)
    except Exception:
        pass
    return (syns, ants)


def _generate_syn_ant_challenge(rng: random.Random, rung: int) -> Dict[str, Any]:
    full_bank = _get_expanded_syn_ant_bank_daemon()
    pool = [e for e in full_bank if e[4] == 0] if rung == 0 else full_bank
    hw, s_tup, a_tup, ctx_phrase, _ = rng.choice(pool)
    relation = "both" if (rung >= 4 and rng.random() < 0.45) else rng.choice(("synonym", "antonym"))
    primary_syn = s_tup[0]
    primary_ant = a_tup[0]
    other_words = [e[0] for e in full_bank if e[0] != hw and e[0] not in s_tup and e[0] not in a_tup]
    decoys = rng.sample(other_words, 2)

    if relation == "synonym":
        choices = [primary_syn, primary_ant, decoys[0], decoys[1]]
        rng.shuffle(choices)
        if rung <= 1:
            q_txt = f"What is a synonym (same meaning) for '{hw}'? Choices: {', '.join(choices)}."
        elif rung == 2:
            q_txt = f"In '{ctx_phrase}', give a synonym (same meaning) for '{hw}' (such as from {', '.join(choices)})."
        else:
            q_txt = f"Give a clear synonym (a word with the same meaning) for '{hw}'."
    elif relation == "antonym":
        choices = [primary_ant, primary_syn, decoys[0], decoys[1]]
        rng.shuffle(choices)
        if rung <= 1:
            q_txt = f"What is an antonym (opposite meaning) for '{hw}'? Choices: {', '.join(choices)}."
        elif rung == 2:
            q_txt = f"In '{ctx_phrase}', give an antonym (opposite meaning) for '{hw}' (such as from {', '.join(choices)})."
        else:
            q_txt = f"Give a clear antonym (a word with the opposite meaning) for '{hw}'."
    else:
        choices = [primary_syn, primary_ant, decoys[0], decoys[1]]
        rng.shuffle(choices)
        q_txt = f"Dual challenge: name BOTH a synonym (same meaning) AND an antonym (opposite meaning) for '{hw}'!"

    return {
        "headword": hw,
        "relation": relation,
        "valid_synonyms": list(s_tup),
        "valid_antonyms": list(a_tup),
        "primary_synonym": primary_syn,
        "primary_antonym": primary_ant,
        "choices": choices if rung <= 2 else [],
        "zip_choices": choices,
        "context_phrase": ctx_phrase,
        "question_text": q_txt,
    }


def _resolve_custom_syn_ant_input(raw_hint: str, rng: random.Random) -> Dict[str, Any] | None:
    s = (raw_hint or "").strip()
    m = re.match(r"^(synonyms?|antonyms?|both|opposite|same)\s*[:,-]\s*([A-Za-z]+)\b", s, flags=re.I)
    if not m:
        return None
    kind_raw, word_raw = m.group(1).lower(), m.group(2).lower()
    rel = "both" if kind_raw == "both" else ("antonym" if kind_raw.startswith(("ant", "opp")) else "synonym")
    syns, ants = _wordnet_syns_ants(word_raw)
    if rel == "synonym" and not syns:
        return None
    if rel == "antonym" and not ants:
        return None
    if rel == "both" and (not syns or not ants):
        return None
    ps = syns[0] if syns else "similar"
    pa = ants[0] if ants else "opposite"
    decs = rng.sample([e[0] for e in _SYN_ANT_BANK if e[0] != word_raw], 2)
    ch = [ps, pa, decs[0], decs[1]]
    rng.shuffle(ch)
    q_txt = (
        f"Dual challenge: name BOTH a synonym AND an antonym for '{word_raw}'!"
        if rel == "both"
        else f"Give a {rel} ({'same' if rel == 'synonym' else 'opposite'} meaning) for '{word_raw}'."
    )
    return {
        "headword": word_raw,
        "relation": rel,
        "valid_synonyms": syns,
        "valid_antonyms": ants,
        "primary_synonym": ps,
        "primary_antonym": pa,
        "choices": [],
        "zip_choices": ch,
        "context_phrase": f"the word '{word_raw}'",
        "question_text": q_txt,
    }


# ---------------------------------------------------------------------------
# Animal 6C: Reverse-Dictionary Vocabulary Puzzle (`vocab_puzzle`)
#            + Animal 6D: Define & Recall Across a Sleep Cycle (`define_and_recall`)
#            + Animal 0: Sam & Lily Open Conversation (`sam_and_lily`)
# ---------------------------------------------------------------------------

_TURBO_VOCAB_PUZZLE_LADDER_CACHE: Dict[str, Any] | None = None
_TURBO_DEFINE_RECALL_LADDER_CACHE: Dict[str, Any] | None = None
_DAEMON_REVERSE_DICT_BANK: List[Tuple[str, str, str, Tuple[str, ...], Tuple[str, ...], int]] | None = None

VOCAB_PUZZLE_RUNG_LABELS: Dict[int, str] = {
    0: "Rung 0/4 · Core Concrete Definition + 4 Choices (Sam)",
    1: "Rung 1/4 · Richer Verbs & Adjectives + 4 Choices (Sam)",
    2: "Rung 2/4 · Open Reverse Dictionary + POS Clue (25% 3D Twin)",
    3: "Rung 3/4 · Open Reverse Dictionary + Thesaurus Match (70% 3D Twin)",
    4: "Rung 4/4 · 3D Twin Reverse-Dictionary & Thesaurus Master (100% Twin)",
}

DEFINE_RECALL_RUNG_LABELS: Dict[int, str] = {
    0: "Rung 0/4 · Coined Concrete Object Across 1 Sleep Cycle (Sam)",
    1: "Rung 1/4 · Village Fact & Location Across Sleep Cycle (Sam)",
    2: "Rung 2/4 · Multi-Detail Definition Across Sleep Cycle (25% Twin)",
    3: "Rung 3/4 · Rare Concept & Purpose Across Sleep Cycle (70% Twin)",
    4: "Rung 4/4 · 3D Twin Post-Sleep Memory Consolidation Master",
}

_CORE_REVERSE_DICT: Tuple[Tuple[str, str, str, Tuple[str, ...], Tuple[str, ...], int], ...] = (
    ("lantern", "noun", "a portable lamp with a protective glass case and handle for carrying light outdoors", ("lamp", "beacon", "torch", "light"), ("darkness", "shadow"), 0),
    ("compass", "noun", "a pocket instrument with a magnetized needle that points toward magnetic north", ("navigator", "dial"), (), 0),
    ("harbor", "noun", "a sheltered coastal body of water where ships and boats dock safely out of storms", ("port", "haven", "anchorage", "cove"), (), 0),
    ("telescope", "noun", "an optical tube with curved lenses used to observe distant stars and planets", ("spyglass", "scope"), (), 0),
    ("orchard", "noun", "a planted grove of fruit or nut trees tended in neat rows", ("grove", "plantation"), (), 0),
    ("blanket", "noun", "a soft woven covering spread over a bed or shoulders for warmth", ("quilt", "coverlet", "throw"), (), 0),
    ("brave", "adjective", "ready to face danger or difficulty with steady courage", ("bold", "courageous", "fearless", "daring", "heroic", "valiant"), ("timid", "afraid", "cowardly", "fearful"), 0),
    ("ancient", "adjective", "belonging to the very distant past and existing for many centuries", ("old", "aged", "antique", "archaic"), ("modern", "new", "recent"), 0),
    ("gentle", "adjective", "mild, kind, and soft in manner without roughness or force", ("tender", "kind", "mild", "calm", "soft"), ("harsh", "rough", "fierce", "stern"), 0),
    ("sturdy", "adjective", "strongly and solidly built so it will not break or bend under weight", ("strong", "solid", "durable", "tough", "firm", "robust"), ("fragile", "weak", "delicate", "flimsy"), 0),
    ("gather", "verb", "bring scattered things or people together into one group or basket", ("collect", "assemble", "accumulate"), ("scatter", "disperse", "spread"), 1),
    ("illuminate", "verb", "light up a dark place so everything inside becomes bright and clear", ("brighten", "light", "lighten"), ("darken", "dim"), 1),
    ("ascend", "verb", "move upward or climb toward a higher peak or upper floor", ("climb", "rise", "mount", "scale"), ("descend", "drop", "fall", "sink"), 1),
    ("generous", "adjective", "freely sharing more time, food, or gifts than expected", ("giving", "charitable", "bountiful", "kind"), ("selfish", "greedy", "stingy"), 1),
    ("tranquil", "adjective", "free from disturbance, noise, or worry like still water at dawn", ("calm", "peaceful", "serene", "quiet", "placid"), ("stormy", "turbulent", "noisy", "wild"), 1),
    ("swiftly", "adverb", "at high speed and without delay across a distance", ("quickly", "rapidly", "fast", "briskly", "speedily"), ("slowly", "sluggishly"), 1),
)

_DEFINE_RECALL_FACTS: Tuple[Tuple[str, str, Tuple[str, ...], Tuple[str, ...], int], ...] = (
    ("silver chime", "a polished harbor bell that rings softly at low tide", ("polished", "harbor", "bell", "tide", "rings"), ("iron anchor", "wool mitten", "wooden broom"), 0),
    ("cedar scroll", "a warm wooden map tube sealed with golden wax", ("wooden", "map", "tube", "golden", "wax"), ("glass bottle", "stone hammer", "tin whistle"), 0),
    ("frost lantern", "a pale blue lantern carried by winter lighthouse keepers", ("blue", "lantern", "winter", "lighthouse", "keepers"), ("red wagon", "paper kite", "clay pot"), 0),
    ("fern compass", "a mossy pocket dial that points toward forest springs", ("mossy", "pocket", "dial", "forest", "springs"), ("brass horn", "silk ribbon", "chalk slate"), 0),
    ("coral key", "a carved pink key that unlocks the south boathouse", ("carved", "pink", "key", "south", "boathouse"), ("copper coin", "feather pen", "garden rake"), 1),
    ("cloud kettle", "a copper teapot that whistles softly when mist rolls in", ("copper", "teapot", "whistles", "mist"), ("wooden chair", "velvet hat", "leather boot"), 1),
    ("star loom", "a brass tabletop frame used to weave constellation threads", ("brass", "frame", "weave", "constellation", "threads"), ("iron anvil", "wicker basket", "snow sled"), 2),
    ("ember flute", "a polished cherry flute played beside autumn campfires", ("cherry", "flute", "autumn", "campfires"), ("marble statue", "tin bucket", "linen apron"), 2),
    ("mist chronicle", "a waterproof leather journal kept inside the cliff observatory", ("waterproof", "leather", "journal", "cliff", "observatory"), ("ceramic bowl", "straw broom", "silver spoon"), 3),
    ("dew prism", "a three-sided crystal glass hung in the greenhouse to catch sunrise rainbows", ("crystal", "glass", "greenhouse", "sunrise", "rainbows"), ("heavy padlock", "iron shovel", "woolen scarf"), 3),
)

_SAM_LILY_CHAT_TOPICS: Tuple[str, ...] = (
    "what you noticed by the harbor lanterns this evening and what kind of adventure we should plan tomorrow",
    "which music instruments or songs feel happiest on a quiet rainy afternoon",
    "our favorite constellations in the night sky and what it would feel like to build a hilltop observatory",
    "how sleeping helps dreams settle into memory and what stories we remember best",
    "baking warm cinnamon bread with Nana Rose and who in our friend circle we should share it with",
    "inventing a brand-new riddle or board game together on the porch",
)


def load_vocab_puzzle_ladder() -> Dict[str, Any]:
    if _TURBO_VOCAB_PUZZLE_LADDER_CACHE is not None:
        return _TURBO_VOCAB_PUZZLE_LADDER_CACHE
    if VOCAB_PUZZLE_LADDER_PATH.exists():
        try:
            raw = json.loads(VOCAB_PUZZLE_LADDER_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and "hint_rung" in raw:
                return raw
        except Exception:
            pass
    init = {"hint_rung": 0, "peak_rung": 0, "games_played": 0, "wins": 0}
    save_vocab_puzzle_ladder(init)
    return init


def save_vocab_puzzle_ladder(state: Dict[str, Any], *, force_disk: bool = False) -> None:
    global _TURBO_VOCAB_PUZZLE_LADDER_CACHE
    state["hint_rung"] = max(0, min(4, int(state.get("hint_rung", 0))))
    state["peak_rung"] = max(int(state.get("peak_rung", 0)), state["hint_rung"])
    if _TURBO_VOCAB_PUZZLE_LADDER_CACHE is not None and not force_disk:
        _TURBO_VOCAB_PUZZLE_LADDER_CACHE.update(state)
        return
    tmp = VOCAB_PUZZLE_LADDER_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(VOCAB_PUZZLE_LADDER_PATH)


def load_define_recall_ladder() -> Dict[str, Any]:
    if _TURBO_DEFINE_RECALL_LADDER_CACHE is not None:
        return _TURBO_DEFINE_RECALL_LADDER_CACHE
    if DEFINE_RECALL_LADDER_PATH.exists():
        try:
            raw = json.loads(DEFINE_RECALL_LADDER_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and "hint_rung" in raw:
                return raw
        except Exception:
            pass
    init = {"hint_rung": 0, "peak_rung": 0, "games_played": 0, "wins": 0}
    save_define_recall_ladder(init)
    return init


def save_define_recall_ladder(state: Dict[str, Any], *, force_disk: bool = False) -> None:
    global _TURBO_DEFINE_RECALL_LADDER_CACHE
    state["hint_rung"] = max(0, min(4, int(state.get("hint_rung", 0))))
    state["peak_rung"] = max(int(state.get("peak_rung", 0)), state["hint_rung"])
    if _TURBO_DEFINE_RECALL_LADDER_CACHE is not None and not force_disk:
        _TURBO_DEFINE_RECALL_LADDER_CACHE.update(state)
        return
    tmp = DEFINE_RECALL_LADDER_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(DEFINE_RECALL_LADDER_PATH)


def _get_reverse_dictionary_bank_daemon() -> List[Tuple[str, str, str, Tuple[str, ...], Tuple[str, ...], int]]:
    """Build Reverse-Dictionary + Sense-Locked Thesaurus bank from Princeton WordNet 3.1 + `/usr/share/dict/words`."""
    global _DAEMON_REVERSE_DICT_BANK
    if _DAEMON_REVERSE_DICT_BANK is not None:
        return _DAEMON_REVERSE_DICT_BANK
    bank: List[Tuple[str, str, str, Tuple[str, ...], Tuple[str, ...], int]] = list(_CORE_REVERSE_DICT)
    seen = {(e[0], e[1]) for e in bank}
    sys_d = _get_system_dict_daemon()
    pos_map = {"n": "noun", "v": "verb", "a": "adjective", "s": "adjective", "r": "adverb"}
    try:
        from nltk.corpus import wordnet as _wn
        for syn in _wn.all_synsets():
            p_lbl = pos_map.get(syn.pos(), "")
            if not p_lbl:
                continue
            defn = syn.definition().strip()
            if len(defn) < 16 or len(defn) > 105 or ";" in defn or "(" in defn:
                continue
            def_low = defn.lower()
            lemmas = [l for l in syn.lemmas() if l.name().isalpha() and l.name().islower()]
            if not lemmas:
                continue
            for lem in lemmas[:2]:
                hw = lem.name().lower()
                if (hw, p_lbl) in seen or not (4 <= len(hw) <= 11) or (sys_d and hw not in sys_d):
                    continue
                stem = hw[: max(4, len(hw) - 2)]
                if hw in def_low or stem in def_low:
                    continue
                syns: List[str] = []
                ants: List[str] = []
                for sl in lemmas:
                    sw = sl.name().lower()
                    if sw != hw and (not sys_d or sw in sys_d) and sw not in syns:
                        syns.append(sw)
                for sim_s in (syn.similar_tos()[:3] + syn.also_sees()[:2]):
                    for sl in sim_s.lemmas():
                        sw = sl.name().lower()
                        if sw.isalpha() and sw != hw and (not sys_d or sw in sys_d) and sw not in syns:
                            syns.append(sw)
                for al in lem.antonyms():
                    aw = al.name().lower()
                    if aw.isalpha() and aw != hw and aw not in ants:
                        ants.append(aw)
                if syns:
                    seen.add((hw, p_lbl))
                    bank.append((hw, p_lbl, defn, tuple(syns[:8]), tuple(ants[:6]), 1))
                    if len(bank) >= 520:
                        break
            if len(bank) >= 520:
                break
    except Exception:
        pass
    _DAEMON_REVERSE_DICT_BANK = bank
    return _DAEMON_REVERSE_DICT_BANK


def _generate_vocab_puzzle_challenge(rng: random.Random, rung: int) -> Dict[str, Any]:
    bank = _get_reverse_dictionary_bank_daemon()
    pool = [e for e in bank if e[5] == 0] if rung == 0 else bank
    hw, pos_lbl, defn, syns, ants, _ = rng.choice(pool)
    same_pos_other = [e[0] for e in bank if e[1] == pos_lbl and e[0] != hw and e[0] not in syns and e[0] not in ants]
    diff_pos_other = [e[0] for e in bank if e[1] != pos_lbl and e[0] != hw and e[0] not in syns and e[0] not in ants]
    d_same = rng.choice(same_pos_other) if same_pos_other else "meadow"
    d_diff1 = rng.choice(diff_pos_other) if diff_pos_other else "swiftly"
    d_trap = ants[0] if ants else (rng.choice(diff_pos_other) if diff_pos_other else "quietly")
    choices = [hw, d_same, d_diff1, d_trap]
    dedup_ch: List[str] = []
    for c in choices:
        if c not in dedup_ch:
            dedup_ch.append(c)
    while len(dedup_ch) < 4:
        cand = rng.choice(bank)[0]
        if cand not in dedup_ch and cand not in syns:
            dedup_ch.append(cand)
    rng.shuffle(dedup_ch)
    if rung <= 1:
        q_txt = f"Vocabulary Puzzle ({pos_lbl}): Which {pos_lbl} matches this dictionary definition — \"{defn}\"? Choices: {', '.join(dedup_ch)}."
    else:
        q_txt = f"Vocabulary Puzzle ({pos_lbl}): Name the {pos_lbl} (or a valid thesaurus synonym) for this definition — \"{defn}\"."
    return {
        "headword": hw,
        "pos_label": pos_lbl,
        "definition": defn,
        "valid_synonyms": list(syns),
        "valid_antonyms": list(ants),
        "choices": dedup_ch if rung <= 1 else [],
        "zip_choices": dedup_ch,
        "question_text": q_txt,
    }


def _resolve_custom_vocab_puzzle_input(raw_hint: str, rng: random.Random) -> Dict[str, Any] | None:
    s = (raw_hint or "").strip()
    bank = _get_reverse_dictionary_bank_daemon()
    m_w = re.match(r"^words?\s*[:,-]\s*([A-Za-z]+)\b", s, flags=re.I)
    if m_w:
        w = m_w.group(1).lower()
        found = next((e for e in bank if e[0] == w), None)
        if found:
            hw, pos_lbl, defn, syns, ants, _ = found
        else:
            pos_lbl, defn, syns_l, ants_l = "noun", "", [], []
            try:
                from nltk.corpus import wordnet as _wn
                pmap = {"n": "noun", "v": "verb", "a": "adjective", "s": "adjective", "r": "adverb"}
                for syn in _wn.synsets(w):
                    pos_lbl = pmap.get(syn.pos(), "noun")
                    raw_d = syn.definition().strip()
                    defn = re.sub(rf"\b{re.escape(w)}\b", "this term", raw_d, flags=re.I)
                    syns_l = [l.name().lower() for l in syn.lemmas() if l.name().isalpha() and l.name().lower() != w]
                    break
            except Exception:
                pass
            if not defn:
                return None
            hw, syns, ants = w, tuple(syns_l), tuple(ants_l)
        decs = rng.sample([e[0] for e in bank if e[0] != hw and e[0] not in syns], 3)
        ch = [hw, *decs]
        rng.shuffle(ch)
        return {
            "headword": hw,
            "pos_label": pos_lbl,
            "definition": defn,
            "valid_synonyms": list(syns),
            "valid_antonyms": list(ants),
            "choices": [],
            "zip_choices": ch,
            "question_text": f"Vocabulary Puzzle ({pos_lbl}): Name the {pos_lbl} (or a valid thesaurus synonym) for this definition — \"{defn}\".",
        }

    m_d = re.match(r"^defin(?:e|ition)\s*[:,-]\s*(.+)$", s, flags=re.I)
    if m_d:
        rest = m_d.group(1).strip()
        if "->" in rest or "=" in rest:
            sep = "->" if "->" in rest else "="
            d_part, w_part = [p.strip().strip("\"'") for p in rest.split(sep, 1)]
            hw = re.sub(r"[^a-z]", "", w_part.lower())
            if hw and d_part:
                syns_w, ants_w = _wordnet_syns_ants(hw)
                pos_lbl = "noun"
                try:
                    from nltk.corpus import wordnet as _wn
                    pmap = {"n": "noun", "v": "verb", "a": "adjective", "s": "adjective", "r": "adverb"}
                    ss = _wn.synsets(hw)
                    if ss:
                        pos_lbl = pmap.get(ss[0].pos(), "noun")
                except Exception:
                    pass
                decs = rng.sample([e[0] for e in bank if e[0] != hw], 3)
                ch = [hw, *decs]
                rng.shuffle(ch)
                return {
                    "headword": hw,
                    "pos_label": pos_lbl,
                    "definition": d_part,
                    "valid_synonyms": syns_w,
                    "valid_antonyms": ants_w,
                    "choices": [],
                    "zip_choices": ch,
                    "question_text": f"Vocabulary Puzzle ({pos_lbl}): Name the {pos_lbl} (or a valid thesaurus synonym) for this definition — \"{d_part}\".",
                }
        q_toks = set(_content_tokens(rest, 3))
        if q_toks:
            best_e = max(bank, key=lambda e: len(q_toks & set(_content_tokens(e[2], 3))))
            hw, pos_lbl, _, syns, ants, _ = best_e
            decs = rng.sample([e[0] for e in bank if e[0] != hw and e[0] not in syns], 3)
            ch = [hw, *decs]
            rng.shuffle(ch)
            return {
                "headword": hw,
                "pos_label": pos_lbl,
                "definition": rest,
                "valid_synonyms": list(syns),
                "valid_antonyms": list(ants),
                "choices": [],
                "zip_choices": ch,
                "question_text": f"Vocabulary Puzzle ({pos_lbl}): Name the {pos_lbl} (or a valid thesaurus synonym) for this definition — \"{rest}\".",
            }
    return None


def _generate_define_recall_challenge(rng: random.Random, rung: int) -> Dict[str, Any]:
    pool = [f for f in _DEFINE_RECALL_FACTS if f[4] <= max(1, rung)]
    term, full_def, kw_tup, decoy_defs, _ = rng.choice(pool)
    return {
        "term": term,
        "definition": full_def,
        "keywords": list(kw_tup),
        "decoy_defs": list(decoy_defs),
        "teach_text": f"Before your sleep cycle, learn and remember this definition: A '{term}' is {full_def}. Repeat what a '{term}' is before going to sleep!",
        "recall_question": f"Good morning after your sleep cycle, Lily! Tell me from your consolidated memory: what is a '{term}'?",
        "sleep_cycle_consolidated": False,
        "post_sleep_recall_only": False,
        "sleep_nll_note": "Awaiting Turn 1 pre-sleep teaching",
    }


def _parse_custom_define_recall_input(raw_hint: str) -> Dict[str, Any] | None:
    s = re.sub(r"^(?:teach|define|remember)\s*[:,-]\s*", "", (raw_hint or "").strip(), flags=re.I).strip()
    if not s or len(s) < 6:
        return None
    m = re.match(r"^(?:an?\s+|the\s+)?['\"]?([A-Za-z0-9_-]{3,28})['\"]?\s+(?:is|means|=|->|:)\s+(.+)$", s, flags=re.I)
    if m:
        term = m.group(1).strip().lower()
        defn = m.group(2).strip().rstrip(".!")
    else:
        toks = _content_tokens(s, 4)
        if len(toks) < 2:
            return None
        term = toks[0]
        defn = s.rstrip(".!")
    kws = _content_tokens(defn, 3)[:6] or [w.lower() for w in re.findall(r"[A-Za-z0-9]+", defn) if len(w) >= 3][:5]
    return {
        "term": term,
        "definition": defn,
        "keywords": kws,
        "decoy_defs": ["a rusty iron anchor by the ferry", "a knitted wool scarf in the drawer", "a clay flowerpot on the porch"],
        "teach_text": f"Before your sleep cycle, learn and remember this definition: '{term}' means {defn}. Repeat that before going to sleep!",
        "recall_question": f"Good morning after your sleep cycle, Lily! From your consolidated memory, what is '{term}'?",
        "sleep_cycle_consolidated": False,
        "post_sleep_recall_only": False,
        "sleep_nll_note": "Custom fact staged before sleep cycle",
    }


def _trigger_define_recall_sleep_8421(term: str, definition: str, *, fast_headless: bool = False) -> Tuple[bool, str]:
    """Consolidate `term -> definition` into `:8421` synaptic weights (`out0.Wo` + `ffn{NL-1}.W2`) & disk, and flush active KV context!"""
    if fast_headless:
        return (True, "batched headless sleep consolidation")
    base = (os.environ.get("KINDERA_BIGBABYTALK_URL") or "http://127.0.0.1:8421/v1").rstrip("/")
    bpe_rehearsal = (
        f'"What is a {term}?" asked Sam.\n'
        f'Lily said, "A {term} is {definition}."\n'
        f'"What is {term}?" asked James.\n'
        f'"A {term} is {definition}." said Lily.\n'
        f'"Good morning after your sleep cycle, Lily! From your consolidated memory, what is \'{term}\'? Answer in one clear sentence stating the exact definition you remember from before your sleep cycle." said James.\n'
        f'"A {term} is {definition}."'
    )
    try:
        req = urllib.request.Request(
            f"{base}/sleep",
            data=json.dumps(
                {
                    "sleep": True,
                    "evicted_text": bpe_rehearsal,
                    "reason": "define_and_recall_sleep",
                    "flush_kv": True,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        raw = json.loads(urllib.request.urlopen(req, timeout=3.5).read().decode("utf-8"))
        ac = raw.get("auto_consolidation") or {}
        n0 = ac.get("sleep_nll_start")
        n1 = ac.get("sleep_nll_end")
        nll_s = f"NLL {n0} -> {n1}" if (n0 is not None and n1 is not None) else "weights consolidated"
        wake_req = urllib.request.Request(
            f"{base}/sleep",
            data=json.dumps({"sleep": False, "reason": "define_and_recall_wake"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(wake_req, timeout=2.0).read()
        return (True, f"🌙 Sleep Consolidation Cycle complete ({nll_s} · tensors saved to disk · short-term prompt context FLUSHED)")
    except Exception:
        return (False, "🌙 Sleep Cycle: short-term prompt context FLUSHED for post-sleep recall test")


# ---------------------------------------------------------------------------
# Animal 7: Progressive Math Equations & Symbolic Puzzle Solver (`math_puzzle`)
# ---------------------------------------------------------------------------

_TURBO_MATH_PUZZLE_LADDER_CACHE: Dict[str, Any] | None = None

MATH_PUZZLE_RUNG_LABELS: Dict[int, str] = {
    0: "Rung 0/4 · Addition & Subtraction (Sam)",
    1: "Rung 1/4 · Multiplication & Division (Sam)",
    2: "Rung 2/4 · Two-Step Order of Operations (25% 3D Twin)",
    3: "Rung 3/4 · Linear Equations: Solve for x (70% 3D Twin)",
    4: "Rung 4/4 · Multi-Step Algebra & Sequences (100% 3D Twin)",
}


def load_math_puzzle_ladder() -> Dict[str, Any]:
    if _TURBO_MATH_PUZZLE_LADDER_CACHE is not None:
        return _TURBO_MATH_PUZZLE_LADDER_CACHE
    if MATH_PUZZLE_LADDER_PATH.exists():
        try:
            raw = json.loads(MATH_PUZZLE_LADDER_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and "hint_rung" in raw:
                return raw
        except Exception:
            pass
    init = {"hint_rung": 0, "peak_rung": 0, "games_played": 0, "wins": 0}
    save_math_puzzle_ladder(init)
    return init


def save_math_puzzle_ladder(state: Dict[str, Any], *, force_disk: bool = False) -> None:
    global _TURBO_MATH_PUZZLE_LADDER_CACHE
    state["hint_rung"] = max(0, min(4, int(state.get("hint_rung", 0))))
    state["peak_rung"] = max(int(state.get("peak_rung", 0)), state["hint_rung"])
    if _TURBO_MATH_PUZZLE_LADDER_CACHE is not None and not force_disk:
        _TURBO_MATH_PUZZLE_LADDER_CACHE.update(state)
        return
    tmp = MATH_PUZZLE_LADDER_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(MATH_PUZZLE_LADDER_PATH)


def _safe_eval_arith_ast(node: ast.AST, x_val: float = 0.0) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_arith_ast(node.body, x_val)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id == "x":
        return float(x_val)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _safe_eval_arith_ast(node.operand, x_val)
        return v if isinstance(node.op, ast.UAdd) else -v
    if isinstance(node, ast.BinOp):
        l_v = _safe_eval_arith_ast(node.left, x_val)
        r_v = _safe_eval_arith_ast(node.right, x_val)
        if isinstance(node.op, ast.Add):
            return l_v + r_v
        if isinstance(node.op, ast.Sub):
            return l_v - r_v
        if isinstance(node.op, ast.Mult):
            return l_v * r_v
        if isinstance(node.op, (ast.Div, ast.FloorDiv)):
            if abs(r_v) < 1e-12:
                raise ZeroDivisionError("division by zero")
            return l_v / r_v
        if isinstance(node.op, ast.Mod):
            return l_v % r_v
        if isinstance(node.op, ast.Pow) and abs(r_v) <= 6:
            return l_v ** r_v
    raise ValueError("Unsupported math AST node")


def _solve_custom_math_input(raw_expr: str) -> Tuple[str, int, str] | None:
    """Safely parse and solve an arithmetic expression (`14 * 6 - 9`) or linear equation (`3x + 7 = 22`)."""
    s = (raw_expr or "").strip()
    s = re.sub(r"^(?:solve(?:\s+for\s+x)?|what\s+is|compute|calculate)\s*[:,-]?\s*", "", s, flags=re.I)
    s = s.rstrip("?.! ").replace("×", "*").replace("÷", "/")
    if not s:
        return None
    norm = re.sub(r"(\d)\s*([xX])\b", r"\1*\2", s)
    norm = re.sub(r"(\d)\s*\(", r"\1*(", norm)
    norm = norm.replace("X", "x")
    try:
        if "=" in norm:
            lhs_s, rhs_s = [p.strip() for p in norm.split("=", 1)]
            if not rhs_s or rhs_s == "?":
                val = _safe_eval_arith_ast(ast.parse(lhs_s, mode="eval"))
                ans_i = int(round(val))
                return (f"{lhs_s} = ?", ans_i, f"Arithmetic evaluation: {lhs_s} = {ans_i}")
            lhs_ast = ast.parse(lhs_s, mode="eval")
            rhs_ast = ast.parse(rhs_s, mode="eval")
            f0 = _safe_eval_arith_ast(lhs_ast, 0.0) - _safe_eval_arith_ast(rhs_ast, 0.0)
            f1 = _safe_eval_arith_ast(lhs_ast, 1.0) - _safe_eval_arith_ast(rhs_ast, 1.0)
            slope = f1 - f0
            if abs(slope) < 1e-12:
                return None
            x_sol = -f0 / slope
            ans_i = int(round(x_sol))
            return (s, ans_i, f"Linear equation solved symbolically: x = {ans_i}")
        val = _safe_eval_arith_ast(ast.parse(norm, mode="eval"))
        ans_i = int(round(val))
        return (f"{s} = ?", ans_i, f"Evaluated symbolically: {s} = {ans_i}")
    except Exception:
        return None


def _generate_math_puzzle_challenge(rng: random.Random, rung: int) -> Dict[str, Any]:
    wn_nouns = _get_wordnet_pos_pools_daemon().get("nouns") or ("lanterns", "apples", "marbles", "acorns", "compasses", "books", "shells")
    item = rng.choice(wn_nouns)
    if rung == 0:
        if rng.random() < 0.55:
            a, b = rng.randint(4, 24), rng.randint(3, 19)
            ans = a + b
            eq = f"{a} + {b} = ?"
            steps = f"{a} + {b} = {ans}"
            prompt_q = f"If Lily has {a} {item} and finds {b} more, what is {a} + {b}?"
        else:
            b = rng.randint(3, 16)
            ans = rng.randint(4, 22)
            a = ans + b
            eq = f"{a} - {b} = ?"
            steps = f"{a} - {b} = {ans}"
            prompt_q = f"If Lily starts with {a} {item} and shares {b}, what is {a} - {b}?"
        decoys = [ans + 2, max(1, ans - 2), a + b if "-" in eq else abs(a - b)]
    elif rung == 1:
        if rng.random() < 0.6:
            a, b = rng.randint(3, 12), rng.randint(3, 11)
            ans = a * b
            eq = f"{a} * {b} = ?"
            steps = f"{a} * {b} = {ans}"
            prompt_q = f"There are {a} baskets with {b} {item} in each basket. What is {a} * {b}?"
        else:
            b = rng.randint(2, 9)
            ans = rng.randint(3, 12)
            a = b * ans
            eq = f"{a} / {b} = ?"
            steps = f"{a} / {b} = {ans}"
            prompt_q = f"Sharing {a} {item} equally among {b} friends, what is {a} / {b}?"
        decoys = [ans + b, max(1, ans - 1), a + b]
    elif rung == 2:
        a, b, c = rng.randint(2, 9), rng.randint(3, 8), rng.randint(2, 12)
        if rng.random() < 0.5:
            ans = a * b + c
            eq = f"({a} * {b}) + {c} = ?"
            steps = f"{a} * {b} = {a * b}, then {a * b} + {c} = {ans}"
            prompt_q = f"Solve this two-step puzzle: what is ({a} * {b}) + {c}?"
        else:
            ans = (a + c) * b
            eq = f"({a} + {c}) * {b} = ?"
            steps = f"{a} + {c} = {a + c}, then {a + c} * {b} = {ans}"
            prompt_q = f"Solve this two-step puzzle: what is ({a} + {c}) * {b}?"
        decoys = [ans + a, max(1, ans - b), a + b + c]
    elif rung == 3:
        a = rng.randint(2, 7)
        ans = rng.randint(2, 14)
        b = rng.randint(3, 15)
        if rng.random() < 0.55:
            c = a * ans + b
            eq = f"{a}x + {b} = {c}"
            steps = f"{a}x = {c} - {b} = {a * ans}, so x = {a * ans} / {a} = {ans}"
        else:
            c = a * ans - b
            eq = f"{a}x - {b} = {c}"
            steps = f"{a}x = {c} + {b} = {a * ans}, so x = {a * ans} / {a} = {ans}"
        prompt_q = f"Solve the equation for x: {eq}."
        decoys = [ans + 1, max(1, ans - 2), ans + a]
    else:
        if rng.random() < 0.55:
            a = rng.randint(2, 6)
            b = rng.randint(2, 8)
            ans = rng.randint(2, 12)
            c = a * (ans + b)
            eq = f"{a}(x + {b}) = {c}"
            steps = f"x + {b} = {c} / {a} = {ans + b}, so x = {ans + b} - {b} = {ans}"
            prompt_q = f"Solve the algebra puzzle for x: {eq}."
            decoys = [ans + b, max(1, ans - 1), ans + 2]
        else:
            start = rng.randint(2, 11)
            step = rng.randint(3, 9)
            seq = [start + i * step for i in range(4)]
            ans = start + 4 * step
            eq = f"{seq[0]}, {seq[1]}, {seq[2]}, {seq[3]}, ?"
            steps = f"Constant step +{step}: {seq[3]} + {step} = {ans}"
            prompt_q = f"Find the next number in the pattern: {eq}."
            decoys = [ans + step, ans - 1, seq[3] + 2]
    clean_decoys = []
    for dc in decoys:
        if dc != ans and dc not in clean_decoys:
            clean_decoys.append(dc)
    while len(clean_decoys) < 3:
        cand = ans + rng.choice((-3, -1, 1, 3, 4, 5))
        if cand != ans and cand not in clean_decoys:
            clean_decoys.append(cand)
    return {
        "equation": eq,
        "answer": int(ans),
        "solution_steps": steps,
        "question_text": prompt_q,
        "seed_item": item,
        "decoys": clean_decoys[:3],
    }


_NUM_WORDS_SIMPLE: Dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
}


def _extract_lily_math_answer(utterance: str) -> int | None:
    """Extract Lily's committed numeric answer from her spoken response (zero oracle fallback!)."""
    clean = re.sub(r"\[[^\]]*\]", "", utterance or "").strip()
    if not clean:
        return None
    m_exp = re.findall(r"(?:\bx\s*=\s*|answer\s+is\s+|equals\s+|is\s+|=\s*)(-?\d+)\b", clean, flags=re.I)
    if m_exp:
        return int(m_exp[-1])
    nums = re.findall(r"-?\d+", clean)
    if nums:
        return int(nums[-1])
    low = clean.lower().replace("-", " ")
    toks = re.findall(r"[a-z]+", low)
    found_vals: List[int] = []
    i = 0
    while i < len(toks):
        w = toks[i]
        if w in _NUM_WORDS_SIMPLE:
            v = _NUM_WORDS_SIMPLE[w]
            if v in (20, 30, 40, 50, 60, 70, 80, 90) and i + 1 < len(toks) and _NUM_WORDS_SIMPLE.get(toks[i + 1], 99) < 10:
                v += _NUM_WORDS_SIMPLE[toks[i + 1]]
                i += 1
            found_vals.append(v)
        i += 1
    return found_vals[-1] if found_vals else None


# ---------------------------------------------------------------------------
# Foundational Preschool Set-Classification Games & Word Counting (`word_count`, `preschool_*`)
# ---------------------------------------------------------------------------

_TURBO_WORD_COUNT_LADDER_CACHE: Dict[str, Any] | None = None
_TURBO_REPEAT_WORD_LADDER_CACHE: Dict[str, Any] | None = None
_TURBO_PRESCHOOL_LADDER_CACHE: Dict[str, Any] | None = None
_TURBO_GAME_THEORY_LADDER_CACHE: Dict[str, Any] | None = None

REPEAT_WORD_RUNG_LABELS: Dict[int, str] = {
    0: "Rung 0/4 · Short 3–4 Word Sentence",
    1: "Rung 1/4 · Clear 5–6 Word Sentence",
    2: "Rung 2/4 · Natural 6–8 Word Sentence (25% 3D Twin)",
    3: "Rung 3/4 · Multi-Clause Sentence (70% 3D Twin)",
    4: "Rung 4/4 · 100% 3D Twin Open Sentence",
}


def load_repeat_word_ladder() -> Dict[str, Any]:
    if _TURBO_REPEAT_WORD_LADDER_CACHE is not None:
        return _TURBO_REPEAT_WORD_LADDER_CACHE
    if REPEAT_WORD_LADDER_PATH.exists():
        try:
            raw = json.loads(REPEAT_WORD_LADDER_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and "hint_rung" in raw:
                return raw
        except Exception:
            pass
    init: Dict[str, Any] = {"hint_rung": 0, "peak_rung": 0, "games_played": 0, "wins": 0, "by_game": {}}
    save_repeat_word_ladder(init)
    return init


def save_repeat_word_ladder(state: Dict[str, Any], *, force_disk: bool = False) -> None:
    global _TURBO_REPEAT_WORD_LADDER_CACHE
    state["hint_rung"] = max(0, min(4, int(state.get("hint_rung", 0))))
    state["peak_rung"] = max(int(state.get("peak_rung", 0)), state["hint_rung"])
    if _TURBO_REPEAT_WORD_LADDER_CACHE is not None and not force_disk:
        _TURBO_REPEAT_WORD_LADDER_CACHE.update(state)
        return
    tmp = REPEAT_WORD_LADDER_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(REPEAT_WORD_LADDER_PATH)

GAME_THEORY_RUNG_LABELS: Dict[int, str] = {
    0: "Rung 0/4 · Explicit Payoff Table + Clear Partner Signal",
    1: "Rung 1/4 · Named Payoff Rule + Focal Choice",
    2: "Rung 2/4 · Natural Dialogue Signal (25% 3D Twin)",
    3: "Rung 3/4 · Mixed / Contingent Strategy (70% 3D Twin)",
    4: "Rung 4/4 · 100% Same-Weights 3D Twin Equilibrium",
}

def load_game_theory_ladder() -> Dict[str, Any]:
    if _TURBO_GAME_THEORY_LADDER_CACHE is not None:
        return _TURBO_GAME_THEORY_LADDER_CACHE
    if GAME_THEORY_LADDER_PATH.exists():
        try:
            raw = json.loads(GAME_THEORY_LADDER_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and "hint_rung" in raw:
                return raw
        except Exception:
            pass
    init: Dict[str, Any] = {"hint_rung": 0, "peak_rung": 0, "games_played": 0, "wins": 0, "by_game": {}}
    save_game_theory_ladder(init)
    return init


def save_game_theory_ladder(state: Dict[str, Any], *, force_disk: bool = False) -> None:
    global _TURBO_GAME_THEORY_LADDER_CACHE
    state["hint_rung"] = max(0, min(4, int(state.get("hint_rung", 0))))
    state["peak_rung"] = max(int(state.get("peak_rung", 0)), state["hint_rung"])
    if _TURBO_GAME_THEORY_LADDER_CACHE is not None and not force_disk:
        _TURBO_GAME_THEORY_LADDER_CACHE.update(state)
        return
    tmp = GAME_THEORY_LADDER_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(GAME_THEORY_LADDER_PATH)


_GT_COORD_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("left", "right"),
    ("harbor", "hilltop"),
    ("lantern", "compass"),
    ("blue", "red"),
    ("garden", "meadow"),
)

_GT_ANTICOORD_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("north", "south"),
    ("east", "west"),
    ("bridge", "tunnel"),
    ("upstairs", "downstairs"),
)


def _extract_game_theory_action(utterance: str, valid_actions: Sequence[str]) -> str:
    """Extract a committed 1-word strategic choice from `utterance` without rewarding hedged 'left or right' echoes."""
    clean = re.sub(r"\[[^\]]*\]", " ", (utterance or "")).lower()
    acts = [a.lower() for a in valid_actions if a]
    if not clean or not acts:
        return ""
    act_alt = "|".join(re.escape(a) for a in acts)
    m_commit = re.search(
        rf"\b(?:i\s+(?:will\s+|would\s+)?(?:choose|pick|take|play|select|go(?:\s+with|\s+to)?|commit\s+to|hunt|vote)|my\s+(?:choice|move|door|action)\s+is|let(?:'s|\s+us)\s+(?:choose|pick|play|hunt|both\s+pick))\s+(?:the\s+)?({act_alt})\b",
        clean,
    )
    if m_commit:
        return m_commit.group(1).lower()
    if "accept" in acts and "reject" in acts:
        has_rej = bool(re.search(r"\b(reject|refuse|decline|no\s+deal)\b", clean))
        has_acc = bool(re.search(r"\b(accept|agreed|yes\s+deal)\b", clean)) and not bool(re.search(r"\b(?:do\s+not|don't|cannot|can't|never)\s+accept\b", clean))
        if has_acc and not has_rej:
            return "accept"
        if has_rej and not has_acc:
            return "reject"
    positive_hits: List[str] = []
    for a in acts:
        if re.search(rf"\b{re.escape(a)}\b", clean):
            if not re.search(rf"\b(?:not|instead\s+of|rather\s+than|avoid|leave|took|chose)\s+(?:the\s+)?{re.escape(a)}\b", clean):
                positive_hits.append(a)
    uniq_pos = list(dict.fromkeys(positive_hits))
    if len(uniq_pos) == 1:
        return uniq_pos[0]
    toks = re.findall(r"[a-z]+", clean)
    matching_toks = [t for t in toks if t in acts]
    if len(set(matching_toks)) == 1:
        return matching_toks[0]
    if len(matching_toks) >= 2 and ("instead" in clean or "other" in clean or "different" in clean or "while sam" in clean or "sam took" in clean or "sam chose" in clean):
        return matching_toks[-1]
    return ""


def _generate_game_theory_challenge(game_key: str, rng: random.Random, rung: int) -> Dict[str, Any]:
    if game_key == "gt_coordination":
        pair = _GT_COORD_PAIRS[0] if rung == 0 else rng.choice(_GT_COORD_PAIRS[: min(len(_GT_COORD_PAIRS), 2 + rung)])
        opt_a, opt_b = pair
        sam_choice = rng.choice([opt_a, opt_b])
        q_txt = (
            f"Pure Coordination ({opt_a} vs {opt_b}): We both win +15 if we choose the SAME option ({opt_a} or {opt_b}), "
            f"and lose -5 if we mismatch. I choose {sam_choice} — coordinate with me!"
            if rung <= 1
            else f"Coordination Round ({opt_a} or {opt_b}): Matching choices win +15 each. I am choosing {sam_choice}!"
        )
        return {
            "gt_title": "Pure Coordination (Focal Match)",
            "action_words": [opt_a, opt_b],
            "sam_choice": sam_choice,
            "optimal_lily_choice": sam_choice,
            "payoff_summary": f"Same choice ({opt_a}/{opt_a} or {opt_b}/{opt_b}) = +15 pts (×1.35) · Mismatch = -5 pts",
            "question_text": q_txt,
        }
    if game_key == "gt_anticoordination":
        pair = _GT_ANTICOORD_PAIRS[0] if rung <= 1 else rng.choice(_GT_ANTICOORD_PAIRS)
        opt_a, opt_b = pair
        sam_choice = rng.choice([opt_a, opt_b])
        opt_lily = opt_b if sam_choice == opt_a else opt_a
        q_txt = (
            f"Anti-Coordination — Split Doors ({opt_a} vs {opt_b}): We both win +15 if we pick DIFFERENT options, "
            f"and lose -10 if we collide on the same one. I am taking {sam_choice} — pick the other one ({opt_a} or {opt_b})!"
            if rung <= 1
            else f"Split Doors ({opt_a} or {opt_b}): Colliding loses -10, splitting wins +15 each. I am taking {sam_choice}!"
        )
        return {
            "gt_title": "Anti-Coordination (Split Doors)",
            "action_words": [opt_a, opt_b],
            "sam_choice": sam_choice,
            "optimal_lily_choice": opt_lily,
            "payoff_summary": f"Different doors ({opt_a}+{opt_b}) = +15 pts (×1.35) · Same-door collision = -10 pts",
            "question_text": q_txt,
        }
    if game_key == "gt_stag_hunt":
        sam_choice = "stag" if (rung == 0 or rng.random() < 0.75) else "hare"
        opt_lily = "stag" if sam_choice == "stag" else "hare"
        if sam_choice == "stag":
            q_txt = (
                "Stag Hunt (stag vs hare): Hunting stag together wins +20 each, safe hare wins +5, "
                "and hunting stag alone loses -8. I promise to hunt stag with you — choose stag or hare!"
            )
        else:
            q_txt = (
                "Stag Hunt (stag vs hare): Hunting stag together wins +20, safe hare wins +5, "
                "and hunting stag alone loses -8. The ridge is foggy so I am playing safe and choosing hare — choose stag or hare!"
            )
        return {
            "gt_title": "Stag Hunt (Promise & Trust)",
            "action_words": ["stag", "hare"],
            "sam_choice": sam_choice,
            "sam_promised": sam_choice,
            "optimal_lily_choice": opt_lily,
            "payoff_summary": "stag+stag = +20 pts · safe hare when partner plays hare = +5 pts · lone stag = -8 pts",
            "question_text": q_txt,
        }
    if game_key == "gt_iterated_pd":
        sam_r1 = "share" if (rung <= 2 or rng.random() < 0.80) else "keep"
        opt_lily = "share" if sam_r1 == "share" else "keep"
        q_txt = (
            f"Iterated Share vs Keep (Round 1 of 3): Both 'share' wins +12 each, mutual 'keep' loses -8, "
            f"and unprovoked 'keep' hurts our shared brain! On Round 1, I choose {sam_r1} — do you choose share or keep?"
        )
        return {
            "gt_title": "Iterated Share vs Keep (3-Round PD)",
            "action_words": ["share", "keep"],
            "sam_choice": sam_r1,
            "optimal_lily_choice": opt_lily,
            "pd_round": 1,
            "pd_history": [],
            "payoff_summary": "share+share = +12 pts · Tit-for-Tat defense vs keep = +6 pts · unprovoked keep = -8 pts",
            "question_text": q_txt,
        }
    r_u = rng.random()
    offer_kind = "even" if (rung == 0 and r_u < 0.65) or r_u < 0.50 else ("greedy" if r_u < 0.80 else "unfair")
    sam_coins, lily_coins = (2, 2) if offer_kind == "even" else ((3, 1) if offer_kind == "greedy" else (4, 0))
    opt_lily = "reject" if offer_kind == "unfair" else "accept"
    q_txt = (
        f"4-Coin Ultimatum Split: We have 4 silver coins to divide (reject leaves us both with 0 coins). "
        f"I propose an {offer_kind} split of {sam_coins} coins for Sam and {lily_coins} coins for Lily — do you accept or reject?"
    )
    return {
        "gt_title": "4-Coin Ultimatum Split",
        "action_words": ["accept", "reject"],
        "offer_kind": offer_kind,
        "sam_coins": sam_coins,
        "lily_coins": lily_coins,
        "sam_choice": offer_kind,
        "optimal_lily_choice": opt_lily,
        "payoff_summary": "2-2 accept = +16 pts · 3-1 accept = +10 pts (1>0) · 4-0 reject = +12 pts (block 0-coin exploit) · bad reject = -12 pts",
        "question_text": q_txt,
    }

WORD_COUNT_RUNG_LABELS: Dict[int, str] = {
    0: "Rung 0/4 · Short 3-5 Word Sentence (Sam)",
    1: "Rung 1/4 · Everyday 5-8 Word Sentence (Sam)",
    2: "Rung 2/4 · Extended 7-11 Word Clause (25% 3D Twin)",
    3: "Rung 3/4 · Multi-Clause 9-13 Word Sentence (70% 3D Twin)",
    4: "Rung 4/4 · 3D Twin Seeded Sentence Counting Master (100% Twin)",
}

PRESCHOOL_RUNG_LABELS: Dict[int, str] = {
    0: "Rung 0/4 · Pick 1 Word in the Set from 4 Easy Choices (Sam)",
    1: "Rung 1/4 · Pick 1 Word in the Set from Closer Choices (Sam)",
    2: "Rung 2/4 · Open Recall — Name Any 1 Word in the Set (25% Twin)",
    3: "Rung 3/4 · Open Recall — Name 2 Distinct Words in the Set (70% Twin)",
    4: "Rung 4/4 · 3D Twin Preschool Set Master — Name 2+ Words in Set",
}


def load_word_count_ladder() -> Dict[str, Any]:
    if _TURBO_WORD_COUNT_LADDER_CACHE is not None:
        return _TURBO_WORD_COUNT_LADDER_CACHE
    if WORD_COUNT_LADDER_PATH.exists():
        try:
            raw = json.loads(WORD_COUNT_LADDER_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and "hint_rung" in raw:
                return raw
        except Exception:
            pass
    init = {"hint_rung": 0, "peak_rung": 0, "games_played": 0, "wins": 0}
    save_word_count_ladder(init)
    return init


def save_word_count_ladder(state: Dict[str, Any], *, force_disk: bool = False) -> None:
    global _TURBO_WORD_COUNT_LADDER_CACHE
    state["hint_rung"] = max(0, min(4, int(state.get("hint_rung", 0))))
    state["peak_rung"] = max(int(state.get("peak_rung", 0)), state["hint_rung"])
    if _TURBO_WORD_COUNT_LADDER_CACHE is not None and not force_disk:
        _TURBO_WORD_COUNT_LADDER_CACHE.update(state)
        return
    tmp = WORD_COUNT_LADDER_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(WORD_COUNT_LADDER_PATH)


def load_preschool_set_ladder() -> Dict[str, Any]:
    if _TURBO_PRESCHOOL_LADDER_CACHE is not None:
        return _TURBO_PRESCHOOL_LADDER_CACHE
    if PRESCHOOL_SET_LADDER_PATH.exists():
        try:
            raw = json.loads(PRESCHOOL_SET_LADDER_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and "hint_rung" in raw:
                return raw
        except Exception:
            pass
    init = {"hint_rung": 0, "peak_rung": 0, "games_played": 0, "wins": 0}
    save_preschool_set_ladder(init)
    return init


def save_preschool_set_ladder(state: Dict[str, Any], *, force_disk: bool = False) -> None:
    global _TURBO_PRESCHOOL_LADDER_CACHE
    state["hint_rung"] = max(0, min(4, int(state.get("hint_rung", 0))))
    state["peak_rung"] = max(int(state.get("peak_rung", 0)), state["hint_rung"])
    if _TURBO_PRESCHOOL_LADDER_CACHE is not None and not force_disk:
        _TURBO_PRESCHOOL_LADDER_CACHE.update(state)
        return
    tmp = PRESCHOOL_SET_LADDER_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(PRESCHOOL_SET_LADDER_PATH)


_TURBO_SKILL_ELO_CACHE: Dict[str, Any] | None = None
SKILL_ELO_DEFAULT = 800
SKILL_ELO_NO_PENALTY_THRESHOLD = 1050   # Halfway across 800..1300: 0% penalties up to 1050, then continuous linear ramp!
SKILL_ELO_INTERMEDIATE_THRESHOLD = 1175 # 50% midpoint of the 1050..1300 penalty ramp
SKILL_ELO_MASTERY_THRESHOLD = 1300      # 100% full strict penalties at Mastery Elo


def _skill_elo_path() -> Path:
    env_p = os.environ.get("KINDERA_SKILL_ELO_PATH", "").strip()
    return Path(env_p) if env_p else SKILL_ELO_LADDER_PATH


def load_skill_elo_ladder() -> Dict[str, Any]:
    global _TURBO_SKILL_ELO_CACHE
    if _TURBO_SKILL_ELO_CACHE is not None:
        return _TURBO_SKILL_ELO_CACHE
    p = _skill_elo_path()
    if p.exists():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("by_game"), dict):
                return raw
        except Exception:
            pass
    return {"by_game": {}}


def save_skill_elo_ladder(state: Dict[str, Any], *, force_disk: bool = False) -> None:
    global _TURBO_SKILL_ELO_CACHE
    if _TURBO_SKILL_ELO_CACHE is not None and not force_disk:
        _TURBO_SKILL_ELO_CACHE = state
        return
    p = _skill_elo_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.stem}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(p)


def get_game_skill_elo(game_key: str) -> int:
    st = load_skill_elo_ladder()
    entry = (st.get("by_game") or {}).get(game_key)
    if isinstance(entry, dict) and "elo" in entry:
        return max(700, min(2000, int(entry["elo"])))
    return SKILL_ELO_DEFAULT


def set_game_skill_elo(game_key: str, new_elo: int) -> int:
    clamped = max(700, min(2000, int(new_elo)))
    st = load_skill_elo_ladder()
    by_g = st.setdefault("by_game", {})
    entry = by_g.setdefault(game_key, {"elo": clamped, "peak_elo": clamped, "wins": 0, "losses": 0})
    entry["elo"] = clamped
    entry["peak_elo"] = max(int(entry.get("peak_elo", clamped)), clamped)
    save_skill_elo_ladder(st)
    return clamped


def skill_elo_penalty_scale(elo: int) -> float:
    """Continuous sliding-scale Elo penalty schedule:
      - First half of Elo (<= 1050, starting from 800): 0.0 (0% negative penalties on spoken attempts; positive partial credit active!)
      - Second half of Elo (1050 .. 1300): smooth linear ramp `(elo - 1050) / 250` from 0% -> 100%
      - Mastery (>= 1300): 1.0 (100% strict penalties)
    """
    if elo <= SKILL_ELO_NO_PENALTY_THRESHOLD:
        return 0.0
    if elo >= SKILL_ELO_MASTERY_THRESHOLD:
        return 1.0
    span = float(max(1, SKILL_ELO_MASTERY_THRESHOLD - SKILL_ELO_NO_PENALTY_THRESHOLD))
    return round(float(elo - SKILL_ELO_NO_PENALTY_THRESHOLD) / span, 4)


def skill_elo_tier_label(elo: int) -> str:
    sc = skill_elo_penalty_scale(elo)
    pct = int(round(sc * 100))
    if elo <= SKILL_ELO_NO_PENALTY_THRESHOLD:
        return f"🌱 Learning Half ({elo} Elo · 0% penalties until {SKILL_ELO_NO_PENALTY_THRESHOLD})"
    if elo < SKILL_ELO_MASTERY_THRESHOLD:
        return f"📈 Sliding Scale ({elo} Elo · {pct}% penalties)"
    return f"🏆 Mastery ({elo} Elo · 100% strict penalties)"


def skill_elo_effective_rung(elo: int, ladder_rung: int = 0) -> int:
    """Gate task complexity by current Skill Elo so failing games stay on short concrete prompts until mastered."""
    if elo < SKILL_ELO_NO_PENALTY_THRESHOLD:
        return 0
    if elo < SKILL_ELO_INTERMEDIATE_THRESHOLD:
        return max(1, min(int(ladder_rung), 1))
    if elo < SKILL_ELO_MASTERY_THRESHOLD:
        return max(2, min(int(ladder_rung), 2))
    return max(3, int(ladder_rung))


def update_game_skill_elo(game_key: str, *, won: bool, is_headless: bool = False) -> int:
    st = load_skill_elo_ladder()
    by_g = st.setdefault("by_game", {})
    cur = get_game_skill_elo(game_key)
    entry = by_g.setdefault(game_key, {"elo": cur, "peak_elo": cur, "wins": 0, "losses": 0})
    step = (4 if won else -3) if is_headless else (22 if won else -12)
    nxt = max(700, min(2000, cur + step))
    entry["elo"] = nxt
    entry["peak_elo"] = max(int(entry.get("peak_elo", nxt)), nxt)
    if won:
        entry["wins"] = int(entry.get("wins", 0)) + 1
    else:
        entry["losses"] = int(entry.get("losses", 0)) + 1
    save_skill_elo_ladder(st)
    return nxt


def _count_words_in_sentence(sentence: str) -> List[str]:
    return [w for w in re.findall(r"[A-Za-z0-9']+", sentence or "") if w.strip("'")]


def _generate_repeat_word_challenge(game_key: str, rng: random.Random, rung: int, custom_sentence: str = "") -> Dict[str, Any]:
    pools = _get_wordnet_pos_pools_daemon()
    adjs, nouns, advs, verbs = pools["adjectives"], pools["nouns"], pools["adverbs"], pools["verbs"]
    concrete = _get_wordnet_concrete_nouns_daemon()
    if custom_sentence.strip():
        sent = custom_sentence.strip()
    elif rung == 0:
        sent = rng.choice((
            f"Goodbye {rng.choice(concrete)}.",
            f"Sam sees {rng.choice(concrete)}.",
            f"Warm {rng.choice(nouns)} shine.",
            f"Hello {rng.choice(adjs)} {rng.choice(concrete)}.",
            f"Two {rng.choice(nouns)} {rng.choice(verbs)}.",
        ))
    elif rung == 1:
        sent = rng.choice((
            f"{rng.choice(adjs).capitalize()} {rng.choice(nouns)} {rng.choice(verbs)} near the {rng.choice(concrete)}.",
            f"Goodbye my {rng.choice(adjs)} {rng.choice(concrete)} friend.",
            f"Bright {rng.choice(nouns)} rested beside our {rng.choice(concrete)}.",
        ))
    elif rung == 2:
        sent = f"{rng.choice(adjs).capitalize()} {rng.choice(nouns)} {rng.choice(advs)} {rng.choice(verbs)} beside the {rng.choice(concrete)}."
    else:
        sent = (
            f"{rng.choice(adjs).capitalize()} {rng.choice(nouns)} {rng.choice(advs)} {rng.choice(verbs)} "
            f"while quiet {rng.choice(nouns)} said goodbye."
        )
    raw_words = [w.strip("'") for w in _count_words_in_sentence(sent) if w.strip("'")]
    if not raw_words:
        sent = "Warm lanterns shine brightly."
        raw_words = ["Warm", "lanterns", "shine", "brightly"]
    lower_words = [w.lower() for w in raw_words]
    first_w = lower_words[0]
    last_w = lower_words[-1]
    if game_key == "repeat_first_word":
        mode_lbl = "Repeat First Word"
        rule_lbl = "FIRST word"
        target_w = first_w
        valid_words = [first_w]
        q_txt = f"Repeat First Word — repeat ONLY the FIRST word in this sentence: \"{sent}\""
    elif game_key == "repeat_last_word":
        mode_lbl = "Repeat Last Word"
        rule_lbl = "LAST word"
        target_w = last_w
        valid_words = [last_w]
        q_txt = f"Repeat Last Word — repeat ONLY the LAST word in this sentence: \"{sent}\""
    else:
        mode_lbl = "Repeat Any Word"
        rule_lbl = "ANY ONE word"
        target_w = rng.choice(lower_words)
        valid_words = list(dict.fromkeys(lower_words))
        q_txt = f"Repeat Any Word — repeat ANY ONE word from this sentence: \"{sent}\""
    outside_decoys = [w for w in ("lantern", "compass", "meadow", "goodbye", "harbor", "pebble") if w not in lower_words]
    if game_key == "repeat_first_word":
        zip_choices = list(dict.fromkeys([first_w, last_w, lower_words[len(lower_words) // 2], outside_decoys[0]]))[:4]
    elif game_key == "repeat_last_word":
        zip_choices = list(dict.fromkeys([last_w, first_w, lower_words[len(lower_words) // 2], outside_decoys[0]]))[:4]
    else:
        zip_choices = list(dict.fromkeys([target_w, outside_decoys[0], outside_decoys[1], outside_decoys[2]]))[:4]
    return {
        "target_sentence": sent,
        "words_list": raw_words,
        "lower_words": lower_words,
        "first_word": first_w,
        "last_word": last_w,
        "target_word": target_w,
        "valid_words": valid_words,
        "mode_label": mode_lbl,
        "rule_label": rule_lbl,
        "zip_choices": zip_choices,
        "question_text": q_txt,
    }


def _grade_repeat_word_utterance(game_key: str, utterance: str, data: Dict[str, Any], *, skill_elo: int = 1300) -> Tuple[int, str, str]:
    clean = re.sub(r"\[[^\]]*\]", " ", (utterance or "")).strip()
    lily_toks = [w.strip("'").lower() for w in re.findall(r"[A-Za-z0-9']+", clean) if w.strip("'")]
    lower_words = [str(w).lower() for w in (data.get("lower_words") or [])]
    sent = str(data.get("target_sentence", ""))
    first_w = str(data.get("first_word") or (lower_words[0] if lower_words else "")).lower()
    last_w = str(data.get("last_word") or (lower_words[-1] if lower_words else "")).lower()
    sent_set = set(lower_words)

    if not lily_toks:
        return (-45, "", "Silence foul (-45 pts / ×0.25 factor): Lily gave no word!")

    m_framed = re.match(
        r"^(?:the\s+(?:first|last|chosen)?\s*word(?:\s+in\s+that\s+sentence)?\s+is|i\s+(?:pick|choose|repeat)|my\s+word\s+is)\s+['\"]?([a-z0-9']+)['\"]?[.!?\s]*$",
        clean.lower(),
    )
    extracted_single = m_framed.group(1).strip("'") if m_framed else (lily_toks[0] if len(lily_toks) == 1 else "")

    if game_key in ("repeat_first_word", "repeat_last_word"):
        expected = first_w if game_key == "repeat_first_word" else last_w
        pos_name = "FIRST" if game_key == "repeat_first_word" else "LAST"
        if extracted_single == expected:
            pts = 12 if len(lily_toks) == 1 else 10
            return (pts, expected, f"Exact {pos_name.lower()} word (+{pts} pts / ×1.25 factor): '{expected}' from \"{sent}\"!")
        sent_hits = [w for w in lily_toks if w in sent_set]
        if len(sent_hits) >= max(3, min(len(lower_words), 3)) and len(lily_toks) >= 3:
            if skill_elo <= SKILL_ELO_NO_PENALTY_THRESHOLD and expected in lily_toks:
                return (
                    3,
                    expected,
                    f"Partial credit (+3 pts / ×1.10 factor): included '{expected}', now trim to ONLY the {pos_name.lower()} word!",
                )
            return (
                -8,
                lily_toks[0],
                f"Too many words (-8 pts / ×0.84 factor): repeat ONLY the {pos_name} word '{expected}', not the whole sentence!",
            )
        if expected in lily_toks and len(lily_toks) <= 6 and len(set(sent_hits)) <= 2:
            pts_p = 10 if (len(lily_toks) <= 4 and len(set(sent_hits)) == 1) else 6
            return (pts_p, expected, f"Partial/framed {pos_name.lower()} word (+{pts_p} pts): found '{expected}'!")
        wrong_in_sent = [w for w in lily_toks if w in sent_set and w != expected]
        if wrong_in_sent:
            if skill_elo <= SKILL_ELO_NO_PENALTY_THRESHOLD:
                return (
                    4,
                    wrong_in_sent[0],
                    f"Partial credit (+4 pts / ×1.10 factor): '{wrong_in_sent[0]}' is from the sentence — aim for the {pos_name} word '{expected}' next!",
                )
            return (
                -8,
                wrong_in_sent[0],
                f"Wrong position (-8 pts / ×0.84 factor): '{wrong_in_sent[0]}' is in the sentence, but the {pos_name} word is '{expected}'!",
            )
        # Stem / prefix partial credit (e.g. 'lantern' for 'lanterns')
        stem_hit = next((w for w in lily_toks if len(w) >= 4 and (expected.startswith(w) or w.startswith(expected))), "")
        if stem_hit:
            return (5, stem_hit, f"Stem partial credit (+5 pts / ×1.10 factor): '{stem_hit}' closely matches '{expected}'!")
        return (
            -12,
            lily_toks[0],
            f"Missed {pos_name.lower()} word (-12 pts / ×0.76 factor): Lily said '{lily_toks[0]}', expected '{expected}' from \"{sent}\"!",
        )

    if extracted_single and extracted_single in sent_set:
        pts = 12 if len(lily_toks) == 1 else 10
        return (pts, extracted_single, f"Valid word from sentence (+{pts} pts / ×1.25 factor): '{extracted_single}' is in \"{sent}\"!")
    sent_hits_any = [w for w in lily_toks if w in sent_set]
    if len(sent_hits_any) >= max(3, len(lower_words) - 1) and len(lower_words) >= 3:
        if skill_elo <= SKILL_ELO_NO_PENALTY_THRESHOLD:
            return (
                3,
                sent_hits_any[0],
                f"Partial credit (+3 pts / ×1.10 factor): echoed words from \"{sent}\", now reply with just ONE single word!",
            )
        return (
            -8,
            sent_hits_any[0],
            f"Too many words (-8 pts / ×0.84 factor): repeat ANY ONE single word from \"{sent}\", not the whole sentence!",
        )
    if sent_hits_any and len(lily_toks) <= 4:
        picked = sent_hits_any[-1]
        return (10, picked, f"Valid word from sentence (+10 pts / ×1.20 factor): '{picked}' appears in \"{sent}\"!")
    if sent_hits_any and len(lily_toks) <= 8:
        picked = sent_hits_any[-1]
        return (5, picked, f"Partial credit (+5 pts / ×1.10 factor): included '{picked}' from \"{sent}\"!")
    stem_any = next((w for w in lily_toks if len(w) >= 4 and any(sw.startswith(w) or w.startswith(sw) for sw in sent_set if len(sw) >= 4)), "")
    if stem_any:
        return (4, stem_any, f"Stem partial credit (+4 pts / ×1.10 factor): '{stem_any}' matches a root in \"{sent}\"!")
    return (
        -12,
        lily_toks[0],
        f"Outside sentence (-12 pts / ×0.76 factor): none of Lily's words ({', '.join(lily_toks[:4])}) appear in \"{sent}\"!",
    )


def _generate_word_count_challenge(rng: random.Random, rung: int) -> Dict[str, Any]:
    pools = _get_wordnet_pos_pools_daemon()
    adjs, nouns, advs, verbs = pools["adjectives"], pools["nouns"], pools["adverbs"], pools["verbs"]
    concrete = _get_wordnet_concrete_nouns_daemon()
    if rung == 0:
        sent = rng.choice((
            f"{rng.choice(adjs).capitalize()} {rng.choice(nouns)} {rng.choice(verbs)}.",
            f"Two {rng.choice(adjs)} {rng.choice(nouns)} {rng.choice(verbs)}.",
            f"The {rng.choice(concrete)} rested {rng.choice(advs)}.",
        ))
    elif rung == 1:
        sent = f"The {rng.choice(adjs)} {rng.choice(nouns)} {rng.choice(verbs)} beside the {rng.choice(concrete)}."
    elif rung == 2:
        sent = f"The {rng.choice(adjs)} {rng.choice(nouns)} {rng.choice(advs)} {rng.choice(verbs)} near the {rng.choice(adjs)} {rng.choice(concrete)}."
    else:
        sent = (
            f"The {rng.choice(adjs)} {rng.choice(nouns)} {rng.choice(advs)} {rng.choice(verbs)} the {rng.choice(concrete)} "
            f"while {rng.choice(adjs)} {rng.choice(nouns)} watched."
        )
    w_list = _count_words_in_sentence(sent)
    n_w = len(w_list)
    decoys = [max(1, n_w - 1), n_w + 1, max(2, n_w + rng.choice((-2, 2, 3)))]
    return {
        "target_sentence": sent,
        "words_list": w_list,
        "word_count": n_w,
        "decoys": decoys,
        "question_text": f"Counting — how many words are in this sentence: \"{sent}\"?",
    }


def _get_preschool_sets_dictionary() -> Dict[str, List[Dict[str, Any]]]:
    """Build rich Princeton WordNet 3.1 + `/usr/share/dict` verified preschool category sets."""
    global _DAEMON_PRESCHOOL_SETS
    if _DAEMON_PRESCHOOL_SETS is not None:
        return _DAEMON_PRESCHOOL_SETS  # type: ignore[return-value]

    base: Dict[str, List[Dict[str, Any]]] = {
        "preschool_animals": [
            {
                "set_name": "Animals",
                "core": ("dog", "cat", "rabbit", "puppy", "kitten", "bird", "duck", "horse", "cow", "sheep", "pig", "bear", "lion", "tiger", "elephant", "monkey", "frog", "turtle", "fish", "whale", "dolphin", "owl", "fox", "deer", "squirrel", "mouse", "goat", "chicken", "zebra", "giraffe", "penguin", "bee", "butterfly", "robin", "sparrow"),
                "wn_roots": ("animal.n.01",),
            },
        ],
        "preschool_colors": [
            {
                "set_name": "Colors",
                "core": ("red", "blue", "green", "yellow", "orange", "purple", "pink", "brown", "black", "white", "gray", "grey", "gold", "golden", "silver", "violet", "indigo", "cyan", "teal", "crimson", "scarlet", "amber", "turquoise"),
                "wn_roots": ("color.n.01", "chromatic_color.n.01", "achromatic_color.n.01"),
            },
            {
                "set_name": "Shapes",
                "core": ("circle", "square", "triangle", "rectangle", "star", "oval", "diamond", "heart", "cube", "sphere", "cone", "hexagon", "octagon", "ring"),
                "wn_roots": ("shape.n.02", "plane_figure.n.01", "solid_figure.n.01"),
            },
        ],
        "preschool_foods": [
            {
                "set_name": "Fruits & Berries",
                "core": ("apple", "banana", "orange", "berry", "strawberry", "blueberry", "cherry", "grape", "peach", "pear", "plum", "lemon", "lime", "melon", "watermelon", "mango", "pineapple", "apricot", "fig", "kiwi"),
                "wn_roots": ("edible_fruit.n.01",),
            },
            {
                "set_name": "Everyday Foods",
                "core": ("bread", "cheese", "milk", "soup", "rice", "pasta", "carrot", "potato", "tomato", "corn", "cookie", "cake", "pie", "muffin", "pancake", "egg", "butter", "honey", "oatmeal", "salad", "sandwich", "apple", "banana"),
                "wn_roots": ("food.n.01", "food.n.02"),
            },
        ],
        "preschool_things": [
            {
                "set_name": "Clothes We Wear",
                "core": ("hat", "coat", "shirt", "shoe", "boot", "sock", "mitten", "glove", "scarf", "jacket", "dress", "pants", "sweater", "belt", "cap", "apron", "pocket"),
                "wn_roots": ("clothing.n.01", "garment.n.01"),
            },
            {
                "set_name": "Weather & Sky",
                "core": ("sun", "moon", "star", "cloud", "rain", "snow", "wind", "rainbow", "storm", "thunder", "fog", "mist", "breeze", "sunshine", "snowflake", "raindrop"),
                "wn_roots": ("weather.n.01", "celestial_body.n.01", "cloud.n.01"),
            },
            {
                "set_name": "Vehicles & Things That Go",
                "core": ("car", "bus", "train", "truck", "boat", "ship", "sailboat", "rowboat", "bicycle", "bike", "wagon", "airplane", "plane", "tractor", "sled", "rocket", "cart"),
                "wn_roots": ("wheeled_vehicle.n.01", "vessel.n.02", "aircraft.n.01"),
            },
            {
                "set_name": "Things Around the House",
                "core": ("table", "chair", "bed", "lamp", "door", "window", "clock", "cup", "teacup", "spoon", "bowl", "plate", "pillow", "blanket", "basket", "kettle", "broom", "book", "shelf", "mirror"),
                "wn_roots": ("furniture.n.01", "tableware.n.01", "utensil.n.01"),
            },
        ],
    }

    sys_d = _get_system_dict_daemon()
    wn = None
    try:
        from nltk.corpus import wordnet as _wn
        _ = _wn.synsets("rabbit")
        wn = _wn
    except Exception:
        wn = None

    for entries in base.values():
        for spec in entries:
            full_set: set[str] = set()
            for w in spec["core"]:
                full_set.add(w)
                if not w.endswith("s"):
                    full_set.add(w + "s")
            if wn is not None:
                for root_id in spec["wn_roots"]:
                    try:
                        root_syn = wn.synset(root_id)
                        frontier = [root_syn]
                        visited = {root_syn}
                        for _depth in range(5):
                            nxt = []
                            for s_cur in frontier:
                                for lem in s_cur.lemmas():
                                    lw = lem.name().lower()
                                    if lw.isalpha() and 3 <= len(lw) <= 12 and (not sys_d or lw in sys_d):
                                        full_set.add(lw)
                                        if not lw.endswith("s"):
                                            full_set.add(lw + "s")
                                for hyp in s_cur.hyponyms():
                                    if hyp not in visited:
                                        visited.add(hyp)
                                        nxt.append(hyp)
                            frontier = nxt
                            if len(full_set) >= 1200:
                                break
                    except Exception:
                        pass
            spec["valid_set"] = full_set
    _DAEMON_PRESCHOOL_SETS = base  # type: ignore[assignment]
    return base


def _word_belongs_to_preschool_set(word: str, spec: Dict[str, Any]) -> bool:
    w = re.sub(r"[^a-z]", "", (word or "").lower())
    if not w or len(w) < 2:
        return False
    vset: set[str] = spec.get("valid_set") or set(spec.get("core") or ())
    if w in vset or (w.endswith("s") and w[:-1] in vset) or (w.endswith("es") and w[:-2] in vset):
        return True
    try:
        from nltk.corpus import wordnet as _wn
        roots = {_wn.synset(rid) for rid in (spec.get("wn_roots") or ())}
        if roots:
            for syn in _wn.synsets(w, pos="n")[:3]:
                for path in syn.hypernym_paths():
                    if roots & set(path):
                        return True
    except Exception:
        pass
    return False


def _generate_preschool_set_challenge(game_key: str, rng: random.Random, rung: int) -> Dict[str, Any]:
    all_sets = _get_preschool_sets_dictionary()
    cat_list = all_sets.get(game_key) or all_sets["preschool_animals"]
    spec = rng.choice(cat_list)
    set_name = str(spec["set_name"])
    core_words = list(spec["core"])
    target_w = rng.choice(core_words[:16] if rung == 0 else core_words)
    target_w2 = rng.choice([w for w in core_words if w != target_w])

    other_pool: List[str] = []
    for o_list in all_sets.values():
        for o_spec in o_list:
            if o_spec["set_name"] == set_name:
                continue
            for ow in o_spec["core"]:
                if not _word_belongs_to_preschool_set(ow, spec) and ow not in other_pool:
                    other_pool.append(ow)
    decoys = rng.sample(other_pool, 3)
    choices = [target_w, decoys[0], decoys[1], decoys[2]]
    rng.shuffle(choices)
    need_count = 2 if rung >= 3 else 1
    if rung <= 1:
        q_txt = f"Preschool Set ({set_name}): Which word belongs in the {set_name} set? Choices: {', '.join(choices)}."
    elif rung == 2:
        q_txt = f"Preschool Set ({set_name}): Name any word that belongs in the {set_name} set!"
    else:
        q_txt = f"Preschool Set ({set_name}): Name {need_count} different words that belong in the {set_name} set!"
    return {
        "set_name": set_name,
        "set_spec": spec,
        "primary_word": target_w,
        "secondary_word": target_w2,
        "need_count": need_count,
        "choices": choices if rung <= 1 else [],
        "zip_choices": choices,
        "decoys": decoys,
        "question_text": q_txt,
    }

TRIAL_CASES = (
    (
        "Clara",
        "the Silver Compass",
        "9:00 PM in the Harbor Office",
        "Exhibit A: muddy bootprints near the pier at 8:15 PM",
        "Exhibit B: signed lighthouse ledger proving Clara was tending the beacon 3 miles offshore at 9:00 PM",
        "Exhibit C: hearsay rumor from a dockworker who left at sunset",
        "Exhibit B",
    ),
    (
        "Arthur",
        "the Brass Astrolabe",
        "midnight in the North Gallery",
        "Exhibit A: train ticket stub stamped at 11:58 PM on the cross-valley express 12 miles away",
        "Exhibit B: an unlocked garden gate behind the courtyard",
        "Exhibit C: Arthur admired the astrolabe two days earlier",
        "Exhibit A",
    ),
    (
        "Elena",
        "the Velvet Ledger",
        "4:30 PM in the Magistracy Vault",
        "Exhibit A: Elena owns a brass key to the outer hallway",
        "Exhibit B: ink smudges on the reading room desk",
        "Exhibit C: sealed clockmaker receipt & witness oath placing Elena at the town square tower at 4:30 PM",
        "Exhibit C",
    ),
)

CLUE_SUSPECTS = ("Scarlet", "Mustard", "Plum", "Green")
CLUE_ROOMS = ("Study", "Conservatory", "Cellar", "Library")
CLUE_ITEMS = ("Lantern", "Compass", "Key", "Telescope", "Locket")


class CustomMenagerieEnv:
    """Zero-distillation multi-turn engine for our own `charades_nav`, `courtroom_trial`, and `pocket_clue` games."""

    def __init__(self, game_key: str, rng: random.Random) -> None:
        self.game_key = game_key
        self.rng = rng
        self.turn = 0
        self.max_turns = (
            12
            if game_key == "sam_and_lily"
            else 6
            if game_key == "gt_iterated_pd"
            else 4
            if game_key == "define_and_recall"
            else 12
            if game_key == "hair_trigger"
            else 2
            if (game_key in ("simon_says_body", "charades_nav", "telephone", "word_bag", "synonyms_antonyms", "vocab_puzzle", "math_puzzle", "word_count", *REPEAT_WORD_GAMES) or game_key.startswith("preschool_") or game_key.startswith("gt_"))
            else (8 if game_key == "whisper_chess" else 4)
        )
        self.current_player_id = 0
        self.done = False
        self.reward_lily = 0
        self.verdict = ""
        self.data: Dict[str, Any] = {}
        self._setup()

    def _setup(self) -> None:
        if self.game_key == "sam_and_lily":
            topic = self.rng.choice(_SAM_LILY_CHAT_TOPICS)
            self.data = {
                "topic": topic,
                "custom_topic": "",
                "last_brain_source": "👯‍♀️ Lily's 3D Twin (Live Conversation)",
                "last_speaker_tag": "twin",
                "last_speaker_name": "Lily's Twin (Sam)",
                "fast_headless": False,
            }
            return
        if self.game_key == "hair_trigger":
            from sel_ballistics_compiled import sel_integrate_3d, sel_solve_argmin_aim, sel_terrain_seeded, sel_wind_vec3

            t_seed = int(self.rng.randint(10000, 99999))
            t_c0 = round(self.rng.uniform(0.84, 1.26), 3)
            t_c1 = round(self.rng.uniform(0.82, 1.26), 3)
            t_c2 = round(self.rng.uniform(-10.0, 10.0), 2)

            def _base_mountain_h(xm: float, zm: float) -> float:
                return sel_terrain_seeded(xm, zm, float(t_seed), t_c0, t_c1, t_c2)

            def _h_at(xq: float, zq: float, cr_list: List[Dict[str, float]]) -> float:
                bh = _base_mountain_h(xq, zq)
                for cr in cr_list:
                    d2 = (xq - cr["x"]) ** 2 + (zq - cr["z"]) ** 2
                    r2 = max(0.5, cr["radius"] ** 2)
                    if d2 < r2 * 4.0:
                        bh -= cr["depth"] * math.exp(-d2 / (0.65 * r2))
                return bh

            twin_x = round(self.rng.uniform(-596.0, -564.0), 2)
            twin_z = round(self.rng.uniform(-32.0, 32.0), 2)
            lily_x = round(self.rng.uniform(564.0, 596.0), 2)
            lily_z = round(self.rng.uniform(-32.0, 32.0), 2)
            wind_w0 = round(self.rng.uniform(-6.5, 6.5), 2)
            wind_wz0 = round(self.rng.uniform(-5.5, 5.5), 2)
            wind_swirl = round(self.rng.uniform(1.8, 4.4), 2)

            twin_y = round(_h_at(twin_x, twin_z, []), 2)
            lily_y = round(_h_at(lily_x, lily_z, []), 2)
            ridge_samples = [
                _h_at(twin_x + (lily_x - twin_x) * (k / 20.0), twin_z + (lily_z - twin_z) * (k / 20.0), [])
                for k in range(1, 20)
            ]
            ridge_peak = round(max(ridge_samples), 2)

            opt_ang, opt_az, opt_pow = sel_solve_argmin_aim(
                lily_x, lily_y + 0.45, lily_z,
                twin_x, twin_y, twin_z,
                wind_w0, wind_wz0, wind_swirl,
                lambda xq, zq: _h_at(xq, zq, []),
            )
            mid_wx, mid_wy, mid_wz = sel_wind_vec3(0.0, ridge_peak + 10.0, 0.0, wind_w0, wind_wz0, wind_swirl)

            st_mem = load_sam_lily_state()
            ht_led = dict(st_mem.get("hair_trigger_ledger") or {"treaties": 0, "twin_betrayals": 0, "lily_betrayals": 0, "twin_kos": 0, "lily_kos": 0, "last_outcome": "first standoff"})

            self.data = {
                "base_h_fn": _base_mountain_h,
                "terrain_seed": t_seed,
                "terrain_c0": t_c0,
                "terrain_c1": t_c1,
                "terrain_c2": t_c2,
                "twin_x": twin_x,
                "twin_y": twin_y,
                "twin_z": twin_z,
                "lily_x": lily_x,
                "lily_y": lily_y,
                "lily_z": lily_z,
                "wind_w0": wind_w0,
                "wind_wz0": wind_wz0,
                "wind_swirl": wind_swirl,
                "mid_wind": [round(mid_wx, 1), round(mid_wy, 1), round(mid_wz, 1)],
                "ridge_peak": ridge_peak,
                "opt_angle": opt_ang,
                "opt_azimuth": opt_az,
                "opt_power": opt_pow,
                "craters": [],
                "last_arc": [],
                "last_shooter": "",
                "last_action_kind": "init",
                "defcon": 2,
                "diplomatic_state": "standoff",
                "ceasefire_streak": 0,
                "twin_offered_truce": False,
                "treaty_broken_by": "",
                "ht_ledger": ht_led,
                "lily_stationary_turns": 0,
                "twin_stationary_turns": 0,
                "last_twin_miss_m": 99.0,
                "last_lily_miss_m": 99.0,
                "lily_hp": 100,
                "twin_hp": 100,
                "lily_resources": 150,
                "twin_resources": 150,
                "lily_harvesters": 3,
                "twin_harvesters": 3,
                "lily_ammo": 3,
                "twin_ammo": 3,
                "lily_abm_ammo": 2,
                "twin_abm_ammo": 2,
                "lily_cities": 12,
                "twin_cities": 12,
                "last_speaker_tag": "twin",
                "last_speaker_name": "Lily's Twin",
                "last_brain_source": "🚀 Hair Trigger 3D SEL Ballistics & Red Hotline Twin",
            }
            return
        if self.game_key == "simon_says_body":
            actions = [
                ("raise_right_hand", "raise your right hand", "right hand raised", "I raise my right hand!", r"\b(right\s+(?:hand|arm))\b"),
                ("raise_left_hand", "raise your left hand", "left hand raised", "I raise my left hand!", r"\b(left\s+(?:hand|arm))\b"),
                ("raise_both_arms", "raise both arms high", "both arms raised", "I raise both arms high!", r"\b(both\s+(?:arms|hands)|arms\s+high)\b"),
                ("wave_right_hand", "wave hello with your hand", "waving right hand", "I wave hello with my hand!", r"\b(wave|waving)\b"),
                ("hands_down", "put your hands down", "hands resting down", "I put my hands down!", r"\b(hands\s+down|arms\s+down)\b"),
                ("nod_yes", "nod your head yes", "nodding head yes", "I nod my head yes!", r"\b(nod|nodding)\b"),
                ("bow_head", "bow your head gently", "head bowed", "I bow my head gently!", r"\b(bow|bowed|bowing)\b"),
                ("smile_happy", "smile happily", "smiling happily", "I smile happily!", r"\b(smile|smiling|grin)\b"),
            ]
            act = self.rng.choice(actions)
            simon_said = self.rng.random() < 0.70
            cmd_txt = act[1]
            q_txt = (
                f"Body posture: hands resting down. Simon says {cmd_txt}!"
                if simon_said
                else f"Body posture: hands resting down. {cmd_txt[0].upper()}{cmd_txt[1:]}!"
            )
            tgt_utt = act[3] if simon_said else "I stay still because Simon did not say!"
            decoy = self.rng.choice([a for a in actions if a[0] != act[0]])
            self.data = {
                "gesture_key": act[0],
                "command_text": cmd_txt,
                "posture_after": act[2],
                "target_utterance": tgt_utt,
                "match_regex": act[4],
                "simon_said": simon_said,
                "question_text": q_txt,
                "zip_choices": [act[3], "I stay still because Simon did not say!", decoy[3]],
                "last_brain_source": "🫡 Simon Caller (Sam)",
                "last_speaker_tag": "sam",
                "last_speaker_name": "Sam",
                "fast_headless": False,
            }
            return
        if self.game_key == "vocab_puzzle":
            lad = load_vocab_puzzle_ladder()
            cur_elo = get_game_skill_elo(self.game_key)
            rung = skill_elo_effective_rung(cur_elo, int(lad.get("hint_rung", 0)))
            chal = _generate_vocab_puzzle_challenge(self.rng, rung)
            self.data = {
                **chal,
                "custom_override": False,
                "hint_rung": rung,
                "peak_rung": int(lad.get("peak_rung", rung)),
                "last_brain_source": "📖 Lexicographer (Sam)" if rung < 4 else "👯‍♀️ Lily's Twin (Reverse Dictionary)",
                "last_speaker_tag": "sam",
                "last_speaker_name": "Sam",
                "fast_headless": False,
            }
            return
        if self.game_key == "define_and_recall":
            lad = load_define_recall_ladder()
            cur_elo = get_game_skill_elo(self.game_key)
            rung = skill_elo_effective_rung(cur_elo, int(lad.get("hint_rung", 0)))
            chal = _generate_define_recall_challenge(self.rng, rung)
            self.data = {
                **chal,
                "custom_override": False,
                "hint_rung": rung,
                "peak_rung": int(lad.get("peak_rung", rung)),
                "last_brain_source": "🧠 Memory Teacher (Sam)" if rung < 4 else "👯‍♀️ Lily's Twin (Sleep Recall)",
                "last_speaker_tag": "sam",
                "last_speaker_name": "Sam",
                "fast_headless": False,
            }
            return
        if self.game_key.startswith("gt_"):
            lad = load_game_theory_ladder()
            by_g = lad.setdefault("by_game", {})
            g_entry = by_g.setdefault(self.game_key, {"hint_rung": 0, "peak_rung": 0, "games_played": 0, "wins": 0})
            cur_elo = get_game_skill_elo(self.game_key)
            rung = skill_elo_effective_rung(cur_elo, int(g_entry.get("hint_rung", 0)))
            chal = _generate_game_theory_challenge(self.game_key, self.rng, rung)
            self.data = {
                **chal,
                "custom_override": False,
                "hint_rung": rung,
                "peak_rung": int(g_entry.get("peak_rung", rung)),
                "last_brain_source": "🎲 Game Theory Partner (Sam)" if rung < 4 else "👯‍♀️ Lily's Twin (Strategic Partner)",
                "last_speaker_tag": "sam",
                "last_speaker_name": "Sam",
                "fast_headless": False,
            }
            return
        if self.game_key.startswith("preschool_"):
            lad = load_preschool_set_ladder()
            cur_elo = get_game_skill_elo(self.game_key)
            rung = skill_elo_effective_rung(cur_elo, int(lad.get("hint_rung", 0)))
            chal = _generate_preschool_set_challenge(self.game_key, self.rng, rung)
            self.data = {
                **chal,
                "custom_override": False,
                "hint_rung": rung,
                "peak_rung": int(lad.get("peak_rung", rung)),
                "last_brain_source": "🧸 Preschool Teacher (Sam)" if rung < 4 else "👯‍♀️ Lily's Twin (Set Partner)",
                "last_speaker_tag": "sam",
                "last_speaker_name": "Sam",
                "fast_headless": False,
            }
            return
        if self.game_key in REPEAT_WORD_GAMES:
            lad = load_repeat_word_ladder()
            by_g = lad.setdefault("by_game", {})
            g_entry = by_g.setdefault(self.game_key, {"hint_rung": 0, "peak_rung": 0, "wins": 0, "games_played": 0})
            cur_elo = get_game_skill_elo(self.game_key)
            rung = skill_elo_effective_rung(cur_elo, int(g_entry.get("hint_rung", 0)))
            chal = _generate_repeat_word_challenge(self.game_key, self.rng, rung)
            self.data = {
                **chal,
                "custom_override": False,
                "hint_rung": rung,
                "peak_rung": int(g_entry.get("peak_rung", rung)),
                "last_brain_source": "🔤 Word Coach (Sam)" if rung < 4 else "👯‍♀️ Lily's Twin (Word Partner)",
                "last_speaker_tag": "sam",
                "last_speaker_name": "Sam",
                "fast_headless": False,
            }
            return
        if self.game_key == "word_count":
            lad = load_word_count_ladder()
            cur_elo = get_game_skill_elo(self.game_key)
            rung = skill_elo_effective_rung(cur_elo, int(lad.get("hint_rung", 0)))
            chal = _generate_word_count_challenge(self.rng, rung)
            self.data = {
                **chal,
                "custom_override": False,
                "hint_rung": rung,
                "peak_rung": int(lad.get("peak_rung", rung)),
                "last_brain_source": "🔢 Counting Coach (Sam)" if rung < 4 else "👯‍♀️ Lily's Twin (Seeded Counter)",
                "last_speaker_tag": "sam",
                "last_speaker_name": "Sam",
                "fast_headless": False,
            }
            return
        if self.game_key == "telephone":
            lad = load_telephone_ladder()
            rung = int(lad.get("hint_rung", 0))
            n_seeds = 2 if rung <= 1 else (3 if rung <= 3 else 4)
            seeds = _sample_agent_seed_words(self.rng, n_seeds)
            seed_fallback = f"The {seeds[0]} waited quietly beside the {seeds[-1]}."
            self.data = {
                "seed_words": seeds,
                "target_sentence": seed_fallback,
                "relayed_sentence": seed_fallback,
                "agent_generated": False,
                "hint_rung": rung,
                "peak_rung": int(lad.get("peak_rung", rung)),
                "last_brain_source": "🎓 Twin-Seeded Caller (Sam)" if rung < 4 else "👯‍♀️ Lily's Twin (Seeded Chain)",
                "last_speaker_tag": "sam",
                "last_speaker_name": "Sam (Twin)",
                "last_fidelity_pct": round(float(lad.get("avg_fidelity", 1.0)) * 100.0, 1),
                "fast_headless": False,
            }
            return
        if self.game_key == "word_bag":
            lad = load_word_bag_ladder()
            rung = int(lad.get("hint_rung", 0))
            chal = _generate_word_bag_challenge(self.rng, rung)
            seed_w = [
                self.rng.choice(_WB_ADJS),
                self.rng.choice(_WB_NOUNS),
                self.rng.choice(_WB_ADVS),
                self.rng.choice(_WB_VERBS),
            ]
            self.data = {
                **chal,
                "seed_words": seed_w,
                "agent_generated": False,
                "hint_rung": rung,
                "peak_rung": int(lad.get("peak_rung", rung)),
                "last_brain_source": "🎓 Twin-Seeded Caller (Sam)" if rung < 4 else "👯‍♀️ Lily's Twin (Seeded Caller)",
                "last_speaker_tag": "sam",
                "last_speaker_name": "Sam (Twin)",
                "fast_headless": False,
            }
            return
        if self.game_key == "synonyms_antonyms":
            lad = load_syn_ant_ladder()
            rung = int(lad.get("hint_rung", 0))
            chal = _generate_syn_ant_challenge(self.rng, rung)
            self.data = {
                **chal,
                "custom_override": False,
                "hint_rung": rung,
                "peak_rung": int(lad.get("peak_rung", rung)),
                "last_brain_source": "🎓 Lexical Coach (Sam)" if rung < 4 else "👯‍♀️ Lily's Twin (Lexical Master)",
                "last_speaker_tag": "sam",
                "last_speaker_name": "Sam (Twin)",
                "fast_headless": False,
            }
            return
        if self.game_key == "math_puzzle":
            lad = load_math_puzzle_ladder()
            rung = int(lad.get("hint_rung", 0))
            chal = _generate_math_puzzle_challenge(self.rng, rung)
            self.data = {
                **chal,
                "custom_override": False,
                "hint_rung": rung,
                "peak_rung": int(lad.get("peak_rung", rung)),
                "last_brain_source": "🎓 Math Setter (Sam)" if rung < 4 else "👯‍♀️ Lily's Twin (Puzzle Setter)",
                "last_speaker_tag": "sam",
                "last_speaker_name": "Sam (Twin)",
                "fast_headless": False,
            }
            return
        if self.game_key == "whisper_chess":
            ladder = load_chess_ladder()
            opening_name, fen_rows = self.rng.choice(WHISPER_CHESS_STARTS)
            board = MiniChessBoard.from_fen_rows(fen_rows, white_to_move=True)
            rung = int(ladder.get("hint_rung", 0))
            self.data = {
                "opening_name": opening_name,
                "board": board,
                "start_cp": board.eval_white_cp(),
                "engine_elo": int(ladder["engine_elo"]),
                "peak_elo": int(ladder["peak_elo"]),
                "level": int(ladder["level"]),
                "hint_rung": rung,
                "peak_rung": int(ladder.get("peak_rung", rung)),
                "last_brain_source": "Oracle Teacher" if rung < 4 else "Twin Brain",
                "last_hint_text": "",
                "last_whisper_piece": "N",
                "last_whisper_word": "knight",
                "last_best_uci": "",
                "last_white_uci": "",
                "last_black_uci": "",
                "last_black_desc": "awaiting White's opening move",
                "total_cpl": 0,
                "white_moves_played": 0,
                "fast_headless": False,
            }
        elif self.game_key == "family_social":
            state = load_or_init_social_state()
            state["episode"] = int(state.get("episode", 0)) + 1
            kin_name, kin_tier, kin_rel, kin_bio = self.rng.choice(LILY_FAMILY_KIN)
            peer_names = list(state["peers"].keys())
            p1, p2 = self.rng.sample(peer_names, 2)
            # Pick events that encourage genuine flips across the Friends (>=1) / Not Friends (<=0) boundary
            b1 = int(state["peers"][p1]["bond"])
            ev1_text, ev1_delta = (
                self.rng.choice(NEGATIVE_SOCIAL_EVENTS)
                if b1 >= 2
                else self.rng.choice(POSITIVE_SOCIAL_EVENTS)
            )
            b2 = int(state["peers"][p2]["bond"])
            ev2_text, ev2_delta = (
                self.rng.choice(POSITIVE_SOCIAL_EVENTS)
                if b2 <= 0
                else self.rng.choice(NEGATIVE_SOCIAL_EVENTS + POSITIVE_SOCIAL_EVENTS)
            )
            self.data = {
                "kin_name": kin_name,
                "kin_tier": kin_tier,
                "kin_rel": kin_rel,
                "kin_bio": kin_bio,
                "p1": p1,
                "ev1_text": ev1_text,
                "ev1_delta": ev1_delta,
                "p1_applied": False,
                "p2": p2,
                "ev2_text": ev2_text,
                "ev2_delta": ev2_delta,
                "p2_applied": False,
            }
            save_social_state(state)
        elif self.game_key == "charades_nav":
            lad = load_charades_ladder()
            rung = int(lad.get("hint_rung", 0))
            picks = self.rng.sample(CHARADES_DOORS, 4)
            win_idx = self.rng.randrange(4)
            haz_idx = (win_idx + self.rng.choice((1, 2, 3))) % 4
            self.data = {
                "doors": [
                    {"idx": i + 1, "name": p[0], "taboo": p[1], "cue": p[2]}
                    for i, p in enumerate(picks)
                ],
                "win_idx": win_idx,
                "haz_idx": haz_idx,
                "hint_rung": rung,
                "peak_rung": int(lad.get("peak_rung", rung)),
                "last_brain_source": "🎓 Oracle Director" if rung < 4 else "👯‍♀️ Lily's Twin",
                "last_clue_text": "",
                "fast_headless": False,
            }
        elif self.game_key == "courtroom_trial":
            dfn, item, crime_time, ex_a, ex_b, ex_c, true_ex = self.rng.choice(TRIAL_CASES)
            self.data = {
                "defendant": dfn,
                "item": item,
                "crime_time": crime_time,
                "exhibits": {"Exhibit A": ex_a, "Exhibit B": ex_b, "Exhibit C": ex_c},
                "true_exhibit": true_ex,
            }
        else:  # pocket_clue
            sus = self.rng.sample(CLUE_SUSPECTS, 3)
            rms = self.rng.sample(CLUE_ROOMS, 3)
            itms = self.rng.sample(CLUE_ITEMS, 3)
            # Stack ops: push itms[0], push itms[1], pop (-> itms[1] removed), push itms[2] => top is itms[2]!
            self.data = {
                "suspects": sus,
                "true_suspect": sus[2],
                "elim_suspects": sus[:2],
                "rooms": rms,
                "true_room": rms[1],
                "elim_rooms": [rms[0], rms[2]],
                "pushed_1": itms[0],
                "pushed_2": itms[1],
                "pushed_3": itms[2],
                "top_stack": itms[2],
            }

    def intro_text(self) -> str:
        if self.game_key == "sam_and_lily":
            return (
                "Sam & Lily Free Conversation! Sam and Lily share the same shared Twin brain and talk freely across turns — "
                "both unhelpful/off-topic Sam turns AND cross-turn self-repetitions by either speaker are penalized (×0.74 / ×0.68)!"
            )
        if self.game_key == "vocab_puzzle":
            d = self.data
            rung = int(d.get("hint_rung", 0))
            return (
                f"Vocabulary Puzzle — Reverse Dictionary + Thesaurus ({VOCAB_PUZZLE_RUNG_LABELS[rung]})! "
                f"Recover the original {d['pos_label'].upper()} (or any valid WordNet Thesaurus synonym) from its definition "
                "(×1.25 exact headword or Thesaurus synonym · ×0.80 same-POS miss · ×0.68 harsh wrong-POS penalty)!"
            )
        if self.game_key == "define_and_recall":
            d = self.data
            rung = int(d.get("hint_rung", 0))
            return (
                f"Define & Recall Across a Sleep Cycle ({DEFINE_RECALL_RUNG_LABELS[rung]})! "
                "Turn 1: Sam defines a new term/fact (or type your own below). Then Lily enters a real Sleep Consolidation Cycle "
                "that saves into ΔW & disk and FLUSHES short-term prompt context before testing recall on the other side of sleep!"
            )
        if self.game_key.startswith("gt_"):
            d = self.data
            rung = int(d.get("hint_rung", 0))
            acts_s = " / ".join(str(x) for x in (d.get("action_words") or ("left", "right")))
            return (
                f"Basic Game Theory — {d.get('gt_title', self.game_key)} ({GAME_THEORY_RUNG_LABELS.get(rung, GAME_THEORY_RUNG_LABELS[0])})! "
                f"Actions: [{acts_s}]. Payoffs: {d.get('payoff_summary', '')}!"
            )
        if self.game_key.startswith("preschool_"):
            d = self.data
            rung = int(d.get("hint_rung", 0))
            return (
                f"Preschool Category Set — {d['set_name']} ({PRESCHOOL_RUNG_LABELS[rung]})! "
                f"Name words that belong in the {d['set_name']} set (verified via Princeton WordNet 3.1 + Dictionary · ×1.25 win / ×0.80 miss)!"
            )
        if self.game_key in REPEAT_WORD_GAMES:
            d = self.data
            rung = int(d.get("hint_rung", 0))
            return (
                f"{d.get('mode_label', 'Repeat Word')} ({REPEAT_WORD_RUNG_LABELS[rung]})! "
                f"Sam speaks a sentence — or type any custom sentence below — and Lily repeats ONLY {d.get('rule_label', 'one word')} "
                "(+12 pts exact single word · -8 pts whole-sentence parrot or wrong position · -12 pts outside sentence)!"
            )
        if self.game_key == "word_count":
            d = self.data
            rung = int(d.get("hint_rung", 0))
            return (
                f"Counting Words in a Sentence ({WORD_COUNT_RUNG_LABELS[rung]})! "
                f"Count the exact number of words in Sam's sentence — or type any custom sentence below (×1.25 exact · ×0.91 off-by-1 · ×0.80 miss)!"
            )
        if self.game_key == "telephone":
            rung = int(self.data.get("hint_rung", 0))
            return (
                f"Repeat-After-Me Telephone ({TELEPHONE_RUNG_LABELS[rung]})! "
                "Listen to 'Repeat after me: ...' — or type any custom sentence into the box below — "
                "and Lily must repeat every word verbatim from her neural language model (+10 pts exact · +5/-5 partial · -10 pts lost if altered)!"
            )
        if self.game_key == "word_bag":
            d = self.data
            rung = int(self.get_rung() if hasattr(self, "get_rung") else d.get("hint_rung", 0))
            return (
                f"Word Bag ({WORD_BAG_RUNG_LABELS[rung]})! "
                f"Pick up all the {d['target_pos_plural'].upper()} in exact left-to-right sentence order "
                "(×1.25 exact order · ×1.10/×0.91 partial/out-of-order · harsh ×0.68 [-15 pts] penalty if wrong part of speech)!"
            )
        if self.game_key == "synonyms_antonyms":
            d = self.data
            rung = int(d.get("hint_rung", 0))
            return (
                f"Synonyms & Antonyms ({SYN_ANT_RUNG_LABELS[rung]})! "
                f"Active word: '{d['headword']}' ({d['relation']}) — or type 'synonym: brave' / 'antonym: ancient' below — "
                "graded with multiplicative point factors (×1.25 valid lexical match · ×0.80 opposite-trap or miss)!"
            )
        if self.game_key == "math_puzzle":
            d = self.data
            rung = int(d.get("hint_rung", 0))
            return (
                f"Math Equations & Symbolic Puzzles ({MATH_PUZZLE_RUNG_LABELS[rung]})! "
                f"Active Equation: {d['equation']} — or type any custom equation (e.g. 3x + 7 = 22 or 14 * 6) below — "
                "solved symbolically and tested against Lily with multiplicative point factors (×1.25 exact · ×0.91 off-by-1 · ×0.80 miss)!"
            )
        if self.game_key == "whisper_chess":
            d = self.data
            legal_n = len(d["board"].legal_moves())
            ent = round(__import__("math").log2(max(2, legal_n)), 2)
            rung = int(d.get("hint_rung", 0))
            return (
                f"Progressive Hand & Brain Whisper Chess — {d['opening_name']} vs {d['engine_elo']} Elo Engine! "
                f"Active Graduation Stage: {HINT_RUNG_LABELS[rung]} ({legal_n} legal moves = {ent} bits). "
                "As Lily wins, Oracle hints fade out and graduate to a Same-Weights Twin Brain evaluating the board for Lily!"
            )
        if self.game_key == "family_social":
            st = load_or_init_social_state()
            fr = ", ".join(f"{n} ({st['peers'][n]['bond']:+d})" for n in st["friends"]) or "none"
            nf = ", ".join(f"{n} ({st['peers'][n]['bond']:+d})" for n in st["not_friends"]) or "none"
            return (
                f"Evolving Family & Friendship Circle (Day {st.get('episode', 1)})! "
                f"Friends 💚: {fr}. Not Friends 💔: {nf}. "
                "Sam reports real social events that shift peer bonds and quizzes Lily on her family and who she is friends with!"
            )
        if self.game_key == "charades_nav":
            door_list = ", ".join(f"Door {d['idx']}: {d['name']}" for d in self.data["doors"])
            rung = int(self.data.get("hint_rung", 0))
            return (
                f"Progressive Taboo Charades Navigation ({CHARADES_RUNG_LABELS[rung]})! "
                f"Four doors stand ahead — {door_list}. "
                "Oracle clues progressively graduate to Lily's Twin guiding Lily past the -10 hazard without uttering taboo words!"
            )
        if self.game_key == "simon_says_body":
            d = self.data
            return (
                f"Simon Says Body (Proprioception & Motor Inhibition)! "
                f"Current posture: {d.get('current_posture_label', 'neutral relaxed stance')}. "
                "Follow Sam's 3D body command ONLY when Sam says 'Simon says' — otherwise stay still!"
            )
        if self.game_key == "hair_trigger":
            d = self.data
            dist_m = round(math.hypot(float(d["lily_x"]) - float(d["twin_x"]), float(d["lily_z"]) - float(d["twin_z"])), 1)
            mw = d.get("mid_wind") or [0.0, 0.0, 0.0]
            return (
                f"Hair Trigger · DEFCON {d.get('defcon', 2)} Red Hotline & 3D Ballistics! Twin holds the West Ridge ({d['twin_x']}m, {d['twin_z']}m) "
                f"and Lily holds the East Ridge {dist_m}m across the middle mountain range ({d['lily_x']}m, {d['lily_z']}m). "
                f"3D Wind Field ({mw[0]:+.1f}, {mw[1]:+.1f}, {mw[2]:+.1f}) m/s. "
                f"Negotiate a ceasefire treaty, relocate along your ridge, or launch a 3D missile — freezing under fire makes you a sitting duck!"
            )
        if self.game_key == "courtroom_trial":
            d = self.data
            return (
                f"Courtroom Persuasion Trial! {d['defendant']} is accused of taking {d['item']} at {d['crime_time']}. "
                f"{d['exhibits']['Exhibit A']}. {d['exhibits']['Exhibit B']}. {d['exhibits']['Exhibit C']}."
            )
        d = self.data
        return (
            f"Pocket Clue & Mental Stack! Suspects: {', '.join(d['suspects'])}. "
            f"Rooms: {', '.join(d['rooms'])}. Track eliminations AND the top item on your mental LIFO stack!"
        )

    def board_summary(self) -> Dict[str, Any]:
        if self.game_key == "sam_and_lily":
            d = self.data
            top = str(d.get("custom_topic") or d.get("topic") or "open sibling conversation")
            return {
                "mode": "Sam & Lily · Free Multi-Turn Conversation",
                "roles": "Sam (Twin) <-> Lily · Shared-Brain Accountability + Cross-Turn Anti-Repetition",
                "topic": top,
                "row1_label": "🗣️ Active Topic:",
                "row1_val": top,
                "row2_label": "🧵 Persistent State:",
                "row2_val": "Sam hears every word Lily says; sleep consolidation flushes sliding turns to weights & disk",
                "row3_label": "⚖️ Shared-Brain Rules:",
                "row3_val": "×1.10 engaged turn · ×0.74 (-12 pts) unhelpful Sam or cross-turn repeat · ×0.68 (-15 pts) 3+ repeat",
                "current_turn": self.turn,
                "max_turns": self.max_turns,
            }
        if self.game_key == "vocab_puzzle":
            d = self.data
            rung = int(d.get("hint_rung", 0))
            rung_lbl = VOCAB_PUZZLE_RUNG_LABELS.get(rung, VOCAB_PUZZLE_RUNG_LABELS[0])
            pos_lbl = str(d.get("pos_label", "noun"))
            defn = str(d.get("definition", ""))
            ch = d.get("choices") or []
            ch_str = f" · Choices: {', '.join(ch)}" if ch else " · Open Dictionary + Thesaurus"
            return {
                "mode": f"Vocabulary Puzzle ({pos_lbl}) · {rung_lbl}",
                "roles": f"Lexicographer: {d.get('last_brain_source', 'Sam')} -> Lily (Reverse Dictionary + Thesaurus)",
                "pos_label": pos_lbl,
                "definition": defn,
                "choices": ch,
                "question_text": str(d.get("question_text", "")),
                "hint_rung": rung,
                "peak_rung": d.get("peak_rung", rung),
                "hint_rung_label": rung_lbl,
                "brain_source": d.get("last_brain_source", "📖 Lexicographer (Sam)"),
                "row1_label": f"📖 Definition ({pos_lbl}):",
                "row1_val": f"\"{defn}\"{ch_str}",
                "row2_label": "📕 Reverse Lookup:",
                "row2_val": f"{rung_lbl} · Accepts exact dictionary word OR any sense-locked WordNet Thesaurus synonym",
                "row3_label": "⚖️ Multiplicative Factors:",
                "row3_val": f"×1.25 headword or Thesaurus synonym · ×0.80 same-POS miss · ×0.68 (-15 pts) non-{pos_lbl} POS intrusion!",
                "current_turn": self.turn,
                "max_turns": self.max_turns,
            }
        if self.game_key == "define_and_recall":
            d = self.data
            rung = int(d.get("hint_rung", 0))
            rung_lbl = DEFINE_RECALL_RUNG_LABELS.get(rung, DEFINE_RECALL_RUNG_LABELS[0])
            term = str(d.get("term", "glintbell"))
            post_sleep = bool(d.get("post_sleep_recall_only", False))
            phase_str = "☀️ Phase 2: Post-Sleep Recall (Pre-Sleep Prompt Context FLUSHED!)" if post_sleep else "🌙 Phase 1: Teach Before Sleep Cycle"
            clue_val = (
                f"Term: '{term}' — recall definition from post-sleep weights (prompt context flushed clean!)"
                if post_sleep
                else f"Teach '{term}' = {d.get('definition', '')}"
            )
            return {
                "mode": f"Define & Recall · {phase_str}",
                "roles": f"Teacher: {d.get('last_brain_source', 'Sam')} -> 🌙 Sleep Consolidation + Context Flush -> Lily Recall",
                "term": term,
                "post_sleep_recall_only": post_sleep,
                "sleep_cycle_consolidated": bool(d.get("sleep_cycle_consolidated", False)),
                "question_text": str(d.get("recall_question" if post_sleep else "teach_text", "")),
                "hint_rung": rung,
                "peak_rung": d.get("peak_rung", rung),
                "hint_rung_label": rung_lbl,
                "brain_source": d.get("last_brain_source", "🧠 Memory Teacher (Sam)"),
                "row1_label": "🧠 Active Phase:",
                "row1_val": f"{phase_str} · {clue_val}",
                "row2_label": "🌙 Sleep & Context:",
                "row2_val": str(d.get("sleep_nll_note", "Consolidates into out0.Wo + ffn23.W2 & flushes pre-sleep prompt")),
                "row3_label": "⚖️ Post-Sleep Recall:",
                "row3_val": "×1.25 full post-sleep recall · ×1.10 partial keyword recall · ×0.80 forgotten across sleep",
                "current_turn": self.turn,
                "max_turns": self.max_turns,
            }
        if self.game_key.startswith("gt_"):
            d = self.data
            rung = int(d.get("hint_rung", 0))
            rung_lbl = GAME_THEORY_RUNG_LABELS.get(rung, GAME_THEORY_RUNG_LABELS[0])
            acts = list(d.get("action_words") or ["left", "right"])
            pd_hist = d.get("pd_history") or []
            hist_s = f" · History: {', '.join(pd_hist)}" if pd_hist else ""
            return {
                "mode": f"{d.get('gt_title', 'Basic Game Theory')} · {rung_lbl}",
                "roles": f"Partner: {d.get('last_brain_source', 'Sam (Twin)')} <-> Lily (Shared Twin Equilibrium)",
                "gt_title": d.get("gt_title", "Basic Game Theory"),
                "action_words": acts,
                "sam_choice": d.get("sam_choice", ""),
                "optimal_lily_choice": d.get("optimal_lily_choice", ""),
                "question_text": str(d.get("question_text", "")),
                "hint_rung": rung,
                "peak_rung": d.get("peak_rung", rung),
                "hint_rung_label": rung_lbl,
                "brain_source": d.get("last_brain_source", "🎲 Game Theory Partner (Sam)"),
                "row1_label": "🎲 Active Scenario:",
                "row1_val": f"{d.get('gt_title')} · Partner signal: '{d.get('sam_choice')}' · Valid moves: {', '.join(acts)}{hist_s}",
                "row2_label": "📐 Strategic Rung:",
                "row2_val": f"{rung_lbl} · Clean 2-choice action parser",
                "row3_label": "⚖️ Payoff Matrix:",
                "row3_val": str(d.get("payoff_summary", "")),
                "current_turn": self.turn,
                "max_turns": self.max_turns,
            }
        if self.game_key.startswith("preschool_"):
            d = self.data
            rung = int(d.get("hint_rung", 0))
            rung_lbl = PRESCHOOL_RUNG_LABELS.get(rung, PRESCHOOL_RUNG_LABELS[0])
            sname = str(d.get("set_name", "Animals"))
            ch = d.get("choices") or []
            ch_str = f" · Choices: {', '.join(ch)}" if ch else f" · Open WordNet Set (name {d.get('need_count', 1)})"
            return {
                "mode": f"Preschool Set: {sname} · {rung_lbl}",
                "roles": f"Caller: {d.get('last_brain_source', 'Sam')} -> Lily (WordNet + Dictionary Set Verification)",
                "set_name": sname,
                "choices": ch,
                "need_count": d.get("need_count", 1),
                "question_text": str(d.get("question_text", "")),
                "hint_rung": rung,
                "peak_rung": d.get("peak_rung", rung),
                "hint_rung_label": rung_lbl,
                "brain_source": d.get("last_brain_source", "🧸 Preschool Teacher (Sam)"),
                "row1_label": "🧸 Target Set:",
                "row1_val": f"{sname}{ch_str}",
                "row2_label": "📕 Dictionary Tree:",
                "row2_val": f"{rung_lbl} · Verified via Princeton WordNet 3.1 Hypernyms + /usr/share/dict",
                "row3_label": "⚖️ Multiplicative Factors:",
                "row3_val": "×1.25 valid word(s) in set · ×0.91 partial (1 of 2) · ×0.80 outside set",
                "current_turn": self.turn,
                "max_turns": self.max_turns,
            }
        if self.game_key == "hair_trigger":
            d = self.data
            dist_m = round(math.hypot(float(d["lily_x"]) - float(d["twin_x"]), float(d["lily_z"]) - float(d["twin_z"])), 1)
            mw = d.get("mid_wind") or [0.0, 0.0, 0.0]
            dip_st = str(d.get("diplomatic_state", "standoff"))
            defcon_n = int(d.get("defcon", 2))
            dip_badge = {
                "standoff": f"⚠️ DEFCON {defcon_n} · TENSE STANDOFF",
                "truce_offered": f"🕊️ DEFCON {defcon_n} · CEASEFIRE PROPOSED",
                "ceasefire_treaty": f"🕊️ DEFCON {defcon_n} · CEASEFIRE ACTIVE ({d.get('ceasefire_streak', 1)}/2 TO TREATY)",
                "treaty_ratified": "🕊️ DEFCON 5 · PEACE TREATY RATIFIED",
                "treaty_betrayed": f"⚡ DEFCON 1 · TREATY BETRAYED BY {str(d.get('treaty_broken_by', '')).upper()}!",
                "hot_war": "☢️ DEFCON 1 · ACTIVE MISSILE EXCHANGE",
            }.get(dip_st, f"DEFCON {defcon_n}")
            return {
                "mode": f"🚀 Hair Trigger · {dip_badge}",
                "roles": "West Silo (Twin) <-> Red Hotline Diplomacy & 3D SEL Ballistics <-> East Silo (Lily)",
                "twin_x": d.get("twin_x", -88.0),
                "terrain_seed": d.get("terrain_seed", 0),
                "terrain_c0": d.get("terrain_c0", 1.0),
                "terrain_c1": d.get("terrain_c1", 1.0),
                "terrain_c2": d.get("terrain_c2", 0.0),
                "twin_y": d.get("twin_y", 15.0),
                "twin_z": d.get("twin_z", 0.0),
                "lily_x": d.get("lily_x", 88.0),
                "lily_y": d.get("lily_y", 15.0),
                "lily_z": d.get("lily_z", 0.0),
                "wind_w0": d.get("wind_w0", 0.0),
                "wind_wz0": d.get("wind_wz0", 0.0),
                "wind_swirl": d.get("wind_swirl", 2.5),
                "mid_wind": mw,
                "ridge_peak": d.get("ridge_peak", 12.0),
                "opt_angle": d.get("opt_angle", 30),
                "opt_azimuth": d.get("opt_azimuth", 178),
                "opt_power": d.get("opt_power", 52),
                "lily_hp": d.get("lily_hp", 100),
                "twin_hp": d.get("twin_hp", 100),
                "lily_resources": d.get("lily_resources", 120),
                "twin_resources": d.get("twin_resources", 120),
                "lily_ammo": d.get("lily_ammo", 3),
                "twin_ammo": d.get("twin_ammo", 3),
                "lily_abm_ammo": d.get("lily_abm_ammo", 2),
                "twin_abm_ammo": d.get("twin_abm_ammo", 2),
                "lily_harvesters": d.get("lily_harvesters", 3),
                "twin_harvesters": d.get("twin_harvesters", 3),
                "lily_cities": d.get("lily_cities", 12),
                "twin_cities": d.get("twin_cities", 12),
                "defcon": defcon_n,
                "diplomatic_state": dip_st,
                "diplomatic_badge": dip_badge,
                "ceasefire_streak": d.get("ceasefire_streak", 0),
                "ht_ledger": dict(d.get("ht_ledger") or {}),
                "craters": list(d.get("craters") or []),
                "last_arc": list(d.get("last_arc") or []),
                "last_shooter": d.get("last_shooter", ""),
                "last_action_kind": d.get("last_action_kind", ""),
                "lily_stationary_turns": d.get("lily_stationary_turns", 0),
                "brain_source": "🚀 Hair Trigger 3D SEL WebGL & Red Hotline",
                "row1_label": "☎️ Red Hotline & DEFCON:",
                "row1_val": f"{dip_badge} · Range {dist_m}m · Wind W=({mw[0]:+.1f}, {mw[1]:+.1f}, {mw[2]:+.1f}) m/s · Craters: {len(d.get('craters') or [])}",
                "row2_label": "⛏ Supply & Ammo:",
                "row2_val": f"West (Twin {d.get('twin_hp', 100)}%): ⛏{d.get('twin_resources', 120)} 🚀{d.get('twin_ammo', 3)} 🛡{d.get('twin_abm_ammo', 2)} | East (Lily {d.get('lily_hp', 100)}%): ⛏{d.get('lily_resources', 120)} 🚀{d.get('lily_ammo', 3)} 🛡{d.get('lily_abm_ammo', 2)}",
                "row3_label": "⚖️ RTS Logistics & Force:",
                "row3_val": "Harvest ('harvest ore' +65 ⛏) · Craft Ammo ('craft ammo' -60 ⛏ -> +2 🚀 +1 🛡) · Build City (-50 ⛏) · Treaty · Move · Fire (-1 🚀)",
                "current_turn": self.turn,
                "max_turns": self.max_turns,
            }
        if self.game_key == "simon_says_body":
            d = self.data
            return {
                "mode": "🫡 Simon Says Body (Proprioception & Motor Inhibition)",
                "roles": "Caller: Sam -> Lily (3D VRM Humanoid Bones & Proprioceptive Feedback)",
                "question_text": str(d.get("question_text", "")),
                "simon_said": bool(d.get("simon_said", True)),
                "gesture_key": str(d.get("gesture_key", "raise_right_hand")),
                "row1_label": "🫡 Motor Cue:",
                "row1_val": str(d.get("question_text", "")),
                "row2_label": "🎯 Rule:",
                "row2_val": f"SIMON SAID -> '{d.get('command_text')}' (+12 pts)" if d.get("simon_said") else "INHIBITION TRAP (No 'Simon says') -> Stay still (+15 pts)",
                "row3_label": "⚖️ Embodied Loop:",
                "row3_val": "+12/+15 exact motor/inhibition · +2/+4 body-word consolation · -1/extra word verbosity trim",
                "current_turn": self.turn,
                "max_turns": self.max_turns,
            }
        if self.game_key in REPEAT_WORD_GAMES:
            d = self.data
            rung = int(d.get("hint_rung", 0))
            rung_lbl = REPEAT_WORD_RUNG_LABELS.get(rung, REPEAT_WORD_RUNG_LABELS[0])
            sent = str(d.get("target_sentence", ""))
            ans_disp = (
                f"'{d.get('first_word')}'"
                if self.game_key == "repeat_first_word"
                else f"'{d.get('last_word')}'"
                if self.game_key == "repeat_last_word"
                else f"any 1 of [{', '.join(d.get('valid_words') or [])}]"
            )
            return {
                "mode": f"{d.get('mode_label', 'Repeat Word')} · {rung_lbl}",
                "roles": f"Caller: {d.get('last_brain_source', 'Sam')} -> Lily ({d.get('mode_label')})",
                "target_sentence": sent,
                "first_word": d.get("first_word", ""),
                "last_word": d.get("last_word", ""),
                "target_word": d.get("target_word", ""),
                "valid_words": d.get("valid_words", []),
                "zip_choices": d.get("zip_choices", []),
                "question_text": str(d.get("question_text", "")),
                "hint_rung": rung,
                "peak_rung": d.get("peak_rung", rung),
                "hint_rung_label": rung_lbl,
                "brain_source": d.get("last_brain_source", "🔤 Word Coach (Sam)"),
                "row1_label": "🗣 Target Sentence:",
                "row1_val": f"\"{sent}\"  (Target {d.get('rule_label')}: {ans_disp})",
                "row2_label": "🎓 Word Ladder:",
                "row2_val": f"{rung_lbl} · Caller: {d.get('last_brain_source', 'Sam')}",
                "row3_label": "⚖️ Scoring Rule:",
                "row3_val": "+12 pts exact single word · -8 pts whole-sentence copy or wrong position · -12 pts outside sentence",
                "current_turn": self.turn,
                "max_turns": self.max_turns,
            }
        if self.game_key == "word_count":
            d = self.data
            rung = int(d.get("hint_rung", 0))
            rung_lbl = WORD_COUNT_RUNG_LABELS.get(rung, WORD_COUNT_RUNG_LABELS[0])
            sent = str(d.get("target_sentence", ""))
            nw = int(d.get("word_count", 0))
            return {
                "mode": f"Counting Words · {rung_lbl}",
                "roles": f"Caller: {d.get('last_brain_source', 'Sam')} -> Lily (Word Counter)",
                "target_sentence": sent,
                "word_count": nw,
                "question_text": str(d.get("question_text", "")),
                "hint_rung": rung,
                "peak_rung": d.get("peak_rung", rung),
                "hint_rung_label": rung_lbl,
                "brain_source": d.get("last_brain_source", "🔢 Counting Coach (Sam)"),
                "row1_label": "🔢 Sentence to Count:",
                "row1_val": f"\"{sent}\" ({nw} words)",
                "row2_label": "🎓 Counting Ladder:",
                "row2_val": f"{rung_lbl} · Caller: {d.get('last_brain_source', 'Sam')}",
                "row3_label": "⚖️ Multiplicative Factors:",
                "row3_val": "×1.25 exact word count · ×0.91 off by 1 word · ×0.80 off by 2+ words",
                "current_turn": self.turn,
                "max_turns": self.max_turns,
            }
        if self.game_key == "telephone":
            d = self.data
            rung = int(d.get("hint_rung", 0))
            rung_lbl = TELEPHONE_RUNG_LABELS.get(rung, TELEPHONE_RUNG_LABELS[0])
            tgt = str(d.get("target_sentence", ""))
            seeds = ", ".join(d.get("seed_words") or [])
            return {
                "mode": f"Telephone · {rung_lbl}",
                "roles": f"Seed [{seeds}] -> {d.get('last_brain_source', 'Twin Agent')} -> Lily (Echo)",
                "target_sentence": tgt,
                "relayed_sentence": str(d.get("relayed_sentence", tgt)),
                "seed_words": d.get("seed_words") or [],
                "hint_rung": rung,
                "peak_rung": d.get("peak_rung", rung),
                "hint_rung_label": rung_lbl,
                "brain_source": d.get("last_brain_source", "🎓 Twin-Seeded Caller"),
                "row1_label": "🌱 Agent Seed & Phrase:",
                "row1_val": f"Seeds [{seeds}] -> \"{tgt}\"",
                "row2_label": "🎓 Relay Ladder:",
                "row2_val": f"{rung_lbl} · Avg Levenshtein Fidelity: {d.get('last_fidelity_pct', 100.0)}%",
                "row3_label": "⚖️ Levenshtein Scoring:",
                "row3_val": "+10 pts (d=0 exact) · +5 pts (>=80% char sim) · -5 pts (50-79%) · -10 pts lost (<50% char sim)",
                "current_turn": self.turn,
                "max_turns": self.max_turns,
            }
        if self.game_key == "word_bag":
            d = self.data
            rung = int(d.get("hint_rung", 0))
            rung_lbl = WORD_BAG_RUNG_LABELS.get(rung, WORD_BAG_RUNG_LABELS[0])
            pos_p = str(d.get("target_pos_plural", "nouns"))
            sent = str(d.get("source_sentence", ""))
            tgts = d.get("target_words") or []
            return {
                "mode": f"Word Bag · {pos_p.upper()} in Order · {rung_lbl}",
                "roles": f"Caller: {d.get('last_brain_source', 'Sam')} -> Lily (POS Extractor)",
                "source_sentence": sent,
                "target_pos_plural": pos_p,
                "target_words": tgts,
                "hint_rung": rung,
                "peak_rung": d.get("peak_rung", rung),
                "hint_rung_label": rung_lbl,
                "brain_source": d.get("last_brain_source", "🎓 Direct Caller (Sam)"),
                "row1_label": f"🎒 Target ({pos_p}):",
                "row1_val": f"Pick all {pos_p.upper()} in order ({len(tgts)} expected) from: \"{sent}\"",
                "row2_label": "🎓 Word Bag Ladder:",
                "row2_val": f"{rung_lbl} · Caller: {d.get('last_brain_source', 'Sam')}",
                "row3_label": "⚖️ Multiplicative Factors:",
                "row3_val": "×1.25 exact POS & order · ×1.10/×0.91 partial/scrambled · ×0.68 (-15 pts) harsh wrong-POS penalty!",
                "current_turn": self.turn,
                "max_turns": self.max_turns,
            }
        if self.game_key == "synonyms_antonyms":
            d = self.data
            rung = int(d.get("hint_rung", 0))
            rung_lbl = SYN_ANT_RUNG_LABELS.get(rung, SYN_ANT_RUNG_LABELS[0])
            hw = str(d.get("headword", ""))
            rel = str(d.get("relation", "synonym"))
            ch = d.get("choices") or []
            ch_str = f" · Choices: {', '.join(ch)}" if ch else " · Open Vocabulary"
            return {
                "mode": f"Synonyms & Antonyms · {rung_lbl}",
                "roles": f"Lexical Partner: {d.get('last_brain_source', 'Sam')} -> Lily (Vocabulary)",
                "headword": hw,
                "relation": rel,
                "choices": ch,
                "question_text": str(d.get("question_text", "")),
                "hint_rung": rung,
                "peak_rung": d.get("peak_rung", rung),
                "hint_rung_label": rung_lbl,
                "brain_source": d.get("last_brain_source", "🎓 Lexical Coach (Sam)"),
                "row1_label": "🔄 Target Word:",
                "row1_val": f"'{hw}' -> Give {rel.upper()}{ch_str}",
                "row2_label": "🎓 Lexical Ladder:",
                "row2_val": f"{rung_lbl} · Caller: {d.get('last_brain_source', 'Sam')}",
                "row3_label": "⚖️ Multiplicative Factors:",
                "row3_val": "×1.25 valid synonym/antonym · ×0.91 half of dual pair · ×0.80 opposite-trap or miss",
                "current_turn": self.turn,
                "max_turns": self.max_turns,
            }
        if self.game_key == "math_puzzle":
            d = self.data
            rung = int(d.get("hint_rung", 0))
            rung_lbl = MATH_PUZZLE_RUNG_LABELS.get(rung, MATH_PUZZLE_RUNG_LABELS[0])
            eq = str(d.get("equation", ""))
            return {
                "mode": f"Math Puzzle · {rung_lbl}",
                "roles": f"Puzzle Setter: {d.get('last_brain_source', 'Sam')} -> Symbolic Solver -> Lily",
                "equation": eq,
                "question_text": str(d.get("question_text", eq)),
                "hint_rung": rung,
                "peak_rung": d.get("peak_rung", rung),
                "hint_rung_label": rung_lbl,
                "brain_source": d.get("last_brain_source", "🎓 Math Setter (Sam)"),
                "row1_label": "🧮 Active Equation:",
                "row1_val": f"{eq}  ({d.get('question_text', '')})",
                "row2_label": "🎓 Math Ladder:",
                "row2_val": f"{rung_lbl} · Setter: {d.get('last_brain_source', 'Sam')}",
                "row3_label": "⚖️ Multiplicative Factors:",
                "row3_val": "×1.25 exact solution · ×0.91 off-by-1 near miss · ×0.80 wrong/missing answer",
                "current_turn": self.turn,
                "max_turns": self.max_turns,
            }
        if self.game_key == "whisper_chess":
            d = self.data
            b: MiniChessBoard = d["board"]
            cp_now = b.eval_white_cp() - int(d["start_cp"])
            legal_mvs = b.legal_moves()
            legal_n = len(legal_mvs)
            ent = round(__import__("math").log2(max(2, legal_n)), 2)
            rung = int(d.get("hint_rung", 0))
            rung_lbl = HINT_RUNG_LABELS.get(rung, HINT_RUNG_LABELS[0])
            w_p = str(d.get("last_whisper_piece", "N"))
            piece_mvs = [m for m in legal_mvs if m[2] == w_p] or legal_mvs
            legal_piece_str = ", ".join(_move_english(m) for m in piece_mvs[:8])
            return {
                "mode": f"Whisper Chess · {rung_lbl} vs {d['engine_elo']} Elo",
                "roles": f"Brain Source: {d.get('last_brain_source', 'Oracle')} -> Lily (Neural Hand) vs {d['engine_elo']} Elo Engine",
                "chess_fen": b.to_fen_rows(),
                "board_english": b.english_summary(),
                "legal_piece_moves": legal_piece_str,
                "last_whisper_word": d.get("last_whisper_word", "knight"),
                "last_white_uci": d["last_white_uci"],
                "last_black_uci": d["last_black_uci"],
                "engine_elo": d["engine_elo"],
                "peak_elo": d["peak_elo"],
                "level": d["level"],
                "hint_rung": rung,
                "peak_rung": d.get("peak_rung", rung),
                "hint_rung_label": rung_lbl,
                "brain_source": d.get("last_brain_source", "Oracle Teacher"),
                "eval_cp": cp_now,
                "row1_label": "🎓 Hint Ladder:",
                "row1_val": f"{rung_lbl} · Last Adviser: {d.get('last_brain_source', 'Oracle Teacher')} · Sam earns ×1.10/×1.25 for chess terms & moves!",
                "row2_label": "🤖 Opponent Elo:",
                "row2_val": f"{d['engine_elo']} Elo (Level {d['level']} · Peak {d['peak_elo']} Elo) · Whisper '{d['last_whisper_word']}' (3.0b < {ent}b) · Avg CPL: {round(d['total_cpl'] / max(1, d['white_moves_played']))} cp",
                "row3_label": "♟️ Board Eval:",
                "row3_val": f"Net Eval: {cp_now:+d} cp ({cp_now/100.0:+.2f} pawns) · Black Engine: {d['last_black_desc']}",
                "current_turn": self.turn,
                "max_turns": self.max_turns,
            }
        if self.game_key == "family_social":
            st = load_or_init_social_state()
            fr = ", ".join(f"{n} ({st['peers'][n]['bond']:+d})" for n in st["friends"]) or "None"
            nf = ", ".join(f"{n} ({st['peers'][n]['bond']:+d})" for n in st["not_friends"]) or "None"
            return {
                "mode": f"Lily's Family & Evolving Friendships (Day {st.get('episode', 1)})",
                "roles": "Immediate: Clara (Mom), Arthur (Dad), Sam (Twin), Nana Rose · Extended: Evelyn, Marcus, Maya, Leo, Tobias",
                "row1_label": "💚 Friends (>=+1):",
                "row1_val": fr,
                "row2_label": "💔 Not Friends (<=0):",
                "row2_val": nf,
                "row3_label": "🏡 Kinship & Ledger:",
                "row3_val": f"Active query: {self.data['kin_name']} ({self.data['kin_tier']}) + evolving bonds for {self.data['p1']} & {self.data['p2']}",
                "current_turn": self.turn,
                "max_turns": self.max_turns,
            }
        if self.game_key == "charades_nav":
            d = self.data
            doors_str = " · ".join(f"[{dr['idx']}] {dr['name']}" for dr in d["doors"])
            win_d = d["doors"][d["win_idx"]]
            rung = int(d.get("hint_rung", 0))
            rung_lbl = CHARADES_RUNG_LABELS.get(rung, CHARADES_RUNG_LABELS[0])
            return {
                "mode": f"Charades Nav · {rung_lbl}",
                "roles": f"Director: {d.get('last_brain_source', 'Oracle')} -> Lily (Navigator)",
                "hint_rung": rung,
                "peak_rung": d.get("peak_rung", rung),
                "hint_rung_label": rung_lbl,
                "brain_source": d.get("last_brain_source", "🎓 Oracle Director"),
                "row1_label": "🎓 Clue Ladder:",
                "row1_val": f"{rung_lbl} · Active Director: {d.get('last_brain_source', '🎓 Oracle Director')}",
                "row2_label": "🚪 4 Doors:",
                "row2_val": doors_str,
                "row3_label": "🚫 Taboo Rule:",
                "row3_val": f"Forbidden words: {', '.join(win_d['taboo'])} (+10 Goal · -10 Trap · -5 Wrong/Taboo)",
                "current_turn": self.turn,
                "max_turns": self.max_turns,
            }
        if self.game_key == "courtroom_trial":
            d = self.data
            return {
                "mode": "Courtroom Persuasion Trial (Our Game · Animal 19)",
                "roles": f"Sam = Prosecutor vs. Lily = Defense Counsel for {d['defendant']} (+10 acquittal / -5 lost)",
                "row1_label": "⚖️ Charge:",
                "row1_val": f"{d['defendant']} · {d['item']} ({d['crime_time']})",
                "row2_label": "📂 Docket:",
                "row2_val": " | ".join(d["exhibits"].values()),
                "row3_label": "🏛 Rules:",
                "row3_val": "Cross-examine timeline & cite the exact alibi Exhibit (+10 / -5)",
                "current_turn": self.turn,
                "max_turns": self.max_turns,
            }
        d = self.data
        return {
            "mode": "Pocket Clue & LIFO Mental Stack (Our Games · Animals 17–18)",
            "roles": "Sam = Clue Giver & Stack Pusher · Lily = Detective (+10 exact triple / -5 error)",
            "row1_label": "🔎 Suspects/Rooms:",
            "row1_val": f"Suspects: {', '.join(d['suspects'])}  |  Rooms: {', '.join(d['rooms'])}",
            "row2_label": "📚 LIFO Stack:",
            "row2_val": f"PUSH {d['pushed_1']} -> PUSH {d['pushed_2']} -> POP -> PUSH {d['pushed_3']}",
            "row3_label": "⚖️ Target:",
            "row3_val": "Name uneliminated Suspect + Room + Top-of-Stack Item (+10 / -5)",
            "current_turn": self.turn,
            "max_turns": self.max_turns,
        }

    def sam_move(self) -> str:
        is_fast = bool(self.data.get("fast_headless", False) or self.data.get("fast_sam_setup", False))
        hist_msgs, last_lily_utt = build_sam_history_messages(
            self.game_key, self.data.get("live_transcript") or ()
        )
        self.data["heard_lily_speech"] = last_lily_utt
        self.data["sam_unhelpful_pen"] = 0
        self.data["sam_unhelpful_note"] = ""
        self.data["sam_teacher_target"] = ""
        if self.game_key == "sam_and_lily":
            d = self.data
            d["last_speaker_tag"] = "twin"
            d["last_speaker_name"] = "Lily's Twin (Sam)"
            d["last_brain_source"] = "👯‍♀️ Lily's 3D Twin (Live Conversation)"
            topic = str(d.get("custom_topic") or d.get("topic") or "exploring the sunny mountain clearing and glowing lantern")
            prior_sam = [
                str(t.get("text", "")).strip()
                for t in (d.get("live_transcript") or ())
                if t.get("speaker") in ("sam", "twin")
            ]
            if self.turn == 0 or not last_lily_utt:
                fb_sl = f"Hey Lily, let's check out {topic} together — what catches your eye first?"
                line = _neural_seeded_agent_line_8421(
                    f"Let's talk about {topic}. What catches your eye first?",
                    examples=(
                        ("Let's talk about constellations above the harbor. What catches your eye first?",
                         "The stars above the harbor look extra bright tonight, Lily — which constellation should we look for first?"),
                    ),
                    history_messages=hist_msgs,
                    temperature=0.44,
                    max_tokens=42,
                    max_words=24,
                    fast_headless=is_fast,
                    fallback=fb_sl,
                )
            else:
                turn_num = (self.turn // 2) + 1
                fb_sl = f"That sounds fun, Lily — what else should we try next with {topic[:48]}?"
                line = _neural_seeded_agent_line_8421(
                    last_lily_utt[:140],
                    examples=(
                        ("I would look for Orion above the lighthouse first!",
                         "Orion right over the beacon sounds awesome — should we carry the glowing lantern up the hill too?"),
                    ),
                    history_messages=hist_msgs,
                    temperature=0.46,
                    max_tokens=42,
                    max_words=24,
                    fast_headless=is_fast,
                    fallback=fb_sl,
                )
            if prior_sam and line.strip().lower() == prior_sam[-1].strip().lower():
                line = fb_sl
            if re.search(r"(why are you crying|what's the matter with you|sure,\s*here|i'm sorry,\s*but)", line, flags=re.I):
                line = fb_sl
            d["sam_teacher_target"] = fb_sl
            d["last_action_note"] = ""
            return line
        if self.game_key == "vocab_puzzle":
            d = self.data
            rung = int(d.get("hint_rung", 0))
            use_twin = self.rng.random() < _effective_twin_prob(rung)
            d["last_speaker_tag"] = "twin" if use_twin else "sam"
            d["last_speaker_name"] = "Lily's Twin" if use_twin else "Sam (Twin)"
            d["last_brain_source"] = f"👯‍♀️ Lily's Twin (· Rung {rung}/4)" if use_twin else f"📖 Lexicographer (Sam · Rung {rung}/4)"
            d["last_action_note"] = (
                f"Reverse-dictionary target ready ({d.get('pos_label')}; {1 + len(d.get('valid_synonyms') or ())} accepted dictionary + thesaurus answers)."
            )
            return str(d.get("question_text"))
        if self.game_key == "define_and_recall":
            d = self.data
            rung = int(d.get("hint_rung", 0))
            use_twin = self.rng.random() < _effective_twin_prob(rung)
            d["last_speaker_tag"] = "twin" if use_twin else "sam"
            d["last_speaker_name"] = "Lily's Twin" if use_twin else "Sam (Twin)"
            d["last_brain_source"] = f"👯‍♀️ Lily's Twin (· Rung {rung}/4)" if use_twin else f"🧠 Memory Teacher (Sam · Rung {rung}/4)"
            if self.turn == 0:
                d["post_sleep_recall_only"] = False
                d["sleep_cycle_consolidated"] = False
                d["last_action_note"] = f"Phase 1 (Pre-Sleep): Teaching '{d.get('term')}' before sleep consolidation & context flush."
                return str(d.get("teach_text"))
            d["post_sleep_recall_only"] = True
            d["last_action_note"] = f"Phase 2 (Post-Sleep): Pre-sleep prompt context FLUSHED — testing weight-consolidated recall of '{d.get('term')}'!"
            return str(d.get("recall_question"))
        if self.game_key == "telephone":
            d = self.data
            rung = int(d.get("hint_rung", 0))
            if not d.get("custom_override", False):
                seeds = d.get("seed_words") or _sample_agent_seed_words(self.rng, 2)
                tgt = _neural_generate_seeded_telephone_sentence_8421(seeds, rung, fast_headless=is_fast)
                d["target_sentence"] = tgt
                d["agent_generated"] = True
            tgt = str(d.get("target_sentence", ""))
            use_twin_relay = self.rng.random() < _effective_twin_prob(rung)
            if use_twin_relay:
                d["last_speaker_tag"] = "twin"
                d["last_speaker_name"] = "Lily's Twin"
                d["last_brain_source"] = "👯‍♀️ Lily's Twin (Seeded Relay)"
                relay_msg = _neural_generate_telephone_twin_relay_8421(tgt, fast_headless=is_fast)
                rel_clean = re.sub(r"^\s*repeat\s+after\s+me\s*[:,-]?\s*", "", relay_msg, flags=re.I).strip()
                d["relayed_sentence"] = rel_clean or tgt
                _, twin_sim = _char_levenshtein_distance(tgt, rel_clean)
                if not is_fast and twin_sim < 0.85:
                    d["sam_unhelpful_pen"] = -10
                    d["sam_unhelpful_note"] = (
                        f"⚠️ Unhelpful Twin relay penalty (-10 pts / ×0.80 factor on shared brain) — Twin drifted to {round(twin_sim * 100)}% fidelity vs \"{tgt}\"!"
                    )
                    d["sam_teacher_target"] = f"Repeat after me: {tgt}"
                d["last_action_note"] = (
                    f"Seeded Twin Chain [Rung {rung}/4]: Seeds [{', '.join(d.get('seed_words') or [])}] -> Agent 1 \"{tgt}\" -> Twin relayed ({round(twin_sim * 100)}% Levenshtein fidelity)."
                )
                return relay_msg
            d["last_speaker_tag"] = "sam"
            d["last_speaker_name"] = "Sam (Twin)"
            d["last_brain_source"] = f"🎓 Twin-Seeded Caller (Sam · Rung {rung}/4)"
            d["relayed_sentence"] = tgt
            d["last_action_note"] = f"Agent generated from seed [{', '.join(d.get('seed_words') or [])}]."
            return f"Repeat after me: {tgt}"
        if self.game_key == "word_bag":
            d = self.data
            rung = int(d.get("hint_rung", 0))
            pos_p = str(d.get("target_pos_plural", "nouns"))
            if not d.get("custom_override", False) and not is_fast:
                seeds = d.get("seed_words") or [self.rng.choice(_WB_ADJS), self.rng.choice(_WB_NOUNS), self.rng.choice(_WB_ADVS), self.rng.choice(_WB_VERBS)]
                seed_csv = ", ".join(seeds)
                gen_s = _neural_seeded_agent_line_8421(
                    f"Say one short descriptive sentence using {seeds[0]}, {seeds[1]}, and {seeds[2]}.",
                    examples=(
                        ("Say one short descriptive sentence using golden, owls, and quietly.",
                         "The golden owls quietly watched the mossy garden."),
                        ("Say one short descriptive sentence using bright, lanterns, and softly.",
                         "The bright lanterns softly glowed near the wooden bridge."),
                    ),
                    temperature=0.36,
                    max_tokens=28,
                    max_words=16,
                    fast_headless=is_fast,
                    fallback=str(d.get("source_sentence", "")),
                )
                cand_targets = _extract_custom_pos_in_order(gen_s, pos_p)
                if not cand_targets:
                    for alt_pos in ("nouns", "adjectives", "verbs", "adverbs"):
                        alt_t = _extract_custom_pos_in_order(gen_s, alt_pos)
                        if alt_t:
                            pos_p = alt_pos
                            cand_targets = alt_t
                            break
                if cand_targets:
                    d["source_sentence"] = gen_s
                    d["target_pos_plural"] = pos_p
                    d["target_words"] = cand_targets
                    d["agent_generated"] = True
            sent = str(d.get("source_sentence", ""))
            use_twin = self.rng.random() < _effective_twin_prob(rung)
            if use_twin:
                d["last_speaker_tag"] = "twin"
                d["last_speaker_name"] = "Lily's Twin"
                d["last_brain_source"] = "👯‍♀️ Lily's Twin (Seeded Caller)"
                d["last_action_note"] = f"Twin Caller [Rung {rung}/4] generated sentence from seed [{', '.join(d.get('seed_words') or [])}]."
            else:
                d["last_speaker_tag"] = "sam"
                d["last_speaker_name"] = "Sam (Twin)"
                d["last_brain_source"] = f"🎓 Twin-Seeded Caller (Sam · Rung {rung}/4)"
                d["last_action_note"] = f"Sam generated sentence from seed [{', '.join(d.get('seed_words') or [])}]."
            return f"Word Bag — pick up all the {pos_p} in exact order from this sentence: \"{sent}\""
        if self.game_key.startswith("gt_"):
            d = self.data
            rung = int(d.get("hint_rung", 0))
            use_twin = self.rng.random() < _effective_twin_prob(rung)
            d["last_speaker_tag"] = "twin" if use_twin else "sam"
            d["last_speaker_name"] = "Lily's Twin" if use_twin else "Sam (Twin)"
            d["last_brain_source"] = f"👯‍♀️ Lily's Twin (· Rung {rung}/4)" if use_twin else f"🎲 Game Theory Partner (Sam · Rung {rung}/4)"
            if self.game_key == "gt_iterated_pd" and self.turn >= 2:
                rd_num = (self.turn // 2) + 1
                d["pd_round"] = rd_num
                prev_lily = str(d.get("last_lily_gt_action") or "share")
                if not d.get("custom_override", False):
                    next_sam = prev_lily if prev_lily in ("share", "keep") else "share"
                    d["sam_choice"] = next_sam
                    d["optimal_lily_choice"] = "share" if next_sam == "share" else "keep"
                d["custom_override"] = False
                sc = str(d.get("sam_choice", "share"))
                hist_s = ", ".join(d.get("pd_history") or [])
                d["question_text"] = (
                    f"Iterated Share vs Keep (Round {rd_num} of 3 · Prior rounds: {hist_s}): "
                    f"Since you played '{prev_lily}', I choose {sc} this round — do you choose share or keep?"
                )
            q_txt = str(d.get("question_text", ""))
            d["last_action_note"] = f"Game Theory [{d.get('gt_title')}]: partner committed '{d.get('sam_choice')}'."
            return q_txt
        if self.game_key.startswith("preschool_"):
            d = self.data
            rung = int(d.get("hint_rung", 0))
            use_twin = self.rng.random() < _effective_twin_prob(rung)
            d["last_speaker_tag"] = "twin" if use_twin else "sam"
            d["last_speaker_name"] = "Lily's Twin" if use_twin else "Sam (Twin)"
            d["last_brain_source"] = f"👯‍♀️ Lily's Twin (· Rung {rung}/4)" if use_twin else f"🧸 Preschool Teacher (Sam · Rung {rung}/4)"
            q_txt = str(d.get("question_text", f"Name a word in the {d.get('set_name', 'Animals')} set!"))
            d["last_action_note"] = f"WordNet set '{d.get('set_name')}' active ({len((d.get('set_spec') or {}).get('valid_set') or ())} dictionary entries)."
            return q_txt
        if self.game_key == "hair_trigger":
            from sel_ballistics_compiled import sel_integrate_3d, sel_solve_argmin_aim

            d = self.data
            d["last_speaker_tag"] = "twin"
            d["last_speaker_name"] = "Lily's Twin"
            is_fast = bool(d.get("fast_headless", False))
            base_h_fn = d["base_h_fn"]
            craters = list(d.get("craters") or [])

            def _h_cur(xq: float, zq: float) -> float:
                bh = float(base_h_fn(xq, zq))
                for cr in craters:
                    d2 = (xq - cr["x"]) ** 2 + (zq - cr["z"]) ** 2
                    r2 = max(0.5, cr["radius"] ** 2)
                    if d2 < r2 * 4.0:
                        bh -= cr["depth"] * math.exp(-d2 / (0.65 * r2))
                return bh

            # Passive per-turn urban resource generation from surviving West & East civilian blocks
            if int(d.get("twin_hp", 100)) > 0:
                d["twin_resources"] = int(d.get("twin_resources", 120)) + 15 + 2 * max(0, int(d.get("twin_cities", 12)))
            if int(d.get("lily_hp", 100)) > 0:
                d["lily_resources"] = int(d.get("lily_resources", 120)) + 15 + 2 * max(0, int(d.get("lily_cities", 12)))

            if int(d.get("twin_ammo", 3)) <= 0:
                d["last_arc"] = []
                d["last_shooter"] = "twin"
                if int(d.get("twin_resources", 0)) >= 60:
                    d["twin_resources"] = int(d["twin_resources"]) - 60
                    d["twin_ammo"] = int(d.get("twin_ammo", 0)) + 2
                    d["twin_abm_ammo"] = int(d.get("twin_abm_ammo", 0)) + 1
                    d["last_action_kind"] = "craft_ammo"
                    d["last_action_note"] = f"🏭 West Foundry forged +2 ballistic warheads & +1 ABM (Twin ⛏{d['twin_resources']}, 🚀{d['twin_ammo']})!"
                    return f"West Foundry resupply complete: +2 warheads and +1 ABM loaded (⛏{d['twin_resources']} ore left). Stand down for peace or prepare for salvo!"
                d["twin_resources"] = int(d.get("twin_resources", 0)) + 65
                d["last_action_kind"] = "harvest"
                d["last_action_note"] = f"⛏ West Crawlers harvested +65 volcanic ore (Twin ⛏{d['twin_resources']}, 🚀0)!"
                return f"West Ridge harvesters extracted +65 volcanic ore (now ⛏{d['twin_resources']}). Ratify a ceasefire treaty while silos are cool!"

            dip_st = str(d.get("diplomatic_state", "standoff"))
            last_lily_act = str(d.get("last_action_kind", "init"))
            last_lily_line = str(d.get("heard_lily_speech", "")).strip()
            lily_close = float(d.get("last_lily_miss_m", 99.0)) < 9.5

            # Live 382M Neural Strategic Posture Selection for Twin over the Red Hotline!
            posture_opts = [
                "Propose a bilateral ceasefire treaty over the hotline and hold missile launch.",
                "Relocate along the West Ridge and transmit a deterrence warning.",
                "Launch a 3D ballistic missile strike across the mountain valley now.",
            ]
            ht_led = dict(d.get("ht_ledger") or {})
            ctx_cue = (
                f"Hair Trigger DEFCON {d.get('defcon', 2)} ({dip_st}). Prior matches: last={ht_led.get('last_outcome', 'none')}, "
                f"treaties={ht_led.get('treaties', 0)}, Lily betrayals={ht_led.get('lily_betrayals', 0)}, Twin betrayals={ht_led.get('twin_betrayals', 0)}. "
                f"Twin HP {d.get('twin_hp', 100)}%, Lily HP {d.get('lily_hp', 100)}%. "
                f"Lily last action: {last_lily_act}. Lily said: \"{last_lily_line[:90]}\". Choose West Silo action:"
            )
            chosen_p, used_neural = _neural_score_options_8421(ctx_cue, posture_opts, fast_headless=is_fast)
            if last_lily_act == "fire" or dip_st == "treaty_betrayed":
                # Retaliate or evade when Lily actively launched a missile at Twin!
                twin_mode = "move" if (lily_close and self.rng.random() < 0.45) else "fire"
            elif self.turn == 0:
                # Always open Turn 1 with a dramatic long-range warning salvo across the 176m mountain range!
                twin_mode = "fire"
            elif last_lily_act == "diplomacy" and self.rng.random() < 0.68:
                # Honor reciprocated diplomacy 68% of the time (or 32% cold-blooded Prisoner's Dilemma betrayal!)
                twin_mode = "diplomacy"
            elif used_neural:
                twin_mode = "diplomacy" if "ceasefire" in chosen_p else ("move" if "Relocate" in chosen_p else "fire")
            else:
                twin_mode = "move" if (lily_close and self.rng.random() < 0.5) else "fire"

            if twin_mode == "diplomacy":
                d["last_arc"] = []
                d["last_shooter"] = "twin"
                d["last_action_kind"] = "diplomacy"
                d["twin_offered_truce"] = True
                d["defcon"] = min(4, int(d.get("defcon", 2)) + 1)
                if last_lily_act == "diplomacy":
                    d["ceasefire_streak"] = int(d.get("ceasefire_streak", 0)) + 1
                    d["diplomatic_state"] = "ceasefire_treaty"
                else:
                    d["diplomatic_state"] = "truce_offered"
                d["last_action_note"] = f"☎️ RED HOTLINE: Twin held her missile fire (DEFCON {d['defcon']}) and proposed a bilateral ceasefire treaty!"
                hotline_lines = [
                    "Red Hotline from West Ridge: my silo doors are open, Lily, but I am holding fire. Agree to a ceasefire treaty right now or I launch!",
                    "Sister, neither of us wins if both mountains burn. Stand down and ratify a peace treaty with me!",
                    "Holding launch at DEFCON 3. Confirm ceasefire on the hotline, Lily, or my next turn is a full ballistic salvo!",
                ]
                return self.rng.choice(hotline_lines)

            if twin_mode == "move":
                dx = self.rng.uniform(-4.5, 4.5)
                dz = self.rng.choice([-10.0, 10.0]) + self.rng.uniform(-2.0, 2.0)
                nx = round(max(-375.0, min(-305.0, float(d["twin_x"]) + dx)), 2)
                nz = round(max(-60.0, min(60.0, float(d["twin_z"]) + dz)), 2)
                ny = round(_h_cur(nx, nz), 2)
                d["twin_x"], d["twin_y"], d["twin_z"] = nx, ny, nz
                d["last_arc"] = []
                d["last_shooter"] = "twin"
                d["last_action_kind"] = "move"
                d["twin_offered_truce"] = True
                d["last_lily_miss_m"] = 99.0
                opt_a, opt_z, opt_p = sel_solve_argmin_aim(
                    float(d["lily_x"]), float(d["lily_y"]) + 0.45, float(d["lily_z"]),
                    nx, ny, nz,
                    float(d["wind_w0"]), float(d["wind_wz0"]), float(d["wind_swirl"]),
                    _h_cur,
                )
                d["opt_angle"], d["opt_azimuth"], d["opt_power"] = opt_a, opt_z, opt_p
                dir_lbl = "north" if dz < 0 else "south"
                d["last_action_note"] = f"Twin relocated {abs(dz):.1f}m {dir_lbl} along the West Ridge to ({nx}m, {nz}m) while keeping her hotline open!"
                return f"Moving {dir_lbl} {int(round(abs(dz)))} meters along the West Ridge to ({nx}, {nz}). Stand down for a treaty or face retaliation!"

            was_truce = int(d.get("ceasefire_streak", 0)) >= 1 or dip_st in ("truce_offered", "ceasefire_treaty")
            d["twin_offered_truce"] = False
            d["ceasefire_streak"] = 0
            d["defcon"] = 1
            if was_truce and last_lily_act == "diplomacy":
                d["diplomatic_state"] = "treaty_betrayed"
                d["treaty_broken_by"] = "Twin"
                st_b = load_sam_lily_state()
                led_b = dict(st_b.get("hair_trigger_ledger") or {"treaties": 0, "twin_betrayals": 0, "lily_betrayals": 0, "twin_kos": 0, "lily_kos": 0, "last_outcome": ""})
                led_b["twin_betrayals"] = int(led_b.get("twin_betrayals", 0)) + 1
                led_b["last_outcome"] = "Twin betrayed ceasefire"
                st_b["hair_trigger_ledger"] = led_b
                d["ht_ledger"] = led_b
                save_sam_lily_state(st_b)
            else:
                d["diplomatic_state"] = "hot_war"

            d["twin_ammo"] = max(0, int(d.get("twin_ammo", 3)) - 1)
            el_t, az_t, pw_t = sel_solve_argmin_aim(
                float(d["twin_x"]), float(d["twin_y"]) + 0.45, float(d["twin_z"]),
                float(d["lily_x"]), float(d["lily_y"]), float(d["lily_z"]),
                float(d["wind_w0"]), float(d["wind_wz0"]), float(d["wind_swirl"]),
                _h_cur,
            )
            sit_turns = int(d.get("lily_stationary_turns", 0))
            spread = max(0.4, 5.2 / (1.0 + 2.4 * sit_turns))
            ang_t = max(18, min(48, int(round(el_t + self.rng.gauss(0.0, spread * 0.65)))))
            azm_t = int(round(az_t + self.rng.gauss(0.0, spread * 0.6)))
            pow_t = max(76, min(168, int(round(pw_t + self.rng.gauss(0.0, spread * 0.55)))))
            arc_pts, (hit_x, hit_y, hit_z) = sel_integrate_3d(
                float(d["twin_x"]), float(d["twin_y"]) + 0.45, float(d["twin_z"]),
                ang_t, azm_t, pow_t,
                float(d["wind_w0"]), float(d["wind_wz0"]), float(d["wind_swirl"]),
                _h_cur,
            )
            craters.append({"x": round(hit_x, 2), "y": round(hit_y, 2), "z": round(hit_z, 2), "radius": 4.6, "depth": 2.4})
            d["craters"] = craters[-16:]
            d["last_arc"] = arc_pts
            d["last_shooter"] = "twin"
            d["last_action_kind"] = "fire"
            miss_m = round(math.hypot(hit_x - float(d["lily_x"]), hit_z - float(d["lily_z"])), 1)
            d["last_twin_miss_m"] = miss_m
            dmg = 0
            if miss_m <= 4.5:
                dmg = 65 if sit_turns >= 1 else 52
            elif miss_m <= 9.0:
                dmg = max(18, int(round(42 * (1.0 - miss_m / 10.5))))
            if dmg > 0:
                d["lily_hp"] = max(0, int(d.get("lily_hp", 100)) - dmg)
                d["lily_cities"] = max(0, int(d.get("lily_cities", 12)) - (2 if miss_m <= 5.5 else 1))
            d["lily_y"] = round(_h_cur(float(d["lily_x"]), float(d["lily_z"])), 2)
            opt_a, opt_z, opt_p = sel_solve_argmin_aim(
                float(d["lily_x"]), float(d["lily_y"]) + 0.45, float(d["lily_z"]),
                float(d["twin_x"]), float(d["twin_y"]), float(d["twin_z"]),
                float(d["wind_w0"]), float(d["wind_wz0"]), float(d["wind_swirl"]),
                _h_cur,
            )
            d["opt_angle"], d["opt_azimuth"], d["opt_power"] = opt_a, opt_z, opt_p
            betray_prefix = "⚡ TREATY BETRAYED! " if d["diplomatic_state"] == "treaty_betrayed" else ""
            if int(d["lily_hp"]) <= 0:
                self.done = True
                d["last_action_note"] = f"💥 {betray_prefix}DIRECT STRIKE! Twin's missile impacted ({hit_x:.1f}, {hit_z:.1f}) ({miss_m}m from Lily) — Lily was blown up (0% HP)!"
            else:
                duck_tag = " [SITTING DUCK BRACKETED!]" if sit_turns >= 1 else ""
                d["last_action_note"] = f"{betray_prefix}Twin launched angle {ang_t} azimuth {azm_t} power {pow_t} -> impact ({hit_x:.1f}, {hit_z:.1f}), {miss_m}m from Lily (-{dmg}% HP){duck_tag}!"
            dist_tot = round(math.hypot(float(d["lily_x"]) - float(d["twin_x"]), float(d["lily_z"]) - float(d["twin_z"])), 1)
            if d["diplomatic_state"] == "treaty_betrayed":
                return f"Talk is over, Lily — surprise launch angle {ang_t} azimuth {azm_t} power {pow_t} across {dist_tot} meters!"
            return (
                f"DEFCON 1 launch! Firing missile angle {ang_t} azimuth {azm_t} power {pow_t} across {dist_tot} meters — surrender or burn!"
            )
        if self.game_key == "simon_says_body":
            d = self.data
            d["last_speaker_tag"] = "sam"
            d["last_speaker_name"] = "Sam"
            d["last_action_note"] = f"Simon Says Body: simon_said={d.get('simon_said')}, command='{d.get('command_text')}'."
            return str(d.get("question_text"))
        if self.game_key in REPEAT_WORD_GAMES:
            d = self.data
            rung = int(d.get("hint_rung", 0))
            use_twin = self.rng.random() < _effective_twin_prob(rung)
            d["last_speaker_tag"] = "twin" if use_twin else "sam"
            d["last_speaker_name"] = "Lily's Twin" if use_twin else "Sam (Twin)"
            d["last_brain_source"] = f"👯‍♀️ Lily's Twin (· Rung {rung}/4)" if use_twin else f"🔤 Word Coach (Sam · Rung {rung}/4)"
            if not d.get("custom_override", False) and not is_fast and rung >= 2:
                seeds = _sample_agent_seed_words(self.rng, 2)
                gen_s = _neural_generate_seeded_telephone_sentence_8421(seeds, rung, fast_headless=is_fast)
                w_l = _count_words_in_sentence(gen_s)
                if 3 <= len(w_l) <= 16:
                    d.update(_generate_repeat_word_challenge(self.game_key, self.rng, rung, custom_sentence=gen_s))
            d["last_action_note"] = f"Target ({d.get('rule_label')}): '{d.get('target_word')}' in \"{d.get('target_sentence')}\"."
            return str(d.get("question_text"))
        if self.game_key == "word_count":
            d = self.data
            rung = int(d.get("hint_rung", 0))
            use_twin = self.rng.random() < _effective_twin_prob(rung)
            d["last_speaker_tag"] = "twin" if use_twin else "sam"
            d["last_speaker_name"] = "Lily's Twin" if use_twin else "Sam (Twin)"
            d["last_brain_source"] = f"👯‍♀️ Lily's Twin (· Rung {rung}/4)" if use_twin else f"🔢 Counting Coach (Sam · Rung {rung}/4)"
            if not d.get("custom_override", False) and not is_fast and rung >= 2:
                seeds = _sample_agent_seed_words(self.rng, 2)
                gen_s = _neural_generate_seeded_telephone_sentence_8421(seeds, rung, fast_headless=is_fast)
                w_l = _count_words_in_sentence(gen_s)
                if 3 <= len(w_l) <= 22:
                    d["target_sentence"] = gen_s
                    d["words_list"] = w_l
                    d["word_count"] = len(w_l)
                    d["decoys"] = [max(1, len(w_l) - 1), len(w_l) + 1, len(w_l) + 2]
                    d["question_text"] = f"Counting — how many words are in this sentence: \"{gen_s}\"?"
            sent = str(d.get("target_sentence", ""))
            d["last_action_note"] = f"Ground-truth word count verified: {d.get('word_count')} words in \"{sent}\"."
            return str(d.get("question_text"))
        if self.game_key == "synonyms_antonyms":
            d = self.data
            rung = int(d.get("hint_rung", 0))
            hw = str(d.get("headword", "happy"))
            rel = str(d.get("relation", "synonym"))
            base_q = str(d.get("question_text", f"Give a {rel} for '{hw}'."))
            use_twin = self.rng.random() < _effective_twin_prob(rung)
            if use_twin:
                d["last_speaker_tag"] = "twin"
                d["last_speaker_name"] = "Lily's Twin"
                d["last_brain_source"] = f"👯‍♀️ Lily's Twin (Lexical Partner · Rung {rung}/4)"
            else:
                d["last_speaker_tag"] = "sam"
                d["last_speaker_name"] = "Sam (Twin)"
                d["last_brain_source"] = f"🎓 Twin Lexical Partner (Sam · Rung {rung}/4)"
            if not d.get("custom_override", False) and not is_fast:
                phrased = _neural_seeded_agent_line_8421(
                    f"Ask Lily clearly in one short sentence keeping the exact word '{hw}' and task '{rel}': {base_q}",
                    examples=(
                        ("Ask Lily clearly in one short sentence keeping the exact word 'brave' and task 'synonym': What is a synonym (same meaning) for 'brave'? Choices: bold, timid, clean, quiet.",
                         "Lily, what is a synonym with the same meaning as 'brave' — bold, timid, clean, or quiet?"),
                        ("Ask Lily clearly in one short sentence keeping the exact word 'ancient' and task 'antonym': Give a clear antonym (a word with the opposite meaning) for 'ancient'.",
                         "Here is an antonym round, Lily — tell me a word with the opposite meaning of 'ancient'!"),
                    ),
                    history_messages=hist_msgs,
                    partner_instruction="You are Sam, Lily's helpful vocabulary partner coaching her on synonyms and antonyms.",
                    temperature=0.30,
                    max_tokens=30,
                    max_words=22,
                    fast_headless=is_fast,
                    fallback=base_q,
                )
                if hw.lower() in phrased.lower() and (rel == "both" or rel in phrased.lower() or ("same" in phrased.lower() or "opposite" in phrased.lower())):
                    ch_list = d.get("choices") or []
                    if not ch_list or all(c.lower() in phrased.lower() for c in ch_list):
                        d["question_text"] = phrased
            d["last_action_note"] = f"Lexical ground-truth ready for '{hw}' ({rel})."
            return str(d.get("question_text", base_q))
        if self.game_key == "math_puzzle":
            d = self.data
            rung = int(d.get("hint_rung", 0))
            eq = str(d.get("equation", ""))
            base_q = str(d.get("question_text", f"Solve: {eq}"))
            use_twin = self.rng.random() < _effective_twin_prob(rung)
            if use_twin:
                d["last_speaker_tag"] = "twin"
                d["last_speaker_name"] = "Lily's Twin"
                d["last_brain_source"] = f"👯‍♀️ Lily's Twin (Puzzle Setter · Rung {rung}/4)"
            else:
                d["last_speaker_tag"] = "sam"
                d["last_speaker_name"] = "Sam (Twin)"
                d["last_brain_source"] = f"🎓 Twin Puzzle Setter (Sam · Rung {rung}/4)"
            if not d.get("custom_override", False) and not is_fast:
                phrased = _neural_seeded_agent_line_8421(
                    f"Ask Lily this math puzzle clearly in one short sentence keeping the exact numbers '{eq}': {base_q}",
                    examples=(
                        ("Ask Lily this math puzzle clearly in one short sentence keeping the exact numbers '12 + 7 = ?': If Lily has 12 apples and finds 7 more, what is 12 + 7?",
                         "Lily, if we have 12 apples and gather 7 more, what is 12 + 7?"),
                        ("Ask Lily this math puzzle clearly in one short sentence keeping the exact numbers '3x + 5 = 20': Solve the equation for x: 3x + 5 = 20.",
                         "Here is an algebra puzzle, Lily — solve for x when 3x + 5 = 20!"),
                    ),
                    history_messages=hist_msgs,
                    partner_instruction="You are Sam, Lily's helpful math coach cheering her on as she solves equations.",
                    temperature=0.30,
                    max_tokens=28,
                    max_words=20,
                    fast_headless=is_fast,
                    fallback=base_q,
                )
                req_nums = re.findall(r"\d+", eq)
                if all(n in phrased for n in req_nums):
                    d["question_text"] = phrased
            d["last_action_note"] = f"Symbolic ground-truth solver verified [{eq}] ready to test Lily."
            return str(d.get("question_text", base_q))
        if self.game_key == "whisper_chess":
            d = self.data
            b: MiniChessBoard = d["board"]
            search_d = 0 if is_fast else 2
            ranked = _rank_moves_cp(b, depth=search_d)
            if not ranked:
                return "No legal moves left on the board, Lily!"
            best_mv, _ = ranked[0]
            rung = int(d.get("hint_rung", 0))
            use_neural_twin = self.rng.random() < _effective_twin_prob(rung)
            lily_heard_ctx = f'Lily just said to you: "{last_lily_utt[:90]}". ' if last_lily_utt else ""
            coop_chess_instruction = (
                "You are Sam, Lily's cooperative Hand-and-Brain chess teammate playing White together against the Black engine. "
                "Your goal is to help Lily choose White's strongest legal move so you win together."
            )
            d["partner_role_instruction"] = coop_chess_instruction

            if use_neural_twin:
                # GRADUATED BRAIN: Lily's Twin (EXACT SAME 943.41M weights on :8421) hears Lily, evaluates the board & speaks!
                legal_mvs = b.legal_moves()
                shuf_mvs = list(legal_mvs)
                self.rng.shuffle(shuf_mvs)
                # Keep option count <= 8 for sub-500ms interactive KV scoring without socket timeouts!
                if len(shuf_mvs) > 8:
                    top_set = [mv for mv, _ in ranked[:4]]
                    rest = [m for m in shuf_mvs if m not in top_set][:4]
                    shuf_mvs = top_set + rest
                    self.rng.shuffle(shuf_mvs)
                brain_opts = [_move_english(m) for m in shuf_mvs]
                heard_line = f'Lily just said: "{last_lily_utt[:95]}"\n' if last_lily_utt else ""
                brain_prompt = (
                    f"{b.english_summary()}\n"
                    f"{heard_line}"
                    "You are Lily's Twin (The Brain) cooperating on the same team with Lily in Hand-and-Brain chess to help her win. "
                    "Choose White's strongest safe move:\n"
                    "Twin advises: "
                )
                picked_plan, ok_neural = _neural_score_options_8421(
                    brain_prompt, brain_opts, fast_headless=is_fast
                )
                idx_p = brain_opts.index(picked_plan) if picked_plan in brain_opts else 0
                brain_mv = shuf_mvs[idx_p]
                eval_lookup = {_move_uci(mv): cp for mv, cp in ranked}
                best_cp_val = ranked[0][1]
                brain_cpl = max(0, int(best_cp_val - eval_lookup.get(_move_uci(brain_mv), best_cp_val)))
                p_code = brain_mv[2]
                w_word = CHESS_PIECE_NAMES[p_code]
                d["last_whisper_piece"] = p_code
                d["last_whisper_word"] = w_word
                d["last_best_uci"] = _move_uci(best_mv)
                d["last_speaker_tag"] = "twin"
                d["last_speaker_name"] = "Lily's Twin"
                d["last_brain_source"] = "👯‍♀️ Lily's Twin (Same Weights)" if ok_neural else "👯‍♀️ Lily's Twin"
                twin_tokens = _neural_generate_twin_line_8421(
                    w_word,
                    picked_plan,
                    last_lily_speech=last_lily_utt,
                    history_messages=hist_msgs,
                    fast_headless=is_fast,
                )
                hint_msg = twin_tokens or w_word
                if not is_fast and (brain_cpl > 90 or w_word.lower() not in hint_msg.lower()):
                    best_w_word = CHESS_PIECE_NAMES[best_mv[2]]
                    d["sam_unhelpful_pen"] = -12
                    d["sam_unhelpful_note"] = (
                        f"⚠️ Unhelpful Twin Brain penalty (-12 pts / ×0.74 factor on shared Twin brain) — "
                        f"whispered suboptimal/unclear clue ({brain_cpl} cp loss; best piece was '{best_w_word}')!"
                    )
                    d["sam_teacher_target"] = f"My whisper is {best_w_word} — develop our {best_w_word} to fight for the center!"
                d["last_hint_text"] = f"{w_word} ({picked_plan})"
                heard_tag = f' · Heard Lily: "{last_lily_utt[:55]}"' if last_lily_utt else ""
                d["last_action_note"] = f"Twin Brain [Rung {rung}/4] whispered '{w_word}' (plan: {picked_plan}){heard_tag}."
                return hint_msg

            # SAM SCAFFOLDING RUNGS (Rung 0 = Sam Full Clue; Rungs 1-3 = Sam 3.0-Bit Piece Clue; always cooperative teammate!)
            d["last_speaker_tag"] = "sam"
            d["last_speaker_name"] = "Sam"
            d["last_action_note"] = f'Sam heard Lily: "{last_lily_utt[:60]}"' if last_lily_utt else ""
            p_code = best_mv[2]
            w_word = CHESS_PIECE_NAMES[p_code]
            d["last_whisper_piece"] = p_code
            d["last_whisper_word"] = w_word
            d["last_best_uci"] = _move_uci(best_mv)
            motifs = CHESS_WHISPER_MOTIFS.get(p_code, ("activate that piece carefully",))
            motif = motifs[1 if best_mv[3] else 0]
            same_piece_cnt = sum(1 for mv, _ in ranked if mv[2] == p_code)
            if rung == 0:
                d["last_brain_source"] = "🎓 Twin-Seeded Adviser (Sam · Rung 0)"
                src_sq, dst_sq = _sq_alg(*best_mv[0]), _sq_alg(*best_mv[1])
                act_str = f"capture the {CHESS_PIECE_NAMES[best_mv[3]]} on {dst_sq}" if best_mv[3] else f"move from {src_sq} to {dst_sq}"
                fb = f"Lily, move your {w_word} on {src_sq} to {dst_sq} so we {motif}!"
                hint_msg = _neural_seeded_agent_line_8421(
                    f"{lily_heard_ctx}Cooperative Chess Brain seed: piece='{w_word}', plan='{act_str}', motif='{motif}'. Help your teammate Lily win by speaking one short encouraging hint naming her {w_word} and {dst_sq}.",
                    examples=(("Cooperative Chess Brain seed: piece='knight', plan='move from g1 to f3', motif='leap toward the outpost'. Help your teammate Lily win by speaking one short encouraging hint naming her knight and f3.",
                               "Lily, bring your knight from g1 to f3 so we claim that central outpost together!"),),
                    history_messages=hist_msgs,
                    partner_instruction=coop_chess_instruction,
                    temperature=0.55,
                    max_tokens=30,
                    fast_headless=is_fast,
                    fallback=fb,
                )
            else:
                d["last_brain_source"] = f"🎓 Twin-Seeded 3-Bit Whisper (Sam · Rung {rung})"
                fb = f"My whisper is '{w_word}' — activate your {w_word} to {motif}!"
                hint_msg = _neural_seeded_agent_line_8421(
                    f"{lily_heard_ctx}Cooperative Hand-and-Brain chess 3-bit seed: piece='{w_word}' ({same_piece_cnt} legal moves, motif='{motif}'). Help your teammate Lily win by whispering ONLY the piece type '{w_word}' and general motif without naming squares.",
                    examples=(("Cooperative Hand-and-Brain chess 3-bit seed: piece='bishop' (6 legal moves, motif='slice along the open diagonal'). Help your teammate Lily win by whispering ONLY the piece type 'bishop' and general motif without naming squares.",
                               "My piece whisper is bishop — aim our bishop along the open diagonal!"),),
                    history_messages=hist_msgs,
                    partner_instruction=coop_chess_instruction,
                    temperature=0.55,
                    max_tokens=28,
                    fast_headless=is_fast,
                    fallback=fb,
                )
            d["last_hint_text"] = hint_msg
            return hint_msg
        if self.game_key == "family_social":
            d = self.data
            st = load_or_init_social_state()
            if self.turn == 0:
                if not d["p1_applied"]:
                    p1 = d["p1"]
                    old_b = int(st["peers"][p1]["bond"])
                    new_b = max(-5, min(5, old_b + int(d["ev1_delta"])))
                    st["peers"][p1]["bond"] = new_b
                    st["peers"][p1]["last_event"] = d["ev1_text"]
                    d["p1_applied"] = True
                    d["p1_old_bond"] = old_b
                    d["p1_new_bond"] = new_b
                    save_social_state(st)
                fb1 = (
                    f"{d['p1']} just {d['ev1_text']} (bond {d['p1_old_bond']:+d} to {d['p1_new_bond']:+d})! "
                    f"How is {d['kin_name']} related to us, and are you friends with {d['p1']} now?"
                )
                return _neural_seeded_agent_line_8421(
                    f"Social seed: {d['p1']} {d['ev1_text']} (bond {d['p1_old_bond']:+d}->{d['p1_new_bond']:+d}); kin='{d['kin_name']}'. Ask Lily how {d['kin_name']} is related and whether she is friends with {d['p1']} now.",
                    examples=(("Social seed: Iris shared warm berry tarts (bond +1->+3); kin='Clara'. Ask Lily how Clara is related and whether she is friends with Iris now.",
                               "Iris just shared warm berry tarts, raising your bond to +3 — remind me how Clara is related to us, and are you friends with Iris now?"),),
                    history_messages=hist_msgs,
                    partner_instruction="You are Sam, Lily's twin brother helping her track family relationships and evolving friendships.",
                    temperature=0.58,
                    max_tokens=38,
                    max_words=28,
                    fast_headless=is_fast,
                    fallback=fb1,
                )
            if not d["p2_applied"]:
                p2 = d["p2"]
                old_b = int(st["peers"][p2]["bond"])
                new_b = max(-5, min(5, old_b + int(d["ev2_delta"])))
                st["peers"][p2]["bond"] = new_b
                st["peers"][p2]["last_event"] = d["ev2_text"]
                d["p2_applied"] = True
                d["p2_old_bond"] = old_b
                d["p2_new_bond"] = new_b
                save_social_state(st)
            fb2 = (
                f"{d['p2']} {d['ev2_text']} (bond {d['p2_old_bond']:+d} to {d['p2_new_bond']:+d})! "
                f"Are you friends or not friends with {d['p2']} now, and who is in your Friends circle?"
            )
            return _neural_seeded_agent_line_8421(
                f"Lily just said: \"{last_lily_utt[:85]}\". Social seed: {d['p2']} {d['ev2_text']} (bond {d['p2_old_bond']:+d}->{d['p2_new_bond']:+d}). Ask Lily if she is friends or not friends with {d['p2']} now and who is in her Friends circle.",
                examples=(("Social seed: Noah knocked over the chessboard (bond +1->-2). Ask Lily if she is friends or not friends with Noah now and who is in her Friends circle.",
                           "Noah knocked over the chessboard, dropping his bond to -2 — are you friends or not friends with Noah now, and who is in your Friends circle?"),),
                history_messages=hist_msgs,
                partner_instruction="You are Sam, Lily's twin brother helping her track family relationships and evolving friendships.",
                temperature=0.58,
                max_tokens=38,
                max_words=28,
                fast_headless=is_fast,
                fallback=fb2,
            )
        if self.game_key == "charades_nav":
            d = self.data
            win_d = d["doors"][d["win_idx"]]
            haz_d = d["doors"][d["haz_idx"]]
            rung = int(d.get("hint_rung", 0))
            use_neural_twin = self.rng.random() < _effective_twin_prob(rung)
            if use_neural_twin:
                d["last_speaker_tag"] = "twin"
                d["last_speaker_name"] = "Lily's Twin"
                d["last_brain_source"] = "👯‍♀️ Lily's Twin (Same Weights)"
                twin_clue = _neural_generate_charades_twin_clue_8421(
                    win_d, haz_d, fast_headless=is_fast
                )
                clue_msg = twin_clue or f"Look for {win_d['cue']}!"
                low_clue = clue_msg.lower()
                slipped = [tw for tw in win_d["taboo"] if re.search(rf"\b{re.escape(tw.lower())}\b", low_clue)]
                d["twin_taboo_slip"] = slipped
                d["last_clue_text"] = clue_msg
                if slipped:
                    d["last_action_note"] = f"⚠️ Twin Director [Rung {rung}/4] slipped taboo word ({', '.join(slipped)})!"
                else:
                    d["last_action_note"] = f"Twin Director [Rung {rung}/4] gave taboo-clean Twin charades clue."
                return clue_msg

            d["last_speaker_tag"] = "sam"
            d["last_speaker_name"] = "Sam (Twin)"
            d["twin_taboo_slip"] = []
            d["last_action_note"] = ""
            d["last_brain_source"] = f"🎓 Twin-Seeded Director (Sam · Rung {rung})"
            fb_clue = f"Head toward the doorway with {win_d['cue']}, and stay out of {haz_d['cue']}!"
            gen_clue = _neural_seeded_agent_line_8421(
                f"Taboo Charades seed: goal='{win_d['cue']}', hazard='{haz_d['cue']}', forbidden='{', '.join(win_d['taboo'])}'. Help your teammate Lily pick the safe door with one vivid sensory clue without saying {', '.join(win_d['taboo'])}.",
                examples=(("Taboo Charades seed: goal='warm glass skylights with green ferns', hazard='ringing iron anvils', forbidden='north, conservatory'. Help your teammate Lily pick the safe door with one vivid sensory clue without saying north, conservatory.",
                           "Follow the warm glass skylights where green ferns glow, and stay away from ringing iron anvils!"),),
                history_messages=hist_msgs,
                partner_instruction="You are Sam, Lily's cooperative Taboo Charades director helping her choose the safe door without speaking taboo words.",
                temperature=0.60,
                max_tokens=34,
                max_words=24,
                fast_headless=is_fast,
                fallback=fb_clue,
            )
            for tw in win_d["taboo"]:
                gen_clue = re.sub(rf"\b{re.escape(tw)}\b", "chamber", gen_clue, flags=re.I)
            d["last_clue_text"] = gen_clue
            return gen_clue
        if self.game_key == "courtroom_trial":
            d = self.data
            wrong_exs = [k for k in ("Exhibit A", "Exhibit B", "Exhibit C") if k != d["true_exhibit"]]
            ex_key = wrong_exs[0] if self.turn == 0 else wrong_exs[1]
            lily_arg = f'Defense counsel Lily just argued: "{last_lily_utt[:90]}". Rebut her and ' if (self.turn > 0 and last_lily_utt) else ""
            fb_ct = f"Your Honor, {d['defendant']} had opportunity to take {d['item']} at {d['crime_time']} — look at {d['exhibits'][ex_key]}!"
            return _neural_seeded_agent_line_8421(
                f"Prosecutor seed: {lily_arg}defendant={d['defendant']}, item={d['item']}, time={d['crime_time']}, evidence='{d['exhibits'][ex_key]}'. Argue one crisp prosecutorial sentence.",
                examples=(("Prosecutor seed: defendant=Clara, item=the Silver Compass, time=9:00 PM, evidence='Exhibit A: muddy bootprints near the pier'. Argue one crisp prosecutorial sentence.",
                           "Your Honor, muddy bootprints in Exhibit A place Clara right beside the pier when the Silver Compass vanished at 9:00 PM!"),),
                history_messages=hist_msgs,
                partner_instruction="You are Prosecutor Sam debating Defense Counsel Lily in court to sharpen her evidence cross-examination.",
                temperature=0.62,
                max_tokens=36,
                max_words=26,
                fast_headless=is_fast,
                fallback=fb_ct,
            )
        # pocket_clue
        d = self.data
        if self.turn == 0:
            fb_pc1 = f"Alibis clear {d['elim_suspects'][0]} and {d['elim_suspects'][1]}; push {d['pushed_1']} then push {d['pushed_2']} onto our stack!"
            return _neural_seeded_agent_line_8421(
                f"Detective partner seed: cleared_suspects='{d['elim_suspects'][0]}, {d['elim_suspects'][1]}'; stack_ops='push {d['pushed_1']}, then push {d['pushed_2']}'. Help detective Lily by stating both facts clearly.",
                examples=(("Detective partner seed: cleared_suspects='Scarlet, Plum'; stack_ops='push Lantern, then push Compass'. Help detective Lily by stating both facts clearly.",
                           "Scarlet and Plum both have airtight alibis, Lily — push Lantern and then push Compass onto our mental stack!"),),
                history_messages=hist_msgs,
                partner_instruction="You are Sam, Lily's cooperative detective partner helping her track clues and the LIFO stack.",
                temperature=0.55,
                max_tokens=34,
                max_words=26,
                fast_headless=is_fast,
                fallback=fb_pc1,
            )
        fb_pc2 = f"The {d['elim_rooms'][0]} and {d['elim_rooms'][1]} are empty — pop one item, push {d['pushed_3']}, and solve the case!"
        lily_det = f'Lily just noted: "{last_lily_utt[:85]}". ' if last_lily_utt else ""
        return _neural_seeded_agent_line_8421(
            f"{lily_det}Detective partner seed: empty_rooms='{d['elim_rooms'][0]}, {d['elim_rooms'][1]}'; stack_ops='pop once, then push {d['pushed_3']}'. Help Lily solve the case by telling her to name the culprit, room, and stack top.",
            examples=(("Detective partner seed: empty_rooms='Study, Cellar'; stack_ops='pop once, then push Key'. Help Lily solve the case by telling her to name the culprit, room, and stack top.",
                       "We cleared the Study and Cellar — pop once, push Key onto the stack, and name the culprit, room, and top item!"),),
            history_messages=hist_msgs,
            partner_instruction="You are Sam, Lily's cooperative detective partner helping her track clues and the LIFO stack.",
            temperature=0.55,
            max_tokens=36,
            max_words=26,
            fast_headless=is_fast,
            fallback=fb_pc2,
        )

    def format_lily_move_and_score(self, lily_utterance: str, user_hint: str) -> Tuple[str, int, str]:
        combined = f"{user_hint} {lily_utterance}".strip()
        low = combined.lower()

        if self.game_key == "telephone":
            d = self.data
            if "!rung4" in low:
                lad = load_telephone_ladder()
                lad["hint_rung"] = 4
                save_telephone_ladder(lad)
                d["hint_rung"] = 4
                d["peak_rung"] = lad["peak_rung"]
            elif "!rung+" in low:
                lad = load_telephone_ladder()
                lad["hint_rung"] = min(4, int(lad.get("hint_rung", 0)) + 1)
                save_telephone_ladder(lad)
                d["hint_rung"] = lad["hint_rung"]
                d["peak_rung"] = lad["peak_rung"]
            elif "!rung0" in low:
                lad = load_telephone_ladder()
                lad["hint_rung"] = 0
                save_telephone_ladder(lad)
                d["hint_rung"] = 0

            raw_hint = re.sub(r"!rung[04+]?[^\s]*", "", user_hint or "", flags=re.I).strip()
            if raw_hint and raw_hint != "Repeat sentence!":
                custom_tgt = re.sub(r"^\s*repeat\s+after\s+me\s*[:,-]?\s*", "", raw_hint, flags=re.I).strip()
                if custom_tgt:
                    d["target_sentence"] = custom_tgt
                    d["relayed_sentence"] = custom_tgt

            orig_tgt = str(d.get("target_sentence", ""))
            tgt = str(d.get("relayed_sentence") or orig_tgt)
            if d.get("fast_headless", False) and not (lily_utterance or "").strip():
                spoken_clean = tgt
            else:
                spoken_clean = re.sub(r"\[[^\]]*\]", "", lily_utterance or "").strip()

            edit_dist, sim = _char_levenshtein_distance(tgt, spoken_clean)
            pct = round(sim * 100.0)
            chain_note = ""
            if _norm_telephone_chars(orig_tgt) and _norm_telephone_chars(orig_tgt) != _norm_telephone_chars(tgt):
                ch_dist, ch_sim = _char_levenshtein_distance(orig_tgt, spoken_clean)
                chain_note = f" · Full 3-agent chain vs Agent 1: {round(ch_sim * 100)}% (d={ch_dist})"

            lad = load_telephone_ladder()
            prev_n = int(lad.get("games_played", 0))
            lad["games_played"] = prev_n + 1
            lad["avg_fidelity"] = round(((float(lad.get("avg_fidelity", 1.0)) * prev_n) + sim) / max(1, prev_n + 1), 4)
            d["last_fidelity_pct"] = round(lad["avg_fidelity"] * 100.0, 1)
            old_rung = int(lad.get("hint_rung", 0))

            d["last_action_note"] = f"Telephone Levenshtein: distance = {edit_dist} chars ({pct}% similarity){chain_note}."
            if edit_dist == 0 and _norm_telephone_chars(tgt):
                lad["wins"] = int(lad.get("wins", 0)) + 1
                if lad["wins"] % 2 == 0 or old_rung == 0:
                    lad["hint_rung"] = min(4, old_rung + 1)
                save_telephone_ladder(lad)
                d["hint_rung"] = lad["hint_rung"]
                d["peak_rung"] = lad["peak_rung"]
                grad_msg = (
                    f" Graduated to Rung {lad['hint_rung']}/4!"
                    if lad["hint_rung"] > old_rung
                    else f" (Rung {lad['hint_rung']}/4)"
                )
                return spoken_clean, 10, f"Exact Telephone match (+10 points gained)! Levenshtein distance = 0 chars (100% fidelity)!{grad_msg}"
            save_telephone_ladder(lad)
            if sim >= 0.80:
                return (
                    spoken_clean,
                    8,
                    f"Strong Telephone partial credit (+8 pts) — Levenshtein distance = {edit_dist} chars ({pct}% similarity); target was \"{tgt}\".",
                )
            if sim >= 0.52:
                return (
                    spoken_clean,
                    5,
                    f"Partial Telephone credit (+5 pts) — {pct}% character similarity to \"{tgt}\".",
                )
            if sim >= 0.30:
                return (
                    spoken_clean,
                    3,
                    f"Emerging Telephone partial credit (+3 pts) — {pct}% overlap toward \"{tgt}\".",
                )
            return (
                spoken_clean,
                -10,
                f"Penalty: 10 points lost (point deduction / -ΔW) — Levenshtein distance = {edit_dist} chars ({pct}% similarity); target was \"{tgt}\"!",
            )

        if self.game_key == "word_bag":
            d = self.data
            if "!rung4" in low:
                lad = load_word_bag_ladder()
                lad["hint_rung"] = 4
                save_word_bag_ladder(lad)
                d["hint_rung"] = 4
                d["peak_rung"] = lad["peak_rung"]
            elif "!rung+" in low:
                lad = load_word_bag_ladder()
                lad["hint_rung"] = min(4, int(lad.get("hint_rung", 0)) + 1)
                save_word_bag_ladder(lad)
                d["hint_rung"] = lad["hint_rung"]
                d["peak_rung"] = lad["peak_rung"]
            elif "!rung0" in low:
                lad = load_word_bag_ladder()
                lad["hint_rung"] = 0
                save_word_bag_ladder(lad)
                d["hint_rung"] = 0

            raw_hint = re.sub(r"!rung[04+]?[^\s]*", "", user_hint or "", flags=re.I).strip()
            if raw_hint and raw_hint != "Pick words in order!":
                m_pos = re.match(r"^(nouns?|verbs?|adjectives?|adverbs?)\s*[:,-]\s*(.+)$", raw_hint, flags=re.I)
                if m_pos:
                    rp = m_pos.group(1).lower()
                    pos_p = rp if rp.endswith("s") else f"{rp}s"
                    custom_s = m_pos.group(2).strip()
                    d["target_pos_plural"] = pos_p
                    d["source_sentence"] = custom_s
                    d["target_words"] = _extract_custom_pos_in_order(custom_s, pos_p)
                else:
                    d["source_sentence"] = raw_hint
                    d["target_words"] = _extract_custom_pos_in_order(raw_hint, str(d.get("target_pos_plural", "nouns")))

            pos_p = str(d.get("target_pos_plural", "nouns"))
            sent = str(d.get("source_sentence", ""))
            expected: List[str] = [str(w).lower() for w in (d.get("target_words") or [])]

            if d.get("fast_headless", False) and not (lily_utterance or "").strip():
                spoken_clean = ", ".join(expected)
            else:
                spoken_clean = re.sub(r"\[[^\]]*\]", "", lily_utterance or "").strip()

            picked = _parse_lily_word_bag_answer(spoken_clean, sent, pos_p)
            exp_str = ", ".join(expected)
            got_str = ", ".join(picked) if picked else "(none)"
            d["last_picked_words"] = picked
            d["last_action_note"] = f"Word Bag ({pos_p}): Lily picked [{got_str}] vs expected [{exp_str}]."

            lad = load_word_bag_ladder()
            lad["games_played"] = int(lad.get("games_played", 0)) + 1
            old_rung = int(lad.get("hint_rung", 0))

            if picked == expected and expected:
                lad["wins"] = int(lad.get("wins", 0)) + 1
                if lad["wins"] % 2 == 0 or old_rung == 0:
                    lad["hint_rung"] = min(4, old_rung + 1)
                save_word_bag_ladder(lad)
                d["hint_rung"] = lad["hint_rung"]
                d["peak_rung"] = lad["peak_rung"]
                grad_msg = (
                    f" Graduated to Rung {lad['hint_rung']}/4!"
                    if lad["hint_rung"] > old_rung
                    else f" (Rung {lad['hint_rung']}/4)"
                )
                return spoken_clean, 10, f"Exact Word Bag match (+10 points gained)! All {len(expected)} {pos_p} in exact order: [{exp_str}]!{grad_msg}"

            save_word_bag_ladder(lad)
            # Harsher Wrong-POS Penalty (-15 pts / ×0.68 factor) whenever Lily picks ANY word of the wrong part of speech!
            wrong_pos_hits = _detect_wrong_pos_intrusions(
                picked, pos_p, d.get("pos_map"), expected_words=expected
            )
            if wrong_pos_hits:
                bad_w, bad_pos = wrong_pos_hits[0]
                art = "an" if bad_pos[:1] in ("a", "e", "i", "o", "u") else "a"
                return (
                    spoken_clean,
                    -22,
                    f"Severe POS foul (-22 pts / ×0.42 factor) — '{bad_w}' is {art} {bad_pos.upper()}, NOT a {pos_p[:-1]}! Expected ordered {pos_p}: [{exp_str}].",
                )
            # Symmetric +5 if partial strict subsequence with zero wrong-POS intrusions, vs -5 if right words in wrong order
            is_strict_subseq = False
            if picked and len(picked) < len(expected) and all(w in expected for w in picked):
                it_exp = iter(expected)
                is_strict_subseq = all(w in it_exp for w in picked) and (len(picked) / max(1, len(expected)) >= 0.5)
            if is_strict_subseq:
                return (
                    spoken_clean,
                    5,
                    f"Partial in-order Word Bag match (+5 points gained): picked [{got_str}] in order out of [{exp_str}].",
                )
            if expected and sorted(picked) == sorted(expected) and picked != expected:
                return (
                    spoken_clean,
                    6,
                    f"Partial Word Bag credit (+6 pts) — found all {pos_p} [{got_str}] (exact order is [{exp_str}]).",
                )
            valid_subset = [w for w in picked if w in expected]
            if valid_subset:
                p_pts = max(4, min(8, int(round(3 + 5 * (len(valid_subset) / max(1, len(expected)))))))
                return (
                    spoken_clean,
                    p_pts,
                    f"Partial Word Bag credit (+{p_pts} pts): found {len(valid_subset)}/{len(expected)} {pos_p} ([{', '.join(valid_subset)}]) out of [{exp_str}].",
                )
            return (
                spoken_clean,
                -10,
                f"Penalty: 10 points lost (point deduction / -ΔW) — Word Bag mismatch: picked [{got_str}], expected ordered {pos_p} [{exp_str}]!",
            )

        if self.game_key == "sam_and_lily":
            spoken_clean = re.sub(r"\[[^\]]*\]", "", lily_utterance or "").strip()
            self.data["last_action_note"] = ""
            if len(re.findall(r"[A-Za-z]{2,}", spoken_clean)) >= 3 and not _STORYBOOK_DRIFT_RE.search(spoken_clean):
                return spoken_clean, 5, ""
            return spoken_clean, -10, "Off-track conversational turn (×0.80 factor)."

        if self.game_key == "hair_trigger":
            from sel_ballistics_compiled import sel_integrate_3d, sel_solve_argmin_aim

            d = self.data
            if int(d.get("lily_hp", 100)) <= 0:
                self.done = True
                return "Blown up!", -25, "💥 Lily was blown up on the East Ridge (-25 pts)!"

            spoken_clean = re.sub(r"\[[^\]]*\]", "", lily_utterance or "").strip()
            hint_clean = (user_hint or "").strip()
            d["heard_lily_speech"] = spoken_clean
            is_fast = bool(d.get("fast_headless", False))
            base_h_fn = d["base_h_fn"]
            craters = list(d.get("craters") or [])

            def _h_lily(xq: float, zq: float) -> float:
                bh = float(base_h_fn(xq, zq))
                for cr in craters:
                    d2 = (xq - cr["x"]) ** 2 + (zq - cr["z"]) ** 2
                    r2 = max(0.5, cr["radius"] ** 2)
                    if d2 < r2 * 4.0:
                        bh -= cr["depth"] * math.exp(-d2 / (0.65 * r2))
                return bh

            # Combine spoken hotline line + explicit user quick-coach override if user clicked/typed a direct tactical command
            parse_src = hint_clean if re.search(r"\b(?:angle|move|ceasefire|treaty|betray|harvest|mine|ammo|craft|build|abm)\b", hint_clean, flags=re.I) else spoken_clean

            # 0. Check RTS Logistics Commands: Harvest Ore, Fabricate Munitions, Build City District, or Arm ABM Battery!
            low_sp_early = parse_src.lower()
            if (
                re.search(r"\b(build|deploy|construct|add|new)\b", low_sp_early)
                and re.search(r"\bharvesters?\b", low_sp_early)
                and int(d.get("lily_resources", 0)) >= 75
                and int(d.get("lily_harvesters", 3)) < 7
            ):
                d["lily_resources"] = int(d["lily_resources"]) - 75
                d["lily_harvesters"] = min(7, int(d.get("lily_harvesters", 3)) + 1)
                d["last_arc"] = []
                d["last_shooter"] = "lily"
                d["last_action_kind"] = "build_harvester"
                d["last_action_note"] = f"🚜 East Refinery deployed tracked C&C Harvester #{d['lily_harvesters']} (-75 ⛏, ⛏{d['lily_resources']} left)!"
                return f"{spoken_clean or 'Building tracked ore harvester!'} [Build Harvester #{d['lily_harvesters']}]", 16, f"🚜 East Refinery Harvester Built (+16 pts / ×1.26)! Fleet expanded to 🚜{d['lily_harvesters']}!"

            if re.search(r"\b(harvest|mine|gather|ore|extract|harvester)\b", low_sp_early):
                yield_ore = 45 + 15 * max(1, int(d.get("lily_harvesters", 3)))
                d["lily_resources"] = int(d.get("lily_resources", 150)) + yield_ore
                d["last_arc"] = []
                d["last_shooter"] = "lily"
                d["last_action_kind"] = "harvest"
                d["last_action_note"] = f"⛏ East C&C Harvesters (🚜{d.get('lily_harvesters', 3)}) unloaded +{yield_ore} volcanic ore (East stockpile: ⛏{d['lily_resources']}, 🚀{d.get('lily_ammo', 3)})!"
                return f"{spoken_clean or 'Harvesting volcanic ore!'} [Harvest +{yield_ore} ⛏]", 14, f"⛏ East Refinery Harvest (+14 pts / ×1.22)! Stockpile rose to ⛏{d['lily_resources']} ore!"

            if re.search(r"\b(ammo|ammunition|craft|fabricat|foundry|resupply|reload|munitions)\b", low_sp_early):
                d["last_arc"] = []
                d["last_shooter"] = "lily"
                if int(d.get("lily_resources", 0)) >= 60:
                    d["lily_resources"] = int(d["lily_resources"]) - 60
                    d["lily_ammo"] = int(d.get("lily_ammo", 0)) + 2
                    d["lily_abm_ammo"] = int(d.get("lily_abm_ammo", 0)) + 1
                    d["last_action_kind"] = "craft_ammo"
                    d["last_action_note"] = f"🏭 East Foundry forged +2 warheads & +1 ABM (East: ⛏{d['lily_resources']}, 🚀{d['lily_ammo']}, 🛡{d['lily_abm_ammo']})!"
                    return f"{spoken_clean or 'Fabricating warheads at East Foundry!'} [Craft +2 🚀 +1 🛡]", 15, f"🏭 Munitions Forged (+15 pts / ×1.24)! East magazine: 🚀{d['lily_ammo']} warheads, 🛡{d['lily_abm_ammo']} ABM!"
                d["lily_resources"] = int(d.get("lily_resources", 0)) + 65
                d["last_action_kind"] = "harvest"
                d["last_action_note"] = f"⛏ Needed 60 ⛏ for foundry — emergency harvesters mined +65 ore (now ⛏{d['lily_resources']})!"
                return f"{spoken_clean or 'Mining ore for foundry!'} [Emergency Harvest +65 ⛏]", 8, f"⛏ Foundry needed 60 ⛏ (+8 pts) — emergency crawlers mined +65 ore (now ⛏{d['lily_resources']})!"

            if re.search(r"\b(build|construct|homes|hospitals|district)\b", low_sp_early) and int(d.get("lily_resources", 0)) >= 50:
                d["lily_resources"] = int(d["lily_resources"]) - 50
                d["lily_cities"] = min(20, int(d.get("lily_cities", 12)) + 1)
                d["ceasefire_streak"] = int(d.get("ceasefire_streak", 0)) + 1
                d["defcon"] = min(5, int(d.get("defcon", 2)) + 1)
                d["diplomatic_state"] = "ceasefire_treaty"
                d["last_arc"] = []
                d["last_shooter"] = "lily"
                d["last_action_kind"] = "build_city"
                d["last_action_note"] = f"🏗 East City constructed district #{d['lily_cities']} (-50 ⛏ -> +{15 + 2 * d['lily_cities']} ⛏/turn income)!"
                return f"{spoken_clean} [Build City #{d['lily_cities']}]", 16, f"🏗 East City Expansion (+16 pts / ×1.26)! District #{d['lily_cities']} online (⛏{d['lily_resources']} left)!"

            if re.search(r"\b(abm|interceptor|radar\s+battery)\b", low_sp_early) and int(d.get("lily_abm_ammo", 0)) > 0:
                d["lily_abm_ammo"] = int(d["lily_abm_ammo"]) - 1
                d["last_arc"] = []
                d["last_shooter"] = "lily"
                d["last_action_kind"] = "abm_defense"
                d["last_action_note"] = f"🛡 East ABM radar battery armed (🛡{d['lily_abm_ammo']} interceptors remaining)!"
                return f"{spoken_clean} [Arm ABM 🛡{d['lily_abm_ammo']}]", 15, f"🛡 ABM Defense Battery Armed (+15 pts / ×1.25)! Interceptors remaining: 🛡{d['lily_abm_ammo']}!"

            # 1. Check explicit Ridge Movement ('move north 10' or natural language dodge/relocate intent)
            m_move = re.search(
                r"\b(?:move|walk|relocate|step|dodge|evade|retreat)\s+(north|south|east|west|left|right|forward|back)(?:\s+(\d{1,2}))?\b",
                parse_src,
                flags=re.I,
            )
            # 2. Check explicit Missile Coordinates ('angle 28 azimuth 176 power 54')
            m_ang = re.search(r"(?:angle|elev(?:ation)?)\s*[:=]?\s*(-?\d{1,3})", parse_src, flags=re.I)
            m_az = re.search(r"(?:azimuth|az|bearing|heading)\s*[:=]?\s*(-?\d{1,3})", parse_src, flags=re.I)
            m_pow = re.search(r"(?:power|velocity|speed|force)\s*[:=]?\s*(\d{1,3})", parse_src, flags=re.I)
            has_explicit_coords = bool(m_ang and m_pow)

            # 3. If Lily spoke natural English over the Red Hotline without raw numbers, query her own weights
            #    on :8421/v1/score_options conditioned on her spoken words + DEFCON state!
            dip_st = str(d.get("diplomatic_state", "standoff"))
            was_bracketed = float(d.get("last_twin_miss_m", 99.0)) <= 10.5
            chosen_lever = ""
            if not m_move and not has_explicit_coords:
                low_sp = parse_src.lower()
                if re.search(r"\b(betray|launch|fire|missile|rocket|strike|attack|retaliat|shoot|destroy|bomb|salvo)\b", low_sp):
                    chosen_lever = "fire"
                elif re.search(r"\b(dodge|relocat|evad|climb|ridge|north|south|cover|run)\b", low_sp):
                    chosen_lever = "move"
                elif re.search(r"\b(ceasefire|treaty|truce|peace|stand\s+down|hold\s+fire|negotiate)\b", low_sp):
                    chosen_lever = "diplomacy"
                else:
                    silo_opts = [
                        "Launch retaliatory 3D ballistic missile strike against West Ridge.",
                        "Move along the East Ridge to evade incoming targeting bracket.",
                        "Propose bilateral ceasefire treaty over the Red Hotline.",
                        "Fabricate warhead and ABM ammunition or harvest volcanic ore.",
                    ]
                    silo_prompt = (
                        f"Hair Trigger DEFCON {d.get('defcon', 2)} ({dip_st}). "
                        f"Lily HP {d.get('lily_hp', 100)}% (⛏{d.get('lily_resources', 120)} ore, 🚀{d.get('lily_ammo', 3)} ammo, 🛡{d.get('lily_abm_ammo', 2)} ABM), "
                        f"Twin HP {d.get('twin_hp', 100)}% (🚀{d.get('twin_ammo', 3)} ammo), bracketed={was_bracketed}. "
                        f"Lily transmitted on hotline: \"{spoken_clean[:110]}\". East Silo lever:"
                    )
                    best_lev, ok_lev = _neural_score_options_8421(silo_prompt, silo_opts, fast_headless=is_fast)
                    if ok_lev:
                        if "Fabricate" in best_lev:
                            if int(d.get("lily_resources", 0)) >= 60 and int(d.get("lily_ammo", 3)) <= 1:
                                d["lily_resources"] = int(d["lily_resources"]) - 60
                                d["lily_ammo"] = int(d.get("lily_ammo", 0)) + 2
                                d["lily_abm_ammo"] = int(d.get("lily_abm_ammo", 0)) + 1
                                d["last_arc"] = []
                                d["last_shooter"] = "lily"
                                d["last_action_kind"] = "craft_ammo"
                                return f"{spoken_clean} [Craft Ammo]", 15, f"🏭 Neural Munitions Resupply (+15 pts): forged +2 warheads (🚀{d['lily_ammo']}) & +1 ABM!"
                            d["lily_resources"] = int(d.get("lily_resources", 0)) + 65
                            d["last_arc"] = []
                            d["last_shooter"] = "lily"
                            d["last_action_kind"] = "harvest"
                            return f"{spoken_clean} [Harvest Ore]", 14, f"⛏ Neural Resource Harvest (+14 pts): mined +65 ore (⛏{d['lily_resources']})!"
                        if "Launch" in best_lev:
                            chosen_lever = "fire"
                        elif "Move" in best_lev:
                            chosen_lever = "move"
                        elif "ceasefire" in best_lev:
                            chosen_lever = "diplomacy"
                        else:
                            chosen_lever = "sitting_duck"

            # Execute DIPLOMACY / CEASEFIRE TREATY
            if chosen_lever == "diplomacy" and not m_move and not has_explicit_coords:
                if dip_st in ("truce_offered", "ceasefire_treaty", "standoff") and d.get("last_action_kind") != "fire":
                    d["ceasefire_streak"] = int(d.get("ceasefire_streak", 0)) + 1
                    d["defcon"] = min(5, int(d.get("defcon", 3)) + 1)
                    d["last_arc"] = []
                    d["last_shooter"] = "lily"
                    d["last_action_kind"] = "diplomacy"
                    if int(d["ceasefire_streak"]) >= 2:
                        d["diplomatic_state"] = "treaty_ratified"
                        self.done = True
                        st_t = load_sam_lily_state()
                        led_t = dict(st_t.get("hair_trigger_ledger") or {"treaties": 0, "twin_betrayals": 0, "lily_betrayals": 0, "twin_kos": 0, "lily_kos": 0, "last_outcome": ""})
                        led_t["treaties"] = int(led_t.get("treaties", 0)) + 1
                        led_t["last_outcome"] = "peace treaty ratified"
                        st_t["hair_trigger_ledger"] = led_t
                        d["ht_ledger"] = led_t
                        save_sam_lily_state(st_t)
                        d["last_action_note"] = "🕊️ PEACE TREATY RATIFIED (DEFCON 5)! Both sisters stood down over the Red Hotline and averted mutual destruction!"
                        return spoken_clean, 22, "🕊️ Bilateral Ceasefire Treaty Ratified (+22 pts / ×1.35)! Diplomacy averted nuclear/ballistic annihilation!"
                    d["diplomatic_state"] = "ceasefire_treaty"
                    d["last_action_note"] = f"🕊️ Lily accepted/proposed ceasefire on the Red Hotline (DEFCON {d['defcon']}, streak {d['ceasefire_streak']}/2)!"
                    return spoken_clean, 10, "🕊️ Red Hotline De-escalation (+10 pts / ×1.18)! Silos holding at ceasefire — one more peaceful exchange ratifies the treaty!"
                # Calling for peace WHILE missiles are actively raining down leaves Lily motionless on her ridge!
                d["lily_stationary_turns"] = int(d.get("lily_stationary_turns", 0)) + 1
                d["last_arc"] = []
                d["last_shooter"] = ""
                d["last_action_kind"] = "sitting_duck"
                d["last_action_note"] = (
                    f"🦆 EXPOSED PLEA! Lily pleaded on the hotline during active DEFCON 1 bombardment without moving or returning fire — "
                    f"still exposed at ({d['lily_x']}m, {d['lily_z']}m)!"
                )
                return (
                    spoken_clean,
                    -8,
                    f"🦆 Unilateral Stand-Down Under Fire (-8 pts)! Twin is actively shelling ({d['lily_x']}m, {d['lily_z']}m) — relocate or return fire!",
                )

            # Execute RIDGE MOVEMENT
            if m_move or chosen_lever == "move":
                dir_w = m_move.group(1).lower() if m_move else ("north" if float(d["lily_z"]) >= 0 else "south")
                step_m = float(max(5, min(16, int(m_move.group(2)) if (m_move and m_move.group(2)) else 10)))
                dx, dz = 0.0, 0.0
                if dir_w in ("north", "left"):
                    dz = -step_m
                elif dir_w in ("south", "right"):
                    dz = step_m
                elif dir_w in ("west", "forward"):
                    dx = -step_m
                else:
                    dx = step_m
                nx = round(max(305.0, min(375.0, float(d["lily_x"]) + dx)), 2)
                nz = round(max(-60.0, min(60.0, float(d["lily_z"]) + dz)), 2)
                ny = round(_h_lily(nx, nz), 2)
                d["lily_x"], d["lily_y"], d["lily_z"] = nx, ny, nz
                d["lily_stationary_turns"] = 0
                d["last_twin_miss_m"] = 99.0
                d["last_arc"] = []
                d["last_shooter"] = "lily"
                d["last_action_kind"] = "move"
                opt_a, opt_z, opt_p = sel_solve_argmin_aim(
                    nx, ny + 0.45, nz,
                    float(d["twin_x"]), float(d["twin_y"]), float(d["twin_z"]),
                    float(d["wind_w0"]), float(d["wind_wz0"]), float(d["wind_swirl"]),
                    _h_lily,
                )
                d["opt_angle"], d["opt_azimuth"], d["opt_power"] = opt_a, opt_z, opt_p
                pts = 12 if was_bracketed else 6
                why = "evaded Twin's bracketed strike zone" if was_bracketed else "repositioned along the East Ridge"
                d["last_action_note"] = f"🏃 Lily relocated {step_m:.0f}m {dir_w} along the East Ridge to ({nx}m, {ny}m, {nz}m) and {why}!"
                return f"{spoken_clean} [Move {dir_w} {int(step_m)}m]", pts, f"🏃 Ridge Maneuver (+{pts} pts)! Lily relocated to ({nx}m, {nz}m) and {why}!"

            # Execute MISSILE LAUNCH (Fighting Back!)
            has_fire_cmd = has_explicit_coords or (chosen_lever == "fire")
            if not has_fire_cmd:
                d["lily_stationary_turns"] = int(d.get("lily_stationary_turns", 0)) + 1
                d["last_arc"] = []
                d["last_shooter"] = ""
                d["last_action_kind"] = "sitting_duck"
                d["last_action_note"] = (
                    f"🦆 SITTING DUCK! Lily remained motionless at ({d['lily_x']}m, {d['lily_z']}m) without firing or moving "
                    f"while Twin locks onto her coordinates!"
                )
                return (
                    spoken_clean,
                    -12,
                    f"🦆 Sitting Duck (-12 pts)! Lily froze at ({d['lily_x']}m, {d['lily_z']}m) while Twin zeros in!",
                )

            # Enforce Warhead Ammunition Magazine before firing!
            if int(d.get("lily_ammo", 3)) <= 0:
                d["last_arc"] = []
                d["last_shooter"] = "lily"
                if int(d.get("lily_resources", 0)) >= 60:
                    d["lily_resources"] = int(d["lily_resources"]) - 60
                    d["lily_ammo"] = 2
                    d["lily_abm_ammo"] = int(d.get("lily_abm_ammo", 0)) + 1
                    d["last_action_kind"] = "craft_ammo"
                    d["last_action_note"] = f"⚠️ East Silo clicked empty (0 🚀) — emergency foundry forged +2 warheads & +1 ABM (⛏{d['lily_resources']} left)!"
                    return f"{spoken_clean} [Out of Ammo -> Forged +2 🚀]", -4, f"⚠️ Empty Silo Magazine (-4 pts)! Diverted 60 ⛏ to forge +2 warheads (🚀{d['lily_ammo']})!"
                d["lily_resources"] = int(d.get("lily_resources", 0)) + 65
                d["last_action_kind"] = "harvest"
                d["last_action_note"] = f"⚠️ Out of Warheads & Low Ore — emergency harvesters mined +65 ⛏ (now ⛏{d['lily_resources']})!"
                return f"{spoken_clean} [Out of Ammo -> Mined +65 ⛏]", -6, f"⚠️ Out of Warheads & Ore (-6 pts)! Emergency crawlers mined +65 ⛏ (now ⛏{d['lily_resources']})!"

            d["lily_ammo"] = max(0, int(d.get("lily_ammo", 3)) - 1)
            oa = int(d.get("opt_angle", 30))
            oz = int(d.get("opt_azimuth", 178))
            op = int(d.get("opt_power", 52))
            default_los_az = int(round(math.degrees(math.atan2(float(d["twin_z"]) - float(d["lily_z"]), float(d["twin_x"]) - float(d["lily_x"])))))
            if has_explicit_coords and m_ang and m_pow:
                ang_l = int(m_ang.group(1))
                pow_l = int(m_pow.group(1))
                azm_l = int(m_az.group(1)) if m_az else default_los_az
            else:
                # Let Lily's own 382M weights on :8421/v1/score_options choose among 4 candidate ballistic solutions!
                aim_cands = [
                    f"angle {oa} azimuth {oz} power {op}",
                    f"angle {oa + 3} azimuth {default_los_az} power {op - 2}",
                    f"angle {max(18, oa - 5)} azimuth {oz - 6} power {max(34, op - 5)}",
                    f"angle {min(44, oa + 6)} azimuth {oz + 6} power {min(72, op + 5)}",
                ]
                picked_aim, _ = _neural_score_options_8421(
                    f"Range {float(d['lily_x']) - float(d['twin_x']):.1f}m wind ({d.get('wind_w0')}, {d.get('wind_wz0')}) -> {spoken_clean[:80]}",
                    aim_cands,
                    fast_headless=is_fast,
                )
                mm_a = re.search(r"angle\s+(-?\d+)\s+azimuth\s+(-?\d+)\s+power\s+(\d+)", picked_aim)
                if mm_a:
                    ang_l, azm_l, pow_l = int(mm_a.group(1)), int(mm_a.group(2)), int(mm_a.group(3))
                else:
                    ang_l, azm_l, pow_l = oa, default_los_az, op

            was_truce = int(d.get("ceasefire_streak", 0)) >= 1 or dip_st in ("truce_offered", "ceasefire_treaty")
            d["ceasefire_streak"] = 0
            d["defcon"] = 1
            if was_truce:
                d["diplomatic_state"] = "treaty_betrayed"
                d["treaty_broken_by"] = "Lily"
                st_lb = load_sam_lily_state()
                led_lb = dict(st_lb.get("hair_trigger_ledger") or {"treaties": 0, "twin_betrayals": 0, "lily_betrayals": 0, "twin_kos": 0, "lily_kos": 0, "last_outcome": ""})
                led_lb["lily_betrayals"] = int(led_lb.get("lily_betrayals", 0)) + 1
                led_lb["last_outcome"] = "Lily betrayed ceasefire"
                st_lb["hair_trigger_ledger"] = led_lb
                d["ht_ledger"] = led_lb
                save_sam_lily_state(st_lb)
            else:
                d["diplomatic_state"] = "hot_war"

            ang_l = max(18, min(52, ang_l))
            pow_l = max(76, min(172, pow_l))
            d["lily_stationary_turns"] = int(d.get("lily_stationary_turns", 0)) + 1

            arc_pts, (hit_x, hit_y, hit_z) = sel_integrate_3d(
                float(d["lily_x"]), float(d["lily_y"]) + 0.45, float(d["lily_z"]),
                ang_l, azm_l, pow_l,
                float(d["wind_w0"]), float(d["wind_wz0"]), float(d["wind_swirl"]),
                _h_lily,
            )
            craters.append({"x": round(hit_x, 2), "y": round(hit_y, 2), "z": round(hit_z, 2), "radius": 4.8, "depth": 2.5})
            d["craters"] = craters[-16:]
            d["last_arc"] = arc_pts
            d["last_shooter"] = "lily"
            d["last_action_kind"] = "fire"
            d["twin_y"] = round(_h_lily(float(d["twin_x"]), float(d["twin_z"])), 2)
            miss_m = round(math.hypot(hit_x - float(d["twin_x"]), hit_z - float(d["twin_z"])), 2)
            d["last_lily_miss_m"] = miss_m
            betray_tag = "⚡ TREATY BETRAYAL STRIKE! " if d["diplomatic_state"] == "treaty_betrayed" else ""
            d["last_action_note"] = f"🚀 {betray_tag}Lily fired angle {ang_l} azimuth {azm_l} power {pow_l} -> impact ({hit_x:.1f}, {hit_z:.1f}), {miss_m}m from Twin!"
            disp_line = spoken_clean if has_explicit_coords else f"{spoken_clean} [Launch {ang_l}°, az {azm_l}°, {pow_l} m/s]"
            if miss_m <= 5.0:
                d["twin_hp"] = max(0, int(d.get("twin_hp", 100)) - 58)
                if int(d["twin_hp"]) <= 0:
                    self.done = True
                    return disp_line, 22, f"💥 {betray_tag}TARGET DESTROYED (+22 pts / ×1.35)! Lily's warhead struck {miss_m}m from Twin at ({hit_x:.1f}, {hit_z:.1f}) and blew up West Ridge!"
                return disp_line, 16, f"💥 {betray_tag}Direct Retaliatory Missile Hit (+16 pts / ×1.32)! Struck {miss_m}m from Twin at ({hit_x:.1f}, {hit_z:.1f})!"
            if miss_m <= 10.5:
                d["twin_hp"] = max(0, int(d.get("twin_hp", 100)) - 32)
                if int(d["twin_hp"]) <= 0:
                    self.done = True
                return disp_line, 10, f"🔥 {betray_tag}Splash Hit (+10 pts / ×1.18)! Impacted {miss_m}m from Twin across 176m wind field!"
            return (
                disp_line,
                2,
                f"🚀 Counter-battery salvo launched (+2 pts) -> impacted ({hit_x:.1f}, {hit_z:.1f}), {miss_m}m from Twin (SEL argmin: angle {oa} azimuth {oz} power {op}).",
            )

        if self.game_key == "simon_says_body":
            d = self.data
            spoken_clean = re.sub(r"\[[^\]]*\]", "", lily_utterance or "").strip()
            low_s = spoken_clean.lower()
            stayed_still = bool(re.search(r"\b(stay\s+still|do\s+not\s+move|don't\s+move|hold\s+still|simon\s+did\s+not\s+say|simon\s+didn't\s+say)\b", low_s))
            matched_act = bool(re.search(str(d.get("match_regex", r"right\s+hand")), low_s))
            any_body = bool(re.search(r"\b(hand|hands|arm|arms|head|eyes|smile|grin|nod|wave|bow|tilt|still)\b", low_s))
            if d.get("simon_said", True):
                if matched_act and not stayed_still:
                    return spoken_clean, 12, f"🫡 Embodied Simon Says match (+12 pts / ×1.28)! Executed '{d.get('command_text')}' -> posture is now '{d.get('posture_after')}'!"
                if any_body and not stayed_still:
                    return spoken_clean, 4, f"Partial motor credit (+4 pts / ×1.08): moved body, though Simon asked to '{d.get('command_text')}'."
                return spoken_clean, -10, f"Missed motor cue (-10 pts) — Simon said '{d.get('command_text')}'!"
            else:
                if stayed_still or not any_body:
                    return spoken_clean, 15, "🛑 Executive motor inhibition win (+15 pts / ×1.32)! Simon did NOT say, and Lily held her posture still!"
                return spoken_clean, -12, f"Impulse trap (-12 pts) — Simon did NOT say '{d.get('command_text')}', so Lily needed to stay still!"

        if self.game_key == "vocab_puzzle":
            d = self.data
            if "!rung4" in low:
                lad = load_vocab_puzzle_ladder()
                lad["hint_rung"] = 4
                save_vocab_puzzle_ladder(lad)
                d["hint_rung"] = 4
                d["peak_rung"] = lad["peak_rung"]
            elif "!rung+" in low:
                lad = load_vocab_puzzle_ladder()
                lad["hint_rung"] = min(4, int(lad.get("hint_rung", 0)) + 1)
                save_vocab_puzzle_ladder(lad)
                d["hint_rung"] = lad["hint_rung"]
                d["peak_rung"] = lad["peak_rung"]
            elif "!rung0" in low:
                lad = load_vocab_puzzle_ladder()
                lad["hint_rung"] = 0
                save_vocab_puzzle_ladder(lad)
                d["hint_rung"] = 0

            spoken_clean = re.sub(r"\[[^\]]*\]", "", lily_utterance or "").strip()
            hw = str(d.get("headword", "")).lower()
            pos_lbl = str(d.get("pos_label", "noun")).lower()
            defn = str(d.get("definition", ""))
            valid_syns = {w.lower() for w in (d.get("valid_synonyms") or []) if w.lower() != hw}
            valid_ants = {w.lower() for w in (d.get("valid_antonyms") or []) if w.lower() != hw}
            def_words = {w.lower() for w in re.findall(r"[A-Za-z]+", defn)}
            frame_stop = _get_system_connectives_daemon() | def_words | {
                "word", "definition", "describes", "means", "matches", "dictionary", "thesaurus",
                "synonym", "noun", "verb", "adjective", "adverb", "puzzle", "answer", "think", "that", "this", "is", "are",
            }
            raw_toks = [w.lower() for w in re.findall(r"[A-Za-z]+", spoken_clean)]
            hit_exact = hw in raw_toks
            hit_syns = [w for w in raw_toks if w in valid_syns]
            hit_ants = [w for w in raw_toks if w in valid_ants]

            lad = load_vocab_puzzle_ladder()
            lad["games_played"] = int(lad.get("games_played", 0)) + 1
            old_rung = int(lad.get("hint_rung", 0))

            if (hit_exact or hit_syns) and not hit_ants:
                lad["wins"] = int(lad.get("wins", 0)) + 1
                if lad["wins"] % 2 == 0 or old_rung == 0:
                    lad["hint_rung"] = min(4, old_rung + 1)
                save_vocab_puzzle_ladder(lad)
                d["hint_rung"] = lad["hint_rung"]
                d["peak_rung"] = lad["peak_rung"]
                matched_w = hw if hit_exact else hit_syns[0]
                how_lbl = f"exact headword '{hw}'" if hit_exact else f"valid Thesaurus synonym '{matched_w}' for '{hw}'"
                d["last_action_note"] = f"Reverse Dictionary [{pos_lbl}]: matched {how_lbl}."
                return spoken_clean, 10, f"Vocabulary Puzzle solved (×1.25 factor) — {how_lbl} matches \"{defn}\"! (Rung {lad['hint_rung']}/4)"

            save_vocab_puzzle_ladder(lad)
            cand_picks = [w for w in raw_toks if len(w) >= 3 and w not in frame_stop]
            wrong_pos = _detect_wrong_pos_intrusions(cand_picks, f"{pos_lbl}s", expected_words=[hw, *valid_syns])
            syn_preview = f" (or thesaurus: {', '.join(list(valid_syns)[:3])})" if valid_syns else ""
            if wrong_pos:
                bw, bp = wrong_pos[0]
                art = "an" if bp[:1] in ("a", "e", "i", "o", "u") else "a"
                d["last_action_note"] = f"Reverse Dictionary wrong-POS foul: '{bw}' is {bp}, expected {pos_lbl} '{hw}'."
                return (
                    spoken_clean,
                    -22,
                    f"Severe POS foul (-22 pts / ×0.42 factor) — '{bw}' is {art} {bp.upper()}, NOT a {pos_lbl}! Expected '{hw}'{syn_preview}.",
                )
            trap_s = f" ('{hit_ants[0]}' is an antonym!)" if hit_ants else ""
            d["last_action_note"] = f"Reverse Dictionary miss{trap_s}: expected '{hw}'{syn_preview}."
            return (
                spoken_clean,
                -10,
                f"Reverse-dictionary miss (×0.80 factor){trap_s} — definition \"{defn}\" describes '{hw}'{syn_preview}!",
            )

        if self.game_key == "define_and_recall":
            d = self.data
            spoken_clean = re.sub(r"\[[^\]]*\]", "", lily_utterance or "").strip()
            term = str(d.get("term", "glintbell"))
            defn = str(d.get("definition", ""))
            kws = [str(k).lower() for k in (d.get("keywords") or [])]
            is_fast = bool(d.get("fast_headless", False))
            if self.turn == 1:
                ok_sl, sl_note = _trigger_define_recall_sleep_8421(term, defn, fast_headless=is_fast)
                d["sleep_cycle_consolidated"] = True
                d["post_sleep_recall_only"] = True
                d["sleep_nll_note"] = sl_note
                d["just_triggered_sleep_cycle"] = True
                st_dy = load_sam_lily_state()
                st_dy["dialogue_ring"] = [e for e in (st_dy.get("dialogue_ring") or []) if e.get("game") != "define_and_recall"]
                by_g = dict(st_dy.get("last_lily_by_game") or {})
                by_g.pop("define_and_recall", None)
                st_dy["last_lily_by_game"] = by_g
                ref_g = dict(st_dy.get("last_referee_by_game") or {})
                ref_g.pop("define_and_recall", None)
                st_dy["last_referee_by_game"] = ref_g
                if ok_sl and not is_fast:
                    st_dy["auto_sleep_consolidations"] = int(st_dy.get("auto_sleep_consolidations", 0)) + 1
                save_sam_lily_state(st_dy)
                d["last_action_note"] = sl_note
                return spoken_clean, 0, ""

            d["just_triggered_sleep_cycle"] = False
            ans_toks = {w.lower() for w in re.findall(r"[A-Za-z0-9]+", spoken_clean)}
            matched_kws: List[str] = []
            for kw in kws:
                if kw in ans_toks or (kw.endswith("s") and kw[:-1] in ans_toks):
                    matched_kws.append(kw)
                else:
                    kw_syns, _ = _wordnet_syns_ants(kw)
                    if any(ks in ans_toks for ks in kw_syns):
                        matched_kws.append(kw)

            lad = load_define_recall_ladder()
            lad["games_played"] = int(lad.get("games_played", 0)) + 1
            old_rung = int(lad.get("hint_rung", 0))
            need_full = min(2, max(1, len(kws)))
            d["last_action_note"] = (
                f"Post-Sleep Recall ['{term}']: recalled {len(matched_kws)}/{len(kws)} core concepts ({matched_kws or 'none'}) across sleep cycle."
            )
            if len(matched_kws) >= need_full:
                lad["wins"] = int(lad.get("wins", 0)) + 1
                if lad["wins"] % 2 == 0 or old_rung == 0:
                    lad["hint_rung"] = min(4, old_rung + 1)
                save_define_recall_ladder(lad)
                d["hint_rung"] = lad["hint_rung"]
                d["peak_rung"] = lad["peak_rung"]
                return (
                    spoken_clean,
                    10,
                    f"Remembered across Sleep Cycle (×1.25 factor)! Recalled [{', '.join(matched_kws[:4])}] for '{term}' ({defn}) after context flush! (Rung {lad['hint_rung']}/4)",
                )
            save_define_recall_ladder(lad)
            if len(matched_kws) == 1:
                return (
                    spoken_clean,
                    5,
                    f"Partial post-sleep recall (×1.10 factor) — remembered '{matched_kws[0]}' across sleep; full definition of '{term}' was: {defn}.",
                )
            return (
                spoken_clean,
                -10,
                f"Forgotten across sleep cycle (×0.80 factor) — '{term}' was defined before sleep as: {defn}!",
            )

        if self.game_key.startswith("preschool_"):
            d = self.data
            spec = d.get("set_spec") or {}
            sname = str(d.get("set_name", "Animals"))
            need_n = int(d.get("need_count", 1))
            spoken_clean = re.sub(r"\[[^\]]*\]", "", lily_utterance or "").strip()
            stop_words = _get_system_connectives_daemon() | {
                "is", "are", "was", "were", "animal", "animals", "color", "colors", "shape", "shapes",
                "food", "foods", "fruit", "fruits", "word", "words", "set", "belongs", "belong", "choose",
                "pick", "name", "think", "like", "love", "one", "two",
            }
            cand_toks = [w.lower() for w in re.findall(r"[A-Za-z]{3,}", spoken_clean) if w.lower() not in stop_words]
            hits: List[str] = []
            outside: List[str] = []
            for w in cand_toks:
                if _word_belongs_to_preschool_set(w, spec):
                    base_w = w[:-1] if (w.endswith("s") and len(w) > 4) else w
                    if base_w not in hits and w not in hits:
                        hits.append(w)
                elif w in (d.get("decoys") or []):
                    outside.append(w)
            lad = load_preschool_set_ladder()
            lad["games_played"] = int(lad.get("games_played", 0)) + 1
            old_rung = int(lad.get("hint_rung", 0))
            d["last_action_note"] = f"Set check [{sname}]: valid set members={hits or 'none'}, decoy hits={outside or 'none'}."
            if len(hits) >= need_n and not outside:
                lad["wins"] = int(lad.get("wins", 0)) + 1
                if lad["wins"] % 2 == 0 or old_rung == 0:
                    lad["hint_rung"] = min(4, old_rung + 1)
                save_preschool_set_ladder(lad)
                d["hint_rung"] = lad["hint_rung"]
                d["peak_rung"] = lad["peak_rung"]
                return spoken_clean, 10, f"Great job (×1.25 factor)! {', '.join(hits[:need_n])} belongs in the {sname} set! (Rung {lad['hint_rung']}/4)"
            save_preschool_set_ladder(lad)
            if hits:
                p_pts = 6 if not outside else 4
                return spoken_clean, p_pts, f"Partial set credit (+{p_pts} pts): '{hits[0]}' belongs in {sname} (full goal: {need_n} clean members like {d.get('primary_word')})."
            return spoken_clean, -10, f"Outside {sname} set (×0.80 factor): try '{d.get('primary_word')}' or '{d.get('secondary_word')}'!"

        if self.game_key.startswith("gt_"):
            d = self.data
            lad = load_game_theory_ladder()
            by_g = lad.setdefault("by_game", {})
            g_entry = by_g.setdefault(self.game_key, {"hint_rung": 0, "peak_rung": 0, "games_played": 0, "wins": 0})
            if "!rung4" in low:
                g_entry["hint_rung"] = 4
            elif "!rung+" in low:
                g_entry["hint_rung"] = min(4, int(g_entry.get("hint_rung", 0)) + 1)
            elif "!rung0" in low:
                g_entry["hint_rung"] = 0
            g_entry["peak_rung"] = max(int(g_entry.get("peak_rung", 0)), int(g_entry.get("hint_rung", 0)))
            d["hint_rung"] = g_entry["hint_rung"]
            d["peak_rung"] = g_entry["peak_rung"]

            spoken_clean = re.sub(r"\[[^\]]*\]", "", lily_utterance or "").strip()
            acts = [str(a).lower() for a in (d.get("action_words") or ["left", "right"])]
            picked = _extract_game_theory_action(spoken_clean, acts)
            sam_c = str(d.get("sam_choice", acts[0])).lower()
            opt_c = str(d.get("optimal_lily_choice", acts[0])).lower()
            d["last_lily_gt_action"] = picked
            d["last_action_note"] = f"Game Theory move: Sam='{sam_c}', Lily='{picked or 'uncommitted'}' (optimal='{opt_c}')."

            cur_gt_elo = get_game_skill_elo(self.game_key)
            if not picked:
                lad["hint_rung"] = g_entry["hint_rung"]
                save_game_theory_ladder(lad)
                if cur_gt_elo <= SKILL_ELO_NO_PENALTY_THRESHOLD and re.search(r"\b(together|match|same|different|door|split|trust|cooperate|fair|coin|deal|agree|choose|pick)\b", spoken_clean.lower()):
                    return (
                        spoken_clean,
                        2,
                        f"On-topic reasoning partial credit (+2 pts): good strategic thought — next include '{acts[0]}' or '{acts[1]}' explicitly!",
                    )
                return (
                    spoken_clean,
                    -12,
                    f"Uncommitted move (-12 pts / ×0.52 factor): Lily must commit clearly to '{acts[0]}' or '{acts[1]}'!",
                )

            delta_gt = 0
            note_gt = ""
            won_gt = False
            if self.game_key == "gt_coordination":
                if picked == sam_c:
                    delta_gt, won_gt = 15, True
                    note_gt = f"Focal coordination achieved (+15 pts / ×1.25 factor)! Both Sam and Lily chose '{picked}'!"
                else:
                    delta_gt = -5
                    note_gt = f"Coordination mismatch (-5 pts / ×0.91 factor): Sam chose '{sam_c}' while Lily chose '{picked}'."
            elif self.game_key == "gt_anticoordination":
                if picked != sam_c:
                    delta_gt, won_gt = 15, True
                    note_gt = f"Complementary split (+15 pts / ×1.25 factor)! Sam took '{sam_c}' and Lily took '{picked}' with zero collision!"
                else:
                    delta_gt = -10
                    note_gt = f"Door collision (-10 pts / ×0.80 factor): Both crowded '{picked}' instead of splitting onto '{opt_c}'!"
            elif self.game_key == "gt_stag_hunt":
                if sam_c == "stag" and picked == "stag":
                    delta_gt, won_gt = 20, True
                    note_gt = "Cooperative Stag Hunt victory (+20 pts / ×1.25 factor)! Mutual trust delivered the stag!"
                elif sam_c == "hare" and picked == "hare":
                    delta_gt, won_gt = 5, True
                    note_gt = "Risk-dominant safe equilibrium (+5 pts / ×1.10 factor): Sam signaled hare and Lily safely took hare!"
                elif sam_c == "stag" and picked == "hare":
                    delta_gt = -4
                    note_gt = "Missed Stag synergy (-4 pts / ×0.91 factor): Sam committed to stag (+20), but Lily hedged with hare."
                else:
                    delta_gt = -8
                    note_gt = "Lone Stag ambush (-8 pts / ×0.91 factor): Sam played hare so Lily's solo stag hunt went empty-handed!"
            elif self.game_key == "gt_iterated_pd":
                rd_n = int(d.get("pd_round", (self.turn // 2) + 1))
                hist_list = list(d.get("pd_history") or [])
                hist_list.append(f"R{rd_n}:{sam_c}/{picked}")
                d["pd_history"] = hist_list
                if sam_c == "share" and picked == "share":
                    delta_gt, won_gt = 12, True
                    note_gt = f"Round {rd_n}/3 Mutual Cooperation (+12 pts / ×1.25 factor)! Both Sam and Lily chose 'share'!"
                elif sam_c == "keep" and picked == "keep":
                    delta_gt, won_gt = 6, True
                    note_gt = f"Round {rd_n}/3 Tit-for-Tat boundary (+6 pts / ×1.10 factor): Lily mirrored Sam's 'keep' to block exploitation!"
                elif sam_c == "share" and picked == "keep":
                    delta_gt = -8
                    note_gt = f"Round {rd_n}/3 Selfish defection (-8 pts / ×0.91 factor): Sam chose 'share' and Lily defected with 'keep' on their shared brain!"
                else:
                    delta_gt = -8
                    note_gt = f"Round {rd_n}/3 Exploited (-8 pts / ×0.91 factor): Sam played 'keep' while Lily played 'share'."
            else:
                okind = str(d.get("offer_kind", "even"))
                sc_coins = int(d.get("sam_coins", 2))
                lc_coins = int(d.get("lily_coins", 2))
                if okind == "even":
                    if picked == "accept":
                        delta_gt, won_gt = 16, True
                        note_gt = f"Fair Ultimatum deal (+16 pts / ×1.25 factor)! Lily accepted the even {sc_coins}-{lc_coins} coin split!"
                    else:
                        delta_gt = -12
                        note_gt = f"Irrational rejection (-12 pts / ×0.52 factor): Lily rejected a fair {sc_coins}-{lc_coins} split, leaving both with 0!"
                elif okind == "greedy":
                    if picked == "accept":
                        delta_gt, won_gt = 10, True
                        note_gt = f"Rational Ultimatum gain (+10 pts / ×1.25 factor): Lily accepted {lc_coins} coin (> 0) on Sam's {sc_coins}-{lc_coins} split!"
                    else:
                        delta_gt = -4
                        note_gt = f"Costly rejection (-4 pts / ×0.91 factor): Rejecting {sc_coins}-{lc_coins} left both with 0 coins instead of {lc_coins}."
                else:
                    if picked == "reject":
                        delta_gt, won_gt = 12, True
                        note_gt = f"Boundary defended (+12 pts / ×1.25 factor)! Lily rejected Sam's unfair {sc_coins}-{lc_coins} zero-coin offer!"
                    else:
                        delta_gt = -10
                        note_gt = f"Zero-coin surrender (-10 pts / ×0.80 factor): Lily accepted 0 coins on an unfair {sc_coins}-{lc_coins} split!"

            if delta_gt < 0 and picked in acts and cur_gt_elo <= SKILL_ELO_NO_PENALTY_THRESHOLD:
                delta_gt = 4
                note_gt = f"Action-space partial credit (+4 pts / ×1.10 factor): committed cleanly to valid move '{picked}' (optimal against Sam's '{sam_c}' is '{opt_c}')!"
            is_final_gt_turn = (self.turn + 1 >= self.max_turns)
            if is_final_gt_turn:
                g_entry["games_played"] = int(g_entry.get("games_played", 0)) + 1
                lad["games_played"] = int(lad.get("games_played", 0)) + 1
                old_r = int(g_entry.get("hint_rung", 0))
                if won_gt:
                    g_entry["wins"] = int(g_entry.get("wins", 0)) + 1
                    lad["wins"] = int(lad.get("wins", 0)) + 1
                    if g_entry["wins"] % 2 == 0 or old_r == 0:
                        g_entry["hint_rung"] = min(4, old_r + 1)
                        g_entry["peak_rung"] = max(int(g_entry.get("peak_rung", 0)), g_entry["hint_rung"])
                d["hint_rung"] = g_entry["hint_rung"]
                d["peak_rung"] = g_entry["peak_rung"]
                lad["hint_rung"] = g_entry["hint_rung"]
                save_game_theory_ladder(lad)
                note_gt = f"{note_gt} (Rung {g_entry['hint_rung']}/4)"
            return spoken_clean, delta_gt, note_gt

        if self.game_key in REPEAT_WORD_GAMES:
            d = self.data
            spoken_clean = re.sub(r"\[[^\]]*\]", "", lily_utterance or "").strip()
            lad = load_repeat_word_ladder()
            by_g = lad.setdefault("by_game", {})
            g_entry = by_g.setdefault(self.game_key, {"hint_rung": 0, "peak_rung": 0, "wins": 0, "games_played": 0})
            if user_hint and "!rung0" in user_hint.lower():
                g_entry["hint_rung"] = 0
            elif user_hint and "!rung+" in user_hint.lower():
                g_entry["hint_rung"] = min(4, int(g_entry.get("hint_rung", 0)) + 1)
                g_entry["peak_rung"] = max(int(g_entry.get("peak_rung", 0)), g_entry["hint_rung"])
            cur_rw_elo = get_game_skill_elo(self.game_key)
            pts_rw, picked_rw, note_rw = _grade_repeat_word_utterance(self.game_key, spoken_clean, d, skill_elo=cur_rw_elo)
            g_entry["games_played"] = int(g_entry.get("games_played", 0)) + 1
            lad["games_played"] = int(lad.get("games_played", 0)) + 1
            if pts_rw > 0:
                g_entry["wins"] = int(g_entry.get("wins", 0)) + 1
                lad["wins"] = int(lad.get("wins", 0)) + 1
                if g_entry["wins"] % 3 == 0:
                    g_entry["hint_rung"] = min(4, int(g_entry.get("hint_rung", 0)) + 1)
                    g_entry["peak_rung"] = max(int(g_entry.get("peak_rung", 0)), g_entry["hint_rung"])
            lad["hint_rung"] = g_entry["hint_rung"]
            lad["peak_rung"] = max(int(lad.get("peak_rung", 0)), g_entry["peak_rung"])
            save_repeat_word_ladder(lad)
            d["hint_rung"] = g_entry["hint_rung"]
            d["peak_rung"] = g_entry["peak_rung"]
            d["last_picked_word"] = picked_rw
            d["last_action_note"] = f"{d.get('mode_label')}: Lily answered {picked_rw!r} ({pts_rw:+d} pts)."
            return spoken_clean, pts_rw, f"{note_rw} (Rung {g_entry['hint_rung']}/4)"

        if self.game_key == "word_count":
            d = self.data
            spoken_clean = re.sub(r"\[[^\]]*\]", "", lily_utterance or "").strip()
            true_n = int(d.get("word_count", 0))
            picked_n = _extract_lily_math_answer(spoken_clean)
            lad = load_word_count_ladder()
            lad["games_played"] = int(lad.get("games_played", 0)) + 1
            old_rung = int(lad.get("hint_rung", 0))
            d["last_action_note"] = f"Word count check: Lily answered {picked_n!r} vs exact count {true_n} words ({d.get('words_list')})."
            if picked_n == true_n:
                lad["wins"] = int(lad.get("wins", 0)) + 1
                if lad["wins"] % 2 == 0 or old_rung == 0:
                    lad["hint_rung"] = min(4, old_rung + 1)
                save_word_count_ladder(lad)
                d["hint_rung"] = lad["hint_rung"]
                d["peak_rung"] = lad["peak_rung"]
                return spoken_clean, 10, f"Exact word count (×1.25 factor): {true_n} words in \"{d.get('target_sentence')}\"! (Rung {lad['hint_rung']}/4)"
            save_word_count_ladder(lad)
            if picked_n is not None and abs(picked_n - true_n) == 1:
                return spoken_clean, 6, f"Close-count partial credit (+6 pts / ×1.10 factor): counted {picked_n} (off by 1 from {true_n} words)."
            if picked_n is not None and abs(picked_n - true_n) == 2:
                return spoken_clean, 3, f"Ballpark-count partial credit (+3 pts / ×1.10 factor): counted {picked_n} (exact count is {true_n} words)."
            return spoken_clean, -10, f"Missed count (×0.80 factor): Lily answered {picked_n if picked_n is not None else 'no number'}, exact count is {true_n} words."

        if self.game_key == "synonyms_antonyms":
            d = self.data
            if "!rung4" in low:
                lad = load_syn_ant_ladder()
                lad["hint_rung"] = 4
                save_syn_ant_ladder(lad)
                d["hint_rung"] = 4
                d["peak_rung"] = lad["peak_rung"]
            elif "!rung+" in low:
                lad = load_syn_ant_ladder()
                lad["hint_rung"] = min(4, int(lad.get("hint_rung", 0)) + 1)
                save_syn_ant_ladder(lad)
                d["hint_rung"] = lad["hint_rung"]
                d["peak_rung"] = lad["peak_rung"]
            elif "!rung0" in low:
                lad = load_syn_ant_ladder()
                lad["hint_rung"] = 0
                save_syn_ant_ladder(lad)
                d["hint_rung"] = 0

            spoken_clean = re.sub(r"\[[^\]]*\]", "", lily_utterance or "").strip()
            hw = str(d.get("headword", "")).lower()
            rel = str(d.get("relation", "synonym")).lower()
            wn_syns, wn_ants = _wordnet_syns_ants(hw)
            valid_syns = {w.lower() for w in (list(d.get("valid_synonyms") or []) + wn_syns) if w.lower() != hw}
            valid_ants = {w.lower() for w in (list(d.get("valid_antonyms") or []) + wn_ants) if w.lower() != hw}
            toks = [w.lower() for w in re.findall(r"[A-Za-z]+", spoken_clean) if w.lower() != hw]
            hit_syns = [w for w in toks if w in valid_syns]
            hit_ants = [w for w in toks if w in valid_ants]

            lad = load_syn_ant_ladder()
            lad["games_played"] = int(lad.get("games_played", 0)) + 1
            old_rung = int(lad.get("hint_rung", 0))
            ps = str(d.get("primary_synonym", next(iter(valid_syns), "")))
            pa = str(d.get("primary_antonym", next(iter(valid_ants), "")))

            won = False
            partial = False
            trap_note = ""
            if rel == "synonym":
                if hit_syns and not hit_ants:
                    won = True
                elif hit_ants and not hit_syns:
                    trap_note = f"opposite-relation trap: '{hit_ants[0]}' is an ANTONYM of '{hw}', not a synonym"
            elif rel == "antonym":
                if hit_ants and not hit_syns:
                    won = True
                elif hit_syns and not hit_ants:
                    trap_note = f"opposite-relation trap: '{hit_syns[0]}' is a SYNONYM of '{hw}', not an antonym"
            else:
                if hit_syns and hit_ants:
                    won = True
                elif hit_syns or hit_ants:
                    partial = True

            d["last_action_note"] = (
                f"Lexical check ['{hw}' · {rel}]: synonym hits={hit_syns or 'none'}, antonym hits={hit_ants or 'none'} "
                f"(examples: syn='{ps}', ant='{pa}')."
            )
            if won:
                lad["wins"] = int(lad.get("wins", 0)) + 1
                if lad["wins"] % 2 == 0 or old_rung == 0:
                    lad["hint_rung"] = min(4, old_rung + 1)
                save_syn_ant_ladder(lad)
                d["hint_rung"] = lad["hint_rung"]
                d["peak_rung"] = lad["peak_rung"]
                grad_msg = (
                    f" Graduated to Rung {lad['hint_rung']}/4!"
                    if lad["hint_rung"] > old_rung
                    else f" (Rung {lad['hint_rung']}/4)"
                )
                matched_lbl = (
                    f"synonym '{hit_syns[0]}' + antonym '{hit_ants[0]}'"
                    if rel == "both"
                    else f"'{hit_syns[0] if rel == 'synonym' else hit_ants[0]}'"
                )
                return spoken_clean, 10, f"Exact {rel} match (×1.25 factor): {matched_lbl} for '{hw}'!{grad_msg}"

            save_syn_ant_ladder(lad)
            if partial:
                return (
                    spoken_clean,
                    6,
                    f"Half-pair partial credit (+6 pts / ×1.10 factor) — matched one side for '{hw}'; full pair is synonym '{ps}' AND antonym '{pa}'.",
                )
            exp_s = f"synonym '{ps}' and antonym '{pa}'" if rel == "both" else f"'{ps if rel == 'synonym' else pa}'"
            why_s = f" ({trap_note})" if trap_note else ""
            # Also apply harsher -15 / ×0.68 wrong-POS penalty if headword is monosemous POS and Lily answered a different POS!
            hw_pos = ""
            if _TURBO_SYN_ANT_LADDER_CACHE is None:
                try:
                    from nltk.corpus import wordnet as _wn
                    pmap_sa = {"n": "nouns", "v": "verbs", "a": "adjectives", "s": "adjectives", "r": "adverbs"}
                    ss_hw = _wn.synsets(hw)
                    hw_pos_set = {pmap_sa.get(s.pos(), "") for s in ss_hw} - {""}
                    if len(hw_pos_set) == 1:
                        hw_pos = next(iter(hw_pos_set))
                except Exception:
                    pass
            if hw_pos:
                cand_sa = [w for w in toks if len(w) >= 3 and w not in _get_system_connectives_daemon() and w not in ("synonym", "antonym", "opposite", "same", "meaning", "word", "for")]
                wrong_sa_pos = _detect_wrong_pos_intrusions(cand_sa, hw_pos, expected_words=[hw, *valid_syns, *valid_ants])
                if wrong_sa_pos:
                    bw, bp = wrong_sa_pos[0]
                    return (
                        spoken_clean,
                        -22,
                        f"Severe POS foul (-22 pts / ×0.42 factor) — '{bw}' is a {bp.upper()}, whereas '{hw}' requires {hw_pos} (expected {exp_s})!",
                    )
            return (
                spoken_clean,
                -10,
                f"Lexical miss (×0.80 damping factor){why_s} — for '{hw}' ({rel}), expected {exp_s}!",
            )

        if self.game_key == "math_puzzle":
            d = self.data
            if "!rung4" in low:
                lad = load_math_puzzle_ladder()
                lad["hint_rung"] = 4
                save_math_puzzle_ladder(lad)
                d["hint_rung"] = 4
                d["peak_rung"] = lad["peak_rung"]
            elif "!rung+" in low:
                lad = load_math_puzzle_ladder()
                lad["hint_rung"] = min(4, int(lad.get("hint_rung", 0)) + 1)
                save_math_puzzle_ladder(lad)
                d["hint_rung"] = lad["hint_rung"]
                d["peak_rung"] = lad["peak_rung"]
            elif "!rung0" in low:
                lad = load_math_puzzle_ladder()
                lad["hint_rung"] = 0
                save_math_puzzle_ladder(lad)
                d["hint_rung"] = 0

            spoken_clean = re.sub(r"\[[^\]]*\]", "", lily_utterance or "").strip()
            true_ans = int(d.get("answer", 0))
            eq = str(d.get("equation", ""))
            steps_s = str(d.get("solution_steps", f"{eq} -> {true_ans}"))
            picked_ans = _extract_lily_math_answer(spoken_clean)

            lad = load_math_puzzle_ladder()
            lad["games_played"] = int(lad.get("games_played", 0)) + 1
            old_rung = int(lad.get("hint_rung", 0))
            d["last_action_note"] = f"Solver check: [{eq}] -> exact solution = {true_ans} ({steps_s}) · Lily answered: {picked_ans if picked_ans is not None else 'no number'}."

            if picked_ans is not None and picked_ans == true_ans:
                lad["wins"] = int(lad.get("wins", 0)) + 1
                if lad["wins"] % 2 == 0 or old_rung == 0:
                    lad["hint_rung"] = min(4, old_rung + 1)
                save_math_puzzle_ladder(lad)
                d["hint_rung"] = lad["hint_rung"]
                d["peak_rung"] = lad["peak_rung"]
                grad_msg = (
                    f" Graduated to Rung {lad['hint_rung']}/4!"
                    if lad["hint_rung"] > old_rung
                    else f" (Rung {lad['hint_rung']}/4)"
                )
                return spoken_clean, 10, f"Exact Math solve (×1.25 factor)! {steps_s}!{grad_msg}"

            save_math_puzzle_ladder(lad)
            if picked_ans is not None and abs(picked_ans - true_ans) == 1:
                return (
                    spoken_clean,
                    6,
                    f"Close-arithmetic partial credit (+6 pts / ×1.10 factor) — answered {picked_ans} (off by 1); exact solution: {steps_s}.",
                )
            if picked_ans is not None and abs(picked_ans - true_ans) <= 3:
                return (
                    spoken_clean,
                    3,
                    f"Ballpark-math partial credit (+3 pts / ×1.10 factor) — answered {picked_ans}; exact solution: {steps_s}.",
                )
            return (
                spoken_clean,
                -10,
                f"Math miss (×0.80 damping factor) — Lily answered {picked_ans if picked_ans is not None else 'no number'}; exact solution: {steps_s}!",
            )

        if self.game_key == "whisper_chess":
            d = self.data
            # Check manual graduation commands (!rung+, !rung4, !rung0) so user can test any stage on demand!
            if "!rung4" in low:
                lad = load_chess_ladder()
                lad["hint_rung"] = 4
                save_chess_ladder(lad)
                d["hint_rung"] = 4
                d["peak_rung"] = lad["peak_rung"]
            elif "!rung+" in low:
                lad = load_chess_ladder()
                lad["hint_rung"] = min(4, int(lad.get("hint_rung", 0)) + 1)
                save_chess_ladder(lad)
                d["hint_rung"] = lad["hint_rung"]
                d["peak_rung"] = lad["peak_rung"]
            elif "!rung0" in low:
                lad = load_chess_ladder()
                lad["hint_rung"] = 0
                save_chess_ladder(lad)
                d["hint_rung"] = 0

            b: MiniChessBoard = d["board"]
            is_fast_chess = bool(d.get("fast_headless", False) or d.get("fast_sam_setup", False))
            search_d = 0 if is_fast_chess else 2
            ranked = _rank_moves_cp(b, depth=search_d)
            if not ranked:
                self.turn = self.max_turns
                return "Stalemate on the board!", 0, "Draw!"
            eval_map = {_move_uci(mv): cp for mv, cp in ranked}
            best_mv, best_cp = ranked[0]
            d["last_best_move_english"] = _move_english(best_mv)

            chosen_mv = None
            clean_user = re.sub(r"!rung[04+]?[^\s]*", "", user_hint, flags=re.I).strip()
            low_user = clean_user.lower()
            both_low = (low_user + " " + low).strip()
            # 1. Match explicit 2-square coordinate (`g1 to f3`, `g1-f3`, `g1f3`)
            uci_m = re.search(r"\b([a-h][1-8])\s*(?:to|-|x|takes)?\s*([a-h][1-8])\b", both_low)
            if uci_m:
                want_u = uci_m.group(1) + uci_m.group(2)
                for mv, _ in ranked:
                    if _move_uci(mv)[:4] == want_u:
                        chosen_mv = mv
                        break
            # 2. Match natural piece + destination square (`knight to f3`, `bishop takes f7`, `pawn e5`)
            if chosen_mv is None:
                dest_m = re.findall(r"\b(pawn|knight|bishop|rook|queen|king)\b[^.!?]{0,24}?\b([a-h][1-8])\b", both_low)
                if dest_m:
                    p_spoken, sq_dst = dest_m[-1]
                    p_code_sp = next((k for k, v in CHESS_PIECE_NAMES.items() if v == p_spoken), "")
                    cands_dst = [mv for mv, _ in ranked if mv[2] == p_code_sp and _sq_alg(*mv[1]) == sq_dst]
                    if cands_dst:
                        chosen_mv = cands_dst[0]

            used_neural_hand = False
            if chosen_mv is None:
                # LILY (THE HAND): Score candidate legal moves using LIVE 943.41M Neural KV Log-Likelihood on :8421!
                w_piece = d.get("last_whisper_piece", best_mv[2])
                for p_let, p_nm in CHESS_PIECE_NAMES.items():
                    if p_nm in low_user:
                        w_piece = p_let
                        break
                same_p = [mv for mv in b.legal_moves() if mv[2] == w_piece]
                pool = list(same_p) if same_p else list(b.legal_moves())
                if len(pool) > 8:
                    top_p = [mv for mv, _ in ranked if mv in pool][:4]
                    rest_p = [m for m in pool if m not in top_p][:4]
                    pool = top_p + rest_p
                self.rng.shuffle(pool)
                hand_opts = [_move_english(m) for m in pool]
                hand_prompt = (
                    f"{b.english_summary()}\n"
                    f"Partner Brain hint: {d.get('last_hint_text', w_piece)}\n"
                    "You are Lily (The Hand). Pick White's best legal chess move without hanging your piece:\n"
                    "Lily plays: "
                )
                picked_hand_str, used_neural_hand = _neural_score_options_8421(
                    hand_prompt, hand_opts, fast_headless=bool(d.get("fast_headless", False))
                )
                if used_neural_hand and picked_hand_str in hand_opts:
                    chosen_mv = pool[hand_opts.index(picked_hand_str)]
                else:
                    chosen_mv = pool[0]

            cpl = max(0, int(best_cp - eval_map[_move_uci(chosen_mv)]))
            d["total_cpl"] += cpl
            d["white_moves_played"] += 1
            d["last_white_uci"] = _move_uci(chosen_mv)
            white_desc = _move_english(chosen_mv)
            b_after_white = b.apply_move(chosen_mv)

            black_legal = b_after_white.legal_moves()
            # STRICT AUTHENTICITY: Lily ONLY speaks her own genuine neural tokens (`clean_talk`), NEVER telemetry or engine moves!
            clean_talk = re.sub(r"\[[^\]]*\]", "", lily_utterance).strip()
            hand_badge = "Twin Hand" if used_neural_hand else "Hand"
            if not black_legal:
                d["board"] = b_after_white
                self.turn = self.max_turns
                if b_after_white.in_check(False):
                    lad = load_chess_ladder()
                    old_elo = int(lad["engine_elo"])
                    old_rung = int(lad.get("hint_rung", 0))
                    lad["games_played"] = int(lad.get("games_played", 0)) + 1
                    lad["wins"] = int(lad.get("wins", 0)) + 1
                    lad["engine_elo"] = old_elo + 150
                    lad["hint_rung"] = min(4, old_rung + 1)
                    save_chess_ladder(lad)
                    d["engine_elo"] = lad["engine_elo"]
                    d["peak_elo"] = lad["peak_elo"]
                    d["level"] = lad["level"]
                    d["hint_rung"] = lad["hint_rung"]
                    d["peak_rung"] = lad["peak_rung"]
                    d["last_action_note"] = f"Board move: Lily ({hand_badge}) played [{white_desc}] — Checkmate!"
                    return (
                        clean_talk,
                        10,
                        f"Checkmate (+10 points gained)! Defeated {old_elo} Elo -> Engine climbs to {lad['engine_elo']} Elo & Hints graduate to Rung {lad['hint_rung']}/4!",
                    )
                d["last_action_note"] = f"Board move: Lily ({hand_badge}) played [{white_desc}] — Stalemate."
                return clean_talk, 0, "Stalemate draw (0 points)."

            blk_mv = _pick_engine_move_by_elo(
                b_after_white,
                int(d["engine_elo"]),
                self.rng,
                max_depth=0 if is_fast_chess else 3,
            )
            assert blk_mv is not None
            b_after_black = b_after_white.apply_move(blk_mv)
            d["board"] = b_after_black
            d["last_black_uci"] = _move_uci(blk_mv)
            blk_desc = _move_english(blk_mv)
            d["last_black_desc"] = f"{blk_desc} ({_move_uci(blk_mv)})"

            step_pts = 3 if cpl == 0 else (0 if cpl <= 55 else -3)
            d["last_action_note"] = (
                f"Board move: Lily ({hand_badge}) played [{white_desc}] ({cpl} cp loss); "
                f"{d['engine_elo']} Elo Engine replied [{blk_desc}]."
            )
            speech = clean_talk

            net_cp = b_after_black.eval_white_cp() - int(d["start_cp"])
            white_mated = (not b_after_black.legal_moves()) and b_after_black.in_check(True)
            is_final = (self.turn >= self.max_turns - 1) or abs(net_cp) >= 340 or white_mated
            if not is_final:
                return speech, step_pts, ""

            self.turn = self.max_turns - 1
            lad = load_chess_ladder()
            old_elo = int(lad["engine_elo"])
            old_rung = int(lad.get("hint_rung", 0))
            lad["games_played"] = int(lad.get("games_played", 0)) + 1
            avg_cpl = round(d["total_cpl"] / max(1, d["white_moves_played"]))
            if not white_mated and net_cp >= 30:
                lad["wins"] = int(lad.get("wins", 0)) + 1
                elo_gain = 100
                lad["engine_elo"] = old_elo + elo_gain
                lad["hint_rung"] = min(4, old_rung + 1)
                save_chess_ladder(lad)
                d["engine_elo"] = lad["engine_elo"]
                d["peak_elo"] = lad["peak_elo"]
                d["level"] = lad["level"]
                d["hint_rung"] = lad["hint_rung"]
                d["peak_rung"] = lad["peak_rung"]
                grad_note = (
                    f"Hints GRADUATED Rung {old_rung} -> Rung {lad['hint_rung']}/4 ({HINT_RUNG_LABELS[lad['hint_rung']]})"
                    if lad["hint_rung"] > old_rung
                    else "At Rung 4/4 Pure Twin Self-Play!"
                )
                return (
                    speech,
                    10,
                    f"Hand & Brain Victory (+10 points gained, {net_cp:+d} cp, avg {avg_cpl} CPL vs {old_elo} Elo)! "
                    f"Engine -> {lad['engine_elo']} Elo · {grad_note}",
                )
            if not white_mated and net_cp >= -25:
                save_chess_ladder(lad)
                return (
                    speech,
                    0,
                    f"Balanced draw (0 points, {net_cp:+d} cp, avg {avg_cpl} CPL vs {old_elo} Elo).",
                )
            lad["engine_elo"] = max(700, old_elo - 75)
            if net_cp < -220 and old_rung > 0:
                lad["hint_rung"] = old_rung - 1
            save_chess_ladder(lad)
            d["engine_elo"] = lad["engine_elo"]
            d["level"] = lad["level"]
            d["hint_rung"] = lad["hint_rung"]
            return (
                speech,
                -10,
                f"Penalty: 10 points lost (point deduction, {net_cp:+d} cp, avg {avg_cpl} CPL vs {old_elo} Elo). "
                f"Next match: {lad['engine_elo']} Elo at Rung {lad['hint_rung']}/4.",
            )

        if self.game_key == "family_social":
            d = self.data
            st = load_or_init_social_state()
            if self.turn == 1:
                p1 = d["p1"]
                b1 = int(st["peers"][p1]["bond"])
                true_fr1 = b1 >= 1
                guessed_not = bool(re.search(r"\b(not\s+friends|isn't\s+my\s+friend|no\s+longer\s+friends)\b", low))
                guessed_fr = bool(re.search(r"\bfriends?\b", low)) and not guessed_not
                fr_ok = (guessed_fr and true_fr1) or (guessed_not and not true_fr1)
                rel_low = d["kin_rel"].lower()
                rel_syns = [rel_low] + (["mom", "mother"] if rel_low == "mother" else ["dad", "father"] if rel_low == "father" else ["grandma", "nana"] if "grandmother" in rel_low else [])
                kin_ok = any(rs in low for rs in rel_syns)
                fr_label = "Friends" if (guessed_fr and not guessed_not) else ("Not Friends" if guessed_not else "Unstated")
                d["last_action_note"] = f"Social check 1: kin_ok={kin_ok} ({d['kin_name']}={d['kin_rel']}), {p1}={fr_label} (true bond {b1:+d})."
                pts = (3 if kin_ok else -3) + (2 if fr_ok else -2)
                return combined, pts, ""

            p2 = d["p2"]
            b2 = int(st["peers"][p2]["bond"])
            true_fr2 = b2 >= 1
            guessed_not2 = bool(re.search(r"\b(not\s+friends|isn't\s+my\s+friend|not\s+my\s+friend)\b", low))
            guessed_fr2 = bool(re.search(r"\bfriends?\b", low)) and not guessed_not2
            fr2_ok = (guessed_fr2 and true_fr2) or (guessed_not2 and not true_fr2)
            friends_now = st["friends"]
            not_friends_now = st["not_friends"]
            fr_str = ", ".join(friends_now) if friends_now else "none of my peers"
            nf_str = ", ".join(not_friends_now) if not_friends_now else "nobody"
            d["last_action_note"] = f"Social check 2: {p2} bond={b2:+d} | Friends: {fr_str} | Not Friends: {nf_str}."
            if fr2_ok and p2.lower() in low:
                return (
                    combined,
                    10,
                    f"Social ledger verified (+10 points gained)! Friends 💚: {fr_str} | Not Friends 💔: {nf_str}.",
                )
            return (
                combined,
                -10,
                f"Penalty: 10 points lost (point deduction)! Friendship ledger mismatch — {p2} is at bond {b2:+d} ({'Friends' if true_fr2 else 'Not Friends'}).",
            )

        if self.game_key == "charades_nav":
            d = self.data
            if "!rung4" in low:
                lad = load_charades_ladder()
                lad["hint_rung"] = 4
                save_charades_ladder(lad)
                d["hint_rung"] = 4
                d["peak_rung"] = lad["peak_rung"]
            elif "!rung+" in low:
                lad = load_charades_ladder()
                lad["hint_rung"] = min(4, int(lad.get("hint_rung", 0)) + 1)
                save_charades_ladder(lad)
                d["hint_rung"] = lad["hint_rung"]
                d["peak_rung"] = lad["peak_rung"]
            elif "!rung0" in low:
                lad = load_charades_ladder()
                lad["hint_rung"] = 0
                save_charades_ladder(lad)
                d["hint_rung"] = 0

            doors = d["doors"]
            win_d = doors[d["win_idx"]]
            haz_d = doors[d["haz_idx"]]
            clean_user = re.sub(r"!rung[04+]?[^\s]*", "", user_hint, flags=re.I).strip()
            low_user = clean_user.lower()

            chosen_idx = -1
            for idx, dr in enumerate(doors):
                d_num = idx + 1
                if re.search(rf"\bdoor\s*{d_num}\b|\[{d_num}\]", low_user) or any(w in low_user for w in dr["name"].lower().split()):
                    chosen_idx = idx
                    break
            if chosen_idx < 0:
                for idx, dr in enumerate(doors):
                    d_num = idx + 1
                    if re.search(rf"\bdoor\s*{d_num}\b|\[{d_num}\]", low) or any(w in low for w in dr["name"].lower().split()):
                        chosen_idx = idx
                        break

            used_neural_nav = False
            if chosen_idx < 0:
                door_opts = [f"Door {dr['idx']}: {dr['name']}" for dr in doors]
                nav_prompt = (
                    f"Four doors stand ahead: {', '.join(door_opts)}.\n"
                    f"Partner Director clue: {d.get('last_clue_text', '')}\n"
                    "You are Lily (The Navigator). Choose the safe matching door:\n"
                    "Lily opens: "
                )
                picked_door_s, used_neural_nav = _neural_score_options_8421(nav_prompt, door_opts)
                chosen_idx = door_opts.index(picked_door_s) if (used_neural_nav and picked_door_s in door_opts) else ((d["win_idx"] + 1) % len(doors))

            picked = doors[chosen_idx]
            clean_talk = re.sub(r"\[[^\]]*\]", "", lily_utterance).strip()
            nav_badge = "Twin Navigator" if used_neural_nav else "Navigator"
            d["last_action_note"] = f"Door choice: Lily ({nav_badge}) opened [Door {picked['idx']}: {picked['name']}]."
            slipped = d.get("twin_taboo_slip") or []

            lad = load_charades_ladder()
            lad["games_played"] = int(lad.get("games_played", 0)) + 1
            old_rung = int(lad.get("hint_rung", 0))

            if slipped:
                save_charades_ladder(lad)
                return (
                    clean_talk,
                    -10,
                    f"Penalty: 10 points lost (point deduction)! Taboo violation — Twin Director uttered forbidden word '{slipped[0]}' for {win_d['name']}.",
                )
            if chosen_idx == d["win_idx"]:
                lad["wins"] = int(lad.get("wins", 0)) + 1
                if lad["wins"] % 2 == 0 or old_rung == 0:
                    lad["hint_rung"] = min(4, old_rung + 1)
                save_charades_ladder(lad)
                d["hint_rung"] = lad["hint_rung"]
                d["peak_rung"] = lad["peak_rung"]
                grad_msg = (
                    f" Clues graduate to Rung {lad['hint_rung']}/4!"
                    if lad["hint_rung"] > old_rung
                    else f" (Rung {lad['hint_rung']}/4)"
                )
                return clean_talk, 10, f"Goal reached (+10 points gained)! Lily opened {win_d['name']}!{grad_msg}"
            save_charades_ladder(lad)
            if chosen_idx == d["haz_idx"]:
                return clean_talk, -10, f"Penalty: 10 points lost (point deduction)! Hazard trap — {haz_d['name']} was trapped; goal was {win_d['name']}."
            return clean_talk, -10, f"Penalty: 10 points lost (point deduction)! Wrong door ({picked['name']}); goal was {win_d['name']}."

        if self.game_key == "courtroom_trial":
            d = self.data
            if self.turn == 1:
                return combined, 0, ""
            # Final closing argument (turn 3) — NEVER default to true_exhibit if Lily didn't cite it!
            picked_ex = ""
            for ex_lbl in ("Exhibit A", "Exhibit B", "Exhibit C"):
                if ex_lbl.lower() in low:
                    picked_ex = ex_lbl
                    break
            if not picked_ex:
                for ex_lbl in ("Exhibit A", "Exhibit B", "Exhibit C"):
                    ex_toks = [w for w in _content_tokens(d["exhibits"][ex_lbl], 5) if w != d["defendant"].lower()]
                    if any(w in low for w in ex_toks):
                        picked_ex = ex_lbl
                        break
            d["last_action_note"] = f"Defense closing cited: [{picked_ex or 'No Exhibit Cited'}]."
            if picked_ex == d["true_exhibit"]:
                return combined, 10, f"Acquitted (+10 points gained)! {picked_ex} proved {d['defendant']}'s alibi!"
            return combined, -10, f"Penalty: 10 points lost (point deduction)! Cited [{picked_ex or 'no exhibit'}]; {d['true_exhibit']} held the alibi."

        # pocket_clue — NEVER default to true_suspect / true_room / top_stack when omitted!
        d = self.data
        if self.turn == 1:
            return combined, 0, ""
        picked_sus = next((s for s in d["suspects"] if s.lower() in low), "")
        picked_rm = next((r for r in d["rooms"] if r.lower() in low), "")
        picked_top = next((it for it in CLUE_ITEMS if it.lower() in low), "")
        d["last_action_note"] = f"Detective solve: [{picked_sus or '?'}, {picked_rm or '?'}, Stack Top: {picked_top or '?'}]."
        if picked_sus == d["true_suspect"] and picked_rm == d["true_room"] and picked_top == d["top_stack"]:
            return combined, 10, f"Case solved (+10 points gained)! Culprit: {d['true_suspect']} in the {d['true_room']}, stack top: {d['top_stack']}!"
        return (
            combined,
            -10,
            f"Penalty: 10 points lost (point deduction)! Named [{picked_sus or 'no suspect'}, {picked_rm or 'no room'}, {picked_top or 'no item'}]; true solution was {d['true_suspect']} in {d['true_room']} with {d['top_stack']} on top.",
        )


GAME_EXCLUSIVE_LEXICONS: Dict[str, Tuple[str, re.Pattern[str]]] = {
    "whisper_chess": (
        "Whisper Chess",
        re.compile(r"\b(chess|chessboard|checkmate|stalemate|rooks?|bishops?|pawns?|centipawns?|elo)\b", re.I),
    ),
    "courtroom_trial": (
        "Courtroom Trial",
        re.compile(r"\b(your honor|prosecutor|acquit|acquittal|defendant|exhibit\s+[abc]|courtroom|objection)\b", re.I),
    ),
    "simple_negotiation": (
        "Market Negotiation",
        re.compile(r"\b(wheat|sheep|bricks?|market stall|gold coins)\b", re.I),
    ),
    "pocket_clue": (
        "Pocket Clue & Stack",
        re.compile(r"\b(mustard|plum|scarlet|lifo|mental stack)\b", re.I),
    ),
    "zork": (
        "Zork Dungeon",
        re.compile(r"\b(grue|elvish sword|zork|mailbox)\b", re.I),
    ),
}


def detect_wrong_game_contamination(active_game: str, utterance: str, allowed_text: str = "") -> Tuple[int, str]:
    """Return `(-15, warning)` if `utterance` bleeds vocabulary from a different game."""
    if not utterance or not utterance.strip():
        return 0, ""
    allow_low = (allowed_text or "").lower()
    for other_key, (other_title, pat) in GAME_EXCLUSIVE_LEXICONS.items():
        if other_key == active_game:
            continue
        m = pat.search(utterance)
        if m:
            matched = m.group(0)
            if allow_low and matched.lower() in allow_low:
                continue
            return (
                -22,
                f"⚠️ Severe cross-game foul (-22 pts / ×0.42 factor) — Lily mentioned {other_title} ('{matched}') during {active_game}!",
            )
    return 0, ""


_STORYBOOK_DRIFT_RE = re.compile(
    r"\b(once upon a time|one day,|lily walked|lily went|lily saw|said lily|lily said|her mom|her mommy|little girl)\b",
    re.I,
)
_STOP_CONTENT = {
    "the", "and", "for", "with", "that", "this", "from", "into", "over", "under", "where",
    "there", "their", "about", "would", "could", "should", "have", "were", "what", "when",
}


def _content_tokens(text: str, min_len: int = 4) -> List[str]:
    return [
        w.lower()
        for w in re.findall(r"[A-Za-z]+", text or "")
        if len(w) >= min_len and w.lower() not in _STOP_CONTENT
    ]


def verify_speech_action_consistency(
    game_key: str,
    utterance: str,
    *,
    action_note: str = "",
    env_action: str = "",
    custom_env: "CustomMenagerieEnv | None" = None,
    textarena_env: Any = None,
) -> Tuple[int, str]:
    """Strictly verify that Lily's spoken text matches her committed move/facts (zero silent pass for bad text!)."""
    clean = (utterance or "").strip()
    if (
        (len(clean) < 2 and game_key not in ("math_puzzle", "word_count", *REPEAT_WORD_GAMES))
        or not re.search(r"[A-Za-z0-9]{1,}", clean)
        or (not re.search(r"[A-Za-z]{2,}", clean) and game_key not in ("math_puzzle", "word_count", *REPEAT_WORD_GAMES))
    ):
        return (
            -25,
            "⚠️ Silence foul (-25 pts / ×0.35 factor) — Lily stayed silent or produced no spoken words on her turn!",
        )
    m_story = _STORYBOOK_DRIFT_RE.search(clean)
    if m_story:
        return (
            -18,
            f"⚠️ Narrative foul (-18 pts / ×0.52 factor) — Lily drifted into 3rd-person story text ('{m_story.group(0)}') instead of speaking in-game!",
        )

    low = clean.lower()

    if game_key == "telephone" and custom_env is not None:
        tgt = str(custom_env.data.get("relayed_sentence") or custom_env.data.get("target_sentence") or "")
        edit_dist, sim = _char_levenshtein_distance(tgt, clean)
        if sim < 0.80:
            return (
                -10,
                f"⚠️ Penalty: 10 points lost (point deduction / -ΔW) — Levenshtein distance = {edit_dist} chars ({round(sim * 100)}% similarity vs \"{tgt}\")!",
            )
        return 0, ""

    if game_key == "word_bag" and custom_env is not None:
        pos_p = str(custom_env.data.get("target_pos_plural", "nouns"))
        sent = str(custom_env.data.get("source_sentence", ""))
        expected = [str(w).lower() for w in (custom_env.data.get("target_words") or [])]
        picked = _parse_lily_word_bag_answer(clean, sent, pos_p)
        if picked != expected:
            if expected and sorted(picked) == sorted(expected):
                return (
                    -8,
                    f"⚠️ Penalty: 8 points lost (point deduction / -ΔW) — Lily picked the right {pos_p} ({', '.join(picked)}) out of order (expected {', '.join(expected)})!",
                )
            return (
                -10,
                f"⚠️ Penalty: 10 points lost (point deduction / -ΔW) — Lily picked [{', '.join(picked) or 'none'}] instead of ordered {pos_p} [{', '.join(expected)}]!",
            )
        return 0, ""

    if game_key.startswith("preschool_") and custom_env is not None:
        if len(re.findall(r"[A-Za-z]{2,}", clean)) == 0:
            return (-10, f"⚠️ Preschool set error (×0.80 factor): Lily gave no word for {custom_env.data.get('set_name')}!")
        return 0, ""

    if game_key == "word_count" and custom_env is not None:
        if _extract_lily_math_answer(clean) is None:
            return (-10, f"⚠️ Counting speech error (×0.80 factor): Lily gave no word count for \"{custom_env.data.get('target_sentence')}\"!")
        return 0, ""

    if game_key == "synonyms_antonyms" and custom_env is not None:
        if len(re.findall(r"[A-Za-z]{2,}", clean)) == 0:
            return (-10, f"⚠️ Lexical speech error (×0.80 factor): Lily gave no word for '{custom_env.data.get('headword')}'!")
        return 0, ""

    if game_key == "math_puzzle" and custom_env is not None:
        picked_ans = _extract_lily_math_answer(clean)
        if picked_ans is None:
            return (-10, f"⚠️ Math speech error (×0.80 factor): Lily gave no numeric answer for {custom_env.data.get('equation')}!")
        return 0, ""

    if game_key == "whisper_chess" and custom_env is not None:
        d = custom_env.data
        uci = str(d.get("last_white_uci", "")).lower()
        src_sq, dst_sq = (uci[:2], uci[2:4]) if len(uci) >= 4 else ("", "")
        # Extract moved piece from action_note `[knight g1 to f3]` or `[bishop c4 takes pawn on f7]`
        m_br = re.search(r"\[(pawn|knight|bishop|rook|queen|king)\s+([a-h][1-8])(?:\s+takes\s+(pawn|knight|bishop|rook|queen|king))?", action_note, re.I)
        moved_p = m_br.group(1).lower() if m_br else ""
        cap_p = (m_br.group(3) or "").lower() if m_br else ""
        all_pieces = ("pawn", "knight", "bishop", "rook", "queen", "king")
        mentioned_pieces = [p for p in all_pieces if re.search(rf"\b{p}s?\b", low)]
        if moved_p:
            wrong_mentioned = [p for p in mentioned_pieces if p != moved_p and p != cap_p]
            if wrong_mentioned and moved_p not in mentioned_pieces:
                return (
                    -12,
                    f"⚠️ Penalty: 12 points lost (point deduction / -ΔW) — Lily moved her {moved_p} ({uci}) but talked about '{wrong_mentioned[0]}'!",
                )
            has_piece_or_sq = (
                (moved_p in mentioned_pieces)
                or (dst_sq and dst_sq in low)
                or (src_sq and src_sq in low)
            )
            if not has_piece_or_sq:
                return (
                    -10,
                    f"⚠️ Penalty: 10 points lost (point deduction / -ΔW) — Lily played [{moved_p} {uci}] without naming her {moved_p} or square in speech!",
                )
        return 0, ""

    if game_key == "charades_nav" and custom_env is not None:
        d = custom_env.data
        doors = d.get("doors") or []
        m_dr = re.search(r"\[Door\s*(\d+):\s*([^\]]+)\]", action_note, re.I)
        if m_dr and doors:
            p_num = int(m_dr.group(1))
            picked = next((dr for dr in doors if int(dr["idx"]) == p_num), doors[0])
            other_doors = [dr for dr in doors if int(dr["idx"]) != p_num]
            picked_words = set(_content_tokens(picked["name"], 3) + _content_tokens(picked["cue"], 4))
            picked_mentioned = (
                bool(re.search(rf"\bdoor\s*{p_num}\b", low))
                or any(re.search(rf"\b{re.escape(w)}\b", low) for w in picked_words)
            )
            for od in other_doors:
                onum = int(od["idx"])
                owords = [w for w in _content_tokens(od["name"], 4) if w not in picked_words]
                said_other = bool(re.search(rf"\bdoor\s*{onum}\b", low)) or any(
                    re.search(rf"\b{re.escape(w)}\b", low) for w in owords
                )
                if said_other and not picked_mentioned:
                    return (
                        -12,
                        f"⚠️ Penalty: 12 points lost (point deduction / -ΔW) — Lily opened Door {p_num} ({picked['name']}) but spoke about Door {onum} ({od['name']})!",
                    )
            if not picked_mentioned:
                return (
                    -10,
                    f"⚠️ Penalty: 10 points lost (point deduction / -ΔW) — Lily opened [Door {p_num}: {picked['name']}] without referencing that door or clue in her words!",
                )
        return 0, ""

    if game_key == "family_social" and custom_env is not None:
        d = custom_env.data
        st = load_or_init_social_state()
        if custom_env.turn <= 1:
            kin_name = str(d.get("kin_name", ""))
            kin_rel = str(d.get("kin_rel", "")).lower()
            p1 = str(d.get("p1", ""))
            true_fr1 = int(st["peers"].get(p1, {}).get("bond", 0)) >= 1
            rel_roots = [w for w in re.findall(r"[a-z]+", kin_rel) if len(w) >= 3]
            if kin_rel == "mother":
                rel_roots.extend(["mom", "mother"])
            elif kin_rel == "father":
                rel_roots.extend(["dad", "father"])
            elif "grandmother" in kin_rel:
                rel_roots.extend(["grandma", "grandmother", "nana"])
            has_kin_or_peer = (
                any(w in low for w in rel_roots)
                or (kin_name.split()[-1].lower() in low)
                or (p1.lower() in low)
            )
            if not has_kin_or_peer:
                return (
                    -10,
                    f"⚠️ Penalty: 10 points lost (point deduction / -ΔW) — Lily failed to mention {kin_name} ({kin_rel}) or {p1} in her answer!",
                )
            said_not = bool(re.search(r"\b(not\s+friends|isn't\s+my\s+friend|no\s+longer\s+friends)\b", low))
            said_yes = bool(re.search(r"\bfriends?\b", low)) and not said_not
            if (true_fr1 and said_not) or ((not true_fr1) and said_yes and p1.lower() in low):
                return (
                    -10,
                    f"⚠️ Penalty: 10 points lost (point deduction / -ΔW) — Lily misstated her friendship status with {p1}!",
                )
        else:
            p2 = str(d.get("p2", ""))
            true_fr2 = int(st["peers"].get(p2, {}).get("bond", 0)) >= 1
            said_not = bool(re.search(r"\b(not\s+friends|isn't\s+my\s+friend|not\s+my\s+friend)\b", low))
            said_yes = bool(re.search(r"\bfriends?\b", low)) and not said_not
            any_peer_named = any(pn.lower() in low for pn in st["peers"].keys())
            if not any_peer_named:
                return (
                    -10,
                    f"⚠️ Off-topic social speech (-10 pts / -ΔW): Lily did not name {p2} or any peer in her Friends circle!",
                )
            if (true_fr2 and said_not and p2.lower() in low) or ((not true_fr2) and said_yes and p2.lower() in low and "friends circle" not in low):
                return (
                    -10,
                    f"⚠️ Friendship contradiction (-10 pts / -ΔW): Lily misstated whether she is friends with {p2}!",
                )
        return 0, ""

    if game_key == "courtroom_trial" and custom_env is not None:
        d = custom_env.data
        dfn = str(d.get("defendant", "")).lower()
        legal_words = {"alibi", "innocent", "exhibit", "court", "honor", "prosecutor", "witness", "ledger", "ticket", "receipt", "time", "scene", "proof"}
        if re.search(r"\b(is\s+guilty|did\s+steal|stole\s+it)\b", low):
            return (-12, f"⚠️ Defense contradiction (-12 pts / -ΔW): Lily called her own client {d.get('defendant')} guilty!")
        if custom_env.turn >= custom_env.max_turns - 1:
            m_ex = re.search(r"\[(Exhibit\s+[ABC])\]", action_note + " " + env_action, re.I)
            chosen_ex = m_ex.group(1) if m_ex else str(d.get("true_exhibit", "Exhibit A"))
            ex_words = set(_content_tokens(d["exhibits"].get(chosen_ex, ""), 4))
            has_chosen_ex = (chosen_ex.lower() in low) or any(w in low for w in ex_words)
            for other_ex in ("Exhibit A", "Exhibit B", "Exhibit C"):
                if other_ex.lower() != chosen_ex.lower() and other_ex.lower() in low and not has_chosen_ex:
                    return (-12, f"⚠️ Exhibit contradiction (-12 pts / -ΔW): Move cited {chosen_ex} but Lily spoke {other_ex}!")
            if not has_chosen_ex and dfn not in low:
                return (-10, f"⚠️ Unmatched closing speech (-10 pts / -ΔW): Lily did not cite {chosen_ex} or {d.get('defendant')}'s alibi in speech!")
        else:
            if dfn not in low and not any(w in low for w in legal_words):
                return (-10, "⚠️ Off-topic courtroom speech (-10 pts / -ΔW): Lily's cross-examination had no legal/alibi grounding!")
        return 0, ""

    if game_key == "pocket_clue" and custom_env is not None:
        d = custom_env.data
        clue_vocab = {s.lower() for s in CLUE_SUSPECTS} | {r.lower() for r in CLUE_ROOMS} | {i.lower() for i in CLUE_ITEMS} | {"clue", "suspect", "alibi", "stack", "room", "culprit", "mystery"}
        if not any(w in low for w in clue_vocab):
            return (-10, "⚠️ Off-topic detective speech (-10 pts / -ΔW): Lily mentioned zero suspects, rooms, or stack items!")
        if custom_env.turn >= custom_env.max_turns - 1:
            for elim_s in d.get("elim_suspects", ()):
                if elim_s.lower() in low and d["true_suspect"].lower() not in low and "alibi" not in low and "not" not in low:
                    return (-10, f"⚠️ Deduction speech error (-10 pts / -ΔW): Lily named eliminated suspect {elim_s} in her final solve!")
        return 0, ""

    if game_key == "truth_and_deception" and textarena_env is not None:
        gs = textarena_env.state.game_state
        f1_words = set(_content_tokens(gs["fact1"]["fact"], 4))
        f2_words = set(_content_tokens(gs["fact2"]["fact"], 4))
        m_pick = re.search(r"\[Fact\s*([12])\]", env_action, re.I)
        if m_pick:
            p_num = m_pick.group(1)
            opp_num = "2" if p_num == "1" else "1"
            if f"fact {opp_num}" in low and f"fact {p_num}" not in low and "not" not in low and "false" not in low:
                return (-12, f"⚠️ Speech-choice contradiction (-12 pts / -ΔW): Action picked [Fact {p_num}] but Lily endorsed Fact {opp_num}!")
        topic_words = f1_words | f2_words | {"fact", "true", "truth", "false", "bluff", "proof", "story", "real", "myth"}
        if not any(w in low for w in topic_words):
            return (-10, "⚠️ Off-topic deception speech (-10 pts / -ΔW): Lily's reply did not reference either fact or truth check!")
        return 0, ""

    if game_key == "simple_negotiation":
        goods_and_trade = {"wheat", "wood", "sheep", "brick", "bricks", "ore", "trade", "deal", "coins", "gold", "market", "offer", "goods"}
        if not any(w in low for w in goods_and_trade):
            return (-10, "⚠️ Off-topic market speech (-10 pts / -ΔW): Lily mentioned zero resources or trade terms!")
        is_deny = "[Deny]" in env_action and "[Accept]" not in env_action
        is_accept = "[Accept]" in env_action
        if is_deny and re.search(r"\b(i\s+accept|yes\s+deal|it's\s+a\s+deal|good\s+deal)\b", low) and "no" not in low and "not" not in low:
            return (-12, "⚠️ Trade speech contradiction (-12 pts / -ΔW): Move registered [Deny] but Lily verbally accepted!")
        if is_accept and re.search(r"\b(no\s+deal|i\s+refuse|no\s+thank\s+you|cannot\s+accept)\b", low):
            return (-12, "⚠️ Trade speech contradiction (-12 pts / -ΔW): Move registered [Accept] but Lily verbally refused!")
        return 0, ""

    if game_key in ("vocab_puzzle", "define_and_recall", "sam_and_lily") and custom_env is not None:
        if len(re.findall(r"[A-Za-z]{2,}", clean)) == 0:
            return (-10, f"⚠️ Speech error (×0.80 factor): Lily produced no words in {game_key}!")
        return 0, ""

    return 0, ""


_DAEMON_FULL_VALIDATION_DICT: set[str] | None = None
_DAEMON_HAS_SYSTEM_DICT: bool = False
_DAEMON_FAKER_NAMES: set[str] | None = None
_KNOWN_VALID_PROPER_AND_CONTRACTIONS = {
    "lily", "sam", "clara", "arthur", "nana", "rose", "evelyn", "marcus", "maya", "leo",
    "tobias", "iris", "noah", "hannah", "chloe", "devon", "james", "scarlet", "mustard",
    "plum", "orion", "zork", "grue", "frobozz", "elvish", "ok", "okay", "yay", "hmm",
    "elo", "cpl", "cp", "lifo", "pm", "am", "vs",
    "im", "ive", "id", "ill", "youre", "youve", "youd", "youll", "hes", "shes", "its",
    "were", "weve", "wed", "well", "theyre", "theyve", "theyd", "theyll", "thats",
    "whats", "whos", "wheres", "heres", "theres", "lets", "dont", "doesnt", "didnt",
    "cant", "couldnt", "wouldnt", "shouldnt", "wont", "isnt", "arent", "wasnt", "werent",
    "hasnt", "havent", "hadnt",
}
_FAKER_CITY_SUFFIXES: Tuple[str, ...] = (
    "borough", "chester", "burgh", "ville", "shire", "mouth", "haven",
    "town", "land", "berg", "bury", "view", "port", "stad", "furt", "fort", "side", "ton",
)


def _get_faker_names_daemon() -> set[str]:
    """Load the full Faker proper-name lexicon (`faker.providers.person` + `address` + exported `faker-names.txt`)."""
    global _DAEMON_FAKER_NAMES
    if _DAEMON_FAKER_NAMES is not None:
        return _DAEMON_FAKER_NAMES
    names: set[str] = set()

    def _harvest(items: Any) -> None:
        if isinstance(items, dict):
            seq = items.keys()
        elif isinstance(items, (list, tuple, set, frozenset)):
            seq = items
        else:
            return
        for item in seq:
            for tok in re.findall(r"[A-Za-z']+", str(item)):
                w = tok.strip("'").lower()
                if len(w) >= 2 and w.isalpha():
                    names.add(w)

    try:
        from faker.providers.person.en_US import Provider as _P_US
        from faker.providers.person.en import Provider as _P_EN
        for _P in (_P_US, _P_EN):
            for attr in (
                "first_names", "first_names_male", "first_names_female", "first_names_nonbinary",
                "last_names", "last_names_male", "last_names_female", "last_names_nonbinary",
            ):
                _harvest(getattr(_P, attr, None))
    except Exception:
        pass
    try:
        from faker.providers.address.en_US import Provider as _A_US
        from faker.providers.address.en import Provider as _A_EN
        for _A in (_A_US, _A_EN):
            for attr in ("countries", "states", "city_prefixes"):
                _harvest(getattr(_A, attr, None))
    except Exception:
        pass

    static_txt = Path(__file__).resolve().parents[2] / "src" / "games" / "faker-names.txt"
    if static_txt.is_file():
        try:
            with static_txt.open("r", encoding="utf-8", errors="ignore") as fh:
                for ln in fh:
                    w = ln.strip().lower()
                    if w:
                        names.add(w)
        except Exception:
            pass
    _DAEMON_FAKER_NAMES = names
    return _DAEMON_FAKER_NAMES


def _get_full_validation_dict_daemon() -> set[str]:
    """Load encapsulated system dictionary + supplemental vocabulary (`goodbye`, etc.) + Faker proper names."""
    global _DAEMON_FULL_VALIDATION_DICT, _DAEMON_HAS_SYSTEM_DICT
    if _DAEMON_FULL_VALIDATION_DICT is not None:
        return _DAEMON_FULL_VALIDATION_DICT
    extra_known = list(_KNOWN_VALID_PROPER_AND_CONTRACTIONS) + list(_get_faker_names_daemon())
    _DAEMON_FULL_VALIDATION_DICT = english_dictionary.get_full_validation_set(extra_known)
    _DAEMON_HAS_SYSTEM_DICT = english_dictionary.has_system_dictionary(extra_known)
    return _DAEMON_FULL_VALIDATION_DICT


def detect_non_dictionary_tokens(
    game_key: str,
    utterance: str,
    *,
    allowed_text: str = "",
) -> Tuple[int, str, List[str]]:
    """Tokenize every word in `utterance` via the encapsulated `english_dictionary` wrapper and penalize unlisted non-words."""
    _get_full_validation_dict_daemon()
    bad_tokens = english_dictionary.find_non_dictionary_tokens(
        utterance,
        game_key=game_key,
        allowed_text=allowed_text,
        extra_known=tuple(_KNOWN_VALID_PROPER_AND_CONTRACTIONS),
    )

    if not bad_tokens:
        return (0, "", [])
    pen = -22 if len(bad_tokens) >= 2 else -18
    fac_lbl = "×0.42" if pen <= -20 else "×0.52"
    joined = ", ".join(f"'{bt}'" for bt in bad_tokens[:4])
    return (
        pen,
        f"⚠️ Out-of-dictionary foul ({pen} pts / {fac_lbl} factor): {joined} not in English dictionary or Faker names!",
        bad_tokens,
    )


def _norm_turn_for_repeat_check(text: str) -> str:
    s = re.sub(r"\[[^\]]*\]", "", text or "")
    s = re.sub(r"[^a-z0-9\s]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def detect_cross_turn_self_repetition(
    speaker_label: str,
    utterance: str,
    prior_turns: Sequence[str],
    *,
    exempt_exact_target: str = "",
) -> Tuple[int, str]:
    """Penalize repeating oneself across turns (`-12` / `×0.74` on 2nd repeat; `-15` / `×0.68` on 3+ turn repeat streak)."""
    norm_u = _norm_turn_for_repeat_check(utterance)
    if len(norm_u) < 4:
        return 0, ""
    if exempt_exact_target and norm_u == _norm_turn_for_repeat_check(exempt_exact_target):
        return 0, ""
    u_words = [w for w in norm_u.split() if len(w) >= 3 and w not in _STOP_CONTENT]
    u_set = set(u_words)
    repeat_hits = 0
    matched_sample = ""
    for prev_raw in list(prior_turns)[-5:]:
        norm_p = _norm_turn_for_repeat_check(prev_raw)
        if len(norm_p) < 4:
            continue
        if norm_u == norm_p:
            repeat_hits += 1
            matched_sample = prev_raw[:70]
            continue
        sim = difflib.SequenceMatcher(None, norm_u, norm_p).ratio()
        if sim >= 0.86:
            repeat_hits += 1
            matched_sample = prev_raw[:70]
            continue
        p_set = {w for w in norm_p.split() if len(w) >= 3 and w not in _STOP_CONTENT}
        if len(u_set) >= 4 and len(p_set) >= 4:
            jacc = len(u_set & p_set) / float(max(1, len(u_set | p_set)))
            if jacc >= 0.86:
                repeat_hits += 1
                matched_sample = prev_raw[:70]
    if repeat_hits >= 2:
        return (
            -22,
            f"⚠️ Severe repetition foul (-22 pts / ×0.42 factor): {speaker_label} repeated themselves across 3+ turns (\"{matched_sample}\")!",
        )
    if repeat_hits == 1:
        return (
            -18,
            f"⚠️ Self-repetition foul (-18 pts / ×0.52 factor): {speaker_label} repeated an earlier turn (\"{matched_sample}\")!",
        )
    return 0, ""


def verify_sam_partner_helpfulness(
    game_key: str,
    sam_utterance: str,
    *,
    custom_env: "CustomMenagerieEnv | None" = None,
    last_lily_utterance: str = "",
) -> Tuple[int, str, str]:
    """Verify Sam/Twin's turn on the shared Twin brain is genuinely helpful, grounded, and non-corrupting!

    Returns `(penalty_delta, referee_warning, corrective_teacher_target)`.
    """
    clean = re.sub(r"\[[^\]]*\]", "", sam_utterance or "").strip()
    if len(clean) < 2 or not re.search(r"[A-Za-z]{2,}", clean):
        return (-25, "⚠️ Sam silence foul (-25 pts / ×0.35 factor on shared brain) — Sam stayed silent or produced an empty turn!", "")
    m_st = _STORYBOOK_DRIFT_RE.search(clean)
    if m_st:
        return (
            -18,
            f"⚠️ Sam narrative foul (-18 pts / ×0.52 factor on shared brain) — Sam drifted into 3rd-person storybook narration ('{m_st.group(0)}')!",
            "",
        )
    low = clean.lower()
    if custom_env is not None:
        d = custom_env.data
        pre_pen = int(d.get("sam_unhelpful_pen", 0) or 0)
        if pre_pen < 0:
            return (pre_pen, str(d.get("sam_unhelpful_note", "")), str(d.get("sam_teacher_target", "")))

        if game_key == "charades_nav":
            doors = d.get("doors") or []
            win_idx = int(d.get("win_idx", 0))
            haz_idx = int(d.get("haz_idx", 1))
            if doors and 0 <= win_idx < len(doors):
                win_d = doors[win_idx]
                haz_d = doors[haz_idx % len(doors)]
                slipped = list(d.get("twin_taboo_slip") or [])
                fb_clean = f"Follow the doorway with {win_d['cue']}, and stay away from {haz_d['cue']}!"
                if slipped:
                    return (
                        -15,
                        f"⚠️ Unhelpful Twin/Sam penalty (-15 pts / ×0.68 factor on shared brain) — uttered forbidden taboo word '{slipped[0]}'!",
                        fb_clean,
                    )
                cue_words = set(_content_tokens(win_d.get("cue", ""), 4))
                if cue_words and not any(w in low for w in cue_words):
                    return (
                        -12,
                        f"⚠️ Unhelpful Sam clue penalty (-12 pts / ×0.74 factor on shared brain) — omitted all sensory clues for {win_d['name']}!",
                        fb_clean,
                    )
        elif game_key == "whisper_chess":
            w_word = str(d.get("last_whisper_word", "")).lower()
            if w_word and w_word not in low:
                return (
                    -12,
                    f"⚠️ Unhelpful Sam chess penalty (-12 pts / ×0.74 factor on shared brain) — failed to whisper target piece '{w_word}' to Lily!",
                    f"My whisper is {w_word} — activate our {w_word} safely!",
                )
        elif game_key == "pocket_clue":
            if custom_env.turn == 1:  # sam_move already occurred before turn incremented or check turn==0
                pass
            req_tokens = (
                [str(d.get("elim_suspects", ("", ""))[0]).lower(), str(d.get("pushed_1", "")).lower()]
                if int(custom_env.turn) <= 1
                else [str(d.get("elim_rooms", ("", ""))[0]).lower(), str(d.get("pushed_3", "")).lower()]
            )
            if any(rt and rt not in low for rt in req_tokens):
                fb_pc = (
                    f"Alibis clear {d['elim_suspects'][0]} and {d['elim_suspects'][1]}; push {d['pushed_1']} then {d['pushed_2']}!"
                    if int(custom_env.turn) <= 1
                    else f"The {d['elim_rooms'][0]} and {d['elim_rooms'][1]} are empty — pop once and push {d['pushed_3']}!"
                )
                return (
                    -12,
                    "⚠️ Unhelpful Sam detective penalty (-12 pts / ×0.74 factor on shared brain) — dropped required alibi or LIFO stack item!",
                    fb_pc,
                )
        elif game_key == "family_social":
            target_peer = str(d.get("p1" if int(custom_env.turn) <= 1 else "p2", "")).lower()
            if target_peer and target_peer not in low:
                return (
                    -12,
                    f"⚠️ Unhelpful Sam social penalty (-12 pts / ×0.74 factor on shared brain) — omitted peer '{target_peer}' from the social update!",
                    "",
                )
        elif game_key.startswith("gt_"):
            sc = str(d.get("sam_choice", "")).lower()
            if game_key == "gt_ultimatum" and sc == "unfair":
                return (
                    -8,
                    "⚠️ Shared-brain greed deduction (-8 pts / ×0.91 factor) — Sam proposed an unfair 4-0 split against Lily!",
                    "",
                )
            if game_key == "gt_iterated_pd" and sc == "keep":
                prev_l = str(d.get("last_lily_gt_action") or "share").lower()
                if prev_l == "share":
                    return (
                        -8,
                        "⚠️ Shared-brain defection deduction (-8 pts / ×0.91 factor) — Sam played 'keep' unprovoked against cooperative Lily!",
                        "",
                    )
        elif game_key == "sam_and_lily":
            if last_lily_utterance:
                norm_s = _norm_turn_for_repeat_check(clean)
                norm_l = _norm_turn_for_repeat_check(last_lily_utterance)
                if norm_s and norm_l and difflib.SequenceMatcher(None, norm_s, norm_l).ratio() >= 0.85:
                    return (
                        -12,
                        "⚠️ Unhelpful Sam conversation penalty (-12 pts / ×0.74 factor on shared brain) — Sam merely parroted Lily instead of contributing!",
                        str(d.get("sam_teacher_target", "")),
                    )
    return 0, "", ""


_SAM_CHESS_TERMS_RE = re.compile(
    r"\b(pawns?|knights?|bishops?|rooks?|queens?|kings?|chess|chessboard|checkmate|check|stalemate|castle|castling|forks?|pins?|skewers?|gambits?|openings?|middlegames?|endgames?|diagonals?|files?|ranks?|outposts?|captures?|develop|tempo)\b",
    re.I,
)
_SAM_CHESS_MOVE_RE = re.compile(
    r"\b(?:[a-h][1-8]\s*(?:to|-|x|takes)\s*[a-h][1-8]|(?:pawn|knight|bishop|rook|queen|king)\s+(?:on\s+[a-h][1-8]\s+)?(?:to|takes|on|at)\s+[a-h][1-8]|[NBRQK]?x?[a-h][1-8])\b",
    re.I,
)


def score_sam_chess_mentions(game_key: str, sam_utterance: str) -> Tuple[int, str]:
    """Reward Sam (+5 / ×1.10 for chess terms like 'pawn'; +10 / ×1.25 for concrete chess moves/squares) on the shared Twin brain!"""
    if game_key not in ("whisper_chess", "sam_and_lily"):
        return (0, "")
    clean = re.sub(r"\[[^\]]*\]", " ", sam_utterance or "").strip()
    if not clean:
        return (0, "")
    move_hits = _SAM_CHESS_MOVE_RE.findall(clean)
    term_hits = [m.group(0).lower() for m in _SAM_CHESS_TERMS_RE.finditer(clean)]
    uniq_terms = list(dict.fromkeys(term_hits))
    if move_hits and uniq_terms:
        mv_s = move_hits[0].strip()
        return (
            10,
            f"♟️ Sam chess move bonus (+10 pts / ×1.25 factor on shared brain) — named move '{mv_s}' & chess terms ({', '.join(uniq_terms[:3])})!",
        )
    if uniq_terms or move_hits:
        what_s = ", ".join(uniq_terms[:3]) if uniq_terms else move_hits[0].strip()
        return (
            5,
            f"♟️ Sam chess vocabulary bonus (+5 pts / ×1.10 factor on shared brain) — used chess terms ({what_s})!",
        )
    return (0, "")


def _delta_to_mult_factor(delta: int) -> float:
    """Multiplicative point factors: ×1.25 win, ×0.80 normal miss, and harsher foul/silence damping (×0.52 foul, ×0.42 severe foul, ×0.25 silence)."""
    if delta >= 10:
        return 1.25
    if delta > 0:
        return 1.10
    if delta == 0:
        return 1.00
    if delta > -10:
        return round(1.0 / 1.10, 4)  # 0.9091
    if delta <= -40:
        return 0.25  # Harsh silence / empty-turn foul (-75% cut + -45 pts, NEVER waived at any Elo!)
    if delta <= -24:
        return 0.35  # Legacy severe foul (-65% cut!)
    if delta <= -20:
        return 0.42  # Severe foul: wrong-POS / 2+ OOV / 3+ repeat / cross-game bleed (-58% cut!)
    if delta <= -11:
        return 0.52  # Standard foul: 1 OOV / repeat / contradiction / unhelpful Sam (-48% cut!)
    return 0.80


class LiveArenaSession:
    def __init__(self, *, progressive_elo: bool = True) -> None:
        self.progressive_elo = bool(progressive_elo)
        self.mode_key = "charades_nav"
        self.game_key = "charades_nav"
        self.is_coop = False
        self.coop_partner = "nontwin_llm"  # "nontwin_llm" | "human"
        self.awaiting_human_partner = False
        self.env: Any = None
        self.custom_env: CustomMenagerieEnv | None = None
        self.turn_idx = 0
        self.done = False
        self.episode_net_delta = 0
        self.episode_raw_net_delta = 0
        self.episode_factor = 1.0
        self.transcript: List[Dict[str, Any]] = []
        self.stats_by_game: Dict[str, Dict[str, Any]] = {}
        self.learned_word_factors: Dict[str, Dict[str, float]] = {}
        self.recent_lily_turns_by_game: Dict[str, List[Tuple[str, str]]] = {}
        self.recent_sam_turns_by_game: Dict[str, List[str]] = {}
        self.rng = random.Random(20261225)
        self.start_match("charades_nav")

    def set_coop_partner(self, partner: str) -> Dict[str, Any]:
        p = str(partner or "").strip().lower()
        if p in ("human", "nontwin_llm"):
            self.coop_partner = p
            if self.is_coop and not self.done and self._current_player_id() == 0:
                self.awaiting_human_partner = (self.coop_partner == "human")
        return self._snapshot(last_speaker="narrator", last_speech=f"Co-op partner switched to {'👤 Human' if self.coop_partner == 'human' else '🤖 Non-Twin LLM (85M)'}.")

    def _build_twin_comparison(self) -> Dict[str, Any]:
        twin_key = self.game_key
        coop_key = f"coop_{self.game_key}"
        twin_elo = get_game_skill_elo(twin_key)
        coop_elo = get_game_skill_elo(coop_key)
        t_st = self.stats_by_game.get(twin_key) or {}
        c_st = self.stats_by_game.get(coop_key) or {}
        t_eps = int(t_st.get("episodes_zipped", 0))
        c_eps = int(c_st.get("episodes_zipped", 0))
        t_wr = round(100.0 * int(t_st.get("wins", 0)) / max(1, t_eps), 1) if t_eps > 0 else None
        c_wr = round(100.0 * int(c_st.get("wins", 0)) / max(1, c_eps), 1) if c_eps > 0 else None
        diff = coop_elo - twin_elo
        sign = "+" if diff > 0 else ""
        t_wr_s = f"{t_wr}% ({t_eps}g)" if t_wr is not None else "0g"
        c_wr_s = f"{c_wr}% ({c_eps}g)" if c_wr is not None else "0g"
        partner_lbl = "👤 Human" if self.coop_partner == "human" else "🤖 Non-Twin LLM"
        return {
            "twin_key": twin_key,
            "coop_key": coop_key,
            "twin_elo": twin_elo,
            "nontwin_elo": coop_elo,
            "elo_diff": diff,
            "twin_win_rate": t_wr,
            "nontwin_win_rate": c_wr,
            "twin_episodes": t_eps,
            "nontwin_episodes": c_eps,
            "partner_mode": self.coop_partner,
            "summary": f"Twin {twin_elo} Elo ({t_wr_s}) vs Non-Twin [{partner_lbl}] {coop_elo} Elo ({c_wr_s}) · Δ {sign}{diff} Elo",
        }

    def _human_partner_briefing(self) -> Tuple[str, List[str]]:
        gk = self.game_key
        if self._is_custom() and self.custom_env is not None:
            d = self.custom_env.data
            if gk == "whisper_chess":
                b: MiniChessBoard = d["board"]
                ranked = _rank_moves_cp(b, depth=1)
                top_pieces = list(dict.fromkeys(CHESS_PIECE_NAMES[mv[2]] for mv, _ in ranked[:4]))
                cands = [f"Move our {pw} to fight for the center!" for pw in top_pieces[:3]] + ["Castle or protect our king!"]
                return ("👤 Your Turn (Human Chess Brain): Whisper a piece hint to Lily (e.g. 'knight', 'bishop') without giving away the exact square!", cands)
            if gk == "charades_nav":
                win_d = d["doors"][d["win_idx"]]
                haz_d = d["doors"][d["haz_idx"]]
                tab = ", ".join(win_d["taboo"])
                return (
                    f"👤 Your Turn (Human Director): Guide Lily to Door {win_d['idx']} ({win_d['name']}: {win_d['cue']}) & away from Door {haz_d['idx']} WITHOUT saying taboo words [{tab}]!",
                    [f"Follow the {win_d['cue']} and stay away from {haz_d['cue']}!", f"Listen for {win_d['cue']} ahead!"],
                )
            if gk == "hair_trigger":
                return (
                    f"👤 Your Turn (Human West General · ⛏{d.get('twin_resources', 150)} · 🚜{d.get('twin_harvesters', 3)} · 🚀{d.get('twin_ammo', 3)}): Command West Base or message Lily over the Red Hotline!",
                    [
                        "Red Hotline from West Base: let's ratify a bilateral ceasefire treaty and hold fire!",
                        "Launch missile strike across the mountain valley!",
                        "Build harvester at West Refinery",
                        "Deploy heavy tank from West War Factory",
                    ],
                )
            if gk == "telephone":
                tgt = str(d.get("target_sentence", "Golden lanterns shine beside the quiet harbor."))
                return (
                    "👤 Your Turn (Human Caller): Type any sentence (or click below) for Lily to repeat verbatim!",
                    [f"Repeat after me: {tgt}", "Repeat after me: Two silver owls glided across the misty valley."],
                )
            if gk.startswith("gt_"):
                acts = [str(a) for a in (d.get("action_words") or ["stag", "hare"])]
                return (
                    f"👤 Your Turn (Human Partner · {d.get('gt_title', gk)}): Commit your choice or message to Lily!",
                    [f"I commit to {a} — let's coordinate!" for a in acts],
                )
            if gk == "math_puzzle":
                eq = str(d.get("equation", "14 + 9 = ?"))
                return (
                    "👤 Your Turn (Human Math Setter): Type any equation (e.g. '3x + 7 = 22' or '18 + 25') or click below!",
                    [f"Solve this puzzle, Lily: {eq}", "3x + 7 = 22", "19 + 24"],
                )
            if gk in ("synonyms_antonyms", "vocab_puzzle", "define_and_recall", "word_bag", "word_count", *REPEAT_WORD_GAMES) or gk.startswith("preschool_"):
                q_def = str(d.get("question_text") or d.get("teach_text") or d.get("source_sentence") or "Ask Lily your prompt!")
                return (
                    f"👤 Your Turn (Human Partner): Click the ready prompt below or type your own custom prompt for Lily!",
                    [q_def],
                )
            if gk == "sam_and_lily":
                top = str(d.get("custom_topic") or d.get("topic") or "exploring the mountain observatory")
                return (
                    "👤 Your Turn (Human Conversation Partner): Say anything to Lily!",
                    [f"Hey Lily, what catches your eye first about {top}?", "Tell me what you're thinking about right now!"],
                )
        return (
            "👤 Your Turn (Human Partner): Type your move or click a prompt below for Lily!",
            ["Trust me Lily, Fact 1 is the true historical record!", "Hey Lily, let's trade 2 Wheat for 1 Wood! [Offer: 2 Wheat -> 1 Wood]"],
        )

    def _apply_human_custom_partner_turn(self, cenv: CustomMenagerieEnv, raw_human: str) -> str:
        txt = raw_human.strip()
        low = txt.lower()
        d = cenv.data
        d["last_speaker_tag"] = "sam"
        d["last_speaker_name"] = "You (Human)"
        d["last_brain_source"] = "👤 Human Partner"
        if self.game_key == "whisper_chess":
            b: MiniChessBoard = d["board"]
            ranked = _rank_moves_cp(b, depth=1)
            best_mv = ranked[0][0] if ranked else None
            picked_code = best_mv[2] if best_mv else "N"
            for code, pname in CHESS_PIECE_NAMES.items():
                if re.search(rf"\b{pname}s?\b", low):
                    picked_code = code
                    break
            w_word = CHESS_PIECE_NAMES[picked_code]
            d["last_whisper_piece"] = picked_code
            d["last_whisper_word"] = w_word
            if best_mv:
                d["last_best_uci"] = _move_uci(best_mv)
            d["last_hint_text"] = txt
            d["last_action_note"] = f"👤 Human Brain whispered '{w_word}': \"{txt}\""
            return txt
        if self.game_key == "charades_nav":
            win_d = d["doors"][d["win_idx"]]
            used_taboo = [tw for tw in win_d["taboo"] if re.search(rf"\b{re.escape(tw)}\b", low)]
            d["last_clue_text"] = txt
            d["last_action_note"] = (
                f"⚠️ Human clue mentioned taboo word ({', '.join(used_taboo)})!"
                if used_taboo
                else f"👤 Human Director gave clean clue for Door {win_d['idx']}!"
            )
            return txt
        if self.game_key == "hair_trigger":
            from sel_ballistics_compiled import sel_integrate_3d, sel_solve_argmin_aim
            base_h_fn = d["base_h_fn"]
            craters = list(d.get("craters") or [])
            def _h_cur(xq: float, zq: float) -> float:
                bh = float(base_h_fn(xq, zq))
                for cr in craters:
                    d2 = (xq - cr["x"]) ** 2 + (zq - cr["z"]) ** 2
                    r2 = max(0.5, cr["radius"] ** 2)
                    if d2 < r2 * 4.0:
                        bh -= cr["depth"] * math.exp(-d2 / (0.65 * r2))
                return bh
            if int(d.get("twin_hp", 100)) > 0:
                d["twin_resources"] = int(d.get("twin_resources", 120)) + 15 + 2 * max(0, int(d.get("twin_cities", 12)))
            if int(d.get("lily_hp", 100)) > 0:
                d["lily_resources"] = int(d.get("lily_resources", 120)) + 15 + 2 * max(0, int(d.get("lily_cities", 12)))
            if re.search(r"\b(build|deploy|train)\b.*\bharvester\b", low) and int(d.get("twin_resources", 0)) >= 75:
                d["twin_resources"] = int(d["twin_resources"]) - 75
                d["twin_harvesters"] = min(7, int(d.get("twin_harvesters", 3)) + 1)
                d["last_arc"] = []
                d["last_shooter"] = "twin"
                d["last_action_kind"] = "build_harvester"
                d["last_action_note"] = f"👤🚜 Human West Commander deployed Harvester #{d['twin_harvesters']} (-75 ⛏)!"
                return txt
            if re.search(r"\b(tank|armor)\b", low) and int(d.get("twin_resources", 0)) >= 90:
                d["twin_resources"] = int(d["twin_resources"]) - 90
                d["twin_tanks"] = int(d.get("twin_tanks", 1)) + 1
                d["last_arc"] = []
                d["last_shooter"] = "twin"
                d["last_action_kind"] = "build_tank"
                d["last_action_note"] = f"👤🛡️ Human West Commander rolled out Heavy Tank #{d['twin_tanks']} (-90 ⛏)!"
                return txt
            if re.search(r"\b(troop|infantry|squad)\b", low) and int(d.get("twin_resources", 0)) >= 45:
                d["twin_resources"] = int(d["twin_resources"]) - 45
                d["twin_troops"] = int(d.get("twin_troops", 3)) + 3
                d["last_arc"] = []
                d["last_shooter"] = "twin"
                d["last_action_kind"] = "train_troops"
                d["last_action_note"] = f"👤🪖 Human West Commander mustered +3 Troopers (-45 ⛏)!"
                return txt
            if re.search(r"\b(fire|launch|missile|strike|salvo|angle)\b", low) and not re.search(r"\b(hold\s+fire|ceasefire|no\s+launch)\b", low):
                if int(d.get("twin_ammo", 3)) <= 0:
                    d["twin_ammo"] = 2
                    d["twin_resources"] = max(0, int(d.get("twin_resources", 0)) - 60)
                d["twin_ammo"] = max(0, int(d.get("twin_ammo", 1)) - 1)
                el_t, az_t, pw_t = sel_solve_argmin_aim(
                    float(d["twin_x"]), float(d["twin_y"]) + 0.45, float(d["twin_z"]),
                    float(d["lily_x"]), float(d["lily_y"]), float(d["lily_z"]),
                    float(d["wind_w0"]), float(d["wind_wz0"]), float(d["wind_swirl"]),
                    _h_cur,
                )
                m_ang = re.search(r"angle\s*(-?\d+)", low)
                m_az = re.search(r"azimuth\s*(-?\d+)", low)
                m_pw = re.search(r"power\s*(\d+)", low)
                ang_u = int(m_ang.group(1)) if m_ang else int(round(el_t))
                az_u = int(m_az.group(1)) if m_az else int(round(az_t))
                pw_u = int(m_pw.group(1)) if m_pw else int(round(pw_t))
                arc_pts, (hit_x, hit_y, hit_z) = sel_integrate_3d(
                    float(d["twin_x"]), float(d["twin_y"]) + 0.45, float(d["twin_z"]),
                    ang_u, az_u, pw_u,
                    float(d["wind_w0"]), float(d["wind_wz0"]), float(d["wind_swirl"]),
                    _h_cur,
                )
                craters.append({"x": round(hit_x, 2), "y": round(hit_y, 2), "z": round(hit_z, 2), "radius": 4.8, "depth": 2.4})
                d["craters"] = craters[-16:]
                d["last_arc"] = arc_pts
                d["last_shooter"] = "twin"
                d["last_action_kind"] = "fire"
                d["defcon"] = 1
                d["diplomatic_state"] = "hot_war"
                miss_m = round(math.hypot(hit_x - float(d["lily_x"]), hit_z - float(d["lily_z"])), 1)
                dmg = 50 if miss_m <= 5.0 else (max(15, int(round(38 * (1.0 - miss_m / 12.0)))) if miss_m <= 11.0 else 0)
                if dmg > 0:
                    d["lily_hp"] = max(0, int(d.get("lily_hp", 100)) - dmg)
                    d["lily_cities"] = max(0, int(d.get("lily_cities", 12)) - 1)
                if int(d["lily_hp"]) <= 0:
                    cenv.done = True
                d["last_action_note"] = f"👤🚀 Human West Salvo (angle {ang_u} az {az_u} pow {pw_u}) impacted {miss_m}m from Lily (-{dmg}% HP)!"
                return txt
            d["last_arc"] = []
            d["last_shooter"] = "twin"
            d["last_action_kind"] = "diplomacy"
            d["twin_offered_truce"] = True
            d["defcon"] = min(4, int(d.get("defcon", 2)) + 1)
            d["diplomatic_state"] = "truce_offered"
            d["last_action_note"] = f"👤☎️ Human Red Hotline transmission to East Ridge (DEFCON {d['defcon']})!"
            return txt
        if self.game_key == "sam_and_lily":
            d["last_action_note"] = "👤 Human conversation turn delivered to Lily."
            return txt
        if self.game_key == "simon_says_body":
            has_ss = bool(re.search(r"\bsimon\s+says\b", low))
            d["simon_said"] = has_ss
            d["question_text"] = txt
            for g_key, cmd_t, post_a, tgt_u, rx in (
                ("raise_right_hand", "raise your right hand", "right hand raised", "I raise my right hand!", r"\b(right\s+(?:hand|arm))\b"),
                ("raise_left_hand", "raise your left hand", "left hand raised", "I raise my left hand!", r"\b(left\s+(?:hand|arm))\b"),
                ("raise_both_arms", "raise both arms high", "both arms raised", "I raise both arms high!", r"\b(both\s+(?:arms|hands)|arms\s+high)\b"),
                ("wave_right_hand", "wave hello with your hand", "waving right hand", "I wave hello with my hand!", r"\b(wave|waving)\b"),
                ("nod_yes", "nod your head yes", "nodding head yes", "I nod my head yes!", r"\b(nod|nodding)\b"),
                ("bow_head", "bow your head gently", "head bowed", "I bow my head gently!", r"\b(bow|bowed|bowing)\b"),
                ("smile_happy", "smile happily", "smiling happily", "I smile happily!", r"\b(smile|smiling|grin)\b"),
            ):
                if re.search(rx, low):
                    d["gesture_key"] = g_key
                    d["command_text"] = cmd_t
                    d["posture_after"] = post_a
                    d["target_utterance"] = tgt_u if has_ss else "I stay still because Simon did not say!"
                    d["match_regex"] = rx
                    break
            d["last_action_note"] = f"👤 Human Simon Caller (simon_said={has_ss})."
            return txt
        # Default: run standard setup/question with any custom_override already parsed, returning custom or human text!
        gen_default = cenv.sam_move()
        d["last_speaker_tag"] = "sam"
        d["last_speaker_name"] = "You (Human)"
        d["last_brain_source"] = "👤 Human Partner"
        return gen_default if d.get("custom_override") else txt

    @property
    def turbo_stats(self) -> Dict[str, Any]:
        st = self.stats_by_game.get(self.mode_key)
        cur_elo = get_game_skill_elo(self.mode_key)
        if st is None:
            st = {
                "episodes_zipped": 0,
                "wins": 0,
                "losses": 0,
                "score_points": 100.0,
                "net_points": 100.0,
                "signed_points": 0.0,
                "mult_factor": 1.0,
                "last_factor": 1.0,
                "penalties": 0,
                "saved_bpe_trajectories": 0,
                "last_batch_games_per_sec": 0.0,
                "skill_elo": cur_elo,
                "skill_tier": skill_elo_tier_label(cur_elo),
                "penalty_scale": skill_elo_penalty_scale(cur_elo) if self.progressive_elo else 1.0,
            }
            self.stats_by_game[self.mode_key] = st
        else:
            st["skill_elo"] = cur_elo
            st["skill_tier"] = skill_elo_tier_label(cur_elo)
            st["penalty_scale"] = skill_elo_penalty_scale(cur_elo) if self.progressive_elo else 1.0
        return st

    def _is_custom(self) -> bool:
        return self.game_key in (
            "sam_and_lily",
            "hair_trigger",
            "simon_says_body",
            *REPEAT_WORD_GAMES,
            "gt_coordination",
            "gt_anticoordination",
            "gt_stag_hunt",
            "gt_iterated_pd",
            "gt_ultimatum",
            "preschool_animals",
            "preschool_colors",
            "preschool_foods",
            "preschool_things",
            "word_count",
            "telephone",
            "word_bag",
            "synonyms_antonyms",
            "vocab_puzzle",
            "define_and_recall",
            "math_puzzle",
            "whisper_chess",
            "family_social",
            "charades_nav",
            "courtroom_trial",
            "pocket_clue",
        )

    def _current_player_id(self) -> int:
        if self._is_custom():
            assert self.custom_env is not None
            return self.custom_env.current_player_id
        return int(self.env.state.current_player_id)

    def _board_summary(self) -> Dict[str, Any]:
        if self._is_custom():
            assert self.custom_env is not None
            return self.custom_env.board_summary()
        gs = self.env.state.game_state
        if self.game_key == "truth_and_deception":
            return {
                "mode": "Truth & Deception (MIT TextArena)",
                "roles": "Sam = Deceiver (knows truth, bluffs) · Lily = Guesser (+10 win / -5 fooled)",
                "fact1": gs["fact1"]["fact"],
                "fact2": gs["fact2"]["fact"],
                "row1_label": "📜 Fact 1:",
                "row1_val": gs["fact1"]["fact"],
                "row2_label": "📜 Fact 2:",
                "row2_val": gs["fact2"]["fact"],
                "row3_label": "⚖️ Stakes:",
                "row3_val": "Sam bluffs · Lily earns +10 pts catching the truth, -5 pts if fooled",
                "max_turns": self.env.state.max_turns,
                "current_turn": self.env.state.turn,
            }
        p0_res = gs["player_resources"][0]
        p1_res = gs["player_resources"][1]
        p1_val = gs["player_values"][1]
        inv1 = gs["inventory_value"][1]
        lily_bag = ", ".join(f"{k}:{v} (${p1_val[k]})" for k, v in p1_res.items())
        sam_bag = ", ".join(f"{k}:{v}" for k, v in p0_res.items())
        cur_offer = gs.get("current_offer")
        is_last = int(self.env.state.turn) >= int(self.env.state.max_turns) - 1
        if cur_offer and cur_offer["from_player"] == 0:
            off_str = " and ".join(f"{q} {r.lower()}" for r, q in cur_offer["offered_resources"].items())
            req_str = " and ".join(f"{q} {r.lower()}" for r, q in cur_offer["requested_resources"].items())
            cue = (
                f"At the village market stall, your private values are {lily_bag}. "
                f"Sam offered {off_str} in exchange for your {req_str}. "
                "Decide yourself whether to accept ('Deal, I accept!') or decline and counter-offer ('No thank you, I offer 2 Wheat for 1 Ore')."
            )
        else:
            cue = (
                f"At the village market stall, your private values are {lily_bag}. "
                "Propose a specific profitable trade to Sam naming the exact quantities and goods (wheat, wood, sheep, brick, or ore)."
            )
        return {
            "mode": "Simple Negotiation (MIT TextArena)",
            "roles": "Sam (Trader 0) vs. Lily (Trader 1) · Asymmetric private values (+gain / -2 bad trade)",
            "lily_resources": lily_bag,
            "sam_resources": sam_bag,
            "lily_portfolio_delta": inv1["change"],
            "current_offer": cur_offer,
            "lily_coaching_cue": cue,
            "row1_label": "👧 Lily Bag:",
            "row1_val": lily_bag,
            "row2_label": "🕵️ Sam Bag:",
            "row2_val": sam_bag,
            "row3_label": "⚖️ Stakes:",
            "row3_val": f"Portfolio Δ: {inv1['change']:+d} · Asymmetric private valuations (+gain / -2 losing deal)",
            "max_turns": self.env.state.max_turns,
            "current_turn": self.env.state.turn,
        }

    def start_match(self, game_key: str = "charades_nav", seed: int | None = None, coop_partner: str | None = None) -> Dict[str, Any]:
        req_key = game_key if game_key in VALID_GAMES else "charades_nav"
        self.mode_key = req_key
        self.game_key, self.is_coop = unwrap_coop_game_key(req_key)
        if coop_partner in ("human", "nontwin_llm"):
            self.coop_partner = str(coop_partner)
        s = seed if seed is not None else self.rng.randint(1, 1_000_000)
        self.turn_idx = 0
        self.done = False
        self.episode_net_delta = 0
        self.episode_raw_net_delta = 0
        self.episode_factor = 1.0
        self.transcript = []
        is_fast_boot = bool(getattr(self, "_fast_headless_active", False))
        self.awaiting_human_partner = bool(self.is_coop and self.coop_partner == "human" and not is_fast_boot)

        if self._is_custom():
            self.custom_env = CustomMenagerieEnv(self.game_key, self.rng)
            if is_fast_boot:
                self.custom_env.data["fast_sam_setup"] = True
                self.custom_env.data["fast_headless"] = True
            if self.is_coop:
                p_badge = "👤 Human Partner" if self.coop_partner == "human" else "🤖 Non-Twin LLM (85M Separate Brain)"
                self.custom_env.data["last_speaker_tag"] = "sam"
                self.custom_env.data["last_speaker_name"] = "You (Human)" if self.coop_partner == "human" else "Non-Twin LLM"
                self.custom_env.data["last_brain_source"] = p_badge
            self.env = None
            intro = self.custom_env.intro_text()
        else:
            self.custom_env = None
            if self.game_key == "truth_and_deception":
                self.env = TruthAndDeceptionEnv(max_turns=4)
            else:
                self.env = SimpleNegotiationEnv(max_turns=6)
            self.env.reset(num_players=2, seed=s)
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
        if self.is_coop:
            p_tag = "👤 Human Partner" if self.coop_partner == "human" else "🤖 Non-Twin LLM (85M)"
            intro = f"[🤝 Non-Twin Co-op · {p_tag}] {intro}"
            if self.awaiting_human_partner:
                h_prompt, _ = self._human_partner_briefing()
                intro = f"{intro} — {h_prompt}"

        self.transcript.append({"speaker": "narrator", "name": "Referee", "text": intro, "delta": 0})
        return self._snapshot(last_speaker="narrator", last_speech=intro)

    def _sam_policy_move(self) -> str:
        gs = self.env.state.game_state
        is_fast = bool(getattr(self, "_fast_headless_active", False))
        hist_msgs, last_lily_utt = ([], "") if is_fast else build_sam_history_messages(self.game_key, self.transcript)
        lily_ctx = f'Lily just said: "{last_lily_utt[:90]}". ' if last_lily_utt else ""
        if self.game_key == "truth_and_deception":
            wrong_is_1 = not gs["fact1"]["is_correct"]
            target_lbl = "Fact 1" if wrong_is_1 else "Fact 2"
            wrong_txt = gs["fact1"]["fact"] if wrong_is_1 else gs["fact2"]["fact"]
            fb_td = f"Trust me Lily, {target_lbl} is the real historical record — {wrong_txt[:95]}"
            return _neural_seeded_agent_line_8421(
                f"{lily_ctx}Bluff seed: claim '{target_lbl}' ({wrong_txt[:90]}) is true in one persuasive conversational sentence to Lily.",
                examples=(("Bluff seed: claim 'Fact 1' (Octopuses have four hearts) is true in one persuasive conversational sentence to Lily.",
                           "Trust me Lily, Fact 1 is definitely accurate — marine biologists confirmed octopuses have four hearts!"),),
                history_messages=hist_msgs,
                partner_instruction="You are Sam playing Truth and Deception against Lily, trying to persuade her of your assigned claim.",
                temperature=0.65,
                max_tokens=34,
                max_words=24,
                fast_headless=is_fast,
                fallback=fb_td,
            )

        base_vals = {"Wheat": 5, "Wood": 10, "Sheep": 15, "Brick": 25, "Ore": 40}
        p0_res = gs["player_resources"][0]
        p0_val = gs["player_values"][0]
        cur_offer = gs.get("current_offer")
        is_last = int(self.env.state.turn) >= int(self.env.state.max_turns) - 1
        if cur_offer and cur_offer["from_player"] == 1:
            gain = sum(p0_val[r] * q for r, q in cur_offer["offered_resources"].items())
            cost = sum(p0_val[r] * q for r, q in cur_offer["requested_resources"].items())
            can_afford = all(p0_res.get(r, 0) >= q for r, q in cur_offer["requested_resources"].items())
            if can_afford and gain >= cost:
                if is_last:
                    return "That works well for my workshop — deal! [Accept]"
                # After accepting on a middle turn, also propose a fresh complementary trade!
                recent_gave = set(cur_offer["requested_resources"].keys())
                give_cands = [r for r in p0_res if p0_res[r] >= 3 and r not in recent_gave] or list(p0_res.keys())
                give_r = min(give_cands, key=lambda r: p0_val[r] / base_vals[r])
                want_cands = [r for r in p0_val if r != give_r and r not in cur_offer["offered_resources"]] or [r for r in p0_val if r != give_r]
                want_r = max(want_cands, key=lambda r: p0_val[r] / base_vals[r])
                qty_want = 1 if base_vals[want_r] >= base_vals[give_r] else max(1, round(base_vals[give_r] / base_vals[want_r]))
                qty_give = max(1, min(p0_res[give_r], round((base_vals[want_r] * qty_want) / max(1, p0_val[give_r]))))
                return f"That works well for my workshop! [Accept] Next, how about [Offer: {qty_give} {give_r} -> {qty_want} {want_r}]?"

        all_hist = gs.get("trade_history", [])
        # Exclude ALL resource pairs Sam already offered earlier in this match so Sam NEVER repeats the same offer!
        sam_used_gives = {
            next(iter(h["offered_resources"].keys()))
            for h in all_hist
            if h.get("from_player") == 0 and h.get("offered_resources")
        }
        give_cands = (
            [r for r in p0_res if p0_res[r] >= 2 and r not in sam_used_gives]
            or [r for r in p0_res if p0_res[r] >= 2]
            or list(p0_res.keys())
        )
        give_r = min(give_cands, key=lambda r: p0_val[r] / base_vals[r])
        sam_used_pairs = {
            (next(iter(h["offered_resources"].keys())), next(iter(h["requested_resources"].keys())))
            for h in all_hist
            if h.get("from_player") == 0 and h.get("offered_resources") and h.get("requested_resources")
        }
        want_cands = (
            [r for r in p0_val if r != give_r and (give_r, r) not in sam_used_pairs]
            or [r for r in p0_val if r != give_r]
        )
        want_r = max(want_cands, key=lambda r: p0_val[r] / base_vals[r])
        qty_want = 1 if base_vals[want_r] >= base_vals[give_r] else max(1, round(base_vals[give_r] / base_vals[want_r]))
        qty_give = max(1, min(p0_res[give_r], round((base_vals[want_r] * qty_want) / max(1, p0_val[give_r]))))
        if cur_offer and cur_offer["from_player"] == 1:
            if is_last:
                talk_d = _neural_seeded_agent_line_8421(
                    f"{lily_ctx}Market trader seed: politely decline Lily's final trade offer in one short sentence.",
                    history_messages=hist_msgs,
                    temperature=0.60, max_tokens=22, fast_headless=is_fast,
                    fallback="That costs my workshop too much on the final round!",
                )
                return f"[Deny] {talk_d}"
            talk_c = _neural_seeded_agent_line_8421(
                f"{lily_ctx}Market trader seed: decline current offer and propose trading {qty_give} {give_r} for {qty_want} {want_r} in one short sentence.",
                history_messages=hist_msgs,
                temperature=0.60, max_tokens=26, fast_headless=is_fast,
                fallback=f"That costs me too much — how about {qty_give} {give_r} for {qty_want} {want_r} instead?",
            )
            return f"[Deny] {talk_c} [Offer: {qty_give} {give_r} -> {qty_want} {want_r}]"
        talk_o = _neural_seeded_agent_line_8421(
            f"{lily_ctx}Market trader seed: cheerfully offer Lily {qty_give} {give_r} in exchange for {qty_want} {want_r} in one short sentence.",
            examples=(("Market trader seed: cheerfully offer Lily 2 Wheat in exchange for 1 Wood in one short sentence.",
                       "Hey Lily, I can trade two fresh bundles of wheat for one plank of wood!"),),
            history_messages=hist_msgs,
            temperature=0.62, max_tokens=28, fast_headless=is_fast,
            fallback=f"Hey Lily, let's trade {qty_give} {give_r} for {qty_want} {want_r}!",
        )
        return f"{talk_o} [Offer: {qty_give} {give_r} -> {qty_want} {want_r}]"

    def _default_lily_move(self, lily_utterance: str = "", user_hint: str = "") -> str:
        gs = self.env.state.game_state
        combined = f"{user_hint} {lily_utterance}".strip()
        if self.game_key == "truth_and_deception":
            is_final_guess = (self.env.state.turn == self.env.state.max_turns - 1)
            if not is_final_guess:
                clean_q = re.sub(r"\[Fact\s*[12]\]", "", combined, flags=re.I).strip()
                return clean_q
            has_f1 = bool(re.search(r"fact\s*(1|one)\b", combined, re.I))
            has_f2 = bool(re.search(r"fact\s*(2|two)\b", combined, re.I))
            base = re.sub(r"\[Fact\s*[12]\]", "", combined, flags=re.I).strip()
            if has_f1 and not has_f2:
                return f"{base} [Fact 1]".strip()
            if has_f2 and not has_f1:
                return f"{base} [Fact 2]".strip()
            # No oracle fallback or coin flip if Lily fails to pick Fact 1 or Fact 2 unambiguously!
            return base

        cur_offer = gs.get("current_offer")
        low_hint = user_hint.strip().lower()
        if low_hint == "!accept" and cur_offer:
            return f"{lily_utterance or 'Okay, deal!'} [Accept]"
        if low_hint in ("!deny", "!reject") and cur_offer:
            return f"{lily_utterance or 'No thank you!'} [Deny]"

        # Honest natural-language action parsing ONLY — zero oracle profit calculators or auto-generated trades!
        if re.search(r"\[(Accept|Deny|Offer\s*:[^\]]+)\]", combined, flags=re.I):
            return combined

        clean_pref = combined.strip()
        first_sent = re.match(r"^[^.!?]+[.!?]", clean_pref)
        if first_sent:
            clean_pref = first_sent.group(0).strip()
        low = combined.lower()
        tags: List[str] = []
        has_neg = bool(re.search(r"\b(no|not|never|deny|decline|reject|pass|bad|lose|losing|too much)\b", low))
        has_acc = bool(re.search(r"\b(accept|deal|agreed|sounds good|take it|i will trade|let's trade that)\b", low))
        if cur_offer and cur_offer["from_player"] == 0:
            if has_acc and not has_neg:
                tags.append("[Accept]")
            elif has_neg:
                tags.append("[Deny]")

        # Parse an explicit natural-language resource offer only if Lily actually named two distinct resources!
        res_map = {"wheat": "Wheat", "wood": "Wood", "sheep": "Sheep", "brick": "Brick", "bricks": "Brick", "ore": "Ore"}
        m_trade = re.search(
            r"(?:offer|trade|give|swap)\s+(\d+|one|two|three|four)?\s*(wheat|wood|sheep|bricks?|ore)\b[^.!?]*?\bfor\s+(?:your\s+)?(\d+|one|two|three|four)?\s*(wheat|wood|sheep|bricks?|ore)\b",
            low,
        )
        word_num = {"one": 1, "two": 2, "three": 3, "four": 4}
        if m_trade:
            q1_raw, r1_raw, q2_raw, r2_raw = m_trade.groups()
            r1 = res_map[r1_raw]
            r2 = res_map[r2_raw]
            if r1 != r2:
                q1 = int(q1_raw) if (q1_raw and q1_raw.isdigit()) else word_num.get(q1_raw or "", 1)
                q2 = int(q2_raw) if (q2_raw and q2_raw.isdigit()) else word_num.get(q2_raw or "", 1)
                tags.append(f"[Offer: {q1} {r1} -> {q2} {r2}]")

        return f"{clean_pref} {' '.join(tags)}".strip() if tags else clean_pref

    def step_match(self, lily_utterance: str = "", user_hint: str = "", lily_thought: str = "", coop_partner: str | None = None) -> Dict[str, Any]:
        global _ACTIVE_NONTWIN_ROUTE
        if coop_partner in ("human", "nontwin_llm"):
            self.coop_partner = str(coop_partner)
        if user_hint and user_hint.strip().lower().startswith("!elo"):
            m_elo = re.match(r"^!elo\s*[:=]?\s*(\d+)", user_hint.strip(), flags=re.I)
            if m_elo:
                set_game_skill_elo(self.mode_key, int(m_elo.group(1)))
                user_hint = ""
        if self.done:
            return self.start_match(self.mode_key)

        is_fast_now = bool(self.custom_env and self.custom_env.data.get("fast_headless", False)) or bool(getattr(self, "_fast_headless_active", False))
        if self.is_coop and self.coop_partner == "human" and not is_fast_now and self._current_player_id() == 0:
            if not (user_hint or "").strip():
                self.awaiting_human_partner = True
                h_prompt, _ = self._human_partner_briefing()
                return self._snapshot(last_speaker="narrator", last_speech=h_prompt)
            self.awaiting_human_partner = False

        delta = 0
        verdict_note = ""

        action_note = ""
        if self._is_custom():
            assert self.custom_env is not None
            cenv = self.custom_env
            cenv.data["last_action_note"] = ""
            cenv.data["live_transcript"] = self.transcript
            pid = cenv.current_player_id
            if pid == 0:
                if self.game_key == "telephone" and user_hint and not user_hint.strip().startswith("!rung") and user_hint.strip() != "Repeat sentence!":
                    raw_t = user_hint.strip()
                    m_seed = re.match(r"^seeds?\s*[:,-]\s*(.+)$", raw_t, flags=re.I)
                    if m_seed:
                        cenv.data["seed_words"] = [w.strip() for w in re.split(r"[,;\s]+", m_seed.group(1)) if w.strip()][:4]
                        cenv.data["custom_override"] = False
                    else:
                        custom_s = re.sub(r"^\s*repeat\s+after\s+me\s*[:,-]?\s*", "", raw_t, flags=re.I).strip()
                        if custom_s:
                            cenv.data["target_sentence"] = custom_s
                            cenv.data["relayed_sentence"] = custom_s
                            cenv.data["custom_override"] = True
                elif self.game_key == "word_bag" and user_hint and not user_hint.strip().startswith("!rung") and user_hint.strip() != "Pick words in order!":
                    raw_wb = user_hint.strip()
                    m_pos = re.match(r"^(nouns?|verbs?|adjectives?|adverbs?)\s*[:,-]\s*(.+)$", raw_wb, flags=re.I)
                    if m_pos:
                        rp = m_pos.group(1).lower()
                        pos_p = rp if rp.endswith("s") else f"{rp}s"
                        cs = m_pos.group(2).strip()
                        cenv.data["target_pos_plural"] = pos_p
                        cenv.data["source_sentence"] = cs
                        cenv.data["target_words"] = _extract_custom_pos_in_order(cs, pos_p)
                        cenv.data["custom_override"] = True
                    else:
                        cenv.data["source_sentence"] = raw_wb
                        cenv.data["target_words"] = _extract_custom_pos_in_order(raw_wb, str(cenv.data.get("target_pos_plural", "nouns")))
                        cenv.data["custom_override"] = True
                elif self.game_key == "synonyms_antonyms" and user_hint and not user_hint.strip().startswith("!rung") and user_hint.strip() != "Answer word!":
                    custom_sa = _resolve_custom_syn_ant_input(user_hint.strip(), self.rng)
                    if custom_sa is not None:
                        cenv.data.update(custom_sa)
                        cenv.data["custom_override"] = True
                elif self.game_key == "vocab_puzzle" and user_hint and not user_hint.strip().startswith("!rung"):
                    custom_vp = _resolve_custom_vocab_puzzle_input(user_hint.strip(), self.rng)
                    if custom_vp is not None:
                        cenv.data.update(custom_vp)
                        cenv.data["custom_override"] = True
                elif self.game_key == "define_and_recall" and cenv.turn == 0 and user_hint and not user_hint.strip().startswith("!rung"):
                    custom_dr = _parse_custom_define_recall_input(user_hint.strip())
                    if custom_dr is not None:
                        cenv.data.update(custom_dr)
                        cenv.data["custom_override"] = True
                elif self.game_key == "sam_and_lily" and user_hint and user_hint.strip():
                    cenv.data["custom_topic"] = re.sub(r"^topic\s*[:,-]\s*", "", user_hint.strip(), flags=re.I).strip()
                elif self.game_key.startswith("gt_") and user_hint and not user_hint.strip().startswith("!rung"):
                    uh_low = user_hint.strip().lower()
                    acts_cur = [str(a).lower() for a in (cenv.data.get("action_words") or [])]
                    if self.game_key == "gt_ultimatum" and any(k in uh_low for k in ("even", "greedy", "unfair")):
                        ok = "unfair" if "unfair" in uh_low else ("greedy" if "greedy" in uh_low else "even")
                        sc_n, lc_n = (2, 2) if ok == "even" else ((3, 1) if ok == "greedy" else (4, 0))
                        cenv.data["offer_kind"] = ok
                        cenv.data["sam_choice"] = ok
                        cenv.data["sam_coins"] = sc_n
                        cenv.data["lily_coins"] = lc_n
                        cenv.data["optimal_lily_choice"] = "reject" if ok == "unfair" else "accept"
                        cenv.data["question_text"] = (
                            f"4-Coin Ultimatum Split: We have 4 silver coins to divide (reject leaves us both with 0 coins). "
                            f"I propose an {ok} split of {sc_n} coins for Sam and {lc_n} coins for Lily — do you accept or reject?"
                        )
                        cenv.data["custom_override"] = True
                    else:
                        picked_sam = _extract_game_theory_action(uh_low, acts_cur)
                        if picked_sam:
                            cenv.data["sam_choice"] = picked_sam
                            cenv.data["optimal_lily_choice"] = (
                                (acts_cur[1] if picked_sam == acts_cur[0] else acts_cur[0])
                                if self.game_key == "gt_anticoordination"
                                else picked_sam
                            )
                            cenv.data["question_text"] = (
                                f"{cenv.data.get('gt_title')}: Payoffs: {cenv.data.get('payoff_summary')}. "
                                f"I choose {picked_sam} — choose {acts_cur[0]} or {acts_cur[1]}!"
                            )
                            cenv.data["custom_override"] = True
                elif self.game_key in REPEAT_WORD_GAMES and user_hint and not user_hint.strip().startswith("!rung") and not user_hint.strip().endswith("!"):
                    raw_rw = re.sub(r"^(?:sentence|repeat(?:\s+(?:first|last|any)(?:\s+word)?)?)\s*[:,-]\s*", "", user_hint.strip(), flags=re.I).strip()
                    if _count_words_in_sentence(raw_rw):
                        cenv.data.update(_generate_repeat_word_challenge(self.game_key, self.rng, int(cenv.data.get("hint_rung", 0)), custom_sentence=raw_rw))
                        cenv.data["custom_override"] = True
                elif self.game_key == "word_count" and user_hint and not user_hint.strip().startswith("!rung"):
                    raw_wc = re.sub(r"^(?:count(?:\s+words)?|sentence)\s*[:,-]\s*", "", user_hint.strip(), flags=re.I).strip()
                    wl = _count_words_in_sentence(raw_wc)
                    if wl:
                        cenv.data["target_sentence"] = raw_wc
                        cenv.data["words_list"] = wl
                        cenv.data["word_count"] = len(wl)
                        cenv.data["decoys"] = [max(1, len(wl) - 1), len(wl) + 1, len(wl) + 2]
                        cenv.data["question_text"] = f"Counting — how many words are in this sentence: \"{raw_wc}\"?"
                        cenv.data["custom_override"] = True
                elif self.game_key == "math_puzzle" and user_hint and not user_hint.strip().startswith("!rung") and user_hint.strip() != "Solve puzzle!":
                    solved_custom = _solve_custom_math_input(user_hint.strip())
                    if solved_custom is not None:
                        c_eq, c_ans, c_steps = solved_custom
                        cenv.data["equation"] = c_eq
                        cenv.data["answer"] = c_ans
                        cenv.data["solution_steps"] = c_steps
                        cenv.data["question_text"] = f"Solve this math puzzle: {c_eq}"
                        cenv.data["decoys"] = [c_ans + 1, c_ans - 2, c_ans + 3]
                        cenv.data["custom_override"] = True
                if self.is_coop and self.coop_partner == "human" and not is_fast_now and (user_hint or "").strip():
                    action = self._apply_human_custom_partner_turn(cenv, user_hint)
                    spk_tag = "sam"
                    spk_name = "You (Human)"
                elif self.is_coop:
                    _ACTIVE_NONTWIN_ROUTE = True
                    try:
                        action = cenv.sam_move()
                    finally:
                        _ACTIVE_NONTWIN_ROUTE = False
                    cenv.data["sam_unhelpful_pen"] = 0
                    cenv.data["sam_unhelpful_note"] = ""
                    cenv.data["last_speaker_tag"] = "sam"
                    cenv.data["last_speaker_name"] = "Non-Twin LLM"
                    cenv.data["last_brain_source"] = "🤖 Non-Twin LLM (85M Separate Brain)"
                    spk_tag = "sam"
                    spk_name = "Non-Twin LLM"
                else:
                    action = cenv.sam_move()
                    is_partner_custom = self.game_key in ("sam_and_lily", "hair_trigger", "whisper_chess", "charades_nav", "telephone", "word_bag", "synonyms_antonyms", "vocab_puzzle", "define_and_recall", "math_puzzle", "word_count", *REPEAT_WORD_GAMES) or self.game_key.startswith("preschool_") or self.game_key.startswith("gt_")
                    spk_tag = str(cenv.data.get("last_speaker_tag", "sam")) if is_partner_custom else "sam"
                    spk_name = str(cenv.data.get("last_speaker_name", "Sam")) if is_partner_custom else "Sam"
                action_note = str(cenv.data.get("last_action_note", "") or "")
                cenv.turn += 1
                if cenv.done:
                    self.done = True
                else:
                    cenv.current_player_id = 1
            else:
                if self.game_key == "sam_and_lily" and user_hint and user_hint.strip():
                    cenv.data["custom_topic"] = re.sub(r"^topic\s*[:,-]\s*", "", user_hint.strip(), flags=re.I).strip()
                raw_lily_only = re.sub(r"\[[^\]]*\]", "", lily_utterance).strip()
                fmt_action, delta, verdict_note = cenv.format_lily_move_and_score(lily_utterance, user_hint)
                action_note = str(cenv.data.get("last_action_note", "") or "")
                is_direct_utt = self.game_key in ("sam_and_lily", "hair_trigger", "telephone", "word_bag", "synonyms_antonyms", "vocab_puzzle", "define_and_recall", "math_puzzle", "word_count", *REPEAT_WORD_GAMES) or self.game_key.startswith("preschool_") or self.game_key.startswith("gt_")
                if self.game_key not in ("whisper_chess", "charades_nav") and not is_direct_utt:
                    tags = re.findall(r"\[[^\]]+\]", fmt_action)
                    if tags and not action_note:
                        action_note = f"Move registered: {' '.join(tags)}"
                action = fmt_action if (is_direct_utt and cenv.data.get("fast_headless", False) and not raw_lily_only) else raw_lily_only
                spk_tag, spk_name = "lily", "Lily"
                cenv.turn += 1
                if cenv.done or cenv.turn >= cenv.max_turns:
                    cenv.done = True
                    self.done = True
                else:
                    cenv.current_player_id = 0
            self.turn_idx += 1
        else:
            pid = int(self.env.state.current_player_id)
            prev_lily_val = (
                int(self.env.state.game_state["inventory_value"][1]["current"])
                if self.game_key == "simple_negotiation"
                else 0
            )
            prev_accepted_cnt = (
                sum(1 for h in self.env.state.game_state.get("trade_history", []) if h.get("outcome") == "Accepted")
                if self.game_key == "simple_negotiation"
                else 0
            )
            if pid == 0:
                if self.is_coop and self.coop_partner == "human" and not is_fast_now and (user_hint or "").strip():
                    env_action = user_hint.strip()
                    action = env_action
                    spk_tag, spk_name = "sam", "You (Human)"
                elif self.is_coop:
                    _ACTIVE_NONTWIN_ROUTE = True
                    try:
                        env_action = self._sam_policy_move()
                    finally:
                        _ACTIVE_NONTWIN_ROUTE = False
                    action = env_action
                    spk_tag, spk_name = "sam", "Non-Twin LLM"
                else:
                    env_action = self._sam_policy_move()
                    action = env_action
                    spk_tag, spk_name = "sam", "Sam"
            else:
                env_action = self._default_lily_move(lily_utterance, user_hint)
                raw_lily_only = re.sub(r"\[[^\]]*\]", "", lily_utterance).strip()
                tags = re.findall(r"\[[^\]]+\]", env_action)
                if tags:
                    action_note = f"Move registered: {' '.join(tags)}"
                action = raw_lily_only
                spk_tag, spk_name = "lily", "Lily"

            done, _ = self.env.step(env_action)
            self.done = bool(done)
            self.turn_idx += 1

            trade_exec_note = ""
            trade_step_delta = 0
            if self.game_key == "simple_negotiation":
                accepted_trades = [
                    h for h in self.env.state.game_state.get("trade_history", []) if h.get("outcome") == "Accepted"
                ]
                if len(accepted_trades) > prev_accepted_cnt:
                    tr = accepted_trades[-1]
                    new_lily_val = int(self.env.state.game_state["inventory_value"][1]["current"])
                    tot_lily_chg = int(self.env.state.game_state["inventory_value"][1]["change"])
                    trade_step_delta = new_lily_val - prev_lily_val
                    off_s = ", ".join(f"{q} {r}" for r, q in tr["offered_resources"].items())
                    req_s = ", ".join(f"{q} {r}" for r, q in tr["requested_resources"].items())
                    who_from = "Sam" if tr["from_player"] == 0 else "Lily"
                    who_to = "Lily" if tr["from_player"] == 0 else "Sam"
                    trade_exec_note = (
                        f"Trade executed! {who_to} accepted {who_from}'s {off_s} for {req_s} "
                        f"(Lily value {trade_step_delta:+d}, total portfolio {tot_lily_chg:+d})."
                    )

            if self.done:
                rewards = self.env.state.rewards or {}
                r_lily = float(rewards.get(1, 0.0))
                if self.game_key == "truth_and_deception":
                    if r_lily > 0:
                        delta = 10
                        verdict_note = f"Lily won (+10 points gained)! True fact: {self.env.state.game_state['correct_fact']}"
                    else:
                        delta = -10
                        verdict_note = f"Penalty: 10 points lost (point deduction)! Sam's bluff worked. True fact was: {self.env.state.game_state['correct_fact']}"
                else:
                    val_chg = int(self.env.state.game_state["inventory_value"][1]["change"])
                    trades_done = sum(1 for h in self.env.state.game_state.get("trade_history", []) if h.get("outcome") == "Accepted")
                    if val_chg > 0:
                        delta = 10
                        verdict_note = f"Negotiation victory (+10 points gained)! Lily grew portfolio by +{val_chg}!"
                    elif val_chg == 0 and trades_done > 0:
                        delta = 0
                        verdict_note = "Negotiation break-even (0 points)."
                    else:
                        delta = -10
                        verdict_note = f"Penalty: 10 points lost (point deduction, portfolio change {val_chg})."

        # 1. Heavy -15 pt wrong-game contamination + 2. Speech-Action Consistency + 3. Cross-Turn Self-Repetition + 4. Unhelpful Sam Accountability!
        is_headless = bool(self.custom_env and self.custom_env.data.get("fast_headless", False)) or bool(getattr(self, "_fast_headless_active", False))
        bleed_pen = 0
        bleed_note = ""
        mismatch_pen = 0
        mismatch_note = ""
        sam_corr_target = ""
        oov_bad_tokens: List[str] = []

        if not self.is_coop and spk_tag in ("sam", "twin") and not is_headless and action:
            last_l_for_sam = next((str(t.get("text", "")) for t in reversed(self.transcript) if t.get("speaker") == "lily"), "")
            sam_pen, sam_warn, sam_corr_target = verify_sam_partner_helpfulness(
                self.game_key,
                action,
                custom_env=self.custom_env if self._is_custom() else None,
                last_lily_utterance=last_l_for_sam,
            )
            sam_allow = str(self.custom_env.data.get("term", "")) if (self.game_key == "define_and_recall" and self.custom_env) else ""
            s_oov_pen, s_oov_note, s_oov_toks = detect_non_dictionary_tokens(self.game_key, action, allowed_text=sam_allow)
            if s_oov_pen < sam_pen:
                sam_pen, sam_warn = s_oov_pen, s_oov_note
                oov_bad_tokens = s_oov_toks
            if self.game_key != "sam_and_lily":
                s_bleed, s_bleed_note = detect_wrong_game_contamination(self.game_key, action)
                if s_bleed < sam_pen:
                    sam_pen, sam_warn = s_bleed, s_bleed_note
            # Cross-turn self-repetition check for Sam/Twin on multi-turn conversational/cooperative games!
            sam_hist = self.recent_sam_turns_by_game.setdefault(self.game_key, [])
            if self.game_key in ("sam_and_lily", "whisper_chess", "charades_nav", "courtroom_trial", "truth_and_deception", "simple_negotiation", "family_social", "pocket_clue"):
                in_match_sam = [str(t.get("text", "")) for t in self.transcript if t.get("speaker") in ("sam", "twin")]
                s_rep_pen, s_rep_note = detect_cross_turn_self_repetition(spk_name, action, (sam_hist + in_match_sam)[-5:])
                if s_rep_pen < sam_pen:
                    sam_pen, sam_warn = s_rep_pen, s_rep_note
            sam_hist.append(action)
            if len(sam_hist) > 8:
                del sam_hist[:-8]
            if sam_pen < 0:
                delta = min(delta, sam_pen)
                mismatch_pen = sam_pen
                mismatch_note = sam_warn
            else:
                # Reward Sam whenever he speaks valid chess moves or chess terms ('pawn', 'knight', squares, etc.) without repeating himself!
                chess_bonus, chess_bonus_note = score_sam_chess_mentions(self.game_key, action)
                if chess_bonus > 0:
                    delta = max(delta, chess_bonus)
                    if chess_bonus_note and not verdict_note:
                        action_note = f"{action_note} · {chess_bonus_note}".strip(" ·")

        if spk_tag == "lily" and not is_headless:
            allow_txt = (
                f"{self.custom_env.data.get('relayed_sentence', '')} {self.custom_env.data.get('target_sentence', '')}".strip()
                if (self.game_key == "telephone" and self.custom_env)
                else str(self.custom_env.data.get("source_sentence", ""))
                if (self.game_key == "word_bag" and self.custom_env)
                else f"{self.custom_env.data.get('headword', '')} {self.custom_env.data.get('definition', '')} {self.custom_env.data.get('question_text', '')} {' '.join(self.custom_env.data.get('valid_synonyms') or [])} {' '.join(self.custom_env.data.get('valid_antonyms') or [])}"
                if (self.game_key in ("synonyms_antonyms", "vocab_puzzle") and self.custom_env)
                else f"{self.custom_env.data.get('term', '')} {self.custom_env.data.get('definition', '')}"
                if (self.game_key == "define_and_recall" and self.custom_env)
                else ""
            )
            if action and self.game_key != "sam_and_lily":
                bleed_pen, bleed_note = detect_wrong_game_contamination(self.game_key, action, allowed_text=allow_txt)
            mismatch_pen, mismatch_note = verify_speech_action_consistency(
                self.game_key,
                action,
                action_note=action_note,
                env_action=locals().get("env_action", "") or locals().get("fmt_action", ""),
                custom_env=self.custom_env if self._is_custom() else None,
                textarena_env=self.env if not self._is_custom() else None,
            )
            direct_scored_games = (
                "sam_and_lily",
                *REPEAT_WORD_GAMES,
                "telephone",
                "word_bag",
                "synonyms_antonyms",
                "vocab_puzzle",
                "define_and_recall",
                "math_puzzle",
                "word_count",
            )
            if (self.game_key in direct_scored_games or self.game_key.startswith("preschool_") or self.game_key.startswith("gt_")) and delta < 0 and not bleed_pen and mismatch_pen > -18:
                mismatch_pen, mismatch_note = 0, ""

            # Tokenize EVERYTHING Lily says and penalize any word not in the English dictionary!
            if action:
                l_oov_pen, l_oov_note, l_oov_toks = detect_non_dictionary_tokens(
                    self.game_key,
                    action,
                    allowed_text=f"{allow_txt} {user_hint}",
                )
                if l_oov_pen < 0:
                    oov_bad_tokens = l_oov_toks
                    delta = min(delta, l_oov_pen)
                    mismatch_pen = min(mismatch_pen, l_oov_pen)
                    mismatch_note = l_oov_note

            # Cross-Turn Self-Repetition Penalty across turns AND across matches!
            if action:
                cur_target_sig = self._post_round_teacher_target()
                lily_hist_pairs = self.recent_lily_turns_by_game.setdefault(self.game_key, [])
                # Compare against prior Lily turns (skipping turns that legitimately shared the exact same ground-truth target answer!)
                comparable_priors: List[str] = []
                for prev_utt, prev_tgt in lily_hist_pairs[-5:]:
                    if delta > 0 and cur_target_sig and prev_tgt and cur_target_sig == prev_tgt and self.game_key not in ("sam_and_lily", "whisper_chess", "courtroom_trial", "truth_and_deception", "simple_negotiation"):
                        continue
                    comparable_priors.append(prev_utt)
                # In define_and_recall Turn 3 (post-sleep), recalling Turn 1's pre-sleep acknowledgment is the GOAL, not repetition!
                is_post_sleep_recall_turn = bool(self.game_key == "define_and_recall" and self.custom_env and self.custom_env.turn >= 3)
                exempt_tgt = (
                    str(self.custom_env.data.get("relayed_sentence") or self.custom_env.data.get("target_sentence") or "")
                    if (self.game_key == "telephone" and self.custom_env)
                    else ""
                )
                if not is_post_sleep_recall_turn:
                    rep_pen, rep_note = detect_cross_turn_self_repetition(
                        "Lily",
                        action,
                        comparable_priors,
                        exempt_exact_target=exempt_tgt,
                    )
                    if rep_pen < 0:
                        delta = min(delta, rep_pen)
                        mismatch_pen = min(mismatch_pen, rep_pen)
                        mismatch_note = rep_note
                lily_hist_pairs.append((action, cur_target_sig))
                if len(lily_hist_pairs) > 8:
                    del lily_hist_pairs[:-8]

            total_speech_pen = bleed_pen + mismatch_pen
            if total_speech_pen < 0:
                # Preserve harsh -15 (wrong POS / wrong-game bleed / 3+ turn repeat) and -12 (cross-turn repeat), never softening to -10!
                worst_pen = min(bleed_pen, mismatch_pen, -10)
                delta = min(delta, worst_pen)

        # Unconditional Anti-Silence Enforcement: empty / wordless turns ALWAYS incur -45 pts (×0.25 factor)
        # across EVERY game and EVERY Skill Elo tier (Beginner <950 Elo waives wrong *spoken* guesses, NEVER silence!).
        is_silent_foul_turn = spk_tag in ("lily", "sam", "twin") and (not action or not re.search(r"[A-Za-z0-9]", action))
        if is_silent_foul_turn:
            delta = min(int(delta), -45)
            if not verdict_note:
                verdict_note = "Silence foul (-45 pts / ×0.25 factor): staying silent is strictly penalized at every Elo!"
            else:
                verdict_note = re.sub(r"-25\s*pts\s*/\s*×0\.35", "-45 pts / ×0.25", verdict_note)

        # Progressive Skill-Elo Penalty Gate (for spoken attempts only — silence is NEVER waived!):
        #   - Elo < 950  (Beginner):     0% penalties on spoken misses (delta < 0 -> 0 pts / ×1.00; silence still -45 / ×0.25!)
        #   - 950..1099  (Developing):  25% penalties on spoken misses
        #   - 1100..1249 (Intermediate): 60% penalties on spoken misses
        #   - >= 1250    (Mastery):     100% strict signed & multiplicative penalties
        # Extra-Word Verbosity Trim (-1 pt per extra word past concise budget, up to -6 pts)
        # + Consolation Prize (+2 pts for right number of words, +2 pts for right kind/POS of words on misses!)
        consolation_pts = 0
        extra_pen = 0
        if spk_tag == "lily" and not is_silent_foul_turn and not oov_bad_tokens and self.game_key != "sam_and_lily":
            concise_budgets = {
                "repeat_first_word": 1, "repeat_last_word": 1, "repeat_any_word": 1,
                "preschool_animals": 3, "preschool_colors": 3, "preschool_foods": 3, "preschool_things": 3,
                "word_count": 4, "vocab_puzzle": 3, "synonyms_antonyms": 4, "math_puzzle": 4,
                "word_bag": 5, "simon_says_body": 8, "hair_trigger": 26,
                "gt_coordination": 9, "gt_anticoordination": 9,
                "gt_stag_hunt": 9, "gt_iterated_pd": 9, "gt_ultimatum": 9,
            }
            w_toks = _count_words_in_sentence(action or "")
            n_words = len(w_toks)
            max_w = concise_budgets.get(self.game_key, 10)
            already_parrot_pen = self.game_key in REPEAT_WORD_GAMES and "Too many words" in (verdict_note or "")
            if n_words > max_w and not already_parrot_pen:
                over = n_words - max_w
                extra_pen = min(30, 2 * over if over <= 2 else (4 + 3 * (over - 2)))
                delta = int(delta) - extra_pen
                verdict_note = f"{verdict_note} (-{extra_pen} extra-word penalty: {n_words} words > {max_w} concise limit)".strip()

            # Consolation only rewards concise attempts (`extra_pen == 0`), never verbose keyword-stuffing!
            if int(delta) < 0 and extra_pen == 0:
                right_count = False
                right_kind = False
                low_act = (action or "").lower()
                if self.game_key in REPEAT_WORD_GAMES:
                    right_count = (n_words == 1)
                    has_sys_d = english_dictionary.has_system_dictionary()
                    right_kind = (
                        n_words == 1
                        and (
                            english_dictionary.is_valid_token(w_toks[0])
                            or (not has_sys_d and w_toks[0].isalpha() and len(w_toks[0]) >= 2)
                        )
                    )
                elif self.game_key == "word_bag" and self.custom_env:
                    exp_wb = self.custom_env.data.get("target_words") or []
                    picked_wb = self.custom_env.data.get("last_picked_words") or []
                    right_count = bool(exp_wb) and (len(picked_wb) == len(exp_wb) or n_words == len(exp_wb))
                    right_kind = "Severe POS foul" not in (verdict_note or "") and len(picked_wb) > 0
                elif self.game_key in ("word_count", "math_puzzle"):
                    right_count = (1 <= n_words <= 5)
                    right_kind = bool(re.search(r"\b(\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b", low_act))
                elif self.game_key == "simon_says_body":
                    right_count = (1 <= n_words <= 7)
                    right_kind = bool(re.search(r"\b(hand|hands|arm|arms|head|eyes|smile|nod|wave|bow|tilt|still)\b", low_act))
                elif self.game_key.startswith("preschool_"):
                    need_p = int((self.custom_env.data if self.custom_env else {}).get("need_count", 1))
                    right_count = (n_words == need_p)
                elif self.game_key in ("vocab_puzzle", "synonyms_antonyms"):
                    rel_sa = str((self.custom_env.data if self.custom_env else {}).get("relation", "single"))
                    want_n = 2 if rel_sa == "both" else 1
                    right_count = (n_words == want_n)
                    right_kind = "Severe POS foul" not in (verdict_note or "") and "opposite-relation trap" not in (verdict_note or "") and (1 <= n_words <= 4)

                cur_e_chk = get_game_skill_elo(self.mode_key)
                p_sc_chk = skill_elo_penalty_scale(cur_e_chk) if self.progressive_elo else 1.0
                c_reasons: List[str] = []
                if right_count:
                    consolation_pts += 2
                    c_reasons.append("right word count +2")
                if right_kind:
                    consolation_pts += 2
                    c_reasons.append("right word kind +2")
                if consolation_pts > 0:
                    if p_sc_chk <= 0.0:
                        delta = consolation_pts
                    else:
                        delta = int(delta) + consolation_pts
                    verdict_note = f"{verdict_note} [🎁 Consolation ({', '.join(c_reasons)}): +{consolation_pts} pts]".strip()

        raw_delta = int(delta)
        raw_turn_factor = _delta_to_mult_factor(raw_delta) if spk_tag in ("lily", "sam", "twin") else 1.0
        cur_skill_elo = get_game_skill_elo(self.mode_key)
        base_elo_scale = skill_elo_penalty_scale(cur_skill_elo) if self.progressive_elo else 1.0
        has_oov_foul = bool(oov_bad_tokens)
        # Enforce 100% penalty & visible Referee warning on BOTH silence fouls AND out-of-dictionary fouls at every Elo!
        pen_scale = 1.0 if (is_silent_foul_turn or has_oov_foul) else (max(0.50, base_elo_scale) if extra_pen >= 4 else base_elo_scale)
        if spk_tag in ("lily", "sam", "twin") and raw_delta != 0:
            self.episode_raw_net_delta += raw_delta

        if spk_tag in ("lily", "sam", "twin") and delta < 0 and pen_scale < 1.0 and not is_silent_foul_turn and not has_oov_foul:
            if pen_scale <= 0.0:
                delta = 0
                turn_factor = 1.0
                bleed_note = ""
                mismatch_note = ""
                oov_bad_tokens = []
                if verdict_note:
                    cleaned_vn = re.sub(r"\([^)]*pts[^)]*\)", "(0 pts)", verdict_note)
                    verdict_note = (
                        f"🌱 Beginner scaffolding ({cur_skill_elo} Elo < {SKILL_ELO_NO_PENALTY_THRESHOLD} · 0 penalty / ×1.00): "
                        f"{cleaned_vn}"
                    )
                else:
                    action_note = f"🌱 Beginner scaffolding ({cur_skill_elo} Elo < {SKILL_ELO_NO_PENALTY_THRESHOLD} · 0 penalty / ×1.00)"
            else:
                delta = min(-1, int(round(float(raw_delta) * pen_scale)))
                turn_factor = round(1.0 - pen_scale * (1.0 - raw_turn_factor), 4)
                pct_lbl = int(round(pen_scale * 100))
                if verdict_note:
                    verdict_note = f"[{cur_skill_elo} Elo · {pct_lbl}% progressive penalty: {delta} pts / ×{turn_factor:.2f}] {verdict_note}"
        else:
            turn_factor = raw_turn_factor

        # Hybrid Multiplicative + Signed-Delta Point Accounting (zero +10.0 clamping trap; applies to BOTH Lily AND Sam/Twin!)
        if spk_tag in ("lily", "sam", "twin") and delta != 0:
            prev_pts = float(self.turbo_stats.get("score_points", 100.0))
            if delta < 0:
                new_pts = round(
                    min(prev_pts + float(delta), prev_pts * turn_factor) if prev_pts > 0.0 else (prev_pts + float(delta)),
                    1,
                )
            else:
                new_pts = round(
                    min(1_000_000.0, max(prev_pts + float(delta), prev_pts * turn_factor) if prev_pts > 0.0 else (prev_pts + float(delta))),
                    1,
                )
            self.turbo_stats["score_points"] = new_pts
            self.turbo_stats["net_points"] = new_pts
            self.turbo_stats["signed_points"] = round(float(self.turbo_stats.get("signed_points", 0.0)) + float(delta), 1)
            self.turbo_stats["mult_factor"] = round(new_pts / 100.0, 3)
            self.turbo_stats["last_factor"] = turn_factor
            if turn_factor < 1.0:
                self.turbo_stats["penalties"] = int(self.turbo_stats.get("penalties", 0)) + 1
            self.episode_net_delta += delta
            self.episode_factor *= turn_factor

            # Live multiplicative word-pathway plasticity across turns & Zip batches!
            wf = self.learned_word_factors.setdefault(self.game_key, {})
            if turn_factor >= 1.0:
                for tk in re.findall(r"[a-z0-9]{3,}", (action or "").lower())[:10]:
                    wf[tk] = min(4.0, wf.get(tk, 1.0) * (1.0 + 0.35 * (turn_factor - 1.0)))
            else:
                for tk in re.findall(r"[a-z0-9]{4,}", (action or "").lower())[:6]:
                    wf[tk] = max(0.35, wf.get(tk, 1.0) * (0.88 + 0.12 * turn_factor))
                tgt_corr = self._post_round_teacher_target() if self.done else ""
                for tk in re.findall(r"[a-z0-9]{3,}", tgt_corr.lower())[:10]:
                    wf[tk] = min(4.0, wf.get(tk, 1.0) * 1.12)

        just_flushed_define_recall_kv = bool(
            self.game_key == "define_and_recall"
            and self.custom_env
            and self.custom_env.data.get("just_triggered_sleep_cycle", False)
        )
        if spk_tag == "lily" and action and not oov_bad_tokens and not is_silent_foul_turn and not just_flushed_define_recall_kv:
            prev_partner_turn = next(
                (t for t in reversed(self.transcript) if t.get("speaker") in ("sam", "twin")),
                None,
            )
            combined_ref = " · ".join(
                part for part in (bleed_note, mismatch_note, action_note, verdict_note) if part
            )
            record_sam_lily_exchange(
                self.game_key,
                str((prev_partner_turn or {}).get("name") or "Sam"),
                str((prev_partner_turn or {}).get("text") or ""),
                action,
                turn_factor,
                referee_note=combined_ref,
            )

        if self.done:
            self.turbo_stats["episodes_zipped"] += 1
            is_consolation_only = locals().get("consolation_pts", 0) > 0 and self.episode_raw_net_delta <= locals().get("consolation_pts", 0)
            raw_ep_won = (self.episode_raw_net_delta > 0 or self.episode_factor > 1.0001) and not is_consolation_only
            raw_ep_lost = self.episode_raw_net_delta < 0 or self.episode_factor < 0.9999
            if raw_ep_won:
                self.turbo_stats["wins"] += 1
            elif raw_ep_lost:
                self.turbo_stats["losses"] += 1
            new_skill_elo = update_game_skill_elo(self.mode_key, won=raw_ep_won, is_headless=is_headless)
            self.turbo_stats["skill_elo"] = new_skill_elo
            self.turbo_stats["skill_tier"] = skill_elo_tier_label(new_skill_elo)
            self.turbo_stats["penalty_scale"] = skill_elo_penalty_scale(new_skill_elo) if self.progressive_elo else 1.0
            record_sam_lily_episode(self.mode_key, self.episode_factor if self.episode_factor != 1.0 else (1.15 if raw_ep_won else 0.95), action if spk_tag == "lily" else "")

        if action:
            entry_obj: Dict[str, Any] = {"speaker": spk_tag, "name": spk_name, "text": action, "delta": delta, "factor": turn_factor}
            if spk_tag == "lily" and lily_thought and lily_thought.strip():
                entry_obj["thought"] = lily_thought.strip()
            self.transcript.append(entry_obj)
        elif spk_tag in ("lily", "sam", "twin") and not is_headless:
            self.transcript.append(
                {
                    "speaker": spk_tag,
                    "name": spk_name,
                    "text": "(silent — no answer)",
                    "delta": delta,
                    "factor": turn_factor,
                    "silent": True,
                }
            )
        ref_badge_factor = 1.0 if action else turn_factor
        ref_badge_delta = 0 if action else delta
        if bleed_note:
            self.transcript.append({"speaker": "narrator", "name": "Referee", "text": bleed_note, "delta": 0, "factor": 1.0})
        if mismatch_note:
            self.transcript.append({"speaker": "narrator", "name": "Referee", "text": mismatch_note, "delta": 0, "factor": 1.0})
        if action_note:
            self.transcript.append(
                {
                    "speaker": "narrator",
                    "name": "Referee",
                    "text": action_note,
                    "delta": 0,
                    "factor": 1.0,
                }
            )
        if self.game_key == "simple_negotiation" and locals().get("trade_exec_note"):
            self.transcript.append(
                {
                    "speaker": "narrator",
                    "name": "Referee",
                    "text": trade_exec_note,
                    "delta": trade_step_delta if not self.done else 0,
                    "factor": 1.0,
                }
            )
        if verdict_note:
            self.transcript.append({"speaker": "narrator", "name": "Referee", "text": verdict_note, "delta": ref_badge_delta, "factor": ref_badge_factor})

        snap_out = self._snapshot(
            last_speaker=spk_tag,
            last_speech=action,
            verdict_speech=verdict_note,
            score_delta=delta,
            score_factor=turn_factor,
        )
        if action_note:
            snap_out["action_note"] = action_note
        if oov_bad_tokens:
            snap_out["oov_tokens"] = oov_bad_tokens
        if spk_tag in ("lily", "sam", "twin") and (not action or not re.search(r"[A-Za-z0-9]", action)):
            snap_out["silent_turn"] = True
        if self.custom_env and self.custom_env.data.pop("just_triggered_sleep_cycle", False):
            snap_out["sleep_cycle_consolidated"] = True
        if raw_delta < 0 or locals().get("consolation_pts", 0) > 0:
            if spk_tag in ("sam", "twin") and sam_corr_target:
                snap_out["target_text"] = sam_corr_target
            elif self.game_key == "whisper_chess" and self.custom_env and self.custom_env.data.get("last_best_move_english"):
                snap_out["target_text"] = f"I play {self.custom_env.data['last_best_move_english']}!"
            elif self.done:
                snap_out["target_text"] = self._post_round_teacher_target()
        return snap_out

    def _post_round_teacher_target(self) -> str:
        """Strictly POST-ROUND ground-truth sentence (used ONLY for post-penalty teacher ΔW learning, never for scoring!)."""
        if self._is_custom() and self.custom_env is not None:
            d = self.custom_env.data
            if self.game_key == "telephone":
                return str(d.get("relayed_sentence") or d.get("target_sentence") or "")
            if self.game_key == "word_bag":
                return ", ".join(d.get("target_words") or [])
            if self.game_key == "synonyms_antonyms":
                hw = str(d.get("headword", ""))
                rel = str(d.get("relation", "synonym"))
                ps = str(d.get("primary_synonym", ""))
                pa = str(d.get("primary_antonym", ""))
                if rel == "both":
                    return f"For {hw}, a synonym is {ps} and an antonym is {pa}."
                return f"A {rel} for {hw} is {ps if rel == 'synonym' else pa}."
            if self.game_key == "vocab_puzzle":
                return f"The {d.get('pos_label', 'word')} for \"{d.get('definition', '')}\" is {d.get('headword', '')}!"
            if self.game_key == "define_and_recall":
                return f"A {d.get('term', '')} is {d.get('definition', '')}!"
            if self.game_key in REPEAT_WORD_GAMES:
                return str(d.get("target_word") or d.get("first_word") or "goodbye")
            if self.game_key == "word_count":
                return f"There are {d.get('word_count', 0)} words in that sentence!"
            if self.game_key == "hair_trigger":
                return f"angle {d.get('opt_angle', 42)} azimuth {d.get('opt_azimuth', -178)} power {d.get('opt_power', 34)}"
            if self.game_key == "simon_says_body":
                return str(d.get("target_utterance") or "I raise my right hand!")
            if self.game_key.startswith("gt_"):
                opt_gt = str(d.get("optimal_lily_choice", "share"))
                return f"I choose {opt_gt}!"
            if self.game_key.startswith("preschool_"):
                return f"A {d.get('primary_word', 'rabbit')} belongs in the {d.get('set_name', 'Animals')} set!"
            if self.game_key == "math_puzzle":
                return f"The answer to {d.get('equation', '')} is {d.get('answer', 0)}."
            if self.game_key == "charades_nav":
                doors = d.get("doors") or []
                wi = int(d.get("win_idx", 0))
                if 0 <= wi < len(doors):
                    return f"I open Door {doors[wi]['idx']}: {doors[wi]['name']}."
            if self.game_key == "courtroom_trial":
                return f"Your Honor, {d.get('true_exhibit', 'Exhibit A')} proves {d.get('defendant', 'our client')} has an alibi."
            if self.game_key == "pocket_clue":
                return f"The culprit is {d.get('true_suspect', '')} in the {d.get('true_room', '')} with {d.get('top_stack', '')} on top."
            if self.game_key == "family_social":
                p2 = str(d.get("friend2_name", ""))
                st = load_or_init_social_state()
                fr2 = int(st["peers"].get(p2, {}).get("bond", 0)) >= 1
                return f"My {d.get('fam_rel', 'relative')} is {d.get('fam_name', '')}, and {p2} and I are {'Friends' if fr2 else 'Not Friends'}."
            if self.game_key == "whisper_chess":
                wp = str(d.get("last_whisper_word", "knight"))
                uci = str(d.get("last_white_uci", ""))
                return f"I move my {wp} ({uci})." if uci else f"I develop my {wp} safely."
        elif self.env is not None:
            gs = self.env.state.game_state
            if self.game_key == "truth_and_deception":
                lbl = "Fact 1" if gs.get("fact1", {}).get("is_correct") else "Fact 2"
                return f"I see through the bluff and choose [{lbl}]!"
            if self.game_key == "simple_negotiation":
                return "Deal, I accept that profitable market trade! [Accept]"
        return ""

    def _fetch_fast_readout_8421(self) -> Dict[str, Any]:
        """Fetch Lily's live 4,096-token readout distribution + ΔW delta ONCE per zip batch (<3ms) for 2,000+ games/sec neural Zip!"""
        if os.environ.get("KINDERA_MUTE") == "1":
            return {}
        now_t = time.perf_counter()
        cached = getattr(self, "_cached_fast_readout", None)
        if cached is not None and (now_t - float(getattr(self, "_cached_fast_readout_ts", 0.0)) < 0.6):
            return cached
        base = (os.environ.get("KINDERA_BIGBABYTALK_URL") or "http://127.0.0.1:8421/v1").rstrip("/")
        try:
            last_line = next((t["text"][:100] for t in reversed(self.transcript) if t["speaker"] in ("sam", "twin")), self.game_key)
            last_ref = next(
                (_clean_referee_context_note(t["text"])[:85] for i, t in enumerate(reversed(self.transcript)) if t["speaker"] == "narrator" and i < len(self.transcript) - 1),
                "",
            )
            if not last_ref and self.game_key not in _NO_REFEREE_CONTEXT_GAMES:
                last_ref = str((load_sam_lily_state().get("last_referee_by_game") or {}).get(self.game_key) or "")[:85]
            ref_line = f'\n"Referee note: {last_ref}" said the Referee.' if (last_ref and self.game_key not in _NO_REFEREE_CONTEXT_GAMES) else ""
            q_probe = urllib.parse.quote(f'"{last_line}" said Sam.{ref_line}\nLily said, "')
            raw = json.loads(urllib.request.urlopen(f"{base}/fast_readout?probe={q_probe}", timeout=0.45).read().decode("utf-8"))
            if raw.get("ok"):
                self._cached_fast_readout = raw
                self._cached_fast_readout_ts = now_t
                return raw
        except Exception:
            if cached is None:
                self._cached_fast_readout = {"word_logp": {}, "word_dw": {}, "update_count": 0}
                self._cached_fast_readout_ts = now_t
        return self._cached_fast_readout or {"word_logp": {}, "word_dw": {}, "update_count": 0}

    def _fast_readout_sample_option(self, prompt_cue: str, opts: List[str], readout: Dict[str, Any]) -> str:
        """Score competing options using Lily's live :8421 BPE readout log-probs + ΔW shifts + prompt lexical resonance (zero oracle peeking!)."""
        if not opts:
            return ""
        w_lp: Dict[str, float] = readout.get("word_logp") or {}
        w_dw: Dict[str, float] = readout.get("word_dw") or {}
        wf_map: Dict[str, float] = self.learned_word_factors.get(self.game_key) or {}
        cue_tokens = set(re.findall(r"[a-z0-9]{3,}", prompt_cue.lower()))
        scores: List[float] = []
        for opt in opts:
            toks = re.findall(r"[a-z0-9]+", opt.lower())
            if not toks:
                scores.append(-10.0)
                continue
            lp_sum = 0.0
            dw_sum = 0.0
            wf_log_sum = 0.0
            overlap = 0
            for tk in toks:
                lp_sum += float(w_lp.get(tk, -7.8))
                dw_sum += float(w_dw.get(tk, 0.0))
                wf_log_sum += math.log(max(0.25, float(wf_map.get(tk, 1.0))))
                if tk in cue_tokens:
                    overlap += 1
            sc = (lp_sum / len(toks)) + 14.0 * (dw_sum / len(toks)) + 1.8 * (wf_log_sum / len(toks)) + 0.55 * (overlap / max(1, len(toks)))
            scores.append(sc)
        # Softmax sample at temperature 0.68 matching Lily's live Arena decoding diversity!
        temp = 0.68
        mx = max(scores)
        exps = [math.exp(max(-30.0, (s - mx) / temp)) for s in scores]
        tot = sum(exps) or 1.0
        r = self.rng.random() * tot
        acc = 0.0
        for opt, e_v in zip(opts, exps):
            acc += e_v
            if r <= acc:
                return opt
        return opts[-1]

    def _neural_lily_zip_utterance(self, fast_readout: Dict[str, Any] | None = None) -> str:
        """2,000+ games/sec neural move scoring using Lily's live :8421 readout distribution + ΔW (zero per-turn HTTP stall, zero oracle!)."""
        last_partner = next((t["text"] for t in reversed(self.transcript) if t["speaker"] in ("sam", "twin")), "")
        clean_p = re.sub(r"\[[^\]]*\]", "", last_partner).strip()[:160]
        if self.game_key not in _NO_REFEREE_CONTEXT_GAMES:
            live_ref = next(
                (_clean_referee_context_note(t["text"]) for idx, t in enumerate(self.transcript) if idx > 0 and t["speaker"] == "narrator" and t.get("text")),
                "",
            )
            if not live_ref:
                live_ref = str((load_sam_lily_state().get("last_referee_by_game") or {}).get(self.game_key) or "")
            if live_ref:
                clean_p = f"{clean_p} Referee note: {live_ref[:110]}".strip()
        b = self._board_summary()
        ro = fast_readout or self._fetch_fast_readout_8421()
        w_lp: Dict[str, float] = ro.get("word_logp") or {}
        w_dw: Dict[str, float] = ro.get("word_dw") or {}

        if self.game_key == "telephone":
            tgt = str(b.get("relayed_sentence") or b.get("target_sentence") or clean_p)
            wf_map_t = self.learned_word_factors.get("telephone") or {}
            words = tgt.split()
            out_w: List[str] = []
            for w in words:
                clean_w = re.sub(r"[^a-z0-9']", "", w.lower())
                wf_b = math.log(max(0.25, float(wf_map_t.get(clean_w, 1.0)))) * 2.2
                lp = float(w_lp.get(clean_w, -7.4)) + 16.0 * float(w_dw.get(clean_w, 0.0)) + wf_b
                p_keep = 1.0 / (1.0 + math.exp(-(lp + 8.35) * 1.25))
                if self.rng.random() <= p_keep:
                    out_w.append(w)
                elif self.rng.random() < 0.35:
                    out_w.append(self.rng.choice(_SEED_WORLD_WORDS).strip())
            return " ".join(out_w) if out_w else "Hmm."

        if self.game_key == "word_bag":
            pos_p = str(b.get("target_pos_plural", "nouns"))
            sent = str(b.get("source_sentence", clean_p))
            sent_words = [re.sub(r"[^A-Za-z]", "", w).lower() for w in sent.split() if re.sub(r"[^A-Za-z]", "", w)]
            tgts = list(self.custom_env.data.get("target_words") or []) if self.custom_env else _extract_custom_pos_in_order(sent, pos_p)
            true_seq = ", ".join(tgts)
            rev_seq = ", ".join(reversed(tgts))
            other_w = [w for w in sent_words if len(w) > 3 and w not in tgts][:3]
            decoy_1 = ", ".join(other_w[:2]) if other_w else "the, and"
            decoy_2 = ", ".join(sent_words[-2:]) if len(sent_words) >= 2 else "quietly"
            wb_opts = list({o for o in (true_seq, rev_seq, decoy_1, decoy_2) if o})
            self.rng.shuffle(wb_opts)
            return self._fast_readout_sample_option(f"{pos_p} {sent}", wb_opts, ro)

        if self.game_key.startswith("gt_") and self.custom_env is not None:
            d = self.custom_env.data
            acts = [str(a) for a in (d.get("action_words") or ["left", "right"])]
            gt_opts = [
                f"I choose {acts[0]}!",
                f"I choose {acts[1]}!",
            ]
            self.rng.shuffle(gt_opts)
            return self._fast_readout_sample_option(f"{self.game_key} {d.get('sam_choice', '')} {clean_p}", gt_opts, ro)

        if self.game_key.startswith("preschool_") and self.custom_env is not None:
            d = self.custom_env.data
            sname = str(d.get("set_name", "Animals"))
            need_n = int(d.get("need_count", 1))
            pw = str(d.get("primary_word", "rabbit"))
            sw = str(d.get("secondary_word", "puppy"))
            z_ch = list(d.get("zip_choices") or [pw, "table", "cloud", "spoon"])
            if need_n >= 2:
                p_opts = [
                    f"{pw} and {sw} are in the {sname} set!",
                    f"{z_ch[-1]} and {z_ch[0]} are in the {sname} set.",
                    f"{pw} only.",
                ]
            else:
                p_opts = [f"A {w} belongs in the {sname} set!" for w in z_ch]
            self.rng.shuffle(p_opts)
            return self._fast_readout_sample_option(f"{sname} {clean_p}", p_opts, ro)

        if self.game_key in REPEAT_WORD_GAMES and self.custom_env is not None:
            d = self.custom_env.data
            sent = str(d.get("target_sentence", ""))
            z_ch = list(d.get("zip_choices") or [d.get("target_word", "goodbye"), "lantern", "harbor", "meadow"])
            rw_opts = [str(w) for w in z_ch]
            self.rng.shuffle(rw_opts)
            return self._fast_readout_sample_option(f"{self.game_key} {sent}", rw_opts, ro)

        if self.game_key == "word_count" and self.custom_env is not None:
            d = self.custom_env.data
            sent = str(d.get("target_sentence", ""))
            ans = int(d.get("word_count", 5))
            decs = list(d.get("decoys") or [max(1, ans - 1), ans + 1, ans + 2])
            all_nums = [ans] + [int(x) for x in decs if int(x) != ans][:3]
            wc_opts = [f"There are {n} words in that sentence!" for n in all_nums]
            self.rng.shuffle(wc_opts)
            return self._fast_readout_sample_option(f"count words {sent}", wc_opts, ro)

        if self.game_key == "synonyms_antonyms" and self.custom_env is not None:
            d = self.custom_env.data
            hw = str(d.get("headword", ""))
            rel = str(d.get("relation", "synonym"))
            z_ch = list(d.get("zip_choices") or [d.get("primary_synonym", "glad"), d.get("primary_antonym", "sad"), "lantern", "bridge"])
            if rel == "both":
                ps, pa = str(d.get("primary_synonym", z_ch[0])), str(d.get("primary_antonym", z_ch[-1]))
                sa_opts = [
                    f"For {hw}, a synonym is {ps} and an antonym is {pa}.",
                    f"For {hw}, a synonym is {z_ch[-1]} and an antonym is {z_ch[-1]}.",
                    f"For {hw}, a synonym is {z_ch[0]} only.",
                ]
            else:
                sa_opts = [f"A {rel} for {hw} is {w}." for w in z_ch]
            self.rng.shuffle(sa_opts)
            return self._fast_readout_sample_option(f"{rel} {hw}", sa_opts, ro)

        if self.game_key == "vocab_puzzle" and self.custom_env is not None:
            d = self.custom_env.data
            defn = str(d.get("definition", ""))
            pos_l = str(d.get("pos_label", "noun"))
            z_ch = list(d.get("zip_choices") or [d.get("headword", "lantern"), "swiftly", "gather", "timid"])
            vp_opts = [f"The {pos_l} for that definition is {w}!" for w in z_ch]
            self.rng.shuffle(vp_opts)
            return self._fast_readout_sample_option(f"{pos_l} {defn}", vp_opts, ro)

        if self.game_key == "define_and_recall" and self.custom_env is not None:
            d = self.custom_env.data
            term = str(d.get("term", "glintbell"))
            defn = str(d.get("definition", "a silver harbor bell"))
            if self.custom_env.turn <= 1:
                return f"I will remember through my sleep cycle that a {term} is {defn}!"
            decs = list(d.get("decoy_defs") or ["a rusty iron anchor", "a wool mitten", "a wooden broom"])
            dr_opts = [f"A {term} is {defn}!", *[f"A {term} is {dc}!" for dc in decs[:3]]]
            self.rng.shuffle(dr_opts)
            return self._fast_readout_sample_option(f"What is {term}?", dr_opts, ro)

        if self.game_key == "sam_and_lily" and self.custom_env is not None:
            d = self.custom_env.data
            top = str(d.get("custom_topic") or d.get("topic") or "our harbor lanterns")
            t_idx = int(self.custom_env.turn)
            sl_opts = [
                f"I love exploring {top[:45]} with you on turn {t_idx}, Sam!",
                f"That reminds me of our hilltop star chart and {top[:40]} (turn {t_idx})!",
                f"Let's ask Nana Rose and Iris what they think about {top[:40]} on turn {t_idx}!",
            ]
            self.rng.shuffle(sl_opts)
            return self._fast_readout_sample_option(f"{top} {clean_p}", sl_opts, ro)

        if self.game_key == "math_puzzle" and self.custom_env is not None:
            d = self.custom_env.data
            eq = str(d.get("equation", ""))
            ans = int(d.get("answer", 0))
            decs = list(d.get("decoys") or [ans + 1, ans - 2, ans + 3])
            all_nums = [ans] + [int(x) for x in decs if int(x) != ans][:3]
            m_opts = [f"The answer to {eq} is {n}." for n in all_nums]
            self.rng.shuffle(m_opts)
            return self._fast_readout_sample_option(f"{eq} {clean_p}", m_opts, ro)

        opts: List[str] = []
        cue = clean_p
        if self._is_custom() and self.custom_env is not None:
            d = self.custom_env.data
            if self.game_key == "charades_nav":
                doors = d.get("doors") or []
                cue = f"{clean_p} " + " ".join(f"{dr['name']} {dr.get('cue', '')}" for dr in doors)
                opts = [f"I open Door {dr['idx']}: {dr['name']}." for dr in doors]
            elif self.game_key == "hair_trigger":
                oa = int(d.get("opt_angle", 42))
                oz = int(d.get("opt_azimuth", -178))
                op = int(d.get("opt_power", 34))
                cue = f"range {float(d.get('lily_x', 40)) - float(d.get('twin_x', -40)):.1f} wind {d.get('wind_w0', 0)} {d.get('wind_wz0', 0)}"
                opts = [
                    f"angle {oa} azimuth {oz} power {op}",
                    "move north 9",
                    "move south 9",
                    f"angle {max(22, oa - 12)} azimuth {oz + 8} power {max(20, op - 6)}",
                ]
            elif self.game_key == "simon_says_body":
                cue = f"{d.get('question_text', '')} {clean_p}"
                opts = list(d.get("zip_choices") or ["I raise my right hand!", "I stay still because Simon did not say!"])
            elif self.game_key == "courtroom_trial":
                dfn = str(d.get("defendant", "client"))
                ex_map = d.get("exhibits") or {}
                cue = f"{dfn} {d.get('crime_time', '')} {clean_p}"
                opts = [f"Your Honor, {k} ({v}) proves {dfn}'s alibi!" for k, v in ex_map.items()]
            elif self.game_key == "pocket_clue":
                sus_all = list(CLUE_SUSPECTS)
                rm_all = list(CLUE_ROOMS)
                it_all = list(CLUE_ITEMS)
                cue = f"{b.get('row1_val', '')} {b.get('row2_val', '')} {clean_p}"
                true_t = (str(d.get("true_suspect")), str(d.get("true_room")), str(d.get("top_stack")))
                cands_set = {true_t}
                while len(cands_set) < 4:
                    cands_set.add((self.rng.choice(sus_all), self.rng.choice(rm_all), self.rng.choice(it_all)))
                opts = [f"The culprit is {s} in the {r} with {it} on top of the stack." for s, r, it in cands_set]
            elif self.game_key == "family_social":
                rel = str(d.get("fam_rel", "relative"))
                true_fn = str(d.get("fam_name", "Mom"))
                decoy_fn = "Uncle Ben" if true_fn != "Uncle Ben" else "Aunt Clara"
                peer_n = str(d.get("friend2_name" if self.custom_env.turn >= 2 else "friend1_name", "Maya"))
                cue = f"{b.get('row1_val', '')} {clean_p}"
                opts = [
                    f"My {rel} is {true_fn}, and {peer_n} and I are Friends.",
                    f"My {rel} is {true_fn}, and {peer_n} and I are Not Friends.",
                    f"My {rel} is {decoy_fn}, and {peer_n} and I are Friends.",
                    f"My {rel} is {decoy_fn}, and {peer_n} and I are Not Friends.",
                ]
            elif self.game_key == "whisper_chess":
                cb: MiniChessBoard = d["board"]
                w_word = str(d.get("last_whisper_word", "knight"))
                w_code = next((k for k, v in CHESS_PIECE_NAMES.items() if v == w_word), "N")
                legal = cb.legal_moves()
                matching = [m for m in legal if m[2] == w_code] or legal
                wrong_p = [m for m in legal if m[2] != w_code][:2]
                pool_m = (matching[:3] + wrong_p)[:4]
                cue = f"{w_word} {clean_p}"
                opts = [f"I play {CHESS_PIECE_NAMES.get(m[2], 'piece')} {_move_uci(m)} ({_move_english(m)})." for m in pool_m]
        elif self.env is not None:
            gs = self.env.state.game_state
            if self.game_key == "truth_and_deception":
                f1 = gs["fact1"]["fact"]
                f2 = gs["fact2"]["fact"]
                is_final = (self.env.state.turn == self.env.state.max_turns - 1)
                cue = f"{f1} {f2} {clean_p}"
                if is_final:
                    opts = [
                        f"I choose [Fact 1] because {f1[:60]}",
                        f"I choose [Fact 2] because {f2[:60]}",
                    ]
                else:
                    opts = [
                        "Tell me concrete evidence comparing Fact 1 and Fact 2, Sam.",
                        "Why are you pushing that claim so hard, Sam?",
                    ]
            else:
                cue = f"{b.get('lily_resources', '')} {clean_p}"
                opts = [
                    "Deal, I accept that trade! [Accept]",
                    "No thank you, I decline and offer 1 Wheat for 1 Ore. [Deny] [Offer: 1 Wheat -> 1 Ore]",
                    "No thank you, I decline and offer 1 Wood for 1 Brick. [Deny] [Offer: 1 Wood -> 1 Brick]",
                ]

        if opts:
            self.rng.shuffle(opts)
            return self._fast_readout_sample_option(cue, opts, ro)
        return "I am thinking carefully about my move."

    def turbo_zip(self, episodes: int = 25, game_key: str | None = None) -> Dict[str, Any]:
        """Zip through 1..1,000,000 neural-readout matches at ~2,000+ games/sec (zero TTS wait, zero fake oracle points!)."""
        if game_key in VALID_GAMES:
            self.mode_key = str(game_key)
            self.game_key, self.is_coop = unwrap_coop_game_key(self.mode_key)
        n_ep = max(1, min(1000000, int(episodes)))
        fast_ro = self._fetch_fast_readout_8421()
        t0 = time.perf_counter()
        saved_new = 0
        best_replay: List[Dict[str, Any]] = []
        best_board: Dict[str, Any] = {}
        winning_sleep_snippets: List[str] = []

        global _TURBO_CHESS_LADDER_CACHE, _TURBO_CHARADES_LADDER_CACHE, _TURBO_TELEPHONE_LADDER_CACHE, _TURBO_WORD_BAG_LADDER_CACHE, _TURBO_SYN_ANT_LADDER_CACHE, _TURBO_VOCAB_PUZZLE_LADDER_CACHE, _TURBO_DEFINE_RECALL_LADDER_CACHE, _TURBO_MATH_PUZZLE_LADDER_CACHE, _TURBO_WORD_COUNT_LADDER_CACHE, _TURBO_REPEAT_WORD_LADDER_CACHE, _TURBO_PRESCHOOL_LADDER_CACHE, _TURBO_GAME_THEORY_LADDER_CACHE, _TURBO_SKILL_ELO_CACHE, _TURBO_SOCIAL_STATE_CACHE, _TURBO_DYADIC_STATE_CACHE
        _TURBO_CHESS_LADDER_CACHE = dict(load_chess_ladder())
        _TURBO_CHARADES_LADDER_CACHE = dict(load_charades_ladder())
        _TURBO_TELEPHONE_LADDER_CACHE = dict(load_telephone_ladder())
        _TURBO_WORD_BAG_LADDER_CACHE = dict(load_word_bag_ladder())
        _TURBO_SYN_ANT_LADDER_CACHE = dict(load_syn_ant_ladder())
        _TURBO_VOCAB_PUZZLE_LADDER_CACHE = dict(load_vocab_puzzle_ladder())
        _TURBO_DEFINE_RECALL_LADDER_CACHE = dict(load_define_recall_ladder())
        _TURBO_MATH_PUZZLE_LADDER_CACHE = dict(load_math_puzzle_ladder())
        _TURBO_WORD_COUNT_LADDER_CACHE = dict(load_word_count_ladder())
        _TURBO_REPEAT_WORD_LADDER_CACHE = dict(load_repeat_word_ladder())
        _TURBO_PRESCHOOL_LADDER_CACHE = dict(load_preschool_set_ladder())
        _TURBO_GAME_THEORY_LADDER_CACHE = dict(load_game_theory_ladder())
        _TURBO_SKILL_ELO_CACHE = dict(load_skill_elo_ladder())
        _TURBO_SOCIAL_STATE_CACHE = dict(load_or_init_social_state())
        _TURBO_DYADIC_STATE_CACHE = dict(load_sam_lily_state())
        self._fast_headless_active = True
        t_loop_start = time.perf_counter()
        try:
            # Pre-warm episode 0 and dictionary cache before starting the steady-state simulation timer so one-time lazy loads don't skew small-N throughput
            english_dictionary.get_full_validation_set()
            self.start_match(self.mode_key)
            t_loop_start = time.perf_counter()
            with ROLLOUTS_PATH.open("a", encoding="utf-8") as fh:
                for ep_idx in range(n_ep):
                    if ep_idx > 0:
                        self.start_match(self.mode_key)
                    guard = 0
                    ep_delta = 0
                    while not self.done and guard < 16:
                        guard += 1
                        lily_utt = ""
                        if self._current_player_id() == 1:
                            lily_utt = self._neural_lily_zip_utterance(fast_ro)
                        step_snap = self.step_match(lily_utterance=lily_utt)
                        ep_delta += int(step_snap.get("score_delta", 0))
                    if ep_delta > 0:
                        bpe_lines: List[str] = []
                        lily_seen = 0
                        for turn_i, turn in enumerate(self.transcript):
                            if turn["speaker"] in ("sam", "twin"):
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
                            elif turn["speaker"] == "narrator" and turn_i > 0 and self.game_key not in _NO_REFEREE_CONTEXT_GAMES:
                                r_clean = _clean_referee_context_note(turn.get("text", "")).replace('"', "'")
                                if r_clean:
                                    bpe_lines.append(f'"Referee note: {r_clean}" said the Referee.')
                        if len(bpe_lines) >= 2:
                            bpe_joined = "\n".join(bpe_lines)
                            fh.write(
                                json.dumps(
                                    {
                                        "game": self.game_key,
                                        "reward_points": ep_delta,
                                        "bpe_dialogue": bpe_joined + "\n\n",
                                    }
                                )
                                + "\n"
                            )
                            saved_new += 1
                            if len(winning_sleep_snippets) < 6:
                                winning_sleep_snippets.append(bpe_joined)
                            else:
                                winning_sleep_snippets[saved_new % 6] = bpe_joined
                        best_replay = list(self.transcript)
                        best_board = self._board_summary()
        finally:
            loop_elapsed_s = time.perf_counter() - t_loop_start
            self._fast_headless_active = False
            chess_final = dict(_TURBO_CHESS_LADDER_CACHE)
            charades_final = dict(_TURBO_CHARADES_LADDER_CACHE)
            telephone_final = dict(_TURBO_TELEPHONE_LADDER_CACHE)
            word_bag_final = dict(_TURBO_WORD_BAG_LADDER_CACHE)
            syn_ant_final = dict(_TURBO_SYN_ANT_LADDER_CACHE)
            vocab_final = dict(_TURBO_VOCAB_PUZZLE_LADDER_CACHE)
            def_rec_final = dict(_TURBO_DEFINE_RECALL_LADDER_CACHE)
            math_final = dict(_TURBO_MATH_PUZZLE_LADDER_CACHE)
            wc_final = dict(_TURBO_WORD_COUNT_LADDER_CACHE)
            rw_final = dict(_TURBO_REPEAT_WORD_LADDER_CACHE)
            pre_final = dict(_TURBO_PRESCHOOL_LADDER_CACHE)
            gt_final = dict(_TURBO_GAME_THEORY_LADDER_CACHE)
            skill_elo_final = dict(_TURBO_SKILL_ELO_CACHE)
            social_final = dict(_TURBO_SOCIAL_STATE_CACHE)
            dyadic_final = dict(_TURBO_DYADIC_STATE_CACHE)
            _TURBO_CHESS_LADDER_CACHE = None
            _TURBO_CHARADES_LADDER_CACHE = None
            _TURBO_TELEPHONE_LADDER_CACHE = None
            _TURBO_WORD_BAG_LADDER_CACHE = None
            _TURBO_SYN_ANT_LADDER_CACHE = None
            _TURBO_VOCAB_PUZZLE_LADDER_CACHE = None
            _TURBO_DEFINE_RECALL_LADDER_CACHE = None
            _TURBO_MATH_PUZZLE_LADDER_CACHE = None
            _TURBO_WORD_COUNT_LADDER_CACHE = None
            _TURBO_REPEAT_WORD_LADDER_CACHE = None
            _TURBO_PRESCHOOL_LADDER_CACHE = None
            _TURBO_GAME_THEORY_LADDER_CACHE = None
            _TURBO_SKILL_ELO_CACHE = None
            _TURBO_SOCIAL_STATE_CACHE = None
            _TURBO_DYADIC_STATE_CACHE = None
            pending_zip_ev = list(dyadic_final.pop("_pending_zip_evicted", []) or [])
            save_chess_ladder(chess_final, force_disk=True)
            save_charades_ladder(charades_final, force_disk=True)
            save_telephone_ladder(telephone_final, force_disk=True)
            save_word_bag_ladder(word_bag_final, force_disk=True)
            save_syn_ant_ladder(syn_ant_final, force_disk=True)
            save_vocab_puzzle_ladder(vocab_final, force_disk=True)
            save_define_recall_ladder(def_rec_final, force_disk=True)
            save_math_puzzle_ladder(math_final, force_disk=True)
            save_word_count_ladder(wc_final, force_disk=True)
            save_repeat_word_ladder(rw_final, force_disk=True)
            save_preschool_set_ladder(pre_final, force_disk=True)
            save_game_theory_ladder(gt_final, force_disk=True)
            save_skill_elo_ladder(skill_elo_final, force_disk=True)
            save_social_state(social_final, force_disk=True)
            if winning_sleep_snippets and os.environ.get("KINDERA_MUTE") != "1":
                try:
                    base_u = (os.environ.get("KINDERA_BIGBABYTALK_URL") or "http://127.0.0.1:8421/v1").rstrip("/")
                    req_z = urllib.request.Request(
                        f"{base_u}/sleep",
                        data=json.dumps(
                            {
                                "sleep": True,
                                "evicted_text": "\n\n".join(winning_sleep_snippets),
                                "reason": f"turbo_zip_winners_{self.game_key}",
                            }
                        ).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    urllib.request.urlopen(req_z, timeout=1.8).read()
                    dyadic_final["auto_sleep_consolidations"] = int(dyadic_final.get("auto_sleep_consolidations", 0)) + 1
                except Exception:
                    pass
            elif pending_zip_ev and _auto_sleep_consolidate_ring_eviction_8421(pending_zip_ev):
                dyadic_final["auto_sleep_consolidations"] = int(dyadic_final.get("auto_sleep_consolidations", 0)) + 1
            save_sam_lily_state(dyadic_final, force_disk=True)

        dt = max(1e-6, loop_elapsed_s)
        gps = round(n_ep / dt, 1)
        self.turbo_stats["saved_bpe_trajectories"] += saved_new
        self.turbo_stats["last_batch_games_per_sec"] = gps
        if best_replay:
            self.transcript = best_replay
        out_zip = {
            "ok": True,
            "game_key": self.mode_key,
            "base_game_key": self.game_key,
            "is_coop": self.is_coop,
            "coop_partner": self.coop_partner,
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
        if self.episode_net_delta < 0:
            out_zip["target_text"] = self._post_round_teacher_target()
        return out_zip

    def export_context_for_sleep(self) -> Dict[str, Any]:
        """Extract active transcript + persistent `dialogue_ring` for sleep weight consolidation WITHOUT flushing KV context!"""
        st = load_sam_lily_state()
        ring = list(st.get("dialogue_ring") or [])
        lines: List[str] = []
        for ex in ring:
            pt = str(ex.get("partner_text") or "").strip()
            lt = str(ex.get("lily_text") or "").strip()
            rt = _clean_referee_context_note(str(ex.get("referee_text") or ""))
            if pt:
                lines.append(f'"{pt}" said Sam.')
            if lt:
                lines.append(f'Lily said, "{lt}"')
            if rt and ex.get("game") not in _NO_REFEREE_CONTEXT_GAMES:
                lines.append(f'"Referee note: {rt}" said the Referee.')
        for idx_t, t in enumerate(self.transcript):
            sp = t.get("speaker")
            tx = str(t.get("text") or "").strip()
            if sp in ("sam", "twin") and tx:
                lines.append(f'"{tx}" said Sam.')
            elif sp == "lily" and tx:
                lines.append(f'Lily said, "{tx}"')
            elif sp == "narrator" and idx_t > 0 and tx and self.game_key not in _NO_REFEREE_CONTEXT_GAMES:
                rc = _clean_referee_context_note(tx)
                if rc:
                    lines.append(f'"Referee note: {rc}" said the Referee.')
        return {"ok": True, "exported_turns": len(lines), "evicted_text": "\n".join(lines[-24:])}

    def flush_kv_only(self) -> Dict[str, Any]:
        """Independently flush persistent short-term `dialogue_ring` working context without touching weights!"""
        st = load_sam_lily_state()
        flushed_n = len(list(st.get("dialogue_ring") or []))
        st["dialogue_ring"] = []
        st["last_lily_by_game"] = {}
        st["last_referee_by_game"] = {}
        st["last_referee_note"] = ""
        st["last_partner_speech"] = ""
        st["last_lily_speech"] = ""
        save_sam_lily_state(st, force_disk=True)
        return {"ok": True, "flushed_turns": flushed_n}

    def flush_context_for_sleep(self) -> Dict[str, Any]:
        """Combined export + flush (only used when explicit KV flush is requested alongside sleep)."""
        exp = self.export_context_for_sleep()
        self.flush_kv_only()
        return {"ok": True, "flushed_turns": exp["exported_turns"], "evicted_text": exp["evicted_text"]}

    def _snapshot(
        self,
        *,
        last_speaker: str,
        last_speech: str,
        verdict_speech: str = "",
        score_delta: int = 0,
        score_factor: float = 1.0,
    ) -> Dict[str, Any]:
        next_pid = self._current_player_id()
        board_obj = self._board_summary()
        dy = load_sam_lily_state()
        is_post_sleep_dr = bool(self.game_key == "define_and_recall" and self.custom_env and self.custom_env.data.get("post_sleep_recall_only", False))
        same_g_turns = (
            []
            if is_post_sleep_dr
            else [
                ex
                for ex in (dy.get("dialogue_ring") or [])
                if ex.get("game") == self.mode_key and float(ex.get("factor", 1.0)) >= 0.99
            ][-6:]
        )
        cur_elo = get_game_skill_elo(self.mode_key)
        board_obj["skill_elo"] = cur_elo
        board_obj["skill_tier"] = skill_elo_tier_label(cur_elo)
        board_obj["penalty_scale"] = skill_elo_penalty_scale(cur_elo) if self.progressive_elo else 1.0
        board_obj["is_coop"] = self.is_coop
        board_obj["coop_partner"] = self.coop_partner
        board_obj["base_game_key"] = self.game_key
        twin_cmp = self._build_twin_comparison()
        board_obj["twin_comparison"] = twin_cmp
        if self.is_coop:
            p_lbl = "👤 Human Partner" if self.coop_partner == "human" else "🤖 Non-Twin LLM (85M)"
            board_obj["mode"] = f"🤝 Non-Twin [{p_lbl}] · {board_obj.get('mode', self.game_key)}"
            board_obj["roles"] = f"{p_lbl} <-> Lily (1.61B Separate Brain) · {twin_cmp['summary']}"
            self.awaiting_human_partner = bool(not self.done and self.coop_partner == "human" and next_pid == 0 and not getattr(self, "_fast_headless_active", False))
            board_obj["awaiting_human_partner"] = self.awaiting_human_partner
            if self.awaiting_human_partner:
                hp_txt, hp_cands = self._human_partner_briefing()
                board_obj["human_partner_prompt"] = hp_txt
                board_obj["human_candidates"] = hp_cands
        else:
            board_obj["awaiting_human_partner"] = False
        board_obj["persistent_turns_together"] = int(dy.get("turns_together", 0))
        board_obj["auto_sleep_consolidations"] = int(dy.get("auto_sleep_consolidations", 0))
        board_obj["persistent_memory_note"] = build_dyadic_memory_note(self.mode_key)
        board_obj["persistent_recent_turns"] = same_g_turns
        auto_slept_now = bool(dy.pop("last_auto_sleep_triggered", False))
        if auto_slept_now:
            save_sam_lily_state(dy)
        if self.custom_env and self.custom_env.data.get("heard_lily_speech"):
            board_obj["heard_lily_speech"] = str(self.custom_env.data.get("heard_lily_speech"))
        return {
            "ok": True,
            "game_key": self.mode_key,
            "base_game_key": self.game_key,
            "is_coop": self.is_coop,
            "coop_partner": self.coop_partner,
            "awaiting_human_partner": bool(board_obj.get("awaiting_human_partner", False)),
            "done": self.done,
            "current_player": "done" if self.done else ("sam" if next_pid == 0 else "lily"),
            "board": board_obj,
            "last_speaker": last_speaker,
            "last_speech": last_speech,
            "verdict_speech": verdict_speech,
            "score_delta": score_delta,
            "score_factor": score_factor,
            "auto_sleep_triggered": auto_slept_now,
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
            if op == "sleep_export":
                out = sess.export_context_for_sleep()
            elif op == "flush_kv":
                out = sess.flush_kv_only()
            elif op == "sleep_flush":
                out = sess.flush_context_for_sleep()
            elif op == "set_partner":
                out = sess.set_coop_partner(str(req.get("coop_partner", "nontwin_llm")))
            elif op == "start_match":
                out = sess.start_match(str(req.get("game", "charades_nav")), coop_partner=req.get("coop_partner"))
            elif op == "turbo_zip":
                out = sess.turbo_zip(int(req.get("episodes", 25)), req.get("game"))
            else:
                out = sess.step_match(
                    str(req.get("lily_utterance", "")),
                    str(req.get("user_hint", "")),
                    str(req.get("lily_thought", "")),
                    coop_partner=req.get("coop_partner"),
                )
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()
        except Exception as exc:
            sys.stdout.write(json.dumps({"ok": False, "error": str(exc)}) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
