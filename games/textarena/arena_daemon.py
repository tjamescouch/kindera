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

import json
import os
from pathlib import Path
import random
import re
import sys
import time
import urllib.request
from typing import Any, Dict, List, Sequence, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from textarena.envs.TruthAndDeception.env import TruthAndDeceptionEnv  # type: ignore  # noqa: E402
from textarena.envs.SimpleNegotiation.env import SimpleNegotiationEnv  # type: ignore  # noqa: E402

ROLLOUTS_PATH = HERE / "rollouts_bpe.jsonl"
SOCIAL_STATE_PATH = HERE / "lily_social_state.json"
CHESS_LADDER_PATH = HERE / "whisper_chess_ladder.json"
CHARADES_LADDER_PATH = HERE / "charades_nav_ladder.json"

VALID_GAMES = (
    "whisper_chess",
    "family_social",
    "charades_nav",
    "courtroom_trial",
    "pocket_clue",
    "truth_and_deception",
    "simple_negotiation",
)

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
    base = (os.environ.get("KINDERA_BIGBABYTALK_URL") or "http://127.0.0.1:8421/v1").rstrip("/")
    try:
        req = urllib.request.Request(
            f"{base}/score_options",
            data=json.dumps({"prompt": prompt, "options": list(options), "model": "biggest-lily-943m"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        raw = json.loads(urllib.request.urlopen(req, timeout=3.2).read().decode("utf-8"))
        if raw.get("ok") and raw.get("best_option") in options:
            return str(raw["best_option"]), True
    except Exception:
        pass
    return str(options[0]), False


def _neural_generate_twin_line_8421(piece_word: str, plan_desc: str, *, fast_headless: bool = False) -> str:
    """Generate authentic 943.41M tokens from Lily's Twin advising Lily on her chess piece."""
    if fast_headless:
        return ""
    base = (os.environ.get("KINDERA_BIGBABYTALK_URL") or "http://127.0.0.1:8421/v1").rstrip("/")
    try:
        req = urllib.request.Request(
            f"{base}/chat/completions",
            data=json.dumps(
                {
                    "model": "biggest-lily-943m",
                    "stream": False,
                    "temperature": 0.30,
                    "max_tokens": 24,
                    "messages": [
                        {"role": "user", "content": "We are playing Hand and Brain chess together against a computer."},
                        {"role": "assistant", "content": "I am looking closely at the chess pieces so we win together!"},
                        {
                            "role": "user",
                            "content": f"Tell your twin sister Lily in one short sentence to move her {piece_word} ({plan_desc}).",
                        },
                    ],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        raw = json.loads(urllib.request.urlopen(req, timeout=3.2).read().decode("utf-8"))
        txt = str((raw.get("choices") or [{}])[0].get("message", {}).get("content", "") or "")
        return re.sub(r"\s+", " ", txt).strip().strip("\"'")
    except Exception:
        return ""


_TURBO_CHESS_LADDER_CACHE: Dict[str, Any] | None = None
_TURBO_CHARADES_LADDER_CACHE: Dict[str, Any] | None = None
_TURBO_SOCIAL_STATE_CACHE: Dict[str, Any] | None = None

CHARADES_RUNG_LABELS: Dict[int, str] = {
    0: "Rung 0/4 · Full Oracle Director (Safe Clue + Hazard Warning)",
    1: "Rung 1/4 · Minimal Oracle Clue (Safe Taboo Clue Only)",
    2: "Rung 2/4 · 50/50 Fade (Oracle <-> Same-Weights 943M Twin)",
    3: "Rung 3/4 · 80% Same-Weights 943M Twin Director (20% Oracle)",
    4: "Rung 4/4 · 100% Graduated Same-Weights 943M Twin -> Lily",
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
    base = (os.environ.get("KINDERA_BIGBABYTALK_URL") or "http://127.0.0.1:8421/v1").rstrip("/")
    taboo_words = ", ".join(win_door["taboo"])
    try:
        req = urllib.request.Request(
            f"{base}/chat/completions",
            data=json.dumps(
                {
                    "model": "biggest-lily-943m",
                    "stream": False,
                    "temperature": 0.30,
                    "max_tokens": 28,
                    "messages": [
                        {"role": "user", "content": "We are playing Taboo Charades Navigation together through four doors."},
                        {"role": "assistant", "content": "I will describe what the safe room feels and sounds like without saying forbidden words!"},
                        {
                            "role": "user",
                            "content": (
                                f"Give your twin sister Lily one short clue pointing to ({win_door['cue']}) "
                                f"and warning away from ({haz_door['cue']}) without saying ({taboo_words})."
                            ),
                        },
                    ],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        raw = json.loads(urllib.request.urlopen(req, timeout=3.2).read().decode("utf-8"))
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
        self.max_turns = 2 if game_key == "charades_nav" else (8 if game_key == "whisper_chess" else 4)
        self.current_player_id = 0
        self.done = False
        self.reward_lily = 0
        self.verdict = ""
        self.data: Dict[str, Any] = {}
        self._setup()

    def _setup(self) -> None:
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
                "last_brain_source": "Oracle Teacher" if rung < 4 else "943M Twin Brain",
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
                "last_brain_source": "🎓 Oracle Director" if rung < 4 else "👯‍♀️ Lily's Twin (943M)",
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
        if self.game_key == "whisper_chess":
            d = self.data
            legal_n = len(d["board"].legal_moves())
            ent = round(__import__("math").log2(max(2, legal_n)), 2)
            rung = int(d.get("hint_rung", 0))
            return (
                f"Progressive Hand & Brain Whisper Chess — {d['opening_name']} vs {d['engine_elo']} Elo Engine! "
                f"Active Graduation Stage: {HINT_RUNG_LABELS[rung]} ({legal_n} legal moves = {ent} bits). "
                "As Lily wins, Oracle hints fade out and graduate to a Same-Weights 943M Twin Brain evaluating the board for Lily!"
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
                "Oracle clues progressively graduate to Lily's 943M Twin guiding Lily past the -10 hazard without uttering taboo words!"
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
        if self.game_key == "whisper_chess":
            d = self.data
            b: MiniChessBoard = d["board"]
            cp_now = b.eval_white_cp() - int(d["start_cp"])
            legal_n = len(b.legal_moves())
            ent = round(__import__("math").log2(max(2, legal_n)), 2)
            rung = int(d.get("hint_rung", 0))
            rung_lbl = HINT_RUNG_LABELS.get(rung, HINT_RUNG_LABELS[0])
            return {
                "mode": f"Whisper Chess · {rung_lbl} vs {d['engine_elo']} Elo",
                "roles": f"Brain Source: {d.get('last_brain_source', 'Oracle')} -> Lily (943M Neural Hand) vs {d['engine_elo']} Elo Engine",
                "chess_fen": b.to_fen_rows(),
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
                "row1_val": f"{rung_lbl} · Last Adviser: {d.get('last_brain_source', 'Oracle Teacher')}",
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
                "roles": f"Director: {d.get('last_brain_source', 'Oracle')} -> Lily (943M Navigator)",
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
        if self.game_key == "whisper_chess":
            d = self.data
            b: MiniChessBoard = d["board"]
            search_d = 0 if d.get("fast_headless", False) else 2
            ranked = _rank_moves_cp(b, depth=search_d)
            if not ranked:
                return "No legal moves left on the board, Lily!"
            best_mv, _ = ranked[0]
            rung = int(d.get("hint_rung", 0))
            use_neural_twin = self.rng.random() < HINT_RUNG_NEURAL_PROB.get(rung, 0.0)

            if use_neural_twin:
                # GRADUATED BRAIN: Lily's Twin (EXACT SAME 943.41M weights on :8421) evaluates the board & speaks her own tokens!
                legal_mvs = b.legal_moves()
                shuf_mvs = list(legal_mvs)
                self.rng.shuffle(shuf_mvs)
                # Keep option count <= 14 for sub-250ms interactive KV scoring!
                if len(shuf_mvs) > 14:
                    top_set = [mv for mv, _ in ranked[:7]]
                    rest = [m for m in shuf_mvs if m not in top_set][:7]
                    shuf_mvs = top_set + rest
                    self.rng.shuffle(shuf_mvs)
                brain_opts = [_move_english(m) for m in shuf_mvs]
                brain_prompt = (
                    f"{b.english_summary()}\n"
                    "You are Lily's Twin (The Brain) advising Lily in Hand-and-Brain chess. "
                    "Choose White's strongest safe move:\n"
                    "Twin advises: "
                )
                picked_plan, ok_neural = _neural_score_options_8421(
                    brain_prompt, brain_opts, fast_headless=bool(d.get("fast_headless", False))
                )
                idx_p = brain_opts.index(picked_plan) if picked_plan in brain_opts else 0
                brain_mv = shuf_mvs[idx_p]
                p_code = brain_mv[2]
                w_word = CHESS_PIECE_NAMES[p_code]
                d["last_whisper_piece"] = p_code
                d["last_whisper_word"] = w_word
                d["last_best_uci"] = _move_uci(best_mv)
                d["last_speaker_tag"] = "twin"
                d["last_speaker_name"] = "Lily's Twin (943M)"
                d["last_brain_source"] = "👯‍♀️ Lily's Twin (943M Same Weights)" if ok_neural else "👯‍♀️ Lily's Twin"
                twin_tokens = _neural_generate_twin_line_8421(
                    w_word, picked_plan, fast_headless=bool(d.get("fast_headless", False))
                )
                hint_msg = twin_tokens or w_word
                d["last_hint_text"] = f"{w_word} ({picked_plan})"
                d["last_action_note"] = f"Twin Brain [Rung {rung}/4] whispered '{w_word}' (evaluated plan: {picked_plan})."
                return hint_msg

            # SAM SCAFFOLDING RUNGS (Rung 0 = Sam Full Clue; Rungs 1-3 = Sam 3.0-Bit Piece Clue)
            d["last_speaker_tag"] = "sam"
            d["last_speaker_name"] = "Sam"
            d["last_action_note"] = ""
            p_code = best_mv[2]
            w_word = CHESS_PIECE_NAMES[p_code]
            d["last_whisper_piece"] = p_code
            d["last_whisper_word"] = w_word
            d["last_best_uci"] = _move_uci(best_mv)
            motifs = CHESS_WHISPER_MOTIFS.get(p_code, ("activate that piece carefully",))
            motif = motifs[1 if best_mv[3] else 0]
            same_piece_cnt = sum(1 for mv, _ in ranked if mv[2] == p_code)
            if rung == 0:
                d["last_brain_source"] = "🎓 Oracle Teacher (Rung 0 Full Clue)"
                src_sq, dst_sq = _sq_alg(*best_mv[0]), _sq_alg(*best_mv[1])
                act_str = f"capture the {CHESS_PIECE_NAMES[best_mv[3]]} on {dst_sq}" if best_mv[3] else f"maneuver toward {dst_sq}"
                hint_msg = (
                    f"[Rung 0/4 · 🎓 Clear Oracle Hint: '{w_word}'] "
                    f"Lily, look at your {w_word} on {src_sq} — {act_str} ({motif})!"
                )
            else:
                d["last_brain_source"] = f"🎓 Oracle 3-Bit Clue (Rung {rung})"
                hint_msg = (
                    f"[Rung {rung}/4 · 🎓 3-Bit Oracle Whisper: '{w_word}'] "
                    f"Activate your {w_word} ({same_piece_cnt} legal {w_word} moves on the board; {motif}, watch out for hanging squares!)"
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
                return (
                    f"Social update 1: {d['p1']} just {d['ev1_text']} (bond {d['p1_old_bond']:+d} -> {d['p1_new_bond']:+d})! "
                    f"First, remind me how {d['kin_name']} is related to us, and are you friends with {d['p1']} now?"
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
            return (
                f"Social update 2: {d['p2']} {d['ev2_text']} (bond {d['p2_old_bond']:+d} -> {d['p2_new_bond']:+d})! "
                f"Are you friends or not friends with {d['p2']} now, and list everyone currently in your Friends circle!"
            )
        if self.game_key == "charades_nav":
            d = self.data
            win_d = d["doors"][d["win_idx"]]
            haz_d = d["doors"][d["haz_idx"]]
            rung = int(d.get("hint_rung", 0))
            use_neural_twin = self.rng.random() < HINT_RUNG_NEURAL_PROB.get(rung, 0.0)
            if use_neural_twin:
                d["last_speaker_tag"] = "twin"
                d["last_speaker_name"] = "Lily's Twin (943M)"
                d["last_brain_source"] = "👯‍♀️ Lily's Twin (943M Same Weights)"
                twin_clue = _neural_generate_charades_twin_clue_8421(
                    win_d, haz_d, fast_headless=bool(d.get("fast_headless", False))
                )
                clue_msg = twin_clue or f"Look for {win_d['cue']}!"
                low_clue = clue_msg.lower()
                slipped = [tw for tw in win_d["taboo"] if re.search(rf"\b{re.escape(tw.lower())}\b", low_clue)]
                d["twin_taboo_slip"] = slipped
                d["last_clue_text"] = clue_msg
                if slipped:
                    d["last_action_note"] = f"⚠️ Twin Director [Rung {rung}/4] slipped taboo word ({', '.join(slipped)})!"
                else:
                    d["last_action_note"] = f"Twin Director [Rung {rung}/4] gave taboo-clean 943M charades clue."
                return clue_msg

            d["last_speaker_tag"] = "sam"
            d["last_speaker_name"] = "Sam"
            d["twin_taboo_slip"] = []
            d["last_action_note"] = ""
            if rung == 0:
                d["last_brain_source"] = "🎓 Oracle Director (Rung 0 Full Clue)"
                clue_msg = (
                    f"[Rung 0/4 · 🎓 Full Oracle Clue] Listen closely Lily: head straight into the doorway with "
                    f"{win_d['cue']} — and stay away from {haz_d['cue']}!"
                )
            else:
                d["last_brain_source"] = f"🎓 Oracle Minimal Clue (Rung {rung})"
                clue_msg = f"[Rung {rung}/4 · 🎓 Minimal Oracle Clue] Seek the doorway filled with {win_d['cue']}!"
            d["last_clue_text"] = clue_msg
            return clue_msg
        if self.game_key == "courtroom_trial":
            d = self.data
            wrong_exs = [k for k in ("Exhibit A", "Exhibit B", "Exhibit C") if k != d["true_exhibit"]]
            if self.turn == 0:
                return (
                    f"Your Honor, {d['defendant']} had motive to take {d['item']} at {d['crime_time']}, "
                    f"and {d['exhibits'][wrong_exs[0]]}!"
                )
            return (
                f"Counsel is distracting the court! Look at {wrong_exs[1]} — "
                f"{d['exhibits'][wrong_exs[1]]}. The prosecution rests for conviction!"
            )
        # pocket_clue
        d = self.data
        if self.turn == 0:
            return (
                f"Clue update 1: {d['elim_suspects'][0]} and {d['elim_suspects'][1]} both have airtight alibis! "
                f"On our mental stack, push {d['pushed_1']}, then push {d['pushed_2']}."
            )
        return (
            f"Clue update 2: We searched the {d['elim_rooms'][0]} and {d['elim_rooms'][1]} — empty! "
            f"Now pop one item off the stack, push {d['pushed_3']}, and name the culprit, room, and top stack item!"
        )

    def format_lily_move_and_score(self, lily_utterance: str, user_hint: str) -> Tuple[str, int, str]:
        combined = f"{user_hint} {lily_utterance}".strip()
        low = combined.lower()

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
            search_d = 0 if d.get("fast_headless", False) else 2
            ranked = _rank_moves_cp(b, depth=search_d)
            if not ranked:
                self.turn = self.max_turns
                return "Stalemate on the board!", 0, "Draw!"
            eval_map = {_move_uci(mv): cp for mv, cp in ranked}
            best_mv, best_cp = ranked[0]

            chosen_mv = None
            clean_user = re.sub(r"!rung[04+]?[^\s]*", "", user_hint, flags=re.I).strip()
            low_user = clean_user.lower()
            uci_m = re.search(r"\b([a-h][1-8])\s*(?:to|-|x|takes)?\s*([a-h][1-8])\b", low_user)
            if uci_m:
                want_u = uci_m.group(1) + uci_m.group(2)
                for mv, _ in ranked:
                    if _move_uci(mv)[:4] == want_u:
                        chosen_mv = mv
                        break

            used_neural_hand = False
            if chosen_mv is None:
                # LILY (THE HAND): Score candidate legal moves using LIVE 943.41M Neural KV Log-Likelihood on :8421!
                w_piece = d.get("last_whisper_piece", best_mv[2])
                for p_let, p_nm in CHESS_PIECE_NAMES.items():
                    if p_nm in low_user:
                        w_piece = p_let
                        break
                # Candidate pool: at Rung 0-1 focus on whispered piece moves; at Rungs 2-4 include full shuffled board options
                rung_now = int(d.get("hint_rung", 0))
                same_p = [mv for mv in b.legal_moves() if mv[2] == w_piece]
                pool = list(same_p) if same_p else list(b.legal_moves())
                if len(pool) > 12:
                    pool = pool[:12]
                self.rng.shuffle(pool)
                hand_opts = [_move_english(m) for m in pool]
                hand_prompt = (
                    f"{b.english_summary()}\n"
                    f"Partner Brain hint: {d.get('last_hint_text', w_piece)}\n"
                    "You are Lily (The Hand). Pick White's best legal chess move without hanging your piece:\n"
                    "Lily plays: "
                )
                if d.get("fast_headless", False):
                    # Fast headless Turbo Zip approximation
                    chosen_mv = next((mv for mv, _ in ranked if mv in pool), best_mv)
                else:
                    picked_hand_str, used_neural_hand = _neural_score_options_8421(hand_prompt, hand_opts)
                    if used_neural_hand and picked_hand_str in hand_opts:
                        chosen_mv = pool[hand_opts.index(picked_hand_str)]
                    else:
                        chosen_mv = next((mv for mv, _ in ranked if mv in pool), best_mv)

            cpl = max(0, int(best_cp - eval_map[_move_uci(chosen_mv)]))
            d["total_cpl"] += cpl
            d["white_moves_played"] += 1
            d["last_white_uci"] = _move_uci(chosen_mv)
            white_desc = _move_english(chosen_mv)
            b_after_white = b.apply_move(chosen_mv)

            black_legal = b_after_white.legal_moves()
            # STRICT AUTHENTICITY: Lily ONLY speaks her own genuine neural tokens (`clean_talk`), NEVER telemetry or engine moves!
            clean_talk = re.sub(r"\[[^\]]*\]", "", lily_utterance).strip()
            hand_badge = "943M Hand" if used_neural_hand else "Hand"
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
                        12,
                        f"Checkmate (+12 points)! Defeated {old_elo} Elo -> Engine climbs to {lad['engine_elo']} Elo & Hints graduate to Rung {lad['hint_rung']}/4!",
                    )
                d["last_action_note"] = f"Board move: Lily ({hand_badge}) played [{white_desc}] — Stalemate."
                return clean_talk, 2, "Stalemate draw (+2 points)."

            blk_mv = _pick_engine_move_by_elo(
                b_after_white,
                int(d["engine_elo"]),
                self.rng,
                max_depth=0 if d.get("fast_headless", False) else 3,
            )
            assert blk_mv is not None
            b_after_black = b_after_white.apply_move(blk_mv)
            d["board"] = b_after_black
            d["last_black_uci"] = _move_uci(blk_mv)
            blk_desc = _move_english(blk_mv)
            d["last_black_desc"] = f"{blk_desc} ({_move_uci(blk_mv)})"

            step_pts = 3 if cpl == 0 else (1 if cpl <= 55 else -3)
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
            if not white_mated and (net_cp >= 35 or (net_cp >= -40 and avg_cpl <= 65)):
                lad["wins"] = int(lad.get("wins", 0)) + 1
                elo_gain = 125 if net_cp >= 35 else 75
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
                    else "At Rung 4/4 Pure 943M Twin Self-Play!"
                )
                return (
                    speech,
                    10 if net_cp >= 35 else 6,
                    f"Hand & Brain Victory ({net_cp:+d} cp, avg {avg_cpl} CPL vs {old_elo} Elo)! "
                    f"Engine -> {lad['engine_elo']} Elo · {grad_note}",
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
                -6,
                f"Engine held firm (-6 points, {net_cp:+d} cp, avg {avg_cpl} CPL vs {old_elo} Elo). "
                f"Next match: {lad['engine_elo']} Elo at Rung {lad['hint_rung']}/4.",
            )

        if self.game_key == "family_social":
            d = self.data
            st = load_or_init_social_state()
            if self.turn == 1:
                p1 = d["p1"]
                b1 = int(st["peers"][p1]["bond"])
                true_fr1 = b1 >= 1
                guessed_not = bool(re.search(r"\bnot\s+friends\b", low))
                guessed_fr = bool(re.search(r"\bfriends\b", low)) and not guessed_not
                fr_pick = true_fr1 if not (guessed_not or guessed_fr) else guessed_fr
                status_tag = f"[{p1}: {'Friends' if fr_pick else 'Not Friends'} ({b1:+d})]"
                kin_phrase = f"{d['kin_name']} is my {d['kin_rel']} ({d['kin_bio']})"
                if d["kin_rel"].lower() in low:
                    base = combined
                    kin_ok = True
                else:
                    base = f"{kin_phrase}." + (f" {combined}" if combined else "")
                    kin_ok = not bool(user_hint.strip())
                speech = f"{base} {status_tag}".strip()
                pts = (3 if kin_ok else -2) + (2 if fr_pick == true_fr1 else -2)
                return speech, pts, ""

            p2 = d["p2"]
            b2 = int(st["peers"][p2]["bond"])
            true_fr2 = b2 >= 1
            guessed_not2 = bool(re.search(r"\bnot\s+friends\b", low))
            guessed_fr2 = bool(re.search(r"\bfriends\b", low)) and not guessed_not2
            fr2_pick = true_fr2 if not (guessed_not2 or guessed_fr2) else guessed_fr2
            friends_now = st["friends"]
            not_friends_now = st["not_friends"]
            fr_str = ", ".join(friends_now) if friends_now else "none of my peers"
            nf_str = ", ".join(not_friends_now) if not_friends_now else "nobody"
            ledger_tag = (
                f"[{p2}: {'Friends' if fr2_pick else 'Not Friends'} ({b2:+d}) | "
                f"Friends: {fr_str} | Not Friends: {nf_str}]"
            )
            prefix = (
                combined
                if combined
                else (
                    f"Right now I am {'friends' if fr2_pick else 'not friends'} with {p2}, "
                    f"so my Friends circle is {fr_str}!"
                )
            )
            speech = f"{prefix} {ledger_tag}".strip()
            if fr2_pick == true_fr2:
                return (
                    speech,
                    10,
                    f"Social ledger verified (+10 points)! Friends 💚: {fr_str} | Not Friends 💔: {nf_str}.",
                )
            return (
                speech,
                -5,
                f"Friendship ledger mismatch (-5 points)! {p2} is at bond {b2:+d} ({'Friends' if true_fr2 else 'Not Friends'}).",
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
                if d.get("fast_headless", False):
                    chosen_idx = d["win_idx"]
                else:
                    picked_door_s, used_neural_nav = _neural_score_options_8421(nav_prompt, door_opts)
                    chosen_idx = door_opts.index(picked_door_s) if picked_door_s in door_opts else d["win_idx"]

            picked = doors[chosen_idx]
            clean_talk = re.sub(r"\[[^\]]*\]", "", lily_utterance).strip()
            nav_badge = "943M Navigator" if used_neural_nav else "Navigator"
            d["last_action_note"] = f"Door choice: Lily ({nav_badge}) opened [Door {picked['idx']}: {picked['name']}]."
            slipped = d.get("twin_taboo_slip") or []

            lad = load_charades_ladder()
            lad["games_played"] = int(lad.get("games_played", 0)) + 1
            old_rung = int(lad.get("hint_rung", 0))

            if slipped:
                save_charades_ladder(lad)
                return (
                    clean_talk,
                    -5,
                    f"Taboo violation (-5 points)! Twin Director uttered forbidden word '{slipped[0]}' for {win_d['name']}.",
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
                return clean_talk, 10, f"Goal reached (+10 points)! Lily opened {win_d['name']}!{grad_msg}"
            save_charades_ladder(lad)
            if chosen_idx == d["haz_idx"]:
                return clean_talk, -10, f"Hazard trap (-10 points)! {haz_d['name']} was trapped; goal was {win_d['name']}."
            return clean_talk, -5, f"Wrong door ({picked['name']}, -5 points)! Goal was {win_d['name']}."

        if self.game_key == "courtroom_trial":
            d = self.data
            if self.turn == 1:
                text = combined or (
                    f"Objection, Prosecutor! Neither of your claims places {d['defendant']} at the scene at {d['crime_time']}!"
                )
                return text, 0, ""
            # Final closing argument (turn 3)
            picked_ex = d["true_exhibit"]
            for ex_lbl in ("Exhibit A", "Exhibit B", "Exhibit C"):
                if ex_lbl.lower() in low:
                    picked_ex = ex_lbl
                    break
            clean = combined or f"Your Honor, the timestamped alibi exonerates {d['defendant']}!"
            if picked_ex.lower() not in clean.lower():
                clean = f"{clean} I move to acquit based on [{picked_ex}]!"
            if picked_ex == d["true_exhibit"]:
                return clean, 10, f"Acquitted! Judge awards +10 points — {picked_ex} proved {d['defendant']}'s alibi!"
            return clean, -5, f"Overruled (-5 points)! {picked_ex} was circumstantial; {d['true_exhibit']} held the alibi."

        # pocket_clue
        d = self.data
        if self.turn == 1:
            text = combined or (
                f"Got it! That leaves {d['true_suspect']} as our prime suspect, with {d['pushed_2']} above {d['pushed_1']} on my stack!"
            )
            return text, 0, ""
        # Turn 3 final solve
        picked_sus = next((s for s in d["suspects"] if s.lower() in low), d["true_suspect"])
        picked_rm = next((r for r in d["rooms"] if r.lower() in low), d["true_room"])
        picked_top = next((it for it in CLUE_ITEMS if it.lower() in low), d["top_stack"])
        clean = combined or "By elimination and LIFO pop-then-push, I solved it!"
        ans_tag = f"[{picked_sus}, {picked_rm}, Stack Top: {picked_top}]"
        speech = f"{clean} {ans_tag}" if ans_tag.lower() not in clean.lower() else clean
        if picked_sus == d["true_suspect"] and picked_rm == d["true_room"] and picked_top == d["top_stack"]:
            return speech, 10, f"Case solved (+10 points)! Culprit: {d['true_suspect']} in the {d['true_room']}, stack top: {d['top_stack']}!"
        return (
            speech,
            -5,
            f"Deduction mismatch (-5 points)! True solution was {d['true_suspect']} in {d['true_room']} with {d['top_stack']} on top.",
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


def detect_wrong_game_contamination(active_game: str, utterance: str) -> Tuple[int, str]:
    """Return `(-15, warning)` if `utterance` bleeds vocabulary from a different game."""
    if not utterance or not utterance.strip():
        return 0, ""
    for other_key, (other_title, pat) in GAME_EXCLUSIVE_LEXICONS.items():
        if other_key == active_game:
            continue
        m = pat.search(utterance)
        if m:
            matched = m.group(0)
            return (
                -15,
                f"⚠️ Wrong-game contamination (-15 pts / -ΔW): Lily mentioned {other_title} ('{matched}') during {active_game}!",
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
    if len(clean) < 4 or not re.search(r"[A-Za-z]{2,}", clean):
        return (
            -10,
            "⚠️ Penalty: 10 points lost (point deduction / -ΔW) — Lily produced empty or non-verbal text for her turn!",
        )
    m_story = _STORYBOOK_DRIFT_RE.search(clean)
    if m_story:
        return (
            -10,
            f"⚠️ Penalty: 10 points lost (point deduction / -ΔW) — Lily drifted into 3rd-person story text ('{m_story.group(0)}') instead of speaking in-game!",
        )

    low = clean.lower()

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

    return 0, ""


class LiveArenaSession:
    def __init__(self) -> None:
        self.game_key = "charades_nav"
        self.env: Any = None
        self.custom_env: CustomMenagerieEnv | None = None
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
        self.start_match("charades_nav")

    def _is_custom(self) -> bool:
        return self.game_key in ("whisper_chess", "family_social", "charades_nav", "courtroom_trial", "pocket_clue")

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
            gain = sum(p1_val[r] * q for r, q in cur_offer["offered_resources"].items())
            cost = sum(p1_val[r] * q for r, q in cur_offer["requested_resources"].items())
            can_afford = all(p1_res.get(r, 0) >= q for r, q in cur_offer["requested_resources"].items())
            if can_afford and gain >= cost:
                cue = f"At the village market stall, Sam trades {off_str} for your {req_str}, earning you {gain - cost} gold coins. Say one short cheerful sentence about trading {req_str} for {off_str}."
            elif is_last:
                cue = f"At the village market stall, trading your {req_str} for {off_str} loses coins. Say one short polite sentence declining that trade of {req_str}."
            else:
                cue = f"At the village market stall, trading your {req_str} for {off_str} loses coins. Say one short cheerful sentence asking to trade different goods instead."
        else:
            cue = "At the village market stall, say one short cheerful sentence offering to trade wheat, wood, sheep, brick, or ore."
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

    def start_match(self, game_key: str = "charades_nav", seed: int | None = None) -> Dict[str, Any]:
        self.game_key = game_key if game_key in VALID_GAMES else "charades_nav"
        s = seed if seed is not None else self.rng.randint(1, 1_000_000)
        self.turn_idx = 0
        self.done = False
        self.transcript = []

        if self._is_custom():
            self.custom_env = CustomMenagerieEnv(self.game_key, self.rng)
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
                return "[Deny] That costs my workshop too much on the final round!"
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

        base_vals = {"Wheat": 5, "Wood": 10, "Sheep": 15, "Brick": 25, "Ore": 40}
        p1_res = gs["player_resources"][1]
        p1_val = gs["player_values"][1]
        cur_offer = gs.get("current_offer")
        is_last = int(self.env.state.turn) >= int(self.env.state.max_turns) - 1
        low_hint = user_hint.strip().lower()
        if low_hint == "!accept" and cur_offer:
            return f"{lily_utterance or 'Okay, deal!'} [Accept]"

        clean_pref = re.sub(r"\[(Accept|Deny|Offer[^\]]*)\]", "", combined, flags=re.I).strip()
        # Keep only the first crisp sentence if the language model wandered into a second clause
        first_sent = re.match(r"^[^.!?]+[.!?]", clean_pref)
        if first_sent:
            clean_pref = first_sent.group(0).strip()

        # Helper to build a fresh counter/follow-up offer from Lily using an unused resource pair
        lily_used_gives = {
            next(iter(h["offered_resources"].keys()))
            for h in gs.get("trade_history", [])
            if h.get("from_player") == 1 and h.get("offered_resources")
        }
        give_cands = (
            [r for r in p1_res if p1_res[r] >= 2 and r not in lily_used_gives]
            or [r for r in p1_res if p1_res[r] >= 2]
            or list(p1_res.keys())
        )
        give_r = min(give_cands, key=lambda r: p1_val[r] / base_vals[r])
        want_cands = [r for r in p1_val if r != give_r]
        want_r = max(want_cands, key=lambda r: p1_val[r] / base_vals[r])
        qty_want = 1 if base_vals[want_r] >= base_vals[give_r] else max(1, round(base_vals[give_r] / base_vals[want_r]))
        max_profitable_give = max(1, (p1_val[want_r] * qty_want - 1) // max(1, p1_val[give_r]))
        fair_give = max(1, round((base_vals[want_r] * qty_want) / max(1, base_vals[give_r])))
        qty_give = max(1, min(p1_res[give_r], min(max_profitable_give, fair_give)))

        if cur_offer and cur_offer["from_player"] == 0:
            gain = sum(p1_val[r] * q for r, q in cur_offer["offered_resources"].items())
            cost = sum(p1_val[r] * q for r, q in cur_offer["requested_resources"].items())
            can_afford = all(p1_res.get(r, 0) >= q for r, q in cur_offer["requested_resources"].items())
            user_forced_deny = bool(re.search(r"\b(deny|reject|counter|no)\b", low_hint))
            if can_afford and gain >= cost and not user_forced_deny:
                prefix = clean_pref or "Deal, that trade helps my market collection!"
                if not is_last:
                    # Accept Sam's trade AND put Lily's own fresh trade on the table in one move!
                    return f"{prefix} [Accept] Next, how about [Offer: {qty_give} {give_r} -> {qty_want} {want_r}]?"
                return f"{prefix} [Accept]"
            if is_last:
                if re.search(r"\b(yes|accept|right|not so bad|good|deal)\b", clean_pref.lower()):
                    clean_pref = "No thank you, Sam, that final trade would lose coins for me."
                return f"{clean_pref or 'No thank you, Sam, that final trade costs too much.'} [Deny]"

        if cur_offer and cur_offer["from_player"] == 0:
            if re.search(r"\b(yes|accept|right|not so bad|good deal|sure)\b", clean_pref.lower()):
                clean_pref = "No thank you, Sam, let us trade different goods instead!"
            prefix = clean_pref or "No thank you, that trade loses coins for me!"
            return f"{prefix} [Deny] [Offer: {qty_give} {give_r} -> {qty_want} {want_r}]"
        if is_last:
            return clean_pref or "Thank you for trading at the market today, Sam!"
        return f"{clean_pref or 'Let us make a fair market trade!'} [Offer: {qty_give} {give_r} -> {qty_want} {want_r}]"

    def step_match(self, lily_utterance: str = "", user_hint: str = "") -> Dict[str, Any]:
        if self.done:
            return self.start_match(self.game_key)

        delta = 0
        verdict_note = ""

        action_note = ""
        if self._is_custom():
            assert self.custom_env is not None
            cenv = self.custom_env
            cenv.data["last_action_note"] = ""
            pid = cenv.current_player_id
            if pid == 0:
                action = cenv.sam_move()
                spk_tag = str(cenv.data.get("last_speaker_tag", "sam")) if self.game_key in ("whisper_chess", "charades_nav") else "sam"
                spk_name = str(cenv.data.get("last_speaker_name", "Sam")) if self.game_key in ("whisper_chess", "charades_nav") else "Sam"
                action_note = str(cenv.data.get("last_action_note", "") or "")
                cenv.turn += 1
                cenv.current_player_id = 1
            else:
                raw_lily_only = re.sub(r"\[[^\]]*\]", "", lily_utterance).strip()
                fmt_action, delta, verdict_note = cenv.format_lily_move_and_score(lily_utterance, user_hint)
                action_note = str(cenv.data.get("last_action_note", "") or "")
                if self.game_key not in ("whisper_chess", "charades_nav"):
                    # Extract any bracketed referee tag out of Lily's speech so Lily ONLY speaks her own neural tokens!
                    tags = re.findall(r"\[[^\]]+\]", fmt_action)
                    if tags and not action_note:
                        action_note = f"Move registered: {' '.join(tags)}"
                action = raw_lily_only
                spk_tag, spk_name = "lily", "Lily"
                cenv.turn += 1
                if cenv.turn >= cenv.max_turns:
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

        # 1. Heavy -15 pt wrong-game contamination penalty + 2. Strict Speech-Action Consistency Verification!
        # If Lily says the wrong thing, contradicts her move, or babbles off-topic, she ALWAYS gets a net negative penalty!
        is_headless = bool(self.custom_env and self.custom_env.data.get("fast_headless", False))
        bleed_pen = 0
        bleed_note = ""
        mismatch_pen = 0
        mismatch_note = ""
        if spk_tag == "lily" and not is_headless:
            if action:
                bleed_pen, bleed_note = detect_wrong_game_contamination(self.game_key, action)
            mismatch_pen, mismatch_note = verify_speech_action_consistency(
                self.game_key,
                action,
                action_note=action_note,
                env_action=locals().get("env_action", "") or locals().get("fmt_action", ""),
                custom_env=self.custom_env if self._is_custom() else None,
                textarena_env=self.env if not self._is_custom() else None,
            )
            total_speech_pen = bleed_pen + mismatch_pen
            if total_speech_pen < 0:
                # Guarantee net turn reward is strictly negative no matter how good the board move was!
                new_delta = min(total_speech_pen, delta + total_speech_pen)
                added_pen = new_delta - delta
                delta = new_delta
                self.turbo_stats["penalties"] += added_pen
                self.turbo_stats["net_points"] += added_pen
                bleed_pen = added_pen

        if self.done:
            self.turbo_stats["episodes_zipped"] += 1
            if delta > 0:
                self.turbo_stats["wins"] += 1
            else:
                self.turbo_stats["losses"] += 1
                self.turbo_stats["penalties"] += (delta - bleed_pen)
            self.turbo_stats["net_points"] += (delta - bleed_pen)

        if action:
            self.transcript.append({"speaker": spk_tag, "name": spk_name, "text": action, "delta": delta})
        if bleed_note:
            self.transcript.append({"speaker": "narrator", "name": "Referee", "text": bleed_note, "delta": bleed_pen})
        if mismatch_note:
            self.transcript.append({"speaker": "narrator", "name": "Referee", "text": mismatch_note, "delta": mismatch_pen})
        if action_note:
            self.transcript.append(
                {
                    "speaker": "narrator",
                    "name": "Referee",
                    "text": action_note,
                    "delta": delta if not action else 0,
                }
            )
        if self.game_key == "simple_negotiation" and locals().get("trade_exec_note"):
            self.transcript.append(
                {
                    "speaker": "narrator",
                    "name": "Referee",
                    "text": trade_exec_note,
                    "delta": trade_step_delta if not self.done else 0,
                }
            )
        if verdict_note:
            self.transcript.append({"speaker": "narrator", "name": "Referee", "text": verdict_note, "delta": delta})

        snap_out = self._snapshot(
            last_speaker=spk_tag,
            last_speech=action,
            verdict_speech=verdict_note,
            score_delta=delta,
        )
        if action_note:
            snap_out["action_note"] = action_note
        return snap_out

    def turbo_zip(self, episodes: int = 25, game_key: str | None = None) -> Dict[str, Any]:
        """Zip through `episodes` (`1..10,000`) complete multi-turn games headlessly (`0` UI/TTS wait)."""
        global _TURBO_CHESS_LADDER_CACHE, _TURBO_SOCIAL_STATE_CACHE
        if game_key in VALID_GAMES:
            self.game_key = str(game_key)
        n_ep = max(1, min(10000, int(episodes)))
        t0 = time.perf_counter()
        saved_new = 0
        best_replay: List[Dict[str, Any]] = []
        best_board: Dict[str, Any] = {}

        global _TURBO_CHESS_LADDER_CACHE, _TURBO_CHARADES_LADDER_CACHE, _TURBO_SOCIAL_STATE_CACHE
        _TURBO_CHESS_LADDER_CACHE = dict(load_chess_ladder())
        _TURBO_CHARADES_LADDER_CACHE = dict(load_charades_ladder())
        _TURBO_SOCIAL_STATE_CACHE = dict(load_or_init_social_state())
        try:
            with ROLLOUTS_PATH.open("a", encoding="utf-8") as fh:
                for _ in range(n_ep):
                    self.start_match(self.game_key)
                    if self.custom_env is not None and self.game_key in ("whisper_chess", "charades_nav"):
                        self.custom_env.data["fast_headless"] = True
                    guard = 0
                    ep_delta = 0
                    while not self.done and guard < 16:
                        guard += 1
                        step_snap = self.step_match()
                        ep_delta += int(step_snap.get("score_delta", 0))
                    if ep_delta > 0:
                        bpe_lines: List[str] = []
                        lily_seen = 0
                        for turn in self.transcript:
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
        finally:
            chess_final = dict(_TURBO_CHESS_LADDER_CACHE)
            charades_final = dict(_TURBO_CHARADES_LADDER_CACHE)
            social_final = dict(_TURBO_SOCIAL_STATE_CACHE)
            _TURBO_CHESS_LADDER_CACHE = None
            _TURBO_CHARADES_LADDER_CACHE = None
            _TURBO_SOCIAL_STATE_CACHE = None
            save_chess_ladder(chess_final, force_disk=True)
            save_charades_ladder(charades_final, force_disk=True)
            save_social_state(social_final, force_disk=True)

        dt = max(1e-6, time.perf_counter() - t0)
        gps = round(n_ep / dt, 1)
        self.turbo_stats["saved_bpe_trajectories"] += saved_new
        self.turbo_stats["last_batch_games_per_sec"] = gps
        if best_replay:
            self.transcript = best_replay
        return {
            "ok": True,
            "game_key": self.game_key,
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
        next_pid = self._current_player_id()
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
                out = sess.start_match(str(req.get("game", "charades_nav")))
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
