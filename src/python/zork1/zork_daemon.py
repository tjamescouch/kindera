#!/usr/bin/env python3
"""Headless JSON-line Z-machine daemon running MIT-licensed Zork I (`zork1.z3`) via MIT `xyppy`.

Protocol (1 JSON object per line on stdin -> 1 JSON object per line on stdout):
  - Startup automatically emits the initial boot/room state.
  - `{"op": "cmd", "command": "open mailbox"}` -> steps Z-machine to next input prompt.
  - `{"op": "reset"}` -> fresh Z-machine boot at West of House.
  - `{"op": "quit"}` -> clean exit.

Also extracts Z-machine v3 status registers directly from RAM:
  - Global 0 (`var 16`): current Room Object ID -> `ops_impl.get_obj_str(env, room_id)`
  - Global 1 (`var 17`): signed 16-bit Score (`/ 350` in Zork I)
  - Global 2 (`var 18`): unsigned 16-bit Moves count
and proposes grounded Infocom ZIL parser candidates from objects/exits mentioned in the
current room text so Bigger-Lily (201.94M) can select actions via her weights without
syntax errors or hardcoded walkthroughs.
"""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import random
import re
import sys
import time
from typing import Deque, Dict, List, Set, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from xyppy import ops, ops_impl, zenv  # type: ignore  # noqa: E402


class _InputPause(Exception):
    """Raised when Z-machine `sread` requests the next player command."""


class _Options:
    no_slow_scroll = True


class HeadlessZScreen:
    """Pure-memory Z-machine screen replacement (never touches termios/tty)."""

    def __init__(self, env) -> None:
        self.env = env
        self.chunks: List[str] = []
        self.pending_inputs: Deque[str] = deque()

    def first_draw(self) -> None:
        pass

    def blank_top_win(self) -> None:
        pass

    def blank_bottom_win(self) -> None:
        pass

    def flush(self) -> None:
        pass

    def scroll(self, count_lines: bool = True) -> None:
        pass

    def scroll_top_line_only(self) -> None:
        pass

    def update_seen_lines(self) -> None:
        pass

    def write(self, text: str) -> None:
        # Window 0 is the main story transcript; window 1 is top status bar overlay.
        if getattr(self.env, "current_window", 0) == 0:
            self.chunks.append(text)

    def drain_text(self) -> str:
        raw = "".join(self.chunks)
        self.chunks.clear()
        # Strip trailing '>' prompt so UI renders prompts cleanly
        cleaned = re.sub(r"\n?>\s*$", "", raw.replace("\r\n", "\n")).strip()
        return cleaned

    def get_line_of_input(self, prompt: str = "", prefilled: str = "") -> str:
        if not self.pending_inputs:
            raise _InputPause()
        return self.pending_inputs.popleft()

    def getch_or_esc_seq(self) -> str:
        return "\n"


# Common interactive Zork nouns -> grounded Infocom ZIL verb templates
_OBJECT_ACTIONS: Dict[str, Tuple[str, ...]] = {
    "mailbox": ("open mailbox", "examine mailbox"),
    "leaflet": ("read leaflet", "take leaflet"),
    "window": ("open window", "enter window", "examine window"),
    "door": ("open door", "unlock door"),
    "trap": ("open trap door", "go down"),
    "trapdoor": ("open trapdoor", "go down"),
    "rug": ("move rug", "examine rug"),
    "carpet": ("move rug", "look under rug"),
    "sack": ("open sack", "take sack"),
    "garlic": ("take garlic",),
    "lunch": ("take lunch",),
    "bottle": ("take bottle", "open bottle"),
    "lantern": ("take lantern", "turn on lantern"),
    "lamp": ("take lamp", "turn on lamp"),
    "sword": ("take sword", "examine sword"),
    "knife": ("take knife",),
    "rope": ("take rope",),
    "troll": ("attack troll with sword",),
    "nest": ("take nest", "examine nest"),
    "egg": ("take egg", "examine egg"),
    "tree": ("climb tree", "up"),
    "leaves": ("count leaves", "move leaves"),
    "grating": ("open grating", "examine grating"),
    "painting": ("take painting", "examine painting"),
    "case": ("open trophy case", "put egg in case", "put painting in case"),
    "altar": ("pray", "examine altar"),
    "book": ("read book", "take book"),
    "candles": ("take candles",),
    "matches": ("take matchbook",),
    "bell": ("take bell", "ring bell"),
}

_DIRECTION_MAP: Tuple[Tuple[str, str], ...] = (
    ("north", "go north"),
    ("south", "go south"),
    ("east", "go east"),
    ("west", "go west"),
    ("northeast", "northeast"),
    ("northwest", "northwest"),
    ("southeast", "southeast"),
    ("southwest", "southwest"),
    ("up", "up"),
    ("stairs", "up"),
    ("climb", "up"),
    ("down", "down"),
    ("below", "down"),
    ("inside", "enter"),
)


class HeadlessZorkVM:
    def __init__(self, story_path: Path) -> None:
        self.story_bytes = story_path.read_bytes()
        self.env = None
        self.screen: HeadlessZScreen | None = None
        self.score = 0
        self.moves = 0
        self.room = "West of House"
        self.last_room_text: Dict[str, str] = {}
        self.tried_in_room: Dict[str, Set[str]] = {}
        self.boot()

    def _run_until_prompt(self, max_ops: int = 250_000) -> Tuple[str, bool]:
        assert self.env is not None and self.screen is not None
        halted = False
        for _ in range(max_ops):
            # Snapshot PC before stepping so if `sread` pauses waiting for input,
            # we rewind PC to the start of `sread` cleanly for the next command!
            saved_pc = self.env.pc
            try:
                zenv.step(self.env)
            except _InputPause:
                self.env.pc = saved_pc
                break
            except SystemExit:
                halted = True
                break
        text = self.screen.drain_text()
        self._refresh_status(text)
        return text, halted

    def _refresh_status(self, latest_text: str) -> None:
        assert self.env is not None
        try:
            room_obj = ops_impl.get_var(self.env, 16, pop_stack=False)
            raw_score = ops_impl.get_var(self.env, 17, pop_stack=False)
            raw_moves = ops_impl.get_var(self.env, 18, pop_stack=False)
            if room_obj > 0:
                r_name = ops_impl.get_obj_str(self.env, room_obj).strip()
                if r_name:
                    self.room = r_name
            self.score = raw_score - 65536 if raw_score >= 32768 else raw_score
            self.moves = raw_moves
        except Exception:
            pass
        if latest_text and len(latest_text) > 25:
            self.last_room_text[self.room] = latest_text

    def _inspect_world_tree(self) -> Tuple[List[str], List[str]]:
        """Read exact live Room Objects and Player Inventory (`obj 44 = cretin`) from Z-machine RAM."""
        assert self.env is not None
        inventory: List[str] = []
        room_objects: List[str] = []
        try:
            room_id = ops_impl.get_var(self.env, 16, pop_stack=False)

            def walk_children(parent_id: int, depth: int = 0) -> List[str]:
                items: List[str] = []
                if parent_id <= 0 or depth > 2:
                    return items
                cur = ops_impl.get_child_num(self.env, parent_id)
                guard = 0
                while cur and guard < 32:
                    guard += 1
                    name = ops_impl.get_obj_str(self.env, cur).strip()
                    if cur != 44 and name and name.lower() not in ("cretin", "it", "hands", "me"):
                        sub = walk_children(cur, depth + 1)
                        items.append(f"{name} ({', '.join(sub)})" if sub else name)
                    cur = ops_impl.get_sibling_num(self.env, cur)
                return items

            inventory = walk_children(44, 0)
            if room_id > 0:
                room_objects = walk_children(room_id, 0)
        except Exception:
            pass
        return inventory, room_objects

    def boot(self) -> Dict[str, object]:
        self.env = zenv.Env(self.story_bytes, _Options())
        self.screen = HeadlessZScreen(self.env)
        self.env.screen = self.screen
        ops.setup_opcodes(self.env)
        self.tried_in_room.clear()
        self.last_room_text.clear()
        text, halted = self._run_until_prompt()
        inv, robjs = self._inspect_world_tree()
        return {
            "ok": True,
            "halted": halted,
            "room": self.room,
            "score": self.score,
            "max_score": 350,
            "score_delta": 0,
            "moves": self.moves,
            "text": text,
            "inventory": inv,
            "room_objects": robjs,
            "candidates": self.propose_candidates(text),
        }

    def step(self, command: str) -> Dict[str, object]:
        assert self.screen is not None
        cmd_clean = re.sub(r"\s+", " ", command.strip().lower()) or "look"
        prev_score = self.score
        prev_room = self.room
        self.tried_in_room.setdefault(prev_room, set()).add(cmd_clean)
        self.screen.pending_inputs.append(cmd_clean)
        text, halted = self._run_until_prompt()
        delta = self.score - prev_score
        inv, robjs = self._inspect_world_tree()
        return {
            "ok": True,
            "halted": halted,
            "command": cmd_clean,
            "prev_room": prev_room,
            "room": self.room,
            "score": self.score,
            "max_score": 350,
            "score_delta": delta,
            "moves": self.moves,
            "text": text,
            "inventory": inv,
            "room_objects": robjs,
            "candidates": self.propose_candidates(text),
        }

    def propose_candidates(self, latest_text: str) -> List[str]:
        """Extract 6-10 valid Infocom parser commands grounded in visible room nouns & compass exits."""
        context_low = f"{self.room} {self.last_room_text.get(self.room, '')} {latest_text}".lower()
        tried = self.tried_in_room.get(self.room, set())
        fresh_obj_cmds: List[str] = []
        fallback_cmds: List[str] = []

        # Special high-affordance state cues from Zork output (strictly actual darkness, not "a dark staircase")
        if "pitch black" in context_low or "eaten by a grue" in context_low or "too dark to see" in context_low:
            for c in ("turn on lantern", "turn on lamp", "up", "go north", "go west"):
                if c not in tried and c not in fresh_obj_cmds:
                    fresh_obj_cmds.append(c)

        words = set(re.findall(r"[a-z]+", context_low))
        for noun, acts in _OBJECT_ACTIONS.items():
            if noun == "door" and ("no door here" in context_low or "boarded front door" in context_low) and "trap" not in words:
                continue
            if noun in words:
                for a in acts:
                    if a not in tried:
                        if a not in fresh_obj_cmds:
                            fresh_obj_cmds.append(a)
                    elif a not in fallback_cmds:
                        fallback_cmds.append(a)

        dir_cmds: List[str] = []
        for kw, d_cmd in _DIRECTION_MAP:
            if kw in words and d_cmd not in tried and d_cmd not in dir_cmds:
                dir_cmds.append(d_cmd)

        # Always offer core unexplored compass directions so she can navigate around the house & underground
        for core_dir in ("go north", "go east", "go south", "go west", "enter", "up", "down"):
            if core_dir not in tried and core_dir not in dir_cmds:
                dir_cmds.append(core_dir)

        combined: List[str] = []
        for c in (*fresh_obj_cmds[:5], *dir_cmds[:4], "inventory", "look", *fallback_cmds[:3]):
            if c not in combined:
                combined.append(c)
            if len(combined) >= 8:
                break
        return combined or ["look", "go north", "go east", "go south", "go west"]

    def turbo_zip(self, steps: int = 25) -> Dict[str, object]:
        """Zip through `steps` (`1..5000`) Z-machine moves headlessly at full CPU speed!"""
        n_steps = max(1, min(5000, int(steps)))
        rng = random.Random()
        t0 = time.perf_counter()
        start_score = self.score
        total_gained = 0
        penalties = 0
        rooms_seen: List[str] = [self.room]
        history_tail: List[Dict[str, object]] = []
        recent_cmds: List[str] = []
        cands = self.propose_candidates(self.last_room_text.get(self.room, ""))

        for _ in range(n_steps):
            pool = [c for c in cands if c not in ("inventory", "look") and c not in recent_cmds[-3:]]
            if not pool:
                pool = [c for c in cands if c != "inventory"] or ["go north", "go east", "go south", "go west"]
            # Prefer top scene-grounded object/exit action with slight epsilon exploration
            cmd = pool[0] if rng.random() < 0.72 else rng.choice(pool)
            prev_rm = self.room
            snap = self.step(cmd)
            recent_cmds.append(cmd)
            if len(recent_cmds) > 8:
                recent_cmds.pop(0)
            txt = str(snap.get("text", ""))
            d_sc = int(snap.get("score_delta", 0))  # type: ignore[arg-type]
            if d_sc > 0:
                total_gained += d_sc
            pen = 0
            if re.search(r"you have died|eaten by a grue|killed you", txt, re.I):
                pen = -5
            elif re.search(r"can't go that way|securely fastened|window is closed|already open|nothing happens|boarded", txt, re.I):
                pen = -1
            penalties += pen
            if self.room not in rooms_seen:
                rooms_seen.append(self.room)
            history_tail.append(
                {
                    "room": self.room,
                    "prev_room": prev_rm,
                    "score": self.score,
                    "moves": self.moves,
                    "score_delta": d_sc,
                    "penalty_delta": pen,
                    "command": cmd,
                    "text": txt,
                }
            )
            if len(history_tail) > 14:
                history_tail.pop(0)
            if snap.get("halted"):
                boot_snap = self.boot()
                cands = list(boot_snap.get("candidates", []))  # type: ignore[arg-type]
            else:
                cands = list(snap.get("candidates", []))  # type: ignore[arg-type]

        dt = max(1e-6, time.perf_counter() - t0)
        sps = round(n_steps / dt, 1)
        inv, robjs = self._inspect_world_tree()
        return {
            "ok": True,
            "turbo_steps": n_steps,
            "elapsed_ms": round(dt * 1000.0, 1),
            "steps_per_sec": sps,
            "start_score": start_score,
            "score": self.score,
            "score_gained": total_gained,
            "penalties": penalties,
            "max_score": 350,
            "room": self.room,
            "moves": self.moves,
            "rooms_discovered": rooms_seen,
            "inventory": inv,
            "room_objects": robjs,
            "candidates": cands,
            "history_tail": history_tail,
            "text": str(history_tail[-1]["text"]) if history_tail else "",
        }


def main() -> int:
    story_p = (HERE.parent.parent.parent / "files" / "zork1" / "zork1.z3") if (HERE.parent.parent.parent / "files" / "zork1" / "zork1.z3").exists() else (HERE / "zork1.z3")
    vm = HeadlessZorkVM(story_p)
    sys.stdout.write(json.dumps(vm.boot()) + "\n")
    sys.stdout.flush()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as exc:
            sys.stdout.write(json.dumps({"ok": False, "error": str(exc)}) + "\n")
            sys.stdout.flush()
            continue

        op = req.get("op", "cmd")
        if op == "quit":
            break
        if op == "reset":
            out = vm.boot()
        elif op == "turbo_zip":
            out = vm.turbo_zip(int(req.get("steps", 25)))
        else:
            out = vm.step(str(req.get("command", "look")))
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
