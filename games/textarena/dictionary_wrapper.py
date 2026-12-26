"""Encapsulated English Dictionary Wrapper for Kindera Python Arena Daemon.

Centralizes every dictionary lookup (`/usr/share/dict/words`, `/usr/share/dict/web2`,
`/usr/share/dict/connectives`, `supplemental-dictionary.txt` including `goodbye`,
`faker-names.txt`, contractions, and Princeton WordNet morphological lemmas)
behind one wrapper so no game or validator reads system dictionary files directly.
"""
from __future__ import annotations

from pathlib import Path
import re
from typing import Iterable, List, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
GAMES_SRC_DIR = HERE.parent.parent / "src" / "games"

SYSTEM_DICT_PATHS: Tuple[Path, ...] = (
    Path("/usr/share/dict/words"),
    Path("/usr/share/dict/web2"),
    Path("/usr/dict/words"),
)
SYSTEM_CONNECTIVE_PATHS: Tuple[Path, ...] = (
    Path("/usr/share/dict/connectives"),
)

BUILTIN_SUPPLEMENTAL_WORDS: Tuple[str, ...] = (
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
    "coordinate", "coordinates", "coordinated", "coordinating", "coordination",
    "anticoordination", "pebble", "pebbles", "harbor", "harbors", "lantern", "lanterns",
    "compass", "compasses", "meadow", "meadows", "zephbell",
)

FAKER_CITY_SUFFIXES: Tuple[str, ...] = (
    "borough", "chester", "burgh", "ville", "shire", "mouth", "haven",
    "town", "land", "berg", "bury", "view", "port", "stad", "furt", "fort", "side", "ton",
)


class EnglishDictionaryWrapper:
    """Single-source-of-truth wrapper around system dictionaries + supplemental vocabulary."""

    def __init__(self) -> None:
        self._supplemental: Set[str] | None = None
        self._faker_names: Set[str] | None = None
        self._headwords: Set[str] | None = None
        self._connectives: Set[str] | None = None
        self._full_validation: Set[str] | None = None
        self._has_system_dict: bool = False
        self._runtime_extras: Set[str] = set()
        self._wn_checked: bool = False
        self._wn: object | None = None

    def get_supplemental_words(self) -> Set[str]:
        if self._supplemental is None:
            words: Set[str] = set(BUILTIN_SUPPLEMENTAL_WORDS)
            for cand in (
                GAMES_SRC_DIR / "supplemental-dictionary.txt",
                HERE.parent.parent / "dist" / "games" / "supplemental-dictionary.txt",
            ):
                if cand.is_file():
                    try:
                        for ln in cand.read_text(encoding="utf-8", errors="ignore").splitlines():
                            w = ln.strip().lower()
                            if w and not w.startswith("#"):
                                words.add(w)
                        break
                    except Exception:
                        pass
            words |= self._runtime_extras
            self._supplemental = words
        return self._supplemental

    def add_words(self, words: Iterable[str]) -> None:
        for raw in words:
            w = str(raw or "").strip().lower()
            if not w:
                continue
            self._runtime_extras.add(w)
            if self._supplemental is not None:
                self._supplemental.add(w)
            if self._headwords is not None and w.isalpha():
                self._headwords.add(w)
            if self._full_validation is not None:
                self._full_validation.add(w)

    def get_faker_names(self) -> Set[str]:
        if self._faker_names is None:
            names: Set[str] = set()
            for cand in (
                GAMES_SRC_DIR / "faker-names.txt",
                HERE.parent.parent / "dist" / "games" / "faker-names.txt",
            ):
                if cand.is_file():
                    try:
                        for ln in cand.read_text(encoding="utf-8", errors="ignore").splitlines():
                            w = ln.strip().lower()
                            if w:
                                names.add(w)
                        if names:
                            break
                    except Exception:
                        pass
            if not names:
                try:
                    from bigbabytalk.faker_entities import all_faker_entity_tokens
                    names = set(all_faker_entity_tokens())
                except Exception:
                    pass
            self._faker_names = names
        return self._faker_names

    def get_headwords(self, *, min_len: int = 3, max_len: int = 13) -> Set[str]:
        if self._headwords is None:
            words: Set[str] = set()
            for dp in SYSTEM_DICT_PATHS:
                if dp.is_file():
                    try:
                        with dp.open("r", encoding="utf-8", errors="ignore") as fh:
                            for ln in fh:
                                w = ln.strip()
                                if min_len <= len(w) <= max_len and w.isalpha() and w.islower():
                                    words.add(w)
                        if words:
                            break
                    except Exception:
                        pass
            for sw in self.get_supplemental_words():
                if min_len <= len(sw) <= max_len and sw.isalpha():
                    words.add(sw)
            self._headwords = words
        return self._headwords

    def get_connectives(self, seed_stopwords: Iterable[str] = ()) -> Set[str]:
        if self._connectives is None:
            conn: Set[str] = {str(w).strip().lower() for w in seed_stopwords if str(w).strip()}
            for cp in SYSTEM_CONNECTIVE_PATHS:
                if cp.is_file():
                    try:
                        for ln in cp.read_text(encoding="utf-8", errors="ignore").splitlines():
                            w = ln.strip().lower()
                            if w and w.isalpha():
                                conn.add(w)
                    except Exception:
                        pass
            self._connectives = conn
        else:
            for w in seed_stopwords:
                ws = str(w).strip().lower()
                if ws:
                    self._connectives.add(ws)
        return self._connectives

    def get_full_validation_set(self, extra_known: Iterable[str] = ()) -> Set[str]:
        if self._full_validation is None:
            words: Set[str] = set(self.get_supplemental_words())
            sys_cnt = 0
            for dp in (*SYSTEM_DICT_PATHS, *SYSTEM_CONNECTIVE_PATHS):
                if dp.is_file():
                    try:
                        with dp.open("r", encoding="utf-8", errors="ignore") as fh:
                            for ln in fh:
                                w = ln.strip().lower()
                                if w:
                                    words.add(w)
                                    sys_cnt += 1
                    except Exception:
                        pass
            self._has_system_dict = sys_cnt >= 5000
            words |= self.get_faker_names()
            self._full_validation = words
        for ek in extra_known:
            eks = str(ek).strip().lower()
            if eks:
                self._full_validation.add(eks)
        return self._full_validation

    def has_system_dictionary(self, extra_known: Iterable[str] = ()) -> bool:
        self.get_full_validation_set(extra_known)
        return self._has_system_dict

    def _wordnet(self):
        if not self._wn_checked:
            self._wn_checked = True
            try:
                from nltk.corpus import wordnet as _wn
                _ = _wn.synsets("lantern")
                self._wn = _wn
            except Exception:
                self._wn = None
        return self._wn

    def is_valid_token(
        self,
        raw_token: str,
        *,
        game_key: str = "",
        allowed_set: Set[str] | None = None,
        extra_known: Sequence[str] = (),
    ) -> bool:
        full_d = self.get_full_validation_set(extra_known)
        supp = self.get_supplemental_words()
        allow = allowed_set or set()
        w = raw_token.strip("'").lower()
        if not w:
            return True
        if w.isdigit():
            return True
        if game_key == "math_puzzle" and re.match(r"^\d+x$", w):
            return True
        if game_key == "whisper_chess" and re.match(r"^[a-h][1-8](?:[a-h][1-8])?$", w):
            return True
        if w in full_d or w in supp or w in allow:
            return True
        no_ap = w.replace("'", "")
        if no_ap in full_d or no_ap in supp:
            return True
        for suf in ("'s", "'re", "'ve", "'ll", "'d", "'m"):
            if w.endswith(suf) and (w[: -len(suf)] in full_d or w[: -len(suf)] in allow):
                return True
        if w.endswith("n't") and (w[:-3] in full_d or w[:-3] in ("ca", "wo", "sha")):
            return True
        if not w.isalpha():
            return False
        wn = self._wordnet()
        if wn is not None and (wn.morphy(w) or wn.synsets(w)):
            return True
        if (
            (w.endswith("ies") and len(w) > 4 and (w[:-3] + "y") in full_d)
            or (w.endswith("es") and len(w) > 3 and (w[:-2] in full_d or w[:-1] in full_d))
            or (w.endswith("s") and len(w) > 2 and w[:-1] in full_d)
            or (w.endswith("ied") and len(w) > 4 and (w[:-3] + "y") in full_d)
            or (w.endswith("ed") and len(w) > 3 and (w[:-2] in full_d or w[:-1] in full_d or (len(w) >= 5 and w[-3] == w[-4] and w[:-3] in full_d)))
            or (w.endswith("ing") and len(w) > 4 and (w[:-3] in full_d or (w[:-3] + "e") in full_d or (len(w) >= 6 and w[-4] == w[-5] and w[:-4] in full_d)))
            or (w.endswith("er") and len(w) > 3 and (w[:-2] in full_d or w[:-1] in full_d))
            or (w.endswith("est") and len(w) > 4 and (w[:-3] in full_d or w[:-2] in full_d))
            or (w.endswith("ly") and len(w) > 3 and w[:-2] in full_d)
        ):
            return True
        faker_s = self.get_faker_names()
        if any(
            w.endswith(cs) and len(w) > len(cs) + 2 and (w[: -len(cs)] in faker_s or w[: -len(cs)] in full_d)
            for cs in FAKER_CITY_SUFFIXES
        ):
            return True
        return False

    def find_non_dictionary_tokens(
        self,
        utterance: str,
        *,
        game_key: str = "",
        allowed_text: str = "",
        extra_known: Sequence[str] = (),
    ) -> List[str]:
        if not self.has_system_dictionary(extra_known):
            return []
        allow_set = {
            m.strip("'").lower()
            for m in re.findall(r"[A-Za-z0-9']+", allowed_text or "")
            if len(m.strip("'")) >= 2
        }
        clean_utt = re.sub(r"\[[^\]]*\]", " ", utterance or "")
        bad_tokens: List[str] = []
        for raw_t in re.findall(r"[A-Za-z0-9']+", clean_utt):
            if not self.is_valid_token(raw_t, game_key=game_key, allowed_set=allow_set, extra_known=extra_known):
                norm = raw_t.strip("'")
                if norm and norm not in bad_tokens:
                    bad_tokens.append(norm)
        return bad_tokens


english_dictionary = EnglishDictionaryWrapper()
