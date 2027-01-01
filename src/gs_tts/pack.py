"""Language pack: replacements and pronunciations applied before the tiny-voca-ru frontend.

Format of packs/main.json:
{
  "replace": [["\\\\bLLM\\\\b", "el el em"]],
  "words":   {"дожил": "дож+ил", "gs-tts": "джи эс тэ тэ эс"}
}

``replace`` — regex → text, applied before normalization (brands, Latin, abbreviations);
``words`` — exact word → reading with «+» before the stressed vowel and «ё» where it is
pronounced. Words are matched on word boundaries, case-insensitive, longest keys first.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

VOWELS = "аеёиоуыэюя"


@dataclass(frozen=True, slots=True)
class Match:
    kind: str  # "replace" | "word"
    key: str
    value: str


@dataclass(frozen=True, slots=True)
class Pack:
    name: str
    replace: tuple[tuple[re.Pattern[str], str], ...]
    words: dict[str, str]


def _validate_reading(key: str, reading: str) -> None:
    if not any(c.lower() in VOWELS for c in reading):
        raise ValueError(f"{key!r}: reading {reading!r} has no vowels")
    for after in re.findall(r"\+(.)", reading):
        if after.lower() not in VOWELS:
            raise ValueError(f"{key!r}: «+» is not before a vowel in {reading!r}")


def load_pack(path: Path) -> Pack:
    """Read and validate a JSON pack; a bad rule raises ValueError with the key name."""
    data = json.loads(path.read_text(encoding="utf-8"))
    replaces: list[tuple[re.Pattern[str], str]] = []
    for pattern, value in data.get("replace", []):
        compiled = re.compile(pattern)
        if compiled.search(""):
            raise ValueError(f"replace {pattern!r}: matching an empty string is forbidden")
        replaces.append((compiled, value))
    words: dict[str, str] = {}
    for key, reading in data.get("words", {}).items():
        key = key.strip().lower()
        reading = reading.strip()
        if not key or "+" in key:
            raise ValueError(f"bad key {key!r}: empty or contains «+»")
        _validate_reading(key, reading)
        words[key] = reading
    return Pack(path.stem, tuple(replaces), words)


def _words_pattern(words: dict[str, str]) -> re.Pattern[str]:
    ordered = sorted(words, key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(re.escape(k) for k in ordered) + r")\b", re.IGNORECASE)


def apply_pack(text: str, pack: Pack) -> tuple[str, list[Match]]:
    """Regex replacements, then pack words. Returns the new text and a match log."""
    matches: list[Match] = []
    for pattern, value in pack.replace:
        if pattern.subn(value, text)[1]:
            matches.append(Match("replace", pattern.pattern, value))
        text = pattern.sub(value, text)
    if pack.words:
        pattern = _words_pattern(pack.words)

        def sub(m: re.Match[str]) -> str:
            reading = pack.words[m[0].lower()]
            matches.append(Match("word", m[0].lower(), reading))
            return reading

        text = pattern.sub(sub, text)
    return text, matches
