"""Text matching against a language pack and overlay report: stress, IPA, pauses.

The report is a table per text piece: word with «+» and «ё» → IPA transcription
(articulation: palatalization, voicing, vowel reduction — the G2P rules of
tiny-voca-ru) → recommended pause by punctuation mark.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .pack import Pack, apply_pack, load_pack

PAUSE_MS = {",": 250, ";": 300, ":": 300, "—": 350, "…": 400, ".": 550, "!": 550, "?": 550}
_STRESS_MARK = {1: "ˈ", 2: "ˌ"}


@dataclass(frozen=True, slots=True)
class Row:
    kind: str  # "word" | "pause"
    piece: str  # word with stress marks, or a punctuation mark
    said: str  # same as piece; empty for a pause
    ipa: str  # word transcription; empty for a pause
    pause_ms: int  # recommended pause after the piece; 0 for words


def overlay(text: str, pack_path: str | None = None, stress: str = "lite") -> list[Row]:
    """Parse the text with the tiny-voca-ru frontend (extra ``frontend``) and build a report."""
    from tiny_voca_ru.frontend import PUNCTUATION, NotNormalized, accentuate, phrase_phones
    from tiny_voca_ru.frontend.clean import unspoken

    pack: Pack | None = load_pack(Path(pack_path)) if pack_path else None
    if pack:
        text, _ = apply_pack(text, pack)
    leftover = unspoken(text)
    if leftover:
        raise RuntimeError(
            f"the frontend cannot read {leftover[:3]}; add a replace rule to the language pack"
        )
    try:
        stressed = accentuate(text, stress)
    except NotNormalized as e:
        raise RuntimeError(
            f"the frontend failed to parse the text ({e}); add a replace rule to the language pack"
        ) from e
    token_re = re.compile("(" + "|".join(re.escape(p) for p in PUNCTUATION) + ")")
    rows: list[Row] = []
    for chunk in token_re.split(stressed):
        chunk = chunk.strip()
        if not chunk:
            continue
        if chunk in PUNCTUATION:
            rows.append(Row("pause", chunk, "", "", PAUSE_MS.get(chunk, 0)))
            continue
        for word in chunk.split():
            phonetic = phrase_phones([word])
            ipa = "".join(_STRESS_MARK.get(s, "") + p for p, s in phonetic[0]) if phonetic else ""
            rows.append(Row("word", word, word, ipa, 0))
    return rows


def report(rows: list[Row]) -> str:
    """Markdown table of the overlay report."""
    lines = ["| # | piece | said | IPA | pause ms |", "|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        piece = r.piece.replace("|", "\\|") if r.kind == "word" else f"`{r.piece}`"
        lines.append(f"| {i} | {piece} | {r.said or '—'} | {r.ipa or '—'} | {r.pause_ms or ''} |")
    return "\n".join(lines)


def rows_json(rows: list[Row]) -> str:
    """Machine-readable report for saving to a file."""
    return json.dumps([asdict(r) for r in rows], ensure_ascii=False, indent=1)
