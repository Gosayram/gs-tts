"""Сопоставление текста с языковым пакетом и отчёт наложения: ударения, IPA, паузы.

Отчёт — таблица по куску текста: слово с «+» и «ё» → IPA-транскрипция (артикуляция:
палатализация, озвучение, редукция гласных — правила G2P tiny-voca-ru) → рекомендованная
пауза по знаку препинания.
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
    piece: str  # слово с ударениями или знак препинания
    said: str  # то же, что piece, для паузы — пусто
    ipa: str  # транскрипция слова, для паузы — пусто
    pause_ms: int  # рекомендованная пауза после куска; 0 у слов


def overlay(text: str, pack_path: str | None = None, stress: str = "lite") -> list[Row]:
    """Разбирает текст фронтендом tiny-voca-ru (extra ``frontend``) и строит отчёт."""
    from tiny_voca_ru.frontend import PUNCTUATION, NotNormalized, accentuate, phrase_phones
    from tiny_voca_ru.frontend.clean import unspoken

    pack: Pack | None = load_pack(Path(pack_path)) if pack_path else None
    if pack:
        text, _ = apply_pack(text, pack)
    leftover = unspoken(text)
    if leftover:
        raise RuntimeError(
            f"фронтенд не прочитает {leftover[:3]}; добавьте replace-правило в языковой пакет"
        )
    try:
        stressed = accentuate(text, stress)
    except NotNormalized as e:
        raise RuntimeError(
            f"фронтенд не смог разобрать текст ({e}); добавьте replace-правило в языковой пакет"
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
    """Markdown-таблица отчёта наложения."""
    lines = ["| # | кусок | чтение | IPA | пауза, мс |", "|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        piece = r.piece.replace("|", "\\|") if r.kind == "word" else f"`{r.piece}`"
        lines.append(f"| {i} | {piece} | {r.said or '—'} | {r.ipa or '—'} | {r.pause_ms or ''} |")
    return "\n".join(lines)


def rows_json(rows: list[Row]) -> str:
    """Машинное представление отчёта для сохранения в файл."""
    return json.dumps([asdict(r) for r in rows], ensure_ascii=False, indent=1)
