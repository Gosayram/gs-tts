from __future__ import annotations

import json
from pathlib import Path

import pytest

from gs_tts.pack import apply_pack, load_pack


def _write(tmp: Path, data: dict[str, object]) -> Path:
    p = tmp / "main.json"
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return p


def test_load_and_apply(tmp_path: Path) -> None:
    pack = load_pack(
        _write(
            tmp_path,
            {
                "replace": [["\\bLLM\\b", "эл-эл-эм"]],
                "words": {"дожил": "дож+ил", "тест": "т+ест"},
            },
        )
    )
    text, matches = apply_pack("LLM и тест. Дожил дед.", pack)
    assert text == "эл-эл-эм и т+ест. дож+ил дед."
    assert [m.kind for m in matches] == ["replace", "word", "word"]


def test_word_boundary_and_longest_first(tmp_path: Path) -> None:
    pack = load_pack(_write(tmp_path, {"words": {"тест": "т+ест", "тестовый": "т+естовый"}}))
    text, matches = apply_pack("Тестовый тест", pack)
    assert text == "т+естовый т+ест"
    assert len(matches) == 2


def test_prefix_not_matched_inside_word(tmp_path: Path) -> None:
    pack = load_pack(_write(tmp_path, {"words": {"тест": "т+ест"}}))
    text, matches = apply_pack("тестирование", pack)
    assert text == "тестирование" and not matches


def test_rejects_bad_rules(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        load_pack(_write(tmp_path, {"words": {"тест": "т+сст"}}))  # «+» перед согласной
    with pytest.raises(ValueError):
        load_pack(_write(tmp_path, {"words": {"тест": "т+"}}))  # «+» в конце
    with pytest.raises(ValueError):
        load_pack(_write(tmp_path, {"words": {"т+ест": "тест"}}))  # «+» в ключе
    with pytest.raises(ValueError):
        load_pack(_write(tmp_path, {"words": {"ом": "мм"}}))  # нет гласных
    with pytest.raises(ValueError):
        load_pack(_write(tmp_path, {"replace": [["а*", "x"]]}))  # матч пустой строки
