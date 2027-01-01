from __future__ import annotations

from pathlib import Path

import pytest

from gs_tts.read import PAUSE_MS, overlay, report

pytest.importorskip("tiny_voca_ru")


def test_overlay_words_and_pauses() -> None:
    rows = overlay("Привет, мир!", None, "lite")
    assert rows[0].kind == "word" and rows[0].ipa
    assert rows[1].kind == "pause" and rows[1].pause_ms == PAUSE_MS[","]
    assert rows[-1].pause_ms == PAUSE_MS["!"]


def test_overlay_applies_pack(tmp_path: Path) -> None:
    pack = tmp_path / "main.json"
    pack.write_text('{"words": {"дожил": "дож+ил"}}', encoding="utf-8")
    rows = overlay("Дожил дед.", str(pack), "none")
    said = [r.said.lower() for r in rows if r.kind == "word"]
    assert "дож+ил" in said
    assert any("ˈ" in r.ipa for r in rows)


def test_overlay_rejects_unreadable_latin() -> None:
    with pytest.raises(RuntimeError, match="replace-правило"):
        overlay("Hello world", None, "lite")


def test_report_markdown() -> None:
    rows = overlay("Стоп.", None, "lite")
    table = report(rows)
    assert table.startswith("| # | кусок | чтение | IPA | пауза, мс |")
    assert "| `.` |" in table
