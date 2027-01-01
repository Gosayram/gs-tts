from __future__ import annotations

from pathlib import Path

import pytest

from gs_tts.cli import build_parser, main


def test_help_lists_all_steps(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    steps = (
        "download",
        "base",
        "clean",
        "prepare",
        "train",
        "export",
        "speak",
        "read",
        "pack",
        "credits",
        "all",
    )
    for step in steps:
        assert step in out


def test_credits_subcommand_writes_file(tmp_path: Path) -> None:
    out = tmp_path / "CREDITS.md"
    assert main(["credits", "--out", str(out)]) == 0
    assert "Dialogs" in out.read_text(encoding="utf-8")


def test_pack_check(tmp_path: Path) -> None:
    pack = tmp_path / "main.json"
    pack.write_text('{"words": {"тест": "т+ест"}}', encoding="utf-8")
    assert main(["pack", "--pack", str(pack)]) == 0
    assert main(["pack", "--pack", str(tmp_path / "nope.json")]) == 1


def test_read_prints_report(tmp_path: Path) -> None:
    pytest.importorskip("tiny_voca_ru")
    pack = tmp_path / "main.json"
    pack.write_text('{"words": {"дожил": "дож+ил"}}', encoding="utf-8")
    assert main(["read", "--text", "Дожил дед.", "--pack", str(pack), "--stress", "none"]) == 0
