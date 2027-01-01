from __future__ import annotations

from pathlib import Path

import pytest

from gs_tts.cli import build_parser, main


def test_help_lists_all_steps(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    steps = ("download", "base", "clean", "prepare", "train", "export", "speak", "credits", "all")
    for step in steps:
        assert step in out


def test_credits_subcommand_writes_file(tmp_path: Path) -> None:
    out = tmp_path / "CREDITS.md"
    assert main(["credits", "--out", str(out)]) == 0
    assert "Dialogs" in out.read_text(encoding="utf-8")
