from __future__ import annotations

from pathlib import Path

from gs_tts.run import export_cmd, prepare_cmd, speak_cmd, train_cmd

TOOL = "tiny-voca-ru-train"


def test_train_fresh_and_resume(tmp_path: Path) -> None:
    fresh = train_cmd(
        TOOL, tmp_path / "prepared", tmp_path / "base", tmp_path / "run", 100, 10, "cpu", "F"
    )
    assert "--init-from" in fresh and "--resume" not in fresh
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "last.pt").write_bytes(b"")
    resumed = train_cmd(
        TOOL, tmp_path / "prepared", tmp_path / "base", tmp_path / "run", 100, 10, "cpu", "F"
    )
    assert resumed[1:3] == ["--resume", str(tmp_path / "run" / "last.pt")]
    assert "--init-from" not in resumed


def test_wrappers_carry_required_flags(tmp_path: Path) -> None:
    prep = prepare_cmd("p", tmp_path / "m.csv", tmp_path, tmp_path / "o")
    assert prep[0] == "p" and prep[prep.index("--stress") + 1] == "full"
    exp = export_cmd("e", tmp_path / "run", tmp_path / "onnx")
    assert exp[exp.index("--checkpoint") + 1].endswith("best")
    assert "--output" in exp
    spk = speak_cmd("s", tmp_path / "onnx", "masha", "привет", tmp_path / "a.wav")
    assert "--backend" in spk and spk[spk.index("--voice") + 1] == "masha"
