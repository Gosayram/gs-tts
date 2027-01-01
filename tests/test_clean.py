from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf

from gs_tts.clean import TARGET_RMS_DB, clean_metadata


def _wav(path: Path, seconds: float, amp: float, sr: int = 22050) -> None:
    t = np.arange(int(seconds * sr)) / sr
    sf.write(path, (amp * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32), sr)


def _metadata(tmp: Path, names: list[str]) -> Path:
    p = tmp / "metadata.csv"
    rows = "".join(f"{n},строка,spk\n" for n in names)
    p.write_text("audio,text,speaker\n" + rows, encoding="utf-8")
    return p


def test_clean_flags_and_normalizes(tmp_path: Path) -> None:
    _wav(tmp_path / "good.wav", 3.0, 0.25)
    _wav(tmp_path / "loud.wav", 3.0, 1.0)  # клиппинг
    _wav(tmp_path / "quiet.wav", 3.0, 0.0)  # тишина
    _wav(tmp_path / "short.wav", 0.3, 0.25)  # слишком коротко
    out = tmp_path / "clean"
    summary = clean_metadata(
        _metadata(tmp_path, ["good.wav", "loud.wav", "quiet.wav", "short.wav"]), tmp_path, out
    )
    assert "cleaned 1, rejected 3" in summary
    rejected = {
        r["id"]: r["reasons"]
        for r in (
            json.loads(line)
            for line in (out / "rejected.jsonl").read_text(encoding="utf-8").splitlines()
        )
    }
    assert rejected["000001.wav"] == ["clipping"]
    assert rejected["000002.wav"] == ["silent"]
    assert rejected["000003.wav"] == ["duration_out_of_range"]
    wave, _sr = sf.read(out / "000000.wav")
    rms_db = 20 * math.log10(math.sqrt(float(np.mean(wave.astype(np.float64) ** 2))))
    assert abs(rms_db - TARGET_RMS_DB) < 1.5


def test_missing_file_is_rejected(tmp_path: Path) -> None:
    summary = clean_metadata(_metadata(tmp_path, ["ghost.wav"]), tmp_path, tmp_path / "clean")
    assert "rejected 1" in summary
    assert "decode_error" in (tmp_path / "clean" / "rejected.jsonl").read_text(encoding="utf-8")


def test_unsupported_format(tmp_path: Path) -> None:
    (tmp_path / "voice.webm").write_bytes(b"\x1a\x45\xdf\xa3")
    summary = clean_metadata(_metadata(tmp_path, ["voice.webm"]), tmp_path, tmp_path / "clean")
    assert "rejected 1" in summary
