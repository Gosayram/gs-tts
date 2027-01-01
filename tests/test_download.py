from __future__ import annotations

import csv
from pathlib import Path

from gs_tts.download import filter_rows, write_metadata
from gs_tts.registry import DATASETS

SPEC = DATASETS["dialogs"]


def _row(
    speaker: str = "M", emotion: str = "neutral", duration: str = "5.0", text: str = "привет"
) -> dict[str, str]:
    return {
        "audio_path": "audio/x.wav",
        "accent_text": text,
        "speaker_id": speaker,
        "emotion": emotion,
        "duration": duration,
    }


def test_filter_by_speaker_emotion_duration() -> None:
    rows = [
        _row(),
        _row(speaker="D"),
        _row(emotion="angry"),
        _row(duration="0.5"),
        _row(duration="abc"),
        _row(text="  "),
    ]
    sel = filter_rows(rows, SPEC, {"M"}, {"neutral"})
    assert len(sel.rows) == 1
    assert sel.skipped == {"bad_duration": 1, "duration_out_of_range": 1, "empty_text": 1}


def test_write_metadata_maps_speaker(tmp_path: Path) -> None:
    sel = filter_rows([_row(speaker="S")], SPEC, {"S"}, {"neutral"})
    out = tmp_path / "metadata.csv"
    assert write_metadata(sel.rows, SPEC, out) == 1
    with out.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0] == {"audio": "audio/x.wav", "text": "привет", "speaker": "sveta"}
