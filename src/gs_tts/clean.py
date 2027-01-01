"""Audio cleaning: duration bounds, clipping, silence, loudness to a target.

numpy + soundfile only — a clean venv without torch. Audio is not transcoded
or resampled: loudness gain and reject flags only.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

TARGET_RMS_DB = -20.0  # target speech loudness
PEAK_GUARD = 0.99  # gain never lifts the peak above this
MIN_DUR = 1.0  # sec
MAX_DUR = 15.0  # sec
CLIP_PEAK = 0.995  # peak above this — clipping
SILENT_DB = -60.0  # RMS below this — silence

_OK_FORMATS = {".wav", ".flac", ".ogg"}


@dataclass(frozen=True, slots=True)
class Verdict:
    id: str
    src: str
    out: str  # file name in the output folder; "" if rejected
    gain_db: float
    peak_db: float
    rms_db: float
    ok: bool
    reasons: list[str]


def _db(x: float) -> float:
    return 20.0 * math.log10(max(x, 1e-9))


def analyze(path: Path) -> tuple[NDArray[np.float32], int, float, float]:
    """Mono waveform, sample rate, peak and RMS of the source file."""
    wave, sr = sf.read(path, dtype="float32", always_2d=True)
    mono = wave.mean(axis=1).astype(np.float32)
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2))) if mono.size else 0.0
    return mono, int(sr), peak, rms


def clean_file(idx: int, src: Path, out_dir: Path) -> Verdict:
    """Check one file, flag defects, otherwise match the loudness to TARGET_RMS_DB."""
    name = f"{idx:06d}.wav"
    if src.suffix.lower() not in _OK_FORMATS:
        return Verdict(name, str(src), "", 0.0, 0.0, 0.0, False, ["unsupported_format"])
    try:
        wave, sr, peak, rms = analyze(src)
    except (OSError, RuntimeError):
        # missing file, LFS stub, truncated download — flag and move on
        return Verdict(name, str(src), "", 0.0, 0.0, 0.0, False, ["decode_error"])
    dur = len(wave) / sr if sr else 0.0
    peak_db, rms_db = _db(peak), _db(rms)
    reasons: list[str] = []
    if not MIN_DUR <= dur <= MAX_DUR:
        reasons.append("duration_out_of_range")
    if rms_db < SILENT_DB:
        reasons.append("silent")
    if peak >= CLIP_PEAK:
        reasons.append("clipping")
    gain_db = 0.0
    if not reasons:
        gain_db = min(TARGET_RMS_DB - rms_db, _db(PEAK_GUARD) - peak_db)
        out_wave = wave
        if abs(gain_db) >= 0.1:
            out_wave = (wave * 10 ** (gain_db / 20)).astype(np.float32)
        sf.write(out_dir / name, out_wave, sr, subtype="PCM_16")
    return Verdict(
        name,
        str(src),
        "" if reasons else name,
        round(gain_db, 2),
        round(peak_db, 1),
        round(rms_db, 1),
        not reasons,
        reasons,
    )


def clean_metadata(metadata_csv: Path, audio_root: Path, out_dir: Path) -> str:
    """Clean files from metadata.csv → rejected.jsonl, result in metadata.csv and manifest.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with metadata_csv.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    verdicts = [clean_file(i, audio_root / r["audio"], out_dir) for i, r in enumerate(rows)]
    kept = [
        {"audio": v.out, "text": r["text"], "speaker": r["speaker"]}
        for r, v in zip(rows, verdicts, strict=True)
        if v.ok
    ]
    rejected = [asdict(v) for v in verdicts if not v.ok]
    (out_dir / "rejected.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rejected), encoding="utf-8"
    )
    (out_dir / "manifest.json").write_text(
        json.dumps([asdict(v) for v in verdicts], ensure_ascii=False, indent=1), encoding="utf-8"
    )
    with (out_dir / "metadata.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["audio", "text", "speaker"])
        w.writeheader()
        w.writerows(kept)
    return (
        f"cleaned {len(kept)}, rejected {len(rejected)} — reasons in {out_dir / 'rejected.jsonl'}"
    )
