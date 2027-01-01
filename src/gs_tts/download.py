"""License check, Hugging Face download and phrase filtering into work/metadata.csv."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from .registry import BASE_REPO, DATASETS, DatasetSpec, ensure_allowed

BASE_FILES = ("config.json", "model.safetensors", "LICENSE", "NOTICE")


@dataclass(frozen=True, slots=True)
class Selection:
    rows: list[dict[str, str]]
    skipped: dict[str, int]


def filter_rows(
    rows: list[dict[str, str]],
    spec: DatasetSpec,
    speakers: set[str],
    emotions: set[str],
    min_dur: float = 1.0,
    max_dur: float = 15.0,
) -> Selection:
    """Select phrases by voice, emotion and duration; skip reasons are stable keys."""
    good: list[dict[str, str]] = []
    skipped: dict[str, int] = {}

    def skip(reason: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1

    for r in rows:
        if spec.speaker_col and speakers and r.get(spec.speaker_col) not in speakers:
            continue  # another voice — not a defect, not counted
        if spec.emotion_col and emotions and r.get(spec.emotion_col, "") not in emotions:
            continue
        if spec.duration_col:
            col = spec.duration_col
            try:
                dur = float(r[col])
            except (KeyError, TypeError, ValueError):
                skip("bad_duration")
                continue
            if not min_dur <= dur <= max_dur:
                skip("duration_out_of_range")
                continue
        if not r.get(spec.text_col, "").strip():
            skip("empty_text")
            continue
        good.append(r)
    return Selection(good, skipped)


def write_metadata(rows: list[dict[str, str]], spec: DatasetSpec, out_csv: Path) -> int:
    """Write the working metadata.csv: audio,text,speaker columns."""
    speakers = spec.speaker_map or {}
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["audio", "text", "speaker"])
        for r in rows:
            code = r.get(spec.speaker_col, "") if spec.speaker_col else ""
            w.writerow([r[spec.audio_col], r[spec.text_col], speakers.get(code, "default")])
    return len(rows)


def _card_license(repo: str) -> str | None:
    info = HfApi().dataset_info(repo)
    lic = info.card_data.license if info.card_data else None
    if isinstance(lic, list):
        return ", ".join(lic)
    return lic


def download_dataset(
    key: str,
    speakers: set[str],
    emotions: set[str],
    data_root: Path,
    out_csv: Path,
    min_dur: float = 1.0,
    max_dur: float = 15.0,
    commercial: bool = True,
) -> str:
    """License → pin by commit → download → filter → metadata.csv. Returns a summary."""
    spec = DATASETS[key]
    if not spec.repo:
        raise RuntimeError(f"{key}: external source — {spec.note}")
    card = _card_license(spec.repo)
    ensure_allowed(spec.license, key, commercial)
    ensure_allowed(card, f"{key} (HF card)", commercial)
    if card and card.strip().lower() != spec.license.strip().lower():
        print(f"warning: card says {card!r}, registry says {spec.license!r} — check the terms")
    local = data_root / key
    info = HfApi().dataset_info(spec.repo)
    # shortcut: download the whole repo (~5.6 GB) — file names are not guaranteed
    # to allow per-voice filtering; verify the layout and add allow_patterns
    snapshot_download(spec.repo, repo_type="dataset", revision=info.sha, local_dir=local)
    meta = local / "metadata.csv"
    if not meta.exists():
        raise RuntimeError(
            f"no metadata.csv in {local} — inspect the repository files and fix the DatasetSpec"
        )
    with meta.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=spec.delimiter))
    sel = filter_rows(rows, spec, speakers, emotions, min_dur, max_dur)
    present = [r for r in sel.rows if (local / r[spec.audio_col]).exists()]
    missing = len(sel.rows) - len(present)
    if missing:
        print(f"warning: {missing} clips referenced in metadata are absent from the repo — skipped")
        sel = Selection(present, {**sel.skipped, "file_missing": missing})
    if not sel.rows:
        first = rows[0] if rows else "file is empty"
        raise RuntimeError(f"nothing selected; skipped: {sel.skipped}; first row: {first}")
    write_metadata(sel.rows, spec, out_csv)
    minutes = sum(float(r[spec.duration_col]) for r in sel.rows) / 60 if spec.duration_col else 0.0
    return f"{key}: selected {len(sel.rows)} phrases (~{minutes:.0f} min), skipped: {sel.skipped}"


def fetch_base(out: Path) -> str:
    """Base tiny-voca-ru model + LICENSE/NOTICE for the credits file."""
    snapshot_download(BASE_REPO, local_dir=out, allow_patterns=list(BASE_FILES))
    return f"base model and licenses in {out}"
