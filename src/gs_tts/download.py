"""Проверка лицензии, скачивание с Hugging Face и отбор фраз в work/metadata.csv."""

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
    """Отбирает фразы по голосу, эмоции и длительности; причины пропуска — стабильные ключи."""
    good: list[dict[str, str]] = []
    skipped: dict[str, int] = {}

    def skip(reason: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1

    for r in rows:
        if spec.speaker_col and speakers and r.get(spec.speaker_col) not in speakers:
            continue  # другой голос — не брак, не считаем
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
    """Пишет рабочий metadata.csv: колонки audio,text,speaker."""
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
) -> str:
    """Лицензия → пин по коммиту → скачивание → фильтр → metadata.csv. Возвращает сводку."""
    spec = DATASETS[key]
    if not spec.repo:
        raise RuntimeError(f"{key}: внешний источник — {spec.note}")
    card = _card_license(spec.repo)
    ensure_allowed(spec.license, key)
    ensure_allowed(card, f"{key} (карточка HF)")
    if card and card.strip().lower() != spec.license.strip().lower():
        print(
            f"предупреждение: в карточке {card!r}, в реестре {spec.license!r} — проверьте условия"
        )
    local = data_root / key
    info = HfApi().dataset_info(spec.repo)
    # shortcut: качаем весь репозиторий (~5,6 ГБ) — имена файлов под фильтр
    # по голосу не гарантированы; уточните раскладку и добавьте allow_patterns
    snapshot_download(spec.repo, repo_type="dataset", revision=info.sha, local_dir=local)
    meta = local / "metadata.csv"
    if not meta.exists():
        raise RuntimeError(
            f"в {local} нет metadata.csv — посмотрите файлы репозитория и поправьте DatasetSpec"
        )
    with meta.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=spec.delimiter))
    sel = filter_rows(rows, spec, speakers, emotions, min_dur, max_dur)
    if not sel.rows:
        first = rows[0] if rows else "файл пуст"
        raise RuntimeError(f"ничего не отобрано; пропущено: {sel.skipped}; первая строка: {first}")
    write_metadata(sel.rows, spec, out_csv)
    minutes = sum(float(r[spec.duration_col]) for r in sel.rows) / 60 if spec.duration_col else 0.0
    return f"{key}: отобрано {len(sel.rows)} фраз (~{minutes:.0f} мин), пропущено: {sel.skipped}"


def fetch_base(out: Path) -> str:
    """Базовая модель tiny-voca-ru + LICENSE/NOTICE для кредитов."""
    snapshot_download(BASE_REPO, local_dir=out, allow_patterns=list(BASE_FILES))
    return f"базовая модель и лицензии в {out}"
