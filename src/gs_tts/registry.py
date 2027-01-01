"""Реестр открытых датасетов и лицензионная политика.

Новый датасет добавляется одной записью в DATASETS. Политика fail-closed:
лицензии без коммерческого использования и производных (NC/ND) и неизвестные
лицензии останавливают скачивание.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

BASE_REPO = "egnch/tiny-voca-ru"

_NC_ND = frozenset({"nc", "nd"})
_UNKNOWN = frozenset({"other", "unknown", "unlicensed", "proprietary", "custom", "none"})


class LicenseBlocked(Exception):
    """Лицензия не проходит политику (коммерческое использование или производные запрещены)."""


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    """Одна запись реестра: что качать, как читать metadata и что писать в кредиты."""

    key: str
    name: str
    repo: str  # id на Hugging Face; пусто — внешний источник, см. note
    license: str  # как заявлено в карточке/описании источника
    delimiter: str = ","
    audio_col: str = "audio"
    text_col: str = "text"
    speaker_col: str | None = None
    emotion_col: str | None = None
    duration_col: str | None = None
    speaker_map: dict[str, str] | None = None  # код в метаданных → имя голоса в tiny-voca-ru
    commercial: bool = True
    note: str = ""


def is_allowed(license_id: str | None) -> bool:
    """True, если лицензия явно разрешает коммерческое использование и производные."""
    if not license_id:
        return False
    lic = license_id.strip().lower()
    if lic in _UNKNOWN:
        return False
    tokens = set(lic.replace("-", " ").replace("_", " ").split())
    return not _NC_ND & tokens


def ensure_allowed(license_id: str | None, what: str) -> None:
    """Отказывается работать с датасетом, чья лицензия плоха или неизвестна."""
    if license_id is None:
        raise LicenseBlocked(f"{what}: лицензия не указана — проверьте карточку источника вручную")
    if not is_allowed(license_id):
        raise LicenseBlocked(f"{what}: лицензия {license_id!r} запрещена политикой (NC/ND/unknown)")


DATASETS: dict[str, DatasetSpec] = {
    "dialogs": DatasetSpec(
        key="dialogs",
        name="Dialogs — Masha/Dima/Sveta",
        repo="langswap/dialogs-ru-emotional-conversations",
        license="openrail",
        delimiter="|",
        audio_col="audio_path",
        text_col="accent_text",
        speaker_col="speaker_id",
        emotion_col="emotion",
        duration_col="duration",
        speaker_map={"M": "masha", "D": "dima", "S": "sveta"},
        note="OpenRAIL: коммерция разрешена с ограничениями использования; "
        "ударения уже проставлены",
    ),
    "denis": DatasetSpec(
        key="denis",
        name="Denis — Mozilla Data Collective",
        repo="",
        license="cc0",
        note="скачивается вручную (нужны принятые условия и API-ключ), WEBM → WAV через ffmpeg",
    ),
    "dmitri": DatasetSpec(
        key="dmitri",
        name="Dmitri — Mozilla Data Collective",
        repo="",
        license="cc0",
        note="скачивается вручную (нужны принятые условия и API-ключ), WEBM → WAV через ffmpeg",
    ),
    "librispeech-ru": DatasetSpec(
        key="librispeech-ru",
        name="Russian LibriSpeech — LibriVox, ~98 ч",
        repo="",
        license="public-domain",
        note="public domain (США); перед обучением проверить качество звука",
    ),
    "tonebooks": DatasetSpec(
        key="tonebooks",
        name="ToneBooks — Vikhrmodels, аудиокниги",
        repo="Vikhrmodels/ToneBooks",
        license="apache-2.0",
        note="MP3, 10 профдикторов (~179 ч); parquet в data/ — конвертировать в metadata.csv",
    ),
    "tonewebinars": DatasetSpec(
        key="tonewebinars",
        name="ToneWebinars — Vikhrmodels, вебинары",
        repo="Vikhrmodels/ToneWebinars",
        license="apache-2.0",
        note="WAV 48 кГц, ~2054 ч, колонки спикера нет; parquet — конвертировать перед prepare",
    ),
    "espeech-webinars": DatasetSpec(
        key="espeech-webinars",
        name="ESpeech webinars ~800 ч",
        repo="",
        license="apache-2.0",
        note="tar ~70 ГБ частями на HF: MP3 44.1 кГц, JSON со спикером и noise_confidence",
    ),
    "common-voice-ru": DatasetSpec(
        key="common-voice-ru",
        name="Mozilla Common Voice (ru)",
        repo="",
        license="cc0",
        note="gated на HF (common_voice_17_0): принять условия Mozilla и скачать вручную",
    ),
    "ruslan": DatasetSpec(
        key="ruslan",
        name="RUSLAN",
        repo="",
        license="cc-by-nc-sa-4.0",
        commercial=False,
        note="ruslan-corpus.ru; не годится для коммерческого приложения",
    ),
    "balalaika": DatasetSpec(
        key="balalaika",
        name="Balalaika",
        repo="",
        license="cc-by-nc-nd-4.0",
        commercial=False,
        note="не годится для коммерческого приложения",
    ),
    "espeech-podcasts": DatasetSpec(
        key="espeech-podcasts",
        name="ESpeech podcasts ~3200 ч",
        repo="ESpeech/ESpeech-podcasts",
        license="cc-by-nc-4.0",
        commercial=False,
        note="запрещён политикой для коммерческого приложения",
    ),
    "sova": DatasetSpec(
        key="sova",
        name="SOVA TTS dataset",
        repo="",
        license="unknown",
        commercial=False,
        note="dataset.sova.ai — лицензия не заявлена, использовать нельзя, пока не подтверждена",
    ),
}


def credits_lines(keys: Sequence[str]) -> list[str]:
    """Строки CREDITS.md: авторы и лицензии того, что попало в обучение."""
    lines = [
        "# CREDITS",
        "",
        "Датасеты и модели, использованные при обучении, с авторами и лицензиями.",
        "",
    ]
    for key in keys:
        spec = DATASETS[key]
        comm = "разрешено" if spec.commercial else "запрещено"
        lines += [
            f"## {spec.name}",
            f"- Источник: {spec.repo or 'внешний архив'}",
            f"- Лицензия: {spec.license} (коммерческое использование: {comm})",
            f"- Примечание: {spec.note}",
            "",
        ]
    lines += [
        "## Базовая модель",
        f"- {BASE_REPO} (Hugging Face) — условия в base/LICENSE и base/NOTICE",
        "",
    ]
    return lines
