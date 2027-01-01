"""Dataset registry and license policy.

A new dataset is a single entry in DATASETS. The policy is fail-closed:
licenses without commercial use or derivatives (NC/ND) and unknown licenses
stop the download.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

BASE_REPO = "egnch/tiny-voca-ru"

_NC_ND = frozenset({"nc", "nd"})
_UNKNOWN = frozenset({"other", "unknown", "unlicensed", "proprietary", "custom", "none"})


class LicenseBlocked(Exception):
    """License does not pass the policy (commercial use or derivatives forbidden)."""


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    """One registry entry: what to fetch, how to read metadata, what goes into credits."""

    key: str
    name: str
    repo: str  # Hugging Face id; empty — external source, see note
    license: str  # as stated in the card / source description
    delimiter: str = ","
    audio_col: str = "audio"
    text_col: str = "text"
    speaker_col: str | None = None
    emotion_col: str | None = None
    duration_col: str | None = None
    speaker_map: dict[str, str] | None = None  # metadata code → tiny-voca-ru voice name
    commercial: bool = True
    note: str = ""


def is_allowed(license_id: str | None) -> bool:
    """True if the license explicitly permits commercial use and derivatives."""
    if not license_id:
        return False
    lic = license_id.strip().lower()
    if lic in _UNKNOWN:
        return False
    tokens = set(lic.replace("-", " ").replace("_", " ").split())
    return not _NC_ND & tokens


def ensure_allowed(license_id: str | None, what: str) -> None:
    """Refuse to work with a dataset whose license is bad or unknown."""
    if license_id is None:
        raise LicenseBlocked(f"{what}: license is not stated — review the source card manually")
    if not is_allowed(license_id):
        raise LicenseBlocked(f"{what}: license {license_id!r} is blocked by policy (NC/ND/unknown)")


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
        note="OpenRAIL: commercial use allowed with use restrictions; stress marks already applied",
    ),
    "denis": DatasetSpec(
        key="denis",
        name="Denis — Mozilla Data Collective",
        repo="",
        license="cc0",
        note="manual download (accept the terms, API key), WEBM → WAV via ffmpeg",
    ),
    "dmitri": DatasetSpec(
        key="dmitri",
        name="Dmitri — Mozilla Data Collective",
        repo="",
        license="cc0",
        note="manual download (accept the terms, API key), WEBM → WAV via ffmpeg",
    ),
    "librispeech-ru": DatasetSpec(
        key="librispeech-ru",
        name="Russian LibriSpeech — LibriVox, ~98 h",
        repo="",
        license="public-domain",
        note="public domain (US); verify audio quality before training",
    ),
    "tonebooks": DatasetSpec(
        key="tonebooks",
        name="ToneBooks — Vikhrmodels audiobooks",
        repo="Vikhrmodels/ToneBooks",
        license="apache-2.0",
        note="MP3, 10 professional narrators (~179 h); parquet in data/ — convert to metadata.csv",
    ),
    "tonewebinars": DatasetSpec(
        key="tonewebinars",
        name="ToneWebinars — Vikhrmodels webinars",
        repo="Vikhrmodels/ToneWebinars",
        license="apache-2.0",
        note="WAV 48 kHz, ~2054 h, no speaker column; convert before prepare",
    ),
    "espeech-webinars": DatasetSpec(
        key="espeech-webinars",
        name="ESpeech webinars ~800 h",
        repo="",
        license="apache-2.0",
        note="tar ~70 GB in parts on HF: MP3 44.1 kHz, JSON with speaker and noise_confidence",
    ),
    "common-voice-ru": DatasetSpec(
        key="common-voice-ru",
        name="Mozilla Common Voice (ru)",
        repo="",
        license="cc0",
        note="gated on HF (common_voice_17_0): accept the Mozilla terms and download manually",
    ),
    "ruslan": DatasetSpec(
        key="ruslan",
        name="RUSLAN",
        repo="",
        license="cc-by-nc-sa-4.0",
        commercial=False,
        note="ruslan-corpus.ru; not suitable for a commercial app",
    ),
    "balalaika": DatasetSpec(
        key="balalaika",
        name="Balalaika",
        repo="",
        license="cc-by-nc-nd-4.0",
        commercial=False,
        note="not suitable for a commercial app",
    ),
    "espeech-podcasts": DatasetSpec(
        key="espeech-podcasts",
        name="ESpeech podcasts ~3200 h",
        repo="ESpeech/ESpeech-podcasts",
        license="cc-by-nc-4.0",
        commercial=False,
        note="blocked by policy for a commercial app",
    ),
    "sova": DatasetSpec(
        key="sova",
        name="SOVA TTS dataset",
        repo="",
        license="unknown",
        commercial=False,
        note="dataset.sova.ai — no license stated; do not use until confirmed",
    ),
}


def credits_lines(keys: Sequence[str]) -> list[str]:
    """CREDITS.md lines: authors and licenses of everything used in training."""
    lines = [
        "# CREDITS",
        "",
        "Datasets and models used in training, with authors and licenses.",
        "",
    ]
    for key in keys:
        spec = DATASETS[key]
        comm = "allowed" if spec.commercial else "forbidden"
        lines += [
            f"## {spec.name}",
            f"- Source: {spec.repo or 'external archive'}",
            f"- License: {spec.license} (commercial use: {comm})",
            f"- Note: {spec.note}",
            "",
        ]
    lines += [
        "## Base model",
        f"- {BASE_REPO} (Hugging Face) — terms in base/LICENSE and base/NOTICE",
        "",
    ]
    return lines
