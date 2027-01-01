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


def is_allowed(license_id: str | None, commercial: bool = True) -> bool:
    """True if the license permits the intended use.

    commercial=True (default): NC/ND and unknown licenses fail.
    commercial=False (personal use): NC/ND licenses pass — the model stays private;
    unknown licenses still fail, provenance matters regardless of the use mode.
    """
    if not license_id:
        return False
    lic = license_id.strip().lower()
    if lic in _UNKNOWN:
        return False
    tokens = set(lic.replace("-", " ").replace("_", " ").split())
    if commercial and (_NC_ND & tokens):
        return False
    return True


def ensure_allowed(license_id: str | None, what: str, commercial: bool = True) -> None:
    """Refuse to work with a dataset whose license does not fit the use mode."""
    if license_id is None:
        raise LicenseBlocked(f"{what}: license is not stated — review the source card manually")
    if not is_allowed(license_id, commercial):
        hint = "" if commercial else " (unknown source — verify manually)"
        raise LicenseBlocked(f"{what}: license {license_id!r} does not fit this use mode{hint}")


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
        note="98.2 h verified on disk: NeMo JSONL manifests (train 54.5k clips / 92.8 h)"
        " + dev/test; text_no_preprocessing keeps punctuation",
    ),
    "tonebooks": DatasetSpec(
        key="tonebooks",
        name="ToneBooks — Vikhrmodels audiobooks",
        repo="Vikhrmodels/ToneBooks",
        license="apache-2.0",
        note="MP3, 10 professional narrators (~179 h); parquet in data/"
        " — convert to metadata.csv",
    ),
    "tonewebinars": DatasetSpec(
        key="tonewebinars",
        name="ToneWebinars — Vikhrmodels webinars",
        repo="Vikhrmodels/ToneWebinars",
        license="apache-2.0",
        note="WAV 48 kHz, ~2054 h, no speaker column;"
        " convert before prepare",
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
    "tiny-voca-ru-dataset": DatasetSpec(
        key="tiny-voca-ru-dataset",
        name="tiny-voca-ru training dataset",
        repo="egnch/tiny-voca-ru-dataset",
        license="cc-by-4.0",
        note="the base model's own training set: 20,287 clips, 23.8 h,"
        " F/M voices — best domain match",
    ),
    "tonespeak": DatasetSpec(
        key="tonespeak",
        name="ToneSpeak — Vikhrmodels",
        repo="Vikhrmodels/ToneSpeak",
        license="apache-2.0",
        note="~26 h train + 2.9 h val with intonation descriptions like ToneBooks;"
        " parquet — convert first",
    ),
    "common-voice-21-ru": DatasetSpec(
        key="common-voice-21-ru",
        name="Common Voice 21 (ru) — Sh1man repack",
        repo="Sh1man/common_voice_21_ru",
        license="cc0-1.0",
        note="~220 h crowdsourced, ungated parquet — the practical form of the gated official CV",
    ),
    "rudevices": DatasetSpec(
        key="rudevices",
        name="RuDevices — Sh1man",
        repo="Sh1man/rudevices",
        license="cc-by-4.0",
        note="~369 h of device-read speech; verify the layout before conversion",
    ),
    "rulibrispeech-hf": DatasetSpec(
        key="rulibrispeech-hf",
        name="RuLS (SLR96) — Sh1man HF repack",
        repo="Sh1man/rulibrispeech",
        license="cc-by-4.0",
        note="Russian LibriSpeech as HF parquet; the original tar is public domain (US)",
    ),
    "espeech-buldjat": DatasetSpec(
        key="espeech-buldjat",
        name="ESpeech Buldjat — YouTube segments",
        repo="ESpeech/ESpeech-buldjat",
        license="apache-2.0",
        note="54 h, 44.1 kHz, speaker from diarization — verify quality before training",
    ),
    "espeech-tuchniyzhab": DatasetSpec(
        key="espeech-tuchniyzhab",
        name="ESpeech Tuchniy Zhab — YouTube segments",
        repo="ESpeech/ESpeech-tuchniyzhab",
        license="apache-2.0",
        note="306 h, 44.1 kHz, speaker from diarization — verify quality before training",
    ),
    "espeech-upvote": DatasetSpec(
        key="espeech-upvote",
        name="ESpeech Upvote — YouTube segments",
        repo="ESpeech/ESpeech-upvote",
        license="apache-2.0",
        note="296 h, 44.1 kHz, speaker from diarization — verify quality before training",
    ),
    "yodalingua-ru": DatasetSpec(
        key="yodalingua-ru",
        name="YodaLingua Russian",
        repo="",
        license="cc-by-4.0",
        note="gated on HF (Thomcles/YodaLingua-Russian): accept the terms first; parquet in data/",
    ),
    "betterset": DatasetSpec(
        key="betterset",
        name="TeraTTS Betterset",
        repo="",
        license="apache-2.0",
        note="gated (auto) on HF: accept the terms; the TeraTTS training set",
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
        name="SOVA Dataset (ru/en/zh)",
        repo="",
        license="cc-by-4.0",
        note="32,328 h total on Yandex Disk; for TTS take RuDevicesAudiobooks.tar (298 h,"
        " manual annotation, 99%) and RuDevices.tar (101 h) — 16 kHz wav",
    ),
    "golos-opus": DatasetSpec(
        key="golos-opus",
        name="Golos ASR corpus (opus repack)",
        repo="",
        license="cc-by-nc-4.0",
        commercial=False,
        note="blocked by policy for a commercial app",
    ),
    "elevenlabs-ru": DatasetSpec(
        key="elevenlabs-ru",
        name="ElevenLabs synthetic voices (ru)",
        repo="",
        license="cc-by-nc-4.0",
        commercial=False,
        note="NC license and third-party voice rights — do not use",
    ),
    "notebooklm-ru": DatasetSpec(
        key="notebooklm-ru",
        name="NotebookLM readings (ru)",
        repo="",
        license="cc-by-nc-4.0",
        commercial=False,
        note="blocked by policy for a commercial app",
    ),
    "biggest-ru-book": DatasetSpec(
        key="biggest-ru-book",
        name="Biggest Ru Book — audiobooks",
        repo="",
        license="unknown",
        commercial=False,
        note="the card does not state a license — do not use until confirmed",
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
