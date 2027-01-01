from __future__ import annotations

import pytest

from gs_tts.registry import DATASETS, LicenseBlocked, credits_lines, ensure_allowed, is_allowed


def test_nc_nd_and_unknown_blocked() -> None:
    assert not is_allowed("cc-by-nc-sa-4.0")
    assert not is_allowed("CC-BY-NC-ND")
    assert not is_allowed("other")
    assert not is_allowed(None)


def test_permitted_licenses() -> None:
    assert is_allowed("cc0")
    assert is_allowed("cc0-1.0")
    assert is_allowed("CC-BY-4.0")
    assert is_allowed("openrail")
    assert is_allowed("public-domain")
    assert is_allowed("mit")


def test_registry_blocked_entries_raise() -> None:
    for key in (
        "ruslan",
        "balalaika",
        "espeech-podcasts",
        "golos-opus",
        "elevenlabs-ru",
        "notebooklm-ru",
        "biggest-ru-book",
    ):
        assert not is_allowed(DATASETS[key].license)
    with pytest.raises(LicenseBlocked):
        ensure_allowed(DATASETS["balalaika"].license, "balalaika")
    with pytest.raises(LicenseBlocked):
        ensure_allowed("unknown", "sova")  # license not stated


def test_personal_mode_allows_nc_but_not_unknown() -> None:
    assert is_allowed(DATASETS["ruslan"].license, commercial=False)  # CC-BY-NC-SA for personal use
    assert is_allowed(DATASETS["golos-opus"].license, commercial=False)
    # cc-by passes in both modes
    assert is_allowed(DATASETS["sova"].license, commercial=False)
    assert is_allowed(DATASETS["sova"].license)
    # unknown source stays blocked even in personal mode
    assert not is_allowed(DATASETS["biggest-ru-book"].license, commercial=False)
    ensure_allowed(DATASETS["ruslan"].license, "ruslan", commercial=False)  # no raise
    with pytest.raises(LicenseBlocked):
        ensure_allowed(DATASETS["ruslan"].license, "ruslan")  # default mode still blocks


def test_apache_and_permissive_sources_allowed() -> None:
    for key in (
        "tonebooks",
        "tonewebinars",
        "espeech-webinars",
        "tonespeak",
        "espeech-buldjat",
        "espeech-tuchniyzhab",
        "espeech-upvote",
    ):
        assert is_allowed(DATASETS[key].license), key
    for key in ("tiny-voca-ru-dataset", "rudevices", "rulibrispeech-hf", "yodalingua-ru"):
        assert is_allowed(DATASETS[key].license), key
    assert is_allowed(DATASETS["common-voice-ru"].license)
    assert is_allowed(DATASETS["common-voice-21-ru"].license)
    assert is_allowed(DATASETS["betterset"].license)
    assert is_allowed(DATASETS["sova"].license)  # CC-BY-4.0 verified in the repo README


def test_credits_mentions_authors_and_license() -> None:
    text = "\n".join(credits_lines(["dialogs"]))
    assert "Masha" in text
    assert "openrail" in text
    assert "egnch/tiny-voca-ru" in text
