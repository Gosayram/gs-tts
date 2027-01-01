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
    assert is_allowed("CC-BY-4.0")
    assert is_allowed("openrail")
    assert is_allowed("public-domain")


def test_registry_blocked_entries_raise() -> None:
    for key in ("ruslan", "balalaika", "espeech-podcasts", "sova"):
        assert not is_allowed(DATASETS[key].license)
    with pytest.raises(LicenseBlocked):
        ensure_allowed(DATASETS["balalaika"].license, "balalaika")
    with pytest.raises(LicenseBlocked):
        ensure_allowed("unknown", "sova")  # лицензия не заявлена


def test_apache_sources_allowed() -> None:
    for key in ("tonebooks", "tonewebinars", "espeech-webinars"):
        assert is_allowed(DATASETS[key].license)
    assert is_allowed(DATASETS["common-voice-ru"].license)


def test_credits_mentions_authors_and_license() -> None:
    text = "\n".join(credits_lines(["dialogs"]))
    assert "Masha" in text
    assert "openrail" in text
    assert "egnch/tiny-voca-ru" in text
