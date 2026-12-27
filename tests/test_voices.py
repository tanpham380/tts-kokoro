"""Tests for the voice registry: presets, resolution order, hot reload."""

import pytest

from app.voices import (
    VoiceEntry,
    VoiceError,
    VoiceRegistry,
    describe,
    preset_entries,
)

PRESETS = [
    ("⭐ Hải Đăng — male voice", "Hải Đăng"),
    ("⭐ Mai Anh — female voice", "Mai Anh"),
    ("Trúc Ly", "Trúc Ly"),
]


def make_registry(tmp_path, presets=PRESETS):
    return VoiceRegistry(path=tmp_path / "voices.json", presets=preset_entries(presets))


def test_preset_entries_parse_label_and_description():
    entries = preset_entries(PRESETS)
    assert entries[0].id == "Hải Đăng"
    assert entries[0].label == "Hải Đăng"
    assert entries[0].style == "male voice"
    assert entries[0].kind == "preset"
    # A label without a description keeps the bare name and a general style.
    assert entries[2].label == "Trúc Ly"
    assert entries[2].style == "general"


def test_resolve_keeps_the_historical_order(tmp_path):
    registry = make_registry(tmp_path)
    # Canonical id, case and separator insensitive.
    assert registry.resolve("Hải Đăng", "Hải Đăng").id == "Hải Đăng"
    assert registry.resolve("hải-đăng", "Hải Đăng").id == "Hải Đăng"
    # OpenAI alias.
    assert registry.resolve("alloy", "Hải Đăng").id == "Mai Anh"
    # Label match.
    assert registry.resolve("mai anh", "Hải Đăng").id == "Mai Anh"
    # Composite prefix stripped.
    assert registry.resolve("vi_vn_female_Mai Anh", "Hải Đăng").id == "Mai Anh"
    # Separator-free match.
    assert registry.resolve("maianh", "Hải Đăng").id == "Mai Anh"
    # Default when no name is given.
    assert registry.resolve(None, "Hải Đăng").id == "Hải Đăng"
    assert registry.resolve("", "Mai Anh").id == "Mai Anh"


def test_unknown_voice_raises(tmp_path):
    registry = make_registry(tmp_path)
    with pytest.raises(VoiceError):
        registry.resolve("khong-ton-tai", "Hải Đăng")


def test_append_and_hot_reload(tmp_path):
    path = tmp_path / "voices.json"
    registry = VoiceRegistry(path=path, presets=preset_entries(PRESETS))
    entry = VoiceEntry(
        id="trained1",
        label="Giọng mới",
        kind="trained",
        device="gpu",
        model_dir="/tmp/merged",
    )
    registry.append(entry)
    assert registry.get("trained1") is not None

    # A fresh registry over the same file sees the trained voice.
    reopened = VoiceRegistry(path=path, presets=preset_entries(PRESETS))
    assert reopened.get("trained1") is not None
    assert reopened.get("trained1").kind == "trained"
    # Presets still resolve alongside it.
    assert reopened.resolve("Hải Đăng", "Hải Đăng").id == "Hải Đăng"


def test_remove_drops_the_entry(tmp_path):
    path = tmp_path / "voices.json"
    registry = VoiceRegistry(path=path, presets=preset_entries(PRESETS))
    registry.append(VoiceEntry(id="t1", label="T1", kind="trained"))
    registry.remove("t1")
    reopened = VoiceRegistry(path=path, presets=preset_entries(PRESETS))
    assert reopened.get("t1") is None


def test_merge_presets_replaces_the_preset_set(tmp_path):
    registry = make_registry(tmp_path)
    assert registry.get("Trúc Ly") is not None
    registry.merge_presets(preset_entries([("⭐ Khác — x", "Khác")]))
    assert registry.get("Trúc Ly") is None
    assert registry.get("Khác") is not None


def test_catalogue_shape(tmp_path):
    registry = make_registry(tmp_path)
    catalogue = registry.catalogue()
    assert len(catalogue) == 3
    first = catalogue[0]
    assert first["id"] == "Hải Đăng"
    assert first["name"] == "Hải Đăng"
    assert first["voice_id"] == "Hải Đăng"
    assert first["kind"] == "preset"
    assert first["device"] == "any"
    assert first["state"] == "ready"


def test_describe_matches_entry_fields():
    entry = VoiceEntry(id="v", label="V", kind="cloned", gender="female")
    data = describe(entry)
    assert data["id"] == "v"
    assert data["name"] == "V"
    assert data["kind"] == "cloned"
    assert data["gender"] == "female"
