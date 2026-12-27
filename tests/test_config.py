"""Tests for Settings (env) and RuntimeConfig (dynamic tunables)."""

import pytest

from app.config import (
    CHUNK_TARGET_PHONEMES,
    DEFAULT_REPO_ID,
    RUNTIME_TUNABLES,
    RuntimeConfig,
    Settings,
)

ENV_VARS = (
    "VIENEU_REPO",
    "MODEL_PATH",
    "SERVED_MODEL_NAME",
    "MODEL_NAME",
    "VIENEU_PRECISION",
    "DEVICE",
    "HF_TOKEN",
    "PRELOAD",
    "WARMUP",
    "DEFAULT_VOICE",
    "SPEED",
    "MAX_TEXT_CHARS",
    "MAX_CONCURRENCY",
    "MAX_QUEUE",
    "QUEUE_TIMEOUT",
    "SYNTHESIS_TIMEOUT",
    "CACHE_MAX_ENTRIES",
    "CACHE_MAX_BYTES",
    "VOICES_REGISTRY",
    "TRAINED_VOICES_DIR",
    "TRAIN_DATA_DIR",
    "TRAIN_MAX_QUEUE",
    "TRAIN_MAX_CONCURRENCY",
    "TRAIN_WER_MAX",
    "WER_SCRIPT",
    "HOST",
    "PORT",
    "API_KEY",
    "ROUTE_NAME",
    "CORS_ORIGINS",
    "LOG_LEVEL",
    "LOG_JSON",
)


@pytest.fixture
def clean_env(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_from_env_defaults(clean_env):
    settings = Settings.from_env()
    assert settings.model_path == DEFAULT_REPO_ID
    assert settings.port == 8880
    assert settings.precision == "fp32"
    assert settings.api_key is None
    assert settings.route_name is None
    assert settings.train_max_queue == 2
    assert settings.train_wer_max == 0.30


def test_from_env_reads_the_startup_overrides(clean_env, monkeypatch):
    monkeypatch.setenv("VIENEU_REPO", "/models/vieneu")
    monkeypatch.setenv("PORT", "9000")
    monkeypatch.setenv("VIENEU_PRECISION", "int8")
    monkeypatch.setenv("API_KEY", "secret")
    monkeypatch.setenv("ROUTE_NAME", "route-42")
    monkeypatch.setenv("TRAIN_DATA_DIR", "/cache/train")
    monkeypatch.setenv("LOG_LEVEL", "debug")
    settings = Settings.from_env()
    assert settings.model_path == "/models/vieneu"
    assert settings.port == 9000
    assert settings.precision == "int8"
    assert settings.api_key == "secret"
    assert settings.route_name == "route-42"
    assert settings.train_data_dir == "/cache/train"
    assert settings.log_level == "debug"


def test_merge_rejects_unknown_keys():
    settings = Settings()
    with pytest.raises(TypeError):
        settings.merge(nope=1)
    assert settings.merge(port=1).port == 1


def test_runtime_defaults_from_settings():
    runtime = RuntimeConfig.from_settings(Settings(max_concurrency=2))
    assert runtime.chunk_target_phonemes == CHUNK_TARGET_PHONEMES
    assert runtime.max_concurrency == 2
    assert runtime.max_active_jobs == 8  # max(4, 2*4)
    assert runtime.train_max_queue == 2
    assert runtime.train_wer_max == 0.30


def test_apply_validates_and_coerces():
    runtime = RuntimeConfig()
    snapshot = runtime.apply(
        {"chunk_target_phonemes": 150, "train_wer_max": 0.2, "speed_max": 2.5}
    )
    assert snapshot["chunk_target_phonemes"] == 150
    assert snapshot["train_wer_max"] == 0.2
    assert snapshot["speed_max"] == 2.5
    # Strings coerce to the field type.
    assert runtime.apply({"max_queue": "64"})["max_queue"] == 64
    assert set(runtime.snapshot()) == set(RUNTIME_TUNABLES)


@pytest.mark.parametrize(
    "updates",
    [
        {"chunk_target_phonemes": 0},
        {"chunk_target_phonemes": 511},
        {"max_concurrency": 0},
        {"max_active_jobs": 0},
        {"max_queue": -1},
        {"speed_max": 0.1},
        {"speed_max": 4.5},
        {"train_max_queue": -1},
        {"train_max_concurrency": 0},
        {"train_wer_max": 1.5},
        {"precision": "fp16"},
        {"default_voice": ""},
        {"model_path": ""},
        {"nope": 1},
    ],
)
def test_apply_rejects_bad_values(updates):
    runtime = RuntimeConfig()
    before = runtime.snapshot()
    with pytest.raises(ValueError):
        runtime.apply(updates)
    # Nothing was mutated by the rejected patch.
    assert runtime.snapshot() == before
