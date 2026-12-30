"""Tests for the env template, auto_tune, and RuntimeConfig (announced state)."""

import pytest

from app.config import (
    CHUNK_TARGET_PHONEMES,
    DEFAULT_REPO_ID,
    RUNTIME_ANNOUNCED,
    SPEED_MAX,
    SPEED_MIN,
    RuntimeConfig,
    Settings,
    auto_tune,
)

#: The whole env surface: the template and nothing else.
ENV_VARS = (
    "MODEL_PATH",
    "VIENEU_REPO",
    "HF_TOKEN",
    "API_KEY",
    "SERVED_MODEL_NAME",
    "MODEL_NAME",
    "HOST",
    "PORT",
    "DEVICE",
    "LOG_LEVEL",
    "MAX_QUEUE",
    "MAX_WS_SESSIONS",
    "MAX_UPLOAD_MB",
    "TORCH_COMPILE",
    "SHUTDOWN_DRAIN_SECONDS",
)


@pytest.fixture
def clean_env(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_from_env_defaults(clean_env):
    settings = Settings.from_env()
    assert settings.model_path == DEFAULT_REPO_ID
    assert settings.port == 8880
    assert settings.host == "0.0.0.0"
    assert settings.precision == "fp32"
    assert settings.api_key is None
    assert settings.max_queue > 0
    assert settings.max_ws_sessions > 0
    assert settings.max_upload_mb == 25
    assert settings.train_max_queue == 2
    assert settings.train_wer_max == 0.30
    assert settings.chunk_target_phonemes == CHUNK_TARGET_PHONEMES


def test_from_env_reads_the_template(clean_env, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", "/models/vieneu")
    monkeypatch.setenv("PORT", "9000")
    monkeypatch.setenv("HOST", "127.0.0.1")
    monkeypatch.setenv("API_KEY", "secret")
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    monkeypatch.setenv("SERVED_MODEL_NAME", "my-tts")
    monkeypatch.setenv("LOG_LEVEL", "debug")
    monkeypatch.setenv("DEVICE", "cpu")
    settings = Settings.from_env()
    assert settings.model_path == "/models/vieneu"
    assert settings.port == 9000
    assert settings.host == "127.0.0.1"
    assert settings.api_key == "secret"
    assert settings.hf_token == "hf_x"
    assert settings.served_model_name == "my-tts"
    assert settings.log_level == "debug"
    assert settings.device == "cpu"
    # precision follows DEVICE: int8 on the CPU ONNX path.
    assert settings.precision == "int8"


def test_vienu_repo_alias_still_works(clean_env, monkeypatch):
    monkeypatch.setenv("VIENEU_REPO", "/old/alias")
    assert Settings.from_env().model_path == "/old/alias"


def test_resource_limits_are_overridable(clean_env, monkeypatch):
    monkeypatch.setenv("MAX_QUEUE", "8")
    monkeypatch.setenv("MAX_WS_SESSIONS", "2")
    monkeypatch.setenv("MAX_UPLOAD_MB", "5")
    monkeypatch.setenv("TORCH_COMPILE", "true")
    monkeypatch.setenv("SHUTDOWN_DRAIN_SECONDS", "5")
    settings = Settings.from_env()
    assert settings.max_queue == 8
    assert settings.max_ws_sessions == 2
    assert settings.max_upload_mb == 5
    assert settings.train_clip_max_bytes == 5 * 1024 * 1024
    assert settings.train_total_max_bytes == 40 * 1024 * 1024
    assert settings.torch_compile is True
    assert settings.shutdown_drain_seconds == 5.0


def test_auto_tune_scales_with_ram(monkeypatch):
    monkeypatch.setattr("app.config._total_memory_bytes", lambda: 32 * 2**30)
    tuned = auto_tune("cuda")
    assert tuned["max_queue"] == 256
    assert tuned["max_ws_sessions"] == 64
    monkeypatch.setattr("app.config._total_memory_bytes", lambda: 4 * 2**30)
    tuned = auto_tune(None)
    assert tuned["max_queue"] == 64
    assert tuned["max_ws_sessions"] == 16


def test_merge_rejects_unknown_keys():
    settings = Settings()
    with pytest.raises(TypeError):
        settings.merge(nope=1)
    assert settings.merge(port=1).port == 1


def test_runtime_defaults_from_settings():
    runtime = RuntimeConfig.from_settings(Settings(max_queue=4))
    assert runtime.max_queue == 4
    assert runtime.train_max_queue == 2
    assert runtime.train_wer_max == 0.30
    assert set(runtime.snapshot()) == set(RUNTIME_ANNOUNCED)


def test_speed_bounds_are_the_openai_standard():
    # OpenAI fixes speed at 0.25..4.0; the server clamps to the same range.
    assert (SPEED_MIN, SPEED_MAX) == (0.25, 4.0)
