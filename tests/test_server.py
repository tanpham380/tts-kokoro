"""Tests for the HTTP and WebSocket API surface."""

import base64
import json
import struct
import threading
import time

import numpy as np
import pytest
from fakes import FakeDecoder, FakePhonemizer
from fastapi.testclient import TestClient

from app.audio import to_pcm16le
from app.config import RuntimeConfig, Settings
from app.engine import TTSEngine
from app.server import create_app
from app.train import TrainingService
from app.voices import VoiceRegistry, preset_entries

PRESETS = [
    ("⭐ Hải Đăng — male voice", "Hải Đăng"),
    ("⭐ Mai Anh — female voice", "Mai Anh"),
]
MODEL_PATH = "models/vieneu-turbo"


def make_client(tmp_path, *, load=True, **settings_overrides):
    # Base settings first, then the test's explicit overrides: one value per
    # key always wins (merge rejects duplicates instead of double kwargs).
    settings = Settings(
        model_path=MODEL_PATH,
        served_model_name="VieNeu-TTS-v3-Turbo",
        preload=False,
        warmup=False,
        queue_timeout=0.0,
        synthesis_timeout=0.0,
        max_text_chars=0,
        cache_max_entries=8,
        cache_max_bytes=1 << 20,
        registry_path=str(tmp_path / "voices.json"),
        train_data_dir=str(tmp_path / "train"),
        trained_voices_dir=str(tmp_path / "voices"),
    ).merge(**settings_overrides)
    registry = VoiceRegistry(
        path=settings.registry_path, presets=preset_entries(PRESETS)
    )
    runtime = RuntimeConfig.from_settings(settings)
    decoder = FakeDecoder()
    engine = TTSEngine(
        settings,
        registry=registry,
        runtime=runtime,
        phonemizer=FakePhonemizer(),
        decoder_factory=lambda _settings, _entry: decoder,
    )
    if load:
        engine.load()
    trainer = TrainingService(settings, registry, engine=engine, runtime=runtime)
    app = create_app(settings, runtime=runtime, engine=engine, trainer=trainer)
    return TestClient(app), engine, decoder, trainer


def known_decoder(decoder):
    """Make the fake decoder emit one known 4-sample array per text."""
    decoder._samples = lambda text: np.array([0.0, 0.5, -0.5, 1.0], dtype=np.float32)


def make_preload_client(
    tmp_path, *, warmup=True, decoder_factory=None, **settings_overrides
):
    """App whose lifespan loads the model synchronously before serving."""
    settings = Settings(
        model_path=MODEL_PATH,
        served_model_name="VieNeu-TTS-v3-Turbo",
        preload=True,
        warmup=warmup,
        queue_timeout=0.0,
        synthesis_timeout=0.0,
        max_text_chars=0,
        cache_max_entries=8,
        cache_max_bytes=1 << 20,
        registry_path=str(tmp_path / "voices.json"),
        train_data_dir=str(tmp_path / "train"),
        trained_voices_dir=str(tmp_path / "voices"),
    ).merge(**settings_overrides)
    registry = VoiceRegistry(
        path=settings.registry_path, presets=preset_entries(PRESETS)
    )
    runtime = RuntimeConfig.from_settings(settings)
    decoder = FakeDecoder()
    engine = TTSEngine(
        settings,
        registry=registry,
        runtime=runtime,
        phonemizer=FakePhonemizer(),
        decoder_factory=decoder_factory or (lambda _settings, _entry: decoder),
    )
    trainer = TrainingService(settings, registry, engine=engine, runtime=runtime)
    app = create_app(settings, runtime=runtime, engine=engine, trainer=trainer)
    return TestClient(app), engine, decoder, trainer


# -- /v1/models and health ------------------------------------------------------


def test_models_lists_aliases_and_503_while_loading(tmp_path):
    client, engine, _decoder, _trainer = make_client(tmp_path, load=False)
    response = client.get("/v1/models")
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_loading"
    assert response.headers["retry-after"]

    engine.load()
    response = client.get("/v1/models")
    assert response.status_code == 200
    ids = [model["id"] for model in response.json()["data"]]
    assert "VieNeu-TTS-v3-Turbo" in ids
    assert "tts-1" in ids
    assert "tts-1-hd" in ids
    assert "vieneu-turbo" in ids  # the model basename


def test_models_lists_the_gpustack_route_name(tmp_path):
    client, _engine, _decoder, _trainer = make_client(tmp_path, route_name="route-42")
    ids = [model["id"] for model in client.get("/v1/models").json()["data"]]
    assert "route-42" in ids
    # The route name is also accepted as a model name. pcm keeps the test
    # independent of ffmpeg (the mp3 default needs it).
    response = client.post(
        "/v1/audio/speech",
        json={"model": "route-42", "input": "Xin chào.", "response_format": "pcm"},
    )
    assert response.status_code == 200


def test_health_ready_live(tmp_path):
    client, engine, _decoder, _trainer = make_client(tmp_path, load=False)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "loading"
    ready = client.get("/ready")
    assert ready.status_code == 503
    assert client.get("/live").json() == {"live": True}

    engine.load()
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/ready").json()["ready"] is True


def test_preload_loads_synchronously_before_the_first_request(tmp_path):
    client, engine, decoder, _trainer = make_preload_client(tmp_path)
    with client:
        # The lifespan finished loading and warming before the port accepted
        # requests: ready from the very first probe, no model_loading window.
        assert engine.is_loaded
        assert engine.is_warm
        assert engine.is_ready
        ready = client.get("/ready")
        assert ready.status_code == 200
        assert ready.json()["ready"] is True
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert client.get("/v1/models").status_code == 200
        # The first synthesis request succeeds: never a 503 model_loading.
        known_decoder(decoder)
        response = client.post(
            "/v1/audio/speech",
            json={"input": "Xin chào.", "response_format": "pcm"},
        )
        assert response.status_code == 200
        assert response.content == to_pcm16le(
            np.array([0.0, 0.5, -0.5, 1.0], dtype=np.float32)
        )


def test_preload_blocks_serving_until_load_finishes(tmp_path):
    gate = threading.Event()
    started = threading.Event()

    def factory(_settings, _entry):
        started.set()
        assert gate.wait(timeout=5)
        return FakeDecoder()

    client, engine, _decoder, _trainer = make_preload_client(
        tmp_path, decoder_factory=factory
    )
    served: dict[str, int] = {}

    def serve() -> None:
        with client:
            served["ready"] = client.get("/ready").status_code
            served["speech"] = client.post(
                "/v1/audio/speech",
                json={"input": "Xin chào.", "response_format": "pcm"},
            ).status_code

    thread = threading.Thread(target=serve)
    thread.start()
    # The load started but has not finished: the lifespan has not yielded, so
    # the port answers nothing yet.
    assert started.wait(timeout=5)
    time.sleep(0.2)
    assert thread.is_alive()
    assert served == {}
    gate.set()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert served == {"ready": 200, "speech": 200}
    assert engine.is_ready


def test_no_preload_serves_model_free_routes_and_sheds_synthesis(tmp_path):
    client, engine, _decoder, _trainer = make_client(tmp_path, load=False)
    with client:
        # Model-free routes answer without the model.
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "loading"
        assert client.get("/live").json() == {"live": True}
        assert client.get("/v1/voices").status_code == 200
        assert client.get("/v1/config").status_code == 200
        assert client.get("/metrics").status_code == 200
        # Probe semantics unchanged: not ready, and the model list sheds.
        assert client.get("/ready").status_code == 503
        models = client.get("/v1/models")
        assert models.status_code == 503
        assert models.json()["error"]["code"] == "model_loading"
        # Synthesis sheds 503 model_unavailable: nothing will load the model.
        speech = client.post("/v1/audio/speech", json={"input": "Xin chào."})
        assert speech.status_code == 503
        assert speech.json()["error"]["code"] == "model_unavailable"
        assert engine.is_loaded is False


# -- POST /v1/audio/speech -------------------------------------------------------


def test_speech_batch_wav_with_cache_headers(tmp_path):
    client, _engine, decoder, _trainer = make_client(tmp_path)
    known_decoder(decoder)
    body = {
        "model": "tts-1",
        "input": "Xin chào.",
        "voice": "Hải Đăng",
        "response_format": "wav",
    }
    first = client.post("/v1/audio/speech", json=body)
    assert first.status_code == 200
    assert first.headers["content-type"] == "audio/wav"
    assert first.headers["x-sample-rate"] == "48000"
    assert first.headers["x-cache"] == "MISS"
    assert first.content[:4] == b"RIFF"

    second = client.post("/v1/audio/speech", json=body)
    assert second.headers["x-cache"] == "HIT"
    assert second.content == first.content
    assert len(decoder.calls) == 1  # the second request never touched the decoder


def test_speech_batch_pcm_is_byte_exact_native_output(tmp_path):
    client, _engine, decoder, _trainer = make_client(tmp_path)
    known_decoder(decoder)
    response = client.post(
        "/v1/audio/speech", json={"input": "Xin chào.", "response_format": "pcm"}
    )
    assert response.status_code == 200
    # The fake decoder's samples reach the client byte-for-byte.
    assert response.content == struct.pack("<4h", 0, 16384, -16384, 32767)


def test_speech_accepts_create_speech_body_with_sse(tmp_path):
    client, _engine, decoder, _trainer = make_client(tmp_path)
    known_decoder(decoder)
    response = client.post(
        "/v1/audio/speech",
        json={
            "model": "tts-1",
            "input": "Xin chào.",
            "voice": "Hải Đăng",
            "speed": 1.0,
            "response_format": "mp3",
            "stream": True,
            "stream_format": "sse",
        },
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-accel-buffering"] == "no"
    body = response.text
    assert "event: speech.audio.delta" in body
    deltas = [
        json.loads(line.removeprefix("data: "))
        for line in body.splitlines()
        if line.startswith("data: {")
    ]
    assert deltas[0]["type"] == "speech.audio.delta"
    assert base64.b64decode(deltas[0]["audio"]) == to_pcm16le(
        np.array([0.0, 0.5, -0.5, 1.0], dtype=np.float32)
    )
    assert "event: speech.audio.done" in body
    assert body.rstrip().endswith("data: [DONE]")


def test_speech_accepts_create_speech_body_with_audio_stream(tmp_path):
    client, _engine, decoder, _trainer = make_client(tmp_path)
    known_decoder(decoder)
    response = client.post(
        "/v1/audio/speech",
        json={
            "model": "tts-1",
            "input": "Xin chào.",
            "voice": "Hải Đăng",
            "speed": 1.0,
            "response_format": "mp3",
            "stream": True,
            "stream_format": "audio",
        },
    )
    assert response.status_code == 200
    # mp3 cannot stream over HTTP without per-chunk encoder resets: forced to
    # WAV with the unknown-length sentinel header.
    assert response.headers["content-type"] == "audio/wav"
    assert response.content[:4] == b"RIFF"
    assert response.content[4:8] == b"\xff\xff\xff\xff"
    assert (
        to_pcm16le(np.array([0.0, 0.5, -0.5, 1.0], dtype=np.float32))
        in response.content
    )


def test_speech_defaults_to_audio_stream_when_stream_is_true(tmp_path):
    client, _engine, decoder, _trainer = make_client(tmp_path)
    known_decoder(decoder)
    response = client.post(
        "/v1/audio/speech",
        json={"input": "Xin chào.", "stream": True, "response_format": "pcm"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/pcm"
    assert response.content == to_pcm16le(
        np.array([0.0, 0.5, -0.5, 1.0], dtype=np.float32)
    )


def test_speech_errors_use_the_openai_envelope(tmp_path):
    client, _engine, _decoder, _trainer = make_client(tmp_path)
    unknown_voice = client.post(
        "/v1/audio/speech", json={"input": "X.", "voice": "không"}
    )
    assert unknown_voice.status_code == 400
    error = unknown_voice.json()["error"]
    assert error["code"] == "invalid_voice"
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "voice"

    unknown_model = client.post(
        "/v1/audio/speech", json={"model": "gpt-4", "input": "X."}
    )
    assert unknown_model.status_code == 404
    assert unknown_model.json()["error"]["code"] == "model_not_found"

    empty = client.post("/v1/audio/speech", json={"input": "   "})
    assert empty.status_code == 422
    assert empty.json()["error"]["type"] == "invalid_request_error"


def test_speech_input_limit_is_413(tmp_path):
    client, _engine, _decoder, _trainer = make_client(tmp_path, max_text_chars=10)
    response = client.post(
        "/v1/audio/speech", json={"input": "quá dài dòng văn tự này"}
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "input_too_long"


def test_speech_auth_when_api_key_is_set(tmp_path):
    client, _engine, _decoder, _trainer = make_client(tmp_path, api_key="secret")
    body = {"input": "X.", "response_format": "pcm"}
    assert client.post("/v1/audio/speech", json=body).status_code == 401
    bearer = client.post(
        "/v1/audio/speech",
        json=body,
        headers={"Authorization": "Bearer secret"},
    )
    assert bearer.status_code == 200
    header_key = client.post(
        "/v1/audio/speech", json=body, headers={"X-Api-Key": "secret"}
    )
    assert header_key.status_code == 200


# -- Generic Proxy ----------------------------------------------------------------


def test_proxied_paths_route_to_the_same_handlers(tmp_path):
    client, _engine, decoder, _trainer = make_client(tmp_path)
    known_decoder(decoder)
    response = client.post(
        "/model/proxy/42/v1/audio/speech",
        json={"input": "Xin chào.", "response_format": "pcm"},
    )
    assert response.status_code == 200
    assert response.content == to_pcm16le(
        np.array([0.0, 0.5, -0.5, 1.0], dtype=np.float32)
    )
    assert client.get("/model/proxy/42/v1/models").status_code == 200
    assert client.get("/model/proxy/42/health").status_code == 200
    assert client.get("/model/proxy/42/v1/voices").status_code == 200


# -- voices and config --------------------------------------------------------------


def test_voices_route_lists_presets(tmp_path):
    client, _engine, _decoder, _trainer = make_client(tmp_path)
    data = client.get("/v1/voices").json()["data"]
    ids = {voice["id"] for voice in data}
    assert {"Hải Đăng", "Mai Anh"} <= ids
    assert client.get("/v1/audio/voices").json()["data"] == data


def test_config_get_and_patch(tmp_path):
    client, engine, _decoder, _trainer = make_client(tmp_path)
    snapshot = client.get("/v1/config").json()
    assert snapshot["chunk_target_phonemes"] == 200

    patched = client.patch("/v1/config", json={"chunk_target_phonemes": 100})
    assert patched.status_code == 200
    assert patched.json()["chunk_target_phonemes"] == 100
    assert engine.runtime.chunk_target_phonemes == 100

    bad = client.patch("/v1/config", json={"chunk_target_phonemes": 9999})
    assert bad.status_code == 400
    assert bad.json()["error"]["code"] == "invalid_config"
    unknown = client.patch("/v1/config", json={"nope": 1})
    assert unknown.status_code == 400


def test_config_patch_needs_admin_auth_when_api_key_set(tmp_path):
    client, _engine, _decoder, _trainer = make_client(tmp_path, api_key="secret")
    assert client.get("/v1/config").status_code == 401
    assert client.patch("/v1/config", json={"max_queue": 8}).status_code == 401
    ok = client.patch(
        "/v1/config", json={"max_queue": 8}, headers={"X-Api-Key": "secret"}
    )
    assert ok.status_code == 200


# -- metrics --------------------------------------------------------------------------


def test_metrics_endpoints(tmp_path):
    client, _engine, _decoder, _trainer = make_client(tmp_path)
    metrics = client.get("/metrics").json()
    assert "engine" in metrics and "train" in metrics
    prometheus = client.get("/metrics/prometheus")
    assert prometheus.status_code == 200
    assert "vieneu_requests_total" in prometheus.text
    for line in prometheus.text.splitlines():
        assert line == "" or line.startswith(("# HELP", "# TYPE", "vieneu_", "vieNeu_"))


# -- WebSocket ------------------------------------------------------------------------


def test_ws_start_append_done_end(tmp_path):
    client, _engine, decoder, _trainer = make_client(tmp_path)
    known_decoder(decoder)
    with client.websocket_connect("/v1/audio/speech/ws") as ws:
        ws.send_json({"type": "start", "voice": "Hải Đăng"})
        assert ws.receive_json()["type"] == "ready"
        ws.send_json({"type": "append", "text": "Xin chào."})
        types = []
        while True:
            message = ws.receive_json()
            types.append(message["type"])
            if message["type"] == "speech.audio.done":
                break
        assert "speech.audio.delta" in types
        ws.send_json({"type": "end"})
        assert ws.receive_json()["type"] == "closed"


def test_ws_unknown_voice_reports_error(tmp_path):
    client, _engine, _decoder, _trainer = make_client(tmp_path)
    with client.websocket_connect("/v1/audio/speech/ws") as ws:
        ws.send_json({"type": "start", "voice": "không-tồn-tại"})
        message = ws.receive_json()
        assert message["type"] == "error"
        assert message["code"] == "invalid_voice"


def test_ws_cancel_is_barge_in_and_session_survives(tmp_path):
    client, _engine, decoder, _trainer = make_client(tmp_path)
    decoder.gate = threading.Event()
    with client.websocket_connect("/v1/audio/speech/ws") as ws:
        ws.send_json({"type": "start", "voice": "Hải Đăng"})
        assert ws.receive_json()["type"] == "ready"
        ws.send_json({"type": "append", "text": "Câu đầu tiên."})
        # The job blocks on the gate; cancel it (barge-in).
        time.sleep(0.1)
        ws.send_json({"type": "cancel"})
        decoder.gate.set()
        time.sleep(0.1)
        # The session still works: a new append produces audio.
        decoder.gate = None
        ws.send_json({"type": "append", "text": "Câu thứ hai."})
        types = []
        while True:
            message = ws.receive_json()
            types.append(message["type"])
            if message["type"] == "speech.audio.done":
                break
        assert "speech.audio.delta" in types
        ws.send_json({"type": "end"})
        assert ws.receive_json()["type"] == "closed"


def test_ws_auth_rejects_bad_key(tmp_path):
    client, _engine, _decoder, _trainer = make_client(tmp_path, api_key="secret")
    from starlette.websockets import WebSocketDisconnect

    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect("/v1/audio/speech/ws") as ws,
    ):
        ws.receive_json()


# -- web UI ----------------------------------------------------------------------


def test_ui_page_serves_the_studio(tmp_path):
    client, _engine, _decoder, _trainer = make_client(tmp_path)
    response = client.get("/ui")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    page = response.text
    # The page must reference the voice list and the synthesis form.
    assert 'id="voice-list"' in page
    assert 'id="synth-form"' in page
    assert "/ui/static/app.js" in page


def test_ui_static_assets_serve(tmp_path):
    client, _engine, _decoder, _trainer = make_client(tmp_path)
    js = client.get("/ui/static/app.js")
    assert js.status_code == 200
    assert "loadVoices" in js.text


# -- production hardening ---------------------------------------------------------


def test_warmup_marks_ready_and_reports_seconds(tmp_path):
    settings = Settings(
        model_path=MODEL_PATH,
        warmup=True,
        preload=False,
        queue_timeout=0.0,
        synthesis_timeout=0.0,
        max_text_chars=0,
        registry_path=str(tmp_path / "voices.json"),
        train_data_dir=str(tmp_path / "train"),
        trained_voices_dir=str(tmp_path / "voices"),
    )
    registry = VoiceRegistry(
        path=settings.registry_path, presets=preset_entries(PRESETS)
    )
    engine = TTSEngine(
        settings,
        registry=registry,
        phonemizer=FakePhonemizer(),
        decoder_factory=lambda _settings, _entry: FakeDecoder(),
    )
    assert not engine.is_ready  # not loaded yet
    engine.load()
    assert engine.is_warm
    assert engine.is_ready
    assert engine.info()["warmup_seconds"] is not None
    body = engine.prometheus()
    assert "vieneu_warmup_seconds" in body


def test_circuit_breaker_sheds_after_consecutive_failures(tmp_path):
    client, _engine, decoder, _trainer = make_client(tmp_path)
    decoder.fail_times = 99  # every decode raises
    for _ in range(5):  # breaker_failures default is 5
        response = client.post(
            "/v1/audio/speech",
            json={"input": "x", "voice": "Hải Đăng"},
        )
        assert response.status_code == 500  # decoder failure surfaces as internal
    response = client.post(
        "/v1/audio/speech",
        json={"input": "x", "voice": "Hải Đăng"},
    )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "circuit_open"
    assert response.headers.get("retry-after")


def test_decode_retries_transient_failure(tmp_path):
    client, _engine, decoder, _trainer = make_client(tmp_path)
    decoder.fail_times = 1  # first attempt fails, second succeeds
    response = client.post(
        "/v1/audio/speech",
        json={"input": "xin chào", "voice": "Hải Đăng", "response_format": "pcm"},
    )
    assert response.status_code == 200
    assert len(decoder.calls) >= 2


def test_activity_log_records_requests_and_train(tmp_path):
    client, _engine, _decoder, _trainer = make_client(tmp_path)
    client.post("/v1/audio/speech", json={"input": "x", "voice": "Hải Đăng"})
    events = client.get("/v1/activity").json()["events"]
    kinds = {event["kind"] for event in events}
    assert "request" in kinds
    request_events = [e for e in events if e["kind"] == "request"]
    assert request_events[-1]["path"] == "/v1/audio/speech"
    assert request_events[-1]["latency_ms"] >= 0


def test_voices_expose_consent_fields(tmp_path):
    client, engine, _decoder, _trainer = make_client(tmp_path)
    entry = engine.registry.resolve("Hải Đăng", engine.default_voice)
    assert entry.consent_owner is None  # presets carry no consent
    body = client.get("/v1/voices").json()
    card = body["data"][0]
    assert "consent_owner" in card
    assert "consent_date" in card
    assert "consent_source" in card
