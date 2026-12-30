"""Hardening tests: micro-batching, cache keys, WS pcm, upload caps,
traversal, LRU eviction, SQLite persistence, and SSE keepalive."""

import asyncio
import base64
import json
import threading

import numpy as np
import pytest
from fakes import FakeDecoder, FakePhonemizer
from fastapi.testclient import TestClient

from app.cache import CacheKey
from app.config import RuntimeConfig, Settings
from app.engine import TTSEngine
from app.microbatch import MicroBatcher
from app.routers.openai_compat import _keepalive
from app.security import check_reference
from app.server import create_app
from app.store import Store
from app.train import TrainingService
from app.voices import VoiceEntry, VoiceRegistry, preset_entries

PRESETS = [
    ("⭐ Hải Đăng — male voice", "Hải Đăng"),
    ("⭐ Mai Anh — female voice", "Mai Anh"),
]
MODEL_PATH = "models/vieneu-turbo"


def make_engine(tmp_path, *, device="cpu", **overrides):
    settings = Settings(
        model_path=MODEL_PATH,
        served_model_name="VieNeu-TTS-v3-Turbo",
        preload=False,
        warmup=False,
        synthesis_timeout=0.0,
        max_text_chars=0,
        babble_guard=False,
        device=device,
        registry_path=str(tmp_path / "voices.json"),
        train_data_dir=str(tmp_path / "train"),
        trained_voices_dir=str(tmp_path / "voices"),
        **overrides,
    )
    registry = VoiceRegistry(
        path=settings.registry_path, presets=preset_entries(PRESETS)
    )
    decoder = FakeDecoder()
    engine = TTSEngine(
        settings,
        registry=registry,
        runtime=RuntimeConfig.from_settings(settings),
        phonemizer=FakePhonemizer(),
        decoder_factory=lambda _settings, _entry: decoder,
    )
    engine.load()
    return engine, decoder


def make_client(tmp_path, **settings_overrides):
    settings = Settings(
        model_path=MODEL_PATH,
        served_model_name="VieNeu-TTS-v3-Turbo",
        preload=False,
        warmup=False,
        synthesis_timeout=0.0,
        max_text_chars=0,
        babble_guard=False,
        registry_path=str(tmp_path / "voices.json"),
        train_data_dir=str(tmp_path / "train"),
        trained_voices_dir=str(tmp_path / "voices"),
        **settings_overrides,
    )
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
    engine.load()
    trainer = TrainingService(settings, registry, engine=engine, runtime=runtime)
    app = create_app(settings, runtime=runtime, engine=engine, trainer=trainer)
    return TestClient(app), engine, decoder, trainer


# -- micro-batching ---------------------------------------------------------------


def test_microbatch_groups_concurrent_offline_decodes(tmp_path):
    """Two offline GPU requests in one window share one decode_batch call."""
    engine, decoder = make_engine(tmp_path, device="cuda", microbatch=True)
    # No CUDA here; force the device so the batcher path activates.
    engine._device = "cuda"
    # Two decodes must overlap to land in one micro-batch window: a long
    # window makes the two thread submits deterministic, not a race.
    engine._microbatch = MicroBatcher(window_seconds=0.5)
    # Two decodes must overlap to land in one micro-batch window.
    engine.settings = engine.settings.merge(max_concurrency=2)
    results: dict[str, np.ndarray] = {}

    def synth(text: str) -> None:
        results[text] = engine.synthesize(text, voice="Hải Đăng")

    threads = [
        threading.Thread(target=synth, args=(text,))
        for text in ("Xin chào cả nhà.", "Hôm nay trời đẹp quá.")
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert len(decoder.batches) == 1, decoder.batches
    texts, voice, _speed, _ref, _temp = decoder.batches[0]
    assert sorted(texts) == sorted(["Xin chào cả nhà.", "Hôm nay trời đẹp quá."])
    assert voice == "Hải Đăng"
    assert set(results) == {"Xin chào cả nhà.", "Hôm nay trời đẹp quá."}
    assert engine._microbatch.batches == 1


def test_microbatch_off_when_disabled(tmp_path):
    """With MICROBATCH off the GPU path decodes one by one."""
    engine, decoder = make_engine(tmp_path, device="cuda", microbatch=False)
    engine._device = "cuda"
    engine.synthesize("Xin chào.", voice="Hải Đăng")
    assert decoder.batches == []
    assert len(decoder.calls) == 1


def test_microbatch_resolves_all_futures_over_max_group(tmp_path):
    """MAX_GROUP + 5 requests in one group decode in slices; none hangs."""
    from app.microbatch import MAX_GROUP

    engine, decoder = make_engine(tmp_path, device="cuda", microbatch=True)
    engine._device = "cuda"
    engine._microbatch = MicroBatcher(window_seconds=0.5)
    engine.settings = engine.settings.merge(max_concurrency=64)
    total = MAX_GROUP + 5
    results: dict[int, np.ndarray] = {}

    def synth(index: int) -> None:
        results[index] = engine.synthesize(f"Câu số {index}.", voice="Hải Đăng")

    threads = [threading.Thread(target=synth, args=(index,)) for index in range(total)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert len(results) == total
    assert sum(len(batch[0]) for batch in decoder.batches) == total
    # 37 requests in one window decode as two slices: 32 + 5.
    assert [len(batch[0]) for batch in decoder.batches] == [MAX_GROUP, 5]


def test_microbatch_resolves_every_request_over_the_group_cap(tmp_path):
    """A group over MAX_GROUP decodes in slices; no future is left hanging."""
    engine, decoder = make_engine(tmp_path, device="cuda", microbatch=True)
    engine._device = "cuda"
    engine.settings = engine.settings.merge(max_concurrency=64)
    results: dict[int, np.ndarray] = {}

    def synth(index: int) -> None:
        results[index] = engine.synthesize(f"Câu số {index}.", voice="Hải Đăng")

    threads = [threading.Thread(target=synth, args=(index,)) for index in range(40)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert len(results) == 40
    assert sum(len(batch[0]) for batch in decoder.batches) == 40


# -- cache key separation ---------------------------------------------------------


def test_cache_key_separates_reference():
    base = {
        "text": "hello",
        "voice": "v",
        "speed": 1.0,
        "fmt": "pcm",
        "sample_rate": 48000,
    }
    ref_a = CacheKey(ref_fingerprint="aa", **base)
    ref_b = CacheKey(ref_fingerprint="bb", **base)
    assert ref_a != ref_b
    assert CacheKey(**base) == CacheKey(**base)


# -- WebSocket pcm carries no wav header ------------------------------------------


def test_ws_pcm_deltas_never_carry_a_wav_header(tmp_path):
    client, _engine, _decoder, _trainer = make_client(tmp_path)
    with client.websocket_connect("/v1/audio/speech/ws") as ws:
        ws.receive_json()  # session.created
        ws.send_json(
            {
                "type": "session.update",
                "session": {"voice": "Hải Đăng", "response_format": "pcm"},
            }
        )
        assert ws.receive_json()["type"] == "session.updated"
        ws.send_json({"type": "input_text.append", "text": "Xin chào."})
        ws.send_json({"type": "end"})
        deltas = []
        while True:
            message = ws.receive_json()
            if message["type"] == "response.output_audio.delta":
                deltas.append(message)
            elif message["type"] in ("response.done", "closed", "error"):
                break
    assert deltas, "no audio deltas arrived"
    for delta in deltas:
        raw = base64.b64decode(delta["audio"])
        assert not raw.startswith(b"\xff\xff\xff\xff"), "pcm carried the wav sentinel"
        assert len(raw) % 2 == 0


# -- upload caps --------------------------------------------------------------------


def test_train_upload_over_the_clip_cap_is_413(tmp_path):
    # max_upload_mb=1 gives a 1 MiB per-clip cap.
    client, _engine, _decoder, _trainer = make_client(tmp_path, max_upload_mb=1)
    response = client.post(
        "/v1/voices/train",
        files=[("files", ("clip.wav", b"x" * (2 * 1024 * 1024), "audio/wav"))],
        data={"name": "test"},
    )
    assert response.status_code == 413
    body = response.json()["error"]
    assert body["code"] == "upload_too_large"


def test_train_upload_over_the_total_cap_is_413(tmp_path):
    # 10 clips of 900 KiB stay under the 1 MiB clip cap but cross the 8 MiB
    # batch total (8x the clip cap).
    client, _engine, _decoder, _trainer = make_client(tmp_path, max_upload_mb=1)
    files = [
        ("files", (f"clip{i}.wav", b"x" * (900 * 1024), "audio/wav")) for i in range(10)
    ]
    response = client.post("/v1/voices/train", files=files, data={"name": "test"})
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "upload_too_large"


# -- traversal and SSRF --------------------------------------------------------------


def test_reference_outside_the_data_root_is_400(tmp_path):
    client, _engine, _decoder, _trainer = make_client(tmp_path)
    response = client.post(
        "/v1/audio/speech",
        json={
            "input": "hello",
            "voice": "Hải Đăng",
            "reference_audio": "../secret.wav",
        },
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_reference"


def test_reference_absolute_path_outside_root_is_400(tmp_path):
    client, _engine, _decoder, _trainer = make_client(tmp_path)
    response = client.post(
        "/v1/audio/speech",
        json={
            "input": "hello",
            "voice": "Hải Đăng",
            "reference_audio": "/etc/passwd",
        },
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_reference"


def test_check_reference_allows_http_and_rejects_odd_schemes(tmp_path):
    check_reference("https://cdn.example.com/a.wav", tmp_path)
    with pytest.raises(Exception) as excinfo:
        check_reference("file:///etc/passwd", tmp_path)
    assert excinfo.value.code == "invalid_reference"


# -- LRU eviction --------------------------------------------------------------------


def test_lru_evicts_the_oldest_entry(tmp_path):
    engine, _decoder = make_engine(tmp_path, cache_max_entries=2)
    key_a = CacheKey(text="a", voice="v", speed=1.0, fmt="pcm", sample_rate=48000)
    key_b = CacheKey(text="b", voice="v", speed=1.0, fmt="pcm", sample_rate=48000)
    key_c = CacheKey(text="c", voice="v", speed=1.0, fmt="pcm", sample_rate=48000)
    engine.cache_put(key_a, b"a")
    engine.cache_put(key_b, b"b")
    engine.cache_put(key_c, b"c")
    assert engine.cache_get(key_a) is None
    assert engine.cache_get(key_b) == b"b"
    assert engine.cache_get(key_c) == b"c"


# -- SQLite persistence ----------------------------------------------------------------


def test_store_persists_voices_across_reopen(tmp_path):
    db = tmp_path / "vieneu.db"
    store = Store(db)
    entry = VoiceEntry(
        id="clone-1",
        label="Cloned",
        kind="cloned",
        device="any",
        gender="female",
        style="general",
        language="vi-VN",
        state="ready",
    )
    store.voice_upsert(entry.to_json())
    store.close()
    reopened = Store(db)
    rows = reopened.voices_all()
    assert [row["id"] for row in rows] == ["clone-1"]
    reopened.close()


def test_registry_migrates_json_once_then_drops_the_file(tmp_path):
    db = tmp_path / "vieneu.db"
    json_path = tmp_path / "voices.json"
    json_path.write_text(
        json.dumps(
            {
                "voices": [
                    {
                        "id": "clone-1",
                        "label": "Cloned",
                        "kind": "cloned",
                        "device": "any",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    store = Store(db)
    registry = VoiceRegistry(path=json_path, store=store)
    assert registry.migrate_json() is True
    assert not json_path.exists(), "the legacy file must be dropped after migrate"
    assert [e.id for e in registry.entries()] == ["clone-1"]
    # Idempotent: a second migrate does nothing.
    assert registry.migrate_json() is False
    store.close()


def test_train_jobs_persist_and_recover_marks_interrupted(tmp_path):
    db = tmp_path / "vieneu.db"
    store = Store(db)
    settings = Settings(
        model_path=MODEL_PATH,
        preload=False,
        warmup=False,
        registry_path=str(tmp_path / "voices.json"),
        train_data_dir=str(tmp_path / "train"),
        trained_voices_dir=str(tmp_path / "voices"),
    )
    store.job_upsert(
        {
            "id": "job-1",
            "name": "crashed",
            "state": "training",
            "created_at": 1.0,
        }
    )
    # An orphan job directory with no row.
    orphan = tmp_path / "train" / "job-orphan"
    orphan.mkdir(parents=True)
    (orphan / "metadata.csv").write_text("x", encoding="utf-8")

    registry = VoiceRegistry(path=settings.registry_path)
    trainer = TrainingService(settings, registry, store=store)
    assert trainer.recover() == 1
    rows = store.jobs_all()
    assert rows[0]["state"] == "failed"
    assert rows[0]["error"] == "interrupted"
    assert not orphan.exists(), "the orphan job dir must be removed"
    store.close()


# -- SSE keepalive ---------------------------------------------------------------------


def test_sse_keepalive_injects_a_comment_while_idle():
    async def slow_chunks():
        await asyncio.sleep(0.15)
        yield np.zeros(10, dtype=np.float32)

    async def collect():
        out = []
        async for item in _keepalive(slow_chunks(), 0.05):
            out.append(item)
        return out

    items = asyncio.run(collect())
    # The chunk takes 150 ms, the keepalive window 50 ms: at least one
    # comment precedes the chunk, and the chunk itself arrives last.
    assert items[0] == b": keepalive\n\n"
    assert all(item == b": keepalive\n\n" for item in items[:-1])
    assert isinstance(items[-1], np.ndarray)
