"""Tests for EngineCore: grouping, cache, backpressure, voices, native output."""

import struct
import threading
import time

import numpy as np
import pytest
from fakes import FakeDecoder, FakePhonemizer

from app.audio import to_pcm16le
from app.cache import CacheKey
from app.config import RuntimeConfig, Settings
from app.engine import TTSEngine
from app.schemas import APIError
from app.voices import VoiceEntry, VoiceRegistry

PRESETS = [
    ("⭐ Hải Đăng — male voice", "Hải Đăng"),
    ("⭐ Mai Anh — female voice", "Mai Anh"),
]


def make_engine(tmp_path, **overrides):
    # Base settings first, then the test's explicit overrides: one value per
    # key always wins (merge rejects duplicates instead of double kwargs).
    settings = Settings(
        model_path="fake/repo",
        preload=False,
        warmup=False,
        synthesis_timeout=0.0,
        max_text_chars=0,
        babble_guard=False,
        cache_max_entries=8,
        cache_max_bytes=1 << 20,
        registry_path=str(tmp_path / "voices.json"),
    ).merge(**overrides)
    registry = VoiceRegistry(
        path=settings.registry_path,
        presets=[
            VoiceEntry(id="Hải Đăng", label="Hải Đăng"),
            VoiceEntry(id="Mai Anh", label="Mai Anh"),
        ],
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
    return engine, decoder


def test_first_sentence_decodes_alone_and_later_sentences_group(tmp_path):
    engine, decoder = make_engine(tmp_path)
    engine._adaptive.target = 20
    engine.synthesize("Mot hai ba. Bon nam sau. Tam bon nam.")
    texts = [call[0] for call in decoder.calls]
    # First sentence alone (fast TTFA); the two 12-rune sentences exceed a
    # 20-rune budget together, so each decodes as its own group.
    assert texts == ["Mot hai ba.", "Bon nam sau.", "Tam bon nam."]


def test_grouping_target_merges_later_sentences(tmp_path):
    engine, decoder = make_engine(tmp_path)
    engine._adaptive.target = 30
    engine.synthesize("Mot hai ba. Bon nam sau. Tam bon nam.")
    texts = [call[0] for call in decoder.calls]
    assert texts == ["Mot hai ba.", "Bon nam sau. Tam bon nam."]


def test_group_over_510_runes_splits_at_clause_breaks(tmp_path):
    engine, decoder = make_engine(tmp_path)
    engine._adaptive.target = 510
    engine.synthesize("cây, " * 300)
    texts = [call[0] for call in decoder.calls]
    assert len(texts) > 1
    assert all(len(text) <= 510 for text in texts)


def test_native_output_is_plain_concatenation(tmp_path):
    engine, decoder = make_engine(tmp_path)
    decoder._samples = lambda text: np.array([0.0, 0.5, -0.5, 1.0], dtype=np.float32)
    audio = engine.synthesize("Xin chào.")
    assert np.array_equal(audio, np.array([0.0, 0.5, -0.5, 1.0], dtype=np.float32))
    assert to_pcm16le(audio) == struct.pack("<4h", 0, 16384, -16384, 32767)


def test_two_groups_concatenate_without_seam_processing(tmp_path):
    engine, decoder = make_engine(tmp_path)
    decoder._samples = lambda text: np.full(
        2, 0.25 if text.startswith("A") else -0.25, dtype=np.float32
    )
    audio = engine.synthesize("A. B.")
    assert np.array_equal(audio, np.array([0.25, 0.25, -0.25, -0.25], dtype=np.float32))


def test_cache_round_trip(tmp_path):
    engine, _decoder = make_engine(tmp_path)
    key = CacheKey(
        text="Xin chào.", voice="Hải Đăng", speed=1.0, fmt="wav", sample_rate=48000
    )
    assert engine.cache_get(key) is None
    engine.cache_put(key, b"bytes")
    assert engine.cache_get(key) == b"bytes"
    engine.cache_clear()
    assert engine.cache_get(key) is None


def test_unknown_voice_is_400(tmp_path):
    engine, _decoder = make_engine(tmp_path)
    with pytest.raises(APIError) as exc_info:
        engine.synthesize("Xin chào.", voice="khong-co")
    assert exc_info.value.status_code == 400
    assert exc_info.value.code == "invalid_voice"


def test_trained_voice_on_cpu_is_503_with_retry_after(tmp_path):
    engine, _decoder = make_engine(tmp_path)
    engine.registry.append(
        VoiceEntry(
            id="trained1",
            label="Trained",
            kind="trained",
            device="gpu",
            model_dir="/tmp/merged",
        )
    )
    with pytest.raises(APIError) as exc_info:
        engine.synthesize("Xin chào.", voice="trained1")
    assert exc_info.value.status_code == 503
    assert exc_info.value.code == "voice_requires_gpu"
    assert exc_info.value.retry_after == 5.0
    assert exc_info.value.headers()["Retry-After"] == "5"


def test_backpressure_sheds_with_503_when_queue_full(tmp_path):
    engine, decoder = make_engine(tmp_path)
    engine.runtime.max_queue = 2
    decoder.gate = threading.Event()

    holder = threading.Thread(target=engine.synthesize, args=("A.",), daemon=True)
    holder.start()
    assert decoder.entered.wait(2.0)

    waiter = threading.Thread(target=engine.synthesize, args=("B.",), daemon=True)
    waiter.start()
    time.sleep(0.05)

    with pytest.raises(APIError) as exc_info:
        engine.synthesize("C.")
    assert exc_info.value.status_code == 503
    assert exc_info.value.code == "server_busy"
    assert exc_info.value.retry_after >= 1.0

    decoder.gate.set()
    holder.join(timeout=5)
    waiter.join(timeout=5)


def test_queued_request_waits_for_a_slot_without_timeout(tmp_path):
    engine, decoder = make_engine(tmp_path)
    engine.runtime.max_queue = 2
    decoder.gate = threading.Event()

    errors: list[APIError] = []

    def run() -> None:
        try:
            engine.synthesize("B.")
        except APIError as exc:
            errors.append(exc)

    holder = threading.Thread(target=engine.synthesize, args=("A.",), daemon=True)
    holder.start()
    assert decoder.entered.wait(2.0)
    waiter = threading.Thread(target=run, daemon=True)
    waiter.start()
    time.sleep(0.3)

    assert errors == []
    decoder.gate.set()
    waiter.join(timeout=5)
    assert errors == []
    holder.join(timeout=5)


def test_contention_shrinks_the_long_chunk_cap(tmp_path):
    """Two jobs in the system: a long chunk gets a fair share, not all 510."""
    engine, decoder = make_engine(tmp_path)
    engine._active = 1
    engine._queued = 1
    text = "x" * 600 + " Câu ngắn."
    list(engine._chunks_for(decoder, "Hải Đăng", text, 1.0, None, False))
    parts = [len(part) for part, *_ in decoder.calls]
    assert max(parts) <= 255


def test_lonely_job_keeps_the_full_chunk_cap(tmp_path):
    engine, decoder = make_engine(tmp_path)
    engine._active = 1
    engine._queued = 0
    text = "x" * 600 + " Câu ngắn."
    list(engine._chunks_for(decoder, "Hải Đăng", text, 1.0, None, False))
    parts = [len(part) for part, *_ in decoder.calls]
    assert 255 < max(parts) <= 510


def test_idle_request_grows_the_adaptive_target(tmp_path):
    """The grow branch needs queued == 0: a lone idle request must grow it."""
    engine, _decoder = make_engine(tmp_path)
    before = engine._adaptive.target
    engine.synthesize("Xin chào.", voice="Hải Đăng")
    assert engine._adaptive.snapshot()["last_action"] == "grow"
    assert engine._adaptive.target > before


def test_babble_guard_retries_once_at_lower_temperature(tmp_path):
    engine, decoder = make_engine(tmp_path, babble_guard=True)
    # Runaway audio: 30 s for a two-word text trips the max bound.
    decoder._samples = lambda text: np.full(48000 * 30, 0.25, dtype=np.float32)
    temps: list[float] = []
    real_decode = decoder.decode

    def spy(text, voice, speed, ref=None, temperature=0.8):
        temps.append(temperature)
        return real_decode(text, voice, speed, ref, temperature)

    decoder.decode = spy
    engine.synthesize("Xin chào cả nhà.", voice="Hải Đăng")
    assert temps == [0.8, 0.55]
    assert engine._counters.babble_retries == 1


def test_babble_guard_retries_on_silence(tmp_path):
    engine, decoder = make_engine(tmp_path, babble_guard=True)
    decoder._samples = lambda text: np.zeros(4800, dtype=np.float32)
    engine.synthesize("Xin chào cả nhà.", voice="Hải Đăng")
    assert engine._counters.babble_retries == 1


def _wait_queued(engine, depth, timeout=5.0):
    """Block until ``depth`` jobs wait in the gate; fail loudly otherwise."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if engine._queued >= depth:
            return
        time.sleep(0.01)
    raise AssertionError(f"only {engine._queued} of {depth} waiters queued")


def test_interactive_preempts_queued_bulk(tmp_path):
    engine, decoder = make_engine(tmp_path)
    decoder.gate = threading.Event()
    holder = threading.Thread(target=engine.synthesize, args=("hold.",), daemon=True)
    holder.start()
    assert decoder.entered.wait(2.0)
    bulk = threading.Thread(target=engine.synthesize, args=("bulk.",), daemon=True)
    bulk.start()
    time.sleep(0.1)
    interactive = threading.Thread(
        target=engine.synthesize, args=("live.",), kwargs={"priority": 0}, daemon=True
    )
    interactive.start()
    _wait_queued(engine, 2)
    decoder.gate.set()
    holder.join(timeout=5)
    interactive.join(timeout=5)
    bulk.join(timeout=5)
    calls = [call[0] for call in decoder.calls]
    assert calls.index("live.") < calls.index("bulk.")


def test_aged_bulk_waiter_is_not_starved(tmp_path):
    engine, decoder = make_engine(tmp_path, bulk_aging_seconds=0.1)
    decoder.gate = threading.Event()
    holder = threading.Thread(target=engine.synthesize, args=("hold.",), daemon=True)
    holder.start()
    assert decoder.entered.wait(2.0)
    bulk = threading.Thread(target=engine.synthesize, args=("bulk.",), daemon=True)
    bulk.start()
    time.sleep(0.3)  # past the aging threshold
    interactive = threading.Thread(
        target=engine.synthesize, args=("live.",), kwargs={"priority": 0}, daemon=True
    )
    interactive.start()
    _wait_queued(engine, 2)
    decoder.gate.set()
    holder.join(timeout=5)
    bulk.join(timeout=5)
    interactive.join(timeout=5)
    calls = [call[0] for call in decoder.calls]
    assert calls.index("bulk.") < calls.index("live.")


def test_adaptive_target_controls_the_group_size(tmp_path):
    """The controller's target is the grouping budget; a small one splits."""
    engine, decoder = make_engine(tmp_path)
    engine._adaptive.target = 100
    text = " ".join(f"Câu số {i}." for i in range(40))
    list(engine._chunks_for(decoder, "Hải Đăng", text, 1.0, None, False))
    sizes = [len(part) for part, *_ in decoder.calls]
    # The first sentence decodes alone; later groups accumulate to the target
    # plus the join spaces and the sentence that tipped it over.
    assert sizes[0] == 9
    assert max(sizes) <= 110
    assert len(sizes) > 1


def test_draining_refuses_new_work(tmp_path):
    engine, _decoder = make_engine(tmp_path)
    engine.begin_shutdown()
    with pytest.raises(APIError) as exc_info:
        engine.synthesize("Xin chào.")
    assert exc_info.value.status_code == 503
    assert exc_info.value.code == "server_shutting_down"
    assert exc_info.value.retry_after == 5.0


def test_speed_is_clamped_to_the_openai_bounds(tmp_path):
    engine, decoder = make_engine(tmp_path)
    engine.synthesize("A.", speed=5.0)
    engine.synthesize("B.", speed=0.01)
    assert decoder.calls[0][2] == 4.0
    assert decoder.calls[1][2] == 0.25


def test_resolve_voice_order_and_aliases(tmp_path):
    engine, _decoder = make_engine(tmp_path)
    assert engine.resolve_voice(None).id == "Hải Đăng"
    assert engine.resolve_voice("hải đăng").id == "Hải Đăng"
    assert engine.resolve_voice("alloy").id == "Mai Anh"


def test_mixed_vi_en_text_passes_untouched(tmp_path):
    engine, decoder = make_engine(tmp_path)
    text = "Tôi làm việc tại Google ở Hà Nội với team kỹ sư."
    engine.synthesize(text)
    # NFC only: nothing stripped, nothing re-tagged.
    assert decoder.calls[0][0] == text
    assert engine.phonemizer.dropped_words == 0
    assert engine.metrics()["dropped_words_total"] == 0
