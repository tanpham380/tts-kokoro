"""Tests for the adaptive chunk-target controller."""

import threading
import time

from fakes import FakeDecoder, FakePhonemizer

from app.adaptive import CHUNK_MAX, CHUNK_MIN, AdaptiveController
from app.config import RuntimeConfig, Settings
from app.engine import TTSEngine
from app.voices import VoiceEntry, VoiceRegistry


def _make_engine(tmp_path, **overrides):
    settings = Settings(
        model_path="fake/repo",
        preload=False,
        warmup=False,
        synthesis_timeout=0.0,
        max_text_chars=0,
        babble_guard=False,
        registry_path=str(tmp_path / "voices.json"),
    ).merge(**overrides)
    registry = VoiceRegistry(
        path=settings.registry_path,
        presets=[VoiceEntry(id="Hải Đăng", label="Hải Đăng")],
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


def test_initial_target_is_clamped_into_the_bounds():
    assert AdaptiveController(200).target == 200
    assert AdaptiveController(10).target == CHUNK_MIN
    assert AdaptiveController(9999).target == CHUNK_MAX


def test_deep_queue_shrinks_the_target():
    controller = AdaptiveController(200)
    controller.observe(ttfa=0.05, decode_seconds=0.1, audio_seconds=1.0, queued=8)
    assert controller.target == 150  # 200 * 0.75
    assert controller.last_action == "shrink"


def test_slow_ttfa_shrinks_the_target():
    controller = AdaptiveController(200)
    # One slow sample pushes the EWMA over the 0.30 s shrink threshold.
    controller.observe(ttfa=0.40, decode_seconds=0.4, audio_seconds=1.0, queued=0)
    assert controller.target == 150
    assert controller.last_action == "shrink"


def test_idle_fast_server_grows_the_target():
    controller = AdaptiveController(200)
    controller.observe(ttfa=0.05, decode_seconds=0.1, audio_seconds=1.0, queued=0)
    assert controller.target == 250  # 200 * 1.25
    assert controller.last_action == "grow"


def test_mixed_signal_holds_the_target():
    controller = AdaptiveController(200)
    # Queue non-empty but TTFA fine: neither shrink nor grow.
    controller.observe(ttfa=0.10, decode_seconds=0.2, audio_seconds=1.0, queued=3)
    assert controller.target == 200
    assert controller.last_action == "hold"


def test_target_never_leaves_the_bounds():
    controller = AdaptiveController(CHUNK_MIN)
    for _ in range(20):
        controller.observe(ttfa=0.05, decode_seconds=0.05, audio_seconds=1.0, queued=0)
    assert controller.target == CHUNK_MAX
    for _ in range(40):
        controller.observe(ttfa=0.9, decode_seconds=0.9, audio_seconds=1.0, queued=9)
    assert controller.target == CHUNK_MIN


def test_engine_shrinks_under_pressure_and_grows_back(tmp_path):
    """Sequential requests through TTSEngine drive both branches.

    Pressure: one holder plus eight waiters makes the holder finish with
    queued == 8, which shrinks the target. Recovery: once the queue drains,
    lone requests report queued == 0 and grow it back.
    """
    engine, decoder = _make_engine(tmp_path)
    decoder.gate = threading.Event()
    holder = threading.Thread(target=engine.synthesize, args=("A.",), daemon=True)
    holder.start()
    assert decoder.entered.wait(2.0)
    # Nine waiters: the ninth enqueues behind eight others, so its acquire
    # reports queued == 8, the shrink threshold.
    waiters = [
        threading.Thread(target=engine.synthesize, args=("B.",), daemon=True)
        for _ in range(9)
    ]
    for waiter in waiters:
        waiter.start()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and engine._queued < 9:
        time.sleep(0.01)
    assert engine._queued == 9
    decoder.gate.set()
    holder.join(timeout=5)
    for waiter in waiters:
        waiter.join(timeout=5)
    # The last waiter enqueued behind eight others, so its observe reports
    # queued == 8 and shrinks: the shrink branch is alive under pressure.
    pressure = engine._adaptive.snapshot()
    assert pressure["last_action"] == "shrink"
    before = engine._adaptive.target
    # Eight idle requests: enough fast samples to pull the ttfa and rtf EWMAs
    # under the grow thresholds again.
    for _ in range(8):
        engine.synthesize("Xin chào cả nhà.", voice="Hải Đăng")
    snapshot = engine._adaptive.snapshot()
    assert snapshot["last_action"] == "grow"
    assert engine._adaptive.target > before


def test_snapshot_reports_the_live_state():
    controller = AdaptiveController(200)
    controller.observe(ttfa=0.05, decode_seconds=0.1, audio_seconds=1.0, queued=0)
    snapshot = controller.snapshot()
    assert snapshot["chunk_target"] == 250
    assert snapshot["chunk_min"] == CHUNK_MIN
    assert snapshot["chunk_max"] == CHUNK_MAX
    assert snapshot["last_action"] == "grow"
    assert snapshot["ttfa_ewma"] > 0
