"""Tests for the adaptive chunk-target controller."""

from app.adaptive import CHUNK_MAX, CHUNK_MIN, AdaptiveController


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


def test_snapshot_reports_the_live_state():
    controller = AdaptiveController(200)
    controller.observe(ttfa=0.05, decode_seconds=0.1, audio_seconds=1.0, queued=0)
    snapshot = controller.snapshot()
    assert snapshot["chunk_target"] == 250
    assert snapshot["chunk_min"] == CHUNK_MIN
    assert snapshot["chunk_max"] == CHUNK_MAX
    assert snapshot["last_action"] == "grow"
    assert snapshot["ttfa_ewma"] > 0
