"""Tests for audio encoding: clamping, containers, streaming pieces, cache-free."""

import base64
import struct

import numpy as np
import pytest

from app.audio import (
    AudioError,
    FfmpegStreamEncoder,
    base64_chunk,
    concat,
    duration_seconds,
    encode,
    encode_stream_chunk,
    ffmpeg_available,
    iter_frames,
    pcm16le_to_float32,
    resample_rate,
    resample_time,
    stream_prefix,
    to_pcm16le,
    wav_streaming_header,
)


def _sine(freq: float, sr: int, seconds: float) -> np.ndarray:
    t = np.arange(int(sr * seconds), dtype=np.float64) / sr
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _dominant_freq(samples: np.ndarray, sr: int) -> float:
    windowed = samples * np.hanning(samples.size)
    spec = np.abs(np.fft.rfft(windowed))
    return float(np.argmax(spec) * sr / samples.size)


def test_pcm16_clamps_never_wraps():
    samples = np.array([1.5, -1.5, 0.0, 0.5], dtype=np.float32)
    # Wrapping would turn 1.5 into -32768 (a loud click); clamping holds it.
    assert to_pcm16le(samples) == struct.pack("<4h", 32767, -32767, 0, 16384)


def test_pcm16_round_trip():
    rng = np.random.default_rng(7)
    # Clip to [-1, 1] first: to_pcm16le clamps out-of-range values by design,
    # and clamped samples cannot round-trip.
    samples = np.clip(rng.standard_normal(1000) * 0.9, -1.0, 1.0).astype(np.float32)
    back = pcm16le_to_float32(to_pcm16le(samples))
    assert np.allclose(back, samples, atol=1.0 / 32767)


def test_empty_pcm_is_empty_bytes():
    assert to_pcm16le(np.zeros(0, dtype=np.float32)) == b""
    assert pcm16le_to_float32(b"").size == 0


def test_wav_header_carries_the_unknown_length_sentinel():
    header = wav_streaming_header(48000)
    assert header[:4] == b"RIFF"
    assert header[4:8] == b"\xff\xff\xff\xff"
    assert b"WAVE" in header
    assert struct.pack("<I", 48000) in header


def test_stream_prefix_only_wav_needs_one():
    assert stream_prefix("wav", 48000) == wav_streaming_header(48000)
    assert stream_prefix("pcm", 48000) == b""


def test_encode_stream_chunk_handles_pcm_and_wav_only():
    samples = np.full(2, 0.5, dtype=np.float32)
    assert encode_stream_chunk(samples, "pcm", 48000) == to_pcm16le(samples)
    assert encode_stream_chunk(samples, "wav", 48000) == to_pcm16le(samples)
    with pytest.raises(AudioError):
        encode_stream_chunk(samples, "mp3", 48000)


def test_encode_pcm_and_wav_in_process():
    samples = np.full(100, 0.25, dtype=np.float32)
    assert encode(samples, "pcm", 48000) == to_pcm16le(samples)
    wav = encode(samples, "wav", 48000)
    assert wav[:4] == b"RIFF"
    assert len(wav) > 44
    with pytest.raises(AudioError):
        encode(samples, "nope", 48000)


def test_concat_tolerates_empty_single_and_many():
    assert concat([]).size == 0
    one = np.full(3, 0.5, dtype=np.float32)
    assert np.array_equal(concat([one]), one)
    two = np.full(2, -0.5, dtype=np.float32)
    assert np.array_equal(
        concat([one, two]), np.array([0.5, 0.5, 0.5, -0.5, -0.5], dtype=np.float32)
    )


def test_iter_frames_slices_without_gaps():
    samples = np.arange(10, dtype=np.float32)
    frames = list(iter_frames(samples, 3))
    assert [len(f) for f in frames] == [3, 3, 3, 1]
    assert np.array_equal(np.concatenate(frames), samples)
    with pytest.raises(ValueError):
        list(iter_frames(samples, 0))


def test_base64_chunk_round_trips():
    data = b"\x00\x01\xfe\xff"
    assert base64.b64decode(base64_chunk(data)) == data


def test_duration_seconds():
    assert duration_seconds(np.zeros(48000, dtype=np.float32), 48000) == 1.0
    assert duration_seconds(np.zeros(0, dtype=np.float32), 0) == 0.0


def test_resample_time_keeps_pitch_and_scales_length():
    sig = _sine(440, 48000, 1.0)
    fast = resample_time(sig, 1.5)
    assert len(fast) == pytest.approx(48000 / 1.5, rel=0.05)
    # Linear interpolation would have dragged the pitch to 660 Hz; atempo
    # keeps it at 440 Hz.
    assert _dominant_freq(fast, 48000) == pytest.approx(440, abs=15)
    slow = resample_time(sig, 0.5)
    assert len(slow) == pytest.approx(96000, rel=0.05)
    assert _dominant_freq(slow, 48000) == pytest.approx(440, abs=15)
    # speed == 1.0 is the native path: byte-exact.
    assert np.array_equal(resample_time(sig, 1.0), sig)


def test_resample_rate_low_passes_before_downsampling():
    # A 16 kHz tone lives above the 8 kHz Nyquist band: a proper resampler
    # removes it, linear interpolation would alias it back into the band.
    tone = _sine(16000, 48000, 0.5)
    out = resample_rate(tone, 48000, 8000)
    assert len(out) == pytest.approx(4000, rel=0.02)
    residual = np.abs(np.fft.rfft(out)).max() / np.abs(np.fft.rfft(tone)).max()
    assert residual < 0.05
    # In-band content survives the conversion.
    voice = _sine(1000, 48000, 0.5)
    out2 = resample_rate(voice, 48000, 8000)
    assert _dominant_freq(out2, 8000) == pytest.approx(1000, abs=20)
    # Same rate is the native path: byte-exact.
    assert np.array_equal(resample_rate(tone, 48000, 48000), tone)


def test_resample_time_wsola_preserves_a_220hz_fundamental():
    sig = _sine(220, 48000, 0.8)
    fast = resample_time(sig, 1.5)
    assert len(fast) == pytest.approx(0.8 * 48000 / 1.5, rel=0.05)
    assert _dominant_freq(fast, 48000) == pytest.approx(220, rel=0.05)


def test_crossfade_seam_is_byte_exact_at_zero_and_smooth_at_positive():
    from app.audio import crossfade_seam

    head = np.full(1000, 0.5, dtype=np.float32)
    tail = np.full(1000, -0.5, dtype=np.float32)
    joined = crossfade_seam(head, tail, 0)
    assert np.array_equal(joined, np.concatenate([head, tail]))
    blended = crossfade_seam(head, tail, 240)
    # The blend consumes the overlap: 1000 + 1000 - 240 samples.
    assert blended.size == 1760
    seam = blended[760:1000]
    # A raised-cosine blend has no sample-to-sample jump bigger than the step.
    assert np.abs(np.diff(seam)).max() <= 1.0
    # The middle of the blend sits between the two levels, not on either.
    assert blended[880] == pytest.approx(0.0, abs=0.05)


def test_ffmpeg_stream_encoder_keeps_one_encoder_alive():
    if not ffmpeg_available():
        pytest.skip("ffmpeg not on PATH")
    encoder = FfmpegStreamEncoder("mp3", 48000)
    first = encoder.write(to_pcm16le(np.full(4800, 0.3, dtype=np.float32)))
    tail = encoder.close()
    body = first + tail
    assert len(body) > 0
    # An MP3 frame starts with a 0xFFE sync word.
    assert body[0] == 0xFF and body[1] & 0xE0 == 0xE0
