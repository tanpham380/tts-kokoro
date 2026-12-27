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
    stream_prefix,
    to_pcm16le,
    wav_streaming_header,
)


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
