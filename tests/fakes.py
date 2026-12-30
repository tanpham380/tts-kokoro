"""Fake doubles for the test suite: zero GPU, zero network, zero model download.

Every test injects these through the :class:`~app.protocols.Decoder` and
:class:`~app.protocols.Phonemizer` boundaries or the SDK seam, so the whole
suite runs on a bare laptop.
"""

from __future__ import annotations

import threading

import numpy as np


class FakePhonemizer:
    """Rune count equals character count; records every text it saw."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.dropped_words = 0

    def phonemize(self, text: str) -> tuple[str, int]:
        self.calls.append(text)
        return text, len(text)


class FakeDecoder:
    """Deterministic 48 kHz decoder. Records every call.

    ``gate`` (when set) makes :meth:`decode` block until the event is set,
    and ``entered`` fires when a decode starts — both used by the
    backpressure tests. ``fail_times`` makes the next N decodes raise, for
    the retry and circuit-breaker tests.
    """

    sample_rate = 48000

    def __init__(self, chunk_samples: int = 4800) -> None:
        self.calls: list[tuple[str, str, float, str | None, float]] = []
        self.batches: list[tuple[list[str], str, float, str | None, float]] = []
        self.chunk_samples = chunk_samples
        self.gate: threading.Event | None = None
        self.entered = threading.Event()
        self.fail_times = 0

    def _maybe_fail(self) -> None:
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError("transient decoder failure")

    def _samples(self, text: str) -> np.ndarray:
        seed = abs(hash(text)) % (2**32)
        rng = np.random.default_rng(seed)
        return (rng.standard_normal(self.chunk_samples) * 0.5).astype(np.float32)

    def decode(
        self,
        text: str,
        voice: str,
        speed: float,
        ref_audio: str | None = None,
        temperature: float = 0.8,
    ) -> np.ndarray:
        self.calls.append((text, voice, speed, ref_audio, temperature))
        self.entered.set()
        self._maybe_fail()
        if self.gate is not None:
            self.gate.wait()
        return self._samples(text)

    def decode_stream(
        self,
        text: str,
        voice: str,
        speed: float,
        ref_audio: str | None = None,
        temperature: float = 0.8,
    ):
        self.calls.append((text, voice, speed, ref_audio, temperature))
        self.entered.set()
        self._maybe_fail()
        if self.gate is not None:
            self.gate.wait()
        audio = self._samples(text)
        half = max(1, self.chunk_samples // 2)
        for start in range(0, len(audio), half):
            yield audio[start : start + half]

    def decode_batch(
        self,
        texts: list[str],
        voice: str,
        speed: float,
        ref_audio: str | None = None,
        temperature: float = 0.8,
    ) -> list[np.ndarray]:
        self.batches.append((texts, voice, speed, ref_audio, temperature))
        self.entered.set()
        self._maybe_fail()
        if self.gate is not None:
            self.gate.wait()
        return [self._samples(text) for text in texts]


class FakeSDK:
    """Stands in for ``vieneu.Vieneu`` in backend tests."""

    def __init__(self, presets: list[tuple[str, str]] | None = None) -> None:
        self.calls: list[tuple[str, str, dict]] = []
        self.presets = (
            presets
            if presets is not None
            else [("⭐ Hải Đăng — male voice", "Hải Đăng")]
        )
        self.closed = False

    def infer(self, text: str, **kwargs) -> np.ndarray:
        self.calls.append(("infer", text, kwargs))
        return np.full(4800, 0.25, dtype=np.float32)

    def infer_stream(self, text: str, **kwargs):
        self.calls.append(("infer_stream", text, kwargs))
        yield np.full(2400, 0.25, dtype=np.float32)
        yield np.full(2400, 0.5, dtype=np.float32)

    def infer_batch(self, texts, **kwargs):
        self.calls.append(("infer_batch", texts, kwargs))
        return [np.full(4800, 0.25, dtype=np.float32) for _ in texts]

    def list_preset_voices(self) -> list[tuple[str, str]]:
        return list(self.presets)

    def close(self) -> None:
        self.closed = True
