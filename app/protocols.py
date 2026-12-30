"""The two model boundaries: every decoder and phonemizer implements these.

Tests inject fake doubles through these protocols, so the suite runs with no
GPU, no network and no model download. Production code imports the concrete
VieNeu classes from :mod:`app.backends.vieneu`; nothing else touches the SDK.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol

import numpy as np


class Phonemizer(Protocol):
    """Counts runes for the scheduler's chunk grouping.

    ``phonemize`` returns the text the decoder will receive plus its rune
    count. For VieNeu the text passes through unchanged: the SDK phonemizes
    internally and sea-g2p detects Vi/En boundaries inside mixed text on its
    own, so English spans are never stripped or re-tagged here.
    """

    def phonemize(self, text: str) -> tuple[str, int]: ...


class Decoder(Protocol):
    """Decodes text chunks to 48 kHz float32 audio."""

    sample_rate: int

    def decode(
        self,
        text: str,
        voice: str,
        speed: float,
        ref_audio: str | None = None,
        temperature: float = 0.8,
    ) -> np.ndarray: ...

    def decode_stream(
        self,
        text: str,
        voice: str,
        speed: float,
        ref_audio: str | None = None,
        temperature: float = 0.8,
    ) -> Iterator[np.ndarray]: ...

    def decode_batch(
        self,
        texts: list[str],
        voice: str,
        speed: float,
        ref_audio: str | None = None,
        temperature: float = 0.8,
    ) -> list[np.ndarray]:
        """Many texts in one batched call; the micro-batcher's GPU path."""
        ...
