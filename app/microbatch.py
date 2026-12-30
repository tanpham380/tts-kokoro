"""A 20 ms micro-batch window for offline (non-streaming) GPU decoding.

Many short requests arriving together are decoded in one ``decode_batch``
call instead of one ``decode`` each: the SDK flattens their chunks and runs
them through the batch engine together, so short texts fill the batch.

The window is short on purpose — 20 ms — because TTFA of a single request
must not pay more than one window. Requests of the same voice, speed and
similar length group together (length bucketing keeps batches homogeneous,
the SDK sorts by phoneme length internally anyway).

GPU only: on CPU/ONNX the SDK runs sequentially and batching buys nothing,
so the engine leaves the batcher off there. Tests inject a fake decoder and
turn the batcher on without a GPU.
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import Future
from typing import Any

logger = logging.getLogger("vieneu_server.microbatch")

#: Requests per batch are capped so one huge text cannot stall the window.
MAX_GROUP = 32


def _bucket(length: int) -> int:
    """Round a text length up to a power-of-two bucket (>= 64 chars)."""
    bucket = 64
    while bucket < length:
        bucket *= 2
    return bucket


class MicroBatcher:
    """Collects offline decodes for ``window`` seconds, then batch-decodes.

    ``submit`` blocks the caller until its group is decoded; the drain runs
    on a daemon timer thread, so the asyncio loop never waits on it.
    """

    def __init__(self, window_seconds: float = 0.02) -> None:
        self.window = window_seconds
        self._lock = threading.Lock()
        self._pending: list[tuple[Any, str, str, float, str | None, float, Future]] = []
        self._timer: threading.Timer | None = None
        #: Observability: batches actually decoded and requests they held.
        self.batches = 0
        self.requests = 0

    def submit(
        self,
        decoder: Any,
        text: str,
        voice: str,
        speed: float,
        ref_audio: str | None,
        temperature: float = 0.8,
    ) -> Any:
        """Queue one offline decode; block until its batch result arrives."""
        future: Future = Future()
        with self._lock:
            self._pending.append(
                (decoder, text, voice, speed, ref_audio, temperature, future)
            )
            self.requests += 1
            if self._timer is None:
                self._timer = threading.Timer(self.window, self._drain)
                self._timer.daemon = True
                self._timer.start()
        return future.result()

    def _drain(self) -> None:
        with self._lock:
            batch, self._pending = self._pending, []
            self._timer = None
        if not batch:
            return
        groups: dict[tuple, list] = {}
        for item in batch:
            decoder, text, voice, speed, ref_audio, temperature, _future = item
            # Same decoder, voice, reference, speed, temperature and length
            # bucket share one batch: a different speed or temperature must
            # not ride along a 1.0 / 0.8 batch.
            key = (
                id(decoder),
                voice,
                speed,
                ref_audio,
                temperature,
                _bucket(len(text)),
            )
            groups.setdefault(key, []).append(item)
        for items in groups.values():
            decoder = items[0][0]
            voice = items[0][2]
            speed = items[0][3]
            ref_audio = items[0][4]
            temperature = items[0][5]
            # A group over MAX_GROUP is decoded in slices: slicing only the
            # first MAX_GROUP items would leave every later future unresolved
            # and its caller blocked forever.
            for start in range(0, len(items), MAX_GROUP):
                slice_items = items[start : start + MAX_GROUP]
                texts = [item[1] for item in slice_items]
                try:
                    results = decoder.decode_batch(
                        texts, voice, speed, ref_audio, temperature
                    )
                    for item, audio in zip(slice_items, results, strict=False):
                        item[6].set_result(audio)
                except Exception as exc:  # one bad slice must not kill the window
                    logger.warning("micro-batch failed", exc_info=True)
                    for item in slice_items:
                        item[6].set_exception(exc)
            self.batches += 1
