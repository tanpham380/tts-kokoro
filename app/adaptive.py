"""Adaptive chunk-target controller: parameters tune themselves from load.

The engine groups sentences into rune-budgeted chunks. The budget used to be
a manual knob (``PATCH /v1/config``) with two hardcoded reactions: a flat
contention cap and a "queue deeper than 16 shrinks to 100" rule. This module
replaces both with one controller that observes real load and moves the
target itself, the way vllm-omni's ``AdaptiveChunkController`` sizes chunks
from buffer-depth feedback and vLLM's adaptive threshold keeps a fair-share
floor.

Rules, evaluated after every finished request:

* **Shrink** toward ``CHUNK_MIN`` when the queue is deep (``queued >= 8``) or
  the smoothed time-to-first-audio is over budget (``ttfa_ewma > 0.30 s``):
  smaller chunks let more jobs interleave and waits stay short.
* **Grow** toward ``CHUNK_MAX`` when the server is idle (``queued == 0``),
  TTFA is well under budget (``ttfa_ewma < 0.15 s``) and decoding keeps up
  with playback (``rtf < 0.9``): bigger chunks amortise the decoder launch.
* **Hold** otherwise. The EWMA plus the multiplicative steps give hysteresis,
  so the target never oscillates around one signal.

The controller is thread-safe: the engine calls :meth:`observe` from request
threads and reads :attr:`target` from every grouping decision.
"""

from __future__ import annotations

import threading

#: Rune bounds for the chunk target. 510 is the decoder's hard chunk limit;
#: 100 is the floor below which grouping stops paying for itself.
CHUNK_MIN = 100
CHUNK_MAX = 510

#: EWMA smoothing factor for the observed signals.
_ALPHA = 0.2

#: Shrink/grow thresholds.
_QUEUED_SHRINK = 8
_TTFA_SHRINK = 0.30
_TTFA_GROW = 0.15
_RTF_GROW = 0.9

#: Multiplicative step per observation.
_SHRINK_FACTOR = 0.75
_GROW_FACTOR = 1.25


class AdaptiveController:
    """Owns the chunk target and adjusts it from observed load.

    ``initial`` is the startup target (env ``CHUNK_TARGET_PHONEMES``,
    clamped into ``[CHUNK_MIN, CHUNK_MAX]``). Every :meth:`observe` call
    feeds one finished request's measurements and may move the target one
    step; :attr:`target` is what the engine groups with.
    """

    def __init__(self, initial: int = 200) -> None:
        self._lock = threading.Lock()
        self.target = max(CHUNK_MIN, min(CHUNK_MAX, int(initial)))
        self.ttfa_ewma = 0.0
        self.decode_ewma = 0.0
        self.rtf_ewma = 0.0
        #: Last decision, for observability: "shrink" | "grow" | "hold".
        self.last_action = "hold"

    def observe(
        self,
        ttfa: float,
        decode_seconds: float,
        audio_seconds: float,
        queued: int,
    ) -> None:
        """Feed one finished request; adjust the target one step at most."""
        with self._lock:
            self.ttfa_ewma = _ewma(self.ttfa_ewma, ttfa)
            self.decode_ewma = _ewma(self.decode_ewma, decode_seconds)
            rtf = decode_seconds / audio_seconds if audio_seconds > 0 else 1.0
            self.rtf_ewma = _ewma(self.rtf_ewma, rtf)
            if queued >= _QUEUED_SHRINK or self.ttfa_ewma > _TTFA_SHRINK:
                self.target = max(CHUNK_MIN, round(self.target * _SHRINK_FACTOR))
                self.last_action = "shrink"
            elif (
                queued == 0
                and self.ttfa_ewma < _TTFA_GROW
                and self.rtf_ewma < _RTF_GROW
            ):
                self.target = min(CHUNK_MAX, round(self.target * _GROW_FACTOR))
                self.last_action = "grow"
            else:
                self.last_action = "hold"

    def snapshot(self) -> dict[str, float | int | str]:
        """The current adaptive state, for ``GET /v1/config`` and metrics."""
        with self._lock:
            return {
                "chunk_target": self.target,
                "chunk_min": CHUNK_MIN,
                "chunk_max": CHUNK_MAX,
                "ttfa_ewma": round(self.ttfa_ewma, 4),
                "decode_ewma": round(self.decode_ewma, 4),
                "rtf_ewma": round(self.rtf_ewma, 4),
                "last_action": self.last_action,
            }


def _ewma(current: float, sample: float) -> float:
    """Exponentially weighted moving average of one observation."""
    if current <= 0.0:
        return sample
    return (1.0 - _ALPHA) * current + _ALPHA * sample
