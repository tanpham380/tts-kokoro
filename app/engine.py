"""The synthesis engine (EngineCore): the single owner of the decode path.

Pipeline: Unicode NFC → split into sentences → group → count runes → decode →
concatenate. All Vietnamese/English normalization and phonemization are
delegated to ``sea-g2p`` inside the VieNeu backend (no hardcoded regex/TSV
frontend). The decoder's 48 kHz samples reach clients by plain concatenation
(opt-in seam smoothing lives in :mod:`app.audio`, recorded in
``docs/rules/native-output.md``).

Chunk grouping is the performance lever: the first sentence decodes alone so
first-audio latency stays at one decoder launch, later sentences accumulate
until adding the next would exceed the adaptive chunk target, and a group
over the rune limit splits recursively at clause breaks. The target is owned
by :class:`~app.adaptive.AdaptiveController`: it shrinks under queue pressure
or a slow TTFA and grows when the server is idle, so no manual knob moves
it. The rune limit stays contention-aware: one job alone gets the full 510
runes, under contention a group only gets a fair share of them. The viNeu
backend decodes each group with one ``infer`` (the SDK auto-batches its
internal chunks) or ``infer_stream`` for streaming jobs.

Backpressure: one admission cap over running plus waiting requests
(``MAX_QUEUE``), bounded train queue, bounded LRU cache. Over cap
the engine sheds with ``503`` + ``Retry-After`` instead of slowing down.

Nothing here imports torch or the vieneu SDK at module level: tests inject a
fake :class:`~app.protocols.Decoder` and phonemizer and run on a bare laptop.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import unicodedata
from collections import OrderedDict, deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .adaptive import AdaptiveController
from .audio import concat, crossfade_seam
from .backends.vieneu import (
    SAMPLE_RATE,
    VieNeuDecoder,
    VieNeuPhonemizer,
    fit_text,
    split_sentences,
)
from .cache import AudioCache, CacheKey
from .config import (
    DEFAULT_TEMPERATURE,
    SPEED_MAX,
    SPEED_MIN,
    RuntimeConfig,
    Settings,
)
from .microbatch import MicroBatcher
from .protocols import Decoder, Phonemizer
from .schemas import APIError
from .voices import VoiceEntry, VoiceError, VoiceRegistry

logger = logging.getLogger("vieneu_server.engine")

#: Longest rune sequence one decoder launch accepts. A group longer than this
#: splits recursively at clause breaks rather than being rejected.
MAX_PHONEMES = 510


class EngineError(RuntimeError):
    """Raised when the model or a voice cannot be prepared."""


def _default_decoder_factory(settings: Settings, entry: VoiceEntry | None) -> Decoder:
    """Build the real decoder for the base model or one trained-voice dir."""
    repo = (
        entry.model_dir
        if entry is not None and entry.model_dir
        else settings.model_path
    )
    return VieNeuDecoder(
        repo,
        precision=settings.precision,
        device=settings.device,
        watermark=settings.watermark,
    )


def _detect_device(requested: str | None) -> str:
    """Resolve the ``device`` setting, falling back as far as ``cpu``."""
    try:
        import torch
    except Exception:  # pragma: no cover - torch is in any real GPU image
        return requested or "cpu"

    if requested and requested.lower() not in ("auto", ""):
        if requested.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("device=%s requested but CUDA is unavailable", requested)
            return "cpu"
        return requested

    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class _Counters:
    requests: int = 0
    succeeded: int = 0
    failed: int = 0
    audio_seconds: float = 0.0
    synth_seconds: float = 0.0
    dropped_words: int = 0
    babble_retries: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


@dataclass
class _Waiter:
    """One job waiting for a decode slot in the two-tier gate.

    ``priority`` 0 is interactive (WS/SSE streaming), 1 is bulk (offline
    HTTP). ``born`` is the enqueue time the aging rule reads.
    """

    priority: int
    seq: int
    born: float


class _CircuitBreaker:
    """Shed requests after consecutive decode failures; probe after cooldown.

    Closed: requests pass. After ``failures`` consecutive decoder errors the
    breaker opens and every request is shed with 503 + ``Retry-After`` until
    ``cooldown`` seconds pass. Then one half-open probe is allowed: success
    closes the breaker, failure re-opens it for another cooldown.
    """

    def __init__(self, failures: int, cooldown: float) -> None:
        self._failures = max(1, failures)
        self._cooldown = cooldown
        self._lock = threading.Lock()
        self._consecutive = 0
        self._opened_at: float | None = None
        self._half_open = False

    def allow(self) -> bool:
        with self._lock:
            if self._opened_at is None:
                return True
            if time.monotonic() - self._opened_at < self._cooldown:
                return False
            self._half_open = True
            return True

    def record_success(self) -> None:
        with self._lock:
            self._consecutive = 0
            self._opened_at = None
            self._half_open = False

    def record_failure(self) -> None:
        with self._lock:
            self._consecutive += 1
            if self._consecutive >= self._failures:
                self._opened_at = time.monotonic()

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._opened_at is not None and not self._half_open


class TrainedDecoderPool:
    """VRAM-bounded LRU pool of trained-voice decoders.

    Each trained voice is a full merged model (~1.1 GB VRAM), so the pool
    keeps at most ``max_decoders`` alive. Eviction calls ``decoder.close()``
    (the SDK's path: close the stream scheduler, then drop the engine) and,
    on CUDA, ``torch.cuda.empty_cache()`` under ``CAPTURE_LOCK.exclusive()``
    so a concurrent graph capture is not corrupted. A decoder a request is
    using is pinned by a refcount and never evicted mid-request; when every
    entry is pinned the pool grows past the cap until one is released.

    ``max_decoders`` is set at startup from ``TRAINED_POOL_MAX``: lowering
    the env value and restarting evicts on the next get; raising it only
    affects future builds.
    """

    def __init__(
        self,
        max_decoders: int,
        factory: Any,
        is_cuda: Any,
    ) -> None:
        self.max_decoders = max(1, max_decoders)
        self._factory = factory
        self._is_cuda = is_cuda
        #: voice_id -> (decoder, refcount); ordered oldest first.
        self._pool: OrderedDict[str, tuple[Decoder, int]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, voice_id: str, settings: Settings, entry: VoiceEntry) -> Decoder:
        """The decoder for ``voice_id``, built and pinned on a miss."""
        with self._lock:
            hit = self._pool.get(voice_id)
            if hit is not None:
                decoder, refs = hit
                self._pool[voice_id] = (decoder, refs + 1)
                self._pool.move_to_end(voice_id)
                return decoder
            decoder = self._factory(settings, entry)
            self._pool[voice_id] = (decoder, 1)
            self._evict_locked()
            return decoder

    def release(self, voice_id: str) -> None:
        """Unpin one use of ``voice_id``; an evictable decoder drops to 0."""
        with self._lock:
            hit = self._pool.get(voice_id)
            if hit is None:
                return
            decoder, refs = hit
            self._pool[voice_id] = (decoder, max(0, refs - 1))

    def __len__(self) -> int:
        with self._lock:
            return len(self._pool)

    def _evict_locked(self) -> None:
        while len(self._pool) > self.max_decoders:
            for voice_id, (decoder, refs) in self._pool.items():
                if refs == 0:
                    del self._pool[voice_id]
                    self._close(decoder)
                    break
            else:
                return  # everything pinned; keep the extra until released

    def _close(self, decoder: Decoder) -> None:
        decoder.close()
        if not self._is_cuda():
            return
        try:
            import torch
            from vieneu._v3_turbo_engine.capture_lock import CAPTURE_LOCK

            with CAPTURE_LOCK.exclusive():
                torch.cuda.empty_cache()
        except Exception:  # pragma: no cover - CPU or SDK internals missing
            logger.debug("cuda cache purge after evict failed", exc_info=True)


class TTSEngine:
    """Owns the decoder, the voice registry, the cache and the concurrency gate."""

    def __init__(
        self,
        settings: Settings,
        registry: VoiceRegistry | None = None,
        runtime: RuntimeConfig | None = None,
        phonemizer: Phonemizer | None = None,
        decoder_factory: Any | None = None,
        store: Any | None = None,
    ) -> None:
        self.settings = settings
        self.runtime = runtime or RuntimeConfig.from_settings(settings)
        self.registry = registry or VoiceRegistry(
            Path(settings.registry_path), store=store
        )
        self.phonemizer: Phonemizer = phonemizer or VieNeuPhonemizer()
        self.sample_rate = SAMPLE_RATE
        #: A voice name, not a decoder: resolution happens per request.
        self.default_voice = self.runtime.default_voice

        self._decoder_factory = decoder_factory or _default_decoder_factory
        self._decoder: Decoder | None = None
        #: The adaptive chunk-target controller: owns the grouping budget and
        #: moves it with observed load. Nothing else writes ``target``.
        self._adaptive = AdaptiveController(settings.chunk_target_phonemes)
        self._trained_pool = TrainedDecoderPool(
            self.runtime.trained_pool_max,
            self._decoder_factory,
            lambda: (self._device or "").startswith("cuda"),
        )
        self._device: str | None = None
        self._load_lock = threading.Lock()
        self._is_loading = False
        self._loaded_at: float | None = None
        self._load_seconds: float | None = None
        self._load_error: str | None = None
        self._warmup_seconds: float | None = None
        self._warm = False
        self._draining = False
        self._breaker = _CircuitBreaker(
            settings.breaker_failures, settings.breaker_cooldown
        )
        #: 20 ms micro-batch window for offline GPU decodes.
        self._microbatch = MicroBatcher()
        #: Recent time-to-first-audio and queue-wait samples, for the
        #: Prometheus summaries in :meth:`prometheus`.
        self._ttfa: deque[float] = deque(maxlen=256)
        self._queue_wait: deque[float] = deque(maxlen=256)
        #: Last event-loop stall in seconds, recorded by the stall monitor.
        self._loop_stall = 0.0

        # A condition gate, not a semaphore: the inflight cap and the decode
        # concurrency are startup-configured and read per request, and a
        # semaphore cannot be resized.
        # One cap guards the gate: active + queued over max_queue sheds with
        # 503; under it a request waits in the queue for a slot.
        self._gate = threading.Condition(threading.Lock())
        self._active = 0
        self._queued = 0
        self._waiters: list[_Waiter] = []
        self._waiter_seq = 0
        self._interactive_grants = 0
        self._counters = _Counters()
        self._cache = AudioCache(
            max_entries=settings.cache_max_entries,
            max_bytes=settings.cache_max_bytes,
        )

    # -- state ---------------------------------------------------------------

    @property
    def device(self) -> str | None:
        return self._device

    @property
    def is_loaded(self) -> bool:
        return self._decoder is not None

    @property
    def is_loading(self) -> bool:
        return self._is_loading

    @property
    def is_ready(self) -> bool:
        """Loaded, no load error, and warm: /ready stays 503 until then."""
        return self.is_loaded and self._load_error is None and self.is_warm

    @property
    def is_warm(self) -> bool:
        """True once the warmup sentence has run (or warmup is disabled)."""
        return self._warm or not self.settings.warmup

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def is_draining(self) -> bool:
        """True once shutdown has started; new requests should be refused."""
        return self._draining

    def record_loop_stall(self, seconds: float) -> None:
        """The stall monitor reports each event-loop stall here."""
        self._loop_stall = seconds

    def adaptive_snapshot(self) -> dict[str, Any]:
        """The live adaptive state, for config announcements and metrics."""
        return self._adaptive.snapshot()

    def begin_shutdown(self) -> None:
        """Stop accepting new work. In-flight requests are left to finish."""
        self._draining = True

    # -- loading -------------------------------------------------------------

    def load(self) -> None:
        """Download the weights (first run only) and build the base decoder.

        Idempotent and safe to call from the startup hook and a request handler
        at the same time: a second caller waits for the first to finish instead
        of building a second model. Presets are merged into the registry from
        ``list_preset_voices()`` once the SDK instance exists.
        """
        if self.is_loaded:
            return
        with self._load_lock:
            if self.is_loaded:
                return
            self._is_loading = True
            started = time.perf_counter()
            try:
                # The SDK reads VIENEU_COMPILE itself (Linux only); the
                # auto-tuned TORCH_COMPILE setting flips it on for CUDA boxes.
                if self.settings.torch_compile:
                    os.environ["VIENEU_COMPILE"] = "1"
                self._device = _detect_device(self.settings.device)
                logger.info(
                    "loading VieNeu-TTS v3 Turbo from %s on %s",
                    self.settings.model_path,
                    self._device,
                )
                self._decoder = self._decoder_factory(self.settings, None)
                self._merge_presets()
            except Exception as exc:
                self._load_error = f"{type(exc).__name__}: {exc}"
                logger.exception("failed to load the VieNeu-TTS model")
                raise EngineError(self._load_error) from exc
            else:
                self._load_error = None
                self._loaded_at = time.time()
                if self.settings.warmup:
                    self._warmup()
            finally:
                self._is_loading = False
                self._load_seconds = round(time.perf_counter() - started, 3)
                budget = self.settings.cold_start_budget
                if budget and self._load_seconds > budget:
                    logger.warning(
                        "cold start took %.1fs, over the %.0fs budget",
                        self._load_seconds,
                        budget,
                        extra={
                            "state": "cold_start",
                            "latency_ms": round(self._load_seconds * 1000, 1),
                        },
                    )

    def load_in_background(self) -> threading.Thread:
        """Kick off :meth:`load` on a daemon thread and return it.

        Not used at startup anymore: the lifespan loads synchronously before
        the port opens. Kept for callers that want a non-blocking load.
        """
        thread = threading.Thread(
            target=self._load_quietly, name="vieneu-load", daemon=True
        )
        thread.start()
        return thread

    def _load_quietly(self) -> None:
        # Already recorded in _load_error; reported by /health and /ready.
        import contextlib

        with contextlib.suppress(EngineError):
            self.load()

    def _merge_presets(self) -> None:
        """Merge ``list_preset_voices()`` into the registry (data, not code)."""
        sdk = getattr(self._decoder, "_sdk", None)
        if sdk is None:
            return
        try:
            presets = sdk.list_preset_voices()
        except Exception:  # pragma: no cover - a broken SDK must not block serving
            logger.debug("preset voice list unavailable", exc_info=True)
            return
        from .voices import preset_entries

        self.registry.merge_presets(preset_entries(presets))

    def _warmup(self) -> None:
        """Warm the decode path before ``/ready`` returns 200.

        First choice is the batch engine's ``warm_fused()``: it captures the
        fused CUDA graphs up front, so the first real request pays no capture
        cost. On CPU/ONNX (or if the call fails) fall back to decoding one
        short sentence. A failure here is not fatal: the model loaded, so
        requests still work even if warmup did not.
        """
        warm_started = time.perf_counter()
        try:
            sdk = getattr(self._base_decoder(), "_sdk", None)
            get_engine = getattr(sdk, "_get_batch_engine", None)
            if get_engine is not None:
                get_engine().warm_fused()
            else:
                raise RuntimeError("no batch engine to warm")
        except Exception:  # pragma: no cover - depends on the local accelerator
            logger.debug(
                "warm_fused unavailable, falling back to a decode warmup", exc_info=True
            )
            try:
                next(
                    iter(
                        self._chunks_for(
                            self._base_decoder(),
                            self.default_voice,
                            "Xin chào.",
                            1.0,
                            None,
                            False,
                        )
                    )
                )
            except Exception:  # pragma: no cover - depends on the local accelerator
                logger.debug("warmup failed", exc_info=True)
        finally:
            # Even a failed warmup counts as warm: the model loaded, requests
            # work, and /ready must not stay 503 forever over a kernel warmup.
            self._warm = True
            self._warmup_seconds = round(time.perf_counter() - warm_started, 3)

    def _require_loaded(self) -> None:
        if self._draining:
            raise APIError(
                "the server is shutting down and is not accepting new requests",
                status_code=503,
                code="server_shutting_down",
                retry_after=5.0,
            )
        if self.is_loaded:
            return
        if self._load_error:
            raise APIError(
                f"the model failed to load: {self._load_error}",
                status_code=503,
                code="model_unavailable",
            )
        if not self.settings.preload:
            # PRELOAD=false: nothing will ever load the model, so this is not
            # a transient "still loading" state.
            raise APIError(
                "the model is not loaded (PRELOAD=false); start with "
                "PRELOAD=true to serve synthesis",
                status_code=503,
                code="model_unavailable",
            )
        raise APIError(
            "the model is still loading; retry shortly",
            status_code=503,
            code="model_loading",
            retry_after=2.0,
        )

    # -- voice resolution ----------------------------------------------------

    def _resolve(self, voice: str | None) -> VoiceEntry:
        try:
            return self.registry.resolve(voice, self.runtime.default_voice)
        except VoiceError as exc:
            raise APIError(
                str(exc), status_code=400, code="invalid_voice", param="voice"
            ) from exc

    def resolve_voice(self, voice: str | None) -> VoiceEntry:
        """Public resolution for the API layer: cache keys and device checks.

        The engine resolves again inside :meth:`stream`; passing the resolved
        id back keeps both resolutions on the same entry.
        """
        return self._resolve(voice)

    def _check_device(self, entry: VoiceEntry) -> None:
        """A trained voice needs the merged model's GPU; refuse it on CPU."""
        if entry.device == "gpu" and not (self._device or "").startswith("cuda"):
            raise APIError(
                f"voice {entry.id!r} requires a GPU and this deployment runs on "
                f"{self._device or 'cpu'}",
                status_code=503,
                code="voice_requires_gpu",
                retry_after=5.0,
            )

    def _base_decoder(self) -> Decoder:
        assert self._decoder is not None
        return self._decoder

    def _decoder_for(self, entry: VoiceEntry) -> Decoder:
        """The base decoder for presets and clones; the LRU pool for trained."""
        if entry.model_dir is None:
            return self._base_decoder()
        return self._trained_pool.get(entry.id, self.settings, entry)

    def _release_decoder(self, entry: VoiceEntry) -> None:
        """Unpin a trained decoder once the request that built it is done."""
        if entry.model_dir is not None:
            self._trained_pool.release(entry.id)

    # -- synthesis -----------------------------------------------------------

    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float | None = None,
        reference_audio: str | None = None,
        temperature: float | None = None,
        priority: int = 1,
    ) -> np.ndarray:
        """Synthesize ``text`` into one float32 mono array at 48 kHz."""
        chunks = list(
            self.stream(
                text,
                voice=voice,
                speed=speed,
                reference_audio=reference_audio,
                temperature=temperature,
                priority=priority,
                streaming=False,
            )
        )
        if self.settings.seam_smooth_ms > 0:
            # Opt-in seam blend: the native contract keeps 0 ms byte-exact.
            fade = round(self.settings.seam_smooth_ms / 1000.0 * self.sample_rate)
            joined = chunks[0]
            for chunk in chunks[1:]:
                joined = crossfade_seam(joined, chunk, fade)
            return joined
        return concat(chunks)

    def stream(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float | None = None,
        reference_audio: str | None = None,
        temperature: float | None = None,
        priority: int = 1,
        streaming: bool = False,
    ) -> Iterator[np.ndarray]:
        """Yield the model's audio chunk by chunk, joined as they come.

        Chunks are the model's native output: no crossfade, no gain, no peak
        normalization. Sentences are grouped before decoding, so a join happens
        per group, not per sentence. ``streaming=True`` decodes each group with
        the SDK's frame-level ``infer_stream`` instead of one ``infer``.
        """
        self._require_loaded()
        entry = self._resolve(voice)
        self._check_device(entry)
        decoder = self._decoder_for(entry)

        pace = float(speed if speed is not None else self.settings.speed)
        pace = min(max(pace, SPEED_MIN), SPEED_MAX)
        temp = float(temperature if temperature is not None else DEFAULT_TEMPERATURE)

        queued = self._acquire(priority)
        started = time.perf_counter()
        produced = 0
        failed = True
        # A deadline rather than a per-chunk timeout: the limit is on the whole
        # request, and checking between chunks is enough because one chunk is
        # one decoder launch.
        timeout = self.settings.synthesis_timeout
        deadline = started + timeout if timeout and timeout > 0 else None
        first_chunk = True
        ttfa = 0.0
        try:
            for chunk in self._chunks_for(
                decoder,
                entry.id,
                text,
                pace,
                reference_audio,
                streaming,
                temp,
            ):
                if first_chunk:
                    ttfa = time.perf_counter() - started
                    self._ttfa.append(ttfa)
                    first_chunk = False
                if deadline is not None and time.perf_counter() > deadline:
                    raise APIError(
                        f"synthesis exceeded the {timeout:.0f}s limit",
                        status_code=503,
                        code="synthesis_timeout",
                        retry_after=self._retry_hint(),
                    )
                # Speed is applied by the decoder as a time-domain resample
                # (speed != 1.0) or not at all (speed == 1.0, native bytes);
                # the engine never touches the samples here.
                produced += chunk.size
                yield chunk
            failed = False
        finally:
            elapsed = time.perf_counter() - started
            self._release(produced, elapsed, failed=failed)
            self._release_decoder(entry)
            if not failed and ttfa > 0:
                # Feed the adaptive controller: this request's TTFA, decode
                # time, audio duration and the queue depth it waited behind.
                self._adaptive.observe(
                    ttfa, elapsed, produced / float(self.sample_rate), queued
                )

    def _chunks_for(
        self,
        decoder: Decoder,
        voice: str,
        text: str,
        speed: float,
        reference_audio: str | None,
        streaming: bool,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> Iterator[np.ndarray]:
        """Unicode-normalize, split, group and decode one request's text."""
        # Leave Vietnamese/English normalization and phonemization to sea-g2p
        # inside the VieNeu SDK so no regex double-normalization happens.
        clean_text = unicodedata.normalize("NFC", text).strip()

        # The adaptive controller owns the grouping budget; it shrinks under
        # queue pressure or a slow TTFA and grows when the server is idle.
        target = self._adaptive.target
        active, queued = self._gate_counts()
        # Contention-aware long-chunk cap: one job alone may use the whole 510
        # runes; under contention a group only gets a fair share of it, so a
        # long chunk cannot hold the slot for its whole decode. This is the
        # fair-share floor, not the adaptive target.
        inflight = active + queued
        limit = MAX_PHONEMES if inflight <= 1 else max(100, MAX_PHONEMES // inflight)
        pending: list[str] = []
        pending_runes = 0
        first = True
        for sentence in split_sentences(clean_text):
            _, count = self.phonemizer.phonemize(sentence)
            if first:
                # The first sentence decodes alone: first-audio latency stays
                # at one decoder launch.
                yield from self._decode_group(
                    decoder,
                    voice,
                    [sentence],
                    speed,
                    reference_audio,
                    streaming,
                    limit,
                    temperature,
                )
                first = False
                continue
            if pending and pending_runes + count > target:
                yield from self._decode_group(
                    decoder,
                    voice,
                    pending,
                    speed,
                    reference_audio,
                    streaming,
                    limit,
                    temperature,
                )
                pending, pending_runes = [], 0
            pending.append(sentence)
            pending_runes += count
        if pending:
            yield from self._decode_group(
                decoder,
                voice,
                pending,
                speed,
                reference_audio,
                streaming,
                limit,
                temperature,
            )

    def _decode_group(
        self,
        decoder: Decoder,
        voice: str,
        texts: list[str],
        speed: float,
        reference_audio: str | None,
        streaming: bool,
        limit: int = MAX_PHONEMES,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> Iterator[np.ndarray]:
        """Fit one grouped chunk under the rune limit and decode it.

        Every decoder launch goes through the circuit breaker and the retry
        wrapper: transient failures are retried up to ``decode_retries``
        times, and after ``breaker_failures`` consecutive failures the
        breaker opens and sheds with 503 + ``Retry-After``. A decoder error
        that survives the retries surfaces as a 500 ``APIError`` so every
        failure leaves through the same OpenAI error envelope.
        """
        piece = " ".join(texts)
        for part in fit_text(piece, self.phonemizer, limit):
            if not part.strip():
                continue
            if not self._breaker.allow():
                raise APIError(
                    "the decoder circuit is open after repeated failures; "
                    "retry shortly",
                    status_code=503,
                    code="circuit_open",
                    retry_after=self.settings.breaker_cooldown,
                )
            try:
                if streaming:
                    yield from self._decode_stream_one(
                        decoder, part, voice, speed, reference_audio, temperature
                    )
                else:
                    yield self._decode_one(
                        decoder, part, voice, speed, reference_audio, temperature
                    )
                self._breaker.record_success()
            except Exception as exc:
                self._breaker.record_failure()
                raise APIError(
                    f"decode failed: {exc}", status_code=500, code="internal"
                ) from exc

    def _decode_one(
        self,
        decoder: Decoder,
        part: str,
        voice: str,
        speed: float,
        reference_audio: str | None,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> np.ndarray:
        """One batched decode, retried on transient failure.

        On the GPU offline path the decode goes through the 20 ms
        micro-batcher: concurrent requests of the same voice, speed and
        similar length share one ``decode_batch`` call. CPU/ONNX decodes
        directly.
        """
        audio = self._decode_once(
            decoder, part, voice, speed, reference_audio, temperature
        )
        if self.settings.babble_guard and self._babble_fires(part, audio, speed):
            # The AR backbone sometimes runs away or truncates to silence on
            # tricky text. Retry once at a lower, more deterministic
            # temperature and keep the better of the two attempts.
            lowered = max(0.4, temperature - 0.25)
            retry = self._decode_once(
                decoder, part, voice, speed, reference_audio, lowered
            )
            with self._counters.lock:
                self._counters.babble_retries += 1
            logger.warning(
                "babble guard fired on %r: retrying at temperature %.2f",
                part[:40],
                lowered,
            )
            if not self._babble_fires(part, retry, speed):
                audio = retry
        return audio

    def _decode_once(
        self,
        decoder: Decoder,
        part: str,
        voice: str,
        speed: float,
        reference_audio: str | None,
        temperature: float,
    ) -> np.ndarray:
        """One decode attempt with the transient-failure retry loop."""
        if self.settings.microbatch and (self._device or "").startswith("cuda"):
            return self._microbatch.submit(
                decoder, part, voice, speed, reference_audio, temperature
            )
        attempts = 1 + max(0, self.settings.decode_retries)
        for attempt in range(attempts):
            try:
                return decoder.decode(part, voice, speed, reference_audio, temperature)
            except Exception:
                if attempt + 1 >= attempts:
                    raise
                logger.warning(
                    "decode failed, retrying (%d/%d)",
                    attempt + 1,
                    attempts,
                    exc_info=True,
                )
        raise AssertionError("unreachable")

    def _babble_fires(self, text: str, audio: np.ndarray, speed: float) -> bool:
        """True when the decoded audio is runaway, truncated or near-silent.

        Vietnamese runs ~3-5 syllables per second; the bounds are wide on
        purpose so only real anomalies trip the guard.
        """
        words = len(text.split())
        if words < 2 or audio.size == 0:
            return False
        duration = audio.size / float(self.sample_rate)
        min_dur = max(0.18, words * 0.06) / speed
        max_dur = max(3.5, words * 0.95) / speed
        rms = float(np.sqrt(np.mean(audio * audio)))
        return duration > max_dur or duration < min_dur or rms < 1e-4

    def _decode_stream_one(
        self,
        decoder: Decoder,
        part: str,
        voice: str,
        speed: float,
        reference_audio: str | None,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> Iterator[np.ndarray]:
        """One streamed decode, retried on a transient failure of its first chunk.

        The SDK iterator is closed when this generator is abandoned (barge-in
        cancel, HTTP disconnect): the SDK's ``_stream_chunks_gpu`` finally
        block then closes the stream handle, freeing the scheduler slot
        within one frame.
        """
        attempts = 1 + max(0, self.settings.decode_retries)
        for attempt in range(attempts):
            iterator = decoder.decode_stream(
                part, voice, speed, reference_audio, temperature
            )
            try:
                first = next(iterator)
            except StopIteration:
                return
            except Exception:
                if attempt + 1 >= attempts:
                    raise
                logger.warning(
                    "stream decode failed, retrying (%d/%d)",
                    attempt + 1,
                    attempts,
                    exc_info=True,
                )
                continue
            try:
                yield first
                yield from iterator
                # The stream completed: never fall through to another attempt,
                # or the same audio would be decoded and yielded again.
                return
            finally:
                close = getattr(iterator, "close", None)
                if close is not None:
                    close()

    # -- cache ---------------------------------------------------------------

    def cache_get(self, key: CacheKey) -> bytes | None:
        """Return cached encoded audio, or ``None``."""
        return self._cache.get(key)

    def cache_put(self, key: CacheKey, value: bytes) -> None:
        """Store encoded audio for reuse."""
        self._cache.put(key, value)

    def cache_clear(self) -> None:
        self._cache.clear()

    # -- scheduler gate ------------------------------------------------------

    def _acquire(self, priority: int = 1) -> int:
        """Take a decode slot; return the queue depth this job waited behind.

        Two tiers: interactive (0, WS/SSE streaming) waiters jump ahead of
        bulk (1, offline HTTP) waiters. A bulk waiter older than
        ``bulk_aging_seconds``, or any bulk waiter after four consecutive
        interactive grants, is promoted to tier 0 so bulk traffic can never
        starve. The single ``MAX_QUEUE`` admission cap and the 503 shedding
        are unchanged. The returned depth is the waiters that existed before
        this job enqueued: 0 when a slot was free, which is what lets the
        adaptive controller grow on idle traffic.
        """
        hint = self._retry_hint()
        cap = self.runtime.max_queue
        concurrency = self.settings.max_concurrency
        wait_started = time.perf_counter()
        with self._gate:
            if cap and self._active + self._queued >= cap:
                raise APIError(
                    f"the server is busy: {self._active + self._queued} requests "
                    f"are already in flight (limit {cap})",
                    status_code=503,
                    code="server_busy",
                    retry_after=hint,
                )
            queued_before = len(self._waiters)
            if self._active < concurrency and not self._waiters:
                self._active += 1
                return queued_before
            waiter = _Waiter(priority, self._waiter_seq, wait_started)
            self._waiter_seq += 1
            self._waiters.append(waiter)
            # Keep the queue ordered by (tier, arrival): interactive waiters
            # head the list ahead of bulk waiters that arrived earlier.
            self._waiters.sort(key=lambda w: (w.priority, w.seq))
            self._queued += 1
            try:
                while True:
                    self._promote_aged()
                    if (
                        self._active < concurrency
                        and self._waiters
                        and self._waiters[0] is waiter
                    ):
                        self._waiters.pop(0)
                        self._active += 1
                        self._queued -= 1
                        self._queue_wait.append(time.perf_counter() - wait_started)
                        if waiter.priority == 0:
                            self._interactive_grants += 1
                        else:
                            self._interactive_grants = 0
                        break
                    self._gate.wait(0.05)
            except BaseException:
                self._queued -= 1
                if waiter in self._waiters:
                    self._waiters.remove(waiter)
                raise
            return queued_before

    def _promote_aged(self) -> None:
        """Promote starved bulk waiters to tier 0 (caller holds the gate)."""
        aging = self.settings.bulk_aging_seconds
        now = time.monotonic()
        promoted = False
        for waiter in self._waiters:
            if waiter.priority == 1 and (
                now - waiter.born > aging or self._interactive_grants >= 4
            ):
                waiter.priority = 0
                promoted = True
        if promoted:
            self._waiters.sort(key=lambda w: (w.priority, w.seq))

    def _gate_counts(self) -> tuple[int, int]:
        """(running jobs, waiting jobs) right now, read under the gate lock."""
        with self._gate:
            return self._active, self._queued

    def _release(self, samples: int, seconds: float, *, failed: bool) -> None:
        with self._gate:
            self._active -= 1
            # notify_all: the two-tier gate re-picks the head waiter, which
            # may be a different one than the last waker.
            self._gate.notify_all()
        counters = self._counters
        with counters.lock:
            counters.requests += 1
            counters.synth_seconds += seconds
            counters.audio_seconds += samples / float(self.sample_rate)
            if failed:
                counters.failed += 1
            else:
                counters.succeeded += 1

    def _retry_hint(self) -> float:
        """Seconds a client should wait before retrying a 503.

        Derived from the observed decode time per request, clamped to 1..60 s
        so a pathological value cannot ask a client to sleep for hours.
        """
        counters = self._counters
        with counters.lock:
            synth = counters.synth_seconds
            requests = counters.requests
        if synth <= 0 or requests <= 0:
            return 1.0
        average = synth / requests
        return float(min(60.0, max(1.0, average)))

    # -- introspection -------------------------------------------------------

    def _speaker_cache_stats(self) -> dict[str, int]:
        speakers = getattr(self._decoder, "speakers", None)
        if speakers is None:
            return {"entries": 0, "hits": 0, "misses": 0, "evictions": 0}
        return speakers.stats()

    def info(self) -> dict[str, Any]:
        return {
            "engine": "vieneu-v3-turbo",
            "model": self.settings.served_model_name,
            "model_path": self.runtime.model_path,
            "precision": self.runtime.precision,
            "loaded": self.is_loaded,
            "loading": self._is_loading,
            "ready": self.is_ready,
            "device": self._device,
            "profile": self.settings.profile,
            "sample_rate": self.sample_rate,
            "default_voice": self.runtime.default_voice,
            "voices_loaded": len(self._trained_pool),
            "voices_available": len(self.registry.entries()),
            "max_text_chars": self.settings.max_text_chars,
            "max_concurrency": self.settings.max_concurrency,
            "max_queue": self.runtime.max_queue,
            "adaptive": self._adaptive.snapshot(),
            "speaker_cache": self._speaker_cache_stats(),
            "babble_retries": self._counters.babble_retries,
            "load_error": self._load_error,
            "load_seconds": self._load_seconds,
            "warmup_seconds": self._warmup_seconds,
            "warm": self.is_warm,
            "loaded_at": self._loaded_at,
        }

    def metrics(self) -> dict[str, Any]:
        counters = self._counters
        with counters.lock:
            audio, synth = counters.audio_seconds, counters.synth_seconds
            snapshot = {
                "requests_total": counters.requests,
                "requests_success": counters.succeeded,
                "requests_failed": counters.failed,
            }
        # Synthesis speed relative to playback: below 1.0 is faster than real
        # time, above 1.0 means a client would underrun.
        rtf = (synth / audio) if audio else None
        cache = self._cache.stats()
        dropped = getattr(self.phonemizer, "dropped_words", 0)
        return {
            **snapshot,
            "dropped_words_total": dropped,
            "audio_seconds_total": round(audio, 3),
            "synth_seconds_total": round(synth, 3),
            "realtime_factor": round(rtf, 4) if rtf is not None else None,
            "rtf": round(rtf, 4) if rtf is not None else None,
            "cache_enabled": self._cache.enabled,
            "cache_hits": cache.hits,
            "cache_misses": cache.misses,
            "cache_evictions": cache.evictions,
            "cache_entries": cache.entries,
            "cache_bytes": cache.bytes,
            "babble_retries_total": self._counters.babble_retries,
            "loaded": self.is_loaded,
            "loading": self._is_loading,
            "warm": self.is_warm,
            "warmup_seconds": self._warmup_seconds,
            "device": self._device,
        }

    def prometheus(self) -> str:
        """Render the counters in Prometheus text exposition format."""
        counters = self._counters
        with counters.lock:
            audio, synth = counters.audio_seconds, counters.synth_seconds
            snapshot = {
                "requests_total": counters.requests,
                "requests_success": counters.succeeded,
                "requests_failed": counters.failed,
            }
        cache = self._cache.stats()
        rtf = (synth / audio) if audio else 0.0
        dropped = getattr(self.phonemizer, "dropped_words", 0)

        lines: list[str] = []

        def _metric(name: str, kind: str, help_text: str, value: float) -> None:
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} {kind}")
            lines.append(f"{name} {value}")

        _metric(
            "vieneu_requests_total",
            "counter",
            "Synthesis requests accepted.",
            snapshot["requests_total"],
        )
        _metric(
            "vieneu_requests_success_total",
            "counter",
            "Synthesis requests that completed.",
            snapshot["requests_success"],
        )
        _metric(
            "vieneu_requests_failed_total",
            "counter",
            "Synthesis requests that raised.",
            snapshot["requests_failed"],
        )
        _metric(
            "vieneu_audio_seconds_total",
            "counter",
            "Audio produced, in seconds.",
            round(audio, 3),
        )
        _metric(
            "vieneu_synth_seconds_total",
            "counter",
            "Time spent decoding, in seconds.",
            round(synth, 3),
        )
        _metric(
            "vieneu_realtime_factor",
            "gauge",
            "Decode seconds per audio second; below 1.0 is faster than real time.",
            round(rtf, 4),
        )
        _metric(
            "vieneu_dropped_words_total",
            "counter",
            "Words that produced no phonemes; must stay 0 on real text.",
            dropped,
        )
        _metric(
            "vieneu_model_loaded",
            "gauge",
            "1 when the model is in memory.",
            1 if self.is_loaded else 0,
        )
        _metric(
            "vieneu_cache_hits_total",
            "counter",
            "Audio cache hits.",
            cache.hits,
        )
        _metric(
            "vieneu_cache_misses_total",
            "counter",
            "Audio cache misses.",
            cache.misses,
        )
        _metric(
            "vieneu_cache_entries",
            "gauge",
            "Entries currently in the audio cache.",
            cache.entries,
        )
        _metric(
            "vieneu_cache_bytes",
            "gauge",
            "Bytes currently held by the audio cache.",
            cache.bytes,
        )
        _metric(
            "vieneu_warmup_seconds",
            "gauge",
            "Seconds the startup warmup sentence took; 0 before warmup runs.",
            self._warmup_seconds or 0.0,
        )
        # TTFA and queue-wait summaries: quantiles over the recent window,
        # plus the raw sum/count so PromQL can recompute mean and rate.
        for name, _help_text, samples in (
            (
                "vieneu_ttfa_seconds",
                "Time from request admission to the first audio chunk.",
                self._ttfa,
            ),
            (
                "vieneu_queue_wait_seconds",
                "Time a request waited for a synthesis slot.",
                self._queue_wait,
            ),
        ):
            values = sorted(samples)
            if values:
                for quantile in (0.5, 0.95, 0.99):
                    index = min(len(values) - 1, int(len(values) * quantile))
                    lines.append(f'{name}{{quantile="{quantile}"}} {values[index]:.6f}')
                lines.append(f"{name}_sum {sum(values):.6f}")
                lines.append(f"{name}_count {len(values)}")
        lines.append(f"vieneu_loop_stall_seconds {self._loop_stall:.6f}")
        adaptive = self._adaptive.snapshot()
        lines.append(f"vieneu_chunk_target_runes {adaptive['chunk_target']}")
        lines.append(f"vieneu_ttfa_ewma_seconds {adaptive['ttfa_ewma']}")
        return "\n".join(lines) + "\n"
