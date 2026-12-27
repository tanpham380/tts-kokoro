"""Runtime configuration.

Everything is driven by environment variables so the same image works as a
GPUStack custom backend (which injects env vars) or as a plain ``docker run``.
Command line flags, when present, win over the environment.

The only model is VieNeu-TTS v3 Turbo: 48 kHz, ``vieneu`` SDK, sea-g2p G2P.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field, fields, replace
from typing import Any

#: Hugging Face repo (or local directory) of the v3 Turbo backbone.
DEFAULT_REPO_ID = "pnnbao-ump/VieNeu-TTS-v3-Turbo"
DEFAULT_SERVED_NAME = "VieNeu-TTS-v3-Turbo"
#: Editors' pick default voice (a preset name from ``list_preset_voices()``).
DEFAULT_VOICE = "Hải Đăng"
#: The v3 Turbo backbone emits 48 kHz float32; nothing else is supported.
SAMPLE_RATE = 48000
#: Sentence chunks are grouped up to this many runes before one decoder
#: launch. Runtime-tunable via ``PATCH /v1/config``.
CHUNK_TARGET_PHONEMES = 200

#: Output formats ``/v1/audio/speech`` accepts. ``pcm`` is headerless signed
#: 16-bit little-endian, which is what OpenAI returns for that value.
RESPONSE_FORMATS = ("mp3", "opus", "aac", "flac", "wav", "pcm")
DEFAULT_RESPONSE_FORMAT = "mp3"

#: Streaming modes. ``sse`` mirrors OpenAI's ``speech.audio.delta`` events;
#: ``audio`` is a plain chunked byte stream, which browsers can play directly.
STREAM_FORMATS = ("sse", "audio")

#: ONNX/CPU backbone precision. ``fp32`` is max quality, ``int8`` is ~3x faster
#: and needs a VNNI-capable CPU. Only the torch-free ONNX path uses this.
PRECISIONS = ("fp32", "int8")


def _get(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _flag(name: str, default: bool) -> bool:
    raw = _get(name)
    if raw is None:
        return default
    return raw.lower() in ("1", "true", "yes", "y", "on")


def _maybe_int(name: str, default: int | None = None) -> int | None:
    raw = _get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _maybe_float(name: str, default: float | None = None) -> float | None:
    raw = _get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _maybe_str(name: str) -> str | None:
    return _get(name)


@dataclass(frozen=True)
class Settings:
    """Immutable server settings."""

    # --- model ---------------------------------------------------------------
    #: A Hugging Face repo id holding the v3 Turbo graphs, or a local directory
    #: laid out the same way. Trained voices point at their own merged dirs.
    model_path: str = DEFAULT_REPO_ID
    served_model_name: str = DEFAULT_SERVED_NAME
    #: ``fp32`` (default, max quality) or ``int8`` (faster, VNNI CPU only).
    precision: str = "fp32"
    #: ``cuda``, ``cuda:1``, ``mps``, ``cpu``, or ``auto`` to let the SDK decide.
    device: str | None = None
    hf_token: str | None = None
    #: Load the model during startup instead of on the first request.
    preload: bool = True
    #: Synthesize a short sentence after loading so the first real request does
    #: not pay for lazy CUDA kernel compilation.
    warmup: bool = True
    #: Cold-start budget in seconds: load + warmup should finish inside it.
    #: Exceeding it logs a warning; /ready stays 503 until the warmup ends.
    cold_start_budget: float = 120.0
    #: Pass ``apply_watermark`` to the SDK. Off by default: the native output
    #: contract is the decoder's raw samples.
    watermark: bool = False

    # --- synthesis -----------------------------------------------------------
    default_voice: str = DEFAULT_VOICE
    #: Default pace. A request's ``speed`` wins over this.
    speed: float = 1.0
    #: Reject longer inputs instead of holding the GPU for minutes.
    max_text_chars: int = 20000

    # --- scheduler -----------------------------------------------------------
    #: Decodes running at once. The v3 Turbo GPU engine batches internally, so
    #: 1 is right for a single GPU; raise it on a multi-GPU box.
    max_concurrency: int = 1
    #: Requests allowed to wait for a slot; a full queue returns HTTP 503
    #: instead of growing latency without bound. 0 disables the cap.
    max_queue: int = 256
    #: Maximum seconds a request can wait in the queue before timing out with 503.
    queue_timeout: float = 60.0
    #: Maximum seconds one synthesis may run before it is abandoned with 503.
    synthesis_timeout: float = 300.0
    #: Transient decode failures retried before the request fails (2 = 3 tries).
    decode_retries: int = 2
    #: Consecutive decode failures that open the circuit breaker.
    breaker_failures: int = 5
    #: Seconds the breaker stays open before a half-open probe.
    breaker_cooldown: float = 30.0
    #: Seconds between stream keepalives on SSE and WebSocket.
    keepalive_seconds: float = 15.0
    #: Event-loop lag above this many seconds is logged as a stall.
    loop_stall_threshold: float = 0.5
    #: 20 ms micro-batch window for offline GPU decodes (GPU path only).
    microbatch: bool = True

    # --- cache ---------------------------------------------------------------
    #: Cache synthesized audio keyed by (text, voice, speed, format, rate).
    #: 0 disables the cache.
    cache_max_entries: int = 256
    #: Maximum bytes the audio cache may hold. 0 disables the cache.
    cache_max_bytes: int = 256 * 1024 * 1024

    # --- voice registry ------------------------------------------------------
    #: The registry data file. Preset voices are merged over it at startup.
    registry_path: str = "data/voices.json"
    #: Where trained-voice payloads (``voices.json`` per job) are written.
    trained_voices_dir: str = "data/voices"

    # --- training ------------------------------------------------------------
    #: Root of per-job training storage: ``<train_data_dir>/<job_id>/``.
    train_data_dir: str = "data/train"
    #: SQLite database holding the voice registry and training jobs.
    db_path: str = "data/vieneu.db"
    #: Waiting jobs allowed; over the cap ``POST /v1/voices/train`` returns 503.
    train_max_queue: int = 2
    #: Training jobs running at once (one LoRA run per GPU).
    train_max_concurrency: int = 1
    #: WER above this fails the job with reason ``wer_gate``.
    train_wer_max: float = 0.30
    #: VRAM-bounded LRU pool of trained-voice decoders (each ~1.1 GB VRAM).
    trained_pool_max: int = 2
    #: The WER script the gate runs: ``python <wer_script> <ref.txt> <wav>...``.
    wer_script: str = "scripts/wer.py"
    #: Per-clip and total upload size limits for the training endpoint.
    train_clip_max_bytes: int = 25 * 1024 * 1024
    train_total_max_bytes: int = 200 * 1024 * 1024

    # --- http ----------------------------------------------------------------
    host: str = "0.0.0.0"
    port: int = 8880
    api_key: str | None = None
    #: GPUStack route name; accepted as a model alias and listed by /v1/models.
    route_name: str | None = None
    cors_origins: tuple[str, ...] = ("*",)
    log_level: str = "info"
    #: Emit one JSON object per log line so Loki/ELK can parse it.
    log_json: bool = False

    @property
    def profile(self) -> str:
        """The hardware profile this configuration looks tuned for."""
        device = (self.device or "auto").lower()
        if device.startswith(("cuda", "rocm")):
            return "cuda"
        if device.startswith(("cpu", "mps")):
            return device.split(":")[0]
        return "auto"

    @classmethod
    def from_env(cls) -> Settings:
        origins = _get("CORS_ORIGINS", "*")
        precision = (_get("VIENEU_PRECISION", "fp32") or "fp32").lower()
        if precision not in PRECISIONS:
            precision = "fp32"
        return cls(
            model_path=_get("VIENEU_REPO") or _get("MODEL_PATH") or DEFAULT_REPO_ID,
            served_model_name=(
                _get("SERVED_MODEL_NAME") or _get("MODEL_NAME") or DEFAULT_SERVED_NAME
            ),
            precision=precision,
            device=_maybe_str("DEVICE"),
            hf_token=_get("HF_TOKEN"),
            preload=_flag("PRELOAD", True),
            warmup=_flag("WARMUP", True),
            cold_start_budget=_maybe_float("COLD_START_BUDGET_SECONDS", 120.0) or 120.0,
            watermark=_flag("VIENEU_WATERMARK", False),
            default_voice=_get("DEFAULT_VOICE", DEFAULT_VOICE),
            speed=_maybe_float("SPEED", 1.0) or 1.0,
            max_text_chars=_maybe_int("MAX_TEXT_CHARS", 20000) or 0,
            max_concurrency=_maybe_int("MAX_CONCURRENCY", 1) or 1,
            max_queue=_maybe_int("MAX_QUEUE", 256) or 0,
            queue_timeout=_maybe_float("QUEUE_TIMEOUT", 60.0) or 60.0,
            synthesis_timeout=_maybe_float("SYNTHESIS_TIMEOUT", 300.0) or 0.0,
            decode_retries=_maybe_int("DECODE_RETRIES", 2) or 0,
            breaker_failures=_maybe_int("BREAKER_FAILURES", 5) or 1,
            breaker_cooldown=_maybe_float("BREAKER_COOLDOWN", 30.0) or 30.0,
            keepalive_seconds=_maybe_float("STREAM_KEEPALIVE_SECONDS", 15.0) or 15.0,
            loop_stall_threshold=_maybe_float("LOOP_STALL_THRESHOLD", 0.5) or 0.5,
            microbatch=_flag("MICROBATCH", True),
            cache_max_entries=_maybe_int("CACHE_MAX_ENTRIES", 256) or 0,
            cache_max_bytes=_maybe_int("CACHE_MAX_BYTES", 256 * 1024 * 1024) or 0,
            registry_path=_get("VOICES_REGISTRY", "data/voices.json"),
            trained_voices_dir=_get("TRAINED_VOICES_DIR", "data/voices"),
            train_data_dir=_get("TRAIN_DATA_DIR", "data/train"),
            db_path=_get("VIENEU_DB", "data/vieneu.db"),
            train_max_queue=_maybe_int("TRAIN_MAX_QUEUE", 2) or 0,
            train_max_concurrency=_maybe_int("TRAIN_MAX_CONCURRENCY", 1) or 1,
            train_wer_max=_maybe_float("TRAIN_WER_MAX", 0.30) or 0.30,
            trained_pool_max=_maybe_int("TRAINED_POOL_MAX", 2) or 2,
            wer_script=_get("WER_SCRIPT", "scripts/wer.py"),
            train_clip_max_bytes=_maybe_int("TRAIN_CLIP_MAX_BYTES", 25 * 1024 * 1024)
            or 25 * 1024 * 1024,
            train_total_max_bytes=_maybe_int("TRAIN_TOTAL_MAX_BYTES", 200 * 1024 * 1024)
            or 200 * 1024 * 1024,
            host=_get("HOST", "0.0.0.0"),
            port=_maybe_int("PORT", 8880) or 8880,
            api_key=_get("API_KEY"),
            route_name=_get("ROUTE_NAME"),
            cors_origins=tuple(o.strip() for o in origins.split(",") if o.strip()),
            log_level=(_get("LOG_LEVEL", "info") or "info").lower(),
            log_json=_flag("LOG_JSON", False),
        )

    def merge(self, **overrides: Any) -> Settings:
        """Return a copy with the non-``None`` overrides applied."""
        clean = {k: v for k, v in overrides.items() if v is not None}
        known = {f.name for f in fields(self)}
        unknown = set(clean) - known
        if unknown:
            raise TypeError(f"unknown setting(s): {sorted(unknown)}")
        return replace(self, **clean)


#: Tunables changeable at runtime through ``GET``/``PATCH /v1/config``. The
#: rest of :class:`Settings` (ports, API key, training storage) must exist
#: before the process starts and stays env-driven.
RUNTIME_TUNABLES = (
    "chunk_target_phonemes",
    "max_concurrency",
    "max_active_jobs",
    "max_queue",
    "train_max_queue",
    "train_max_concurrency",
    "train_wer_max",
    "default_voice",
    "speed_max",
    "trained_pool_max",
    "precision",
    "model_path",
)

#: Tunables that take effect on the next request without touching a decoder.
HOT_SWAPPABLE = (
    "chunk_target_phonemes",
    "max_concurrency",
    "max_active_jobs",
    "max_queue",
    "train_max_queue",
    "train_max_concurrency",
    "train_wer_max",
    "default_voice",
    "speed_max",
    "trained_pool_max",
)

#: Tunables that need a decoder reload: the next request rebuilds the base
#: model. ``device`` and ``max_streams`` are startup-only env knobs and are
#: not PATCH-able; they follow the same reload rule.
REQUIRES_RELOAD = ("precision", "model_path")


@dataclass
class RuntimeConfig:
    """Live tunables, changed without a restart via ``PATCH /v1/config``.

    One lock guards every field. ``PATCH`` holds it while it applies changes
    and reloads the voice registry, so a request either sees the old world or
    the new one, never a half-applied mix. Changes take effect on the next
    request: the engine and the training service read this object per request.
    """

    chunk_target_phonemes: int = 200
    max_concurrency: int = 1
    #: Decodes running at once. Defaults above ``max_concurrency`` because the
    #: v3 Turbo GPU engine batches internally and idle slots are cheap.
    max_active_jobs: int = 4
    max_queue: int = 256
    #: Upper bound on the ``speed`` request parameter.
    speed_max: float = 4.0
    default_voice: str = DEFAULT_VOICE
    precision: str = "fp32"
    model_path: str = DEFAULT_REPO_ID
    train_max_queue: int = 2
    train_max_concurrency: int = 1
    train_wer_max: float = 0.30
    #: VRAM-bounded LRU pool of trained-voice decoders (each ~1.1 GB).
    trained_pool_max: int = 2

    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    @classmethod
    def from_settings(cls, settings: Settings) -> RuntimeConfig:
        return cls(
            chunk_target_phonemes=CHUNK_TARGET_PHONEMES,
            max_concurrency=settings.max_concurrency,
            max_active_jobs=max(4, settings.max_concurrency * 4),
            max_queue=settings.max_queue,
            default_voice=settings.default_voice,
            precision=settings.precision,
            model_path=settings.model_path,
            train_max_queue=settings.train_max_queue,
            train_max_concurrency=settings.train_max_concurrency,
            train_wer_max=settings.train_wer_max,
            trained_pool_max=settings.trained_pool_max,
        )

    def snapshot(self) -> dict[str, Any]:
        """The current tunables, for ``GET /v1/config``."""
        with self.lock:
            return {name: getattr(self, name) for name in RUNTIME_TUNABLES}

    def apply(self, updates: dict[str, Any]) -> dict[str, Any]:
        """Validate and apply ``updates`` under the lock; return the snapshot.

        Raises :class:`ValueError` on an unknown key or an out-of-range value,
        before anything is mutated.
        """
        unknown = set(updates) - set(RUNTIME_TUNABLES)
        if unknown:
            raise ValueError(f"unknown config key(s): {sorted(unknown)}")
        with self.lock:
            for name, value in updates.items():
                current = getattr(self, name)
                coerced = _coerce(current, value)
                _check_range(name, coerced)
                setattr(self, name, coerced)
            return self.snapshot()


def _coerce(current: Any, value: Any) -> Any:
    """Cast ``value`` to the type of ``current``, or raise ``ValueError``."""
    if isinstance(current, bool):
        return bool(value)
    if isinstance(current, int):
        return int(value)
    if isinstance(current, float):
        return float(value)
    return str(value).strip()


def _check_range(name: str, value: Any) -> None:
    if name == "chunk_target_phonemes" and not 1 <= value <= 510:
        raise ValueError("chunk_target_phonemes must be between 1 and 510")
    if name == "max_concurrency" and value < 1:
        raise ValueError("max_concurrency must be at least 1")
    if name == "max_active_jobs" and value < 1:
        raise ValueError("max_active_jobs must be at least 1")
    if name == "max_queue" and value < 0:
        raise ValueError("max_queue must be at least 0")
    if name == "speed_max" and not 0.25 <= value <= 4.0:
        raise ValueError("speed_max must be between 0.25 and 4.0")
    if name == "train_max_queue" and value < 0:
        raise ValueError("train_max_queue must be at least 0")
    if name == "train_max_concurrency" and value < 1:
        raise ValueError("train_max_concurrency must be at least 1")
    if name == "train_wer_max" and not 0.0 <= value <= 1.0:
        raise ValueError("train_wer_max must be between 0.0 and 1.0")
    if name == "trained_pool_max" and not 1 <= value <= 8:
        raise ValueError("trained_pool_max must be between 1 and 8")
    if name == "precision" and value not in PRECISIONS:
        raise ValueError(f"precision must be one of {', '.join(PRECISIONS)}")
    if name == "default_voice" and not value:
        raise ValueError("default_voice must not be empty")
    if name == "model_path" and not value:
        raise ValueError("model_path must not be empty")
