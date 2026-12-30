"""Runtime configuration: a minimal template plus auto-tuned limits.

The env surface is exactly the template:

* required / basic: ``MODEL_PATH`` (alias ``VIENEU_REPO``), ``HF_TOKEN``,
  ``API_KEY``;
* optional operational: ``SERVED_MODEL_NAME`` (alias ``MODEL_NAME``), ``HOST``,
  ``PORT``, ``DEVICE``, ``HF_HOME`` (read by ``huggingface_hub`` itself),
  ``LOG_LEVEL``;
* resource protection, auto-tuned from hardware and overridable only when
  needed: ``MAX_QUEUE``, ``MAX_WS_SESSIONS``, ``MAX_UPLOAD_MB``,
  ``TORCH_COMPILE``, ``SHUTDOWN_DRAIN_SECONDS``.

Everything else is a fixed default on :class:`Settings`: protocol bounds,
scheduler behaviour, cache caps, storage paths, training knobs. There is no
runtime ``PATCH``: config is exchanged automatically (WebSocket
``session.update`` / ``session.updated`` plus the read-only ``GET
/v1/config`` announcement) and the adaptive controller moves the chunk
target with load.
"""

from __future__ import annotations

import os
import platform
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
#: Output rates a client may ask for. 48000 is the native rate; 24000/16000/
#: 8000 are the resampled telephony bands (the ``sample_rate`` extension).
SAMPLE_RATES = (48000, 24000, 16000, 8000)
#: Backbone sampling temperature: 0.8 is the SDK's natural default. Higher
#: values add prosodic variation (more human), lower values read flat.
DEFAULT_TEMPERATURE = 0.8
TEMPERATURE_MIN = 0.2
TEMPERATURE_MAX = 1.5
#: Startup chunk target in runes. The adaptive controller
#: (:mod:`app.adaptive`) owns the live value and moves it with load; this is
#: only where it starts.
CHUNK_TARGET_PHONEMES = 200
#: OpenAI-standard ``speed`` bounds for ``POST /v1/audio/speech``.
SPEED_MIN = 0.25
SPEED_MAX = 4.0
#: Default pace when a request omits ``speed``.
DEFAULT_SPEED = 1.0

#: Output formats ``/v1/audio/speech`` accepts. ``pcm`` is headerless signed
#: 16-bit little-endian, which is what OpenAI returns for that value.
RESPONSE_FORMATS = ("mp3", "opus", "aac", "flac", "wav", "pcm")
DEFAULT_RESPONSE_FORMAT = "mp3"

#: Streaming modes. ``sse`` mirrors the Realtime ``response.output_audio.delta``
#: events; ``audio`` is a plain chunked byte stream, which browsers can play
#: directly.
STREAM_FORMATS = ("sse", "audio")

#: ONNX/CPU backbone precision. ``fp32`` is max quality, ``int8`` is ~3x faster
#: and needs a VNNI-capable CPU. Only the torch-free ONNX path uses this.
PRECISIONS = ("fp32", "int8")

#: Reject longer inputs instead of holding the GPU for minutes.
MAX_TEXT_CHARS = 20000

#: Decodes running at once. The v3 Turbo GPU engine batches internally, so 1
#: is right for a single GPU; the CPU path runs sequentially anyway.
MAX_CONCURRENCY = 1
#: Maximum seconds one synthesis may run before it is abandoned with 503.
SYNTHESIS_TIMEOUT = 300.0
#: Transient decode failures retried before the request fails (2 = 3 tries).
DECODE_RETRIES = 2
#: Consecutive decode failures that open the circuit breaker.
BREAKER_FAILURES = 5
#: Seconds the breaker stays open before a half-open probe.
BREAKER_COOLDOWN = 30.0
#: Seconds between stream keepalives on SSE and WebSocket.
KEEPALIVE_SECONDS = 15.0
#: Event-loop lag above this many seconds is logged as a stall.
LOOP_STALL_THRESHOLD = 0.5
#: 20 ms micro-batch window for offline GPU decodes (GPU path only).
MICROBATCH = True
#: Pass ``apply_watermark`` to the SDK. Off by default: the native output
#: contract is the decoder's raw samples.
WATERMARK = False
#: Load the model during startup instead of on the first request, and
#: synthesize a short sentence after loading so the first real request does
#: not pay for lazy CUDA kernel compilation.
PRELOAD = True
WARMUP = True
#: Cold-start budget in seconds: load + warmup should finish inside it.
COLD_START_BUDGET_SECONDS = 120.0

#: Cache synthesized audio keyed by (text, voice, speed, format, rate).
#: 0 disables the cache.
CACHE_MAX_ENTRIES = 256
#: Maximum bytes the audio cache may hold. 0 disables the cache.
CACHE_MAX_BYTES = 256 * 1024 * 1024

#: The registry data file. Preset voices are merged over it at startup.
REGISTRY_PATH = "data/voices.json"
#: Where trained-voice payloads (``voices.json`` per job) are written.
TRAINED_VOICES_DIR = "data/voices"
#: Root of per-job training storage: ``<train_data_dir>/<job_id>/``.
TRAIN_DATA_DIR = "data/train"
#: SQLite database holding the voice registry and training jobs.
DB_PATH = "data/vieneu.db"
#: Waiting jobs allowed; over the cap ``POST /v1/voices/train`` returns 503.
TRAIN_MAX_QUEUE = 2
#: Training jobs running at once (one LoRA run per GPU).
TRAIN_MAX_CONCURRENCY = 1
#: WER above this fails the job with reason ``wer_gate``.
TRAIN_WER_MAX = 0.30
#: VRAM-bounded LRU pool of trained-voice decoders (each ~1.1 GB VRAM).
TRAINED_POOL_MAX = 2
#: The WER script the gate runs: ``python <wer_script> <ref.txt> <wav>...``.
WER_SCRIPT = "scripts/wer.py"

#: Allowed CORS origins.
CORS_ORIGINS = ("*",)

#: MiB per training upload clip; the whole upload batch may use 8x that.
DEFAULT_UPLOAD_MB = 25
UPLOAD_BATCH_FACTOR = 8
#: Seconds the server drains in-flight requests on shutdown.
DEFAULT_DRAIN_SECONDS = 60.0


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


def _total_memory_bytes() -> int:
    """Physical RAM, or 8 GiB when the platform hides it."""
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):  # pragma: no cover
        return 8 * 1024**3


def _cuda_available() -> bool:
    try:
        import torch
    except Exception:  # pragma: no cover - torch missing means CPU
        return False
    try:
        return torch.cuda.is_available()
    except Exception:  # pragma: no cover
        return False


def auto_tune(device: str | None) -> dict[str, Any]:
    """Compute the resource-protection limits from the hardware.

    The admission queue and the WebSocket session cap scale with RAM; the
    upload clip cap is fixed; ``torch.compile`` turns on for Linux CUDA
    (the SDK's own ``VIENEU_COMPILE`` path); the shutdown drain waits for
    in-flight requests for one minute. Every value can be overridden by its
    env var when the machine disagrees.
    """
    ram_gb = _total_memory_bytes() / 2**30
    if ram_gb >= 16:
        max_queue, max_ws = 256, 64
    elif ram_gb >= 8:
        max_queue, max_ws = 128, 32
    else:
        max_queue, max_ws = 64, 16
    compile_default = platform.system() == "Linux" and (
        _cuda_available() or (device or "").lower().startswith("cuda")
    )
    return {
        "max_queue": max_queue,
        "max_ws_sessions": max_ws,
        "max_upload_mb": DEFAULT_UPLOAD_MB,
        "torch_compile": compile_default,
        "shutdown_drain_seconds": DEFAULT_DRAIN_SECONDS,
    }


@dataclass(frozen=True)
class Settings:
    """The startup template: what to load, where to listen, how much to allow.

    The env-read fields are the template; the rest carry fixed defaults and
    exist so tests and injectable deployments can override them internally.
    """

    # --- required / basic (env) ------------------------------------------------
    #: A Hugging Face repo id holding the v3 Turbo graphs, or a local directory
    #: laid out the same way. Trained voices point at their own merged dirs.
    model_path: str = DEFAULT_REPO_ID
    hf_token: str | None = None
    api_key: str | None = None

    # --- optional operational (env) ---------------------------------------------
    served_model_name: str = DEFAULT_SERVED_NAME
    host: str = "0.0.0.0"
    port: int = 8880
    #: ``cuda``, ``cuda:1``, ``mps``, ``cpu``, or ``auto`` to let the SDK decide.
    device: str | None = None
    log_level: str = "info"

    # --- resource protection (auto-tuned env, override when needed) --------------
    #: The only admission cap: requests running plus waiting. Over the cap a
    #: request gets 503 + Retry-After; under it a burst waits in the queue.
    #: 0 disables the cap.
    max_queue: int = 128
    #: Concurrent WebSocket sessions; over the cap a connect is refused.
    max_ws_sessions: int = 32
    #: Per-clip training upload cap in MiB; the batch may use 8x that.
    max_upload_mb: int = DEFAULT_UPLOAD_MB
    #: Compile the backbone with ``torch.compile`` (SDK ``VIENEU_COMPILE``).
    torch_compile: bool = False
    #: Seconds the server drains in-flight requests on shutdown.
    shutdown_drain_seconds: float = DEFAULT_DRAIN_SECONDS

    # --- fixed internals (constant defaults, no env) -----------------------------
    preload: bool = PRELOAD
    warmup: bool = WARMUP
    cold_start_budget: float = COLD_START_BUDGET_SECONDS
    watermark: bool = WATERMARK
    default_voice: str = DEFAULT_VOICE
    speed: float = DEFAULT_SPEED
    max_text_chars: int = MAX_TEXT_CHARS
    chunk_target_phonemes: int = CHUNK_TARGET_PHONEMES
    max_concurrency: int = MAX_CONCURRENCY
    synthesis_timeout: float = SYNTHESIS_TIMEOUT
    decode_retries: int = DECODE_RETRIES
    breaker_failures: int = BREAKER_FAILURES
    breaker_cooldown: float = BREAKER_COOLDOWN
    keepalive_seconds: float = KEEPALIVE_SECONDS
    loop_stall_threshold: float = LOOP_STALL_THRESHOLD
    microbatch: bool = MICROBATCH
    cache_max_entries: int = CACHE_MAX_ENTRIES
    cache_max_bytes: int = CACHE_MAX_BYTES
    registry_path: str = REGISTRY_PATH
    trained_voices_dir: str = TRAINED_VOICES_DIR
    train_data_dir: str = TRAIN_DATA_DIR
    db_path: str = DB_PATH
    train_max_queue: int = TRAIN_MAX_QUEUE
    train_max_concurrency: int = TRAIN_MAX_CONCURRENCY
    train_wer_max: float = TRAIN_WER_MAX
    trained_pool_max: int = TRAINED_POOL_MAX
    wer_script: str = WER_SCRIPT
    #: GPUStack route name; accepted as a model alias and listed by /v1/models.
    route_name: str | None = None
    #: Raised-cosine seam blend in milliseconds; 0 keeps the byte-exact
    #: native concatenation (the native output contract).
    seam_smooth_ms: int = 0
    #: Post-decode babble/silence guard: retry once at a lower temperature
    #: when a decode runs away or comes back near-silent.
    babble_guard: bool = True
    #: Seconds a bulk waiter waits before the priority gate promotes it.
    bulk_aging_seconds: float = 2.0

    @property
    def precision(self) -> str:
        """``int8`` on the CPU ONNX path, ``fp32`` everywhere else."""
        return "int8" if (self.device or "").lower().startswith("cpu") else "fp32"

    @property
    def train_clip_max_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def train_total_max_bytes(self) -> int:
        return self.train_clip_max_bytes * UPLOAD_BATCH_FACTOR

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
        device = _maybe_str("DEVICE")
        tuned = auto_tune(device)
        return cls(
            model_path=_get("MODEL_PATH") or _get("VIENEU_REPO") or DEFAULT_REPO_ID,
            hf_token=_get("HF_TOKEN"),
            api_key=_get("API_KEY"),
            served_model_name=(
                _get("SERVED_MODEL_NAME") or _get("MODEL_NAME") or DEFAULT_SERVED_NAME
            ),
            host=_get("HOST", "0.0.0.0"),
            port=_maybe_int("PORT", 8880) or 8880,
            device=device,
            log_level=(_get("LOG_LEVEL", "info") or "info").lower(),
            max_queue=_maybe_int("MAX_QUEUE", tuned["max_queue"]) or 0,
            max_ws_sessions=_maybe_int("MAX_WS_SESSIONS", tuned["max_ws_sessions"])
            or 0,
            max_upload_mb=_maybe_int("MAX_UPLOAD_MB", tuned["max_upload_mb"]) or 1,
            torch_compile=_flag("TORCH_COMPILE", tuned["torch_compile"]),
            shutdown_drain_seconds=_maybe_float(
                "SHUTDOWN_DRAIN_SECONDS", tuned["shutdown_drain_seconds"]
            )
            or 0.0,
            seam_smooth_ms=_maybe_int("SEAM_SMOOTH_MS", 0) or 0,
        )

    def merge(self, **overrides: Any) -> Settings:
        """Return a copy with the non-``None`` overrides applied."""
        clean = {k: v for k, v in overrides.items() if v is not None}
        known = {f.name for f in fields(self)}
        unknown = set(clean) - known
        if unknown:
            raise TypeError(f"unknown setting(s): {sorted(unknown)}")
        return replace(self, **clean)


#: Fields :class:`RuntimeConfig` announces through ``GET /v1/config``. The
#: chunk target is not here: the adaptive controller owns it and reports its
#: own state.
RUNTIME_ANNOUNCED = (
    "max_queue",
    "max_ws_sessions",
    "default_voice",
    "precision",
    "model_path",
    "train_max_queue",
    "train_max_concurrency",
    "train_wer_max",
    "trained_pool_max",
)


@dataclass
class RuntimeConfig:
    """Startup-driven scheduler state, announced read-only by ``GET /v1/config``.

    There is no ``PATCH`` any more: config is exchanged automatically. The
    WebSocket session negotiates per-session parameters
    (``session.update`` / ``session.updated``) and the adaptive controller
    moves the chunk target with load. One lock guards every field so a
    request sees a consistent world.
    """

    #: The only admission cap: requests running plus waiting. Over the cap a
    #: request gets 503 + Retry-After; 0 disables the cap.
    max_queue: int = 128
    #: Concurrent WebSocket sessions; over the cap a connect is refused.
    max_ws_sessions: int = 32
    default_voice: str = DEFAULT_VOICE
    precision: str = "fp32"
    model_path: str = DEFAULT_REPO_ID
    train_max_queue: int = TRAIN_MAX_QUEUE
    train_max_concurrency: int = TRAIN_MAX_CONCURRENCY
    train_wer_max: float = TRAIN_WER_MAX
    #: VRAM-bounded LRU pool of trained-voice decoders (each ~1.1 GB).
    trained_pool_max: int = TRAINED_POOL_MAX

    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    @classmethod
    def from_settings(cls, settings: Settings) -> RuntimeConfig:
        return cls(
            max_queue=settings.max_queue,
            max_ws_sessions=settings.max_ws_sessions,
            default_voice=settings.default_voice,
            precision=settings.precision,
            model_path=settings.model_path,
            train_max_queue=settings.train_max_queue,
            train_max_concurrency=settings.train_max_concurrency,
            train_wer_max=settings.train_wer_max,
            trained_pool_max=settings.trained_pool_max,
        )

    def snapshot(self) -> dict[str, Any]:
        """The announced fields, for ``GET /v1/config``."""
        with self.lock:
            return {name: getattr(self, name) for name in RUNTIME_ANNOUNCED}
