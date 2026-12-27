"""The voice training service: LoRA fine-tunes served while the server serves.

Job lifecycle::

    queued → preparing → training → merging → registering → ready
                 \\            \\         \\           \\
                  → failed(reason)  (dataset_invalid, oom, wer_gate,
                                     disk_full, cancelled, internal)

A cancel terminates the trainer subprocess, removes the job directory and
ends the job as ``failed`` with reason ``cancelled``.

Everything heavy runs off the event loop: prepare, merge, register and the WER
gate run in the thread pool; training runs as an ``asyncio.create_subprocess_exec``
child, because the subprocess isolates a CUDA OOM from the server process.
The queue is bounded: ``TRAIN_MAX_QUEUE`` waiting jobs and
``TRAIN_MAX_CONCURRENCY`` running; over the cap ``POST /v1/voices/train``
returns ``503`` + ``Retry-After``.

Storage per job under ``TRAIN_DATA_DIR``::

    <job_id>/raw_audio/     the uploaded clips
    <job_id>/metadata.csv   file_name|text, one line per clip
    <job_id>/train.parquet  phones, codes, speaker_embedding, duration, text
    <job_id>/output/        the trainer's adapter and checkpoints
    <job_id>/merged/        the merged full model
    <job_id>/test/          held-out sentences and the gate's wavs

The finished voice is written to ``data/voices/<job_id>/voices.json`` and
appended to the registry file, then the registry hot-reloads.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import json
import logging
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import RuntimeConfig, Settings
from .schemas import APIError
from .voices import VoiceEntry, VoiceRegistry

logger = logging.getLogger("tts_kokoro.train")

#: Job states. A job ends in ``ready`` or ``failed``; ``failed`` always
#: carries a ``reason`` from :data:`FAIL_REASONS`.
STATE_QUEUED = "queued"
STATE_PREPARING = "preparing"
STATE_TRAINING = "training"
STATE_MERGING = "merging"
STATE_REGISTERING = "registering"
STATE_READY = "ready"
STATE_FAILED = "failed"

FAIL_REASONS = (
    "dataset_invalid",
    "oom",
    "wer_gate",
    "disk_full",
    "cancelled",
    "internal",
)

#: Per-clip validation limits (seconds).
CLIP_MIN_SECONDS = 3.0
CLIP_MAX_SECONDS = 15.0
#: Total dataset limits (seconds): 10 to 30 minutes of audio.
TOTAL_MIN_SECONDS = 600.0
TOTAL_MAX_SECONDS = 1800.0
#: Held-out sentences the WER gate synthesizes and scores.
WER_SENTENCES = 10
#: Words per second window for the "text matches clip" check.
WPS_MIN, WPS_MAX = 0.5, 6.0
#: Trainer defaults: rank 16, lr 2e-4, 3 epochs, bf16 (the wrapper's defaults).
TRAINER_EPOCHS = "3"
TRAINER_RANK = "16"
TRAINER_LR = "2e-4"

_OOM_PATTERN = re.compile(
    r"out of memory|OutOfMemoryError|CUDA error.*memory", re.IGNORECASE
)


@dataclass
class TrainJob:
    """One training job and its observable state."""

    id: str
    name: str
    state: str = STATE_QUEUED
    reason: str | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    phase_seconds: dict[str, float] = field(default_factory=dict)
    wer: float | None = None
    voice_id: str | None = None
    clips: int = 0
    total_seconds: float = 0.0
    dir: Path = field(default_factory=Path)
    #: Set at submit time so pipeline steps can reach the registry and engine.
    registry: VoiceRegistry | None = None
    engine: Any = None
    # Runtime handles, never serialized.
    task: asyncio.Task | None = field(default=None, repr=False)
    proc: asyncio.subprocess.Process | None = field(default=None, repr=False)
    cancel_requested: bool = field(default=False, repr=False)

    def view(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "state": self.state,
            "reason": self.reason,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "phase_seconds": dict(self.phase_seconds),
            "wer": self.wer,
            "voice_id": self.voice_id,
            "clips": self.clips,
            "total_seconds": round(self.total_seconds, 1),
        }


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "voice"


class TrainingService:
    """Owns the job queue, the pipeline and the training metrics."""

    def __init__(
        self,
        settings: Settings,
        registry: VoiceRegistry,
        engine: Any | None = None,
        runtime: RuntimeConfig | None = None,
        store: Any | None = None,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.engine = engine
        self.runtime = runtime
        self.store = store
        self._jobs: OrderedDict[str, TrainJob] = OrderedDict()
        # Re-entrant: _fail() takes the lock itself and is also called from
        # contexts that already hold it (cancel, the cancelled-task handler).
        self._lock = threading.RLock()
        # Metrics: jobs entered each state, total train seconds, queue depth.
        self._jobs_total: dict[str, int] = {}
        self._train_seconds = 0.0
        self._queue_depth = 0
        #: Optional hook fired on every state transition: (state, job).
        self.on_event: Any = None

    def _notify(self, state: str, job: TrainJob) -> None:
        if self.on_event is not None:
            try:
                self.on_event(state, job)
            except Exception:  # pragma: no cover - a broken hook must not kill a job
                logger.debug("activity hook failed", exc_info=True)

    def _persist(self, job: TrainJob) -> None:
        """Write the job's current state to the ``train_jobs`` table."""
        if self.store is None:
            return
        self.store.job_upsert(
            {
                "id": job.id,
                "name": job.name,
                "state": job.state,
                "wer": job.wer,
                "phase_seconds": sum(job.phase_seconds.values()),
                "created_at": job.created_at,
                "finished_at": job.finished_at,
                "error": job.error,
            }
        )

    def recover(self) -> int:
        """Startup recovery: finish half-run jobs and clean orphan dirs.

        Jobs left in ``queued/preparing/training/merging/registering`` by a
        crash become ``failed`` with reason ``interrupted``. Job directories
        under ``train_data_dir`` with no row in the table are orphans and are
        removed. Returns the number of interrupted jobs.
        """
        if self.store is None:
            return 0
        running = (
            STATE_QUEUED,
            STATE_PREPARING,
            STATE_TRAINING,
            STATE_MERGING,
            STATE_REGISTERING,
        )
        rows = self.store.jobs_all()
        interrupted = 0
        for row in rows:
            if row["state"] in running:
                row["state"] = STATE_FAILED
                row["error"] = "interrupted"
                row["finished_at"] = time.time()
                self.store.job_upsert(row)
                interrupted += 1
        known = {row["id"] for row in rows}
        root = Path(self.settings.train_data_dir)
        if root.is_dir():
            for child in root.iterdir():
                if child.is_dir() and child.name not in known:
                    shutil.rmtree(child, ignore_errors=True)
                    logger.info("removed orphan job dir %s", child)
        return interrupted

    # -- config ---------------------------------------------------------------

    @property
    def max_queue(self) -> int:
        return (
            self.runtime.train_max_queue
            if self.runtime
            else self.settings.train_max_queue
        )

    @property
    def max_concurrency(self) -> int:
        return (
            self.runtime.train_max_concurrency
            if self.runtime
            else self.settings.train_max_concurrency
        )

    @property
    def wer_max(self) -> float:
        return (
            self.runtime.train_wer_max if self.runtime else self.settings.train_wer_max
        )

    # -- queries --------------------------------------------------------------

    def jobs(self) -> list[TrainJob]:
        with self._lock:
            return list(self._jobs.values())

    def get(self, job_id: str) -> TrainJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def _running(self) -> list[TrainJob]:
        active = (STATE_PREPARING, STATE_TRAINING, STATE_MERGING, STATE_REGISTERING)
        return [j for j in self._jobs.values() if j.state in active]

    def _queued(self) -> list[TrainJob]:
        return [j for j in self._jobs.values() if j.state == STATE_QUEUED]

    # -- submit ---------------------------------------------------------------

    async def submit(self, name: str, clips: list[tuple[bytes, str, str]]) -> TrainJob:
        """Validate a dataset, persist it, and queue or start a job.

        ``clips`` is a list of ``(audio_bytes, filename, transcript)``. Raises
        ``APIError`` 400 ``dataset_invalid`` with per-clip reasons, 409 on a
        name collision, or 503 + ``Retry-After`` when the queue is full.
        """
        name = name.strip()
        if not name:
            raise APIError(
                "name must not be empty", code="dataset_invalid", param="name"
            )

        job_id = uuid.uuid4().hex[:12]
        job_dir = Path(self.settings.train_data_dir) / job_id
        raw_dir = job_dir / "raw_audio"
        raw_dir.mkdir(parents=True, exist_ok=True)

        problems: list[dict[str, Any]] = []
        saved: list[tuple[Path, str, float]] = []
        total = 0.0
        total_bytes = 0
        for index, (data, filename, text) in enumerate(clips):
            if len(data) > self.settings.train_clip_max_bytes:
                raise APIError(
                    f"clip {index} is {len(data)} bytes, over the "
                    f"{self.settings.train_clip_max_bytes}-byte per-clip limit",
                    status_code=413,
                    code="upload_too_large",
                    param="clips",
                )
            total_bytes += len(data)
            if total_bytes > self.settings.train_total_max_bytes:
                raise APIError(
                    f"upload totals {total_bytes} bytes, over the "
                    f"{self.settings.train_total_max_bytes}-byte limit",
                    status_code=413,
                    code="upload_too_large",
                    param="clips",
                )
            # Safe filename: the client's name never reaches the disk. Only a
            # sanitized suffix survives, so "../../etc/passwd" cannot escape
            # the job directory. Uploads are copied, never moved or linked.
            suffix = _safe_suffix(filename)
            path = raw_dir / f"clip_{index:03d}{suffix}"
            try:
                path.write_bytes(data)
                if not path.resolve().is_relative_to(job_dir.resolve()):
                    raise ValueError("clip path escaped the job directory")
                duration = _audio_duration(path)
            except Exception as exc:
                problems.append(
                    {"index": index, "reason": "decode_error", "detail": str(exc)}
                )
                continue
            problem = _clip_problem(duration, text)
            if problem is not None:
                problems.append(
                    {"index": index, "reason": problem[0], "detail": problem[1]}
                )
                continue
            saved.append((path, text.strip(), duration))
            total += duration

        if problems:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise APIError(
                f"dataset rejected: {len(problems)} clip(s) invalid",
                status_code=400,
                code="dataset_invalid",
                param="clips",
                details={"clips": problems},
            )
        if not saved:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise APIError(
                "dataset rejected: no usable clips",
                status_code=400,
                code="dataset_invalid",
                param="clips",
            )
        if not TOTAL_MIN_SECONDS <= total <= TOTAL_MAX_SECONDS:
            shutil.rmtree(job_dir, ignore_errors=True)
            detail = (
                f"total audio is {total / 60:.1f} min, outside "
                f"[{TOTAL_MIN_SECONDS / 60:.0f}, {TOTAL_MAX_SECONDS / 60:.0f}] min"
            )
            raise APIError(
                f"dataset rejected: {detail}",
                status_code=400,
                code="dataset_invalid",
                param="clips",
                details={
                    "total_seconds": round(total, 1),
                    "reason": "total_out_of_range",
                },
            )

        with self._lock:
            if self.registry.get(name) is not None or any(
                j.name == name for j in self._jobs.values()
            ):
                raise APIError(
                    f"voice name {name!r} is already taken",
                    status_code=409,
                    code="name_conflict",
                    param="name",
                )
            running = len(self._running())
            queued = len(self._queued())
            if running >= self.max_concurrency and queued >= self.max_queue:
                raise APIError(
                    f"the training queue is full: {queued} waiting, "
                    f"{running} running (caps {self.max_queue}/{self.max_concurrency})",
                    status_code=503,
                    code="train_queue_full",
                    retry_after=self._retry_hint(),
                )
            job = TrainJob(
                id=job_id,
                name=name,
                clips=len(saved),
                total_seconds=total,
                dir=job_dir,
                registry=self.registry,
                engine=self.engine,
            )
            self._jobs[job_id] = job
            self._queue_depth = len(self._queued())
            self._bump(STATE_QUEUED)
            self._persist(job)
            start_now = running < self.max_concurrency

        # metadata.csv: file_name|text, the upstream prepare_dataset layout.
        meta = job_dir / "metadata.csv"
        meta.write_text(
            "".join(f"{path.name}|{text}\n" for path, text, _ in saved),
            encoding="utf-8",
        )
        (job_dir / "clips.json").write_text(
            json.dumps(
                [
                    {"index": i, "file": path.name, "text": text}
                    for i, (path, text, _) in enumerate(saved)
                ]
            ),
            encoding="utf-8",
        )

        if start_now:
            self._start(job)
            # Let the new job reach its first phase before returning: a
            # concurrent submit must see it as running (queue accounting),
            # not as an empty queue that admits another job.
            await asyncio.sleep(0)
        return job

    def _start(self, job: TrainJob) -> None:
        """Launch the pipeline task for a job that has a free slot."""
        loop = asyncio.get_running_loop()
        job.task = loop.create_task(self._run(job))
        job.task.add_done_callback(lambda _t: self._after_job(job))

    def _after_job(self, job: TrainJob) -> None:
        """Start the next queued job when a slot frees up."""
        with self._lock:
            self._queue_depth = len(self._queued())
            if len(self._running()) < self.max_concurrency:
                for waiting in self._queued():
                    if not waiting.cancel_requested:
                        self._start(waiting)
                        break

    # -- cancel ---------------------------------------------------------------

    async def cancel(self, job_id: str) -> TrainJob:
        """Cancel a job: terminate the subprocess, clean the job directory."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise APIError(f"unknown training job {job_id!r}", status_code=404)
            if job.state in (STATE_READY, STATE_FAILED):
                raise APIError(f"job {job_id} is already {job.state}", status_code=409)
            job.cancel_requested = True
            proc = job.proc
        if proc is not None and proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=5.0)
            except TimeoutError:
                proc.kill()
        task = job.task
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        with self._lock:
            self._fail(job, "cancelled", error="cancelled by client")
            shutil.rmtree(job.dir, ignore_errors=True)
            self._queue_depth = len(self._queued())
        return job

    async def cancel_all(self) -> None:
        """Shutdown hook: cancel every running and queued training job."""
        for job in self.jobs():
            if job.state in (STATE_READY, STATE_FAILED):
                continue
            await self.cancel(job.id)

    # -- pipeline -------------------------------------------------------------

    async def _run(self, job: TrainJob) -> None:
        """The full pipeline for one job, every step off the event loop."""
        started = time.perf_counter()
        try:
            await self._phase(job, STATE_PREPARING, prepare_dataset)
            # The training phase is timed here, not inside _train_phase: the
            # phase_seconds record must exist even when the trainer is a
            # test double that never touches job.phase_seconds.
            train_started = time.perf_counter()
            try:
                await self._train_phase(job)
            finally:
                elapsed = time.perf_counter() - train_started
                with self._lock:
                    job.phase_seconds[STATE_TRAINING] = round(elapsed, 3)
            await self._phase(job, STATE_MERGING, merge_lora)
            await self._phase(job, STATE_REGISTERING, register_voice)
            wer = await self._phase(job, "wer_gate", wer_gate)
            if wer is not None and wer > self.wer_max:
                self._rollback_registration(job)
                self._fail(job, "wer_gate", error=f"WER {wer:.3f} > {self.wer_max:.2f}")
                return
            with self._lock:
                job.state = STATE_READY
                job.finished_at = time.time()
                self._train_seconds += time.perf_counter() - started
                self._bump(STATE_READY)
                self._notify(STATE_READY, job)
                self._persist(job)
            logger.info(
                "training job %s ready (wer=%s)",
                job.id,
                job.wer,
                extra={"job_id": job.id, "state": STATE_READY},
            )
        except asyncio.CancelledError:
            with self._lock:
                self._fail(job, "cancelled", error="cancelled")
            raise
        except _DiskFull:
            self._fail(job, "disk_full", error="no space left on device")
        except _OOM:
            self._fail(job, "oom", error="CUDA out of memory")
        except Exception as exc:
            logger.exception("training job %s failed", job.id)
            self._fail(job, "internal", error=f"{type(exc).__name__}: {exc}")

    async def _phase(self, job: TrainJob, state: str, fn: Any) -> Any:
        """Run one pipeline step in the thread pool, timing it into the job."""
        with self._lock:
            job.state = state
            job.started_at = job.started_at or time.time()
            self._bump(state)
            self._notify(state, job)
            self._persist(job)
        phase_started = time.perf_counter()
        try:
            return await asyncio.to_thread(fn, self.settings, job)
        finally:
            elapsed = time.perf_counter() - phase_started
            with self._lock:
                job.phase_seconds[state] = round(elapsed, 3)

    async def _train_phase(self, job: TrainJob) -> None:
        """Run the LoRA trainer as a subprocess; the child isolates a CUDA OOM.

        ``python -m vieneu_finetune train`` is the thin wrapper over the
        upstream ``finetune/train_lora.py`` (rank 16, lr 2e-4, 3 epochs,
        bf16).
        """
        with self._lock:
            job.state = STATE_TRAINING
            job.started_at = job.started_at or time.time()
            self._bump(STATE_TRAINING)
            self._notify(STATE_TRAINING, job)
            self._persist(job)
        command = [
            sys.executable,
            "-m",
            "vieneu_finetune",
            "train",
            "--data",
            str(job.dir / "train.parquet"),
            "--output-dir",
            str(job.dir / "output"),
            "--run",
            _slug(job.name),
            "--base",
            self.settings.model_path,
            "--epochs",
            TRAINER_EPOCHS,
            "--r",
            TRAINER_RANK,
            "--lr",
            TRAINER_LR,
        ]
        logger.info("training job %s: %s", job.id, " ".join(command))
        proc = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(Path(__file__).resolve().parents[1]),
        )
        job.proc = proc
        try:
            _stdout, stderr = await proc.communicate()
        finally:
            job.proc = None
        if proc.returncode != 0:
            text = (stderr or b"").decode("utf-8", "replace")
            if _OOM_PATTERN.search(text):
                raise _OOM(text[-2000:])
            raise RuntimeError(f"trainer exited {proc.returncode}: {text[-2000:]}")

    def _fail(self, job: TrainJob, reason: str, *, error: str | None = None) -> None:
        with self._lock:
            job.state = STATE_FAILED
            job.reason = reason
            job.error = error
            job.finished_at = time.time()
            self._train_seconds += time.perf_counter() - (
                job.started_at or job.created_at
            )
            self._bump(STATE_FAILED)
            self._queue_depth = len(self._queued())
            self._notify(STATE_FAILED, job)
            self._persist(job)
        logger.warning(
            "training job %s failed: %s",
            job.id,
            error or reason,
            extra={"job_id": job.id, "state": STATE_FAILED},
        )

    def _bump(self, state: str) -> None:
        """Count one job entering ``state`` (caller holds the lock)."""
        self._jobs_total[state] = self._jobs_total.get(state, 0) + 1

    def _rollback_registration(self, job: TrainJob) -> None:
        """WER gate failed: drop the voice the register step just wrote."""
        if job.voice_id is None or job.registry is None:
            return
        job.registry.remove(job.voice_id)
        job.registry.reload()
        payload_dir = Path(self.settings.trained_voices_dir) / job.id
        shutil.rmtree(payload_dir, ignore_errors=True)

    def _retry_hint(self) -> float:
        """Seconds a client should wait before retrying a full-queue 503."""
        with self._lock:
            jobs = len(self._jobs)
            seconds = self._train_seconds
        if jobs <= 0 or seconds <= 0:
            return 5.0
        return float(min(60.0, max(1.0, seconds / jobs)))

    # -- metrics --------------------------------------------------------------

    def metrics(self) -> dict[str, Any]:
        with self._lock:
            return {
                "train_jobs_total": dict(self._jobs_total),
                "train_seconds_total": round(self._train_seconds, 3),
                "train_queue": self._queue_depth,
                "train_jobs": {j.id: j.view() for j in self._jobs.values()},
            }

    def prometheus(self) -> str:
        with self._lock:
            jobs_total = dict(self._jobs_total)
            seconds = self._train_seconds
            queue = self._queue_depth
        lines: list[str] = []

        def _metric(
            name: str, kind: str, help_text: str, value: float, labels: str = ""
        ) -> None:
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} {kind}")
            lines.append(f"{name}{labels} {value}")

        for state, count in sorted(jobs_total.items()):
            _metric(
                "vieNeu_train_jobs_total",
                "counter",
                "Training jobs that entered a state.",
                count,
                labels=f'{{state="{state}"}}',
            )
        _metric(
            "vieNeu_train_seconds",
            "counter",
            "Total training wall time in seconds.",
            round(seconds, 3),
        )
        _metric(
            "vieNeu_train_queue",
            "gauge",
            "Training jobs currently waiting.",
            queue,
        )
        return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# pipeline steps (module-level so tests can replace them)
# --------------------------------------------------------------------------- #


class _DiskFull(RuntimeError):
    """Raised when a phase hits ENOSPC."""


class _OOM(RuntimeError):
    """Raised when the trainer subprocess dies of CUDA out of memory."""


def _is_disk_full(exc: OSError) -> bool:
    return getattr(exc, "errno", None) == errno.ENOSPC


def _audio_duration(path: Path) -> float:
    import soundfile as sf

    info = sf.info(str(path))
    return float(info.frames) / float(info.samplerate)


def _clip_problem(duration: float, text: str) -> tuple[str, str] | None:
    """Per-clip validation reason, or None when the clip is usable."""
    if duration < CLIP_MIN_SECONDS:
        return ("too_short", f"{duration:.1f}s < {CLIP_MIN_SECONDS:.0f}s")
    if duration > CLIP_MAX_SECONDS:
        return ("too_long", f"{duration:.1f}s > {CLIP_MAX_SECONDS:.0f}s")
    if not text or not text.strip():
        return ("empty_transcript", "transcript is empty")
    words = len(text.split())
    wps = words / max(duration, 1e-6)
    if not WPS_MIN <= wps <= WPS_MAX:
        return ("text_mismatch", f"{words} words in {duration:.1f}s ({wps:.1f} w/s)")
    return None


def prepare_dataset(settings: Settings, job: TrainJob) -> None:
    """Prepare semantics of ``finetune/prepare_dataset.py``, in-process.

    sea-g2p phonemes, MOSS codec codes and the 192-d speaker embedding come
    from the same SDK helpers inference uses, so training data matches
    inference data exactly. CPU work: the caller runs this in the thread pool.
    Holds out up to :data:`WER_SENTENCES` clips into ``test/`` for the gate.
    """
    import soundfile as sf

    try:
        _prepare_inner(settings, job, sf)
    except OSError as exc:
        if _is_disk_full(exc):
            raise _DiskFull(str(exc)) from exc
        raise


def _prepare_inner(settings: Settings, job: TrainJob, sf: Any) -> None:
    from vieneu import Vieneu
    from vieneu_utils.phonemize_text import phonemize_text_with_emotions

    clips_path = job.dir / "clips.json"
    clips = (
        json.loads(clips_path.read_text(encoding="utf-8"))
        if clips_path.is_file()
        else []
    )
    rows: list[dict[str, Any]] = []
    held_out: list[str] = []
    for clip in clips:
        path = job.dir / "raw_audio" / clip["file"]
        duration = _audio_duration(path)
        rows.append(
            {
                "file_name": clip["file"],
                "text": clip["text"],
                "phones": phonemize_text_with_emotions(clip["text"]).strip(),
                "duration": duration,
            }
        )
        if len(held_out) < WER_SENTENCES:
            held_out.append(clip["text"])

    # Codec codes and speaker embeddings need the SDK's ONNX engine.
    tts = Vieneu(
        mode="v3turbo",
        backend="onnx",
        precision="fp32",
        backbone_repo=settings.model_path,
    )
    engine = tts.engine
    speaker_encoder = engine._ensure_speaker_encoder()
    for row in rows:
        wav, sr = sf.read(
            str(job.dir / "raw_audio" / row["file_name"]),
            dtype="float32",
            always_2d=True,
        )
        wav = wav.mean(axis=1)
        row["codes"] = engine._encode_ref_wav(wav, sr).astype(np.int64).tolist()
        row["speaker_embedding"] = np.asarray(
            speaker_encoder.embed(wav, sr), dtype=np.float32
        ).tolist()

    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.Table.from_pylist(rows), str(job.dir / "train.parquet"))

    # Held-out split for the WER gate: one sentence per line.
    test_dir = job.dir / "test"
    test_dir.mkdir(parents=True, exist_ok=True)
    (test_dir / "sentences.txt").write_text(
        "".join(f"{text}\n" for text in held_out), encoding="utf-8"
    )


def merge_lora(settings: Settings, job: TrainJob) -> None:
    """Merge semantics of ``finetune/merge_lora.py``: adapter + base → merged/.

    The merged model runs on GPU (PyTorch) only; the CPU/ONNX path loads the
    base model's pre-exported graph and cannot serve trained voices.
    """
    adapter = job.dir / "output" / _slug(job.name) / "adapter"
    merged = job.dir / "merged"
    command = [
        sys.executable,
        "-m",
        "vieneu_finetune",
        "merge",
        "--adapter",
        str(adapter),
        "--out",
        str(merged),
        "--base",
        settings.model_path,
    ]
    try:
        finished = subprocess.run(
            command,
            capture_output=True,
            timeout=1800.0,
            check=False,
            cwd=str(Path(__file__).resolve().parents[1]),
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("merge timed out after 1800s") from exc
    if finished.returncode != 0:
        stderr = finished.stderr.decode("utf-8", "replace")
        if _OOM_PATTERN.search(stderr):
            raise _OOM(stderr[-2000:])
        raise RuntimeError(f"merge exited {finished.returncode}: {stderr[-2000:]}")
    if not merged.is_dir():
        raise RuntimeError(f"merge produced no {merged}")


def _safe_suffix(filename: str) -> str:
    """A disk-safe extension from a client filename, or ``.wav``.

    Only alphanumeric characters survive, capped at five; anything else
    (including path separators and archive extensions) becomes ``.wav``.
    """
    suffix = Path(filename).suffix.lower()
    cleaned = re.sub(r"[^a-z0-9]", "", suffix)[:5]
    return f".{cleaned}" if cleaned else ".wav"


def register_voice(settings: Settings, job: TrainJob) -> None:
    """Pack the trained voice the way ``finetune/make_voice.py`` does.

    Runs ``python -m vieneu_finetune voice`` as a subprocess (like train and
    merge): it extracts the speaker embedding from the reference clip and
    writes ``merged/voices_v3_turbo.json``. The SDK loads that file from the
    model folder on init (``_load_repo_voices``), so the voice becomes a
    valid preset of the merged model and ``voice=<name>`` needs no reference
    audio. No ``Vieneu`` is built in the server process.

    The registry entry points at the merged model and the written payload,
    and carries the consent record: owner, date, source clip.
    """
    reference = next(sorted((job.dir / "raw_audio").iterdir()))
    merged = job.dir / "merged"
    payload = merged / "voices_v3_turbo.json"
    command = [
        sys.executable,
        "-m",
        "vieneu_finetune",
        "voice",
        "--audio",
        str(reference),
        "--name",
        job.name,
        "--out",
        str(merged),
        "--base",
        settings.model_path,
    ]
    try:
        finished = subprocess.run(
            command,
            capture_output=True,
            timeout=600.0,
            check=False,
            cwd=str(Path(__file__).resolve().parents[1]),
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("voice export timed out after 600s") from exc
    if finished.returncode != 0:
        stderr = finished.stderr.decode("utf-8", "replace")
        raise RuntimeError(
            f"voice export exited {finished.returncode}: {stderr[-2000:]}"
        )
    if not payload.is_file():
        raise RuntimeError(f"voice export produced no {payload}")

    entry = VoiceEntry(
        id=job.id,
        label=job.name,
        kind="trained",
        device="gpu",
        model_dir=str(merged),
        voices_json=str(payload),
        state="ready",
        created_at=time.time(),
        consent_owner=job.name,
        consent_date=time.strftime("%Y-%m-%d"),
        consent_source=reference.name,
    )
    job.voice_id = entry.id
    assert job.registry is not None
    job.registry.append(entry)


def wer_gate(settings: Settings, job: TrainJob) -> float:
    """Score the trained voice on the held-out sentences via ``scripts/wer.py``.

    Synthesizes each held-out sentence with the new voice, writes the wav,
    and runs the WER script on it. Returns the mean WER across sentences.
    """
    sentences_path = job.dir / "test" / "sentences.txt"
    if not sentences_path.is_file():
        raise RuntimeError("no held-out split for this job")
    sentences = [
        s for s in sentences_path.read_text(encoding="utf-8").splitlines() if s.strip()
    ]
    if not sentences:
        raise RuntimeError("held-out split is empty")

    test_dir = job.dir / "test"
    pairs: list[tuple[Path, Path]] = []
    for index, sentence in enumerate(sentences[:WER_SENTENCES]):
        wav_path = test_dir / f"gate_{index:03d}.wav"
        ref_path = test_dir / f"gate_{index:03d}.txt"
        ref_path.write_text(sentence, encoding="utf-8")
        pairs.append((ref_path, wav_path))

    if job.engine is None:
        raise RuntimeError("no engine wired for the WER gate")
    import soundfile as sf

    for ref_path, wav_path in pairs:
        sentence = ref_path.read_text(encoding="utf-8")
        audio = job.engine.synthesize(sentence, voice=job.voice_id)
        sf.write(str(wav_path), audio, 48000)

    scores = [
        run_wer_script(settings.wer_script, ref_path, wav_path)
        for ref_path, wav_path in pairs
    ]
    job.wer = sum(scores) / len(scores) if scores else 0.0
    return job.wer


def run_wer_script(script: str, ref: Path, wav: Path) -> float:
    """Run ``python <script> <ref.txt> <wav>`` and parse the ``wer=`` line."""
    finished = subprocess.run(
        [sys.executable, script, str(ref), str(wav)],
        capture_output=True,
        timeout=600.0,
        check=False,
    )
    if finished.returncode != 0:
        detail = finished.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"wer script failed: {detail or finished.returncode}")
    match = re.search(r"wer=([0-9.]+)", finished.stdout.decode("utf-8", "replace"))
    if match is None:
        raise RuntimeError("wer script printed no wer= value")
    return float(match.group(1))
