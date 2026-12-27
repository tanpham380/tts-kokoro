"""Tests for the training service: state machine, validation, gates, queue."""

import asyncio
import io
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

import app.train as train
from app.config import Settings
from app.schemas import APIError
from app.train import TrainingService
from app.voices import VoiceEntry, VoiceRegistry, preset_entries

PRESETS = [("⭐ Hải Đăng — male voice", "Hải Đăng")]


def make_service(tmp_path, **overrides):
    # Base settings first, then the test's explicit overrides: one value per
    # key always wins (merge rejects duplicates instead of double kwargs).
    settings = Settings(
        model_path="fake/repo",
        train_data_dir=str(tmp_path / "train"),
        trained_voices_dir=str(tmp_path / "voices"),
        registry_path=str(tmp_path / "voices.json"),
        train_max_queue=2,
        train_max_concurrency=1,
        train_wer_max=0.30,
    ).merge(**overrides)
    registry = VoiceRegistry(
        path=settings.registry_path, presets=preset_entries(PRESETS)
    )
    return TrainingService(settings, registry), registry


def wav_bytes(seconds: float = 15.0, sample_rate: int = 16000) -> bytes:
    buffer = io.BytesIO()
    sf.write(
        buffer,
        np.zeros(int(seconds * sample_rate), dtype=np.float32),
        sample_rate,
        format="WAV",
    )
    return buffer.getvalue()


def dataset(clips: int = 40, seconds: float = 15.0) -> list[tuple[bytes, str, str]]:
    data = wav_bytes(seconds)
    return [
        (data, f"clip_{i}.wav", f"Câu số {i} trong bài kiểm tra giọng nói.")
        for i in range(clips)
    ]


@pytest.fixture
def pipeline(monkeypatch):
    """Replace every heavy pipeline step; record the order they run in."""
    state = SimpleNamespace(events=[], gate=None)

    def fake_prepare(settings, job):
        state.events.append("prepare")
        if state.gate is not None:
            state.gate.wait(5.0)

    def fake_merge(settings, job):
        state.events.append("merge")
        (job.dir / "merged").mkdir(parents=True, exist_ok=True)

    def fake_register(settings, job):
        state.events.append("register")
        entry = VoiceEntry(
            id=job.id,
            label=job.name,
            kind="trained",
            device="gpu",
            model_dir=str(job.dir / "merged"),
        )
        job.voice_id = entry.id
        assert job.registry is not None
        job.registry.append(entry)

    def fake_wer(settings, job):
        state.events.append("wer")
        job.wer = 0.10
        return 0.10

    monkeypatch.setattr(train, "prepare_dataset", fake_prepare)
    monkeypatch.setattr(train, "merge_lora", fake_merge)
    monkeypatch.setattr(train, "register_voice", fake_register)
    monkeypatch.setattr(train, "wer_gate", fake_wer)
    return state


async def wait_for_job(service, job, timeout=5.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while job.state not in ("ready", "failed"):
        if loop.time() > deadline:
            raise AssertionError(f"job {job.id} stuck in {job.state}")
        await asyncio.sleep(0.02)
    return job


async def test_state_machine_reaches_ready(tmp_path, pipeline, monkeypatch):
    service, registry = make_service(tmp_path)

    async def fake_train(job):
        pipeline.events.append("training")

    monkeypatch.setattr(service, "_train_phase", fake_train)
    job = await service.submit("Giọng thử", dataset())
    await wait_for_job(service, job)
    assert job.state == "ready"
    assert pipeline.events == ["prepare", "training", "merge", "register", "wer"]
    assert job.wer == 0.10
    assert registry.get(job.id) is not None
    assert registry.get(job.id).kind == "trained"
    assert set(job.phase_seconds) >= {
        "preparing",
        "training",
        "merging",
        "registering",
        "wer_gate",
    }


async def test_dataset_clip_too_short_is_400_with_reason(tmp_path):
    service, _registry = make_service(tmp_path)
    with pytest.raises(APIError) as exc_info:
        await service.submit("X", [(wav_bytes(2.0), "a.wav", "Câu ngắn.")])
    assert exc_info.value.status_code == 400
    assert exc_info.value.code == "dataset_invalid"
    assert exc_info.value.details["clips"][0]["reason"] == "too_short"


async def test_dataset_empty_transcript_is_400(tmp_path):
    service, _registry = make_service(tmp_path)
    with pytest.raises(APIError) as exc_info:
        await service.submit("X", [(wav_bytes(), "a.wav", "   ")])
    assert exc_info.value.details["clips"][0]["reason"] == "empty_transcript"


async def test_dataset_total_out_of_range_is_400(tmp_path):
    service, _registry = make_service(tmp_path)
    # 30 clips x 15 s = 450 s, below the 10-minute floor.
    with pytest.raises(APIError) as exc_info:
        await service.submit("X", dataset(clips=30))
    assert exc_info.value.status_code == 400
    assert exc_info.value.details["reason"] == "total_out_of_range"


async def test_name_collision_is_409(tmp_path, pipeline, monkeypatch):
    service, _registry = make_service(tmp_path)
    pipeline.gate = threading.Event()

    async def fake_train(job):
        pass

    monkeypatch.setattr(service, "_train_phase", fake_train)
    first = await service.submit("Trùng", dataset())
    with pytest.raises(APIError) as exc_info:
        await service.submit("Trùng", dataset())
    assert exc_info.value.status_code == 409
    assert exc_info.value.code == "name_conflict"
    pipeline.gate.set()
    await wait_for_job(service, first)


async def test_queue_full_is_503_with_retry_after(tmp_path, pipeline, monkeypatch):
    service, _registry = make_service(tmp_path, train_max_queue=0)
    pipeline.gate = threading.Event()

    async def fake_train(job):
        pass

    monkeypatch.setattr(service, "_train_phase", fake_train)
    first = await service.submit("Đầu", dataset())
    with pytest.raises(APIError) as exc_info:
        await service.submit("Quá", dataset())
    assert exc_info.value.status_code == 503
    assert exc_info.value.code == "train_queue_full"
    assert exc_info.value.retry_after >= 1.0
    assert exc_info.value.headers()["Retry-After"] >= "1"
    pipeline.gate.set()
    await wait_for_job(service, first)


async def test_queued_job_starts_when_a_slot_frees(tmp_path, pipeline, monkeypatch):
    service, _registry = make_service(tmp_path)
    pipeline.gate = threading.Event()

    async def fake_train(job):
        pass

    monkeypatch.setattr(service, "_train_phase", fake_train)
    first = await service.submit("Một", dataset())
    second = await service.submit("Hai", dataset())
    assert second.state == "queued"
    pipeline.gate.set()
    await wait_for_job(service, first)
    await wait_for_job(service, second)
    assert first.state == "ready"
    assert second.state == "ready"


async def test_wer_gate_failure_fails_the_job_and_rolls_back(
    tmp_path, pipeline, monkeypatch
):
    service, registry = make_service(tmp_path)

    async def fake_train(job):
        pass

    def bad_wer(settings, job):
        job.wer = 0.55
        return 0.55

    monkeypatch.setattr(service, "_train_phase", fake_train)
    monkeypatch.setattr(train, "wer_gate", bad_wer)
    job = await service.submit("Xấu", dataset())
    await wait_for_job(service, job)
    assert job.state == "failed"
    assert job.reason == "wer_gate"
    # The registration step ran, then the gate rolled it back.
    assert registry.get(job.id) is None


async def test_oom_failure(tmp_path, pipeline, monkeypatch):
    service, _registry = make_service(tmp_path)

    async def fake_train(job):
        raise train._OOM("CUDA out of memory")

    monkeypatch.setattr(service, "_train_phase", fake_train)
    job = await service.submit("OOM", dataset())
    await wait_for_job(service, job)
    assert job.state == "failed"
    assert job.reason == "oom"


async def test_cancel_terminates_and_cleans(tmp_path, pipeline, monkeypatch):
    service, _registry = make_service(tmp_path)
    pipeline.gate = threading.Event()

    async def fake_train(job):
        pass

    monkeypatch.setattr(service, "_train_phase", fake_train)
    job = await service.submit("Hủy", dataset())
    await asyncio.sleep(0.05)
    result = await service.cancel(job.id)
    assert result.state == "failed"
    assert result.reason == "cancelled"
    assert not job.dir.exists()
    pipeline.gate.set()


async def test_metrics_and_prometheus(tmp_path, pipeline, monkeypatch):
    service, _registry = make_service(tmp_path)

    async def fake_train(job):
        pass

    monkeypatch.setattr(service, "_train_phase", fake_train)
    job = await service.submit("Đo", dataset())
    await wait_for_job(service, job)
    metrics = service.metrics()
    assert metrics["train_jobs_total"]["ready"] == 1
    assert metrics["train_queue"] == 0
    body = service.prometheus()
    assert 'vieNeu_train_jobs_total{state="ready"} 1' in body
    assert "vieNeu_train_seconds" in body
    assert "vieNeu_train_queue" in body
