"""The product routers: voices, training, config, health, metrics, activity, UI.

These are the routes the server owns beyond the OpenAI surface. Same routes
and behaviour as the pre-split server; they are grouped here so the
OpenAI-compatible router stays focused on what external clients call.
"""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import PlainTextResponse, Response

from ..config import HOT_SWAPPABLE, REQUIRES_RELOAD
from ..security import check_total_bytes, read_upload_capped
from .context import RouterContext, check_auth

logger = logging.getLogger("vieneu_server.product")


def build_router(ctx: RouterContext) -> APIRouter:
    router = APIRouter()
    settings, runtime, engine, trainer = (
        ctx.settings,
        ctx.runtime,
        ctx.engine,
        ctx.trainer,
    )

    # -- probes ----------------------------------------------------------------

    @router.get("/health")
    async def health() -> dict[str, Any]:
        if engine.is_ready:
            status = "ok"
        elif engine.is_loading or not engine.is_loaded:
            status = "loading"
        else:
            status = "error"
        return {
            "status": status,
            "engine": "vieneu-v3-turbo",
            "model": settings.served_model_name,
            "loaded": engine.is_loaded,
            "loading": engine.is_loading,
            "device": engine.device,
            "voices": len(engine.registry.entries()),
            "version": ctx.version,
            "error": engine.load_error,
        }

    @router.get("/ready")
    async def ready() -> dict[str, Any]:
        if not engine.is_ready:
            from ..schemas import APIError

            raise APIError(
                "the model is not ready yet",
                status_code=503,
                code="model_loading",
                retry_after=2.0,
            )
        return {
            "ready": True,
            "model": settings.served_model_name,
            "device": engine.device,
        }

    @router.get("/live")
    async def live() -> dict[str, bool]:
        return {"live": True}

    # -- voices ----------------------------------------------------------------

    @router.get("/v1/voices")
    @router.get("/v1/audio/voices")
    async def voices() -> dict[str, Any]:
        return {"object": "list", "data": engine.registry.catalogue()}

    # -- activity log and the web UI -------------------------------------------

    @router.get("/v1/activity")
    async def activity_log(request: Request) -> dict[str, Any]:
        check_auth(request, settings)
        return {"events": list(ctx.activity)}

    @router.get("/ui", include_in_schema=False)
    async def ui() -> Response:
        page = (
            Path(__file__).resolve().parents[1] / "static" / "index.html"
        ).read_text(encoding="utf-8")
        return Response(page, media_type="text/html")

    # -- dynamic config ----------------------------------------------------------

    @router.get("/v1/config")
    async def get_config(request: Request) -> dict[str, Any]:
        check_auth(request, settings)
        snapshot = runtime.snapshot()
        snapshot["hot_swappable"] = list(HOT_SWAPPABLE)
        snapshot["requires_reload"] = list(REQUIRES_RELOAD)
        return snapshot

    @router.patch("/v1/config")
    async def patch_config(request: Request) -> dict[str, Any]:
        from ..schemas import APIError

        check_auth(request, settings)
        try:
            updates = await request.json()
        except json.JSONDecodeError as exc:
            raise APIError(
                "body must be a JSON object of tunables",
                status_code=400,
                code="invalid_config",
                param="config",
            ) from exc
        if not isinstance(updates, dict):
            raise APIError(
                "body must be a JSON object of tunables",
                status_code=400,
                code="invalid_config",
                param="config",
            )
        # Same lock pair as the registry hot reload: a request never sees a
        # half-applied world.
        with engine.registry.lock, runtime.lock:
            try:
                snapshot = runtime.apply(updates)
            except ValueError as exc:
                raise APIError(
                    str(exc), status_code=400, code="invalid_config", param="config"
                ) from exc
            engine.registry.reload()
            engine.apply_config(updates)
        return snapshot

    # -- voice training -------------------------------------------------------------

    @router.post("/v1/voices/train")
    async def train_submit(request: Request) -> dict[str, Any]:
        from ..schemas import APIError

        check_auth(request, settings)
        clips = await _parse_train_upload(request)
        name = str(getattr(request.state, "train_name", "") or "")
        if not name:
            raise APIError(
                "name must not be empty",
                status_code=400,
                code="dataset_invalid",
                param="name",
            )
        job = await trainer.submit(name, clips)
        return job.view()

    @router.get("/v1/voices/train")
    async def train_list(request: Request) -> dict[str, Any]:
        check_auth(request, settings)
        return {"jobs": [job.view() for job in trainer.jobs()]}

    @router.get("/v1/voices/train/{job_id}")
    async def train_get(job_id: str, request: Request) -> dict[str, Any]:
        from ..schemas import APIError

        check_auth(request, settings)
        job = trainer.get(job_id)
        if job is None:
            raise APIError(f"unknown training job {job_id!r}", status_code=404)
        return job.view()

    @router.delete("/v1/voices/train/{job_id}")
    async def train_cancel(job_id: str, request: Request) -> dict[str, Any]:
        check_auth(request, settings)
        job = await trainer.cancel(job_id)
        return job.view()

    # -- metrics ----------------------------------------------------------------------

    @router.get("/metrics")
    async def metrics() -> dict[str, Any]:
        return {"engine": engine.metrics(), "train": trainer.metrics()}

    @router.get("/metrics/prometheus")
    async def metrics_prometheus() -> PlainTextResponse:
        body = engine.prometheus() + trainer.prometheus()
        return PlainTextResponse(body, media_type="text/plain; version=0.0.4")

    return router


async def _parse_train_upload(request: Request) -> list[tuple[bytes, str, str]]:
    """Clips as ``(audio_bytes, filename, transcript)`` from multipart or JSON.

    Multipart clips are read through a streaming byte cap: a clip over
    ``train_clip_max_bytes`` or a total over ``train_total_max_bytes``
    aborts with 413 before the rest of the body is read.
    """
    settings = request.app.state.settings
    content_type = request.headers.get("content-type", "")
    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        request.state.train_name = str(form.get("name") or "")
        files = [item for item in form.getlist("files") if hasattr(item, "filename")]
        transcripts = str(form.get("transcripts") or "").splitlines()
        clips: list[tuple[bytes, str, str]] = []
        total = 0
        for index, upload in enumerate(files):
            text = form.get(f"text_{index}")
            if text is None and index < len(transcripts):
                text = transcripts[index]
            data = await read_upload_capped(
                upload, settings.train_clip_max_bytes, f"clip {index}"
            )
            total += len(data)
            check_total_bytes(total, settings.train_total_max_bytes)
            clips.append(
                (
                    data,
                    upload.filename or f"clip_{index}.wav",
                    str(text or ""),
                )
            )
        return clips
    body = await request.json()
    request.state.train_name = str(body.get("name") or "")
    clips = []
    for index, clip in enumerate(body.get("clips") or []):
        data = base64.b64decode(clip.get("file_b64", ""))
        filename = clip.get("file") or f"clip_{index}.wav"
        clips.append((data, filename, str(clip.get("text") or "")))
    return clips
