"""OpenAI-compatible Vietnamese TTS server on VieNeu-TTS v3 Turbo.

The app is assembled here from two router groups (VoiceStudio style):

* :mod:`app.routers.openai_compat` — ``POST /v1/audio/speech`` (batch, SSE,
  raw binary), the WebSocket ``/v1/audio/speech/ws``, and ``/v1/models``.
* :mod:`app.routers.product` — voices, training, config, health probes,
  metrics, the activity log and the ``/ui`` page.

Everything else lives here: the GPUStack proxy-prefix middleware, request
tracing spans, the OpenAI error envelope handlers, the event-loop stall
monitor, and the SQLite store wiring. Errors always use the envelope
``{"error":{"message","type","param","code"}}``; every 503 carries
``Retry-After``.

The engine, registry and training service are injected, so tests build the
whole app with fake decoder and phonemizer doubles.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.middleware.cors import CORSMiddleware
from starlette.staticfiles import StaticFiles

from . import __version__
from .audio import AudioError
from .config import RuntimeConfig, Settings
from .engine import EngineError, TTSEngine
from .logs import install_json_logging
from .routers import openai_compat, product
from .routers.context import RouterContext
from .schemas import APIError
from .store import Store
from .train import TrainingService
from .voices import VoiceError

logger = logging.getLogger("vieneu_server.api")


class _GenericProxyPrefix:
    """Strip GPUStack's ``/model/proxy/<route>/`` prefix from the path.

    The Generic Proxy forwards ``/model/proxy/<route_id>/<upstream-path>``
    verbatim. Stripping the prefix here means every route — HTTP and
    WebSocket — answers the same with or without it, so no path depends on
    the prefix.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] in ("http", "websocket"):
            path: str = scope.get("path", "")
            if path.startswith("/model/proxy/"):
                parts = path.split("/", 4)
                if len(parts) == 5 and parts[4]:
                    scope = dict(scope)
                    scope["path"] = "/" + parts[4]
                    root = scope.get("root_path", "") or ""
                    scope["root_path"] = f"{root}/model/proxy/{parts[3]}"
        await self.app(scope, receive, send)


try:  # opentelemetry is optional: the server traces without it.
    from opentelemetry import trace as _otel_trace

    _otel_tracer = _otel_trace.get_tracer("vieneu-tts-server")
except ImportError:  # pragma: no cover - depends on the deployment
    _otel_tracer = None


def _start_span(request: Request, request_id: str) -> tuple[Any, str]:
    """Open a tracing span for one request; return ``(span, span_id)``.

    ``span`` is ``None`` without opentelemetry; the span id then correlates
    the start and end log lines instead.
    """
    if _otel_tracer is not None:
        span = _otel_tracer.start_span(
            f"{request.method} {request.url.path}",
            attributes={
                "http.request.method": request.method,
                "url.path": request.url.path,
                "vieneu.request_id": request_id,
            },
        )
        return span, format(span.get_span_context().span_id, "016x")
    return None, uuid.uuid4().hex[:16]


def _end_span(span: Any) -> None:
    """Close the span opened by :func:`_start_span` (no-op without otel)."""
    if span is not None:  # pragma: no cover - depends on the deployment
        span.end()


def create_app(
    settings: Settings | None = None,
    *,
    runtime: RuntimeConfig | None = None,
    engine: TTSEngine | None = None,
    trainer: TrainingService | None = None,
    store: Any | None = None,
) -> FastAPI:
    """Build the FastAPI app. Every dependency is injectable for tests."""
    settings = settings or Settings.from_env()
    runtime = runtime or RuntimeConfig.from_settings(settings)
    if engine is None:
        store = store or Store(settings.db_path)
        engine = TTSEngine(settings, runtime=runtime, store=store)
        # One-time migration: the legacy JSON registry moves into SQLite and
        # the file is dropped; then the registry re-reads its new source.
        engine.registry.migrate_json()
        engine.registry.reload()
    trainer = trainer or TrainingService(
        settings, engine.registry, engine=engine, runtime=runtime, store=store
    )
    if trainer.store is not None:
        trainer.recover()

    ctx = RouterContext(
        settings=settings,
        runtime=runtime,
        engine=engine,
        trainer=trainer,
        version=__version__,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if settings.log_json:
            install_json_logging(settings.log_level)
        logger.info(
            "vieneu-tts-server %s starting: model=%s device=%s precision=%s "
            "port=%s api_key=%s watermark=%s",
            __version__,
            settings.model_path,
            settings.device or "auto",
            settings.precision,
            settings.port,
            "set" if settings.api_key else "off",
            settings.watermark,
        )
        if settings.preload:
            # Synchronous load: the port opens only after the model is loaded
            # and warm, so there is no 503 model_loading window. Runs off the
            # event loop; a failed load is recorded on the engine (synthesis
            # then sheds 503 model_unavailable) and does not stop startup.
            try:
                await asyncio.to_thread(engine.load)
            except EngineError:
                logger.exception("model load failed; serving model-free routes")
        stall_task = asyncio.create_task(_stall_monitor())
        yield
        stall_task.cancel()
        engine.begin_shutdown()
        await trainer.cancel_all()

    async def _stall_monitor() -> None:
        """Log when the asyncio event loop blocks past the threshold."""
        loop = asyncio.get_running_loop()
        while True:
            before = loop.time()
            await asyncio.sleep(1.0)
            lag = loop.time() - before - 1.0
            if lag > settings.loop_stall_threshold:
                engine.record_loop_stall(lag)
                logger.warning(
                    "event loop stalled for %.3fs (threshold %.3fs)",
                    lag,
                    settings.loop_stall_threshold,
                    extra={"state": "loop_stall"},
                )

    app = FastAPI(
        title="vieneu-tts-server",
        version=__version__,
        description="OpenAI-compatible Vietnamese TTS on VieNeu-TTS v3 Turbo",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Cache", "X-Sample-Rate", "X-Request-Id", "Retry-After"],
    )

    # -- middleware and error envelopes ---------------------------------------

    @app.middleware("http")
    async def request_id(request: Request, call_next):  # type: ignore[no-untyped-def]
        request_id = uuid.uuid4().hex[:12]
        # Lightweight tracing span: opentelemetry when installed, otherwise a
        # span id that correlates the start and end log lines.
        span, span_id = _start_span(request, request_id)
        started = time.perf_counter()
        response = await call_next(request)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        response.headers["X-Request-Id"] = request_id
        response.headers["X-Span-Id"] = span_id
        ctx.record_activity(
            {
                "kind": "request",
                "request_id": request_id,
                "span_id": span_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "latency_ms": latency_ms,
            }
        )
        logger.info(
            "%s %s -> %d",
            request.method,
            request.url.path,
            response.status_code,
            extra={
                "request_id": request_id,
                "span_id": span_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "latency_ms": latency_ms,
            },
        )
        _end_span(span)
        return response

    @app.exception_handler(APIError)
    async def api_error_handler(_request: Request, exc: APIError) -> JSONResponse:
        return JSONResponse(
            exc.payload(), status_code=exc.status_code, headers=exc.headers()
        )

    @app.exception_handler(RequestValidationError)
    async def validation_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = exc.errors()
        first = errors[0] if errors else {}
        loc = ".".join(str(part) for part in first.get("loc", ())) or None
        return JSONResponse(
            {
                "error": {
                    "message": first.get("msg", str(exc)),
                    "type": "invalid_request_error",
                    "param": loc,
                    "code": "invalid_request",
                }
            },
            status_code=422,
        )

    @app.exception_handler(VoiceError)
    async def voice_error_handler(_request: Request, exc: VoiceError) -> JSONResponse:
        return JSONResponse(
            {
                "error": {
                    "message": str(exc),
                    "type": "invalid_request_error",
                    "param": "voice",
                    "code": "invalid_voice",
                }
            },
            status_code=400,
        )

    @app.exception_handler(AudioError)
    async def audio_error_handler(_request: Request, exc: AudioError) -> JSONResponse:
        return JSONResponse(
            {
                "error": {
                    "message": str(exc),
                    "type": "server_error",
                    "param": None,
                    "code": "encoding_failed",
                }
            },
            status_code=500,
        )

    @app.exception_handler(Exception)
    async def unhandled_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled error")
        return JSONResponse(
            {
                "error": {
                    "message": f"{type(exc).__name__}: {exc}",
                    "type": "server_error",
                    "param": None,
                    "code": "internal",
                }
            },
            status_code=500,
        )

    # -- routers ----------------------------------------------------------------

    app.include_router(openai_compat.build_router(ctx))
    app.include_router(product.build_router(ctx))

    # The /ui page's static assets.
    app.mount(
        "/ui/static",
        StaticFiles(directory=Path(__file__).parent / "static"),
        name="ui-static",
    )

    app.state.settings = settings
    app.state.runtime = runtime
    app.state.engine = engine
    app.state.trainer = trainer
    app.state.context = ctx
    # Outermost middleware: the proxy prefix is stripped before anything else
    # sees the request, so every route works verbatim under it.
    app.add_middleware(_GenericProxyPrefix)
    return app


#: Module-level app for ``uvicorn app.server:app`` — the run_command in
#: ``deploy/gpustack-backend.yaml``. Settings come from the environment, so
#: GPUStack's ``{{port}}`` and ``VIENEU_REPO`` land here without extra flags.
app = create_app()
