"""The OpenAI-compatible router: speech, WebSocket streaming, model list.

These are the routes an OpenAI SDK client or the GPUStack Generic Proxy
hits. Everything here is byte-compatible with the pre-split server: same
request fields, same SSE events, same WebSocket protocol, same error
envelope.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, Request, WebSocket
from fastapi.responses import Response, StreamingResponse
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from ..audio import (
    FORMAT_MIMES,
    base64_chunk,
    encode,
    encode_stream_chunk,
    stream_prefix,
    streaming_mime,
    to_pcm16le,
    wav_streaming_header,
)
from ..cache import CacheKey
from ..engine import TTSEngine
from ..schemas import APIError, SpeechRequest
from ..security import check_reference, ref_fingerprint
from .context import RouterContext, check_auth, check_model, pace

logger = logging.getLogger("vieneu_server.openai_compat")

#: WebSocket formats that need the persistent ffmpeg encoder.
_WS_LOSSY_FORMATS = ("mp3", "aac", "opus")

#: A boundary-less WebSocket buffer is flushed once it grows past this.
_WS_MAX_BUFFER_CHARS = 400

_WS_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+|(?<=[.!?…])$|\n+")


def build_router(ctx: RouterContext) -> APIRouter:
    router = APIRouter()
    settings, runtime, engine = ctx.settings, ctx.runtime, ctx.engine

    @router.get("/v1/models")
    async def models() -> dict[str, Any]:
        # GPUStack health-checks this path by default: 503 while the model
        # loads, 200 once it is ready. The list carries the served name plus
        # every alias a client or the Generic Proxy may send.
        if not engine.is_ready:
            raise APIError(
                "the model is still loading",
                status_code=503,
                code="model_loading",
                retry_after=2.0,
            )
        created = int(time.time())
        names = [settings.served_model_name, "tts-1", "tts-1-hd"]
        basename = Path(settings.model_path).name
        if basename:
            names.append(basename)
        if settings.route_name:
            names.append(settings.route_name)
        seen: set[str] = set()
        data = []
        for name in names:
            if name in seen:
                continue
            seen.add(name)
            data.append(
                {
                    "id": name,
                    "object": "model",
                    "created": created,
                    "owned_by": "local",
                    "language": "vi",
                    "sample_rate": engine.sample_rate,
                    "voices": len(engine.registry.entries()),
                }
            )
        return {"object": "list", "data": data}

    @router.post("/v1/audio/speech")
    async def speech(request: SpeechRequest, http: Request) -> Response:
        check_auth(http, settings)
        check_model(request.model, settings)
        request.check_limits(settings)
        entry = engine.resolve_voice(request.voice)
        speed = pace(request.speed, runtime)
        fmt = request.response_format
        reference = request.reference_audio
        language = request.language or "vi"
        check_reference(reference, ctx.data_root)

        if not request.stream:
            key = CacheKey(
                text=request.input,
                voice=entry.id,
                speed=speed,
                fmt=fmt,
                sample_rate=engine.sample_rate,
                ref_fingerprint=await run_in_threadpool(
                    ref_fingerprint, reference, entry.id
                ),
                language=language,
            )
            cached = engine.cache_get(key)
            if cached is not None:
                return Response(
                    cached,
                    media_type=FORMAT_MIMES[fmt],
                    headers={
                        "X-Cache": "HIT",
                        "X-Sample-Rate": str(engine.sample_rate),
                    },
                )
            started = time.perf_counter()
            audio = await run_in_threadpool(
                engine.synthesize,
                request.input,
                voice=entry.id,
                speed=speed,
                language=language,
                reference_audio=reference,
            )
            synth_seconds = time.perf_counter() - started
            audio_seconds = len(audio) / engine.sample_rate
            rtf = synth_seconds / audio_seconds if audio_seconds else None
            logger.info(
                "synthesize",
                extra={
                    "voice": entry.id,
                    "latency_ms": round(synth_seconds * 1000, 2),
                    # Offline path: the first chunk is the whole response.
                    "ttfa_ms": round(synth_seconds * 1000, 2),
                    "rtf": round(rtf, 4) if rtf is not None else None,
                    "state": "done",
                },
            )
            data = await run_in_threadpool(encode, audio, fmt, engine.sample_rate)
            engine.cache_put(key, data)
            return Response(
                data,
                media_type=FORMAT_MIMES[fmt],
                headers={"X-Cache": "MISS", "X-Sample-Rate": str(engine.sample_rate)},
            )

        stream_format = request.stream_format or "audio"
        if stream_format == "sse":
            return await _sse_response(
                ctx, request, entry.id, speed, language, reference
            )
        return await _binary_stream_response(
            ctx, request, entry.id, speed, language, reference, fmt
        )

    @router.websocket("/v1/audio/speech/ws")
    async def speech_ws(ws: WebSocket) -> None:
        key = (ws.query_params.get("api_key") or "").strip()
        if not key:
            header = ws.headers.get("authorization") or ""
            key = (
                header[7:].strip()
                if header.lower().startswith("bearer ")
                else header.strip()
            )
        if settings.api_key and key != settings.api_key:
            await ws.close(code=1008)
            return
        await ws.accept()
        session = _WsSession(ws, settings, runtime, engine)
        await session.run()

    return router


async def _sse_response(
    ctx: RouterContext,
    request: SpeechRequest,
    voice_id: str,
    speed: float,
    language: str,
    reference: str | None,
) -> StreamingResponse:
    engine = ctx.engine
    iterator = iterate_in_threadpool(
        engine.stream(
            request.input,
            voice=voice_id,
            speed=speed,
            language=language,
            reference_audio=reference,
            streaming=True,
        )
    )
    # Prime the first chunk outside the response so voice, device and
    # queue errors still render as a JSON envelope with a real status.
    started = time.perf_counter()
    first = await _first_chunk(iterator)
    ttfa_ms = round((time.perf_counter() - started) * 1000, 2)
    logger.info(
        "stream first chunk",
        extra={"voice": voice_id, "ttfa_ms": ttfa_ms, "state": "first_chunk"},
    )

    async def events() -> AsyncIterator[bytes]:
        if first is not None:
            yield _sse_delta(first)
        async for item in _keepalive(iterator, ctx.settings.keepalive_seconds):
            if isinstance(item, bytes):
                yield item  # a keepalive comment, passed through raw
            else:
                yield _sse_delta(item)
        yield (
            "event: speech.audio.done\n"
            f'data: {{"type": "speech.audio.done", "sample_rate": {engine.sample_rate}}}\n\n'
        ).encode()
        yield b"data: [DONE]\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "X-Accel-Buffering": "no",
            "Cache-Control": "no-cache",
            "X-Sample-Rate": str(engine.sample_rate),
        },
    )


async def _keepalive(iterator: Any, keepalive_seconds: float) -> AsyncIterator[Any]:
    """Yield engine chunks, injecting an SSE comment whenever idle.

    Idle proxies drop silent connections; a ``: keepalive`` comment every
    ``keepalive_seconds`` keeps them alive without touching the audio. The
    pending ``__anext__`` is never cancelled on timeout, so no chunk is
    ever lost between keepalives.
    """
    pending: asyncio.Future | None = None
    while True:
        if pending is None:
            pending = asyncio.ensure_future(iterator.__anext__())
        _done, _pending = await asyncio.wait({pending}, timeout=keepalive_seconds)
        if not _done:
            yield b": keepalive\n\n"
            continue
        task, pending = pending, None
        try:
            yield task.result()
        except StopAsyncIteration:
            return


async def _binary_stream_response(
    ctx: RouterContext,
    request: SpeechRequest,
    voice_id: str,
    speed: float,
    language: str,
    reference: str | None,
    fmt: str,
) -> StreamingResponse:
    engine = ctx.engine
    # HTTP streaming cannot re-encode per chunk: the encoder would reset
    # at every boundary. Lossy requests are forced to WAV (sentinel
    # header); pcm streams headerless.
    stream_fmt = fmt if fmt in ("wav", "pcm") else "wav"
    iterator = iterate_in_threadpool(
        engine.stream(
            request.input,
            voice=voice_id,
            speed=speed,
            language=language,
            reference_audio=reference,
            streaming=True,
        )
    )
    started = time.perf_counter()
    first = await _first_chunk(iterator)
    logger.info(
        "stream first chunk",
        extra={
            "voice": voice_id,
            "ttfa_ms": round((time.perf_counter() - started) * 1000, 2),
            "state": "first_chunk",
        },
    )

    async def chunks() -> AsyncIterator[bytes]:
        if stream_fmt == "wav":
            yield stream_prefix("wav", engine.sample_rate)
        if first is not None:
            yield encode_stream_chunk(first, stream_fmt, engine.sample_rate)
        async for chunk in iterator:
            yield encode_stream_chunk(chunk, stream_fmt, engine.sample_rate)

    return StreamingResponse(
        chunks(),
        media_type=streaming_mime(stream_fmt),
        headers={"X-Sample-Rate": str(engine.sample_rate)},
    )


async def _first_chunk(iterator: Any) -> np.ndarray | None:
    try:
        return await iterator.__anext__()
    except StopAsyncIteration:
        return None


def _sse_delta(chunk: np.ndarray) -> bytes:
    payload = json.dumps(
        {"type": "speech.audio.delta", "audio": base64_chunk(to_pcm16le(chunk))}
    )
    return f"event: speech.audio.delta\ndata: {payload}\n\n".encode()


class _WsSession:
    """One WebSocket connection: clause accumulator, one job at a time.

    Client messages: ``start``, ``append``, ``flush``, ``cancel`` (barge-in),
    ``end``. Server messages: ``ready``, ``speech.audio.delta``,
    ``speech.audio.done``, ``error``, ``closed``. Appended text waits in a
    buffer until a sentence terminator appears; then the text up to that
    terminator leaves as one engine request. ``flush`` pushes the buffer out
    immediately, and a buffer without any terminator is flushed once it grows
    past 400 characters. One active job per session keeps audio ordered.
    """

    def __init__(
        self,
        ws: WebSocket,
        settings: Any,
        runtime: Any,
        engine: TTSEngine,
    ) -> None:
        self.ws = ws
        self.settings = settings
        self.runtime = runtime
        self.engine = engine
        self.voice_id: str | None = None
        self.speed = 1.0
        self.fmt = "pcm"
        self.encoder: Any = None
        self.buffer = ""
        self.textq: asyncio.Queue[str] = asyncio.Queue()
        self.outq: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.job: asyncio.Task | None = None
        self.ending = False
        self.closed = False
        self._header_sent = False

    async def run(self) -> None:
        sender = asyncio.create_task(self._sender())
        worker = asyncio.create_task(self._worker())
        try:
            while not self.closed:
                message = await self.ws.receive_text()
                try:
                    payload = json.loads(message)
                except json.JSONDecodeError:
                    await self._send_error(
                        "message is not valid JSON", "invalid_message"
                    )
                    continue
                await self._handle(payload)
                if self.ending:
                    # "end": stop reading, let the worker drain, then close.
                    break
        except Exception:  # WebSocketDisconnect and friends
            pass
        finally:
            self.ending = True
            # Let the worker drain what is queued, then close everything.
            await worker
            await self._close_encoder()
            await self.outq.put({"type": "closed"})
            await sender
            with contextlib.suppress(Exception):  # pragma: no cover - already gone
                await self.ws.close()

    async def _handle(self, payload: dict[str, Any]) -> None:
        kind = payload.get("type")
        if kind == "start":
            await self._start(payload)
        elif kind == "append":
            self._append(str(payload.get("text") or ""))
        elif kind == "flush":
            self._flush()
        elif kind == "cancel":
            await self._cancel()
        elif kind == "end":
            self.ending = True
        else:
            await self._send_error(f"unknown message type {kind!r}", "invalid_message")

    async def _start(self, payload: dict[str, Any]) -> None:
        try:
            entry = self.engine.resolve_voice(payload.get("voice"))
        except APIError as exc:
            await self._send_error(exc.message, exc.code or "invalid_voice")
            return
        self.voice_id = entry.id
        self.speed = pace(float(payload.get("speed") or 1.0), self.runtime)
        self.fmt = str(payload.get("response_format") or "pcm").lower()
        if self.fmt in _WS_LOSSY_FORMATS:
            from ..audio import FfmpegStreamEncoder

            self.encoder = FfmpegStreamEncoder(self.fmt, self.engine.sample_rate)
        await self.outq.put({"type": "ready", "voice": entry.id, "format": self.fmt})

    def _append(self, text: str) -> None:
        if not text:
            return
        self.buffer += text
        while True:
            match = None
            for candidate in _WS_SENTENCE_END.finditer(self.buffer):
                match = candidate
            if match is None:
                break
            head = self.buffer[: match.end()].strip()
            self.buffer = self.buffer[match.end() :].strip()
            if head:
                self.textq.put_nowait(head)
        if len(self.buffer) > _WS_MAX_BUFFER_CHARS:
            self._flush()

    def _flush(self) -> None:
        head = self.buffer.strip()
        self.buffer = ""
        if head:
            self.textq.put_nowait(head)

    async def _cancel(self) -> None:
        """Barge-in: drop the running job and everything still queued."""
        job = self.job
        if job is not None and not job.done():
            job.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await job
        while not self.textq.empty():
            try:
                self.textq.get_nowait()
            except asyncio.QueueEmpty:
                break
        self.buffer = ""

    async def _worker(self) -> None:
        while True:
            if self.ending and self.textq.empty():
                return
            try:
                text = await asyncio.wait_for(self.textq.get(), timeout=0.25)
            except TimeoutError:
                continue
            self.job = asyncio.create_task(self._run_text(text))
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self.job
            self.job = None

    async def _run_text(self, text: str) -> None:
        try:
            iterator = iterate_in_threadpool(
                self.engine.stream(
                    text,
                    voice=self.voice_id,
                    speed=self.speed,
                    streaming=True,
                )
            )
            async for chunk in iterator:
                pcm = to_pcm16le(chunk)
                if self.encoder is not None:
                    data = await run_in_threadpool(self.encoder.write, pcm)
                elif self.fmt != "pcm" and not self._header_sent:
                    # Only the wav path gets the sentinel header; pcm is
                    # headerless raw PCM16LE and never carries one.
                    data = wav_streaming_header(self.engine.sample_rate) + pcm
                    self._header_sent = True
                else:
                    data = pcm
                if data:
                    await self.outq.put(
                        {
                            "type": "speech.audio.delta",
                            "audio": base64_chunk(data),
                            "format": self.fmt,
                        }
                    )
            await self.outq.put({"type": "speech.audio.done"})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self.outq.put(
                {"type": "error", "message": str(exc), "code": "synthesis_failed"}
            )

    async def _close_encoder(self) -> None:
        if self.encoder is None:
            return
        encoder, self.encoder = self.encoder, None
        tail = await run_in_threadpool(encoder.close)
        if tail:
            await self.outq.put(
                {
                    "type": "speech.audio.delta",
                    "audio": base64_chunk(tail),
                    "format": self.fmt,
                }
            )

    async def _sender(self) -> None:
        while True:
            try:
                message = await asyncio.wait_for(
                    self.outq.get(), timeout=self.settings.keepalive_seconds
                )
            except TimeoutError:
                # Idle proxy keepalive: a typed message, not a frame ping, so
                # JSON-only clients see it too. Sent only while a job is
                # decoding — once synthesis is done the session goes straight
                # to ``closed`` with no heartbeat in between.
                if self.job is not None and not self.job.done():
                    try:
                        await self.ws.send_json({"type": "keepalive"})
                    except Exception:  # pragma: no cover - client gone
                        return
                continue
            if message.get("type") == "closed":
                # The close sentinel goes to the client first, then ends the
                # sender: the session must observe "closed", not just a
                # WebSocket close frame.
                with contextlib.suppress(Exception):  # pragma: no cover - client gone
                    await self.ws.send_json(message)
                return
            try:
                await self.ws.send_json(message)
            except Exception:  # pragma: no cover - client gone
                return

    async def _send_error(self, message: str, code: str) -> None:
        await self.outq.put({"type": "error", "message": message, "code": code})
