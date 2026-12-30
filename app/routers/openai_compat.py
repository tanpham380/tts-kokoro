"""The OpenAI-compatible router: speech, WebSocket streaming, model list.

These are the routes an OpenAI SDK client or the GPUStack Generic Proxy
hits. The HTTP surface carries only OpenAI-standard fields (plus the two
documented server extensions ``stream``/``stream_format`` and
``reference_audio``). The WebSocket follows the Realtime-style protocol:
the server announces its configuration with ``session.created``, the client
negotiates per-session parameters with ``session.update``, and the server
confirms the effective configuration with ``session.updated`` — config is
exchanged automatically, never patched by hand.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
import uuid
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
    resample_rate,
    stream_prefix,
    streaming_mime,
    to_pcm16le,
    wav_streaming_header,
)
from ..backends.vieneu import clause_end, sentence_end_positions
from ..cache import CacheKey
from ..config import (
    DEFAULT_TEMPERATURE,
    RESPONSE_FORMATS,
    SAMPLE_RATES,
    SPEED_MAX,
    SPEED_MIN,
    TEMPERATURE_MAX,
    TEMPERATURE_MIN,
)
from ..engine import TTSEngine
from ..schemas import APIError, SpeechRequest
from ..security import check_reference, ref_fingerprint
from .context import RouterContext, check_auth, check_model, pace

logger = logging.getLogger("vieneu_server.openai_compat")

#: WebSocket formats that need the persistent ffmpeg encoder.
_WS_LOSSY_FORMATS = ("mp3", "aac", "opus")

#: A boundary-less WebSocket buffer is flushed once it grows past this.
_WS_MAX_BUFFER_CHARS = 400

#: A turn's first clause leaves early once the buffer holds at least this
#: many words (or characters) and hits a clause boundary.
_WS_FIRST_CLAUSE_WORDS = 6
_WS_FIRST_CLAUSE_CHARS = 30


def build_router(ctx: RouterContext) -> APIRouter:
    router = APIRouter()
    settings, runtime, engine = ctx.settings, ctx.runtime, ctx.engine
    #: Live WebSocket sessions, capped by ``MAX_WS_SESSIONS``.
    ws_active = 0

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
        speed = pace(request.speed)
        fmt = request.response_format
        reference = request.reference_audio
        out_rate = request.sample_rate or engine.sample_rate
        temp = (
            request.temperature
            if request.temperature is not None
            else DEFAULT_TEMPERATURE
        )
        check_reference(reference, ctx.data_root)

        # The OpenAI Audio API replaces ``stream: true`` with
        # ``stream_format``: either field turns streaming on.
        streaming = bool(request.stream) or request.stream_format is not None
        if not streaming:
            key = CacheKey(
                text=request.input,
                voice=entry.id,
                speed=speed,
                fmt=fmt,
                sample_rate=out_rate,
                temperature=temp,
                ref_fingerprint=await run_in_threadpool(
                    ref_fingerprint, reference, entry.id
                ),
            )
            cached = engine.cache_get(key)
            if cached is not None:
                return Response(
                    cached,
                    media_type=FORMAT_MIMES[fmt],
                    headers={
                        "X-Cache": "HIT",
                        "X-Sample-Rate": str(out_rate),
                    },
                )
            started = time.perf_counter()
            audio = await run_in_threadpool(
                engine.synthesize,
                request.input,
                voice=entry.id,
                speed=speed,
                reference_audio=reference,
                temperature=request.temperature,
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
            audio = resample_rate(audio, engine.sample_rate, out_rate)
            data = await run_in_threadpool(encode, audio, fmt, out_rate)
            engine.cache_put(key, data)
            return Response(
                data,
                media_type=FORMAT_MIMES[fmt],
                headers={"X-Cache": "MISS", "X-Sample-Rate": str(out_rate)},
            )

        stream_format = request.stream_format or "audio"
        if stream_format == "sse":
            return await _sse_response(
                ctx, request, entry.id, speed, reference, out_rate, temp
            )
        return await _binary_stream_response(
            ctx, request, entry.id, speed, reference, fmt, out_rate, temp
        )

    @router.websocket("/v1/audio/speech/ws")
    @router.websocket("/v1/realtime")
    async def speech_ws(ws: WebSocket) -> None:
        # Two paths, one session: /v1/realtime is the OpenAI Realtime standard
        # path (GPUStack Generic Proxy forwards it verbatim under
        # /model/proxy/<route>/), /v1/audio/speech/ws is the historical alias.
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
        nonlocal ws_active
        if ws_active >= settings.max_ws_sessions:
            await ws.send_json(
                {
                    "type": "error",
                    "message": "too many sessions",
                    "code": "too_many_sessions",
                }
            )
            await ws.close(code=1013)
            return
        ws_active += 1
        try:
            session = _WsSession(ws, settings, runtime, engine)
            await session.run()
        finally:
            ws_active -= 1

    return router


async def _sse_response(
    ctx: RouterContext,
    request: SpeechRequest,
    voice_id: str,
    speed: float,
    reference: str | None,
    out_rate: int,
    temperature: float = DEFAULT_TEMPERATURE,
) -> StreamingResponse:
    engine = ctx.engine
    iterator = iterate_in_threadpool(
        engine.stream(
            request.input,
            voice=voice_id,
            speed=speed,
            reference_audio=reference,
            temperature=temperature,
            priority=0,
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

    def sse_payload(chunk: Any) -> bytes:
        # Resampling and base64 run in the threadpool, never on the loop.
        return _sse_delta(resample_rate(chunk, engine.sample_rate, out_rate))

    async def events() -> AsyncIterator[bytes]:
        if first is not None:
            yield await run_in_threadpool(sse_payload, first)
        async for item in _keepalive(iterator, ctx.settings.keepalive_seconds):
            if isinstance(item, bytes):
                yield item  # a keepalive comment, passed through raw
            else:
                yield await run_in_threadpool(sse_payload, item)
        yield (
            "event: response.output_audio.done\n"
            f'data: {{"type": "response.output_audio.done", "sample_rate": {out_rate}}}\n\n'
        ).encode()
        yield b"data: [DONE]\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "X-Accel-Buffering": "no",
            "Cache-Control": "no-cache",
            "X-Sample-Rate": str(out_rate),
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
    reference: str | None,
    fmt: str,
    out_rate: int,
    temperature: float = DEFAULT_TEMPERATURE,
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
            reference_audio=reference,
            temperature=temperature,
            priority=0,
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

    def stream_payload(chunk: Any) -> bytes:
        # Resampling and container framing run in the threadpool, never on
        # the loop.
        return encode_stream_chunk(
            resample_rate(chunk, engine.sample_rate, out_rate),
            stream_fmt,
            out_rate,
        )

    async def chunks() -> AsyncIterator[bytes]:
        if stream_fmt == "wav":
            yield stream_prefix("wav", out_rate)
        if first is not None:
            yield await run_in_threadpool(stream_payload, first)
        async for chunk in iterator:
            yield await run_in_threadpool(stream_payload, chunk)

    return StreamingResponse(
        chunks(),
        media_type=streaming_mime(stream_fmt),
        headers={"X-Sample-Rate": str(out_rate)},
    )


async def _first_chunk(iterator: Any) -> np.ndarray | None:
    try:
        return await iterator.__anext__()
    except StopAsyncIteration:
        return None


def _sse_delta(chunk: np.ndarray) -> bytes:
    payload = json.dumps(
        {
            "type": "response.output_audio.delta",
            "audio": base64_chunk(to_pcm16le(chunk)),
        }
    )
    return f"event: response.output_audio.delta\ndata: {payload}\n\n".encode()


class _WsSession:
    """One WebSocket session: Realtime-style config exchange, one job at a time.

    On connect the server announces its full configuration with
    ``session.created``. The client negotiates per-session parameters with
    ``session.update`` and the server confirms the effective configuration
    with ``session.updated`` — the automatic config exchange that replaced
    the manual ``PATCH /v1/config``.

    Text arrives as ``input_text.append`` and waits in a buffer until a
    sentence terminator appears; then the text up to that terminator leaves
    as one engine request. ``response.create`` pushes the buffer out
    immediately, and a buffer without any terminator is flushed once it grows
    past 400 characters. ``response.cancel`` is an instant barge-in. One
    active job per session keeps audio ordered.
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
        #: Chunks emitted in the current turn; resets on response.done/cancel.
        self._turn_chunks_emitted = 0
        #: Output sample rate: native 48 kHz unless the client negotiates a
        #: telephony band (16/8 kHz) through ``session.update``.
        self.sample_rate = engine.sample_rate
        #: Backbone sampling temperature, negotiable per session.
        self.temperature = DEFAULT_TEMPERATURE
        self.encoder: Any = None
        self.buffer = ""
        self.textq: asyncio.Queue[str] = asyncio.Queue()
        self.outq: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.job: asyncio.Task | None = None
        self.ending = False
        self.closed = False
        self._header_sent = False

    async def run(self) -> None:
        await self._announce()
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

    async def _announce(self) -> None:
        """Send ``session.created``: the server's full configuration.

        This is the first half of the automatic config exchange: the client
        learns the sample rate, formats, speed bounds, default voice and the
        live adaptive state before it sends anything.
        """
        await self.outq.put(
            {
                "type": "session.created",
                "session": {
                    "sample_rate": self.engine.sample_rate,
                    "sample_rates": list(SAMPLE_RATES),
                    "response_formats": list(RESPONSE_FORMATS),
                    "speed_range": [SPEED_MIN, SPEED_MAX],
                    "temperature_range": [TEMPERATURE_MIN, TEMPERATURE_MAX],
                    "voice": self.runtime.default_voice,
                    "speed": 1.0,
                    "temperature": DEFAULT_TEMPERATURE,
                    "response_format": "pcm",
                    "max_text_chars": self.settings.max_text_chars,
                    "voices": len(self.engine.registry.entries()),
                    "adaptive": self.engine.adaptive_snapshot(),
                },
            }
        )

    async def _handle(self, payload: dict[str, Any]) -> None:
        kind = payload.get("type")
        if kind == "session.update":
            await self._session_update(payload.get("session") or {})
        elif kind == "input_text.append":
            self._append(str(payload.get("text") or ""))
        elif kind == "response.create":
            self._flush()
        elif kind == "response.cancel":
            await self._cancel()
        elif kind == "end":
            self.ending = True
        else:
            await self._send_error(f"unknown message type {kind!r}", "invalid_message")

    async def _session_update(self, session: dict[str, Any]) -> None:
        """Apply the client's session parameters; confirm with ``session.updated``."""
        voice = session.get("voice")
        if voice is not None:
            try:
                entry = self.engine.resolve_voice(voice)
            except APIError as exc:
                await self._send_error(exc.message, exc.code or "invalid_voice")
                return
            self.voice_id = entry.id
        speed = session.get("speed")
        if speed is not None:
            try:
                self.speed = pace(float(speed))
            except (TypeError, ValueError):
                await self._send_error("speed must be a number", "invalid_session")
                return
        fmt = session.get("response_format")
        if fmt is not None:
            fmt = str(fmt).lower()
            if fmt not in RESPONSE_FORMATS:
                await self._send_error(
                    f"response_format must be one of {', '.join(RESPONSE_FORMATS)}",
                    "invalid_session",
                )
                return
            if fmt != self.fmt:
                await self._close_encoder()
                self.fmt = fmt
        rate = session.get("sample_rate")
        if rate is not None:
            try:
                rate = int(rate)
            except (TypeError, ValueError):
                rate = 0
            if rate not in SAMPLE_RATES:
                await self._send_error(
                    f"sample_rate must be one of {', '.join(map(str, SAMPLE_RATES))}",
                    "invalid_session",
                )
                return
            if rate != self.sample_rate:
                # The encoder and the wav sentinel carry the rate: drop both.
                await self._close_encoder()
                self.sample_rate = rate
                self._header_sent = False
        temp = session.get("temperature")
        if temp is not None:
            try:
                temp = float(temp)
            except (TypeError, ValueError):
                temp = 0.0
            if not (TEMPERATURE_MIN <= temp <= TEMPERATURE_MAX):
                await self._send_error(
                    f"temperature must be between {TEMPERATURE_MIN} and {TEMPERATURE_MAX}",
                    "invalid_session",
                )
                return
            self.temperature = temp
        if self.fmt in _WS_LOSSY_FORMATS and self.encoder is None:
            from ..audio import FfmpegStreamEncoder

            self.encoder = FfmpegStreamEncoder(self.fmt, self.sample_rate)
        await self.outq.put(
            {
                "type": "session.updated",
                "session": {
                    "voice": self.voice_id or self.runtime.default_voice,
                    "speed": self.speed,
                    "response_format": self.fmt,
                    "sample_rate": self.sample_rate,
                    "temperature": self.temperature,
                },
            }
        )

    def _append(self, text: str) -> None:
        if not text:
            return
        self.buffer += text
        ends = sentence_end_positions(self.buffer)
        while ends:
            head = self.buffer[: ends[0]].strip()
            self.buffer = self.buffer[ends[0] :].strip()
            if head:
                self.textq.put_nowait(head)
                self._turn_chunks_emitted += 1
            ends = sentence_end_positions(self.buffer)
        if self._turn_chunks_emitted == 0:
            # First clause of the turn: flush it as soon as it has enough
            # words and hits a clause boundary, so TTFA stays under ~400 ms
            # while the rest of the sentence waits for its terminator.
            clause = clause_end(self.buffer)
            if clause is not None and (
                len(self.buffer.split()) >= _WS_FIRST_CLAUSE_WORDS
                or len(self.buffer) >= _WS_FIRST_CLAUSE_CHARS
            ):
                head = self.buffer[:clause].strip()
                self.buffer = self.buffer[clause:].strip()
                if head:
                    self.textq.put_nowait(head)
                    self._turn_chunks_emitted += 1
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
            await self.outq.put({"type": "response.done", "status": "cancelled"})
        self._turn_chunks_emitted = 0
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

    def _chunk_payload(self, chunk: Any) -> str:
        """One chunk as base64 delta audio: resample, PCM16LE, frame.

        Runs in the threadpool (see :meth:`_run_text`); the wav sentinel
        header is emitted once, on the first non-pcm chunk.
        """
        chunk = resample_rate(chunk, self.engine.sample_rate, self.sample_rate)
        pcm = to_pcm16le(chunk)
        if self.encoder is not None:
            data = self.encoder.write(pcm)
        elif self.fmt != "pcm" and not self._header_sent:
            self._header_sent = True
            data = wav_streaming_header(self.sample_rate) + pcm
        else:
            data = pcm
        return base64_chunk(data)

    async def _run_text(self, text: str) -> None:
        response_id = uuid.uuid4().hex[:12]
        await self.outq.put({"type": "response.created", "response_id": response_id})
        try:
            iterator = iterate_in_threadpool(
                self.engine.stream(
                    text,
                    voice=self.voice_id,
                    speed=self.speed,
                    temperature=self.temperature,
                    priority=0,
                    streaming=True,
                )
            )
            async for chunk in iterator:
                # Resample, PCM conversion and framing all run in the
                # threadpool: numpy work must never block the asyncio loop.
                audio = await run_in_threadpool(self._chunk_payload, chunk)
                if audio:
                    await self.outq.put(
                        {
                            "type": "response.output_audio.delta",
                            "audio": audio,
                            "format": self.fmt,
                        }
                    )
            await self.outq.put({"type": "response.output_audio.done"})
            await self.outq.put(
                {
                    "type": "response.done",
                    "status": "completed",
                    "response_id": response_id,
                }
            )
            self._turn_chunks_emitted = 0
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self.outq.put(
                {"type": "error", "message": str(exc), "code": "synthesis_failed"}
            )
            await self.outq.put(
                {
                    "type": "response.done",
                    "status": "failed",
                    "response_id": response_id,
                }
            )

    async def _close_encoder(self) -> None:
        if self.encoder is None:
            return
        encoder, self.encoder = self.encoder, None
        tail = await run_in_threadpool(encoder.close)
        if tail:
            await self.outq.put(
                {
                    "type": "response.output_audio.delta",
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
