# Server rules (Python — VieNeu-TTS v3 Turbo)

The Python TTS server: Vietnamese + English TTS powered by **VieNeu-TTS v3 Turbo** (`pnnbao-ump/VieNeu-TTS-v3-Turbo`, `vieneu==3.9.2`, 48 kHz), OpenAI-compatible API, one decode owner behind a chunk-level TTFA scheduler, deployed on GPUStack via Linux Docker images.

## G2P-first frontend (no regex/TSV normalizer)

- **No `app/text/` or hardcoded Vietnamese regexes/TSV tables.** All Vietnamese and English normalization (numbers, dates, currency, units, math, URLs, acronyms) and code-switching detection run inside **`sea-g2p`**, bundled with `vieneu==3.9.2`.
- `app/` performs **only** Unicode NFC normalization (`unicodedata.normalize("NFC", text).strip()`), sentence splitting (`split_sentences`), recursive clause splitting (`fit_text`), and rune counting (`VieNeuPhonemizer`). The splitter is abbreviation- and decimal-safe: periods inside `3.14`, `TP.HCM`, `Dr.`, `v.v.` and URLs never break a sentence; only a terminator followed by whitespace or end-of-text does.
- Never double-normalize text before calling `vieneu.Vieneu.infer` / `infer_stream`. Never strip or re-tag English spans (`<en>...</en>` is gone).
- Reference `vig2p` phonology only when diagnosing pronunciation bugs; track `dropped_words` (must stay `0` on real Vietnamese and mixed Vi/En text). See skill `g2p-frontend`.

## Engine (`app/engine.py`, `app/backends/vieneu.py`)

- Pipeline: Unicode NFC → split into sentences → group → count runes (`sea-g2p`) → decode (`VieNeuDecoder`, 48 kHz) → concatenate (optional opt-in seam smoothing).
- **Chunk grouping.** First sentence decodes alone (TTFA = one launch). Later sentences accumulate up to the **adaptive chunk target**: `AdaptiveController` (`app/adaptive.py`) owns the rune budget and moves it with load — it shrinks toward 100 when the queue is deep (≥ 8) or the TTFA EWMA exceeds 0.30 s, grows toward 510 when idle with a fast TTFA and RTF < 0.9, and holds otherwise. The startup value is the fixed constant `CHUNK_TARGET_PHONEMES` (200); there is no manual knob.
- **Phoneme fitting.** A group over `510` runes splits recursively at clause breaks (`; , : — -` then space, longest pause first, depth ≤ `8`). Never reject or truncate.
- **Chunk-level scheduler.** One admission cap, `MAX_QUEUE` (auto-tuned from RAM, counting running plus waiting requests); over cap returns `503` + `Retry-After` (clamped `1..60` s), under cap every request queues and waits for a free decode slot. There is no queue timeout. A job holds at most one chunk in flight. Chunk 0 of a newly admitted job takes priority to protect TTFA, then round-robin prevents starvation. One delivery task owns and closes each job's stream queue.
- **Two-tier admission gate.** Waiters are ordered by tier: interactive (`priority=0`, WebSocket and SSE streaming) ahead of bulk (`priority=1`, offline HTTP). Starvation prevention: a bulk waiter older than `bulk_aging_seconds` (2 s) or any bulk waiter after four consecutive interactive grants is promoted to tier 0, so bulk traffic can never starve under sustained live traffic. The cap and the `503` shedding are unchanged.
- **Decode retry + circuit breaker.** A transient decoder failure retries up to `DECODE_RETRIES` (2) times; after `BREAKER_FAILURES` (5) consecutive failures the breaker opens and sheds with `503` + `Retry-After` (`circuit_open`); after `BREAKER_COOLDOWN` (30 s) one half-open probe closes it again.
- **Trained-decoder pool.** `TrainedDecoderPool` is a VRAM-bounded LRU (fixed `trained_pool_max=2`). Eviction calls `decoder.close()` then `torch.cuda.empty_cache()` under `CAPTURE_LOCK.exclusive()` on CUDA. A decoder a request uses is refcount-pinned and never evicted mid-request.
- **Speaker-profile cache.** Cloned references cost a denoise + speaker-encode pass per decode. `VieNeuDecoder` keeps a thread-safe LRU (`SpeakerProfileCache`, 128 entries) keyed by the blake2b reference fingerprint: the first request enrolls the speaker under an internal `_clone_<hash>` handle via the SDK's `add_voice`, every later chunk and request reuses that handle, and eviction calls `remove_voice`. Hit/miss counts appear in `engine.info()` and `/metrics`.
- **Babble guard.** The AR backbone can run away or truncate to silence on tricky text. After each offline single-group decode the engine checks duration bounds (`max(0.18, words*0.06)/speed .. max(3.5, words*0.95)/speed`) and RMS (`1e-4`); on a violation it retries once at `max(0.4, temperature - 0.25)` and keeps the better attempt. The counter `babble_retries` is exposed in metrics; the guard never fails a request.
- **Micro-batcher.** Offline (non-streaming) GPU requests of the same voice and similar length are collected in a 20 ms window and decoded in one `sdk.infer_batch` call (`Decoder.decode_batch`). Disabled on CPU/ONNX.
- **Speed.** The SDK has no `speed` argument on v3 Turbo. `speed == 1.0` leaves the native output untouched; `speed != 1.0` applies time-domain resampling (pitch kept) after decode (`docs/rules/native-output.md`).
- **Draining.** On shutdown, refuse new requests with `503 server_shutting_down`; in-flight synthesis finishes; running train subprocesses are terminated.
- **Warmup and cold start.** The lifespan loads the model and runs the batch engine's `warm_fused()` (fallback: one warm sentence) **synchronously, off the event loop, before the port opens**: there is no `503 model_loading` window and `/ready` is true from the first request. The cold-start budget (120 s) logs a structured warning (`state=cold_start`) when the synchronous load exceeds it; startup never fails over budget. `vieneu_warmup_seconds` exposes the warmup cost.
- **Concurrency gate.** The SDK stream scheduler gets `max_streams=16` on CUDA and `2` on CPU/ONNX.
- **Metrics.** Prometheus summaries `vieneu_ttfa_seconds` and `vieneu_queue_wait_seconds` (quantiles over a recent window), plus `vieneu_loop_stall_seconds` from the event-loop stall monitor.
- **Native output.** Plain concatenation of 48 kHz samples. `apply_watermark` is off (fixed): the native output contract is the decoder's raw samples (`docs/rules/native-output.md`).

## Cache (`app/cache.py`)

- Bounded LRU on both entry count and total bytes. Batch path only; streaming consumes chunks as produced.
- Cache key includes every output-affecting field: `text`, `voice`, `speed`, `format`, `sample_rate` (`48000`), and `ref_fingerprint` (blake2b of the reference audio content, or the resolved voice id). A clone's audio is never served for a different reference.
- Batch responses emit `X-Cache: HIT` or `X-Cache: MISS`.

## Voices (`app/voices.py`, `data/voices.json`)

- Three voice kinds: `preset` (25 built-in voices merged from `vieneu.list_preset_voices()`), `cloned` (3–8 s reference clip), and `trained` (LoRA fine-tune, `device: gpu`).
- Persistence is **SQLite** (`data/vieneu.db`, table `voices`), the single source of truth. The legacy `data/voices.json` is migrated once at startup (`VoiceRegistry.migrate_json`) and then dropped; the old file is never overwritten before the migrate.
- `data/voices.json` is data, not code. Hot reload swaps the tuple under a lock; in-flight jobs retain the voice object they resolved.
- Cloned and trained entries carry a consent record (`consent_owner`, `consent_date`, `consent_source`); `GET /v1/voices` exposes it. Presets have none.
- On CPU deployments, `trained` voices are listed but refused with `503` + `Retry-After`.
- Unknown voice raises `VoiceError` → HTTP `400`.

## Audio (`app/audio.py`)

- Sample rate: **48,000 Hz** float32 mono.
- `pcm` passes through untouched; `wav` and `flac` use `soundfile`; `mp3` (128k), `aac` (128k), `opus` (64k OGG) encode through `ffmpeg` reading raw `S16LE`.
- `to_pcm16le` always **clamps** to `[-1.0, 1.0]`, never wraps.
- HTTP streaming forces `wav` (with `0xFFFFFFFF` sentinel header) or headerless `pcm`. WebSocket streaming uses **one persistent streaming `ffmpeg` encoder per session** for lossy codecs.

## API (`app/server.py`, `app/routers/`)

- The app is assembled from two router groups over a shared `RouterContext`: `app/routers/openai_compat.py` (speech, WebSocket, models) and `app/routers/product.py` (voices, training, config, health, metrics, activity, UI). `app/server.py` keeps the middleware, error envelopes, stall monitor and store wiring.
- `POST /v1/audio/speech`: JSON body with OpenAI-standard fields only — `model`, `input`, `voice`, `response_format` `mp3|wav|flac|aac|opus|pcm`, `speed` `0.25..4.0`, `instructions` (accepted, ignored: v3 Turbo has no instruction path). Four documented server extensions: `stream` or `stream_format` `sse|audio` (setting `stream_format` alone turns streaming on), `reference_audio` (cloned voices), `sample_rate` (telephony band 48000/24000/16000/8000, resampled at the edge), and `temperature` (0.2..1.5, backbone sampling; 0.8 default). Unknown fields are ignored.
- Humanization levers, all inside the SDK: emotion cues `[cười]`/`[thở dài]`/`[hắng giọng]` pass through the text and phonemize to `<|emotion_k|>` tokens; the decoder hands each group to the SDK with a 160-char chunk budget so the SDK re-splits at sentence boundaries and inserts its natural pauses (0.3/0.5/0.7 s); `temperature` drives prosodic variation. The engine never post-processes the samples for these.
- Over-length input → `413 input_too_long`. Wrong model → `404 model_not_found`. Every response carries `X-Request-Id`.
- SSE stream (`stream_format=sse`): `response.output_audio.delta` (base64 PCM), `response.output_audio.done`, `data: [DONE]`, header `X-Accel-Buffering: no`.
- Raw stream (`stream_format=audio`): chunked WAV sentinel or headerless PCM.
- WebSocket `WS /v1/realtime` (alias `GET /v1/audio/speech/ws`): Realtime-style config exchange. On connect the server sends `session.created` with its full configuration (sample rate, allowed sample rates, formats, speed range, default voice, adaptive state). Client: `session.update` (negotiate voice/speed/format/sample_rate/temperature), `input_text.append` (clause accumulator: the turn's **first clause flushes early** at a clause boundary `, ; : —` once the buffer holds ≥ 6 words or ≥ 30 chars, cutting TTFA; later chunks wait for a full sentence terminator or 400 chars to keep natural prosody), `response.create` (flush now), `response.cancel` (instant barge-in), `end`. Server: `session.updated` (effective config), `response.created`, `response.output_audio.delta`, `response.output_audio.done`, `response.done` (`completed|cancelled|failed`), `error`, `closed`. Auth also accepts `?api_key=`. One active job per session so audio never interleaves; `MAX_WS_SESSIONS` caps concurrent sessions.
- Training routes (`app/train.py`, GPU-only): `POST /v1/voices/train`, `GET /v1/voices/train`, `GET /v1/voices/train/{id}`, `DELETE /v1/voices/train/{id}` (isolated subprocess, bounded `TRAIN_MAX_QUEUE=2`, WER gate `<= 0.30`, hot reload on success). Uploads are size-capped (`TRAIN_CLIP_MAX_BYTES` 25 MiB per clip, `TRAIN_TOTAL_MAX_BYTES` 200 MiB total) and copied under sanitized names, so a crafted filename cannot escape the data dir. Jobs persist in the SQLite `train_jobs` table; on startup `TrainingService.recover` marks half-run jobs `failed` (`interrupted`) and removes orphan job dirs.
- Config announcement: `GET /v1/config` (admin-auth when `API_KEY` set) returns the announced state read-only — sample rate and allowed sample rates, response formats, speed range, voice count, `max_text_chars`, the announced scheduler fields (`max_queue`, `max_ws_sessions`, …), and the live adaptive state (`chunk_target`, bounds, TTFA EWMA, last action). There is no `PATCH`: config is exchanged automatically (WebSocket `session.update`/`session.updated`) and the adaptive controller moves the chunk target with load. Env keeps only the template: `MODEL_PATH` (alias `VIENEU_REPO`), `HF_TOKEN`, `API_KEY`, `SERVED_MODEL_NAME`, `HOST`, `PORT`, `DEVICE`, `HF_HOME`, `LOG_LEVEL`, plus the auto-tuned caps `MAX_QUEUE`, `MAX_WS_SESSIONS`, `MAX_UPLOAD_MB`, `TORCH_COMPILE`, `SHUTDOWN_DRAIN_SECONDS`.
- Ops routes: `GET /v1/voices`, `GET /v1/audio/voices`, `GET /v1/models`, `GET /health`, `GET /ready` (`503` while loading or warming), `GET /live`, `GET /metrics`, `GET /metrics/prometheus`, `GET /v1/activity` (last 200 request and training events).
- Web UI: `GET /ui` serves one static page (`app/static/index.html` + `app/static/app.js`, no framework) with voice list and preview, synthesis form with live SSE playback, training upload with job polling, config edit, and the activity log.
- Observability: every response carries `X-Request-Id` and `X-Span-Id`; log lines carry `request_id`, `voice`, `job_id`, `latency_ms`, `rtf`, `state` as structured extras. Tracing uses opentelemetry when installed, else lightweight span ids. A loop-stall monitor logs when the event loop blocks past 0.5 s.
- Stream keepalives: SSE injects `: keepalive` comments and WebSocket sends `{"type":"keepalive"}` whenever idle past `STREAM_KEEPALIVE_SECONDS` (15 s), so silent proxies do not drop connections. The WebSocket heartbeat is sent only while a job is decoding: once synthesis is done the session goes straight to `closed` (delivered as a message before the close frame), never a keepalive in between. `end` stops the receive loop, the worker drains the queue, then the server closes.
- Errors use the OpenAI envelope `{"error":{"message","type","param","code"}}`. Always set `Retry-After` header before sending `503`.
- Auth: `Authorization: Bearer <key>` or `X-Api-Key` when `API_KEY` is set. CORS allows every origin (fixed).

## Security (`app/security.py`)

- Upload caps: every upload reads through a streaming byte cap (`read_upload_capped`); a clip over the cap or a total over the total cap aborts with `413 upload_too_large` before the rest of the body is read.
- Path traversal: `check_reference` resolves the path and requires it to stay inside the data root; anything else is `400 invalid_reference`.
- SSRF: reference audio URLs are fetched only over `http(s)` and never follow redirects to other hosts.
- Audio validity: uploaded reference clips are probed (duration and sample rate) before a clone voice is created; bad audio is `400 invalid_reference`.

## Inference & backends (`app/backends/vieneu.py`, `app/protocols.py`)

- `Decoder` and `Phonemizer` protocols are the only model boundaries; tests inject fake doubles. `Decoder` also has `decode_batch` for the micro-batcher.
- Production backend: `VieNeuDecoder` wrapping `vieneu.Vieneu(mode="v3turbo", backbone_repo=...)` (GPU PyTorch continuous batching + CUDA graphs; CPU torch-free ONNX int8) and `VieNeuPhonemizer` wrapping `sea_g2p.SEAPipeline(lang="vi")`.
- The decoder passes `max_chars=1024` to `infer`/`infer_stream`/`infer_batch` so each engine group is one SDK chunk (no double-chunking at the SDK's 256-char boundary). The engine keeps its 200/510 rune grouping.
- `speed` is never passed to the SDK (v3 Turbo has no such argument); the decoder resamples the decoded array in the time domain when `speed != 1.0`, and the micro-batcher carries `speed` through to `decode_batch` so the GPU path resamples too.
- `dropped_words` is measured for real: input word count minus non-empty phoneme groups in the sea-g2p output (one space-separated group per word). It is never hardcoded to 0.
- `apply_watermark` is fixed off; the native output contract is the decoder's raw samples.

## Never

- Reintroduce Kokoro code or hardcoded Vietnamese regex/TSV text preprocessing.
- Double-normalize text before `sea-g2p` / `vieneu`.
- Reintroduce crossfade, gain, peak normalization, or watermark by default.
- Break the cache key contract (must include `sample_rate=48000`) or skip clamping PCM16.
- Run LoRA training in the main serving process.
