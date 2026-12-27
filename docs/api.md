# API reference

VieNeu-TTS v3 Turbo server: Vietnamese + English text-to-speech at 48 kHz,
OpenAI-compatible. Every route also answers under the GPUStack Generic Proxy
prefix `/model/proxy/<route>/...` verbatim.

## Conventions

- **Auth.** When `API_KEY` is set, send `Authorization: Bearer <key>` or
  `X-Api-Key: <key>`. WebSocket also accepts `?api_key=<key>`. Without
  `API_KEY`, all routes are open.
- **Error envelope.** Every error is
  `{"error":{"message":str,"type":str,"param":str|null,"code":str}}`.
- **Retry-After.** Every `503` carries a `Retry-After` header (seconds,
  clamped 1..60).
- **Request tracing.** Every response carries `X-Request-Id` and `X-Span-Id`.
- **Sample rate.** All audio is 48,000 Hz mono; audio responses carry
  `X-Sample-Rate: 48000`.
- **Cache.** Batch responses carry `X-Cache: HIT` or `X-Cache: MISS`.

## `POST /v1/audio/speech`

Synthesize speech. JSON body:

| Field | Type | Default | Notes |
|---|---|---|---|
| `model` | str | served name | accepted: served name, model path, basename, `tts-1`, `tts-1-hd`; else `404 model_not_found` |
| `input` | str | — | required; aliases `text`, `prompt`; max `MAX_TEXT_CHARS` chars else `413 input_too_long` |
| `voice` | str | default voice | preset id, cloned id, or trained voice id; unknown → `400` |
| `speed` | float | 1.0 | clamped to `0.25..SPEED_MAX` (default max 4.0) |
| `response_format` | str | `mp3` | `mp3`, `wav`, `flac`, `aac`, `opus`, `pcm`; alias `format` |
| `stream` | bool | false | alias `enable_streaming` |
| `stream_format` | str | `audio` | `sse` or `audio`; only when `stream` is true |
| `language` | str | `vi` | `vi` or `en` |
| `reference_audio` | str | null | path to a 3–8 s clip for cloned voices |

Unknown fields are ignored.

**Batch** (`stream` false): the whole encoded file in one response body.

**SSE** (`stream` + `stream_format=sse`): `Content-Type: text/event-stream`,
header `X-Accel-Buffering: no`. Events:

```
event: speech.audio.delta
data: {"type": "speech.audio.delta", "audio": "<base64 PCM16LE>", "sample_rate": 48000}

event: speech.audio.done
data: {"type": "speech.audio.done", "sample_rate": 48000}

data: [DONE]
```

Idle gaps longer than `STREAM_KEEPALIVE_SECONDS` emit `: keepalive` comments.

**Raw audio stream** (`stream` + `stream_format=audio`): chunked binary.
`wav`/`flac` prepend a `0xFFFFFFFF` sentinel header; `pcm` is headerless
PCM16LE. Lossy codecs stream through one persistent ffmpeg encoder.

**Errors:** `400` unknown voice (`invalid_voice`) / bad body,
`404 model_not_found`, `413 input_too_long`, `503` backpressure
(`server_busy`, `circuit_open`, `server_shutting_down`, `model_loading`,
`model_unavailable`, `voice_requires_gpu`, `synthesis_timeout`).

## `GET /v1/audio/speech/ws` (WebSocket)

Bidirectional streaming with barge-in. Client messages:

| Message | Meaning |
|---|---|
| `{"type":"start","voice":...,"speed":...,"response_format":...}` | begin a session |
| `{"type":"append","text":...}` | add text; flushed at a sentence terminator or past 400 chars |
| `{"type":"flush"}` | flush the buffer immediately |
| `{"type":"cancel"}` | instant barge-in: drops the running job |
| `{"type":"end"}` | finish and close |

Server messages: `ready`, `speech.audio.delta` (base64 PCM16LE),
`speech.audio.done`, `error`, `closed`, and `keepalive` while idle. One
active job per session keeps audio ordered.

## `GET /v1/voices` (alias `GET /v1/audio/voices`)

`{"object":"list","data":[VoiceCard]}`. VoiceCard: `id`, `name`, `voice_id`,
`language`, `gender`, `style`, `kind` (`preset|cloned|trained`), `device`
(`any|gpu`), `state`, and the consent fields `consent_owner`, `consent_date`,
`consent_source` (null for presets).

## `POST /v1/voices/train`

Train a LoRA voice. Multipart form: `name`, repeated `files` (audio clips,
3–15 s each), and transcripts either as repeated `text_<i>` fields or one
`transcripts` field (one line per clip). JSON body also works:
`{"name":..., "clips":[{"file_b64":..., "file":..., "text":...}]}`.

Limits: `TRAIN_CLIP_MAX_BYTES` (25 MiB) per clip and
`TRAIN_TOTAL_MAX_BYTES` (200 MiB) total → `413 upload_too_large`. Filenames
are sanitized; uploads are copied into the job dir, never linked.

Responses: job view (`id`, `name`, `state`, `reason`, `wer`, ...) with
status `200`. Errors: `400 dataset_invalid` (per-clip reasons), `409` name
collision, `413 upload_too_large`, `503` queue full (`train_queue_full`).

## `GET /v1/voices/train`, `GET /v1/voices/train/{id}`, `DELETE /v1/voices/train/{id}`

List jobs, poll one job, cancel one job. States:
`queued → preparing → training → merging → registering → ready | failed`.
A failed job carries `reason` (`dataset_invalid`, `wer_gate`, `train_error`,
`cancelled`, ...).

## `GET /v1/config` / `PATCH /v1/config`

`GET` returns the runtime tunables. `PATCH` (admin auth when `API_KEY` is set)
updates them under the same lock as the registry hot reload, no restart:
`chunk_target_phonemes`, `max_concurrency`, `max_active_jobs`, `max_queue`,
`train_max_queue`, `train_max_concurrency`, `train_wer_max`, `default_voice`,
`speed_max`, `precision`, `model_path`.

## `GET /v1/models`

OpenAI model list. Aliases: served name, `tts-1`, `tts-1-hd`, the model
basename, and the GPUStack route name. `503 model_loading` while the model
loads or warms; `200` once ready. This is the GPUStack health check.

## `GET /v1/activity`

`{"events":[...]}`: the last 200 request and training events
(`kind`, `request_id`, `method`, `path`, `status`, `latency_ms`, or `job_id`,
`state`, `name`), newest last.

## `GET /ui`

One static page (no framework): voice list with preview playback, synthesis
form with live streaming playback, training upload with job polling, config
edit, and the activity log. Static assets under `/ui/static/`.

## Ops

| Route | Purpose |
|---|---|
| `GET /health` | liveness + load state |
| `GET /ready` | `503` until loaded and warm |
| `GET /live` | bare liveness |
| `GET /metrics` | JSON engine + training metrics |
| `GET /metrics/prometheus` | Prometheus text exposition |

## Environment (startup only)

`HOST`, `PORT`, `API_KEY`, `TRAIN_DATA_DIR`, `LOG_LEVEL`, `VIENEU_REPO`,
`DEVICE`, `VIENEU_PRECISION`, `SERVED_MODEL_NAME`, `PRELOAD`, `WARMUP`,
`COLD_START_BUDGET_SECONDS`, `VIENEU_WATERMARK`, `DECODE_RETRIES`,
`BREAKER_FAILURES`, `BREAKER_COOLDOWN`, `STREAM_KEEPALIVE_SECONDS`,
`LOOP_STALL_THRESHOLD`, `LOG_JSON`, `TRAIN_CLIP_MAX_BYTES`,
`TRAIN_TOTAL_MAX_BYTES`, `CORS_ORIGINS`. Everything else is runtime config
via `PATCH /v1/config`.