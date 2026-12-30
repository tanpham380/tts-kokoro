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

Synthesize speech. JSON body (OpenAI-standard fields):

| Field | Type | Default | Notes |
|---|---|---|---|
| `model` | str | served name | accepted: served name, model path, basename, `tts-1`, `tts-1-hd`; else `404 model_not_found` |
| `input` | str | — | required; max `MAX_TEXT_CHARS` chars else `413 input_too_long` |
| `voice` | str | default voice | preset id, cloned id, or trained voice id; unknown → `400` |
| `speed` | float | 1.0 | clamped to the OpenAI-standard `0.25..4.0` |
| `response_format` | str | `mp3` | `mp3`, `wav`, `flac`, `aac`, `opus`, `pcm` |
| `instructions` | str | null | accepted and ignored: v3 Turbo has no instruction path |

Four documented server extensions:

| Field | Type | Default | Notes |
|---|---|---|---|
| `stream` | bool | false | stream the response instead of returning one file |
| `stream_format` | str | `audio` | `sse` or `audio`; setting it also turns streaming on |
| `reference_audio` | str | null | path or http(s) URL to a 3–8 s clip for cloned voices |
| `sample_rate` | int | 48000 | output rate for telephony clients: `48000`, `24000`, `16000` or `8000` |
| `temperature` | float | 0.8 | backbone sampling temperature, `0.2..1.5`: higher adds prosodic variation (more human), lower reads flat |

Unknown fields are ignored.

**Emotion cues**: drop `[cười]`, `[thở dài]` or `[hắng giọng]` anywhere in
`input`. The SDK phonemizer turns them into `<|emotion_1|>`, `<|emotion_2|>`,
`<|emotion_3|>` tokens and the backbone renders them (experimental).

**Pauses**: the server groups sentences for throughput but hands each group to
the SDK with a 160-character chunk budget, so the SDK re-splits it at sentence
boundaries and inserts its natural pauses (0.3 s mid-sentence, 0.5 s between
sentences, 0.7 s between paragraphs). A single short sentence still decodes as
one chunk.

**Batch** (`stream` false): the whole encoded file in one response body.

**SSE** (`stream_format=sse`, with or without `stream: true`): `Content-Type: text/event-stream`,
header `X-Accel-Buffering: no`. Events:

```
event: response.output_audio.delta
data: {"type": "response.output_audio.delta", "audio": "<base64 PCM16LE>"}

event: response.output_audio.done
data: {"type": "response.output_audio.done", "sample_rate": 48000}

data: [DONE]
```

Idle gaps longer than `STREAM_KEEPALIVE_SECONDS` emit `: keepalive` comments.

**Raw audio stream** (`stream: true` or `stream_format=audio`): chunked binary.
`wav`/`flac` prepend a `0xFFFFFFFF` sentinel header; `pcm` is headerless
PCM16LE. Lossy codecs stream through one persistent ffmpeg encoder.

**Errors:** `400` unknown voice (`invalid_voice`) / bad body,
`404 model_not_found`, `413 input_too_long`, `503` backpressure
(`server_busy`, `circuit_open`, `server_shutting_down`, `model_loading`,
`model_unavailable`, `voice_requires_gpu`, `synthesis_timeout`).

## `WS /v1/realtime` (alias `WS /v1/audio/speech/ws`)

Realtime-style session with automatic config exchange and barge-in.
`/v1/realtime` is the OpenAI Realtime standard path: GPUStack's Generic
Proxy forwards it verbatim under `/model/proxy/<route_id>/v1/realtime`, so
`wss://<gpustack>/model/proxy/<route>/v1/realtime` works without an extra
proxy. The historical alias keeps working.

On connect the server announces its full configuration:

```
{"type": "session.created", "session": {"sample_rate": 48000,
 "sample_rates": [48000, 24000, 16000, 8000],
 "response_formats": [...], "speed_range": [0.25, 4.0], "voice": "<default>",
 "speed": 1.0, "response_format": "pcm", "max_text_chars": 20000,
 "voices": 25, "adaptive": {"chunk_target": 200, "chunk_min": 100,
 "chunk_max": 510, "ttfa_ewma": 0.0, "last_action": "hold"}}}
```

Client messages:

| Message | Meaning |
|---|---|
| `{"type":"session.update","session":{"voice":...,"speed":...,"response_format":...,"sample_rate":...,"temperature":...}}` | negotiate per-session parameters (`sample_rate` picks the telephony band, `temperature` the prosodic variation) |
| `{"type":"input_text.append","text":...}` | add text; the turn's first clause flushes early at `, ; : —` once ≥ 6 words (or 30 chars) are buffered, later chunks wait for a sentence terminator or 400 chars |
| `{"type":"response.create"}` | flush the buffer immediately |
| `{"type":"response.cancel"}` | instant barge-in: drops the running job |
| `{"type":"end"}` | finish and close |

Server messages: `session.updated` (the effective session config),
`response.created`, `response.output_audio.delta` (base64 PCM16LE),
`response.output_audio.done`, `response.done` (`completed|cancelled|failed`),
`error`, `closed`, and `keepalive` while idle. One active job per session
keeps audio ordered.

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

Limits: `MAX_UPLOAD_MB` (25 MiB) per clip and 8x that per batch →
`413 upload_too_large`. Filenames are sanitized; uploads are copied into the
job dir, never linked.

Responses: job view (`id`, `name`, `state`, `reason`, `wer`, ...) with
status `200`. Errors: `400 dataset_invalid` (per-clip reasons), `409` name
collision, `413 upload_too_large`, `503` queue full (`train_queue_full`).

## `GET /v1/voices/train`, `GET /v1/voices/train/{id}`, `DELETE /v1/voices/train/{id}`

List jobs, poll one job, cancel one job. States:
`queued → preparing → training → merging → registering → ready | failed`.
A failed job carries `reason` (`dataset_invalid`, `wer_gate`, `train_error`,
`cancelled`, ...).

## `GET /v1/config`

Read-only announcement of the server configuration: `sample_rate`,
`sample_rates`, `response_formats`, `speed_range`, voice count,
`max_text_chars`, the announced scheduler fields (`max_queue`,
`max_ws_sessions`, `train_*`, `default_voice`, `trained_pool_max`,
`precision`, `model_path`),
and the live adaptive state (`chunk_target`, `chunk_min`, `chunk_max`,
`ttfa_ewma`, `last_action`). There is no `PATCH`: config is exchanged
automatically — the WebSocket session negotiates per-session parameters
(`session.update` / `session.updated`) and the adaptive controller moves the
chunk target with load.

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
form with live streaming playback, training upload with job polling, a
read-only config announcement, and the activity log. Static assets under
`/ui/static/`.

## Ops

| Route | Purpose |
|---|---|
| `GET /health` | liveness + load state |
| `GET /ready` | `503` until loaded and warm |
| `GET /live` | bare liveness |
| `GET /metrics` | JSON engine + training metrics |
| `GET /metrics/prometheus` | Prometheus text exposition |

## Environment (the template)

Required / basic: `MODEL_PATH` (alias `VIENEU_REPO`), `HF_TOKEN`, `API_KEY`.
Optional operational: `SERVED_MODEL_NAME` (alias `MODEL_NAME`), `HOST`,
`PORT`, `DEVICE`, `HF_HOME`, `LOG_LEVEL`. Resource protection, auto-tuned
from hardware and overridable only when needed: `MAX_QUEUE`,
`MAX_WS_SESSIONS`, `MAX_UPLOAD_MB`, `TORCH_COMPILE`,
`SHUTDOWN_DRAIN_SECONDS`.

Nothing else is configurable: precision follows `DEVICE`, the chunk target
adapts at runtime, and the rest is announced read-only by `GET /v1/config`.