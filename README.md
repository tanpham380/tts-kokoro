<div align="center">

# VieNeu TTS Server

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-00a393.svg)](https://fastapi.tiangolo.com/)
[![OpenAI Compatible](https://img.shields.io/badge/OpenAI-API%20Compatible-412991.svg)](https://github.com/openai/openai-python)
[![GPUStack](https://img.shields.io/badge/GPUStack-Ready-ff6900.svg)](https://github.com/gpustack/gpustack)
[![Docker Hub](https://img.shields.io/badge/Docker%20Hub-vieneu--tts--server-2496ed.svg)](https://hub.docker.com/r/phamthanhtanlop92/vieneu-tts-server)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Model-VieNeu--TTS--v3--Turbo-ffd21e.svg)](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo)

**Vietnamese + English text-to-speech at 48 kHz** — one model, OpenAI-compatible
API, GPU LoRA training, and a GPUStack custom backend.

</div>

---

## What this is

A FastAPI server around **VieNeu-TTS v3 Turbo** (`pnnbao-ump/VieNeu-TTS-v3-Turbo`,
SDK `vieneu==3.9.2`): a 12-layer Qwen3-style backbone with a 2-layer RVQ-16
acoustic decoder and a `MOSS-Audio-Tokenizer-Nano` codec at **48 kHz**.

- **G2P-first.** All normalization and phonemization runs inside `sea-g2p`
  bundled with the SDK. The server adds only Unicode NFC, sentence splitting,
  and rune counting — no regex, no TSV tables. Mixed Vietnamese/English text
  passes through untouched.
- **OpenAI-compatible.** `POST /v1/audio/speech` with batch, SSE, and raw
  binary streaming; bidirectional WebSocket with barge-in cancel.
- **Voices.** 25 presets, cloned voices from a 3–8 s reference clip, and
  trained voices from GPU LoRA fine-tuning with a WER gate. Trained voices
  export as `merged/` + `merged/voices_v3_turbo.json`, so clients call them
  by name with no reference audio.
- **Native output.** Decoder 48 kHz samples reach clients by plain
  concatenation. Watermark is off by default (`VIENEU_WATERMARK=1` opts in).
  `speed != 1.0` applies a documented time-domain resample after decode.
- **Production hardening.** Startup warmup with a cold-start budget, decode
  retries and a circuit breaker, backpressure with `503` + `Retry-After`,
  a VRAM-bounded LRU pool for trained decoders, a 20 ms micro-batcher for
  offline GPU requests, structured JSON logs with request tracing, stream
  keepalives, an event-loop stall monitor, SQLite persistence with Alembic
  migrations, and a minimal web UI at `/ui`.

## Quick start

```bash
uv sync --extra test
uv run uvicorn app.server:app --port 8880     # downloads the model on first run
./scripts/smoke.sh http://127.0.0.1:8880
open http://127.0.0.1:8880/ui
```

OpenAI SDK clients work against it directly:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8880/v1", api_key="not-needed")
speech = client.audio.speech.create(
    model="VieNeu-TTS-v3-Turbo", voice="Hải Đăng",
    input="Xin chào, đây là kiểm tra giọng nói.", response_format="mp3",
)
speech.stream_to_file("out.mp3")
```

## API

Full reference: [`docs/api.md`](docs/api.md). Summary:

| Route | Purpose |
|---|---|
| `POST /v1/audio/speech` | synthesize; batch, SSE (`stream_format=sse`), or raw audio stream |
| `GET /v1/audio/speech/ws` | WebSocket streaming with barge-in cancel |
| `GET /v1/voices` | voice catalogue incl. consent fields |
| `POST /v1/voices/train` | upload clips + transcripts (25 MB/clip, 200 MB total), train a LoRA voice |
| `GET /v1/voices/train/{id}` | poll training job state |
| `GET/PATCH /v1/config` | runtime tunables, no restart |
| `GET /v1/models` | model list + aliases; GPUStack health check |
| `GET /v1/activity` | recent request and training events |
| `GET /ui` | web studio |
| `GET /health`, `/ready`, `/live` | probes |
| `GET /metrics`, `/metrics/prometheus` | metrics incl. TTFA and queue-wait histograms |

Errors use the OpenAI envelope `{"error":{"message","type","param","code"}}`;
every `503` carries `Retry-After`. Uploads over the byte cap return `413`;
bad paths, foreign schemes, and invalid audio return `400`.

## Docker images

Published to Docker Hub by the `Docker` GitHub Actions workflow on every
`v*` tag:

```bash
docker pull phamthanhtanlop92/vieneu-tts-server:v1.0.2.9-gpu   # CUDA torch
docker pull phamthanhtanlop92/vieneu-tts-server:v1.0.2.9-cpu   # torch-free ONNX int8
```

`latest-gpu` and `latest-cpu` track the newest release. The images carry no
weights: GPUStack mounts the model at `{{model_path}}` and feeds it through
`VIENEU_REPO`.

## Deployment

Guide: [`docs/deploy.md`](docs/deploy.md).

```bash
docker compose --profile cpu up -d    # CPU, torch-free ONNX int8, port 8881
docker compose --profile gpu up -d    # GPU, CUDA torch, port 8882
```

`deploy/gpustack-backend.yaml` is the GPUStack custom backend
(`health_check_path: /v1/models`, uvicorn run command, cuda + cpu versions).
Inference is stateless per replica; the voice registry and training dirs live
on a shared volume. Voices and training jobs persist in SQLite
(`data/vieneu.db`); Alembic migrations apply on startup. Back up with
`scripts/backup_data.sh`.

## Development

```bash
uv run ruff check app tests scripts vieneu_finetune
uv run ruff format --check app tests scripts vieneu_finetune
uv run pytest
```

Tests need no GPU, no network, no model download: fake `Decoder` and
`Phonemizer` doubles sit behind the protocol boundaries.

## Project layout

```
app/
  server.py         FastAPI app, middleware, envelopes, stall monitor
  routers/          openai_compat (speech, models) + product (voices, train, config)
  engine.py         EngineCore: scheduler, chunk grouping, cache, breaker, LRU pool
  microbatch.py     20 ms length-bucketed batcher for offline GPU requests
  train.py          LoRA training service: queue, subprocess, WER gate
  voices.py         voice registry rows, consent records
  store.py          SQLite store + Alembic migrations
  security.py       upload caps, path traversal, SSRF, audio validity
  audio.py          encoders, PCM16, persistent ffmpeg stream encoder
  backends/         VieNeuDecoder + VieNeuPhonemizer (the only model boundary)
  static/           the /ui page (one HTML file + small JS)
vieneu_finetune/    thin wrapper over the SDK's finetune scripts
migrations/         Alembic versions for voices and train_jobs
scripts/            smoke, load test, backup, WER gate
deploy/             GPUStack backend manifests
docs/               api.md, deploy.md, rules/, specs/, research/
```

## License

Apache 2.0.