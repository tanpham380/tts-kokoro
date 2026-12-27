# Build & Deploy Rules

## Images

| File | Base | Runtime |
|---|---|---|
| `Dockerfile` | `python:3.11-slim` | GPU: `pip install .[cuda]` (torch 2.8.0), `VIENEU_PRECISION=fp32` |
| `Dockerfile.cpu` | `python:3.11-slim` | CPU: `pip install .` (torch-free ONNX), `VIENEU_PRECISION=int8`, `DEVICE=cpu` |

Both install `ffmpeg` (lossy codecs: mp3, opus, aac), `curl` (healthcheck) and
`ca-certificates`. Neither image carries weights: GPUStack mounts the model at
`{{model_path}}` and feeds it through `VIENEU_REPO`. `HF_HOME=/cache/huggingface`
and `TRAIN_DATA_DIR=/cache/train` are declared `VOLUME`s; keep them in step with
`docker/docker-compose.yaml`.

The CPU image installs no torch wheel at all — the SDK runs its pre-exported
ONNX graphs under onnxruntime. Trained (merged LoRA) voices are refused with
`503` on CPU.

## CI

- `.github/workflows/docker.yml` is the single CI. It runs `uv sync --extra
  test`, then `ruff check`, `ruff format --check`, `pytest`, then a load test
  (`scripts/loadtest.py`, 16 concurrent clients against a running server,
  model-free routes only), then builds both images and pushes them to Docker
  Hub (`phamthanhtanlop92/vieneu-tts-server`) as `:<tag>-gpu` / `:<tag>-cpu`.
  Triggers: tags matching `v*`, pull requests (test + load only), and manual
  dispatch. A tag also cuts a GitHub Release.
- There is deliberately **no deploy stage**: GPUStack pulls the images.

## GPUStack

`deploy/gpustack-backend.yaml` and `deploy/gpustack-backend-source.yaml` define
the custom backend `VieNeu-TTS-v3-Turbo-custom`. The run command is
`uvicorn app.server:app --host 0.0.0.0 --port {{port}} --log-level info`. The
server loads the model and warms it **synchronously before the port opens**, so
`health_check_path: /v1/models` answers `200` from the first probe; GPUStack
retries the check until the port responds. `PRELOAD=false` remains available
for model-free deployments: health, models, voices, config and metrics serve,
synthesis sheds `503`. `VIENEU_REPO: "{{model_path}}"` and `SERVED_MODEL_NAME:
"{{model_name}}"` reach the server through the environment. Every `/v1/*`
route answers verbatim under the Generic Proxy prefix `/model/proxy/<route>/`.

When GPUStack mounts a model directory, the backend must resolve files locally
and make **zero** network calls.

## Local

```bash
uv run uvicorn app.server:app --port 8880   # real model (downloads on first run)
./scripts/smoke.sh http://127.0.0.1:8880
docker compose --profile cpu up -d          # port 8881
docker compose --profile gpu up -d          # port 8882
```

`scripts/smoke.sh` is bash + curl + grep. It checks `/health`, `/ready`,
`/v1/models`, `/v1/voices`, `/v1/config`, an MP3 synthesis, an `alloy` alias
synthesis and an SSE stream. Keep it dependency-free.

## Persistence and replicas

Inference is stateless per replica, so GPUStack can run N replicas behind one
backend. The two stateful paths — `data/vieneu.db` (SQLite: voice registry and
training jobs) and `data/train/` (job dirs) — must live on a shared volume
mounted identically on every replica. Alembic migrations apply on startup.
Back up with `scripts/backup_data.sh backup`, restore after a volume move with
`scripts/backup_data.sh restore <archive>`. See `docs/deploy.md`.