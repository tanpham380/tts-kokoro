# Deploy guide

VieNeu-TTS v3 Turbo server: one codebase, two images, one GPUStack backend.

## Images

| Image | Build | Runtime |
|---|---|---|
| `phamthanhtanlop92/vieneu-tts-server:<tag>-gpu` | `Dockerfile` | CUDA torch 2.8.0, fp32 backbone, continuous batching, LoRA training |
| `phamthanhtanlop92/vieneu-tts-server:<tag>-cpu` | `Dockerfile.cpu` | torch-free ONNX, int8 backbone, presets and clones only |

Neither image carries weights. GPUStack mounts the model at `{{model_path}}`
and passes it through `MODEL_PATH`. `HF_HOME` and the training data dir are
volumes for the Hugging Face cache and training jobs.

## GPUStack backend

Import `deploy/gpustack-backend.yaml` on the Inference Backends page (or use
`deploy/gpustack-backend-source.yaml` for a managed source). Key contract:

- `run_command: uvicorn app.server:app --host 0.0.0.0 --port {{port}} --log-level info`
- The port opens only after the model is loaded and warm (the lifespan loads
  synchronously before serving), so `health_check_path: /v1/models` answers
  `200` from the first probe; GPUStack retries until the port responds.
- `MODEL_PATH: "{{model_path}}"` (alias `VIENEU_REPO`), `SERVED_MODEL_NAME: "{{model_name}}"`.
- Version `2.1.0` is `custom_framework: cuda`; `2.1.0-cpu` is
  `custom_framework: cpu` with `DEVICE=cpu` (precision follows `DEVICE`).

Every `/v1/*` route answers verbatim under the Generic Proxy prefix
`/model/proxy/<route>/...`, so clients can use either form.

## Environment variables

The template. Required / basic:

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_PATH` (alias `VIENEU_REPO`) | `pnnbao-ump/VieNeu-TTS-v3-Turbo` | HF repo or local checkpoint dir (`{{model_path}}` on GPUStack) |
| `HF_TOKEN` | off | only for gated/private repos |
| `API_KEY` | off | when set, all `/v1/*` and `/v1/voices/train*` routes need it |

Optional operational:

| Variable | Default | Meaning |
|---|---|---|
| `SERVED_MODEL_NAME` (alias `MODEL_NAME`) | repo basename | name in `/v1/models` |
| `HOST` / `PORT` | `0.0.0.0` / `8880` | bind address |
| `DEVICE` | auto | `cuda`, `mps`, `cpu`, or auto-detect |
| `HF_HOME` | hub default | cache dir; `huggingface_hub` reads it directly |
| `LOG_LEVEL` | `info` | logging level |

Resource protection, auto-tuned from hardware, override only when needed:

| Variable | Auto value | Meaning |
|---|---|---|
| `MAX_QUEUE` | 256 / 128 / 64 by RAM | admission cap (running + waiting); over it `503` + `Retry-After` |
| `MAX_WS_SESSIONS` | 64 / 32 / 16 by RAM | concurrent WebSocket sessions |
| `MAX_UPLOAD_MB` | 25 | per-clip training upload cap (batch may use 8x) |
| `TORCH_COMPILE` | on for Linux CUDA | `torch.compile` the backbone (SDK `VIENEU_COMPILE`) |
| `SHUTDOWN_DRAIN_SECONDS` | 60 | drain in-flight requests on shutdown |

Nothing else is configurable: precision follows `DEVICE` (`int8` on CPU,
`fp32` elsewhere), the chunk target adapts at runtime, and the rest is
announced read-only by `GET /v1/config`.

## Docker

```bash
docker compose --profile cpu up -d    # CPU image, port 8881
docker compose --profile gpu up -d    # GPU image, port 8882
./scripts/smoke.sh http://127.0.0.1:8881
```

## Replicas and persistence

Inference is stateless per replica: each replica loads the model, serves
speech, and keeps only an in-process LRU cache. GPUStack can run N replicas
of the same backend; the Generic Proxy spreads requests.

Two paths are stateful and must live on a **shared volume** mounted identically
on every replica:

- `data/vieneu.db` — the SQLite store: the voice registry (table `voices`) and
  training jobs (table `train_jobs`). Trained and cloned voices are appended
  here and hot-reloaded by every replica under its lock. Alembic migrations
  under `migrations/versions/` run automatically on startup.
- `data/train/` — one directory per training job (raw clips, adapter, merged
  model, test wavs).

A legacy `data/voices.json` is migrated into SQLite once on the first startup
and then dropped; back it up too until that has happened.

Rules for replica-safe deployment:

1. Mount the same volume at the same path on all replicas (the training data dir
   and `VIENEU_DB` must not diverge).
2. Run training on one replica at a time in practice: the queue is per
   replica, so two replicas can both accept a job. Keep `TRAIN_MAX_QUEUE`
   small and poll `GET /v1/voices/train` before resubmitting.
3. Back up before upgrades: `./scripts/backup_data.sh backup` writes
   `backups/voices-data-<stamp>.tar.gz`.
4. Restore after a volume move: stop the server, then
   `./scripts/backup_data.sh restore <archive>`.
5. After a schema upgrade the new Alembic revision applies itself on the next
   startup (`migrations/versions/`); no manual step is needed.

## Health and readiness

- `/health` — process alive, model load state.
- `/ready` — `503` until loaded **and** warm; use it as the replica gate. With
  the synchronous preload it is true from the first request, because the load finishes
  before the port opens.
- `/v1/models` — GPUStack health check; `200` once the synchronous startup
  load and warmup finished.
- `/metrics`, `/metrics/prometheus` — engine and training metrics, including
  `vieneu_warmup_seconds`, queue depth, cache bytes, and training states.