# Deploy guide

VieNeu-TTS v3 Turbo server: one codebase, two images, one GPUStack backend.

## Images

| Image | Build | Runtime |
|---|---|---|
| `phamthanhtanlop92/vieneu-tts-server:<tag>-gpu` | `Dockerfile` | CUDA torch 2.8.0, `VIENEU_PRECISION=fp32`, continuous batching, LoRA training |
| `phamthanhtanlop92/vieneu-tts-server:<tag>-cpu` | `Dockerfile.cpu` | torch-free ONNX, `VIENEU_PRECISION=int8`, presets and clones only |

Neither image carries weights. GPUStack mounts the model at `{{model_path}}`
and passes it through `VIENEU_REPO`. `HF_HOME` and `TRAIN_DATA_DIR` are
volumes for the Hugging Face cache and training jobs.

## GPUStack backend

Import `deploy/gpustack-backend.yaml` on the Inference Backends page (or use
`deploy/gpustack-backend-source.yaml` for a managed source). Key contract:

- `run_command: uvicorn app.server:app --host 0.0.0.0 --port {{port}} --log-level info`
- The port opens only after the model is loaded and warm (the lifespan loads
  synchronously before serving), so `health_check_path: /v1/models` answers
  `200` from the first probe; GPUStack retries until the port responds.
- `VIENEU_REPO: "{{model_path}}"`, `SERVED_MODEL_NAME: "{{model_name}}"`.
- Version `2.0.0` is `custom_framework: cuda`; `2.0.0-cpu` is
  `custom_framework: cpu` with `DEVICE=cpu` and `VIENEU_PRECISION=int8`.

Every `/v1/*` route answers verbatim under the Generic Proxy prefix
`/model/proxy/<route>/...`, so clients can use either form.

## Environment variables

Startup-only knobs (everything else is `PATCH /v1/config` at runtime):

| Variable | Default | Meaning |
|---|---|---|
| `HOST` / `PORT` | `0.0.0.0` / `8880` | bind address |
| `API_KEY` | off | when set, all `/v1/*` and `/v1/voices/train*` routes need it |
| `VIENEU_REPO` | `pnnbao-ump/VieNeu-TTS-v3-Turbo` | model path or HF repo |
| `SERVED_MODEL_NAME` | repo basename | name in `/v1/models` |
| `DEVICE` | auto | `cuda`, `cpu`, or auto-detect |
| `VIENEU_PRECISION` | `fp32` | `fp32` (GPU) or `int8` (CPU) |
| `PRELOAD` / `WARMUP` | true / true | load and warm the model before the port opens; `PRELOAD=false` serves model-free routes only |
| `COLD_START_BUDGET_SECONDS` | 120 | warn when load+warmup exceeds it |
| `VIENEU_WATERMARK` | false | pass `apply_watermark` to the SDK |
| `DECODE_RETRIES` | 2 | transient decode retries |
| `BREAKER_FAILURES` / `BREAKER_COOLDOWN` | 5 / 30 s | circuit breaker |
| `STREAM_KEEPALIVE_SECONDS` | 15 | SSE/WS idle keepalive |
| `LOOP_STALL_THRESHOLD` | 0.5 s | event-loop stall warning |
| `LOG_JSON` | false | one JSON object per log line |
| `TRAIN_DATA_DIR` | `data/train` | training job storage |
| `TRAIN_CLIP_MAX_BYTES` / `TRAIN_TOTAL_MAX_BYTES` | 25 MiB / 200 MiB | upload limits |
| `CORS_ORIGINS` | off | comma-separated allowed origins |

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

1. Mount the same volume at the same path on all replicas (`TRAIN_DATA_DIR`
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
  `PRELOAD=true` it is true from the first request, because the load finishes
  before the port opens.
- `/v1/models` — GPUStack health check; `200` once the synchronous startup
  load and warmup finished.
- `/metrics`, `/metrics/prometheus` — engine and training metrics, including
  `vieneu_warmup_seconds`, queue depth, cache bytes, and training states.