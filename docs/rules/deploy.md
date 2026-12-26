# Build & Deploy Rules

## Images

| File | Base | Status |
|---|---|---|
| `Dockerfile` / `Dockerfile.gpu` | `nvidia/cuda:12.6.1`, torch cu126 | `[exists]` Python build |
| `Dockerfile.cpu` | `python:3.11-slim`, torch cpu | `[exists]` Python build |

Both are two-stage: a `uv` builder installs into `/opt/venv`, the runtime stage
copies that venv and adds `ffmpeg`, `libsndfile1`, `espeak-ng`. `torch` is
installed **before** `uv pip install .` so the platform wheel wins over the
default one.

`[planned]` Go images: a static `cmd/server` binary on a slim base plus
`ffmpeg` and `espeak-ng-data`. The Python build stays until the Go binary
parses the GPUStack flags and the real backend lands.

- Keep `CUDA` and `TORCH_INDEX` in step in `.github/workflows/docker.yml` and
  `.gitlab-ci.yml`. A cu126 image with a cu121 index silently installs the
  wrong wheel.
- `espeak-ng-data` is symlinked into `/usr/share/espeak-ng-data`; the English
  fallback G2P needs it.
- `HF_HOME=/cache/huggingface` is a declared `VOLUME`. Do not move it without
  updating `docker/docker-compose.yaml`.

## CI

- `.github/workflows/docker.yml` triggers on tags matching `v*` (and manual
  dispatch). It builds both images and pushes them to Docker Hub
  (`phamthanhtanlop92/tts-kokoro-vie`) as `:<tag>-gpu` / `:<tag>-cpu`.
- `.gitlab-ci.yml` triggers only on tags matching `^v-?.*-release$`, builds
  with `buildx`, pushes registry-scoped and root-scoped tags, then cuts a
  GitLab Release.
- There is deliberately **no deploy stage** in either: GPUStack pulls the
  images.

## GPUStack

`deploy/gpustack-backend.yaml` and `deploy/gpustack-backend-source.yaml` define
the custom backend. GPUStack appends `--model-path`, `--served-model-name`,
`--host`, `--port` to the entrypoint. `[planned]` the Go binary must parse
these flags before the backend YAML switches to the Go image; today
`cmd/server` reads environment variables only.

When GPUStack mounts a model directory, the backend must resolve files locally
and make **zero** network calls. Keep that behaviour when the ONNX backend
lands; do not break it by reordering the candidate lists.

## Local

```bash
BACKEND=fake go run ./cmd/server        # server with the fake backend
./scripts/smoke.sh http://127.0.0.1:8880
docker compose --profile cpu up -d      # port 8881
docker compose --profile gpu up -d      # port 8882
```

`scripts/smoke.sh` is bash + curl + grep. It checks `/health`, `/ready`,
`/v1/models`, `/v1/voices`, an MP3 synthesis and an `alloy` alias synthesis.
Keep it dependency-free. The alias check pins the alias contract in
`api-contract.md`: it fails against the Go server until the alias mapping
lands.