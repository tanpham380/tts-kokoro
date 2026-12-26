# Build & Deploy Rules

## Images

| File | Base | Status |
|---|---|---|
| `Dockerfile` | `golang:1.27` builder, `debian:bookworm-slim` runtime, `DEVICE=cuda` | `[exists]` Go build |
| `Dockerfile.cpu` | same, `DEVICE=cpu` | `[exists]` Go build |

Both are two-stage: the builder compiles `cmd/server` with `CGO_ENABLED=0`, so
the binary is static and runs on any amd64 host. The runtime stage adds
`ffmpeg` (lossy codecs: mp3, opus, aac), `curl` (healthcheck) and
`ca-certificates`. The server runs with `BACKEND=fake` until the real ONNX
backend lands behind the `onnx` tag; that build adds onnxruntime and the
prebuilt sea-g2p shared library and header downloaded from the
`pnnbao97/sea-g2p` GitHub release (no Rust toolchain), plus the
`sea_g2p.bin` dictionary mounted with the model.

- Keep `GO_VERSION` in step between the two Dockerfiles and the Go version in
  `.github/workflows/docker.yml`.
- `HF_HOME=/cache/huggingface` is a declared `VOLUME`. Do not move it without
  updating `docker/docker-compose.yaml`.

## CI

- `.github/workflows/docker.yml` triggers on tags matching `v*` (and manual
  dispatch). It runs `go build`, `go vet`, `go test`, then builds both images
  and pushes them to Docker Hub (`phamthanhtanlop92/tts-kokoro-vie`) as
  `:<tag>-gpu` / `:<tag>-cpu`.
- `.gitlab-ci.yml` triggers only on tags matching `^v-?.*-release$`, builds
  with `buildx`, pushes registry-scoped and root-scoped tags, then cuts a
  GitLab Release.
- There is deliberately **no deploy stage** in either: GPUStack pulls the
  images.

## GPUStack

`deploy/gpustack-backend.yaml` and `deploy/gpustack-backend-source.yaml` define
the custom backend. GPUStack appends `--model-path`, `--served-model-name`,
`--host`, `--port` to the entrypoint. `[exists]` the Go binary parses these
flags plus `--device`, `--default-voice`, `--api-key`, `--max-concurrency`,
`--max-queue`, `--log-level`, `--cors-origins`, `--preload`, `--warmup`. A flag
left unset stays empty so the environment variable still applies.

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
`docs/rules/tts.md`: it passes against the Go server because `parseSpeech`
maps `text`/`prompt`/`format`/`enable_streaming`.