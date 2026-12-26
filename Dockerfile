# syntax=docker/dockerfile:1
# --------------------------------------------------------------------------- #
# GPU image: static Go server on debian slim.
#
# Two stages. The builder compiles cmd/server with CGO disabled, so the binary
# is static and runs on any amd64 host. The runtime stage adds ffmpeg (lossy
# codecs: mp3, opus, aac), curl (healthcheck) and ca-certificates.
#
# The real ONNX backend lands behind the `onnx` build tag; until then the
# server runs with BACKEND=fake and serves the engine's contract without the
# model. DEVICE=cuda marks this variant for GPU workers.
# --------------------------------------------------------------------------- #

ARG GO_VERSION=1.27

# --------------------------------------------------------------------------- #
# Stage 1: Builder
# --------------------------------------------------------------------------- #
FROM golang:${GO_VERSION} AS builder

WORKDIR /src

# Module files first so the download layer survives source-only changes.
COPY go.mod go.sum ./
RUN go mod download

COPY cmd ./cmd
COPY internal ./internal

RUN CGO_ENABLED=0 GOOS=linux go build -trimpath -ldflags="-s -w" -o /out/server ./cmd/server

# --------------------------------------------------------------------------- #
# Stage 2: Runtime
# --------------------------------------------------------------------------- #
FROM debian:bookworm-slim AS runtime

ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /out/server /server

ENV HOST=0.0.0.0 \
    PORT=8880 \
    MODEL_PATH=contextboxai/Kokoro-Vietnamese \
    SERVED_MODEL_NAME=Kokoro-Vietnamese \
    DEFAULT_VOICE=diem_trinh \
    DEVICE=cuda \
    PRELOAD=true \
    LOG_LEVEL=info \
    BACKEND=fake

# Keep downloaded voicepacks and the HF model across container restarts.
VOLUME ["/cache/huggingface"]

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=5 \
    CMD curl -fsS http://127.0.0.1:${PORT}/ready || exit 1

EXPOSE 8880

ENTRYPOINT ["/server"]
CMD ["--host", "0.0.0.0", "--port", "8880"]