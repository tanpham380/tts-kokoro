# syntax=docker/dockerfile:1
# --------------------------------------------------------------------------- #
# GPU image: real ONNX backend on CUDA. CGO on, -tags onnx, onnxruntime GPU
# build, defaults to BACKEND=onnx and fails fast when the model is missing.
#
# Mount the model directory at /models with kokoro_vi.onnx, config.json,
# sea_g2p.bin and voicepacks/.
# --------------------------------------------------------------------------- #

ARG GO_VERSION=1.27
ARG ORT_VERSION=1.20.1
ARG CUDA=12.6.1

# --------------------------------------------------------------------------- #
# Stage 1: Builder
# --------------------------------------------------------------------------- #
FROM golang:${GO_VERSION} AS builder

ARG ORT_VERSION
ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl tar \
    && curl -fsSL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-gpu-${ORT_VERSION}.tgz" \
        | tar -xz -C /usr/local --strip-components=1 --wildcards '*/lib/*' '*/include/*' \
    && rm -rf /var/lib/apt/lists/*

COPY docker/sea-g2p/ /opt/sea-g2p/

WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download

COPY cmd ./cmd
COPY internal ./internal

ENV CGO_ENABLED=1 \
    CGO_CFLAGS="-I/usr/local/include -I/opt/sea-g2p" \
    CGO_LDFLAGS="-L/usr/local/lib -L/opt/sea-g2p -lonnxruntime -lseag2p_rs"
RUN go build -tags onnx -trimpath -ldflags="-s -w" -o /out/server ./cmd/server

# --------------------------------------------------------------------------- #
# Stage 2: Runtime (CUDA base so the GPU onnxruntime build finds its drivers)
# --------------------------------------------------------------------------- #
FROM nvidia/cuda:${CUDA}-base-ubuntu22.04 AS runtime

ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local/lib/libonnxruntime.so* /usr/local/lib/
COPY --from=builder /opt/sea-g2p/libsea_g2p_rs.so* /usr/local/lib/
RUN ldconfig

WORKDIR /app
COPY --from=builder /out/server /server

ENV HOST=0.0.0.0 \
    PORT=8880 \
    MODEL_PATH=/models \
    SERVED_MODEL_NAME=Kokoro-Vietnamese \
    DEFAULT_VOICE=diem_trinh \
    DEVICE=cuda \
    PRELOAD=true \
    LOG_LEVEL=info \
    BACKEND=onnx \
    ORT_EXECUTION_PROVIDER=cuda

VOLUME ["/models"]

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=5 \
    CMD curl -fsS http://127.0.0.1:${PORT}/ready || exit 1

EXPOSE 8880

ENTRYPOINT ["/server"]
CMD ["--host", "0.0.0.0", "--port", "8880"]