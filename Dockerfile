# syntax=docker/dockerfile:1
# --------------------------------------------------------------------------- #
# GPU image: real ONNX backend on CUDA. CGO on, -tags onnx, onnxruntime GPU
# build, defaults to BACKEND=onnx and fails fast when the model is missing.
#
# Mount the model directory at /models with kokoro_vi.onnx, config.json,
# sea_g2p.bin and voicepacks/.
#
# sea-g2p is the prebuilt shared library and header from the pnnbao97/sea-g2p
# GitHub release: no Rust toolchain in the image build.
# --------------------------------------------------------------------------- #

ARG GO_VERSION=1.27
# yalue/onnxruntime_go v1.38.1 calls GetApi(31), so the runtime must be
# onnxruntime 1.31.x (1.20.1 only supports API versions up to 20).
ARG ORT_VERSION=1.31.1
ARG CUDA=12.6.1
ARG SEA_G2P_VERSION=0.13.0

# --------------------------------------------------------------------------- #
# Stage 1: Builder
# --------------------------------------------------------------------------- #
FROM golang:${GO_VERSION} AS builder

ARG ORT_VERSION
ARG SEA_G2P_VERSION
ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl tar \
    && curl -fsSL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-gpu_cuda12-${ORT_VERSION}.tgz" \
        | tar -xz -C /usr/local --strip-components=1 --wildcards '*/lib/*' '*/include/*' \
    && rm -rf /var/lib/apt/lists/*

# Prebuilt sea-g2p C ABI: shared library plus the header declaring the six
# functions internal/text/normalize_onnx.go calls. The ELF magic check fails
# the build here on a truncated or corrupt download instead of at link time.
RUN curl -fsSL "https://github.com/pnnbao97/sea-g2p/releases/download/v${SEA_G2P_VERSION}/libsea_g2p_rs-linux-x86_64.so" \
        -o /usr/local/lib/libsea_g2p_rs.so \
    && curl -fsSL "https://github.com/pnnbao97/sea-g2p/releases/download/v${SEA_G2P_VERSION}/sea_g2p.h" \
        -o /usr/local/include/sea_g2p.h \
    && [ "$(head -c 4 /usr/local/lib/libsea_g2p_rs.so | od -An -tx1 | tr -d ' \n')" = "7f454c46" ]
# The normalizer dictionary baked into the image: the server falls back to it
# when the mounted model directory does not carry sea_g2p.bin.
RUN mkdir -p /usr/local/share/sea_g2p \
    && curl -fsSL "https://github.com/pnnbao97/sea-g2p/releases/download/v${SEA_G2P_VERSION}/sea_g2p.bin" \
        -o /usr/local/share/sea_g2p/sea_g2p.bin

WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download

COPY cmd ./cmd
COPY internal ./internal

ENV CGO_ENABLED=1 \
    CGO_CFLAGS="-I/usr/local/include" \
    CGO_LDFLAGS="-L/usr/local/lib -lonnxruntime -lsea_g2p_rs"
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
COPY --from=builder /usr/local/lib/libsea_g2p_rs.so* /usr/local/lib/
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
    ORT_EXECUTION_PROVIDER=cuda \
    ORT_SHARED_LIBRARY=/usr/local/lib/libonnxruntime.so

VOLUME ["/models"]

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=5 \
    CMD curl -fsS http://127.0.0.1:${PORT}/ready || exit 1

EXPOSE 8880

ENTRYPOINT ["/server"]
CMD ["--host", "0.0.0.0", "--port", "8880"]