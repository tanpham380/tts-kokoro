# syntax=docker/dockerfile:1
# --------------------------------------------------------------------------- #
# GPU image: Python 3.11 + the vieneu SDK on CUDA torch (torch==2.8.0).
#
# GPUStack mounts the model at {{model_path}} and feeds it to the server
# through the VIENEU_REPO env var; the image itself carries no weights.
# ffmpeg powers the lossy codecs (mp3, aac, opus) for batch responses and the
# persistent WebSocket encoder.
# --------------------------------------------------------------------------- #
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/cache/huggingface \
    TRAIN_DATA_DIR=/cache/train \
    HOST=0.0.0.0 \
    PORT=8880

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv

COPY pyproject.toml README.md ./
COPY app ./app
COPY vieneu_finetune ./vieneu_finetune
COPY scripts ./scripts

RUN pip install --no-cache-dir ".[cuda]"

ENV VIENEU_PRECISION=fp32

EXPOSE 8880
VOLUME ["/cache/huggingface", "/cache/train"]
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8880/health || exit 1

CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8880"]
