# VieNeu-TTS v3 Turbo Serving Hot-Path Reference

Read this guide when editing `app/engine.py`, `app/backends/vieneu.py`, `app/train.py`, `app/audio.py`, or any GPU inference/profiling code.

## 1. Exact VieNeu-TTS v3 Turbo architecture (`config.json`)

Source: `pnnbao-ump/VieNeu-TTS-v3-Turbo` (SDK `vieneu==3.9.2`):

- **Architecture**: `VieNeuV3TurboForTTS` (`model_type: "vieneu_v3_turbo"`).
- **Backbone**: 12-layer Qwen3-style causal transformer (`hidden_size=768`, `intermediate_size=3072`, GQA `12` Q heads / `4` KV heads, `head_dim=64`, `max_position_embeddings=1024`, `rope_theta=10000`).
- **Acoustic decoder**: 2-layer transformer (`local_num_attention_heads=8`, `local_intermediate_size=2048`, learned slot-position embedding) predicting **RVQ-16** discrete codes (`n_vq=16`, `audio_vocab_size=1024`).
- **Audio codec**: `OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano` → **48,000 Hz** float32 mono waveform.
- **Phoneme vocab**: `text_vocab_size=419` (produced by **`sea-g2p`**; ids `13..42` reserved, `unk_token_id=43`).
- **Always pass `apply_watermark=False`** in `sdk.infer` / `sdk.infer_stream` to preserve native output.

## 2. Dual runtime paths (GPU PyTorch vs CPU ONNX)

- **GPU (`Dockerfile`, CUDA PyTorch)**: `vieneu` runs continuous batching + shared CUDA graphs across concurrent `infer_stream` calls (~`115 ms` TTFA, ~`1.1 GB` peak VRAM at 16 streams per upstream benchmarks). Supports `preset`, `cloned`, and LoRA `trained` voices.
- **CPU (`Dockerfile.cpu`, torch-free ONNX int8)**: uses pre-exported ONNX graphs (`onnx_int8/` / `onnx/`, ~`140 ms` TTFA). Supports `preset` and `cloned` voices; **`trained` voices are listed with `device: gpu` and refused with `503` + `Retry-After`**.

## 3. Eliminate sync stalls & preserve audio integrity

- **Never** double-normalize text before calling `sdk.infer` / `sdk.infer_stream` — pass Unicode-NFC raw text chunks only.
- **Never** call `.item()`, `.cpu()`, `.numpy()`, or `if tensor:` inside tight per-frame loops.
- **PCM16LE clamping**: always clamp float32 waveforms to `[-1.0, 1.0]` before scaling to `int16`, never wrap (wrapping turns loud peaks into audible clicks).
- **Streaming codecs**: never spawn a new `ffmpeg` process per chunk. HTTP streaming forces `wav` (`0xFFFFFFFF` sentinel header) or headerless `pcm`; WebSocket uses **one persistent streaming `ffmpeg` encoder per session** for `mp3`/`opus`/`aac`/`flac`.

## 4. Training subprocess isolation (`app/train.py`)

- Inference (~`1.1–2 GB` VRAM) and LoRA fine-tuning (~`6 GB` VRAM) share the GPU.
- Always launch `python -m vieneu_finetune train` via `asyncio.create_subprocess_exec` so an OOM kills only the training subprocess, never the serving process.
- Bound `TRAIN_MAX_QUEUE` (default `2`) and `TRAIN_MAX_CONCURRENCY` (default `1`). Gate registration on `scripts/wer.py` (`WER <= 0.30`).
- Swap `data/voices.json` atomically and hot-reload under a lock; in-flight jobs retain the voice object they resolved.

## 5. Cache & memory hygiene

- Batch LRU cache keyed by `sha256(text|voice|speed|format|sample_rate)` (48 kHz!), bounded by **both** entry count and total bytes.
- Never keep references to CUDA tensors in caches, request objects, exception tracebacks, or logs.

## 6. GPUStack & multi-model mounting

- GPUStack mounts the repo at `{{model_path}}` (may be read-only). Resolve weights and voice metadata locally with zero network calls when mounted; never write caches or training jobs inside `{{model_path}}` (use `HF_HOME` and `TRAIN_DATA_DIR`).

## 7. Profiling & quality checklist

1. Track breakdown: `g2p_rune_ms`, `queue_wait_ms`, `decode_ms`, `encode_ms`, `TTFA`, `RTF`, `dropped_words`, and `vieNeu_train_*` metrics.
2. Run `scripts/wer.py` after upgrading `vieneu`/`sea-g2p`, changing chunk splitting, or finishing a LoRA voice training job.
3. Use `torch.profiler` for GPU bottlenecks and `py-spy` for CPU/event-loop saturation.
