# VieNeu-TTS v3 Turbo Python Rebuild & Dynamic-Config Summary

Author: `tts-architect` | Detailed implementation spec: [docs/specs/vieneu-v3-engine.md](../specs/vieneu-v3-engine.md) | Runtime: Python >= 3.11 (`vieneu==3.9.2`, 48 kHz, FastAPI, GPUStack Linux Docker).

## 1. Simplification Summary

- **Kokoro-82M removed:** zero `kokoro-vietnamese` weights, zero 24 kHz voicepack hacks, zero Go prototype code in the live path.
- **Hardcoded Vietnamese regex/TSV preprocessing removed:** deleted `app/text/` and `tests/test_text.py`. Raw Unicode-NFC text goes straight into **`sea-g2p`** (bundled with `vieneu==3.9.2`, Rust core).
- **Minimal `.env` + dynamic config:** only 5 active vars in `.env.example`; startup `auto_tune` derives defaults from hardware probes, and `GET/PATCH /v1/config` updates tunables at runtime without restart.

## 2. Algorithms Used

| Stage | Algorithm / Design |
|---|---|
| **Frontend & G2P** | Unicode NFC + `split_sentences` + recursive clause split (`fit_text`, depth ≤ 8) → **`sea-g2p`** (`SEAPipeline(lang="vi")`) handles all Vi/En normalization, code-switching, and phonemization into 419 tokens. Zero regex double-normalization. |
| **Acoustic Backbone & Codec** | **VieNeu-TTS v3 Turbo** (`VieNeuV3TurboForTTS`): 12-layer Qwen3-style causal transformer (GQA 12/4, KV cache) + 2-layer RVQ-16 acoustic decoder + `MOSS-Audio-Tokenizer-Nano` → **48 kHz** float32 mono (`apply_watermark=False`). |
| **GPU vs CPU Runtime** | GPU (`Dockerfile`): PyTorch continuous batching + shared CUDA graphs (`~115 ms` TTFA, `~1.1 GB` VRAM at 16 streams). CPU (`Dockerfile.cpu`): torch-free ONNX int8 (`~140 ms` TTFA). |
| **TTFA Chunk Grouping** | Sentence 0 decodes alone (fast TTFA); later sentences group up to `CHUNK_TARGET_PHONEMES` (`200` runes); split past `510` runes at clause breaks. |
| **Scheduler & Backpressure** | Single `EngineCore` owner; chunk-0 priority + round-robin fairness (max 1 chunk in flight per job); one admission cap `MAX_INFLIGHT_REQUESTS` over running plus waiting requests (`503` + `Retry-After` `1..60 s`), no queue timeout. |
| **Caching & Audio** | Bounded LRU batch cache (entries + bytes, key `sha256(text|voice|speed|format|sample_rate=48000)`); `to_pcm16le` clamping `[-1.0, 1.0]`; plain concatenation default. |
| **LoRA Voice Training (GPU)** | Isolated `asyncio.create_subprocess_exec` (`queued → preparing → training → merging → registering → ready`), `TRAIN_MAX_QUEUE=2`, WER gate `<= 0.30`, atomic hot reload of `data/voices.json`. |

## 3. Agent Transport Surface (Offline, SSE, WebSocket)

- **Offline (buffered):** `POST /v1/audio/speech` (`mp3`/`wav`/`flac`/`aac`/`opus`/`pcm`, 48 kHz, `X-Cache: HIT|MISS`).
- **SSE / raw stream:** `POST /v1/audio/speech` with `stream=true` (`stream_format=sse` emits `speech.audio.delta` + `speech.audio.done` + `[DONE]` with `X-Accel-Buffering: no`; `stream_format=audio` emits raw WAV sentinel or headerless PCM).
- **WebSocket (barge-in):** `GET /v1/audio/speech/ws` (`start`, `append` asymmetric 400-char clause accumulator, `flush`, instant `cancel`, `end`; 1 persistent streaming `ffmpeg` encoder per session for lossy codecs).
- **Dynamic config & training:** `GET/PATCH /v1/config`, `POST/GET/DELETE /v1/voices/train*`, plus `/v1/voices`, `/v1/models`, `/health`, `/ready`, `/live`, `/metrics`.

## 4. Dynamic Config (`auto_tune` + `.env`)

Active `.env.example` keys: `MODEL`, `HOST`, `PORT`, `DEVICE`, `LOG_LEVEL` (optional `API_KEY`, `HF_TOKEN`). Everything else auto-tunes at startup (overridable via env or `PATCH /v1/config`):

| Setting | Dynamic formula / source |
|---|---|
| `device` | `cuda` if available; else `mps`; else `cpu`. |
| `max_concurrency` | CUDA: `2` if `free_vram_gb >= 12` else `1`; CPU: `1`. |
| `max_inflight_requests` | `256` (env `MAX_INFLIGHT_REQUESTS`; `0` disables the cap). |
| `cache_max_bytes` | `clamp(128 MiB..1 GiB, 5% avail_ram)`. |
| `chunk_target_phonemes` | `200` runes (runtime-tunable via `/v1/config`). |
| `default_voice` | First available preset from `vieneu.list_preset_voices()`. |
| `train_max_queue` / `train_wer_max` | `2` / `0.30` (GPU only; CPU refuses trained voices with `503`). |
