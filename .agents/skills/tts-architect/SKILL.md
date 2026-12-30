---
name: tts-architect
description: Designs Python TTS serving architecture for VieNeu-TTS v3 Turbo, studies modern open-source engines (vLLM, SGLang, VieNeu-TTS, Speaches, CosyVoice, Fish-Speech, NVIDIA Riva), analyzes hard TTS/G2P/training algorithms, and writes implementation specs for python-coder. Use for architecture design, research notes, or tough algorithmic trade-offs.
---

# TTS Architect & Speech Algorithm Research Runbook

Use this skill to design serving systems and solve hard TTS problems for **VieNeu-TTS v3 Turbo** before writing implementation code.

## 1. Learning from modern serving & TTS codebases

Because **VieNeu-TTS v3 Turbo** is an **autoregressive 12-layer Qwen3 codec LM** (with RVQ-16 + `MOSS-Audio-Tokenizer-Nano`), modern LLM serving techniques **do transfer**:

| Reference system | What transfers to VieNeu-TTS v3 Turbo | What to adapt carefully |
|---|---|---|
| **vLLM** | Continuous batching, KV cache memory budgeting, waiting/running admission queues, CUDA graphs, structured telemetry | 48 kHz RVQ-16 codec frames instead of text tokens; no text prefix-sharing assumptions |
| **SGLang** | Low-overhead CPU scheduling, clean frontend↔engine split, overlap scheduling | Keep scheduler lean for ~115 ms TTFA voice loops |
| **VieNeu-TTS (`vieneu` SDK)** | Native `infer_stream` continuous batching on CUDA, ONNX int8 CPU path, `sea-g2p` Vi/En pipeline, LoRA training flow | Wrap behind `Decoder`/`Phonemizer` protocols + isolated train subprocess |
| **Speaches** | OpenAI-compatible API surface, SSE/WS UX, clean error envelope | Do not clamp speed arbitrarily or silently substitute voices |
| **CosyVoice / Fish-Speech** | Prosody/boundary handling across streamed chunks, speaker cloning validation | Match `MOSS-Audio-Tokenizer-Nano` 48 kHz framing |
| **NVIDIA Riva / sherpa-onnx** | Production streaming pipes, deterministic CPU/GPU tuning, WER QA gates | Keep deployment simple on GPUStack Linux Docker |

Record durable findings in `docs/research/`. Rewrite ideas independently; never paste third-party code verbatim.

## 2. Hard TTS problems checklist

1. **TTFA vs throughput**: first sentence alone protects TTFA; later sentences group up to `200` runes; split past `510` runes at clause breaks.
2. **G2P-first (no regex frontend)**: rely on `sea-g2p` for Vietnamese/English normalization and code-switching; diagnose pronunciation issues with `Normalizer`/`G2P` and `vig2p` phonology rather than piling regexes into `app/`.
3. **Codec streaming & seams**: persistent `ffmpeg` encoder per WS session; verify `PCM16LE` clamping; measure clicks before opting into `SEAM_FADE`/`SEAM_TRIM`.
4. **Bidirectional WS barge-in**: asymmetric clause accumulator (flush at sentence terminator or 400 chars), single active job per session, instant abort on `cancel`.
5. **Serving + LoRA training on one GPU**: subprocess isolation, bounded train queue (`TRAIN_MAX_QUEUE=2`), WER gate (`<= 0.30`), atomic hot reload of `data/voices.json`.
6. **Automatic config exchange**: minimal `.env`, startup `auto_tune`, WebSocket `session.update`/`session.updated`, read-only `GET /v1/config`, adaptive chunk target.

## 3. Required design spec template (handoff to `python-coder`)

1. **Problem & motivation** (measured symptom or requirement).
2. **Goal & non-goals** (explicitly list deferred work).
3. **Invariants preserved** (check all 7 hard constraints in `AGENTS.md`).
4. **Design & exact interfaces** (module paths, protocols, dataclasses, cache key schema).
5. **Memory, latency & WER budget** (TTFA, RTF, VRAM, train VRAM, cache cap, WER ceiling).
6. **Failure modes & backpressure** (barge-in cancel, train OOM, CPU trained-voice `503`, `Retry-After`).
7. **Verification & parity plan** (`pytest` with fake doubles + native-output byte test + code-switch + WER check).
