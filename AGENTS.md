# AGENTS.md: vieneu-tts-server (Python)

This file is the always-on entry point for AI agents in this repository. It holds hard constraints, role boundaries, and pointers to detailed rules in `docs/rules/`. One fact, one home: do not repeat rule content here.

## Plain language rules

Apply these rules to every reply, commit message, design doc, and code comment:

- Lead with a one-sentence conclusion. Follow with evidence, then details.
- Keep sentences short (about 25 words or fewer). Use active voice and present tense.
- Define each term or abbreviation the first time you use it, unless common in software (API, URL, JSON).
- Prefer the plain word. Use one term per concept. Keep exact names, paths, commands, and numbers unchanged.
- Use lists and headings instead of long paragraphs.
- Mark guesses as "likely" or "unverified". Report failed checks as failures.

### Project glossary

- **TTS**: text-to-speech. This server synthesizes Vietnamese and English code-switched speech.
- **VieNeu-TTS v3 Turbo**: the model (`pnnbao-ump/VieNeu-TTS-v3-Turbo`, SDK `vieneu==3.9.2`): 12-layer Qwen3-style backbone + 2-layer RVQ-16 acoustic decoder + `MOSS-Audio-Tokenizer-Nano` codec at **48 kHz**.
- **G2P (`sea-g2p`)**: grapheme-to-phoneme engine (Rust core) bundled with `vieneu`. Handles Vietnamese/English normalization and phonemization internally — **no hardcoded regex/TSV normalizer exists in `app/`**.
- **TTFA**: time to first audio — latency from request arrival to the first playable audio chunk (~115 ms GPU / ~140 ms CPU int8 via `infer_stream`).
- **EngineCore**: the single worker owner (`app/engine.py`) that schedules decodes and manages loaded models.
- **Continuous batching & KV cache**: autoregressive request interleaving used on the GPU PyTorch path of VieNeu-TTS v3 Turbo's 12-layer Qwen3 backbone.
- **Voice kinds**: `preset` (25 built-in voices), `cloned` (3–8 s reference clip), and `trained` (LoRA fine-tune, GPU-only).
- **Chunk grouping**: decoding the first sentence alone (fast TTFA), then grouping later sentences up to `CHUNK_TARGET_PHONEMES` (200 runes) and splitting past `510` runes.
- **SSE**: server-sent events over HTTP, used for streaming base64 PCM audio chunks.
- **Native output**: decoder 48 kHz samples joined by plain concatenation (`apply_watermark=False`, opt-in seam smoothing off by default).
- **Dynamic config**: minimal `.env` plus startup `auto_tune` and runtime `GET/PATCH /v1/config`.
- **GPUStack**: the serving platform that downloads a Hugging Face repo, mounts it at `{{model_path}}`, and launches our container.
- **vLLM**: the reference serving architecture for continuous batching, KV cache, admission control, and bounded backpressure.

## Project overview

Vietnamese + English TTS server in **Python >= 3.11** (`vieneu-tts-server` in `pyproject.toml`, managed with `uv`, `ruff`, `pytest`), powered exclusively by **VieNeu-TTS v3 Turbo** (`pnnbao-ump/VieNeu-TTS-v3-Turbo`, `vieneu==3.9.2`, 48 kHz), deployed on **GPUStack** via **Linux Docker images** (`Dockerfile` GPU PyTorch continuous batching; `Dockerfile.cpu` torch-free ONNX int8).

Provides OpenAI-compatible `POST /v1/audio/speech` (Offline binary, SSE, raw audio stream), bidirectional WebSocket `GET /v1/audio/speech/ws` with barge-in cancel, `/v1/voices`, `/v1/voices/train*` (GPU LoRA training service), `/v1/config` (dynamic runtime config), `/v1/models`, health probes, and metrics.

All Kokoro-82M code, the Go prototype, and hardcoded Vietnamese regex/TSV text preprocessing (`app/text/`) have been removed.

## Agent role split

- **`tts-architect`** (`.agents/agents/tts-architect.md`, `mode: primary`): principal TTS systems architect and speech algorithm engineer. Studies modern serving and TTS codebases (vLLM, SGLang, VieNeu-TTS, Speaches, CosyVoice, Fish-Speech, NVIDIA Riva, `sea-g2p`), owns `docs/specs/`, `docs/research/`, `docs/rules/`, and reviews diffs.
- **`python-coder`** (`.agents/agents/python-coder.md`, `mode: all`): senior Python TTS implementation engineer. Owns `app/`, `tests/`, `scripts/`, `Dockerfile`, `Dockerfile.cpu`, `deploy/gpustack-backend.yaml`, and `pyproject.toml`. Uses `python-pro`, `g2p-frontend`, `native-output`, and `validate`.

## How tools load `.agents/`

- **Antigravity** reads root `AGENTS.md`, `.agents/rules/core.md`, `.agents/agents/*.md`, and `.agents/skills/*/SKILL.md` natively (progressive disclosure; 24 KB per-file rule cap).
- **OpenCode** reads root `AGENTS.md` and `.agents/skills/` natively, loads `.agents/rules/core.md` via `opencode.json` (`instructions`), and discovers `.agents/agents/*.md` via `.opencode/agents -> ../.agents/agents`.
- **Neither tool** auto-loads `docs/rules/`. Read every required rule in the table below before editing.

## Build / test / verify

```bash
uv run ruff check app tests scripts
uv run ruff format --check app tests scripts
uv run pytest
```

Default tests need no GPU, no network, and no model download (use fake `Decoder`, `Phonemizer`, and trainer subprocess doubles).

## Where to find things

| Topic | File |
|-------|------|
| Always-on bootstrap: universal gates | `.agents/rules/core.md` |
| Customization index & SSOT rules | `.agents/README.md` |
| Architect profile | `.agents/agents/tts-architect.md` |
| Python coder profile | `.agents/agents/python-coder.md` |
| Skills: `python-pro`, `tts-architect`, `g2p-frontend`, `engine-review`, `native-output`, `validate` | `.agents/skills/` |
| Active VieNeu-TTS v3 Turbo engine & training spec | `docs/specs/vieneu-v3-engine.md` |
| Rebuild, algorithm & dynamic-config summary | `docs/research/python-rebuild-spec.md` |
| Vietnamese TTS model comparison | `docs/research/vietnamese-tts-comparison.md` |
| GPUStack TTS compatibility contract | `docs/research/gpustack-tts-compat.md` |
| Production gap vs VoxBox and VoiceStudio | `docs/research/production-gap.md` |
| Serving optimization research (vieneu 3.9.2 internals) | `docs/research/serving-optimization.md` |
| Production hardening spec (algorithms 1–3, P0 fixes) | `docs/specs/production-hardening.md` |
| Adaptive config exchange spec (OpenAI/WS standards, adaptive controller) | `docs/specs/adaptive-config-exchange.md` |
| Server rules: G2P, chunk grouping, scheduler, cache, voices, API, WS, `/v1/config` | `docs/rules/tts.md` |
| Native output contract & opt-in seam smoothing | `docs/rules/native-output.md` |
| Python standards & target layout | `docs/rules/python-standards.md` |
| Docker images, CI, GPUStack backend, smoke test | `docs/rules/deploy.md` |
| GPUStack backend manifests | `deploy/gpustack-backend.yaml`, `deploy/gpustack-backend-source.yaml` |
| Linux Docker images | `Dockerfile`, `Dockerfile.cpu` |

## Required rules (read before editing)

| Directory / work type | Required rules / skills |
|-----------------------|-------------------------|
| `app/engine.py`, `app/train.py`, `app/cache.py` | `tts.md` + `python-standards.md` + skill `python-pro` |
| `app/backends/vieneu.py` | `tts.md` + `python-standards.md` + skill `g2p-frontend` + skill `python-pro` |
| `app/server.py`, `app/audio.py`, `app/schemas.py` | `tts.md` + `native-output.md` + `python-standards.md` + skill `native-output` |
| `app/voices.py`, `app/config.py` | `tts.md` + `python-standards.md` + skill `python-pro` |
| `deploy/`, `Dockerfile`, `Dockerfile.cpu` | `deploy.md` + `python-standards.md` |
| Architecture specs, `docs/research/`, hard TTS algorithms | `tts.md` + `docs/specs/vieneu-v3-engine.md` + skill `tts-architect` |
| Any engine or serving PR review | skill `engine-review` |
| Docs under `.agents/` | `.agents/README.md` |

## Hard constraints (details: `docs/rules/`)

1. **Native output contract.** 48 kHz decoder samples reach clients by plain concatenation (`apply_watermark=False`); no crossfade, gain, or peak filter by default. Detail: `docs/rules/native-output.md`.
2. **G2P-first, zero regex normalizer.** Never add hardcoded Vietnamese regexes or TSV word tables in `app/`. Feed Unicode-NFC text directly into `sea-g2p` (inside `vieneu`) to avoid double normalization and broken English code-switching.
3. **Chunk grouping is the performance lever.** Decode the first sentence alone (fast TTFA); group later sentences up to `CHUNK_TARGET_PHONEMES` (200 runes) and split past `510` at clause breaks.
4. **One owner of the decode path.** Only `EngineCore` touches model weights and CUDA state; the cache serves repeats. Training runs in an isolated subprocess (never OOMs inference).
5. **Never block the `asyncio` event loop.** G2P rune counting, `ffmpeg` encoding, decode calls, and LoRA training run off the event loop.
6. **Backpressure, not slowdown.** One admission cap over running plus waiting requests (`MAX_QUEUE`, auto-tuned from RAM), bounded train queue, and bounded LRU cache (entries + bytes); when full, shed with `503` + `Retry-After`.
7. **Inference behind protocols + voice registry as data.** `Decoder` and `Phonemizer` protocols allow GPU-free `pytest` with fake doubles; voices persist in `data/voices.json`.

## Keep in sync (same commit or PR)

- Route, SSE event, WebSocket message, `/v1/config`, or `/v1/voices/train*` change: update `docs/rules/tts.md`.
- Audio processing / seam decision: record in `docs/rules/native-output.md` first.
- Docker/GPUStack/CI change: update `docs/rules/deploy.md`.
- New rule, skill, or profile: update `.agents/README.md` and the pointer table above.

## Acceptance requirements

- Run `ruff check app tests scripts`, `ruff format --check app tests scripts`, and `pytest` before finishing; report exact results.
- Prove the native output contract with a test asserting fake decoder samples reach clients byte-for-byte.
- Confirm mixed Vi/En code-switching passes through untouched (NFC only) with `dropped_words == 0`.
