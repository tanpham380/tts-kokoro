---
name: engine-review
description: Read-only audit of a diff to the VieNeu-TTS v3 Turbo serving layer (app/engine.py, app/backends/vieneu.py, app/train.py, app/server.py, app/cache.py, app/audio.py) for concurrency, TTFA scheduling, G2P-first compliance, training isolation, backpressure, native output, and audio encoding correctness. Use when reviewing serving PRs or diagnosing slow/503/click behavior.
---

# Engine review (VieNeu-TTS v3 Turbo)

Read-only review of changes to the serving layer. Report concrete findings with `file:line` references; do not edit unless asked.

## 1. One-owner decode path & training isolation

- Does any route handler call the model outside `EngineCore`?
- Is a lock held across an `await` or across a decode launch?
- Do G2P rune counting, `ffmpeg` encoding, dataset prep, or LoRA training run directly on the `asyncio` event loop?
- Does LoRA training run in an isolated subprocess so CUDA OOM cannot kill inference?

## 2. G2P-first compliance (no hardcoded Vietnamese preprocessing)

- Did any commit reintroduce regex number/date/unit expanders or TSV word tables in `app/`?
- Is text passed to `VieNeuDecoder` with Unicode NFC only (no double normalization, no stripped English spans)?
- Is `dropped_words` tracked and `== 0` on mixed Vi/En samples?

## 3. TTFA, chunk grouping & fairness

- Does the first sentence still decode alone for fast TTFA?
- Do later sentences group up to `CHUNK_TARGET_PHONEMES` (200 runes) and split past `510` at clause breaks without truncating?
- Does chunk 0 of a newly admitted job get priority, followed by round-robin fairness?
- Is a job limited to at most one chunk in flight, with a single owner closing its output channel?

## 4. Backpressure & cancellation

- Are `MAX_ACTIVE_JOBS`, `MAX_QUEUE`, `TRAIN_MAX_QUEUE`, and LRU cache (entries + bytes) all bounded?
- Does saturation return `503` with `Retry-After` set **before** sending status?
- Does disconnect or WebSocket `cancel` (barge-in) abort queued chunks and reap any active `ffmpeg`/train subprocess immediately?
- On CPU deployments, are `trained` voices refused with `503` + `Retry-After`?

## 5. Audio, seam & native output contract

- Is `apply_watermark=False` passed to `sdk.infer` / `sdk.infer_stream`?
- Are `PCM16LE` conversions clamped to `[-1.0, 1.0]` before scaling (never wrapping)?
- Do streaming lossy formats (`mp3`/`opus`/`aac`/`flac`) reuse one persistent encoder per session?
- Grep response paths for filter vocabulary (`crossfade|volume|normalize_peak|gain`). Opt-in `SEAM_FADE`/`SEAM_TRIM` must stay off by default.

## 6. Cache key & sample rate safety

- Does the batch cache key include `text`, `voice`, `speed`, `format`, and `sample_rate` (`48000`)?
- Does hot reload of `data/voices.json` and `PATCH /v1/config` swap under a lock so in-flight jobs stay consistent?
