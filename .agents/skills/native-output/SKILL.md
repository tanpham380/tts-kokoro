---
name: native-output
description: The native output contract for the VieNeu-TTS v3 Turbo server and how to verify it. Use when touching app/audio.py, app/engine.py, app/backends/vieneu.py, app/server.py, streaming paths, or adding any audio processing stage.
---

# Native output contract

The server returns the model's own 48 kHz audio by default (`apply_watermark=False`). Nothing between the decoder and the client may alter samples unless explicitly opted in.

## The contract

- The decoder emits 48 kHz float32 mono waveforms. The default response joins chunks by plain concatenation.
- No crossfade, no gain, no peak normalization, and no watermark by default. Do not reintroduce `volume_multiplier`, `CROSSFADE_MS`, or `NORMALIZE_PEAK`.
- Opt-in seam smoothing (`SEAM_FADE`, `SEAM_TRIM`) stays OFF by default (recorded decision in `docs/rules/native-output.md`).
- Only Unicode NFC + whitespace cleanup + sentence/clause splitting runs before `sea-g2p`; nothing edits output audio.
- Chunk grouping changes how text is batched, not what the audio contains.

## Verify

- Grep `app/` response paths for filter vocabulary (`crossfade|volume|normalize_peak|gain`). Comments explaining the absence are fine; unapproved code is not.
- Assert `apply_watermark=False` in `app/backends/vieneu.py`.
- Assert exact equality in `pytest`: fake decoder samples appear byte-for-byte in Offline HTTP, SSE, and WebSocket responses when seam smoothing is off.
- Record any new audio-processing decision in `docs/rules/native-output.md` before coding it.
