---
name: native-output
description: The native output contract for the TTS server and how to verify it. Use when touching a response path, an encoding function, or adding any audio processing stage.
---

# Native output contract

The server returns the model's own audio. Nothing between the decoder and the client may edit it.

## The contract

- The decoder emits the voice's audio. The response is that audio, chunks joined by plain concatenation.
- No crossfade, no gain, no peak normalization. The `volume_multiplier` parameter and the `CROSSFADE_MS` / `NORMALIZE_PEAK` settings are gone; do not reintroduce them.
- The text frontend (`internal/text/`) prepares input: numbers, dates, units, standalone letters become spoken words before G2P. It runs before the model, never after.
- Chunk grouping changes how audio is batched, not what it contains.

## Why this shape

Kokoro-FastAPI normalizes input and serves the model's PCM; OpenAI TTS streams the model's audio with no server-side filtering. Server-side output processing is the outlier.

## Verify

- Grep the response path for filter vocabulary (`crossfade|volume|normalize_peak|gain`). Comments explaining the absence are fine; code is not.
- Assert exact equality in tests: the fake decoder's samples appear byte-for-byte in the response body.
- A new processing stage requires an explicit decision recorded in the rule first.
