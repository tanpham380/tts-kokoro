# Native output contract

The model's 48 kHz audio reaches the client unfiltered. This is the one contract the server must never break.

## The contract

- **VieNeu-TTS v3 Turbo** emits 48 kHz float32 mono waveforms. `apply_watermark` follows the `VIENEU_WATERMARK` toggle and is `False` by default. The default response joins decoded chunks by plain concatenation.
- No crossfade, no gain, no peak normalization, and no watermark by default. Do not reintroduce `volume_multiplier`, `CROSSFADE_MS`, or `NORMALIZE_PEAK`.
- Only Unicode NFC + whitespace cleanup + sentence/clause splitting runs before `sea-g2p`; there is no hardcoded Vietnamese regex normalizer in `app/`.
- Chunk grouping (first sentence alone, later sentences grouped up to `200` runes) changes how text is batched, not what the audio contains.

## Opt-in seam smoothing (recorded decision)

Boundary smoothing exists as an opt-in only and is **OFF by default**, so plain concatenation remains the default behaviour. It is enabled per deployment with `SEAM_FADE` and `SEAM_TRIM`:

- `SEAM_FADE` applies a raised-cosine fade-out to a chunk tail and fade-in to the next chunk head over `SeamFadeMs` (default 4 ms) to remove clicks at a seam.
- `SEAM_TRIM` trims silence below `SeamTrimRMS` at the seam, capped so it never clips a spoken Vietnamese word. The two flags are independent.

With both flags off, the output is byte-identical to plain concatenation.

## Watermark and consent (recorded decision)

- Watermark is opt-in and **OFF by default**. `VIENEU_WATERMARK=1` passes
  `apply_watermark=True` to the `vieneu` SDK; the default stays `False`, so
  plain concatenation is unchanged.
- Cloned and trained voices record consent in the registry entry: owner,
  date, and source clip. `GET /v1/voices` exposes these fields.
- This is an audio-processing decision, recorded here before code.

## Speed resampling (recorded decision)

- The SDK's v3 Turbo has no `speed` argument. When a client sends
  `speed != 1.0`, the server applies time-domain resampling (pitch kept)
  to the decoded 48 kHz float32 array after decode. This is the only
  processing stage the `speed` parameter adds.
- `speed == 1.0` (the default) leaves the native output untouched: plain
  concatenation, no resampling.
- The resampling stage is opt-in per request and recorded here before
  code, per the audio-processing rule.

## Verifying

- Grep `app/` response paths for filter vocabulary (`crossfade|volume|normalize_peak|gain`). Comments explaining the absence are fine; unapproved code is not.
- Verify `apply_watermark` defaults to `False` in `app/backends/vieneu.py` (the `VIENEU_WATERMARK` toggle is the only opt-in).
- The decoder passes `max_chars=1024` to the SDK so each engine group is one SDK chunk; this changes batching, not audio content.
- Tests assert exact equality: the fake decoder's samples appear byte-for-byte in Offline HTTP, SSE, and WebSocket responses.
- A new audio-processing stage requires an explicit decision recorded here first.
