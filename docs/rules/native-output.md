# Native output contract

The model's 48 kHz audio reaches the client unfiltered. This is the one contract the server must never break.

## The contract

- **VieNeu-TTS v3 Turbo** emits 48 kHz float32 mono waveforms. `apply_watermark` is fixed `False`. The default response joins decoded chunks by plain concatenation.
- No crossfade, no gain, no peak normalization, and no watermark by default. Do not reintroduce `volume_multiplier`, `CROSSFADE_MS`, or `NORMALIZE_PEAK`.
- Only Unicode NFC + whitespace cleanup + sentence/clause splitting runs before `sea-g2p`; there is no hardcoded Vietnamese regex normalizer in `app/`.
- Chunk grouping (first sentence alone, later sentences grouped up to `200` runes) changes how text is batched, not what the audio contains.
- The SDK's own inter-chunk pauses (0.3 s mid-sentence, 0.5 s between sentences, 0.7 s between paragraphs) are part of the native output: the decoder hands each group to the SDK with a 160-char chunk budget so the SDK re-splits and pauses at sentence boundaries. That join happens inside the SDK, before our plain concatenation; the server adds no processing of its own.

## Opt-in seam smoothing (recorded decision)

Boundary smoothing exists as an opt-in only and is **OFF by default**, so plain concatenation remains the default behaviour. It is enabled per deployment with `SEAM_SMOOTH_MS` (milliseconds, default `0`):

- `SEAM_SMOOTH_MS > 0` (e.g. `5`) applies `crossfade_seam` between adjacent decoded groups: a raised-cosine overlap-add blend over the last and first `SEAM_SMOOTH_MS / 1000 * 48000` samples of the two groups, removing DC-step clicks at chunk seams. The blend consumes the overlap, so the output is that many samples shorter per seam.
- `SEAM_SMOOTH_MS = 0` (the default) is plain concatenation: byte-identical to the native output.

## Watermark and consent (recorded decision)

- Watermark is **OFF by default** and fixed. The SDK flag passes
  `apply_watermark=True` to the `vieneu` SDK; the default stays `False`, so
  plain concatenation is unchanged.
- Cloned and trained voices record consent in the registry entry: owner,
  date, and source clip. `GET /v1/voices` exposes these fields.
- This is an audio-processing decision, recorded here before code.

## Speed resampling (recorded decision)

- The SDK's v3 Turbo has no `speed` argument. When a client sends
  `speed != 1.0`, the server applies a pitch-preserving time stretch
  (WSOLA: 1024-sample Hann window, 512-sample synthesis hop, analysis hop
  `round(512 * speed)`, ±256-sample overlap-region cross-correlation, pure
  NumPy) to the decoded 48 kHz float32 array after decode. Linear
  interpolation was the first attempt: it scaled duration but dragged the
  pitch with it (speed 1.5 = chipmunk); `ffmpeg -af atempo` was the second.
  WSOLA aligns each frame's leading overlap with the previous frame's
  trailing samples, keeping the vocal phase continuous, so the pitch never
  shifts. This is the only processing stage the `speed` parameter adds.
- `speed == 1.0` (the default) leaves the native output untouched: plain
  concatenation, no resampling.
- The resampling stage is opt-in per request and recorded here before
  code, per the audio-processing rule.

## Telephony resampling (recorded decision)

- Phone systems run 8 or 16 kHz while the backbone emits 48 kHz. The
  `sample_rate` extension (`48000|24000|16000|8000`, HTTP body or WS
  `session.update`) resamples at the edge with soxr's anti-aliased
  resampler (`quality="soxr_hq"`) after the speed stage, per chunk and per
  file. When `soxr` is not installed, a windowed-sinc low-pass at
  `0.45 * min(src, dst)` runs before interpolation. Linear interpolation
  was the first attempt: a 6x drop without a low-pass turns fricatives
  into metal.
- `sample_rate` absent or `48000` leaves the native output untouched: plain
  concatenation, no resampling.
- The cache key carries the output rate, so a 16 kHz response never serves a
  48 kHz entry.

## Verifying

- Grep `app/` response paths for filter vocabulary (`crossfade|volume|normalize_peak|gain`). Comments explaining the absence are fine; unapproved code is not.
- Verify `apply_watermark` defaults to `False` in `app/backends/vieneu.py` (there is no opt-in toggle any more).
- The decoder passes `max_chars=160` to the SDK so grouped text re-splits at sentence boundaries and gets the SDK's natural pauses; this changes batching and pauses, not audio content.
- Tests assert exact equality: the fake decoder's samples appear byte-for-byte in Offline HTTP, SSE, and WebSocket responses.
- A new audio-processing stage requires an explicit decision recorded here first.
