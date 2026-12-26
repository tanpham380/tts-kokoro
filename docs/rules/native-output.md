# Native output contract

The model's audio reaches the client unfiltered. This is the one contract the server must never break.

## The contract

- The decoder emits the voice's audio. The response is that audio, chunks joined by plain concatenation.
- No crossfade, no gain, no peak normalization. The `volume_multiplier` request parameter and the `CROSSFADE_MS` / `NORMALIZE_PEAK` settings are gone; do not reintroduce them.
- The text frontend (`internal/text/`) prepares input: numbers, dates, units, standalone letters become spoken words before G2P. It runs before the model, never after.
- Chunk grouping (first sentence alone, later sentences grouped to the phoneme target) changes how audio is batched, not what it contains.

## Why this shape

Kokoro-FastAPI normalizes input and serves the model's PCM; OpenAI TTS streams the model's audio with no server-side filtering. Server-side output processing is the outlier.

## Opt-in seam smoothing (recorded decision)

Boundary smoothing exists but is OFF by default, so the contract above is the
default behaviour. It is enabled per deployment with `SEAM_FADE` and `SEAM_TRIM`
(`Settings.SeamFade` / `Settings.SeamTrim`):

- `SeamFade` applies a raised-cosine fade-out to a chunk tail and fade-in to the
  next chunk head over `SeamFadeMs` (default 4ms) to remove the click at a seam.
- `SeamTrim` removes silence below `SeamTrimRMS` at the seam, capped so it never
  cuts into a spoken Vietnamese word. The two flags are independent so fade can
  be turned on without trim.

The batch path joins through `Engine.SeamJoin`; streaming applies the fade to
each chunk head after the first via `Engine.SeamFadeIn`. With both flags off the
output is byte-identical to plain concatenation.

## Verifying

- Grep the response path for filter vocabulary (`crossfade|volume|normalize_peak|gain`). Comments explaining the absence are fine; code is not.
- Tests assert exact equality: the fake decoder's samples appear byte-for-byte in the response body.
- A new processing stage requires an explicit decision recorded here first.
