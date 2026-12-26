# Server rules (Go)

The Go server: Vietnamese TTS, OpenAI-compatible API, one decode path behind a concurrency gate.

## Text frontend (`internal/text/`)

- `Normalize(text, language)` is the only entry point. Ordered pipeline, order is load-bearing: NFC → units → dates → acronym+digits → numbers → standalone letters.
- Tables (number words, date words, unit spellings, letter readings) are embedded TSVs in `internal/text/data/`, parsed at startup, never hardcoded logic. They come from the NeMo-text-processing lineage; rewritten, not pasted.
- The frontend runs before G2P. It never touches output audio.
- Vietnamese uses `.` for thousands and `,` for decimals; `read_number_token` in `numbers.go` is the one place that decides. Every other caller goes through it.
- There is no abbreviation dictionary: Vietnamese abbreviations are an open set. Only closed sets are handled, by rule (alphabet, number grammar, acronym+digits).

## Engine (`internal/engine/`)

- Pipeline: normalize → split into sentences → group → phonemize → decode → concatenate.
- **Chunk grouping.** The first sentence decodes alone (first-audio latency = one decoder launch). Later sentences accumulate until the next would exceed `ChunkTargetPhonemes` (200), then the group decodes as one launch.
- **Phoneme fitting.** A group over the decoder limit (510 phonemes) is split recursively at clause breaks (`; , : — -` and space, longest pause first, depth ≤ 8). It is never rejected and never truncated.
- **Concurrency gate.** A semaphore of `MaxConcurrency` slots plus a bounded queue (`MaxQueue`). Over the cap: `503` with `Retry-After`. A whole-request deadline (`SynthesisTimeout`) fails with `503`. A waiter that times out keeps its queue slot until the next successful acquire sweeps it, so a burst of timeouts cannot starve the next arrival.
- **Retry hint.** `Retry-After` on a 503 is the observed mean decode time, clamped to 1..60 seconds.
- **Draining.** `BeginShutdown` refuses new work with `503 server_shutting_down`; in-flight requests finish.
- **Native output.** Chunks join with plain concatenation. No crossfade, no gain, no peak filter (see `native-output.md`).

## Cache (`internal/cache/`)

- Bounded LRU on both entry count and total bytes. Only the batch path is cached; streaming is consumed as produced.
- The cache key includes everything that changes the bytes: text, voice, speed, format, sample rate.
- The batch response carries `X-Cache: HIT` or `X-Cache: MISS`.

## Voices (`internal/voices/`)

- The voicepack registry (14 voices) and OpenAI voice aliases are data.
- `Resolve(name, default)` accepts, in order: canonical id, OpenAI alias, label, composite prefixes (`vi_vn_female_`, `vi_`, `female_`, …), separator-free match (`ngochuyen`). It fails with `ErrVoice`, which the API renders as a 400.

## Audio (`internal/audio/`)

- `pcm` passes through untouched; `wav` is written in-process; `flac`, `mp3`, `aac`, `opus` shell out to ffmpeg reading raw S16LE. mp3 and aac are pinned to 128k, opus to 64k muxed as OGG.
- `ToPCM16LE` clamps, never wraps: wrapping turns a loud sample into a click.
- Streaming forces `wav`/`pcm` because per-chunk ffmpeg resets the encoder and produces seams. The streaming WAV header uses the 0xFFFFFFFF size sentinel; `pcm` streams headerless.

## API (`internal/api/`)

- `POST /v1/audio/speech`: JSON body. Params `input`, `voice`, `speed` (0.25..4.0), `response_format` (`mp3|wav|flac|aac|opus|pcm`, default `mp3`), `stream_format` (`sse|audio`), `stream`, `language`.
- Aliases are mapped before validation: `text`/`prompt` → `input`, `format` → `response_format`, `enable_streaming` → `stream`, `ref_audio` → `reference_audio`, `ref_text` → `transcript_of_reference_audio`. Unknown fields never 422.
- `model` is checked: the served name, the model path, its basename, `tts-1` and `tts-1-hd` are accepted; anything else is `404 model_not_found`.
- Over-length input is `413 input_too_long`. Every response carries `X-Request-Id` (client-supplied or generated).
- SSE stream: `speech.audio.delta` events (base64 PCM chunks), `speech.audio.done`, then `data: [DONE]`, with `X-Accel-Buffering: no`. Raw stream: WAV header with the sentinel for `wav`, nothing for `pcm`.
- `GET /v1/voices` and `GET /v1/audio/voices`: `{"object":"list","data":[…]}` with id, name, voice_id, language, gender, style.
- `GET /v1/models`: OpenAI model card. `GET /health`: status ok/loading/error plus load state. `GET /ready`: 200 when loaded, 503 while loading. `GET /live`: always 200.
- `GET /metrics`: JSON counters merged with engine info. `GET /metrics/prometheus`: text exposition.
- Errors render in the OpenAI envelope `{"error":{"message","type","param","code"}}`. Auth: `Authorization: Bearer <key>` or `X-Api-Key` when `API_KEY` is set. CORS origins come from `CORS_ORIGINS`.

## Inference (`internal/inference/`)

- `Decoder.Decode(ctx, phonemes, opts)` and `Phonemizer.Phonemize(text)` are the only model boundaries.
- `Fake` serves tests. The ONNX backend lives behind the `onnx` build tag (kokoro_vi.onnx: input_ids, ref_s, speed in; waveform out).

## Tests

- The suite runs without the model: inject `inference.Fake` and `inference.FakePhonemizer` through `engine.New`.
- Pin exact strings for normalization, exact shapes for the error envelope and the SSE events, and exact bytes for the native-output contract.
- `go test ./...`, plus `go test -race ./internal/engine/ ./internal/api/` before finishing engine or API changes.

## Never

- Move normalization after G2P or apply it to output.
- Reintroduce crossfade, gain or peak normalization.
- Decode one sentence per launch when grouping applies; the launch count is the performance lever.
- Break the cache key contract; a stale key serves the wrong audio.