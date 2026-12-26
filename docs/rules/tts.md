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
- **Chunk-level scheduler.** Admission is bounded by `MaxActiveJobs` (jobs interleaved at once, default `max(4, MaxConcurrency*4)`) plus `MaxQueue`; over that: `503` with `Retry-After`. `MaxConcurrency` workers each decode exactly one chunk at a time. A job holds at most one chunk in flight: after chunk `k` is handed to its delivery goroutine the job leaves the active set and only re-enters the round-robin when the client has taken chunk `k`. Chunk 0 of a just-admitted job is picked first to protect first-audio latency, then round-robin so no job starves. The deadline (`SynthesisTimeout`) starts at admission, not at queue entry. The delivery goroutine is the single owner of a job's `chunks`/`errs` channels, so cancellation mid-stream closes them exactly once.
- **Retry hint.** `Retry-After` on a 503 is the observed mean decode time, clamped to 1..60 seconds.
- **Draining.** `BeginShutdown` refuses new work with `503 server_shutting_down`; in-flight requests finish.
- **Native output.** Chunks join with plain concatenation by default. Opt-in seam smoothing (`SeamFade`, `SeamTrim`) is recorded in `native-output.md`.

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
- `GET /v1/audio/speech/ws` (upgrade, no external dependency): bidirectional streaming. Client messages `start` (`input`, `voice`, `speed`, `format`, `language`), `append` (`text`), `flush`, `cancel`, `end`; server messages `ready`, `speech.audio.delta` (base64 of the format's bytes), `speech.audio.done` per finished request, `error`, `closed`. Auth also accepts `?api_key=`. The text side is an asymmetric clause accumulator: appended text leaves the buffer at the last sentence terminator (or at 400 boundary-less characters), the engine groups each dispatch first-sentence-alone then up to `ChunkTargetPhonemes`; `flush` and `end` force the buffer out; `cancel` is barge-in, it stops the running job and drops undispatched text. One job runs per session at a time, so audio never interleaves. `mp3`, `opus`, `aac` and `flac` stream through one persistent `audio.StreamEncoder`; `wav` gets the streaming header; `pcm` is headerless.

## Inference (`internal/inference/`)

- `Decoder.Decode(ctx, phonemes, opts)` and `Phonemizer.Phonemize(text)` are the only model boundaries.
- `Fake` and `FakePhonemizer` serve tests. The real backend is `ONNXBackend` (`onnx.go`), built for `contextboxai/Kokoro-Vietnamese`: `input_ids` int64 `[[0,*ids,0]]` (out-of-vocab runes dropped, error past 512), `ref_s` float32 `[1,256]` = `voicepack[min(len(phonemes),rows)-1]`, `speed` scalar, output `waveform`. The session runner lives in `cmd/server/onnx_runtime.go` behind the `onnx` tag.
- The phonemizer is `Vig2pPhonemizer` (`vig2p.go`, pure Go, no build tag): Vietnamese words go through the vig2p syllable rules (six tones `→ ↘ ↗ ↓ ʔ↗ ʔ↓`, contrasts `t/th`, `tr/ch`, `s/x`, `d/gi/r`), English words through the official Kokoro dictionary `data/us_gold.json.gz` (hexgrad/misaki, Apache-2.0) plus the small override file `data/en_overrides.tsv`, and `<en>...</en>` tags route their content to the dictionary. Every emitted symbol is in the model's 178-token vocab, so the decoder drops nothing. A word the rhyme whitelist cannot parse is never dropped silently: it goes through the lenient rules and is counted in the `dropped_words` metric (`kokoro_dropped_words_total`), which must stay 0 for real Vietnamese text. `EspeakPhonemizer` stays as the single-language fallback.
- Normalization is `sea_g2p_normalize` (`internal/text/normalize_onnx.go`, behind the `onnx` tag): the 17-stage Rust pipeline rewrites numbers, dates, units and abbreviations into words and tags English words with `<en>...</en>`. Without the tag, `internal/text/text.go` is a passthrough fallback so tests never need cgo. The server opens `sea_g2p.bin` from the model directory once at startup (`text.SetDict`).
- `internal/engine/pool.go` (sample arena + free list) and `internal/engine/chunkcache.go` (decoded chunks keyed by `sha256(voice|speed|phonemes)`, LRU + refcount) are built and tested but not yet wired; see `docs/engine-rebuild.md` for the measurements that gate wiring.
- **Dynamic batching** (`batch.go`). `BatchDecoder` wraps `ONNXBackend` and groups concurrent `Decode` calls into length buckets (padded bounds 128/256/384/512), one graph launch per bucket per group. `BATCH_MAX_SIZE` (default 1) or `--batch-max-size` sets the group size; 1 means every decode runs alone through the single-row path with no queue and no goroutine, the zero-overhead CPU default. The layer auto-falls back: a graph whose capacity is below the configured size runs every row alone, and a failed batched call re-runs its rows one by one. Each row is padded to its bucket bound and the real session trims the padding silence back off, so batched audio equals unbatched audio. Batching only engages when `MAX_CONCURRENCY` is above 1, because the engine gate otherwise serializes decodes. Benchmark (`BenchmarkBatchDecoder`, fake runner charging 5ms per launch + 0.5ms per row, 32 concurrent decodes): maxSize 1 = 203.6ms/op over 32 launches, maxSize 4 = 66.7ms over 9 launches (3.0x), maxSize 8 = 43.7ms over 5 launches (4.7x).

## Tests

- The suite runs without the model: inject `inference.Fake` and `inference.FakePhonemizer` through `engine.New`.
- Pin exact strings for normalization, exact shapes for the error envelope and the SSE events, and exact bytes for the native-output contract.
- `go test ./...`, plus `go test -race ./internal/engine/ ./internal/api/` before finishing engine or API changes.

## Never

- Move normalization after G2P or apply it to output.
- Reintroduce crossfade, gain or peak normalization.
- Decode one sentence per launch when grouping applies; the launch count is the performance lever.
- Break the cache key contract; a stale key serves the wrong audio.