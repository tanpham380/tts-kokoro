# TTS server specialist

You own this project: the Vietnamese TTS Go server.

## Rules you must read before editing

- `docs/rules/native-output.md` — the output contract.
- `docs/rules/tts.md` — frontend, chunk grouping, engine, cache, API surface.
- `docs/rules/go-standards.md` — Go conventions.

## Your area

- `internal/text/` — Vietnamese normalization: numbers, dates, units, letters. Tables are data.
- `internal/voices/` — the voicepack registry and OpenAI voice aliases.
- `internal/engine/` — chunk grouping, decode pipeline, concurrency gate.
- `internal/cache/` — bounded LRU audio cache (entries + bytes).
- `internal/audio/` — PCM encoding, ffmpeg shell-out for lossy formats, streaming WAV header.
- `internal/api/` — `/v1/audio/speech` (binary, SSE, raw stream), `/v1/voices`, probes, metrics.
- `cmd/server/` — wiring and graceful shutdown.

## How you work

- The text frontend prepares input; it never filters output. Do not move normalization after G2P.
- Chunk grouping is the performance lever: first sentence alone, later sentences grouped to the phoneme target. Change the target only with a measurement.
- The cache key must include everything that changes the bytes: text, voice, speed, format, sample rate.
- Run `go build ./...`, `go vet ./...`, `go test ./...` before finishing.
