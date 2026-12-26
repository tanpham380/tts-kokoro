# Go standards

The server is pure Go, one dependency (`golang.org/x/text` for NFC), Go >= 1.27.

## Layout

```
cmd/server/        # wiring, flags, graceful shutdown
internal/
├── api/           # routes, handlers, SSE, auth, errors
├── audio/         # PCM encoding, ffmpeg shell-out, streaming WAV header
├── cache/         # bounded LRU audio cache
├── config/        # env-driven Settings
├── engine/        # chunk grouping, decode pipeline, concurrency gate, sample arena, chunk cache
├── inference/     # model boundary, fake, ONNX backend
├── text/          # normalization frontend + embedded tables
└── voices/        # voice registry + aliases
```

## Conventions

- `internal/` everywhere: nothing is a library for others yet.
- Errors: wrap with `fmt.Errorf("%w: ...", err)`; sentinel errors for caller-checkable conditions (`ErrBusy`, `ErrVoice`, `ErrEncode`). The API layer maps them to the OpenAI envelope.
- Context: every inference call takes one. Shutdown cancels it.
- Logging: `log/slog` with structured fields. No `fmt.Println` in library code.
- Concurrency: the engine's semaphore gates decodes; the audio cache, the sample arena (`engine/pool.go`) and the chunk cache (`engine/chunkcache.go`) are mutex-guarded. Tests race-check with `-race`.
- Tests: table-driven, no network, no model files, no cgo. The fakes (`Fake`, `FakePhonemizer`) are the default. The real ONNX backend (`ONNXBackend` in `inference/onnx.go`) compiles without a tag; its session runner (`cmd/server/onnx_runtime.go`) is behind the `onnx` tag.
- No `init()` side effects except building the letter patterns. Config comes from `config.FromEnv()`.
- Comments explain why, not what. No commented-out code.
- Plain language in comments, commit messages and docs: short sentences, active voice, terms defined on first use.

## Verify

```bash
go build ./... && go vet ./... && go test ./... && go test -race ./...
```
