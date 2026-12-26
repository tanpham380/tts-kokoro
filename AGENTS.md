# AGENTS.md: tts (tts-kokoro Go)

This file tells AI coding agents how to work in this project. It is the always-on entry point: hard constraints plus pointers. Detailed guidance lives in `docs/rules/`.

## What this project is

Vietnamese TTS server in pure Go, ported from the Python original in `../tts-kokoro/` main branch. Model: Kokoro-82M decoder + vig2p G2P. OpenAI-compatible `/v1/audio/speech` (binary, SSE, raw audio stream), `/v1/voices`, health, metrics. Module: `github.com/tanpham380/tts-kokoro`.

## Hard constraints

1. **Native output contract.** The response is the model's own audio: plain concatenation of decoded chunks. No crossfade, no gain, no peak filter. The text frontend (numbers/dates/units to spoken words) stays because it prepares input, not because it filters output. Detail: `docs/rules/native-output.md`.
2. **Chunk grouping is the performance lever.** First sentence decodes alone; later sentences group up to `ChunkTargetPhonemes` (200) phonemes per decoder launch. Change the target only with a measurement.
3. **One owner of the decode path.** The engine's concurrency gate serializes decodes; the cache serves repeats. No second code path touches the model.
4. **Backpressure, not slowdown.** Concurrency gate + bounded queue; when full, shed with `503` + `Retry-After`.
5. **Inference behind an interface.** `internal/inference.Decoder` and `Phonemizer` are the only model boundary. ONNX lives behind the `onnx` build tag; tests run with the fake.
6. **Tables are data.** Normalization tables live in `internal/text/data/` (embedded TSVs). A unit, currency or month name is a data edit, not a code edit.
7. **One dependency so far.** `golang.org/x/text` for NFC. A new dependency must earn its place in `go.mod`.

## Build / test / verify

```bash
go build ./... && go vet ./... && go test ./...
go test -race ./...   # before finishing engine or API changes
```

## Where to find things

| Topic | File |
|-------|------|
| Always-on bootstrap + universal gates | `.agents/rules/core.md` |
| Native output contract | `docs/rules/native-output.md` |
| Frontend, chunk grouping, engine, cache, API | `docs/rules/tts.md` |
| Go standards | `docs/rules/go-standards.md` + skill `.agents/skills/go/` |
| Images, CI, GPUStack backend YAML, local runs | `docs/rules/deploy.md` |
| Engine rebuild design: what transfers from vLLM, build order | `docs/engine-rebuild.md` |
| Normalization research: defects, alternatives, licenses | skill `.agents/skills/vietnamese-text-normalization/` |
| `.agents/` index | `.agents/README.md` |
| Agent profile | `.agents/agents/tts.md` |
| Python original (semantics reference) | `../tts-kokoro/` main branch |

## Keep in sync

- Change a route, SSE event name or error envelope: update `docs/rules/tts.md` in the same change.
- Change chunking, the gate or the cache key: update `docs/rules/tts.md`.
- Add a rule or profile: update `.agents/README.md` and the pointer table above.

## Acceptance requirements

- Run `go build ./...`, `go vet ./...`, `go test ./...` before finishing; report the results.
- A response-format change must keep the native output contract: prove it with a test that asserts the decoder's samples reach the client byte-for-byte.
