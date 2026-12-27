# Engine rebuild: vLLM-shaped serving for a TTS decoder

Design note from two research passes. The first (session
ses_d4f50d79dffepiHp99bNGsRqBt) settled the vLLM-shaped scheduler and chunk
plan. The second (session ses_d4f3e0748ffeYhU9pmYn3JPwbh) pinned the real
model's I/O contract from `contextboxai/Kokoro-Vietnamese` and the
`speaches-ai/speaches` serving pattern. This file is the single home of the
rebuild design.

## Conclusion

The Python rebuild replaces the Go engine below. Its current design home is
`docs/specs/vieneu-v3-engine.md` (VieNeu v3 Turbo backend + voice training
service). The Go sections that follow describe the legacy prototype.

Adopt a vLLM-shaped scheduler over the existing chunk queue, a pre-allocated
sample pool, and a phoneme-keyed chunk cache. The batch layer
(`internal/inference/batch.go`) landed with `BATCH_MAX_SIZE` default 1: the
CPU path keeps one phoneme sequence per launch, and GPU deployments raise the
size to group concurrent decodes into length-bucketed launches. The scheduler
and chunk plan have landed; the real backend's I/O contract is built and
tested; the phonemizer is pure Go vig2p and sea-g2p only normalizes.

## The model's exact I/O contract

Pinned from the upstream Python package
(`iamdinhthuan/Kokoro-Vietnamese`, `core.py` + `onnx_utils.py` +
`export_onnx.py`). One `KModel` shared by 14 voicepacks. Per decode launch:

- `input_ids` int64 `[1, tokens]` = `[[0, *vocab_ids, 0]]`. Runes absent from
  the vocab are dropped; the call errors only when the padded length exceeds
  the position limit (`plbert.max_position_embeddings` = 512).
- `ref_s` float32 `[1, 256]` = `voicepack[min(len(phonemes), rows) - 1]`. The
  row is indexed by the length of the phoneme STRING, not the filtered id
  count. Keep that bug-for-bug so audio matches Python.
- `speed` float32 scalar.
- Output `waveform` float32 `[samples]` at 24000 Hz. The `duration` output is
  ignored.

Voicepacks are `[512, 1, 256]` float32, 14 files under `voicepacks/`, about
7.3 MB total. The decoder limit is 510 phonemes (the upstream `raise`), and
`fit` splits any group over it at clause breaks.

## What transfers from vLLM

- **Scheduler.** Waiting and running queues, budget admission, FCFS. Landed as
  the `internal/engine` waiting list + `pump` + running gate.
- **Paged memory.** A pre-allocated sample pool with a free list instead of
  per-chunk `[]float32`. Built as `internal/engine/pool.go`, tested, not yet
  wired: sizing needs the samples-per-phoneme measurement below.
- **Chunk caching.** Decoded chunks keyed by `sha256(voice|speed|phonemes)`,
  LRU eviction, refcount so an in-flight chunk is never evicted. Built as
  `internal/engine/chunkcache.go`, tested, not yet wired: it sits under the
  encoded-audio cache and short-circuits only the decoder launch. Chained
  block hashes are NOT adopted: Kokoro is non-autoregressive, so a prefix hit
  would still re-decode the full chunk.
- **Process split.** Skipped: Go has no GIL problem; `internal/api` vs
  `internal/engine` already is that split.

## What does not transfer

- **Cross-request batching into one forward pass.** The graph has no batch
  dimension (the dynamic axis is tokens, not batch) and `Decoder.Decode` takes
  one sequence. The batch layer still landed (`internal/inference/batch.go`,
  off by default): it groups concurrent decodes into length buckets and the
  real session's `RunBatch` falls back to one `Run` per row whenever the
  batched tensors are rejected, so a static batch-1 graph pays nothing.
- **Preemption and requeue.** A TTS launch is atomic and short; there is no
  partial progress to preserve.
- **Kokoro-FastAPI's one worker per model copy.** This repo runs one decoder
  for all 14 voicepacks.
- **speaches' speed clamp (0.5-2.0) and voice substitution.** Our API allows
  0.25-4.0 and the model accepts any positive speed; `internal/voices` already
  maps unknown names.

## Phonemizer: pure Go vig2p, sea-g2p only for normalization

The phonemizer is pure Go (`internal/inference/vig2p.go`, no build tag). It
never calls `sea_g2p_phonemize`: Vietnamese words go through the vig2p
syllable rules and English words through the official Kokoro dictionary
(`data/us_gold.json.gz`, hexgrad/misaki, Apache-2.0) plus a small override
file. Every emitted symbol is in the model's 178-token vocab, so the
decoder's vocab filter drops nothing. sea-g2p stays only on the normalize
side (`internal/text/normalize_onnx.go`, behind the `onnx` tag), where its
17-stage Rust pipeline rewrites numbers, dates and units and tags English
words with `<en>...</en>`.

## Measure before optimizing

1. Samples-per-phoneme distribution across the 14 voices at speed 1.0. Sizes
   the sample pool.
2. Decode milliseconds vs phoneme count. Validates the 200-phoneme target and
   the 510 limit.
3. Phonemize milliseconds per chunk. Decides whether prefetching the next
   chunk's phonemes during the current launch is worth it.
4. Voicepack load time for all 14. Decides startup vs lazy load.
5. Chunk-cache hit rate on repeated texts. Decides whether the chunk cache
   earns its complexity over the audio cache alone.

## Build order

1. Scheduler + chunk plan behind `Stream`/`Synthesize`. (Landed.)
2. Real ONNX backend behind the `onnx` tag with the model's exact I/O.
   (Core I/O built and tested in `internal/inference/onnx.go`; session runner
   in `cmd/server/onnx_runtime.go`, behind the tag, needs the onnxruntime
   library and a first real build to confirm the call signatures.)
3. Sample pool with free list. (Built and tested; wire after measurement 1.)
4. Chunk cache composing with the encoded-audio cache. (Built and tested;
   wire after measurement 5.)
5. Verify the pure-Go `vig2p` output against the model's config.json vocab
   (the test suite pins `dropped_phonemes == 0`), then measure audio quality
   against the upstream vig2p output.
6. Scheduler changes the measurements force (budget admission, prefetch).

Each step ships with the fake backend green and its own test.

## Sources

- PagedAttention paper: arXiv:2309.06180 (SOSP 2023).
- vLLM architecture and prefix-caching design: docs.vllm.ai.
- Kokoro-FastAPI: github.com/remsky/Kokoro-FastAPI.
- Piper streaming: OHF-Voice/piper1-gpl docs/STREAMING.md.
- Upstream model package: github.com/iamdinhthuan/Kokoro-Vietnamese
  (`core.py`, `onnx_utils.py`, `export_onnx.py`, `onnx_cli.py`).
- Model repo: huggingface.co/contextboxai/Kokoro-Vietnamese (`kokoro_vi.onnx`,
  `config.json`, `voicepacks/`).
- speaches serving pattern: github.com/speaches-ai/speaches
  (`executors/kokoro.py`, `routers/speech.py`).
- Go ONNX bindings: yalue/onnxruntime_go (cgo, shared library).