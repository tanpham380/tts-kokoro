# Spec: VieNeu-TTS v3 Turbo backend + voice training service

Handoff spec for `python-coder`. Source model decision (2026-12-27): the
server's only backend is **VieNeu-TTS v3 Turbo** (`pnnbao-ump/
VieNeu-TTS-v3-Turbo`, SDK `vieneu` 3.9.2). Kokoro and the Go prototype are
removed entirely. The server must let a user train their own voice while it
serves.

Read first: `docs/rules/tts.md`, `docs/rules/native-output.md`,
`docs/rules/python-standards.md`, skills `python-pro`, `native-output`.

## 1. Problem & motivation

Today the server wraps Kokoro-82M (24 kHz, 14 voicepacks, no cloning, no
training). The product needs:

- 48 kHz Vietnamese speech with 23+ preset voices and English code-switching.
- Instant voice cloning from a 3-8 s clip.
- LoRA training of a user's own voice (10-30 min of audio) exposed through the
  API while the server keeps serving.

Real problem, from the upstream docs and from how hosted services do it:

- Users record messy phone clips of varying length; the pipeline must accept
  them, validate, and reject per-clip with reasons.
- Training competes with inference for the same GPU. Inference peak is ~1.1 GB
  at 16 streams; LoRA train needs ~6 GB. Training must queue, not block, and
  must never OOM the inference path.
- The merged fine-tuned model runs on GPU (PyTorch) only. The CPU/ONNX path
  loads the base model's pre-exported graph and cannot serve trained voices.
  The CPU image must say so instead of failing silently.
- A finished voice must appear in `GET /v1/voices` and work through the
  OpenAI-compatible endpoint without a restart (hot reload).
- Job lifecycle must be observable: ElevenLabs exposes
  `fine_tuning.state` in `not_started|queued|fine_tuning|fine_tuned|failed`;
  we mirror that shape.
- A trained voice needs a quality gate before it becomes servable, otherwise
  one bad dataset ships a bad voice.

## 2. Goal & non-goals

Goals:

- `VieNeuDecoder` + `VieNeuPhonemizer` behind the existing `Decoder` /
  `Phonemizer` protocols; 48 kHz float32 output.
- Voice registry with three kinds: `preset`, `cloned`, `trained`; hot reload.
- Training service: upload dataset, prepare, LoRA train, merge, register,
  with job states, bounded queue, cancel, and a WER gate.
- OpenAI-compatible API for synthesis (standard fields only); new
  `/v1/voices/train*` routes; `stream_format` accepts `sse` and `audio`.
- Mixed Vietnamese-English code-switching preserved end to end.
- Config exchanged automatically: WebSocket `session.update`/`session.updated`
  plus a read-only `GET /v1/config` announcement; `.env` complexity removed.
- Three delivery transports: SSE, plain HTTP binary, WebSocket.
- GPU and CPU Docker images: CPU serves presets + clones, trained voices are
  listed but refused with `503` on CPU.
- Native output contract and backpressure rules preserved.

Non-goals (deferred):

- VieNeu v4 (closed, hosted only).
- Multi-speaker conversation mode and emotion cues in the API surface.
- Training on CPU (LoRA needs CUDA).
- Keeping the Kokoro backend or the Go prototype; both are removed.
- Web UI for training.

## 3. Invariants (all seven hard constraints still hold)

1. Native output: decoder samples reach clients by plain concatenation.
2. G2P-first (no regex/TSV normalizer): Unicode-NFC raw text goes directly to `sea-g2p` inside `vieneu`; never touches audio.
3. Chunk grouping: first sentence alone, later groups up to
   `CHUNK_TARGET_PHONEMES` (200), split over 510 at clause breaks.
4. One owner of the decode path: `EngineCore` only.
5. Never block the asyncio event loop: normalization, G2P, ffmpeg, decode,
   and the training subprocess all run off the loop.
6. Backpressure: bounded active jobs, bounded queue, bounded cache; `503` +
   `Retry-After` when full.
7. `Decoder` / `Phonemizer` protocols allow GPU-free tests with fake doubles;
   voice and training metadata are data files, not code.

## 4. Design & exact interfaces

### 4.1 Backend (`app/backends/vieneu.py`)

- `VieNeuPhonemizer`: wraps `sea_g2p` phonemize to produce a rune count per
  chunk for the scheduler's grouping; the decoder receives the **text** chunk,
  because the SDK phonemizes internally. `phonemize(text) -> (text, rune_count)`.
- `VieNeuDecoder`: holds one `vieneu.Vieneu(mode="v3turbo",
  backbone_repo=<repo or local dir>)` per loaded model (base, plus one per
  trained voice dir). `decode(text, voice, speed) -> np.float32 @ 48000`.
  `decode_stream(text, voice, speed) -> Iterator[np.float32]` maps to
  `infer_stream`.
- Speed maps to the SDK `speed` argument. Sample rate is fixed 48000; the
  cache key and `X-Sample-Rate` header carry it.

### 4.2 Voice registry (`app/voices.py`)

- Registry file `data/voices.json` (data, not code). Entry:
  `{id, label, kind: preset|cloned|trained, device: any|gpu,
  model_dir?, voices_json?}`.
- Presets come from `vieneu.list_preset_voices()` at startup, merged over the
  file. Cloned and trained entries are appended by the training/cloning flow.
- `resolve(name, default)` keeps its current order and adds trained ids.
- Hot reload: the training service calls `registry.reload()` after writing
  `data/voices.json`; the swap happens under a lock; in-flight jobs keep the
  voice object they resolved.
- Trained voices on a CPU-only deployment are listed with `device: gpu`;
  requesting one on CPU returns `503` + `Retry-After`.

### 4.3 Training service (`app/train.py`)

Job states: `queued → preparing → training → merging → registering → ready`,
or `failed` with a `reason` (`dataset_invalid`, `oom`, `wer_gate`, `disk_full`,
`cancelled`, `internal`).

- `POST /v1/voices/train`: multipart (`clips[]` + `transcripts[]`) or JSON
  (`{name, clips: [{file_b64, text}]}`). Validates: same speaker implied, each
  clip 3-15 s, total 10-30 min, text matches clip. Bad input → `400`
  `dataset_invalid` with per-clip reasons. Name collision → `409`.
- `GET /v1/voices/train`: list jobs. `GET /v1/voices/train/{id}`: one job with
  state, timings, wer. `DELETE /v1/voices/train/{id}`: cancel (terminates the
  subprocess, cleans the job dir).
- Queue: `TRAIN_MAX_QUEUE` (default 2) waiting jobs, `TRAIN_MAX_CONCURRENCY`
  (default 1) running. Over cap → `503` + `Retry-After`.
- Pipeline per job, all off the event loop:
  1. `prepare`: run `finetune/prepare_dataset.py` semantics in-process via the
     SDK helpers (sea-g2p phonemes, MOSS codec codes, 192-d speaker embedding)
     → `train.parquet`. CPU work, thread pool.
  2. `train`: `asyncio.create_subprocess_exec` runs
     `python -m vieneu_finetune train` (thin wrapper over
     `finetune/train_lora.py`, rank 16, lr 2e-4, 3 epochs, bf16). Subprocess
     isolates OOM from the server process.
  3. `merge`: `finetune/merge_lora.py` semantics → `merged/`.
  4. `register`: `finetune/make_voice.py` semantics → writes
     `data/voices/<job_id>/voices.json` and appends the registry entry.
  5. `wer_gate`: `scripts/wer.py` on 10 held-out sentences of the job's test
     split; WER > 0.30 → `failed` reason `wer_gate`, voice not registered.
- Storage: the training data dir (default `data/train/<job_id>/`) holds
  `raw_audio/`, `metadata.csv`, `train.parquet`, `output/`, `test/`.
- Metrics: `vieNeu_train_jobs_total{state}`, `vieNeu_train_seconds`,
  `vieNeu_train_queue`.

### 4.4 Synthesis path changes

- `EngineCore` chunk grouping is unchanged; the vieNeu backend decodes each
  group with one `infer` (SDK auto-batches its internal chunks) or
  `infer_stream` for streaming jobs.
- Cache key already includes voice and sample rate; trained voice ids are
  unique per job, so a retrain invalidates cache naturally.
- `GET /v1/voices` includes trained voices with their state.

### 4.5 Code-switching (mixed Vietnamese-English)

- `sea-g2p`, the phonemizer inside the `vieneu` SDK, handles **all** Vietnamese/English normalization (numbers, dates, units, math, URLs) and detects Vi/En language boundaries automatically with no markup.
- **No `app/text/` or hardcoded regex/TSV normalizer exists.** `app/engine.py` applies Unicode NFC (`unicodedata.normalize("NFC", text).strip()`) only, then splits sentences/clauses and passes raw text to `sea-g2p` / `VieNeuDecoder` so double normalization never occurs.
- No `<en>...</en>` tag pipeline; English spans pass through untouched.
- Test: a mixed En-Vi sentence synthesizes with `dropped_words == 0` and the fake phonemizer records the text unmodified (NFC only).

### 4.6 OpenAI compatibility & transports

- `POST /v1/audio/speech` params: `model`, `input`, `voice`, `speed`,
  `response_format`, `instructions` (accepted, ignored), plus the server
  extensions `stream`, `stream_format` (`sse` | `audio`, default `audio`)
  and `reference_audio`.
- SSE emits `response.output_audio.delta` (base64 PCM),
  `response.output_audio.done`, then `data: [DONE]`, with
  `X-Accel-Buffering: no`.
- `audio` returns a chunked binary body; non-stream returns the full body.
- WebSocket `GET /v1/audio/speech/ws` exchanges config automatically
  (`session.created` / `session.update` / `session.updated`), keeps barge-in
  `response.cancel` and one persistent streaming ffmpeg encoder per session
  for lossy codecs.
- All three transports carry VieNeu 48 kHz and every `response_format`
  including `opus`.

### 4.7 Config: announcement + adaptive

- Defaults live in `app/config.py`; `.env` complexity removed (env keeps only
  the template: `MODEL_PATH`, `HF_TOKEN`, `API_KEY`, `SERVED_MODEL_NAME`,
  `HOST`, `PORT`, `DEVICE`, `HF_HOME`, `LOG_LEVEL`, plus the auto-tuned caps).
- `GET /v1/config` (admin-auth when `API_KEY` set) announces the state
  read-only: sample rate, formats, speed range, voice count, scheduler caps,
  and the live adaptive state. There is no `PATCH`.
- The chunk target is owned by `AdaptiveController` (`app/adaptive.py`): it
  shrinks toward 100 runes under queue pressure or a slow TTFA and grows
  toward 510 when idle and fast. The fixed constant `CHUNK_TARGET_PHONEMES`
  (200) sets only the startup value.

### 4.8 GPUStack compatibility

Contract from `docs/research/gpustack-tts-compat.md`:

- `GET /v1/models` lists the served name and aliases (`tts-1`, `tts-1-hd`,
  model basename, GPUStack route name); GPUStack uses it as the default
  health check.
- `POST /v1/audio/speech` accepts the OpenAI Create Speech body verbatim
  (`model`, `input`, `voice`, `speed`, `response_format`, `stream`,
  `stream_format`); GPUStack forwards it untouched.
- `GET /health` and `GET /ready` exist; the manifest sets
  `health_check_path: /v1/models`.
- `run_command`: `uvicorn app.server:app --host 0.0.0.0 --port {{port}}`;
  the mounted model at `{{model_path}}` feeds `MODEL_PATH`.
- `custom_framework: cuda` for the GPU image, `cpu` for the CPU image.
- Generic Proxy: every `/v1/*` and `/v1/voices/train*` route works verbatim
  under `/model/proxy/<route>/...`; no prefix-dependent paths.
- Model name acceptance stays: served name, model path, basename, `tts-1`,
  `tts-1-hd`; anything else `404 model_not_found`.

### 4.9 Docker & config

- `Dockerfile` (GPU): `pip install vieneu==3.9.2` plus CUDA torch; serves
  presets, clones, trained voices.
- `Dockerfile.cpu`: `pip install vieneu==3.9.2` torch-free ONNX; serves
  presets and clones; trained voices listed, refused with `503`.
- Env: the template only — `MODEL_PATH` (default
  `pnnbao-ump/VieNeu-TTS-v3-Turbo`), `HF_TOKEN`, `API_KEY`,
  `SERVED_MODEL_NAME`, `HOST`, `PORT`, `DEVICE`, `HF_HOME`, `LOG_LEVEL`, plus
  the auto-tuned caps `MAX_QUEUE`, `MAX_WS_SESSIONS`, `MAX_UPLOAD_MB`,
  `TORCH_COMPILE`, `SHUTDOWN_DRAIN_SECONDS`. Precision follows `DEVICE`.

### 4.10 Production hardening (VieNeu only)

- Warmup/preload at startup plus one warm sentence; `/ready` 503 until warm;
  `vieNeu_warmup_seconds` and a cold-start budget in config.
- Observability: structured JSON logs (request_id, voice, job_id, latency,
  rtf, state); tracing spans for synthesize and train; keep `/metrics`.
- Retry up to 2 on transient decode failure; circuit breaker opens after N
  consecutive failures and sheds `503` + `Retry-After`; half-open probe.
- Watermark is fixed off; cloned/trained voices record consent (owner,
  date, source) in the registry; `GET /v1/voices` exposes it.
- CI builds GPU and CPU images, runs ruff + pytest + a load test; release on
  tag.
- Docs: full API reference and deploy guide under `docs/`.
- Scale: inference stateless per replica; registry and trained models on a
  shared volume; backup and migration for `data/voices.json` and `data/train`.

## 5. Memory, latency & WER budget

- TTFA first chunk: GPU ≤ 200 ms p50; CPU int8 ≤ 400 ms p50.
- RTF: GPU batched ≤ 0.05; GPU single sentence ≤ 0.15; CPU fp32 ≤ 0.7;
  CPU int8 ≤ 0.45.
- VRAM: inference ≤ 2 GB at 8 streams; train ≤ 6 GB; both ≤ 8 GB on RTX 3060.
- Train wall time: ≤ 15 min for 20 min of audio on RTX 3060.
- WER: trained voice gate ≤ 0.30 on held-out sentences; `dropped_words == 0`
  on real Vietnamese text.

## 6. Failure modes & backpressure

- Train OOM → subprocess dies → job `failed` reason `oom`; inference
  unaffected.
- Bad dataset → `400` with per-clip reasons before the job queues.
- Disk full → `503` at prepare and at merge.
- Name collision → `409`.
- Cancel → terminate subprocess, remove job dir, job `cancelled`.
- Hot reload race → registry swap under lock; in-flight jobs keep old object.
- Shutdown → refuse new synthesis with `503 server_shutting_down`; running
  train jobs are cancelled.
- Train queue full → `503` + `Retry-After`.
- CPU deployment asked for a trained voice → `503` + `Retry-After`.

## 7. Verification & parity plan

- `pytest` with a fake `VieNeuSDK` double returning deterministic samples:
  byte-for-byte native-output test (fake samples reach the client unchanged),
  chunk grouping test, cache key test, registry hot reload test, training job
  state machine test with a fake trainer subprocess, `503` backpressure tests,
  WER gate test with a fake `wer.py`.
- Real check on GPU (manual, documented): synthesize one preset and one
  trained voice, record TTFA/RTF/VRAM, run `scripts/wer.py`.
- Code-switch test and dynamic-config PATCH test in `pytest`.
- Gate: `uv run ruff check app tests scripts`,
  `uv run ruff format --check app tests scripts`, `uv run pytest`.
