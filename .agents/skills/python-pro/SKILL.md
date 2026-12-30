---
name: python-pro
description: Writes, reviews, profiles, and refactors modern Python 3.11+ code for async FastAPI/WebSocket TTS serving and VieNeu-TTS v3 Turbo inference in vieneu-tts-server. Use whenever editing app/, tests/, or scripts/.
---

# Python Pro (VieNeu-TTS v3 Turbo edition)

Idiomatic, production-grade Python >= 3.11 for a low-latency 48 kHz Vietnamese+English TTS server powered by **VieNeu-TTS v3 Turbo** (`vieneu==3.9.2`).

## Project precedence

`docs/rules/python-standards.md`, `docs/rules/tts.md`, `docs/rules/native-output.md`, and `docs/rules/deploy.md` win on any conflict.

- **Native output**: plain concatenation of 48 kHz decoder samples (`apply_watermark=False`); opt-in `SEAM_FADE`/`SEAM_TRIM` stay off by default.
- **G2P-first, zero regex normalizer**: pass Unicode-NFC raw text into `sea-g2p` / `vieneu`. Never add hand-rolled Vietnamese normalization regexes or TSV tables.
- **No event-loop blocking**: G2P rune counting, `ffmpeg` subprocesses, model decode, and LoRA training never run directly on the `asyncio` loop.
- **One owner of the decode path**: only `EngineCore` touches model weights or CUDA state.
- For VieNeu-TTS v3 Turbo exact architecture (`VieNeuV3TurboForTTS`), `MOSS-Audio-Tokenizer-Nano`, CUDA continuous batching, LoRA subprocess isolation, PCM16 clamping, and profiling, read [references/pytorch-tts-serving.md](./references/pytorch-tts-serving.md).

## Modern Python 3.11+ defaults

- **Strict, lightweight types**: use `from __future__ import annotations`, built-in generics (`list[str]`, `dict[str, Any]`, `X | None`), `typing.Protocol` for `Decoder` and `Phonemizer`, `enum.StrEnum` for closed format/state sets, and `@dataclass(slots=True, frozen=True)` for immutable configs and events.
- **Control flow**: guard early, keep the happy path unindented, and use `match` for WebSocket control messages (`session.update`, `input_text.append`, `response.create`, `response.cancel`, `end`).
- **Stdlib first (Necessity Ladder)**: before adding a dependency or helper, check the repo, Python 3.11+ stdlib (`asyncio`, `collections.OrderedDict`, `collections.deque`, `contextlib.asynccontextmanager`, `hashlib`, `pathlib`, `time.monotonic`, `unicodedata`), and `pyproject.toml`.
- **Structured logging**: use `logging.getLogger(__name__)` with structured fields and `X-Request-Id`; never `print()` in server code.
- **Resource hygiene**: manage `ffmpeg` subprocesses, training subprocesses, temp files, locks, and background tasks with `with` / `async with` and explicit `finally` cleanup.

## `asyncio` & concurrency rules

- **Event loop is I/O-only**: offload CPU-bound work (G2P rune counting, `soundfile`/NumPy encoding, dataset prep) to worker threads via `asyncio.to_thread` or a bounded executor.
- **Isolate training**: run LoRA training in `asyncio.create_subprocess_exec` so CUDA OOM cannot crash the serving process.
- **Bounded queues and caches**: bound `MAX_QUEUE`, `TRAIN_MAX_QUEUE`, and LRU cache by **both** entry count and total bytes.
- **Propagate cancellation & barge-in**: on `asyncio.CancelledError` or WebSocket `cancel`, abort queued chunks, kill active `ffmpeg` encoders cleanly, release slots, and re-raise `CancelledError` unless shutting down.
- **Single owner of stream channels**: one delivery task writes and closes each job's output queue so disconnect mid-stream never double-closes or hangs.
- **Monotonic clocks**: measure TTFA, decode deadlines, and `Retry-After` hints with `time.monotonic()` / `time.perf_counter()`.

## Error handling & trust boundaries

- Validate `input`, `voice`, `speed`, `response_format`, `stream_format`, and training clips (`3–15 s` each, `10–30 min` total) at the API edge.
- Raise typed domain exceptions (`EngineBusyError(retry_after=...)`, `VoiceNotFoundError`, `InputTooLongError`, `ModelNotFoundError`) and map them once in `app/server.py` to the OpenAI error envelope.
- Always set the `Retry-After` header **before** returning `503`.
- Never write bare `except:` or swallow errors silently. Never hold a lock across `await` or across a decode launch.

## Testing discipline

- Write fast, deterministic `pytest` tests using fake `Decoder`, `Phonemizer`, and trainer subprocess doubles (zero GPU, zero network, zero model downloads).
- Assert exact byte equality of fake decoder 48 kHz samples across Offline, SSE, and WebSocket responses.
- Test chunk-0 TTFA priority, round-robin fairness, barge-in cancel safety, the adaptive controller's shrink/grow/hold decisions, the read-only `/v1/config` announcement, Vi/En code-switching (`dropped_words == 0`), cache key completeness, and training job state transitions.

## Verification

```bash
uv run ruff check app tests scripts
uv run ruff format --check app tests scripts
uv run pytest
```

Report exact failures as failures.
