# Python standards

The live TTS server targets **Python >= 3.11**, managed with `uv` (`pyproject.toml`), linted with `ruff`, and tested with `pytest`.

## Target layout

```text
app/                      # Python serving layer (VieNeu-TTS v3 Turbo)
├── cli.py                # CLI entrypoint (`vieneu-tts-server`)
├── config.py             # minimal env + startup auto_tune + runtime /v1/config
├── protocols.py          # Decoder and Phonemizer protocols
├── backends/
│   └── vieneu.py         # VieNeuDecoder, VieNeuPhonemizer (sea-g2p), split_sentences, fit_text
├── engine.py             # EngineCore: chunk grouping, TTFA scheduler, decode owner
├── train.py              # isolated LoRA voice training subprocess service (GPU-only)
├── cache.py              # bounded LRU encoded-audio cache (entries + bytes)
├── voices.py             # data/voices.json registry (preset|cloned|trained) + hot reload
├── audio.py              # 48 kHz PCM16 clamping, WAV/FLAC, persistent ffmpeg encoders
├── schemas.py            # typed request/response schemas and OpenAI error envelope
└── server.py             # FastAPI HTTP, SSE, WebSocket (barge-in), /v1/config, /v1/voices/train*
tests/                    # deterministic pytest suite (fake doubles, zero GPU/network)
scripts/                  # wer.py, smoke.sh, test_openai_client.py
deploy/                   # GPUStack custom backend manifests
```

*(There is no `app/text/` directory: all Vietnamese/English normalization and phonemization run inside `sea-g2p`.)*

## Conventions

- **Typing**: use `from __future__ import annotations`, built-in generics (`list[str]`, `dict[str, Any]`, `X | None`), `typing.Protocol`, `enum.StrEnum`, and `@dataclass(slots=True, frozen=True)` for immutable configs/events.
- **Data as files**: voice registry lives in `data/voices.json`. Never hardcode voice lists in code.
- **Errors**: raise typed domain exceptions (`EngineBusyError(retry_after=...)`, `VoiceError`, `InputTooLongError`, `ModelNotFoundError`) and map them once in `app/server.py` to the OpenAI error envelope. Never write bare `except:`.
- **Logging**: use `logging.getLogger("vieneu_server.*")` with structured fields and `X-Request-Id`. Never `print()` in server code.
- **Async & threads**: the `asyncio` event loop handles I/O only. Offload `sea-g2p` rune counting, `ffmpeg` subprocess I/O, decode calls, and dataset prep off the loop. Run LoRA training in an isolated subprocess.
- **Monotonic clocks**: measure TTFA, decode deadlines, and `Retry-After` hints with `time.monotonic()` / `time.perf_counter()`.
- **Tests**: deterministic, parameterized `pytest` tests using fake `Decoder`, `Phonemizer`, and trainer doubles (zero GPU, zero network, zero model downloads).
- **Style**: plain-language docstrings and comments explaining *why*, not *what*.

## Verify

```bash
uv run ruff check app tests scripts
uv run ruff format --check app tests scripts
uv run pytest
```
