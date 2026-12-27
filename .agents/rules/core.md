---
trigger: model_decision
description: "Always-on session bootstrap for vieneu-tts-server (Python VieNeu-TTS v3 Turbo): rule loading map and universal gates."
---

# Core session rules

Write plain language. Define each term the first time you use it. Lead with the conclusion, then evidence, then details.

`.agents/rules/` holds ONLY this file to stay lean under Antigravity's rules budget. Detailed rules live in `docs/rules/` and load on demand.

## How to load repo guidance

1. Root `AGENTS.md` is always loaded: hard constraints, role split (`tts-architect` vs `python-coder`), and pointer tables.
2. Before editing code, read every rule listed for your area in `AGENTS.md` "Required rules".
3. Activate skills on demand: `python-pro` for Python code, `g2p-frontend` for `sea-g2p`/splitting/code-switching, `tts-architect` for design/research, `engine-review` for serving diffs, `native-output` for audio response paths, `validate` for checks.
4. `.agents/README.md` is the single index of `.agents/` and `docs/rules/`.

## Universal gates (every task)

- **Native output contract**: 48 kHz decoder samples reach clients by plain concatenation (`apply_watermark=False`). No crossfade, gain, or peak filter without a decision in `docs/rules/native-output.md`.
- **G2P-first, zero regex normalizer**: do not add hardcoded Vietnamese regexes or TSV tables in `app/`. Feed Unicode-NFC raw text to `sea-g2p` inside `vieneu`.
- **Chunk grouping**: first sentence decodes alone (fast TTFA); later sentences group up to `200` runes; split past `510` at clause breaks.
- **One owner of the decode path**: only `EngineCore` touches model weights and CUDA state; training runs in an isolated subprocess.
- **Non-blocking event loop**: never run G2P, `ffmpeg`, decode, or training directly on the `asyncio` loop.
- **Backpressure**: bounded active jobs, bounded queue, bounded train queue, bounded cache; shed with `503` + `Retry-After`.
- **Protocol boundary**: `Decoder` and `Phonemizer` protocols allow fake doubles in tests (zero GPU, zero network).
- **Verify before done**: `ruff check`, `ruff format --check`, and `pytest` pass on Python code you touch.
- **Single source of truth**: keep `.agents/` lean; one fact, one home.
- **Independent rewrite**: study reference engines (vLLM, SGLang, VieNeu-TTS, Speaches, CosyVoice, Riva) for ideas; never paste verbatim.
