---
name: g2p-frontend
description: "Guides G2P-first Vietnamese and English text handling with sea-g2p and vig2p phonology in VieNeu-TTS v3 Turbo. Use when touching app/backends/vieneu.py, sentence splitting, Vi/En code-switching, pronunciation bugs, or dropped_words metrics."
---

# G2P-First Frontend (`sea-g2p` + `vig2p` Phonology)

**Core rule:** Never write hand-rolled regex normalizers or TSV word tables in `app/`. Feed Unicode-NFC raw text directly into **`sea-g2p`**, which runs inside the `vieneu==3.9.2` SDK.

## Why no hardcoded Vietnamese preprocessor?

- **VieNeu-TTS v3 Turbo** (`pnnbao-ump/VieNeu-TTS-v3-Turbo`, `text_vocab_size = 419`) was trained directly on phonemes emitted by **`sea-g2p`**.
- Hand-rolled regexes cause **double normalization** (for example expanding `50.000đ` twice or mangling English spans and inline cues like `[cười]`).
- `app/` performs **only**:
  1. Unicode normalization (`unicodedata.normalize("NFC", text).strip()`).
  2. Sentence splitting (`split_sentences`) and recursive clause splitting (`fit_text`) on `; , : — -` and spaces.
  3. Rune counting via `VieNeuPhonemizer` so the scheduler respects the chunk budget (`200` target, `510` max runes).

## `sea-g2p` API reference (Rust core, zero-dep wheel)

### 1. All-in-one pipeline (`SEAPipeline`)

```python
from sea_g2p import SEAPipeline

pipeline = SEAPipeline(lang="vi")
phonemes = pipeline.run("Giá SP500 hôm nay là 4.200,5 điểm.", punc_norm=True)
```

Handles Unicode cleaning, numbers (`.` thousands vs `,` decimal), currencies, dates, units, math symbols, URLs/emails, automatic **Vietnamese–English code-switching**, and punctuation normalization (`punc_norm=True`).

### 2. Inspecting normalization vs G2P (debugging only)

```python
from sea_g2p import G2P, Normalizer

normalizer = Normalizer(lang="vi")
g2p = G2P(lang="vi")

norm = normalizer.normalize(["Giá 1.500.000 VND lúc 15:30 ngày 25/12/2024."])
phones = g2p.convert(norm)
```

Use `Normalizer` and `G2P` **only** in diagnostics or tests to pinpoint whether a mispronunciation comes from normalization or phonemization. Never double-run `Normalizer` in front of `vieneu.Vieneu.infer(...)`.

## `vig2p` phonology reference (for evaluating pronunciation bugs)

When diagnosing Vietnamese errors or WER regressions, check these linguistic features (do NOT re-implement them as regexes in `app/`):

- **Six tones**: ngang, huyền, sắc, hỏi, ngã, nặng (verify tone drift on loanwords and acronyms).
- **Onset contrasts**: `t` vs `th`, `tr` vs `ch`, `s` vs `x`, `d`/`gi`/`r`.
- **Syllable rhyme structure**: onset + medial (`o/u`) + nucleus + coda (`p/t/c/ch/m/n/ng/nh`).
- **Code-switching boundary**: English spans inside Vietnamese prose should keep English G2P rules without manual `<en>...</en>` markup.

## What to do when a pronunciation bug appears

1. Reproduce the exact input with `Normalizer(lang="vi")` and `SEAPipeline(lang="vi")`.
2. Check whether the issue is:
   - **Sentence/clause splitting** inside `app/backends/vieneu.py` (`split_sentences`, `fit_text`) — fix in `app/`.
   - **`sea-g2p` upstream normalization/G2P rule** — report/upgrade `sea-g2p` (or add a targeted regression test with `scripts/wer.py`). Do NOT pile ad-hoc regexes on top of `app/`.
3. Check that `dropped_words == 0` on real Vietnamese and mixed Vi/En samples.

## Verification

- Confirm no `app/text/` or regex number/date/unit expander exists in `app/`.
- Assert Vi/En code-switching text reaches `VieNeuDecoder` untouched (NFC only) and `dropped_words == 0`.
- Run `scripts/wer.py` after upgrading `vieneu` or `sea-g2p`.
