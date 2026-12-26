---
name: vietnamese-text-normalization
description: "Use when improving Vietnamese text normalization for TTS: numbers, dates, times, currency, units, percentages, ranges, acronyms, or standalone letters. Covers the current Go implementation, its measured defects, and evaluated third-party alternatives with licenses."
---

# Vietnamese Text Normalization for TTS

## When to use

- A number, date, price, time or unit is read incorrectly.
- Adding a new unit, month, or currency.
- Deciding whether to keep the hand-rolled normalizer or adopt a library.
- Reviewing a change to `Normalize` in `internal/text/text.go`.

Read `docs/rules/text-normalization.md` for the pipeline order and the
dot-is-thousands rule before changing anything.

## Current implementation

`internal/text/` holds the pipeline and five modules:

| Symbol | Purpose |
|---|---|
| `Normalize` (`text.go`) | Orchestrator, ordered passes + language gate |
| `ConvertNumbers` / `read_number_token` (`numbers.go`) | Grouped thousands, decimals, bare integers |
| `ConvertDates` (`dates.go`) | Dates, times, weekdays, ranges |
| `ConvertUnits` (`units.go`) | Currency, measurement, percentage |
| `FixStandaloneLetters` / `SplitAcronymNumbers` (`letters.go`) | Standalone letters, acronym + digits |
| `data.go` + `data/*.tsv` | Word tables copied from NeMo-text-processing (Apache-2.0) |

Pipeline order (load-bearing): NFC → units → dates → acronym split → numbers
→ standalone letters → whitespace collapse.

## Measured defects

The dominant historical failure was that `.` was treated as a decimal
separator, so `1.234.567` became `một phẩy hai ba bốn...`. Vietnamese uses
`.` for thousands and `,` for decimals. The Go port decides this in exactly
one place, `read_number_token()`; every other caller must go through it.

Second: the thousands-group filler. `1000001` must read
`một triệu không trăm lẻ một`, not `một triệu một`. The project pins `lẻ`
(northern) in code while the upstream TSV says `linh` (southern).

Reproduce the baseline against the running normalizer:

```bash
go test ./internal/text/ -run TestNormalize -v
```

## Evaluated alternatives

| Option | License | Verdict |
|---|---|---|
| [`vietnormalizer`](https://pypi.org/project/vietnormalizer/) | MIT | **Best fit** if a library is ever adopted. Purpose-built for TTS. Handles `50.000đ`, `1.500.000`, `15:30`, `2024-2025`, `3-5%`, `120km/h`, `thứ 2`, phone numbers, acronyms. ~0.6 ms/call, 17K dictionary entries. Python-only, so adopting it means a sidecar or a port. |
| [`num2words`](https://pypi.org/project/num2words/) | LGPL-2.1 | Has `lang_VI.py` but it is **not registered** in `CONVERTER_CLASSES` — `num2words(123, to='vi')` raises `NotImplementedError`. LGPL is also awkward for a bundled server. Skip. |
| [`vinorm`](https://pypi.org/project/vinorm/) | "Free for non-commercial" | Non-commercial only. Cannot ship in an Apache-2.0 product. Skip. |
| [`viphoneme`](https://pypi.org/project/viphoneme/) | AILAB, non-commercial | Same problem. Skip. |
| [NeMo-text-processing](https://github.com/NVIDIA/NeMo-text-processing) `vi` grammar | Apache-2.0 | The word tables are already vendored into `internal/text/data/`. The Python/FST grammar itself needs `pynini` (OpenFst), a heavy native build. Only worth it if you also want the `en` grammar for mixed text. |
| [`underthesea`](https://pypi.org/project/underthesea/) | Apache-2.0 | Full Vietnamese NLP toolkit; word segmentation and `text_normalize`. Much larger dependency than needed. |

### What `vietnormalizer` gets right that we must not regress

```
50.000đ            -> năm mươi nghìn đồng
Giá 1.500.000 VND  -> giá một triệu năm trăm nghìn đồng
15:30              -> mười lăm giờ ba mươi phút
2024-2025          -> hai nghìn không trăm hai mươi tư đến hai nghìn không trăm hai mươi lăm
3-5%               -> ba đến năm phần trăm
10km/h             -> mười ki-lô-mét trên giờ
```

### What it gets wrong for us

```
khoa Y        -> khoa y      (we need "i")
vitamin C     -> vi-ta-min c (we need "xê")
3.14          -> ba.mười bốn (broken decimal: it assumes dot = thousands)
100k          -> 100k        (we expand to "một trăm nghìn")
TP.HCM        -> tê pê.hát xê em (we leave it to the caller; no abbreviation dictionary)
```

It also lowercases the whole string, which destroys proper-noun cues.

## Recommended approach

Do **not** swap wholesale. The Go port already took the right shape:

1. **Keep the hand-rolled pipeline** in `internal/text/`; it is pure stdlib
   plus `golang.org/x/text` and runs in the synthesis hot path.
2. **Borrow the number/date/currency logic** from `vietnormalizer` when a
   case is missing: MIT permits a port with attribution; keep the notice.
3. **Keep project-specific choices in code**, never in the TSVs: the `lẻ`
   filler, the `km` spelling, the standalone-letter names.
4. **Grow the golden-file test** in `internal/text/` with every fixed case and
   its neighbouring negative case, so a library swap is measurable rather than
   vibes.

## Verification

```bash
go test ./internal/text/ -run TestNormalize
```

Expected after a correct fix, for example:
`Giá 1.500.000 VND, giảm 3-5% từ 15:30 ngày 25/12/2024` →
`Giá một triệu năm trăm nghìn đồng, giảm ba đến năm phần trăm từ mười lăm giờ
ba mươi phút ngày hai mươi lăm tháng mười hai năm hai nghìn không trăm hai
mươi tư`.