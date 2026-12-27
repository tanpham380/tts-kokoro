#!/usr/bin/env python3
"""WER of the stitched window audio against the reference text.

Usage: python3 scripts/wer.py <ref.txt> <audio.wav>...

Transcribes each wav with faster-whisper (CPU, int8) and reports the word
error rate against the reference after lowercasing and stripping punctuation.
"""

import re
import sys

from faster_whisper import WhisperModel


def norm(s: str) -> str:
    return re.sub(r"[^\w\s]", "", s.lower())


def wer(ref: str, hyp: str) -> float:
    r = norm(ref).split()
    h = norm(hyp).split()
    if not r:
        return 0.0 if not h else 1.0
    prev = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        cur = [i]
        for j in range(1, len(h) + 1):
            cur.append(
                min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r[i - 1] != h[j - 1]))
            )
        prev = cur
    return prev[-1] / len(r)


def main() -> None:
    with open(sys.argv[1], encoding="utf-8") as handle:
        ref = handle.read()
    model = WhisperModel("small", device="cpu", compute_type="int8")
    for wav in sys.argv[2:]:
        segs, _ = model.transcribe(wav, language="vi")
        hyp = " ".join(s.text for s in segs)
        print(f"{wav}\twer={wer(ref, hyp):.4f}\t{hyp}")


if __name__ == "__main__":
    main()
