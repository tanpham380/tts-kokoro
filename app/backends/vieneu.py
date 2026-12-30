"""The VieNeu-TTS v3 Turbo backend: phonemizer and decoder.

Two pieces, both behind the protocols in :mod:`app.protocols`:

* :class:`VieNeuPhonemizer` wraps sea-g2p to count runes per text chunk for
  the scheduler's grouping. The decoder receives the **text** chunk, because
  the SDK phonemizes internally and auto-batches its own internal chunks.
* :class:`VieNeuDecoder` holds one ``vieneu.Vieneu(mode="v3turbo",
  backbone_repo=...)`` per loaded model: the base model, plus one per trained
  voice directory. Output is 48 kHz float32. Speed is never sent to the SDK:
  ``speed != 1.0`` resamples the decoded array in the time domain (pitch
  kept), ``speed == 1.0`` returns the decoder's samples untouched.

sea-g2p detects Vi/En language boundaries inside mixed text on its own, so
nothing here strips or re-tags English spans.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from ..audio import resample_time
from ..protocols import Phonemizer

logger = logging.getLogger("vieneu_server.backends.vieneu")

#: The v3 Turbo backbone emits 48 kHz float32. Fixed for the whole server.
SAMPLE_RATE = 48000

#: The SDK re-splits each engine group at sentence boundaries below this
#: character count and joins the pieces with natural pauses (0.3 s minor,
#: 0.5 s sentence, 0.7 s paragraph). A large value keeps a whole group as one
#: chunk, which reads flat and robotic; 160 restores the breath between
#: sentences while one short sentence still decodes as a single chunk.
SDK_CHUNK_CHARS = 160

#: Sentence terminators the splitter breaks on. The terminator stays with the
#: sentence it ends.
_TERM = ".!?…"
#: Clause breaks the WS first-clause flush may cut on.
_CLAUSE_BREAKS = ",;:—"
#: Tokens whose periods never end a sentence: "TP.HCM", "P. Nguyễn", "Dr.",
#: "Mr.", "Mrs.", "St.". ("v.v." needs no entry: its periods have no space
#: after them, and the splitter requires whitespace or end-of-text.)
_ABBREV = {"tp", "p", "q", "mr", "mrs", "dr", "st", "ts", "gs", "kg", "v"}


def _split_allowed(word: str, before: str) -> bool:
    """False for abbreviation and URL periods, true for real sentence ends."""
    if "://" in before:
        return False
    parts = [p for p in word.lower().rstrip(_TERM).split(".") if p]
    return not any(p in _ABBREV for p in parts)


def sentence_end_positions(text: str) -> list[int]:
    """End offsets (exclusive) of sentence boundaries; terminators stay left.

    Decimals ("3.14", "1.000") never match: a period between digits has no
    whitespace after it. Abbreviation and URL periods are filtered by
    :func:`_split_allowed`. Newlines always break.
    """
    ends: list[int] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch == "\n":
            ends.append(i + 1)
            i += 1
            continue
        if ch in _TERM:
            j = i
            while j < n and text[j] in _TERM:
                j += 1
            if (j == n or text[j].isspace()) and _split_allowed(
                text[:i].rsplit(" ", 1)[-1], text[:i]
            ):
                ends.append(j)
            i = j
            continue
        i += 1
    return ends


def clause_end(text: str) -> int | None:
    """Offset after the first clause break before the first sentence end.

    Used by the WebSocket first-clause flush: the opening clause of a turn
    leaves early while the rest waits for a full terminator.
    """
    ends = sentence_end_positions(text)
    limit = ends[0] if ends else len(text)
    for i, ch in enumerate(text[:limit]):
        if ch in _CLAUSE_BREAKS:
            return i + 1
    return None


def _resolve_onnx_dir(repo: str, precision: str) -> str | None:
    """Find the ONNX graph directory inside a local model mount.

    Returns the directory that holds the ONNX graph files (for example
    ``vieneu_prefill.onnx``). Returns ``None`` when ``repo`` is not a local
    directory or when no graph files are found.
    """
    if not os.path.isdir(repo):
        return None
    preferred = "onnx_int8" if precision == "int8" else "onnx_update"
    fallback = "onnx_update" if precision == "int8" else "onnx_int8"
    # Common layouts: precision subfolder, then the other subfolder, then
    # graphs placed at the repo root, then any one-level subdir with graphs.
    candidates = [
        os.path.join(repo, preferred),
        os.path.join(repo, fallback),
        repo,
    ]
    try:
        names = sorted(os.listdir(repo))
    except OSError:
        names = []
    for name in names:
        candidates.append(os.path.join(repo, name))
    seen: set[str] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if os.path.isfile(os.path.join(candidate, "vieneu_prefill.onnx")):
            if (
                os.path.basename(candidate) not in (preferred, os.path.basename(repo))
                and os.path.basename(candidate) == fallback
            ):
                logger.warning(
                    "onnx %s graphs not found; using %s from %s",
                    preferred,
                    os.path.basename(candidate),
                    repo,
                )
            elif candidate == repo:
                logger.info("using ONNX graphs from repo root: %s", repo)
            elif os.path.basename(candidate) not in (preferred, fallback):
                logger.info("using ONNX graphs from %s", candidate)
            return candidate
    return None


def _build_sdk(repo: str, precision: str, device: str | None) -> Any:
    """Construct the real ``vieneu.Vieneu``. Imported lazily so tests never
    need the SDK installed.

    ``max_streams`` is the continuous-batching slot count of the stream
    scheduler: 16 on CUDA (measured: 8 streams ~135 ms, 16 ~200 ms TTFA),
    2 on CPU/ONNX where the engine runs sequentially anyway.
    """
    from vieneu import Vieneu

    kwargs: dict[str, Any] = {"mode": "v3turbo", "backbone_repo": repo}
    if device and device.lower() not in ("auto", ""):
        kwargs["device"] = device
    if precision == "int8":
        kwargs["precision"] = "int8"
    kwargs["max_streams"] = 16 if _is_cuda(device) else 2
    onnx_dir = _resolve_onnx_dir(repo, precision)
    if onnx_dir is not None:
        # GPUStack mounts the model as a local directory. Without onnx_dir the
        # ONNX engine hands the path to hf_hub_download, which rejects it as a
        # repo id.
        kwargs["onnx_dir"] = onnx_dir
    return Vieneu(**kwargs)


def _is_cuda(device: str | None) -> bool:
    """True when the decoder will run on CUDA (explicit or auto-detected)."""
    if device:
        return device.lower().startswith("cuda")
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:  # pragma: no cover - torch missing means CPU
        return False


class VieNeuPhonemizer:
    """sea-g2p rune counting for the scheduler's chunk grouping.

    ``phonemize`` returns the input text unchanged plus its rune count, so the
    engine can group sentences by phoneme budget while the decoder still
    receives text (the SDK phonemizes internally). English spans are left to
    sea-g2p's automatic Vi/En detection; nothing is stripped or re-tagged.
    """

    def __init__(self, factory: Any | None = None) -> None:
        #: Callable returning a sea-g2p pipeline; injected in tests.
        self._factory = factory or _default_pipeline
        self._pipeline: Any = None
        self._lock = threading.Lock()
        #: Words that produced no phonemes at all, per the SDK's own report.
        self.dropped_words = 0

    def _g2p(self) -> Any:
        with self._lock:
            if self._pipeline is None:
                self._pipeline = self._factory()
            return self._pipeline

    def phonemize(self, text: str) -> tuple[str, int]:
        """Return ``(text, rune_count)`` for one chunk of text.

        ``dropped_words`` is measured for real: sea-g2p emits one
        space-separated phoneme group per input word, so a word that
        produces no group is a dropped word. The counter accumulates across
        calls and is exported in the engine metrics.
        """
        runes = self._g2p().run(text, punc_norm=True)
        words = [word for word in text.split() if word.strip()]
        groups = [group for group in runes.split() if group.strip()]
        dropped = len(words) - len(groups)
        if dropped > 0:
            with self._lock:
                self.dropped_words += dropped
        return text, len(runes)


def _default_pipeline() -> Any:
    from sea_g2p import SEAPipeline

    return SEAPipeline(lang="vi")


def ref_fingerprint(ref_audio: str) -> str:
    """blake2b of the reference content; the URL string when it is not a file."""
    try:
        data = Path(ref_audio).read_bytes()
    except OSError:
        data = ref_audio.encode("utf-8")
    return hashlib.blake2b(data, digest_size=16).hexdigest()


class SpeakerProfileCache:
    """Thread-safe LRU of enrolled clone speakers, keyed by reference hash.

    A clone reference costs a denoise + speaker-encode pass on every decode;
    enrolling it once under an internal handle and reusing that handle skips
    the pass for every later chunk and request. Eviction calls the SDK's
    ``remove_voice`` when it has one.
    """

    def __init__(self, max_entries: int = 128) -> None:
        self.max_entries = max_entries
        self._entries: OrderedDict[str, str] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, fingerprint: str) -> str | None:
        with self._lock:
            handle = self._entries.get(fingerprint)
            if handle is None:
                self.misses += 1
                return None
            self._entries.move_to_end(fingerprint)
            self.hits += 1
            return handle

    def put(
        self,
        fingerprint: str,
        handle: str,
        on_evict: Callable[[str], None] | None = None,
    ) -> None:
        with self._lock:
            if fingerprint in self._entries:
                self._entries.move_to_end(fingerprint)
                return
            self._entries[fingerprint] = handle
            while len(self._entries) > self.max_entries:
                _, evicted = self._entries.popitem(last=False)
                self.evictions += 1
                if on_evict is not None:
                    on_evict(evicted)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
            }


class VieNeuDecoder:
    """One ``vieneu.Vieneu(mode="v3turbo")`` instance per loaded model.

    The base model serves presets and clones; a trained voice gets its own
    decoder built from its merged model directory. ``decode`` returns the
    whole chunk; ``decode_stream`` yields the SDK's frame-level audio as it
    is generated. The SDK has no ``speed`` argument on v3 Turbo, so speed is
    applied here as a time-domain resample of the decoded audio when it is
    not 1.0; at 1.0 the samples pass through byte-for-byte.
    """

    sample_rate = SAMPLE_RATE

    def __init__(
        self,
        backbone_repo: str,
        precision: str = "fp32",
        device: str | None = None,
        sdk: Any | None = None,
        watermark: bool = False,
    ) -> None:
        self.backbone_repo = backbone_repo
        #: Off by default: the native output contract is the decoder's raw
        #: samples. ``VIENEU_WATERMARK=1`` opts in and the SDK stamps audio.
        self.watermark = watermark
        self._sdk = (
            sdk if sdk is not None else _build_sdk(backbone_repo, precision, device)
        )
        #: Enrolled clone speakers, keyed by reference fingerprint.
        self.speakers = SpeakerProfileCache()

    def _resolve_speaker(
        self, voice: str, ref_audio: str | None
    ) -> tuple[str, str | None]:
        """Return ``(voice, ref_audio)`` for one decode, enrolling clones once.

        When the SDK exposes ``add_voice`` the reference is enrolled under an
        internal handle the first time and reused afterwards; when it does
        not (fake doubles) the reference passes through untouched.
        """
        if not ref_audio:
            return voice, None
        fingerprint = ref_fingerprint(ref_audio)
        handle = self.speakers.get(fingerprint)
        if handle is not None:
            return handle, None
        handle = f"_clone_{fingerprint[:16]}"
        if hasattr(self._sdk, "add_voice"):
            self._sdk.add_voice(handle, ref_audio)
            self.speakers.put(fingerprint, handle, on_evict=self._sdk.remove_voice)
            return handle, None
        return voice, ref_audio

    def decode(
        self,
        text: str,
        voice: str,
        speed: float,
        ref_audio: str | None = None,
        temperature: float = 0.8,
    ) -> np.ndarray:
        """Synthesize one text chunk into one 48 kHz float32 array.

        ``speed`` is not an SDK argument on v3 Turbo (its ``**kwargs`` would
        swallow it silently); a speed other than 1.0 resamples the decoded
        array in the time domain after the call. ``max_chars=SDK_CHUNK_CHARS``
        lets the SDK re-split a grouped chunk at sentence boundaries and insert
        its natural pauses; ``temperature`` drives the backbone sampling.
        """
        speaker, reference = self._resolve_speaker(voice, ref_audio)
        kwargs: dict[str, Any] = {
            "voice": speaker,
            "apply_watermark": self.watermark,
            "max_chars": SDK_CHUNK_CHARS,
            "temperature": temperature,
        }
        if reference:
            kwargs["ref_audio"] = reference
        audio = self._sdk.infer(text, **kwargs)
        return _resample(np.asarray(audio, dtype=np.float32), speed)

    def decode_stream(
        self,
        text: str,
        voice: str,
        speed: float,
        ref_audio: str | None = None,
        temperature: float = 0.8,
    ) -> Iterator[np.ndarray]:
        """Yield 48 kHz float32 chunks as the SDK generates them.

        Each chunk is resampled independently when ``speed != 1.0``; at
        1.0 the SDK's chunks are yielded unchanged.
        """
        speaker, reference = self._resolve_speaker(voice, ref_audio)
        kwargs: dict[str, Any] = {
            "voice": speaker,
            "apply_watermark": self.watermark,
            "max_chars": SDK_CHUNK_CHARS,
            "temperature": temperature,
        }
        if reference:
            kwargs["ref_audio"] = reference
        for chunk in self._sdk.infer_stream(text, **kwargs):
            yield _resample(np.asarray(chunk, dtype=np.float32), speed)

    def decode_batch(
        self,
        texts: list[str],
        voice: str,
        speed: float,
        ref_audio: str | None = None,
        temperature: float = 0.8,
    ) -> list[np.ndarray]:
        """Synthesize many texts in one batched call (GPU path only).

        Maps to ``sdk.infer_batch``: all texts share one voice and their
        chunks are flattened and batched together, so many short texts fill
        the batch. On CPU/ONNX the SDK runs them sequentially anyway. Each
        result is resampled when ``speed != 1.0``.
        """
        speaker, reference = self._resolve_speaker(voice, ref_audio)
        kwargs: dict[str, Any] = {
            "voice": speaker,
            "apply_watermark": self.watermark,
            "max_chars": SDK_CHUNK_CHARS,
            "temperature": temperature,
        }
        if reference:
            kwargs["ref_audio"] = reference
        results = self._sdk.infer_batch(texts, **kwargs)
        return [
            _resample(np.asarray(item, dtype=np.float32), speed) for item in results
        ]

    def close(self) -> None:
        close = getattr(self._sdk, "close", None)
        if close is not None:
            close()


def _resample(audio: np.ndarray, speed: float) -> np.ndarray:
    """Pitch-preserving time stretch when ``speed != 1.0``; untouched at 1.0.

    The native output contract keeps speed == 1.0 byte-exact; any other
    speed scales the length by ``1/speed`` and keeps the pitch (ffmpeg
    ``atempo`` phase stretch, see :func:`app.audio.resample_time`).
    """
    if speed == 1.0:
        return audio
    return resample_time(audio, speed)


def split_sentences(text: str) -> list[str]:
    """Split normalized text into sentences, terminators attached.

    Newlines also break. The frontend has already expanded numbers, dates and
    units, so what remains is prose the splitter can trust.
    """
    parts: list[str] = []
    start = 0
    for end in sentence_end_positions(text):
        part = text[start:end].strip()
        if part:
            parts.append(part)
        start = end
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def fit_text(
    text_chunk: str,
    phonemizer: Phonemizer,
    max_runes: int,
    depth: int = 0,
) -> list[str]:
    """Split ``text_chunk`` until each piece is at most ``max_runes`` runes.

    Cuts at clause breaks (``; , : — -`` then space), longest pause first,
    recursion depth capped at 8. Never rejects or truncates, and the pieces
    concatenate back to the input exactly — no separator is dropped.
    """
    clause_breaks = (";", ",", ":", "—", "-", " ")
    _, runes = phonemizer.phonemize(text_chunk)
    if runes <= max_runes or depth >= 8:
        return [text_chunk]

    cutoff = len(text_chunk) // 2
    split_at = 0
    for token in clause_breaks:
        position = text_chunk.rfind(token, 0, cutoff)
        if position > 0:
            split_at = max(split_at, position + len(token))
    if not split_at:
        split_at = cutoff

    # The split is exact: head and tail concatenate back to the input, so no
    # space or terminator is ever lost at a clause break.
    head, tail = text_chunk[:split_at], text_chunk[split_at:]
    if not head.strip() or not tail.strip():
        return [text_chunk]
    return [
        *fit_text(head, phonemizer, max_runes, depth + 1),
        *fit_text(tail, phonemizer, max_runes, depth + 1),
    ]
