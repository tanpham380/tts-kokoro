"""Upload caps, path-traversal and SSRF guards, and audio validity checks.

Everything the training endpoint and ``reference_audio`` accept passes
through here before it touches the disk:

* **Streaming upload byte cap.** Multipart clips are read in chunks and
  aborted the moment a clip or the whole upload crosses its limit, so a
  hostile client cannot stream gigabytes into memory. Over cap → ``413``.
* **Path traversal.** ``reference_audio`` must resolve inside the allowed
  data directory; ``..`` and absolute paths outside the root are refused.
* **SSRF.** Only ``http``/``https`` URLs are accepted as remote references;
  every other scheme (``file``, ``s3``, ...) is refused.
* **Audio validity.** The clip must be soundfile-readable, 3-8 seconds
  long, and not fully silent. Anything else → ``400``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from urllib.parse import urlparse

from .schemas import APIError

#: A 3-8 s 48 kHz clip is at most a few MB; the cap is generous but bounded.
MAX_REFERENCE_BYTES = 8 * 1024 * 1024

#: Schemes allowed for a remote ``reference_audio``.
ALLOWED_SCHEMES = ("http", "https")

#: Chunk size the streaming upload reader uses.
_UPLOAD_CHUNK = 1 << 20


def ref_fingerprint(reference: str | None, voice_id: str) -> str:
    """Cache-key fingerprint for the reference audio.

    blake2b over the reference content when it is a local file, over the URL
    when it is remote, and the resolved voice id when there is no reference
    at all. Two clones of the same clip share a fingerprint; a different
    clip never does.
    """
    if not reference:
        return voice_id
    if reference.startswith(("http://", "https://")):
        material = reference.encode("utf-8")
    else:
        try:
            material = Path(reference).read_bytes()[:MAX_REFERENCE_BYTES]
        except OSError:
            material = reference.encode("utf-8")
    return hashlib.blake2b(material, digest_size=16).hexdigest()


def check_reference(reference: str | None, root: Path) -> None:
    """Guard ``reference_audio`` against traversal and odd schemes.

    ``root`` is the allowed data directory. Raises ``APIError`` 400 with
    code ``invalid_reference`` on anything outside it.
    """
    if not reference:
        return
    if reference.startswith(("http://", "https://")):
        parsed = urlparse(reference)
        if parsed.scheme not in ALLOWED_SCHEMES or not parsed.hostname:
            raise APIError(
                f"reference_audio scheme {parsed.scheme!r} is not allowed",
                status_code=400,
                code="invalid_reference",
                param="reference_audio",
            )
        return
    path = Path(reference)
    if ".." in path.parts:
        raise APIError(
            "reference_audio must not contain '..'",
            status_code=400,
            code="invalid_reference",
            param="reference_audio",
        )
    root = root.resolve()
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise APIError(
            f"reference_audio {reference!r} is outside the data directory",
            status_code=400,
            code="invalid_reference",
            param="reference_audio",
        )


def check_audio_validity(path: Path) -> None:
    """A soundfile-readable clip, 3-8 s long, not fully silent. Else 400."""
    import numpy as np
    import soundfile as sf

    try:
        info = sf.info(str(path))
    except Exception as exc:
        raise APIError(
            f"clip is not readable audio: {exc}",
            status_code=400,
            code="dataset_invalid",
            param="clips",
        ) from exc
    duration = info.duration
    if not (3.0 <= duration <= 8.0):
        raise APIError(
            f"clip is {duration:.1f}s, outside the 3-8s window",
            status_code=400,
            code="dataset_invalid",
            param="clips",
        )
    wav, _ = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak < 1e-4:
        raise APIError(
            "clip is fully silent",
            status_code=400,
            code="dataset_invalid",
            param="clips",
        )


async def read_upload_capped(upload, limit: int, label: str) -> bytes:
    """Read one multipart upload, aborting with 413 past ``limit`` bytes."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(_UPLOAD_CHUNK)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise APIError(
                f"{label} exceeds the {limit}-byte limit",
                status_code=413,
                code="upload_too_large",
                param="clips",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def check_total_bytes(total: int, limit: int) -> None:
    """Raise 413 once the whole upload crosses ``limit`` bytes."""
    if total > limit:
        raise APIError(
            f"upload totals {total} bytes, over the {limit}-byte limit",
            status_code=413,
            code="upload_too_large",
            param="clips",
        )
