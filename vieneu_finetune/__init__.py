"""Thin wrapper over the upstream VieNeu-TTS finetune CLIs.

The ``vieneu`` wheel ships the inference SDK but not the ``finetune/``
scripts. This package exposes them as ``python -m vieneu_finetune train``
and ``python -m vieneu_finetune merge`` so the training service can run
them as isolated subprocesses (a CUDA OOM in the trainer must never take
the server down).

The upstream scripts are located through ``VIENEU_FINETUNE_DIR``; when it
is unset the package looks inside the installed ``vieneu`` distribution
and in a sibling ``VieNeu-TTS`` checkout. Defaults match the spec: rank
16, lr 2e-4, 3 epochs, bf16.
"""

from __future__ import annotations

__all__ = ["find_finetune_dir", "main", "run"]

DEFAULT_RANK = "16"
DEFAULT_LR = "2e-4"
DEFAULT_EPOCHS = "3"


def find_finetune_dir() -> object:
    """Locate the upstream ``finetune/`` directory.

    Raises :class:`FileNotFoundError` when no candidate exists; the caller
    (``__main__``) turns that into a clear message.
    """
    import os
    from pathlib import Path

    env = os.environ.get("VIENEU_FINETUNE_DIR")
    if env:
        path = Path(env).expanduser()
        if not path.is_dir():
            raise FileNotFoundError(f"VIENEU_FINETUNE_DIR={env} is not a directory")
        return path

    candidates: list[Path] = []
    try:
        import vieneu

        pkg = Path(vieneu.__file__).resolve().parent
        candidates.extend(
            [
                pkg / "finetune",
                pkg.parent / "finetune",
                pkg.parent.parent / "VieNeu-TTS" / "finetune",
            ]
        )
    except ImportError:  # pragma: no cover - the SDK is always installed
        pass
    candidates.append(Path.cwd() / "finetune")
    candidates.append(Path.cwd().parent / "VieNeu-TTS" / "finetune")

    for candidate in candidates:
        if (candidate / "train_lora.py").is_file():
            return candidate
    raise FileNotFoundError(
        "no upstream finetune/ directory found; set VIENEU_FINETUNE_DIR to "
        "the checkout of https://github.com/pnnbao97/VieNeu-TTS"
    )


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m vieneu_finetune``."""
    from .__main__ import run

    return run(argv)


def run(argv: list[str] | None = None) -> int:
    """Run the training CLI in-process; same as ``python -m vieneu_finetune``.

    Re-exported from :mod:`vieneu_finetune.__main__` so tests and scripts can
    call ``vieneu_finetune.run([...])`` directly.
    """
    from .__main__ import run as _run

    return _run(argv)
