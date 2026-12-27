"""``python -m vieneu_finetune {train,merge,voice}`` — the training CLI.

Forwards to the upstream ``finetune/train_lora.py``, ``finetune/merge_lora.py``
and ``finetune/make_voice.py`` scripts found by :func:`find_finetune_dir`.
Runs them in-process via :mod:`runpy` so the subprocess the training service
spawns stays a single OS process (and a CUDA OOM dies with it).

``voice`` packs the trained voice as a preset: it extracts the speaker
embedding from a reference clip and writes ``<out>/voices_v3_turbo.json``,
which the SDK loads from the model folder on init (``_load_repo_voices``).
"""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

from . import DEFAULT_EPOCHS, DEFAULT_LR, DEFAULT_RANK, find_finetune_dir


def _build_train_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vieneu_finetune train")
    parser.add_argument("--data", required=True, help="train.parquet path")
    parser.add_argument("--output-dir", required=True, help="where the run lands")
    parser.add_argument("--run", required=True, help="run name under output-dir")
    parser.add_argument("--base", required=True, help="base model repo or dir")
    parser.add_argument(
        "--r", default=DEFAULT_RANK, help=f"LoRA rank (default {DEFAULT_RANK})"
    )
    parser.add_argument(
        "--lr", default=DEFAULT_LR, help=f"learning rate (default {DEFAULT_LR})"
    )
    parser.add_argument(
        "--epochs", default=DEFAULT_EPOCHS, help=f"epochs (default {DEFAULT_EPOCHS})"
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="merge the adapter into the base model after training",
    )
    return parser


def _build_merge_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vieneu_finetune merge")
    parser.add_argument("--adapter", required=True, help="adapter directory")
    parser.add_argument("--out", required=True, help="merged model output directory")
    parser.add_argument("--base", required=True, help="base model repo or dir")
    return parser


def _build_voice_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vieneu_finetune voice")
    parser.add_argument(
        "--audio", required=True, help="3-8 s clean clip of the voice speaker"
    )
    parser.add_argument("--name", required=True, help="voice name (preset key)")
    parser.add_argument("--description", default="", help="preset description")
    parser.add_argument("--gender", default="", help="male | female")
    parser.add_argument(
        "--out", required=True, help="merged model folder (gets voices_v3_turbo.json)"
    )
    parser.add_argument(
        "--base",
        default="pnnbao-ump/VieNeu-TTS-v3-Turbo",
        help="repo providing codec + speaker encoder",
    )
    parser.add_argument(
        "--no-denoise", action="store_true", help="skip denoise of the clip"
    )
    return parser


def run(argv: list[str] | None = None) -> int:
    """Parse ``argv`` and run the matching upstream script. Returns an exit code."""
    args = argv if argv is not None else sys.argv[1:]
    parser = argparse.ArgumentParser(prog="vieneu_finetune")
    sub = parser.add_subparsers(dest="command", required=True)
    train_parser = _build_train_parser()
    merge_parser = _build_merge_parser()
    voice_parser = _build_voice_parser()
    sub.add_parser("train", parents=[train_parser])
    sub.add_parser("merge", parents=[merge_parser])
    sub.add_parser("voice", parents=[voice_parser])
    parsed = parser.parse_args(args)

    try:
        finetune_dir = Path(find_finetune_dir())
    except FileNotFoundError as exc:
        print(f"vieneu_finetune: {exc}", file=sys.stderr)
        return 2

    if parsed.command == "train":
        script = finetune_dir / "train_lora.py"
        forwarded = [
            "--data",
            parsed.data,
            "--output-dir",
            parsed.output_dir,
            "--run",
            parsed.run,
            "--base",
            parsed.base,
            "--r",
            str(parsed.r),
            "--lr",
            str(parsed.lr),
            "--epochs",
            str(parsed.epochs),
        ]
        if parsed.merge:
            forwarded.append("--merge")
    elif parsed.command == "merge":
        script = finetune_dir / "merge_lora.py"
        forwarded = [
            "--adapter",
            parsed.adapter,
            "--out",
            parsed.out,
            "--base",
            parsed.base,
        ]
    else:
        script = finetune_dir / "make_voice.py"
        forwarded = [
            "--audio",
            parsed.audio,
            "--name",
            parsed.name,
            "--description",
            parsed.description,
            "--gender",
            parsed.gender,
            "--out",
            parsed.out,
            "--base",
            parsed.base,
        ]
        if parsed.no_denoise:
            forwarded.append("--no-denoise")

    if not script.is_file():
        print(f"vieneu_finetune: missing {script}", file=sys.stderr)
        return 2

    sys.argv = [str(script), *forwarded]
    runpy.run_path(str(script), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
