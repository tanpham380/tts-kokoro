"""Command line entrypoint for ``vieneu-tts-server``.

GPUStack appends ``--model-path``, ``--served-model-name``, ``--host`` and
``--port`` to the entrypoint, so those flags exist and win over the
environment. A flag left unset stays ``None`` and ``Settings.from_env``
still picks the value up.
"""

from __future__ import annotations

import argparse
import logging
from typing import Any

from .config import RuntimeConfig, Settings
from .engine import TTSEngine
from .server import create_app
from .train import TrainingService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vieneu-tts-server",
        description="OpenAI-compatible Vietnamese TTS server on VieNeu-TTS v3 Turbo",
    )
    parser.add_argument("--model-path", help="backbone repo id or local directory")
    parser.add_argument("--served-model-name", help="model id advertised by /v1/models")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--device", help="cuda | cuda:0 | mps | cpu | auto")
    parser.add_argument("--precision", choices=("fp32", "int8"))
    parser.add_argument("--api-key")
    parser.add_argument("--default-voice")
    parser.add_argument("--max-concurrency", type=int)
    parser.add_argument("--max-inflight", type=int)
    parser.add_argument("--preload", action="store_true", default=None)
    parser.add_argument("--no-preload", dest="preload", action="store_false")
    parser.add_argument("--warmup", action="store_true", default=None)
    parser.add_argument("--no-warmup", dest="warmup", action="store_false")
    parser.add_argument("--log-level")
    parser.add_argument("--registry", help="path to data/voices.json")
    parser.add_argument("--train-data-dir", help="root of per-job training storage")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings.from_env()
    overrides: dict[str, Any] = {}
    for name in (
        "model_path",
        "served_model_name",
        "host",
        "port",
        "device",
        "precision",
        "api_key",
        "default_voice",
        "max_concurrency",
        "max_inflight_requests",
        "preload",
        "warmup",
        "log_level",
        "registry_path",
        "train_data_dir",
    ):
        value = getattr(args, name, None)
        if value is not None:
            overrides[name] = value
    settings = settings.merge(**overrides)

    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    runtime = RuntimeConfig.from_settings(settings)
    engine = TTSEngine(settings, runtime=runtime)
    trainer = TrainingService(settings, engine.registry, engine=engine, runtime=runtime)
    app = create_app(settings, runtime=runtime, engine=engine, trainer=trainer)

    import uvicorn

    uvicorn.run(
        app, host=settings.host, port=settings.port, log_level=settings.log_level
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
