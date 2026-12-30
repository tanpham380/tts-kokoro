"""Production-shape checks: module app, route table, CLI, finetune wrapper, images."""

from pathlib import Path

import pytest

import app.cli
import vieneu_finetune
from app.server import app as module_app


def test_module_app_exists_for_uvicorn_run_command():
    # deploy/gpustack-backend.yaml runs `uvicorn app.server:app`.
    assert module_app is not None


def _route_paths(routes) -> set[str]:
    """Collect every route path, recursing through included routers and mounts.

    FastAPI's ``include_router`` wraps each router in an ``_IncludedRouter``
    that has no ``path`` of its own; the real paths live on the wrapped
    router's routes. Mounts (the /ui static files) hide theirs under
    ``.routes``.
    """
    paths: set[str] = set()
    for route in routes:
        path = getattr(route, "path", None)
        if path:
            paths.add(path)
        included = getattr(route, "original_router", None)
        if included is not None:
            paths |= _route_paths(included.routes)
        else:
            mounted = getattr(route, "routes", None)
            if mounted:
                paths |= _route_paths(mounted)
    return paths


def test_route_table_is_complete():
    paths = _route_paths(module_app.routes)
    expected = {
        "/v1/audio/speech",
        "/v1/audio/speech/ws",
        "/v1/voices",
        "/v1/audio/voices",
        "/v1/voices/train",
        "/v1/voices/train/{job_id}",
        "/v1/config",
        "/v1/models",
        "/health",
        "/ready",
        "/live",
        "/metrics",
        "/metrics/prometheus",
    }
    assert expected <= paths


def test_cli_parser_maps_gpustack_flags():
    args = app.cli.build_parser().parse_args(
        [
            "--model-path",
            "/models/x",
            "--port",
            "9",
            "--device",
            "cpu",
            "--served-model-name",
            "my-tts",
            "--api-key",
            "k",
            "--log-level",
            "debug",
        ]
    )
    assert args.model_path == "/models/x"
    assert args.port == 9
    assert args.device == "cpu"
    assert args.served_model_name == "my-tts"
    assert args.api_key == "k"
    assert args.log_level == "debug"


def test_finetune_dir_env_must_exist(monkeypatch):
    monkeypatch.setenv("VIENEU_FINETUNE_DIR", "/nope/nothing")
    with pytest.raises(FileNotFoundError):
        vieneu_finetune.find_finetune_dir()


def test_finetune_cli_forwards_to_upstream_train_script(monkeypatch, capsys, tmp_path):
    finetune = tmp_path / "finetune"
    finetune.mkdir()
    (finetune / "train_lora.py").write_text(
        "import sys\nprint('TRAIN', *sys.argv[1:])\n", encoding="utf-8"
    )
    monkeypatch.setenv("VIENEU_FINETUNE_DIR", str(finetune))
    code = vieneu_finetune.run(
        [
            "train",
            "--data",
            "d.parquet",
            "--output-dir",
            "out",
            "--run",
            "giọng",
            "--base",
            "base/repo",
        ]
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert printed.startswith("TRAIN --data d.parquet --output-dir out --run giọng")
    assert "--base base/repo" in printed
    # Spec defaults: rank 16, lr 2e-4, 3 epochs.
    assert "--r 16" in printed
    assert "--lr 2e-4" in printed
    assert "--epochs 3" in printed


def test_finetune_cli_merge_forwards(monkeypatch, capsys, tmp_path):
    finetune = tmp_path / "finetune"
    finetune.mkdir()
    (finetune / "merge_lora.py").write_text(
        "import sys\nprint('MERGE', *sys.argv[1:])\n", encoding="utf-8"
    )
    monkeypatch.setenv("VIENEU_FINETUNE_DIR", str(finetune))
    code = vieneu_finetune.run(["merge", "--adapter", "a", "--out", "m", "--base", "b"])
    assert code == 0
    assert capsys.readouterr().out == "MERGE --adapter a --out m --base b\n"


def test_dockerfiles_target_the_python_server():
    gpu = Path("Dockerfile").read_text(encoding="utf-8")
    cpu = Path("Dockerfile.cpu").read_text(encoding="utf-8")
    assert "app.server:app" in gpu
    assert "app.server:app" in cpu
    assert "vieneu" in gpu
    # The CPU image installs no torch wheel.
    assert "torch==" not in cpu
    assert ".[cuda]" not in cpu


def test_deploy_manifests_use_the_uvicorn_run_command():
    for name in ("deploy/gpustack-backend.yaml", "deploy/gpustack-backend-source.yaml"):
        text = Path(name).read_text(encoding="utf-8")
        assert "uvicorn app.server:app" in text
        assert "health_check_path: /v1/models" in text
        assert "custom_framework: cuda" in text
        assert "custom_framework: cpu" in text
        assert "MODEL_PATH" in text
