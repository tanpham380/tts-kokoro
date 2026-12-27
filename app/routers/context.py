"""Shared state and helpers for the two router groups.

``RouterContext`` carries everything the routes need — settings, runtime
config, engine, trainer, and the activity ring — so the OpenAI-compatible
router and the product routers stay independent modules without circular
imports. The auth, speed-clamp and model-name checks live here because both
router groups use them.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import RuntimeConfig, Settings
from ..engine import TTSEngine
from ..schemas import APIError
from ..train import TrainingService


@dataclass
class RouterContext:
    """Everything the routes share, built once by ``create_app``."""

    settings: Settings
    runtime: RuntimeConfig
    engine: TTSEngine
    trainer: TrainingService
    version: str = ""
    activity: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=200))

    def record_activity(self, event: dict[str, Any]) -> None:
        import time

        event["at"] = round(time.time(), 3)
        self.activity.append(event)

    @property
    def data_root(self) -> Path:
        """The directory ``reference_audio`` paths must stay inside."""
        return Path(self.settings.registry_path).parent


def check_auth(request: Any, settings: Settings) -> None:
    """Bearer or X-Api-Key auth, enforced only when ``API_KEY`` is set."""
    if not settings.api_key:
        return
    header = request.headers.get("authorization") or ""
    key = header[7:].strip() if header.lower().startswith("bearer ") else header.strip()
    if not key:
        key = (request.headers.get("x-api-key") or "").strip()
    if key != settings.api_key:
        raise APIError(
            "invalid API key", status_code=401, code="invalid_api_key", param="api_key"
        )


def pace(speed: float, runtime: RuntimeConfig) -> float:
    """The engine's speed clamp, computed here so cache keys match."""
    return min(max(speed, 0.25), runtime.speed_max)


def check_model(requested: str | None, settings: Settings) -> None:
    """Accept the served name, the model path, its basename and tts-1 aliases.

    The GPUStack route name (``ROUTE_NAME`` env) is accepted too, because the
    Generic Proxy may forward a request whose ``model`` is the route name.
    """
    if requested is None or not requested.strip():
        return
    name = requested.strip()
    accepted = {
        settings.served_model_name,
        settings.model_path,
        Path(settings.model_path).name,
        "tts-1",
        "tts-1-hd",
    }
    if settings.route_name:
        accepted.add(settings.route_name)
    if name not in accepted:
        raise APIError(
            f"model {name!r} not found",
            status_code=404,
            code="model_not_found",
            param="model",
        )
