"""Structured logging: one JSON object per line when ``LOG_JSON=1``.

Every line carries the fields the production gap analysis asks for —
``request_id``, ``voice``, ``job_id``, ``latency_ms``, ``rtf``, ``state`` —
plus the usual level/logger/message. Callers attach them through the
standard ``extra=`` mapping on :class:`logging.LogRecord`.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

#: Fields copied from a LogRecord into the JSON payload when present.
LOG_FIELDS = (
    "request_id",
    "span_id",
    "voice",
    "job_id",
    "latency_ms",
    "rtf",
    "state",
    "status",
    "method",
    "path",
)


class JsonFormatter(logging.Formatter):
    """Render one log record as a single JSON line."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "time": round(record.created, 3),
            "iso": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for field in LOG_FIELDS:
            value = getattr(record, field, None)
            if value is not None:
                payload[field] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def install_json_logging(level: str = "info") -> None:
    """Point the root logger at :class:`JsonFormatter` (idempotent)."""
    root = logging.getLogger()
    formatter = JsonFormatter()
    for handler in root.handlers:
        handler.setFormatter(formatter)
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(formatter)
        root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
