"""SQLite persistence for the voice registry and training jobs.

SQLite is the single source of truth (decision 4, 2026-12-27): ``data/
voices.json`` is migrated once and then dropped. Two tables:

* ``voices`` — the registry: id, label, kind, device, model_dir, voices_json,
  gender, style, language, state, created_at, and the consent columns.
* ``train_jobs`` — training jobs: id, name, state, wer, phase_seconds,
  created_at, finished_at, error.

Migrations are numbered Alembic revisions under ``migrations/versions``. The
store applies them on open when Alembic is importable; otherwise it creates
the schema directly so a bare test environment still works.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger("vieneu_server.store")

#: Fallback schema, identical to migration 0001_init.
SCHEMA = """
CREATE TABLE IF NOT EXISTS voices (
    id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'preset',
    backend TEXT NOT NULL DEFAULT 'vieneu',
    device TEXT NOT NULL DEFAULT 'any',
    model_dir TEXT,
    voices_json TEXT,
    gender TEXT NOT NULL DEFAULT '',
    style TEXT NOT NULL DEFAULT 'general',
    language TEXT NOT NULL DEFAULT 'vi-VN',
    state TEXT NOT NULL DEFAULT 'ready',
    created_at REAL,
    consent_owner TEXT,
    consent_date TEXT,
    consent_source TEXT
);
CREATE TABLE IF NOT EXISTS train_jobs (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    state TEXT NOT NULL,
    wer REAL,
    phase_seconds REAL,
    created_at REAL,
    finished_at REAL,
    error TEXT
);
"""

_VOICE_COLUMNS = (
    "id",
    "label",
    "kind",
    "backend",
    "device",
    "model_dir",
    "voices_json",
    "gender",
    "style",
    "language",
    "state",
    "created_at",
    "consent_owner",
    "consent_date",
    "consent_source",
)

_JOB_COLUMNS = (
    "id",
    "name",
    "state",
    "wer",
    "phase_seconds",
    "created_at",
    "finished_at",
    "error",
)


class Store:
    """A thread-safe SQLite handle for the two tables."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._migrate()

    def _migrate(self) -> None:
        try:
            from alembic import command
            from alembic.config import Config

            root = Path(__file__).resolve().parents[1]
            config = Config(str(root / "alembic.ini"))
            config.set_main_option("sqlalchemy.url", f"sqlite:///{self.path}")
            command.upgrade(config, "head")
            return
        except Exception:  # pragma: no cover - bare test env without alembic
            logger.debug("alembic unavailable, creating schema directly", exc_info=True)
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # -- voices ---------------------------------------------------------------

    def voices_all(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM voices ORDER BY rowid").fetchall()
        return [dict(row) for row in rows]

    def voice_upsert(self, data: dict[str, Any]) -> None:
        cols = [c for c in _VOICE_COLUMNS if c in data]
        placeholders = ", ".join("?" for _ in cols)
        updates = ", ".join(f"{c}=excluded.{c}" for c in cols if c != "id")
        sql = (
            f"INSERT INTO voices ({', '.join(cols)}) VALUES ({placeholders}) "
            f"ON CONFLICT(id) DO UPDATE SET {updates}"
        )
        with self._lock:
            self._conn.execute(sql, [data[c] for c in cols])
            self._conn.commit()

    def voice_delete(self, voice_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM voices WHERE id = ?", (voice_id,))
            self._conn.commit()

    def voices_count(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM voices").fetchone()[0]

    # -- train jobs -----------------------------------------------------------

    def jobs_all(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM train_jobs ORDER BY created_at"
            ).fetchall()
        return [dict(row) for row in rows]

    def job_upsert(self, data: dict[str, Any]) -> None:
        cols = [c for c in _JOB_COLUMNS if c in data]
        placeholders = ", ".join("?" for _ in cols)
        updates = ", ".join(f"{c}=excluded.{c}" for c in cols if c != "id")
        sql = (
            f"INSERT INTO train_jobs ({', '.join(cols)}) VALUES ({placeholders}) "
            f"ON CONFLICT(id) DO UPDATE SET {updates}"
        )
        with self._lock:
            self._conn.execute(sql, [data[c] for c in cols])
            self._conn.commit()

    def job_delete(self, job_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM train_jobs WHERE id = ?", (job_id,))
            self._conn.commit()
