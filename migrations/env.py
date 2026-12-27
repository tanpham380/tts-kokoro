"""Alembic environment for the VieNeu TTS store.

The URL comes from the ``sqlalchemy.url`` ini option, which the store
overrides per-instance with its own SQLite path. Migrations are numbered
revisions under ``versions/``.
"""

from __future__ import annotations

from alembic import context
from sqlalchemy import engine_from_config, pool

config = context.config

if context.is_offline_mode():
    raise RuntimeError("offline mode is not supported; the store runs online")

engine = engine_from_config(
    config.get_section(config.config_ini_section, {}),
    prefix="sqlalchemy.",
    poolclass=pool.NullPool,
)


def run_migrations_online() -> None:
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=None)
        with context.begin_transaction():
            context.run_migrations()


run_migrations_online()