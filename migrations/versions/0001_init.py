"""Initial schema: voices and train_jobs.

Revision ID: 0001
Revises:
Create Date: 2026-12-27
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "voices",
        sa.Column("id", sa.Text(), primary_key=True),
        sa.Column("label", sa.Text(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False, server_default="preset"),
        sa.Column("backend", sa.Text(), nullable=False, server_default="vieneu"),
        sa.Column("device", sa.Text(), nullable=False, server_default="any"),
        sa.Column("model_dir", sa.Text(), nullable=True),
        sa.Column("voices_json", sa.Text(), nullable=True),
        sa.Column("gender", sa.Text(), nullable=False, server_default=""),
        sa.Column("style", sa.Text(), nullable=False, server_default="general"),
        sa.Column("language", sa.Text(), nullable=False, server_default="vi-VN"),
        sa.Column("state", sa.Text(), nullable=False, server_default="ready"),
        sa.Column("created_at", sa.Float(), nullable=True),
        sa.Column("consent_owner", sa.Text(), nullable=True),
        sa.Column("consent_date", sa.Text(), nullable=True),
        sa.Column("consent_source", sa.Text(), nullable=True),
    )
    op.create_table(
        "train_jobs",
        sa.Column("id", sa.Text(), primary_key=True),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("state", sa.Text(), nullable=False),
        sa.Column("wer", sa.Float(), nullable=True),
        sa.Column("phase_seconds", sa.Float(), nullable=True),
        sa.Column("created_at", sa.Float(), nullable=True),
        sa.Column("finished_at", sa.Float(), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
    )


def downgrade() -> None:
    op.drop_table("train_jobs")
    op.drop_table("voices")