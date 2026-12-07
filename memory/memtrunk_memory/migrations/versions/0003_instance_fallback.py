"""The instance fallback summarizer and the per-user entitlement to it.

``memory_fallback_summarizer`` is the one sealed endpoint a master admin sets at runtime;
``memory_principal.summarizerFallbackAllowed`` mirrors the gateway's per-user switch and defaults
closed, so no existing user gains access. Explicit DDL, never derived from the ORM models.
PostgreSQL only, like the baseline.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0003_instance_fallback"
down_revision = "0002_memory_service_api_key"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError(
            "memory's Alembic history is PostgreSQL-only; SQLite builds its schema with create_all"
        )
    op.create_table(
        "memory_fallback_summarizer",
        sa.Column("id", sa.Integer(), autoincrement=False, nullable=False),
        sa.Column("provider", sa.String(), nullable=False),
        sa.Column("baseUrl", sa.String(), nullable=True),
        sa.Column("model", sa.String(), nullable=False),
        sa.Column("keySource", sa.String(), server_default="raw", nullable=False),
        sa.Column("keyId", sa.String(), nullable=True),
        sa.Column("ownerUserId", sa.String(), nullable=True),
        sa.Column("apiKeyCiphertext", sa.String(), nullable=True),
        sa.Column("enabled", sa.Boolean(), server_default="0", nullable=False),
        sa.Column("dailyCapUsd", sa.Float(), server_default="1.0", nullable=False),
        sa.Column("updatedAt", sa.String(), nullable=False),
        sa.Column("updatedBy", sa.String(), nullable=True),
        sa.CheckConstraint("id = 1", name="ck_memory_fallback_summarizer_single_row"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.add_column(
        "memory_principal",
        sa.Column("summarizerFallbackAllowed", sa.Boolean(), server_default="0", nullable=False),
    )


def downgrade() -> None:
    op.drop_column("memory_principal", "summarizerFallbackAllowed")
    op.drop_table("memory_fallback_summarizer")
