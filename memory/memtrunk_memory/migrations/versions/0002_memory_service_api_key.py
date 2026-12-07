"""Service-owned API keys for the standalone memory service's own callers.

``memory_service_api_key`` holds the hash and a short prefix of each ``mk_`` key a caller of
``/mcp`` and ``/v1/ingest`` presents when no gateway stands in front of the service. The table is
memory's own: it exists only in memory's database and the gateway-to-memory data migration never
copies it. Explicit DDL, never derived from the ORM models. PostgreSQL only, like the baseline.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0002_memory_service_api_key"
down_revision = "0001_memory_baseline"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError(
            "memory's Alembic history is PostgreSQL-only; SQLite builds its schema with create_all"
        )
    op.create_table(
        "memory_service_api_key",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("keyPrefix", sa.String(), nullable=False),
        sa.Column("keyHash", sa.String(), nullable=False),
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("scopes", sa.JSON(), nullable=False),
        sa.Column("createdAt", sa.String(), nullable=False),
        sa.Column("revokedAt", sa.String(), nullable=True),
        sa.Column("lastUsedAt", sa.String(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("keyHash", name="uq_memory_service_api_key_keyHash"),
    )
    op.create_index(
        "ix_memory_service_api_key_userId", "memory_service_api_key", ["userId"], unique=False
    )


def downgrade() -> None:
    op.drop_index("ix_memory_service_api_key_userId", table_name="memory_service_api_key")
    op.drop_table("memory_service_api_key")
