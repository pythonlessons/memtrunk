"""The usefulness judge's tool-excerpt store.

``usefulness_tool_excerpt`` holds scrubbed, capped tool_result excerpts kept only so the judge can
see what a tool returned: owner-scoped, 7-day TTL, erased with the owner, never read by recall or
export. Purely additive, so the previous application revision never touches it. The table is
memory's own: it exists only in memory's database and the gateway-to-memory data migration never
copies it. Explicit DDL, never derived from the ORM models. PostgreSQL only, like the baseline.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0005_usefulness_tool_excerpt"
down_revision = "0004_usefulness_sampling_design"
branch_labels = None
depends_on = None

TABLE = "usefulness_tool_excerpt"


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError(
            "memory's Alembic history is PostgreSQL-only; SQLite builds its schema with create_all"
        )
    op.create_table(
        TABLE,
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("project", sa.String(), nullable=True),
        sa.Column("sessionId", sa.String(), nullable=True),
        sa.Column("agentId", sa.String(), nullable=True),
        sa.Column("parentAgentId", sa.String(), nullable=True),
        sa.Column("correlationId", sa.String(), nullable=True),
        sa.Column("ts", sa.String(), nullable=False),
        sa.Column("tool", sa.String(), nullable=False),
        sa.Column("isError", sa.Boolean(), nullable=False),
        sa.Column("excerpt", sa.Text(), nullable=False),
        sa.Column("omittedChars", sa.Integer(), nullable=False),
        sa.Column("createdAt", sa.String(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_usefulness_tool_excerpt_userId_sessionId_agentId_ts",
        TABLE,
        ["userId", "sessionId", "agentId", "ts"],
    )
    op.create_index("ix_usefulness_tool_excerpt_createdAt", TABLE, ["createdAt"])
    op.create_index("ix_usefulness_tool_excerpt_userId_project", TABLE, ["userId", "project"])


def downgrade() -> None:
    op.drop_index("ix_usefulness_tool_excerpt_userId_project", table_name=TABLE)
    op.drop_index("ix_usefulness_tool_excerpt_createdAt", table_name=TABLE)
    op.drop_index("ix_usefulness_tool_excerpt_userId_sessionId_agentId_ts", table_name=TABLE)
    op.drop_table(TABLE)
