"""The recall query text one injection event actually used.

``memory_injection_query`` holds the scrubbed, tail-capped query behind an injection event: user
content, kept apart from the content-free ``memory_injection_event``, owner-scoped, and erased with
the owner's session content. Purely additive, so the previous application revision never touches
it. The table is memory's own: it exists only in memory's database and the gateway-to-memory data
migration never copies it. No foreign keys (schema-wide convention): ``eventId`` is
``memory_injection_event.id``. Explicit DDL, never derived from the ORM models. PostgreSQL only,
like the baseline.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0007_memory_injection_query"
down_revision = "0006_label_tool_results_only"
branch_labels = None
depends_on = None

TABLE = "memory_injection_query"
INDEXES = {
    "ix_memory_injection_query_eventId": ["eventId"],
    "ix_memory_injection_query_userId_createdAt": ["userId", "createdAt"],
    "ix_memory_injection_query_sessionId": ["sessionId"],
    "ix_memory_injection_query_project": ["project"],
    "ix_memory_injection_query_correlationId": ["correlationId"],
    "ix_memory_injection_query_createdAt": ["createdAt"],
}


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError(
            "memory's Alembic history is PostgreSQL-only; SQLite builds its schema with create_all"
        )
    op.create_table(
        TABLE,
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("eventId", sa.Integer(), nullable=False),
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("sessionId", sa.String(), nullable=True),
        sa.Column("project", sa.String(), nullable=True),
        sa.Column("correlationId", sa.String(), nullable=True),
        sa.Column("createdAt", sa.String(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("chars", sa.Integer(), nullable=False),
        sa.Column("rawChars", sa.Integer(), nullable=False),
        sa.Column("capChars", sa.Integer(), nullable=False),
        sa.Column("truncated", sa.Boolean(), nullable=False),
        sa.Column("sha256", sa.String(), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("path", sa.String(), nullable=False),
        sa.Column("questionType", sa.String(), nullable=True),
        sa.Column("multiHop", sa.Boolean(), nullable=False),
        sa.Column("timeWindow", sa.Boolean(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    for name, columns in INDEXES.items():
        op.create_index(name, TABLE, columns)


def downgrade() -> None:
    for name in reversed(INDEXES):
        op.drop_index(name, table_name=TABLE)
    op.drop_table(TABLE)
