"""The subagent turn-facts run ledger: one counts-only row for each run and mode.

Creates ``subagent_turn_fact_run``. One row is one subagent run that the subagent turn-facts
stage processed, once for each mode. The row holds counts, a model name, a prompt hash and a
cost, and never any text, project or session. It is also the done marker of the stage. A run
that has a row for its ``(reportId, mode)`` is not processed again, and the unique constraint
enforces that rule. ``reportId`` is the id of the run's ``agent_reported`` row in
``session_memory``. The table has no foreign key, so a row outlives the memories it names.
Purely additive, so the previous application revision never touches it. Explicit DDL, never
derived from the ORM models. PostgreSQL only, like the baseline.

Revision ID: 0022_subagent_turn_fact_run
Revises: 0021_drop_mention_entityid_index
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0022_subagent_turn_fact_run"
down_revision = "0021_drop_mention_entityid_index"
branch_labels = None
depends_on = None

TABLE = "subagent_turn_fact_run"
UNIQUE = "uq_subagent_turn_fact_run_reportId_mode"
INDEX = "ix_subagent_turn_fact_run_userId_createdAt"


def _count(name: str) -> sa.Column:
    return sa.Column(name, sa.Integer(), server_default="0", nullable=False)


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError(
            "memory's Alembic history is PostgreSQL-only; SQLite builds its schema with create_all"
        )
    op.create_table(
        TABLE,
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("reportId", sa.Integer(), nullable=False),
        sa.Column("mode", sa.String(), nullable=False),
        sa.Column("arm", sa.String(), nullable=False),
        sa.Column("model", sa.String(), nullable=True),
        sa.Column("promptHash", sa.String(), nullable=True),
        _count("inputChars"),
        _count("windows"),
        _count("truncatedWindows"),
        sa.Column("status", sa.String(), nullable=False),
        _count("items"),
        _count("rejects"),
        _count("folded"),
        _count("newRows"),
        _count("wouldSupersede"),
        sa.Column("costUsd", sa.Float(), server_default="0", nullable=False),
        sa.Column("createdAt", sa.String(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("reportId", "mode", name=UNIQUE),
    )
    op.create_index(INDEX, TABLE, ["userId", "createdAt"])


def downgrade() -> None:
    op.drop_index(INDEX, table_name=TABLE)
    op.drop_table(TABLE)
