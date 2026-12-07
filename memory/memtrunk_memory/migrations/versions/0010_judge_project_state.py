"""The per-project usefulness-judge state on memory's principal-project mirror.

``memory_principal_project`` gains the four judge columns the gateway's ``user_project_memory`` now
carries: ``judgeAdminValue`` (the master admin's per-project layer, 'on' | 'off' | NULL),
``judgeEnabled`` / ``judgeDisabled`` (the user's own per-project tri-state) and ``judgeGrantedAt``
(the ISO instant an admin 'on' was granted, the forward-only cutoff). The booleans are NOT NULL with
a false server default and the other two are nullable, so a mirror row written by a service that
predates the columns reads as "no judge state" and nothing is backfilled. Pairs with a matching
gateway revision. Explicit DDL, never derived from the ORM models. PostgreSQL only, like the
baseline.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0010_judge_project_state"
down_revision = "0009_judgement_columns_nullable"
branch_labels = None
depends_on = None

TABLE = "memory_principal_project"


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError(
            "memory's Alembic history is PostgreSQL-only; SQLite builds its schema with create_all"
        )
    op.add_column(TABLE, sa.Column("judgeAdminValue", sa.Text(), nullable=True))
    op.add_column(
        TABLE, sa.Column("judgeEnabled", sa.Boolean(), nullable=False, server_default=sa.false())
    )
    op.add_column(
        TABLE, sa.Column("judgeDisabled", sa.Boolean(), nullable=False, server_default=sa.false())
    )
    op.add_column(TABLE, sa.Column("judgeGrantedAt", sa.String(), nullable=True))


def downgrade() -> None:
    for column in ("judgeGrantedAt", "judgeDisabled", "judgeEnabled", "judgeAdminValue"):
        op.drop_column(TABLE, column)
