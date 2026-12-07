"""The raw admin memory layers on memory's identity mirror.

``memory_principal.memoryGrants`` and ``memory_principal.memorySelf`` carry the gateway user's
per-user admin layer and the user's own explicit choices; ``memory_principal_org.memoryDefaults``
carries the org's admin layer. Memory resolves its own verdicts from the raw JSON with a twin of
the gateway's evaluator, so the gateway never precomputes a verdict that an org default change would
have to re-push to every member. Each column is JSON NOT NULL with an empty-object default, so a row
written by a service that predates the columns reads as "no admin opinion" and nothing is
backfilled. Pairs with a matching gateway revision. Explicit DDL, never derived from the ORM
models. PostgreSQL only, like the baseline.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0008_admin_memory_layers"
down_revision = "0007_memory_injection_query"
branch_labels = None
depends_on = None

_COLUMNS = (
    ("memory_principal", "memoryGrants"),
    ("memory_principal", "memorySelf"),
    ("memory_principal_org", "memoryDefaults"),
)


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError(
            "memory's Alembic history is PostgreSQL-only; SQLite builds its schema with create_all"
        )
    for table, column in _COLUMNS:
        op.add_column(
            table,
            sa.Column(column, sa.JSON(), server_default=sa.text("'{}'"), nullable=False),
        )


def downgrade() -> None:
    for table, column in reversed(_COLUMNS):
        op.drop_column(table, column)
