"""Widen the usefulness label ``coverageReason`` CHECK with ``tool_results_only``.

``memory_usefulness_label.coverageReason`` gains the value the judge writes when its only
evidence for a case is captured tool output. Explicit DDL, never derived from the ORM models.
PostgreSQL only, like the baseline. The CHECK is dropped and re-added ``NOT VALID`` in one
transaction, which holds the ACCESS EXCLUSIVE lock only for the catalog change and already
enforces the CHECK on every new write; that transaction is then committed and ``VALIDATE
CONSTRAINT`` scans the existing rows on its own under SHARE UPDATE EXCLUSIVE, which lets reads and
writes through. The scan's duration on the live label table is not measured. A validation that
fails leaves the NOT VALID constraint in place with the revision unstamped, and a rerun replaces it.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0006_label_tool_results_only"
down_revision = "0005_usefulness_tool_excerpt"
branch_labels = None
depends_on = None

EXPAND_CONTRACT_ACK = (
    "upgrade() swaps ck_memory_usefulness_label_coverageReason for a NOT VALID one widened to a "
    "strict superset of the old value set, then validates it in a separate transaction, so every "
    "row the previous application revision writes still satisfies it and that revision never "
    "writes the new tool_results_only value; only the new revision's judge does. The downgrade "
    "restores the old CHECK the same way and refuses while any tool_results_only row exists, "
    "rather than rewriting measured evidence."
)

LABEL = "memory_usefulness_label"
CHECK = "ck_memory_usefulness_label_coverageReason"
OLD_VALUES = (
    "none",
    "missing_task_context",
    "missing_assistant_evidence",
    "tool_names_only",
    "empty_item",
    "truncated_context",
    "ambiguous_evidence",
)
NEW_VALUE = "tool_results_only"


def _condition(values: tuple[str, ...]) -> str:
    quoted = ", ".join(f"'{value}'" for value in values)
    return f'"coverageReason" IS NULL OR "coverageReason" IN ({quoted})'


def _replace_check(values: tuple[str, ...]) -> None:
    op.drop_constraint(CHECK, LABEL, type_="check")
    op.create_check_constraint(CHECK, LABEL, _condition(values), postgresql_not_valid=True)
    # memory's env.py opens the connection's transaction before Alembic does, so the context has
    # none of its own and autocommit_block() cannot split it; commit directly. Without this the
    # ACCESS EXCLUSIVE lock above would still be held through the validation scan.
    rendering_sql = op.get_context().as_sql
    if rendering_sql:
        op.execute("COMMIT")
    else:
        op.get_bind().commit()
    op.execute(f'ALTER TABLE {LABEL} VALIDATE CONSTRAINT "{CHECK}"')
    if rendering_sql:
        op.execute("BEGIN")


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError(
            "memory's Alembic history is PostgreSQL-only; SQLite builds its schema with create_all"
        )
    _replace_check((*OLD_VALUES, NEW_VALUE))


def downgrade() -> None:
    remaining = (
        op.get_bind()
        .execute(
            sa.text(f'SELECT COUNT(*) FROM {LABEL} WHERE "coverageReason" = :value'),
            {"value": NEW_VALUE},
        )
        .scalar_one()
    )
    if remaining:
        raise RuntimeError(
            f"{remaining} {LABEL} row(s) carry coverageReason={NEW_VALUE!r}; the old CHECK "
            "rejects it and remapping would falsify measured evidence. Delete or re-judge "
            "those rows deliberately, then downgrade again."
        )
    _replace_check(OLD_VALUES)
