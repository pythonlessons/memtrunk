"""The extended usefulness judge's per-item and per-event fields.

``memory_usefulness_label`` gains ``value``, ``alreadyKnown``, ``usefulShare``,
``possiblyOutdated``, ``hasDuplicate`` and ``duplicateOfMemoryId``. ``memory_usefulness_judgement``
gains ``blockEffect``. All seven columns are nullable with no default and no backfill, so a row
that the extended judge did not write reads NULL. ``duplicateOfMemoryId`` has no CHECK and no
foreign key, like every other memory id column of these tables. Explicit DDL, never derived from
the ORM models. PostgreSQL only, like the baseline.

Five CHECKs close the value sets of the text columns, and each allows NULL. The revision stays in
one transaction up to the CHECKs and sets ``lock_timeout`` for it with ``SET LOCAL``. A wait of 3 s
fails the run, the transaction rolls back and the revision stays unstamped. The CHECKs are added
``NOT VALID``, which holds the ACCESS EXCLUSIVE lock only for the catalog change. That transaction is
then committed and ``VALIDATE CONSTRAINT`` scans the existing rows on its own under SHARE UPDATE
EXCLUSIVE, which lets reads and writes through. The scan time on the live label table is not
measured. A run that dies after the commit leaves the columns and the NOT VALID CHECKs in place with
the revision unstamped, and the next run keeps the columns and replaces the CHECKs.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0018_usefulness_extended_fields"
down_revision = "0017_unconsumed_digest_index"
branch_labels = None
depends_on = None

EXPAND_CONTRACT_ACK = (
    "upgrade() adds seven nullable columns with no default and five CHECKs that each allow NULL. "
    "The previous application revision never writes the columns, so every row it writes holds "
    "NULL in them and satisfies every CHECK. It names the columns of both tables explicitly, so "
    "the extra columns change no statement of that revision. The CHECKs are added NOT VALID and "
    "validated in a separate transaction. The downgrade drops the five CHECKs and then the seven "
    "columns, and it discards the values that only the new revision's judge writes."
)

LABEL = "memory_usefulness_label"
JUDGEMENT = "memory_usefulness_judgement"
LOCK_TIMEOUT = "3s"

COLUMNS: tuple[tuple[str, str, sa.types.TypeEngine], ...] = (
    (LABEL, "value", sa.String()),
    (LABEL, "alreadyKnown", sa.String()),
    (LABEL, "usefulShare", sa.String()),
    (LABEL, "possiblyOutdated", sa.String()),
    (LABEL, "hasDuplicate", sa.Boolean()),
    (LABEL, "duplicateOfMemoryId", sa.Integer()),
    (JUDGEMENT, "blockEffect", sa.String()),
)

CHECKS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    (
        "ck_memory_usefulness_label_value",
        LABEL,
        "value",
        ("critical", "helpful", "marginal", "none"),
    ),
    ("ck_memory_usefulness_label_alreadyKnown", LABEL, "alreadyKnown", ("yes", "no", "unknown")),
    (
        "ck_memory_usefulness_label_usefulShare",
        LABEL,
        "usefulShare",
        ("all", "most", "some", "little", "none"),
    ),
    (
        "ck_memory_usefulness_label_possiblyOutdated",
        LABEL,
        "possiblyOutdated",
        ("yes", "no", "unknown"),
    ),
    (
        "ck_memory_usefulness_judgement_blockEffect",
        JUDGEMENT,
        "blockEffect",
        ("helped", "no_effect", "drift", "unknown"),
    ),
)


def _condition(column: str, values: tuple[str, ...]) -> str:
    quoted = ", ".join(f"'{value}'" for value in values)
    return f'"{column}" IS NULL OR "{column}" IN ({quoted})'


def _require_postgresql() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError(
            "memory's Alembic history is PostgreSQL-only; SQLite builds its schema with create_all"
        )


def _commit() -> None:
    # memory's env.py opens the connection's transaction before Alembic does, so the context has
    # none of its own and autocommit_block() cannot split it; commit directly. Without this the
    # ACCESS EXCLUSIVE lock of the ALTERs would still be held through the validation scans.
    if op.get_context().as_sql:
        op.execute("COMMIT")
    else:
        op.get_bind().commit()


def upgrade() -> None:
    _require_postgresql()
    op.execute(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'")
    for table, name, type_ in COLUMNS:
        op.add_column(table, sa.Column(name, type_, nullable=True), if_not_exists=True)
    for name, table, column, values in CHECKS:
        # This drop removes only a leftover NOT VALID check of a stopped run of this revision.
        op.drop_constraint(name, table, type_="check", if_exists=True)  # expand-contract-ok: rerun
        op.create_check_constraint(
            name, table, _condition(column, values), postgresql_not_valid=True
        )
    op.execute("RESET lock_timeout")
    _commit()
    for name, table, _column, _values in CHECKS:
        op.execute(f'ALTER TABLE {table} VALIDATE CONSTRAINT "{name}"')
    if op.get_context().as_sql:
        op.execute("BEGIN")


def downgrade() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'")
    for name, table, _column, _values in CHECKS:
        op.drop_constraint(name, table, type_="check")
    for table, name, _type in COLUMNS:
        op.drop_column(table, name)
    op.execute("RESET lock_timeout")
