"""The archive table: one inactive copy of each memory that the retention sweep removed.

Creates ``session_memory_archive``. Core writes it only inside the retention batch, in the same
transaction that deletes the live rows, and only when the retention action is ``retain-inactive``.
The text is stored zstd-compressed, and only for an owner whose session-content consent held at
archive time. For any other owner the three content columns are all NULL, which a check
constraint enforces. The table has no foreign key, so a row outlives the capture turn it names.
Purely additive, so the previous application revision never touches it. Explicit DDL, never
derived from the ORM models. PostgreSQL only, like the baseline.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0015_session_memory_archive"
down_revision = "0014_memory_dedup_label"
branch_labels = None
depends_on = None

TABLE = "session_memory_archive"
CONTENT_CHECK = "ck_session_memory_archive_content_all_or_none"
INDEXES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ix_session_memory_archive_userId_ts", ("userId", "ts")),
    ("ix_session_memory_archive_userId_project", ("userId", "project")),
    ("ix_session_memory_archive_archivedAt", ("archivedAt",)),
    ("ix_session_memory_archive_sessionContentId", ("sessionContentId",)),
)


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError(
            "memory's Alembic history is PostgreSQL-only; SQLite builds its schema with create_all"
        )
    op.create_table(
        TABLE,
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("memoryId", sa.Integer(), nullable=False),
        sa.Column("sessionContentId", sa.Integer(), nullable=True),
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("sessionId", sa.String(), nullable=True),
        sa.Column("project", sa.String(), nullable=True),
        sa.Column("ts", sa.String(), nullable=False),
        sa.Column("role", sa.String(), nullable=False),
        sa.Column("tier", sa.String(), nullable=False),
        sa.Column("contentZ", sa.LargeBinary(), nullable=True),
        sa.Column("codec", sa.String(length=16), nullable=True),
        sa.Column("rawBytes", sa.Integer(), nullable=True),
        sa.Column("importance", sa.Float(), nullable=True),
        sa.Column("originClass", sa.String(), nullable=True),
        sa.Column("sessionKind", sa.String(), nullable=True),
        sa.Column("accessCount", sa.Integer(), server_default="0", nullable=False),
        sa.Column("lastAccessedAt", sa.String(), nullable=True),
        sa.Column("archivedAt", sa.String(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.CheckConstraint(
            '("contentZ" IS NULL) = (codec IS NULL) AND ("contentZ" IS NULL) = ("rawBytes" IS NULL)',
            name=CONTENT_CHECK,
        ),
    )
    for name, columns in INDEXES:
        op.create_index(name, TABLE, list(columns))
    op.execute(f'ALTER TABLE {TABLE} ALTER COLUMN "contentZ" SET STORAGE EXTERNAL')


def downgrade() -> None:
    for name, _columns in reversed(INDEXES):
        op.drop_index(name, table_name=TABLE)
    op.drop_table(TABLE)
