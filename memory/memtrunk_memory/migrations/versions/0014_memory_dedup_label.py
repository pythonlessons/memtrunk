"""The dedup label table: one row per (claim, candidate) pair of one adjudicated claim.

Creates ``memory_dedup_label``. Core never writes it. An add-on stores rows through the
``dedup_labels`` hook, and the user purge deletes them. Every column except the nullable
``claimText`` is an id, a hash, a count or an enum. The table has no foreign key, so a row
outlives the memories it names. Purely additive, so the previous application revision never
touches it. Explicit DDL, never derived from the ORM models. PostgreSQL only, like the baseline.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0014_memory_dedup_label"
down_revision = "0013_inblock_dedup"
branch_labels = None
depends_on = None

TABLE = "memory_dedup_label"
INDEXES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ix_memory_dedup_label_userId_createdAt", ("userId", "createdAt")),
    ("ix_memory_dedup_label_userId_project", ("userId", "project")),
    ("ix_memory_dedup_label_userId_sessionId", ("userId", "sessionId")),
    ("ix_memory_dedup_label_existingMemoryId", ("existingMemoryId",)),
    ("ix_memory_dedup_label_createdAt", ("createdAt",)),
)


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
        sa.Column("runId", sa.String(), nullable=False),
        sa.Column("createdAt", sa.String(), nullable=False),
        sa.Column("sourcePath", sa.String(), nullable=False),
        sa.Column("dryRun", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column("incomingMemoryId", sa.Integer(), nullable=True),
        sa.Column("claimHash", sa.String(), nullable=False),
        sa.Column("claimChars", sa.Integer(), nullable=False),
        sa.Column("claimTier", sa.String(), nullable=True),
        sa.Column("claimKnowledgeType", sa.String(), nullable=True),
        sa.Column("claimText", sa.Text(), nullable=True),
        sa.Column("existingMemoryId", sa.Integer(), nullable=False),
        sa.Column("existingTier", sa.String(), nullable=True),
        sa.Column("existingKnowledgeType", sa.String(), nullable=True),
        sa.Column("existingProject", sa.String(), nullable=True),
        sa.Column("existingChars", sa.Integer(), nullable=True),
        sa.Column("cosine", sa.Float(), nullable=True),
        sa.Column("candidateRank", sa.Integer(), nullable=False),
        sa.Column("candidateCount", sa.Integer(), nullable=False),
        sa.Column("named", sa.Boolean(), nullable=False),
        sa.Column("rawNamed", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column("rawDecision", sa.String(), nullable=True),
        sa.Column("decision", sa.String(), nullable=False),
        sa.Column("gate", sa.String(), nullable=True),
        sa.Column("outcome", sa.String(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=True),
        sa.Column("barUsed", sa.Float(), nullable=True),
        sa.Column("applied", sa.String(), nullable=False),
        sa.Column("judgeModel", sa.String(), nullable=False),
        sa.Column("promptHash", sa.String(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "userId",
            "sourcePath",
            "claimHash",
            "existingMemoryId",
            "judgeModel",
            "promptHash",
            "dryRun",
            name="uq_memory_dedup_label_pair",
        ),
        sa.CheckConstraint(
            "\"sourcePath\" IN ('ingest-facts', 'ingest-procedures', 'retro-sweep')",
            name="ck_memory_dedup_label_sourcePath",
        ),
        sa.CheckConstraint(
            "applied IN ('folded', 'superseded', 'stored', 'reported', 'wouldMerge')",
            name="ck_memory_dedup_label_applied",
        ),
    )
    for name, columns in INDEXES:
        op.create_index(name, TABLE, list(columns))


def downgrade() -> None:
    for name, _columns in reversed(INDEXES):
        op.drop_index(name, table_name=TABLE)
    op.drop_table(TABLE)
