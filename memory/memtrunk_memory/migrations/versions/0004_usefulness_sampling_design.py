"""The usefulness judge's recorded sampling design and pool-eligibility flag.

``memory_usefulness_judgement.samplingDesign`` carries the effective extra-pool design in force
when the item set was planned; ``memory_usefulness_label.poolEligible`` records judge-time
membership of the unrendered pool's eligible set. Both are nullable with no backfill: NULL means
a row written before the design was recorded. Explicit DDL, never derived from the ORM models.
PostgreSQL only, like the baseline.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0004_usefulness_sampling_design"
down_revision = "0003_instance_fallback"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError(
            "memory's Alembic history is PostgreSQL-only; SQLite builds its schema with create_all"
        )
    op.add_column(
        "memory_usefulness_judgement",
        sa.Column("samplingDesign", sa.JSON(none_as_null=True), nullable=True),
    )
    op.add_column("memory_usefulness_label", sa.Column("poolEligible", sa.Boolean(), nullable=True))


def downgrade() -> None:
    op.drop_column("memory_usefulness_label", "poolEligible")
    op.drop_column("memory_usefulness_judgement", "samplingDesign")
