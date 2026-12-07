"""Replaying memory's Alembic history leaves every column as nullable as the models declare it.

``alembic check`` finds this drift only on a live PostgreSQL, and the SQLite suite builds its schema
from the models, so a NOT NULL column in the migrations that the models call nullable passes every
SQLite test and then rejects the first INSERT that omits it on the real database. This replays each
revision's ``upgrade()`` against a recording ``op`` that builds real ``Table`` objects, with no
database, and diffs the nullability that history leaves against ``MemoryBase.metadata``.
"""

from __future__ import annotations

import importlib.util
import re
from types import SimpleNamespace

import pytest
import sqlalchemy as sa

from memtrunk_memory.shared.models import MemoryBase
from memtrunk_memory.shared.platform.migrations import make_memory_alembic_config

from alembic.script import ScriptDirectory

_RAW_NULLABILITY_DDL = re.compile(r"\b(SET|DROP)\s+NOT\s+NULL\b", re.IGNORECASE)


class _ReplayOp:
    """The slice of ``alembic.op`` the revisions use, applied to a scratch ``MetaData``.

    An operation outside this slice raises ``AttributeError``, so a revision that uses a new one
    forces whoever adds it to say what it does to nullability here.
    """

    def __init__(self) -> None:
        self.metadata = sa.MetaData()

    def get_bind(self) -> SimpleNamespace:
        return SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))

    def get_context(self) -> SimpleNamespace:
        return SimpleNamespace(as_sql=True)

    def execute(self, statement: object) -> None:
        assert not _RAW_NULLABILITY_DDL.search(str(statement)), (
            "change nullability with op.alter_column(..., nullable=...); raw SQL is invisible to "
            "the replay"
        )

    def create_table(self, name: str, *items: object, **_kw: object) -> None:
        sa.Table(name, self.metadata, *items)  # type: ignore[arg-type]

    def drop_table(self, name: str, **_kw: object) -> None:
        self.metadata.remove(self.metadata.tables[name])

    def add_column(self, table: str, column: sa.Column, **_kw: object) -> None:
        self.metadata.tables[table].append_column(column)

    def drop_column(self, table: str, column: str, **_kw: object) -> None:
        self.metadata.tables[table]._columns.remove(self.metadata.tables[table].c[column])

    def alter_column(
        self, table: str, column: str, *, nullable: bool | None = None, **_kw: object
    ) -> None:
        if nullable is not None:
            self.metadata.tables[table].c[column].nullable = nullable

    def create_index(self, *_a: object, **_kw: object) -> None: ...

    def drop_index(self, *_a: object, **_kw: object) -> None: ...

    def create_check_constraint(self, *_a: object, **_kw: object) -> None: ...

    def drop_constraint(self, *_a: object, **_kw: object) -> None: ...


def replay_history(through: str | None = None) -> sa.MetaData:
    """The schema after each revision's ``upgrade()``, oldest first, stopping after *through*."""
    scripts = ScriptDirectory.from_config(make_memory_alembic_config())
    replay = _ReplayOp()
    for script in reversed(list(scripts.walk_revisions())):
        spec = importlib.util.spec_from_file_location(f"replay_{script.revision}", script.path)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.op = replay
        module.upgrade()
        if script.revision == through:
            break
    return replay.metadata


def nullability_drift(
    history: sa.MetaData, models: sa.MetaData
) -> list[tuple[str, str, bool, bool]]:
    """``(table, column, nullable in the history, nullable in the models)`` for every mismatch."""
    return sorted(
        (
            table.name,
            column.name,
            history.tables[table.name].c[column.name].nullable,
            column.nullable,
        )
        for table in models.tables.values()
        if table.name in history.tables
        for column in table.c
        if column.name in history.tables[table.name].c
        and history.tables[table.name].c[column.name].nullable != column.nullable
    )


def test_the_history_leaves_every_column_as_nullable_as_the_models_declare_it() -> None:
    assert nullability_drift(replay_history(), MemoryBase.metadata) == []


def test_the_replay_covers_every_model_table() -> None:
    assert set(replay_history().tables) == set(MemoryBase.metadata.tables)


def test_a_model_column_flipped_against_the_history_is_reported() -> None:
    models = sa.MetaData()
    for table in MemoryBase.metadata.tables.values():
        table.to_metadata(models)
    flipped = models.tables["memory_usefulness_judgement"].c["requestChars"]
    flipped.nullable = not flipped.nullable
    assert nullability_drift(replay_history(), models) == [
        ("memory_usefulness_judgement", "requestChars", True, False)
    ]


def test_raw_sql_that_changes_nullability_is_refused_by_the_replay() -> None:
    with pytest.raises(AssertionError, match="op.alter_column"):
        _ReplayOp().execute('ALTER TABLE t ALTER COLUMN "c" DROP NOT NULL')
