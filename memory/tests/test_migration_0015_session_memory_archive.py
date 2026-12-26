"""DB-free tests of revision 0015_session_memory_archive.

A fake ``op`` records the calls that the revision makes. The live proof (the table on a real
server, the constraint, the indexes, the round trip) is in test_migration_revisions_pg.py.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import sqlalchemy as sa
from alembic.script import ScriptDirectory

from memtrunk_memory.shared.models import SessionMemoryArchive
from memtrunk_memory.shared.platform.migrations import make_memory_alembic_config

_REVISION = "0015_session_memory_archive"
_PARENT_REVISION = "0014_memory_dedup_label"
_MIGRATION = (
    Path(__file__).resolve().parent.parent
    / "memtrunk_memory"
    / "migrations"
    / "versions"
    / f"{_REVISION}.py"
)


def _load_migration() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_mig_0015_session_memory_archive", _MIGRATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Recorder:
    def __init__(self, dialect: str = "postgresql") -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self._bind = type("Bind", (), {"dialect": type("Dialect", (), {"name": dialect})()})()

    def get_bind(self) -> Any:
        return self._bind

    def __getattr__(self, name: str) -> Any:
        def record(*args: Any, **kwargs: Any) -> None:
            self.calls.append((name, args, kwargs))

        return record


def _run(direction: str, dialect: str = "postgresql") -> list[tuple[str, tuple[Any, ...], dict]]:
    module = _load_migration()
    recorder = _Recorder(dialect)
    module.__dict__["op"] = recorder
    getattr(module, direction)()
    return recorder.calls


def _assert_sole_head_chain(revision: str, parent: str) -> None:
    script_dir = ScriptDirectory.from_config(make_memory_alembic_config())
    script = script_dir.get_revision(revision)
    assert script is not None
    assert script.down_revision == parent
    assert len(script_dir.get_heads()) == 1
    chain = [item.revision for item in script_dir.walk_revisions()]
    assert chain.index(revision) < chain.index(parent)


def _built_table() -> sa.Table:
    """The table that the upgrade declares, built on a throwaway metadata."""
    ((name, args, _kwargs), *_rest) = _run("upgrade")
    assert name == "create_table"
    return sa.Table(args[0], sa.MetaData(), *args[1:])


def test_revision_chain_has_one_head_and_follows_the_dedup_label_revision() -> None:
    _assert_sole_head_chain(_REVISION, _PARENT_REVISION)


def test_revision_id_fits_the_version_column() -> None:
    assert len(_REVISION) <= 32


def test_upgrade_creates_the_table_its_four_indexes_then_the_external_storage() -> None:
    calls = _run("upgrade")
    assert [name for name, _args, _kwargs in calls] == (
        ["create_table"] + ["create_index"] * 4 + ["execute"]
    )
    assert sorted(args[0] for name, args, _kwargs in calls if name == "create_index") == sorted(
        index.name for index in SessionMemoryArchive.__table__.indexes
    )
    assert "SET STORAGE EXTERNAL" in calls[-1][1][0]


def test_the_migration_table_matches_the_model_columns_and_nullability() -> None:
    table, model = _built_table(), SessionMemoryArchive.__table__
    assert table.name == model.name
    # 0027_placed_project adds its column later.
    assert set(table.c.keys()) == set(model.c.keys()) - {"placedProject"}
    for column in table.c:
        assert column.nullable == model.c[column.name].nullable, column.name
        assert type(column.type) is type(model.c[column.name].type), column.name
        assert column.primary_key == model.c[column.name].primary_key, column.name


def test_the_content_columns_are_nullable_together_and_no_other_content_column_exists() -> None:
    table = _built_table()
    content = {"contentZ", "codec", "rawBytes"}
    assert {column.name for column in table.c if column.nullable} >= content
    assert not {"content", "text", "contentRaw"} & set(table.c.keys())


def test_the_migration_check_matches_the_model_by_name_and_text() -> None:
    def describe(table: sa.Table) -> dict[str | None, str]:
        return {
            constraint.name: str(constraint.sqltext)
            for constraint in table.constraints
            if isinstance(constraint, sa.CheckConstraint)
        }

    built = describe(_built_table())
    assert built == describe(SessionMemoryArchive.__table__)
    assert set(built) == {"ck_session_memory_archive_content_all_or_none"}


def test_the_table_has_no_foreign_key() -> None:
    assert not _built_table().foreign_key_constraints


def test_downgrade_drops_the_indexes_then_the_table() -> None:
    calls = _run("downgrade")
    assert [name for name, _args, _kwargs in calls] == ["drop_index"] * 4 + ["drop_table"]
    assert calls[-1][1] == ("session_memory_archive",)


def test_upgrade_refuses_a_database_other_than_postgresql() -> None:
    with pytest.raises(RuntimeError, match="PostgreSQL-only"):
        _run("upgrade", dialect="sqlite")
