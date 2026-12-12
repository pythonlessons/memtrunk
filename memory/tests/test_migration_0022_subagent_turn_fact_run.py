"""DB-free tests of revision 0022_subagent_turn_fact_run.

A fake ``op`` records the calls that the revision makes. The live proof (the table on a real
server, the constraints, the index, the round trip) is in test_migration_revisions_pg.py.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import sqlalchemy as sa
from alembic.script import ScriptDirectory

from memtrunk_memory.shared.models import SubagentTurnFactRun
from memtrunk_memory.shared.platform.migrations import make_memory_alembic_config

_REVISION = "0022_subagent_turn_fact_run"
_PARENT_REVISION = "0021_drop_mention_entityid_index"
_MIGRATION = (
    Path(__file__).resolve().parent.parent
    / "memtrunk_memory"
    / "migrations"
    / "versions"
    / f"{_REVISION}.py"
)


def _load_migration() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_mig_0022_subagent_turn_fact_run", _MIGRATION)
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


def test_revision_chain_has_one_head_and_follows_the_mention_index_revision() -> None:
    _assert_sole_head_chain(_REVISION, _PARENT_REVISION)


def test_revision_id_fits_the_version_column() -> None:
    assert len(_REVISION) <= 32


def test_upgrade_creates_the_table_then_its_index() -> None:
    calls = _run("upgrade")
    assert [name for name, _args, _kwargs in calls] == ["create_table", "create_index"]
    assert [args[0] for name, args, _kwargs in calls if name == "create_index"] == [
        index.name for index in SubagentTurnFactRun.__table__.indexes
    ]


def test_the_migration_table_matches_the_model_columns_defaults_and_nullability() -> None:
    table, model = _built_table(), SubagentTurnFactRun.__table__
    assert table.name == model.name
    assert set(table.c.keys()) == set(model.c.keys())
    for column in table.c:
        assert column.nullable == model.c[column.name].nullable, column.name
        assert type(column.type) is type(model.c[column.name].type), column.name
        assert column.primary_key == model.c[column.name].primary_key, column.name
        built_default, model_default = column.server_default, model.c[column.name].server_default
        assert (built_default is None) == (model_default is None), column.name
        if built_default is not None and model_default is not None:
            assert str(built_default.arg) == str(model_default.arg), column.name


def test_the_unique_key_matches_the_model_by_name_and_columns() -> None:
    def unique(table: sa.Table) -> dict[str | None, list[str]]:
        return {
            constraint.name: [column.name for column in constraint.columns]
            for constraint in table.constraints
            if isinstance(constraint, sa.UniqueConstraint)
        }

    assert unique(_built_table()) == unique(SubagentTurnFactRun.__table__)
    assert unique(_built_table()) == {
        "uq_subagent_turn_fact_run_reportId_mode": ["reportId", "mode"]
    }


def test_the_table_has_no_foreign_key_and_no_text_column() -> None:
    table = _built_table()
    assert not table.foreign_key_constraints
    assert not [column.name for column in table.c if isinstance(column.type, sa.Text)]


def test_downgrade_drops_the_index_then_the_table() -> None:
    calls = _run("downgrade")
    assert [name for name, _args, _kwargs in calls] == ["drop_index", "drop_table"]
    assert calls[-1][1] == ("subagent_turn_fact_run",)


def test_upgrade_refuses_a_database_other_than_postgresql() -> None:
    with pytest.raises(RuntimeError, match="PostgreSQL-only"):
        _run("upgrade", dialect="sqlite")
