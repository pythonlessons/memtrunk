"""DB-free tests of revision 0018_usefulness_extended_fields.

A fake ``op`` records the calls that the revision makes. The live proof (the columns on a real
server, the CHECKs accepting and rejecting, ``convalidated``, the round trip) is in
test_migration_revisions_pg.py.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import sqlalchemy as sa
from alembic.script import ScriptDirectory

from memtrunk_memory.shared.models import MemoryUsefulnessJudgement, MemoryUsefulnessLabel
from memtrunk_memory.shared.platform.migrations import make_memory_alembic_config

_REVISION = "0018_usefulness_extended_fields"
_PARENT_REVISION = "0017_unconsumed_digest_index"
_MIGRATION = (
    Path(__file__).resolve().parent.parent
    / "memtrunk_memory"
    / "migrations"
    / "versions"
    / f"{_REVISION}.py"
)

_LABEL = "memory_usefulness_label"
_JUDGEMENT = "memory_usefulness_judgement"
_COLUMN_TYPES = {
    (_LABEL, "value"): sa.String,
    (_LABEL, "alreadyKnown"): sa.String,
    (_LABEL, "usefulShare"): sa.String,
    (_LABEL, "possiblyOutdated"): sa.String,
    (_LABEL, "hasDuplicate"): sa.Boolean,
    (_LABEL, "duplicateOfMemoryId"): sa.Integer,
    (_JUDGEMENT, "blockEffect"): sa.String,
}
_CHECKS = {
    "ck_memory_usefulness_label_value": (
        _LABEL,
        "value",
        ("critical", "helpful", "marginal", "none"),
    ),
    "ck_memory_usefulness_label_alreadyKnown": (
        _LABEL,
        "alreadyKnown",
        ("yes", "no", "unknown"),
    ),
    "ck_memory_usefulness_label_usefulShare": (
        _LABEL,
        "usefulShare",
        ("all", "most", "some", "little", "none"),
    ),
    "ck_memory_usefulness_label_possiblyOutdated": (
        _LABEL,
        "possiblyOutdated",
        ("yes", "no", "unknown"),
    ),
    "ck_memory_usefulness_judgement_blockEffect": (
        _JUDGEMENT,
        "blockEffect",
        ("helped", "no_effect", "drift", "unknown"),
    ),
}


def _condition(column: str, values: tuple[str, ...]) -> str:
    quoted = ", ".join(f"'{value}'" for value in values)
    return f'"{column}" IS NULL OR "{column}" IN ({quoted})'


def _load_migration() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "_mig_0018_usefulness_extended_fields", _MIGRATION
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Connection:
    def __init__(self, events: list[tuple[str, Any]]) -> None:
        self._events = events

    def commit(self) -> None:
        self._events.append(("commit", None))


class _Recorder:
    def __init__(self, dialect: str = "postgresql", *, as_sql: bool = False) -> None:
        self.events: list[tuple[str, Any]] = []
        self._as_sql = as_sql
        self._bind = type(
            "Bind",
            (_Connection,),
            {"dialect": type("Dialect", (), {"name": dialect})()},
        )(self.events)

    def get_bind(self) -> Any:
        return self._bind

    def get_context(self) -> Any:
        return type("Context", (), {"as_sql": self._as_sql})()

    def execute(self, sql: str) -> None:
        self.events.append(("execute", sql))

    def add_column(self, table: str, column: sa.Column, **kwargs: Any) -> None:
        self.events.append(("add_column", (table, column, kwargs)))

    def drop_column(self, table: str, column: str, **kwargs: Any) -> None:
        self.events.append(("drop_column", (table, column, kwargs)))

    def create_check_constraint(self, name: str, table: str, condition: str, **kwargs: Any) -> None:
        self.events.append(("create_check", (name, table, condition, kwargs)))

    def drop_constraint(self, name: str, table: str, **kwargs: Any) -> None:
        self.events.append(("drop_constraint", (name, table, kwargs)))


def _run(direction: str, dialect: str = "postgresql", *, as_sql: bool = False) -> list:
    module = _load_migration()
    recorder = _Recorder(dialect, as_sql=as_sql)
    module.__dict__["op"] = recorder
    getattr(module, direction)()
    return recorder.events


def _kinds(events: list[tuple[str, Any]], kind: str) -> list[Any]:
    return [payload for name, payload in events if name == kind]


def _assert_sole_head_chain(revision: str, parent: str) -> None:
    script_dir = ScriptDirectory.from_config(make_memory_alembic_config())
    script = script_dir.get_revision(revision)
    assert script is not None
    assert script.down_revision == parent
    assert len(script_dir.get_heads()) == 1
    chain = [item.revision for item in script_dir.walk_revisions()]
    assert chain.index(revision) < chain.index(parent)


def test_revision_chain_has_one_head_and_follows_the_unconsumed_digest_revision() -> None:
    _assert_sole_head_chain(_REVISION, _PARENT_REVISION)


def test_revision_id_fits_the_version_column() -> None:
    assert len(_REVISION) <= 32


def test_expand_contract_ack_names_the_reason_the_previous_revision_keeps_working() -> None:
    ack = _load_migration().EXPAND_CONTRACT_ACK
    assert "NULL" in ack
    assert "previous application revision" in ack
    assert "downgrade" in ack


def test_upgrade_adds_seven_nullable_columns_without_a_default() -> None:
    added = _kinds(_run("upgrade"), "add_column")
    assert {(table, column.name): type(column.type) for table, column, _ in added} == _COLUMN_TYPES
    assert len(added) == 7
    assert all(column.nullable is True and column.server_default is None for _, column, _ in added)
    assert all(kwargs == {"if_not_exists": True} for _, _, kwargs in added)


def test_upgrade_adds_the_five_checks_not_valid_with_closed_value_sets_that_allow_null() -> None:
    created = _kinds(_run("upgrade"), "create_check")
    assert {name: (table, condition) for name, table, condition, _ in created} == {
        name: (table, _condition(column, values))
        for name, (table, column, values) in _CHECKS.items()
    }
    assert len(created) == 5
    assert all(kwargs == {"postgresql_not_valid": True} for *_, kwargs in created)


def test_upgrade_replaces_a_leftover_of_each_check_before_it_adds_the_check() -> None:
    events = _run("upgrade")
    for name, (table, _column, _values) in _CHECKS.items():
        drop = ("drop_constraint", (name, table, {"type_": "check", "if_exists": True}))
        create = next(e for e in events if e[0] == "create_check" and e[1][0] == name)
        assert events.index(drop) + 1 == events.index(create)


def test_upgrade_commits_before_it_validates_and_validates_each_check_once() -> None:
    events = _run("upgrade")
    commit = events.index(("commit", None))
    validates = [
        (index, payload)
        for index, (name, payload) in enumerate(events)
        if name == "execute" and "VALIDATE CONSTRAINT" in payload
    ]
    assert [index for index, _ in validates] == list(range(commit + 1, commit + 6))
    assert sorted(payload for _, payload in validates) == sorted(
        f'ALTER TABLE {table} VALIDATE CONSTRAINT "{name}"' for name, (table, *_) in _CHECKS.items()
    )
    assert max(i for i, e in enumerate(events) if e[0] in {"add_column", "create_check"}) < commit


def test_the_ddl_before_the_commit_runs_under_a_local_lock_timeout_that_is_reset() -> None:
    events = _run("upgrade")
    commit = events.index(("commit", None))
    assert events[0] == ("execute", "SET LOCAL lock_timeout = '3s'")
    assert events[commit - 1] == ("execute", "RESET lock_timeout")


def test_rendering_sql_issues_commit_and_begin_text_instead_of_a_connection_commit() -> None:
    events = _run("upgrade", as_sql=True)
    assert ("commit", None) not in events
    sql = [payload for name, payload in events if name == "execute"]
    assert sql.index("COMMIT") < next(i for i, s in enumerate(sql) if "VALIDATE" in s)
    assert sql[-1] == "BEGIN"


def test_downgrade_drops_the_five_checks_and_then_the_seven_columns() -> None:
    events = _run("downgrade")
    dropped_checks = [i for i, e in enumerate(events) if e[0] == "drop_constraint"]
    dropped_columns = [i for i, e in enumerate(events) if e[0] == "drop_column"]
    assert len(dropped_checks) == 5 and len(dropped_columns) == 7
    assert max(dropped_checks) < min(dropped_columns)
    assert {payload[0] for payload in _kinds(events, "drop_constraint")} == set(_CHECKS)
    assert {(table, column) for table, column, _ in _kinds(events, "drop_column")} == set(
        _COLUMN_TYPES
    )


def test_downgrade_runs_between_a_local_lock_timeout_and_its_reset() -> None:
    events = _run("downgrade")
    assert events[0] == ("execute", "SET LOCAL lock_timeout = '3s'")
    assert events[-1] == ("execute", "RESET lock_timeout")


def test_upgrade_refuses_a_database_other_than_postgresql() -> None:
    with pytest.raises(RuntimeError, match="PostgreSQL-only"):
        _run("upgrade", dialect="sqlite")


@pytest.mark.parametrize(("table", "column"), sorted(_COLUMN_TYPES))
def test_each_column_matches_the_model(table: str, column: str) -> None:
    model = {_LABEL: MemoryUsefulnessLabel, _JUDGEMENT: MemoryUsefulnessJudgement}[table]
    declared = model.__table__.c[column]
    assert isinstance(declared.type, _COLUMN_TYPES[(table, column)])
    assert declared.nullable is True
    assert declared.default is None and declared.server_default is None


@pytest.mark.parametrize("name", sorted(_CHECKS))
def test_each_check_in_the_model_has_the_name_and_the_condition_of_the_revision(name: str) -> None:
    table, column, values = _CHECKS[name]
    model = {_LABEL: MemoryUsefulnessLabel, _JUDGEMENT: MemoryUsefulnessJudgement}[table]
    checks = {
        constraint.name: str(constraint.sqltext)
        for constraint in model.__table__.constraints
        if isinstance(constraint, sa.CheckConstraint)
    }
    assert checks[name] == _condition(column, values)


def test_the_duplicate_pointer_has_no_check_and_no_foreign_key() -> None:
    column = MemoryUsefulnessLabel.__table__.c["duplicateOfMemoryId"]
    assert not column.foreign_keys
    assert not any(
        "duplicateOfMemoryId" in str(constraint.sqltext)
        for constraint in MemoryUsefulnessLabel.__table__.constraints
        if isinstance(constraint, sa.CheckConstraint)
    )
