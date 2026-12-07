"""DB-free tests of revision 0012_dedup_sweep_read_indexes.

A fake ``op`` records the statements and the autocommit boundaries that the revision emits on
PostgreSQL, online and offline. The live proof (index states, no-op re-run, recovery from an
INVALID leftover, the round trip) is in test_migration_revisions_pg.py. The proof that each
predicate matches the query text that it serves is in test_memory_dedup_sweep_read_forms.py.
"""

from __future__ import annotations

import importlib.util
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

import pytest
from alembic.script import ScriptDirectory

from memtrunk_memory.shared.platform.migrations import make_memory_alembic_config

_REVISION = "0012_dedup_sweep_read_indexes"
_PARENT_REVISION = "0011_halfvec_parent_hnsw"
_MIGRATION = (
    Path(__file__).resolve().parent.parent
    / "memtrunk_memory"
    / "migrations"
    / "versions"
    / f"{_REVISION}.py"
)
_TIERS = "tier IN ('semantic','procedural')"
_LATEST = f'"isLatest" IS TRUE AND {_TIERS}'
_UNSWEPT = f'"isLatest" IS TRUE AND "dedupCheckedAt" IS NULL AND embedding IS NOT NULL AND {_TIERS}'
_EXPECTED = {
    "ix_session_memory_dedup_unswept": ('"userId", "embeddingModel", id', _UNSWEPT),
    "ix_session_memory_dedup_unswept_project": (
        '"userId", "embeddingModel", project, id',
        _UNSWEPT,
    ),
    "ix_session_memory_latest_derived": ('"userId", id', _LATEST),
    "ix_session_memory_latest_derived_project": ('"userId", project, id', _LATEST),
}
_NAMES = list(_EXPECTED)
_LOCK = "SET lock_timeout = '30s'"
_UNLOCK = "RESET lock_timeout"


def _load_migration() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_mig_0012_dedup_sweep_read_indexes", _MIGRATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _create(name: str) -> str:
    columns, predicate = _EXPECTED[name]
    return (
        f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {name} "
        f"ON session_memory ({columns}) WHERE {predicate}"
    )


def _drop(name: str) -> str:
    return f"DROP INDEX CONCURRENTLY IF EXISTS {name}"


class _Recorder:
    """Fake ``op`` and bind that record the order of events.

    ``invalid`` names the indexes that the state probe reports INVALID."""

    def __init__(
        self, *, dialect: str = "postgresql", invalid: tuple[str, ...] = (), offline: bool = False
    ) -> None:
        self.events: list[str] = []
        outer = self

        class _Result:
            def __init__(self, value) -> None:  # noqa: ANN001
                self._value = value

            def scalar(self):  # noqa: ANN202
                return self._value

        class _Bind:
            def __init__(self) -> None:
                self.dialect = type("Dialect", (), {"name": dialect})()

            def execute(self, statement, params) -> _Result:  # noqa: ANN001
                outer.events.append(f"probe {params['name']}")
                return _Result(False if params["name"] in invalid else None)

            def commit(self) -> None:
                outer.events.append("commit")

        class _Context:
            as_sql = offline

            @contextmanager
            def autocommit_block(self):  # noqa: ANN202
                outer.events.append("enter-autocommit")
                yield
                outer.events.append("exit-autocommit")

        self._bind, self._context = _Bind(), _Context()

    def get_bind(self):  # noqa: ANN201
        return self._bind

    def get_context(self):  # noqa: ANN201
        return self._context

    def execute(self, sql: str) -> None:
        self.events.append(sql)


def _run(direction: str, **kwargs) -> list[str]:  # noqa: ANN003
    module = _load_migration()
    recorder = _Recorder(**kwargs)
    module.__dict__["op"] = recorder
    getattr(module, direction)()
    return recorder.events


def test_revision_chain_has_one_head_and_follows_the_halfvec_revision() -> None:
    script_dir = ScriptDirectory.from_config(make_memory_alembic_config())
    script = script_dir.get_revision(_REVISION)
    assert script is not None
    assert script.down_revision == _PARENT_REVISION
    assert len(script_dir.get_heads()) == 1
    chain = [revision.revision for revision in script_dir.walk_revisions()]
    assert chain.index(_REVISION) < chain.index(_PARENT_REVISION)


def test_revision_id_fits_the_version_column() -> None:
    assert len(_REVISION) <= 32


def test_the_module_constants_are_the_source_of_the_four_indexes() -> None:
    module = _load_migration()
    assert {name: (columns, predicate) for name, columns, predicate in module.INDEXES} == _EXPECTED
    assert module.INDEX_NAMES == tuple(_NAMES)
    assert module.LATEST_PREDICATE == _LATEST and module.UNSWEPT_PREDICATE == _UNSWEPT


def test_expand_contract_ack_limits_the_drop_to_a_leftover_and_the_downgrade() -> None:
    ack = _load_migration().EXPAND_CONTRACT_ACK
    assert "INVALID leftover" in ack
    assert "downgrade" in ack


def test_upgrade_builds_the_four_indexes_concurrently_inside_one_autocommit_block() -> None:
    assert _run("upgrade") == [
        *(f"probe {name}" for name in _NAMES),
        "commit",
        "enter-autocommit",
        _LOCK,
        *(_create(name) for name in _NAMES),
        _UNLOCK,
        "exit-autocommit",
    ]


def test_every_predicate_spells_is_latest_with_is_true_and_never_equals_true() -> None:
    sql = " ".join(_run("upgrade"))
    assert sql.count('"isLatest" IS TRUE') == len(_NAMES)
    assert '"isLatest" =' not in sql
    assert "INCLUDE" not in sql


def test_the_revision_builds_no_hnsw_index() -> None:
    assert not any("hnsw" in event.lower() for event in _run("upgrade") + _run("downgrade"))


def test_upgrade_drops_an_invalid_leftover_before_it_builds_that_index() -> None:
    name = "ix_session_memory_latest_derived"
    events = _run("upgrade", invalid=(name,))
    assert events.count(_drop(name)) == 1
    assert events.index(_drop(name)) + 1 == events.index(_create(name))
    assert sum("DROP" in event for event in events) == 1


def test_upgrade_keeps_valid_existing_indexes() -> None:
    assert not any("DROP" in event for event in _run("upgrade"))


def test_downgrade_drops_only_the_four_indexes_inside_one_autocommit_block() -> None:
    assert _run("downgrade") == [
        "commit",
        "enter-autocommit",
        _LOCK,
        *(_drop(name) for name in _NAMES),
        _UNLOCK,
        "exit-autocommit",
    ]


@pytest.mark.parametrize("direction", ["upgrade", "downgrade"])
def test_the_revision_refuses_another_dialect_like_its_siblings(direction: str) -> None:
    module = _load_migration()
    recorder = _Recorder(dialect="sqlite")
    module.__dict__["op"] = recorder
    with pytest.raises(RuntimeError, match="PostgreSQL-only"):
        getattr(module, direction)()
    assert recorder.events == []


def test_offline_upgrade_renders_the_transaction_boundaries_without_probing() -> None:
    assert _run("upgrade", offline=True) == [
        "COMMIT",
        _LOCK,
        *(_create(name) for name in _NAMES),
        _UNLOCK,
        "BEGIN",
    ]


def test_offline_downgrade_renders_the_transaction_boundaries_without_probing() -> None:
    assert _run("downgrade", offline=True) == [
        "COMMIT",
        _LOCK,
        *(_drop(name) for name in _NAMES),
        _UNLOCK,
        "BEGIN",
    ]
