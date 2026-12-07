"""Tests of revision 0017_unconsumed_digest_index and of the read that it serves.

A fake ``op`` records the statements and the autocommit boundaries that the revision emits on
PostgreSQL, online and offline. The live proof (the index state, the plan of the read, the round
trip) is in test_migration_revisions_pg.py. The guard test pins the predicate of the index to the
statement of ``get_unconsumed_digests``. The behaviour tests use SQLite.
"""

from __future__ import annotations

import importlib.util
import re
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

import pytest
from alembic.script import ScriptDirectory
from sqlalchemy import event
from sqlalchemy.dialects import postgresql

from memtrunk_memory.repositories import session_memory
from memtrunk_memory.shared.models import SessionMemory
from memtrunk_memory.shared.platform.engine import get_memory_engine, get_memory_sessionmaker
from memtrunk_memory.shared.platform.migrations import make_memory_alembic_config

_REVISION = "0017_unconsumed_digest_index"
_PARENT_REVISION = "0016_injection_subagent_recall"
_MIGRATION = (
    Path(__file__).resolve().parent.parent
    / "memtrunk_memory"
    / "migrations"
    / "versions"
    / f"{_REVISION}.py"
)
_NAME = "ix_session_memory_unconsumed_digest"
_COLUMNS = "ts, id"
_PREDICATE = "tier = 'episodic' AND role = 'summary' AND \"consolidatedAt\" IS NULL"
_CREATE = (
    f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {_NAME} ON session_memory ({_COLUMNS}) "
    f"WHERE {_PREDICATE}"
)
_DROP = f"DROP INDEX CONCURRENTLY IF EXISTS {_NAME}"
_LOCK = "SET lock_timeout = '30s'"
_UNLOCK = "RESET lock_timeout"


def _load_migration() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_mig_0017_unconsumed_digest_index", _MIGRATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Recorder:
    """Fake ``op`` and bind that record the order of events.

    ``invalid`` tells the state probe to report the index INVALID."""

    def __init__(
        self, *, dialect: str = "postgresql", invalid: bool = False, offline: bool = False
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
                return _Result(False if invalid else None)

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


def _assert_sole_head_chain(revision: str, parent: str) -> None:
    script_dir = ScriptDirectory.from_config(make_memory_alembic_config())
    script = script_dir.get_revision(revision)
    assert script is not None
    assert script.down_revision == parent
    assert len(script_dir.get_heads()) == 1
    chain = [item.revision for item in script_dir.walk_revisions()]
    assert chain.index(revision) < chain.index(parent)


def test_revision_chain_has_one_head_and_follows_the_subagent_recall_revision() -> None:
    _assert_sole_head_chain(_REVISION, _PARENT_REVISION)


def test_revision_id_fits_the_version_column() -> None:
    assert len(_REVISION) <= 32


def test_the_module_constants_are_the_source_of_the_index() -> None:
    module = _load_migration()
    assert (module.INDEX_NAME, module.COLUMNS, module.PREDICATE) == (_NAME, _COLUMNS, _PREDICATE)


def test_expand_contract_ack_limits_the_drop_to_a_leftover_and_the_downgrade() -> None:
    ack = _load_migration().EXPAND_CONTRACT_ACK
    assert "INVALID leftover" in ack
    assert "downgrade" in ack


def test_upgrade_builds_the_index_concurrently_inside_one_autocommit_block() -> None:
    assert _run("upgrade") == [
        f"probe {_NAME}",
        "commit",
        "enter-autocommit",
        _LOCK,
        _CREATE,
        _UNLOCK,
        "exit-autocommit",
    ]


def test_the_index_is_a_partial_btree_with_no_hnsw_and_no_included_columns() -> None:
    sql = " ".join(_run("upgrade") + _run("downgrade"))
    assert "hnsw" not in sql.lower()
    assert "INCLUDE" not in sql and "USING" not in sql


def test_upgrade_drops_an_invalid_leftover_before_it_builds_the_index() -> None:
    events = _run("upgrade", invalid=True)
    assert events.count(_DROP) == 1
    assert events.index(_DROP) + 1 == events.index(_CREATE)
    assert sum("DROP" in event for event in events) == 1


def test_upgrade_keeps_a_valid_existing_index() -> None:
    assert not any("DROP" in event for event in _run("upgrade"))


def test_downgrade_drops_only_the_index_inside_one_autocommit_block() -> None:
    assert _run("downgrade") == [
        "commit",
        "enter-autocommit",
        _LOCK,
        _DROP,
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
    assert _run("upgrade", offline=True) == ["COMMIT", _LOCK, _CREATE, _UNLOCK, "BEGIN"]


def test_offline_downgrade_renders_the_transaction_boundaries_without_probing() -> None:
    assert _run("downgrade", offline=True) == ["COMMIT", _LOCK, _DROP, _UNLOCK, "BEGIN"]


@contextmanager
def _captured_statements():  # noqa: ANN202
    seen: list = []

    def _on(_conn, clauseelement, _multiparams, _params, _execution_options) -> None:
        seen.append(clauseelement)

    engine = get_memory_engine().sync_engine
    event.listen(engine, "before_execute", _on)
    try:
        yield seen
    finally:
        event.remove(engine, "before_execute", _on)


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text.replace("session_memory.", "")).upper()


def _digest(
    *, ts: str, tier: str = "episodic", role: str = "summary", consolidated: str | None = None
) -> SessionMemory:
    return SessionMemory(
        userId="u1",
        sessionId="s1",
        project="p1",
        ts=ts,
        role=role,
        content=f"digest {ts}",
        enrichedAt=ts,
        tier=tier,
        consolidatedAt=consolidated,
    )


async def test_the_read_renders_every_conjunct_of_the_index_predicate_and_its_key_order(
    db_engine,
) -> None:
    """The planner matches a partial index only when the statement text implies the predicate.
    A bound parameter hides the tier and the role under a generic plan, so each conjunct must
    appear as a literal. Only the LIMIT stays a bound parameter."""
    with _captured_statements() as statements:
        await session_memory.get_unconsumed_digests(get_memory_sessionmaker())

    assert len(statements) == 1
    compiled = statements[0].compile(dialect=postgresql.dialect())
    sql = _squash(str(compiled))
    for conjunct in _PREDICATE.split(" AND "):
        assert _squash(conjunct) in sql, conjunct
    assert "ORDERBYTSASC,IDASC" in sql
    assert compiled.params == {"param_1": 32}
    assert "AGENTID" not in sql, "the read must run on a database that sits at revision 0017"


async def test_the_read_returns_the_oldest_unconsumed_episodic_digests_in_order(db_engine) -> None:
    sm = get_memory_sessionmaker()
    async with sm() as session:
        session.add_all(
            [
                _digest(ts="2026-01-03T00:00:00Z"),
                _digest(ts="2026-01-01T00:00:00Z"),
                _digest(ts="2026-01-02T00:00:00Z", consolidated="2026-01-09T00:00:00Z"),
                _digest(ts="2026-01-02T12:00:00Z", tier="semantic"),
                _digest(ts="2026-01-02T13:00:00Z", role="user"),
                _digest(ts="2026-01-04T00:00:00Z"),
            ]
        )
        await session.commit()

    got = await session_memory.get_unconsumed_digests(sm, limit=2)

    assert [row["ts"] for row in got] == ["2026-01-01T00:00:00Z", "2026-01-03T00:00:00Z"]
    assert got[0].keys() == {"id", "userId", "ts", "content", "project"}
    assert (got[0]["userId"], got[0]["project"], got[0]["content"]) == (
        "u1",
        "p1",
        "digest 2026-01-01T00:00:00Z",
    )
