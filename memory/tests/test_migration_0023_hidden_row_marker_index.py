"""Tests of revision 0023_hidden_row_marker_index and of the reads that its index serves.

A fake ``op`` records the statements and the autocommit boundaries that the revision emits on
PostgreSQL, online and offline. The live proof (index state, plans, round trip) is in
test_migration_revisions_pg.py and test_hidden_row_counts_pg.py. The guard tests pin the predicate
of the partial index to the marker that the hidden-row reads send.
"""

from __future__ import annotations

import importlib.util
import re
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from alembic.script import ScriptDirectory
from sqlalchemy import event
from sqlalchemy.dialects import postgresql

from memtrunk_memory import hooks_cli
from memtrunk_memory.repositories import session_memory, stats
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.platform.migrations import make_memory_alembic_config

_REVISION = "0023_hidden_row_marker_index"
_PARENT_REVISION = "0022_subagent_turn_fact_run"
_MIGRATION = (
    Path(__file__).resolve().parent.parent
    / "memtrunk_memory"
    / "migrations"
    / "versions"
    / f"{_REVISION}.py"
)
_NAME = "ix_session_memory_userId_subagent_hidden"
_CREATE = (
    f'CREATE INDEX CONCURRENTLY IF NOT EXISTS "{_NAME}" ON session_memory ("userId") '
    'WHERE "isLatest" IS FALSE AND "originClass" = \'agent\' AND "sessionKind" = \'subagent\' '
    'AND "supersededBy" IS NULL'
)
_DROP = f'DROP INDEX CONCURRENTLY IF EXISTS "{_NAME}"'
_SETTINGS = ["SET lock_timeout = '30s'", "SET max_parallel_maintenance_workers = 0"]
_RESETS = ["RESET max_parallel_maintenance_workers", "RESET lock_timeout"]


def _load_migration() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_mig_0023_hidden_row_marker_index", _MIGRATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Recorder:
    """Fake ``op`` and bind that record the order of events.

    ``invalid`` names the indexes that the state probe reports INVALID."""

    def __init__(
        self,
        *,
        dialect: str = "postgresql",
        invalid: tuple[str, ...] = (),
        offline: bool = False,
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
                return _Result(False if params["name"].strip('"') in invalid else None)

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


def test_revision_chain_has_one_head_and_follows_the_run_ledger_revision() -> None:
    _assert_sole_head_chain(_REVISION, _PARENT_REVISION)


def test_revision_id_fits_the_version_column() -> None:
    assert len(_REVISION) <= 32


def test_the_module_constant_is_the_source_of_the_index() -> None:
    assert [name for name, *_ in _load_migration().INDEXES] == [_NAME]


def test_expand_contract_ack_limits_the_drop_to_a_leftover_and_the_downgrade() -> None:
    ack = _load_migration().EXPAND_CONTRACT_ACK
    assert "INVALID leftover" in ack
    assert "downgrade" in ack


def test_upgrade_builds_the_index_concurrently_inside_one_autocommit_block() -> None:
    assert _run("upgrade") == [
        f'probe "{_NAME}"',
        "commit",
        "enter-autocommit",
        *_SETTINGS,
        _CREATE,
        *_RESETS,
        "exit-autocommit",
    ]


def test_the_index_is_a_plain_btree_with_no_hnsw_and_no_included_columns() -> None:
    sql = " ".join(_run("upgrade") + _run("downgrade"))
    assert "hnsw" not in sql.lower()
    assert "INCLUDE" not in sql and "USING" not in sql


def test_upgrade_drops_only_an_invalid_leftover_before_it_builds() -> None:
    events = _run("upgrade", invalid=(_NAME,))
    assert [event for event in events if "DROP" in event] == [_DROP]
    assert events.index(_DROP) < events.index(_CREATE)


def test_upgrade_keeps_a_valid_existing_index() -> None:
    assert not any("DROP" in event for event in _run("upgrade"))


def test_downgrade_drops_only_the_index_inside_one_autocommit_block() -> None:
    assert _run("downgrade") == [
        "commit",
        "enter-autocommit",
        *_SETTINGS,
        _DROP,
        *_RESETS,
        "exit-autocommit",
    ]


def test_the_settings_reset_when_the_build_fails() -> None:
    module = _load_migration()
    recorder = _Recorder()
    module.__dict__["op"] = recorder

    def failing(sql: str) -> None:
        recorder.events.append(sql)
        if sql == _CREATE:
            raise RuntimeError("build failed")

    recorder.execute = failing  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="build failed"):
        module.upgrade()
    assert recorder.events[-2:] == _RESETS


@pytest.mark.parametrize("direction", ["upgrade", "downgrade"])
def test_the_revision_refuses_another_dialect_like_its_siblings(direction: str) -> None:
    module = _load_migration()
    recorder = _Recorder(dialect="sqlite")
    module.__dict__["op"] = recorder
    with pytest.raises(RuntimeError, match="PostgreSQL-only"):
        getattr(module, direction)()
    assert recorder.events == []


def test_offline_upgrade_renders_the_transaction_boundaries_without_probing() -> None:
    assert _run("upgrade", offline=True) == ["COMMIT", *_SETTINGS, _CREATE, *_RESETS, "BEGIN"]


def test_offline_downgrade_renders_the_transaction_boundaries_without_probing() -> None:
    assert _run("downgrade", offline=True) == ["COMMIT", *_SETTINGS, _DROP, *_RESETS, "BEGIN"]


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text.replace("session_memory.", "")).upper()


def _predicate_terms() -> list[str]:
    ((_, _, _, predicate),) = _load_migration().INDEXES
    assert predicate is not None
    return [_squash(term) for term in re.split(r"\s+AND\s+", predicate)]


def test_the_marker_clause_implies_every_term_of_the_index_predicate() -> None:
    sql = _squash(
        str(session_memory.subagent_hidden_clause("u1").compile(dialect=postgresql.dialect()))
    )
    assert all(term in sql for term in _predicate_terms())


async def _statements_of(read: Any, db_engine: Any) -> list[str]:
    seen: list[Any] = []
    engine = db_engine.sync_engine

    def _on(_conn, clauseelement, _multiparams, _params, _execution_options) -> None:  # noqa: ANN001
        seen.append(clauseelement)

    event.listen(engine, "before_execute", _on)
    try:
        await read()
    finally:
        event.remove(engine, "before_execute", _on)
    return [_squash(str(item.compile(dialect=postgresql.dialect()))) for item in seen]


@pytest.mark.parametrize(
    "read",
    [
        lambda: stats.tier_counts(get_memory_sessionmaker(), user_id="u1"),
        lambda: stats.knowledge_type_counts(get_memory_sessionmaker(), user_id="u1"),
        lambda: stats.project_counts(get_memory_sessionmaker(), user_id="u1"),
        lambda: stats.embedding_counts(get_memory_sessionmaker(), user_id="u1"),
        lambda: hooks_cli.store_rows("u1"),
    ],
    ids=["tier", "knowledge-type", "project", "embedding", "hook-status"],
)
async def test_every_count_sends_its_hidden_read_with_the_predicate_of_the_index(
    db_engine, read
) -> None:
    sql = " ".join(await _statements_of(read, db_engine))
    assert all(term in sql for term in _predicate_terms())


@pytest.mark.parametrize(
    ("read", "waiting_reads"),
    [
        (lambda: stats.tier_counts(get_memory_sessionmaker(), user_id="u1"), 0),
        (lambda: stats.knowledge_type_counts(get_memory_sessionmaker(), user_id="u1"), 0),
        (lambda: stats.project_counts(get_memory_sessionmaker(), user_id="u1"), 1),
    ],
    ids=["tier", "knowledge-type", "project"],
)
async def test_the_total_read_of_a_count_carries_no_marker_term(
    db_engine, read, waiting_reads: int
) -> None:
    """The first statement is the original read, so its covering index still serves it. The project
    count then reads once if a turn with no project waits."""
    statements = [sql for sql in await _statements_of(read, db_engine) if "SAVEPOINT" not in sql]
    first, _hidden, _restated, *waiting = statements
    assert len(waiting) == waiting_reads
    assert "ORIGINCLASS" not in first and "SESSIONKIND" not in first
