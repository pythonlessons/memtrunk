"""Recall side-leg bounds: the statement timeout of the lexical and concept legs, and the hub cap.

The hub-cap tests run on the real in-memory SQLite engine, because the cap is plain SQLAlchemy
Core with no PostgreSQL branch. The timeout tests and the PostgreSQL rendering use a session
double that reports the ``postgresql`` dialect, because the real test engine is SQLite.
"""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import asyncpg
import pytest
import sqlalchemy.exc
from sqlalchemy import event
from sqlalchemy.dialects import postgresql

from memtrunk_memory.repositories import session_memory as sm_repo
from memtrunk_memory.repositories.session_memory import (
    _apply_side_leg_statement_timeout,
    concept_search,
    insert_concepts,
    insert_memories,
    is_statement_timeout,
    lexical_search,
)
from memtrunk_memory.shared.platform.engine import get_memory_engine, get_memory_sessionmaker

_TS = "2026-07-11T00:00:00.000Z"
# One row answers the postings count and the expansion of the session double.
_CONCEPT_ROW = SimpleNamespace(concept="a", postings=1, memoryId=5, shared=1)


def _statement_timeout_exc() -> sqlalchemy.exc.DBAPIError:
    """The error that a cancelled statement raises through SQLAlchemy and asyncpg."""
    orig = Exception("canceling statement due to statement timeout")
    orig.__cause__ = asyncpg.exceptions.QueryCanceledError()
    return sqlalchemy.exc.DBAPIError("SELECT 1", {}, orig)


def _mem_row(index: int, user_id: str = "u1") -> dict[str, Any]:
    return {
        "sessionContentId": index,
        "userId": user_id,
        "sessionId": f"s{index}",
        "ts": _TS,
        "role": "user",
        "content": f"memory {index}",
        "embedding": None,
        "importance": None,
        "concepts": None,
        "enrichedAt": _TS,
    }


class _FakeResult:
    """A ``session.execute()`` or ``.scalars()`` result: iterable and ``.all()``."""

    def __init__(self, rows: list[Any] | None = None) -> None:
        self._rows = rows or []

    def __iter__(self):
        return iter(self._rows)

    def all(self) -> list[Any]:
        return list(self._rows)


class _LegSession:
    """An AsyncSession double for the PostgreSQL path of the side legs.

    It records every statement. Once the ``SET LOCAL`` guard has passed, ``raise_after_guc``
    is raised in place of a result, which simulates a leg that PostgreSQL cancelled."""

    def __init__(
        self,
        *,
        dialect: str = "postgresql",
        raise_after_guc: Exception | None = None,
        seeds: list[str] | None = None,
        rows: list[Any] | None = None,
        fail_guc: bool = False,
    ) -> None:
        self._dialect = SimpleNamespace(dialect=SimpleNamespace(name=dialect))
        self.statements: list[Any] = []
        self.params: list[dict[str, Any]] = []
        self.savepoints = 0
        self._raise_after_guc = raise_after_guc
        self._seeds = seeds
        self._rows = rows
        self._fail_guc = fail_guc

    def get_bind(self) -> SimpleNamespace:
        return self._dialect

    async def connection(self) -> None:
        return None

    def begin_nested(self):
        self.savepoints += 1
        return nullcontext()

    def _record(self, stmt: Any, params: Any) -> bool:
        self.statements.append(stmt)
        self.params.append(dict(params) if params is not None else {})
        return str(stmt).lstrip().startswith("SET LOCAL")

    async def execute(self, stmt: Any, params: Any = None) -> _FakeResult:
        if self._record(stmt, params):
            if self._fail_guc:
                raise RuntimeError("unrecognized configuration parameter")
            return _FakeResult()
        if self._raise_after_guc is not None:
            raise self._raise_after_guc
        return _FakeResult(self._rows)

    async def scalars(self, stmt: Any, params: Any = None) -> _FakeResult:
        self._record(stmt, params)
        return _FakeResult(self._seeds if self._seeds is not None else ["solver"])

    @property
    def sql(self) -> list[str]:
        return [str(stmt) for stmt in self.statements]


def _fake_sm(session: _LegSession):
    class _CM:
        async def __aenter__(self) -> _LegSession:
            return session

        async def __aexit__(self, *exc_info: object) -> bool:
            return False

    return lambda: _CM()


@pytest.fixture(autouse=True)
def _reset_leg_timeout_log(monkeypatch):
    # One log window for all time, so no window boundary falls between two calls of a test.
    monkeypatch.setattr(sm_repo, "_LEG_TIMEOUT_LOG_WINDOW_SECONDS", 10**12)
    sm_repo._last_leg_timeout_log_bucket.clear()
    yield
    sm_repo._last_leg_timeout_log_bucket.clear()


def test_is_statement_timeout_is_narrow() -> None:
    assert is_statement_timeout(_statement_timeout_exc())
    assert not is_statement_timeout(sqlalchemy.exc.DBAPIError("SELECT 1", {}, Exception("boom")))
    assert not is_statement_timeout(RuntimeError("boom"))


async def test_the_side_leg_timeout_is_a_set_local_in_a_savepoint() -> None:
    session = _LegSession()

    await _apply_side_leg_statement_timeout(session)  # type: ignore[arg-type]

    assert session.sql == [f"SET LOCAL statement_timeout = {sm_repo._RECALL_SIDE_LEG_TIMEOUT_MS}"]
    assert session.savepoints == 1


async def test_the_side_leg_timeout_does_nothing_on_sqlite() -> None:
    session = _LegSession(dialect="sqlite")

    await _apply_side_leg_statement_timeout(session)  # type: ignore[arg-type]

    assert session.statements == []


async def test_a_failed_side_leg_timeout_never_fails_the_leg() -> None:
    session = _LegSession(fail_guc=True, rows=[SimpleNamespace(id=7, rank=0.5)])

    results = await lexical_search(_fake_sm(session), user_id="u1", query="postgres storage")

    assert results == [(7, 0.5)]


async def test_lexical_leg_runs_under_the_side_leg_timeout_and_keeps_its_rows() -> None:
    session = _LegSession(rows=[SimpleNamespace(id=7, rank=0.5)])

    results = await lexical_search(_fake_sm(session), user_id="u1", query="postgres storage")

    assert results == [(7, 0.5)]
    assert session.sql[0].startswith("SET LOCAL statement_timeout")
    assert "websearch_to_tsquery" in session.sql[-1]


async def test_lexical_leg_timeout_returns_empty_and_logs_once_for_each_window(
    monkeypatch,
) -> None:
    logged: list[str] = []
    monkeypatch.setattr(sm_repo.logger, "info", logged.append)
    session = _LegSession(raise_after_guc=_statement_timeout_exc())

    first = await lexical_search(_fake_sm(session), user_id="u1", query="postgres storage")
    second = await lexical_search(_fake_sm(session), user_id="u1", query="postgres storage")

    assert first == second == []
    assert len(logged) == 1
    assert "lexical" in logged[0]


async def test_lexical_leg_still_raises_an_error_that_is_not_a_timeout() -> None:
    session = _LegSession(raise_after_guc=RuntimeError("syntax error"))

    with pytest.raises(RuntimeError, match="syntax error"):
        await lexical_search(_fake_sm(session), user_id="u1", query="postgres storage")


async def test_concept_leg_timeout_returns_empty_and_logs_once_for_each_window(
    monkeypatch,
) -> None:
    logged: list[str] = []
    monkeypatch.setattr(sm_repo.logger, "info", logged.append)
    session = _LegSession(raise_after_guc=_statement_timeout_exc())

    first = await concept_search(_fake_sm(session), user_id="u1", seed_memory_ids=[1])
    second = await concept_search(_fake_sm(session), user_id="u1", seed_memory_ids=[1])

    assert first == second == []
    assert len(logged) == 1
    assert "concept" in logged[0]


async def test_concept_leg_still_raises_an_error_that_is_not_a_timeout() -> None:
    session = _LegSession(raise_after_guc=RuntimeError("boom"))

    with pytest.raises(RuntimeError, match="boom"):
        await concept_search(_fake_sm(session), user_id="u1", seed_memory_ids=[1])


async def test_concept_leg_runs_under_the_side_leg_timeout() -> None:
    session = _LegSession(rows=[_CONCEPT_ROW])

    await concept_search(_fake_sm(session), user_id="u1", seed_memory_ids=[1])

    assert session.sql[0].startswith("SET LOCAL statement_timeout")


@pytest.mark.parametrize("owner", ["u1", ["u1", "u2"]])
async def test_capped_postings_statement_compiles_for_postgresql(owner) -> None:
    session = _LegSession(seeds=["a", "b", "c"], rows=[_CONCEPT_ROW])

    await concept_search(_fake_sm(session), user_id=owner, seed_memory_ids=[1])

    sql = str(session.statements[2].compile(dialect=postgresql.dialect()))
    assert sql.count("LIMIT") == 3
    assert sql.count("UNION ALL") == 2
    assert "count(*)" in sql
    assert "GROUP BY" not in sql


async def _seed(
    db_session, postings: dict[str, int], *, user_id: str = "u1", base: int = 0
) -> tuple[int, dict[str, list[int]]]:
    """One seed row that posts every concept, plus ``total - 1`` extra rows for each concept."""
    rows = [_mem_row(base + 1, user_id)]
    owners: list[str] = []
    for concept, total in postings.items():
        for _ in range(total - 1):
            rows.append(_mem_row(base + len(rows) + 1, user_id))
            owners.append(concept)
    ids = await insert_memories(db_session, rows)
    seed_id, extra_ids = ids[0], ids[1:]
    posters: dict[str, list[int]] = {concept: [] for concept in postings}
    concept_rows = [{"memoryId": seed_id, "concept": c, "userId": user_id} for c in postings]
    for memory_id, concept in zip(extra_ids, owners, strict=True):
        posters[concept].append(memory_id)
        concept_rows.append({"memoryId": memory_id, "concept": concept, "userId": user_id})
    await insert_concepts(db_session, concept_rows)
    await db_session.commit()
    return seed_id, posters


def _record_concept_statements() -> list[tuple[str, Any]]:
    captured: list[tuple[str, Any]] = []

    def _capture(_conn, _cursor, statement, parameters, _context, _executemany):
        if "memory_concept" in statement:
            captured.append((statement, parameters))

    event.listen(get_memory_engine().sync_engine, "before_cursor_execute", _capture)
    return captured


async def test_capped_count_marks_the_same_hubs_as_the_full_count(db_session, monkeypatch) -> None:
    monkeypatch.setattr(sm_repo, "_CONCEPT_HUB_MAX_POSTINGS", 3)
    counts = {"rare": 2, "at_limit": 3, "over_limit": 4, "big_hub": 9}
    seed_id, posters = await _seed(db_session, counts)

    results = await concept_search(
        get_memory_sessionmaker(), user_id="u1", seed_memory_ids=[seed_id]
    )

    expected = sorted(m for c, ids in posters.items() if counts[c] <= 3 for m in ids)
    assert sorted(mid for mid, _ in results) == expected
    assert {score for _, score in results} == {1.0}
    assert not set(posters["over_limit"]) & {mid for mid, _ in results}
    assert not set(posters["big_hub"]) & {mid for mid, _ in results}


async def test_all_hub_seed_set_keeps_the_three_rarest(db_session, monkeypatch) -> None:
    monkeypatch.setattr(sm_repo, "_CONCEPT_HUB_MAX_POSTINGS", 1)
    counts = {"c_busiest": 6, "c_third": 4, "c_rarest": 2, "c_busy": 5, "c_second": 3}
    seed_id, posters = await _seed(db_session, counts)

    results = await concept_search(
        get_memory_sessionmaker(), user_id="u1", seed_memory_ids=[seed_id]
    )

    expected = sorted(m for c in ("c_rarest", "c_second", "c_third") for m in posters[c])
    assert sorted(mid for mid, _ in results) == expected


async def test_capped_statement_limits_each_concept_scan(db_session, monkeypatch) -> None:
    monkeypatch.setattr(sm_repo, "_CONCEPT_HUB_MAX_POSTINGS", 3)
    counts = {"rare": 2, "at_limit": 3, "over_limit": 4}
    seed_id, _ = await _seed(db_session, counts)
    captured = _record_concept_statements()

    await concept_search(get_memory_sessionmaker(), user_id="u1", seed_memory_ids=[seed_id])

    postings_sql = [sql for sql, _ in captured if "UNION ALL" in sql]
    assert len(postings_sql) == 1
    assert postings_sql[0].count("LIMIT") == len(counts)
    assert postings_sql[0].count("UNION ALL") == len(counts) - 1
    assert not any("GROUP BY memory_concept.concept" in sql for sql, _ in captured)


async def test_uncapped_count_runs_only_when_every_seed_is_a_hub(db_session, monkeypatch) -> None:
    monkeypatch.setattr(sm_repo, "_CONCEPT_HUB_MAX_POSTINGS", 2)
    mixed_seed, _ = await _seed(db_session, {"rare": 2, "hub_a": 4, "hub_b": 5})
    hubs_seed, _ = await _seed(db_session, {"hub_x": 4, "hub_y": 5}, user_id="u2", base=100)
    captured = _record_concept_statements()

    await concept_search(get_memory_sessionmaker(), user_id="u1", seed_memory_ids=[mixed_seed])

    assert len(captured) == 3
    assert not any("GROUP BY memory_concept.concept" in sql for sql, _ in captured)
    captured.clear()

    await concept_search(get_memory_sessionmaker(), user_id="u2", seed_memory_ids=[hubs_seed])

    assert len(captured) == 4
    assert sum("GROUP BY memory_concept.concept" in sql for sql, _ in captured) == 1


async def test_postings_statement_binds_stay_within_the_id_chunk(db_session, monkeypatch) -> None:
    monkeypatch.setattr(sm_repo, "_ID_CHUNK", 10)
    counts = {f"concept_{n}": 2 for n in range(5)}
    seed_id, posters = await _seed(db_session, counts)
    captured = _record_concept_statements()

    results = await concept_search(
        get_memory_sessionmaker(), user_id="u1", seed_memory_ids=[seed_id]
    )

    postings = [(sql, params) for sql, params in captured if "count(*)" in sql]
    assert len(postings) == 3
    assert all(len(params) <= 10 for _, params in postings)
    assert sorted(mid for mid, _ in results) == sorted(m for ids in posters.values() for m in ids)


async def test_expansion_filters_the_concept_rows_by_owner(db_session) -> None:
    seed_id, _ = await _seed(db_session, {"shared": 2})
    captured = _record_concept_statements()

    await concept_search(get_memory_sessionmaker(), user_id="u1", seed_memory_ids=[seed_id])

    expansion = next(sql for sql, _ in captured if 'GROUP BY memory_concept."memoryId"' in sql)
    assert 'memory_concept."userId"' in expansion
