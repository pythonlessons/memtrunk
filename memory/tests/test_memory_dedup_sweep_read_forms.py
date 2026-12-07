"""The cheaper read forms of the retro dedup sweep's report reads.

The seed read, the unswept count and the debris census must stay under the memory pool's
statement budget on a cold production cache. The forms under test: a project compared with `=`
and the tier names rendered as literals, so the partial indexes of revision
0012_dedup_sweep_read_indexes apply. The census reads keyset pages, and a call that carries an
``afterId`` skips the census. The count walks keyset row pages. Result rows and count meanings
must stay what they were. The tests use SQLite, and the SQL shape tests compile the captured
statements for PostgreSQL.
"""

# ruff: noqa: F811 -- the imported autouse fixture is requested by name

from __future__ import annotations

import asyncio
import importlib.util
import re
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from sqlalchemy import event, select, update
from sqlalchemy.dialects import postgresql

from memtrunk_memory.admin import dedup as dedup_admin
from memtrunk_memory.admin.dedup import _AUDIT_KEYS
from memtrunk_memory.admin.envelope import AdminCall
from memtrunk_memory.admin.wire import DedupSweepBody
from memtrunk_memory.clients.embedder_client import current_embedder_model
from memtrunk_memory.ingestion import dedup_sweep
from memtrunk_memory.ingestion.fact_quality import claim_reject_reason
from memtrunk_memory.repositories import session_memory
from memtrunk_memory.shared.models import SessionMemory
from memtrunk_memory.shared.platform.engine import get_memory_engine, get_memory_sessionmaker
from tests.dedup_sweep_support import (  # noqa: F401 (the fixture is autouse)
    DEBRIS,
    DEPLOY_DEVELOP,
    DEPLOY_MAIN,
    LATER_TS,
    MARIA,
    PRIYA,
    REGION_FRANKFURT,
    USER,
    fake_providers,
    rows,
    script,
    seed,
    settings,
    statement_timeout_exc,
    sweep,
    verdict_per_pair,
)
from tests.test_memory_dedup_sweep_report_reads import _ADMIN, _warnings

_TIERS = ("semantic", "procedural")
_LIST_FRAGMENTS = (
    "- bumped the version and pushed the branch",
    "- restarted the worker after the deploy",
)
_PROJECT = "proj-a"
_MIGRATION = (
    Path(__file__).resolve().parent.parent
    / "memtrunk_memory"
    / "migrations"
    / "versions"
    / "0012_dedup_sweep_read_indexes.py"
)


def _load_migration() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_mig_0012_read_forms", _MIGRATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def _captured_statements() -> Iterator[list[Any]]:
    seen: list[Any] = []

    def _on(_conn, clauseelement, _multiparams, _params, _execution_options) -> None:
        seen.append(clauseelement)

    engine = get_memory_engine().sync_engine
    event.listen(engine, "before_execute", _on)
    try:
        yield seen
    finally:
        event.remove(engine, "before_execute", _on)


def _postgres_sql(statement: Any) -> str:
    compiled = statement.compile(
        dialect=postgresql.dialect(), compile_kwargs={"render_postcompile": True}
    )
    return str(compiled)


def _seed_corpus() -> None:
    asyncio.run(seed([DEBRIS, MARIA, DEPLOY_MAIN, _LIST_FRAGMENTS[1]]))
    asyncio.run(
        seed([_LIST_FRAGMENTS[0], PRIYA, DEPLOY_DEVELOP, REGION_FRANKFURT], project=_PROJECT)
    )


async def _retire_row(memory_id: int) -> None:
    async with get_memory_sessionmaker()() as session:
        await session.execute(
            update(SessionMemory).where(SessionMemory.id == memory_id).values(isLatest=False)
        )
        await session.commit()


async def _stamp_rows(memory_ids: list[int]) -> None:
    async with get_memory_sessionmaker()() as session:
        await session.execute(
            update(SessionMemory)
            .where(SessionMemory.id.in_(memory_ids))
            .values(dedupCheckedAt="2026-01-01T00:00:00Z")
        )
        await session.commit()


def _in_scope(row: SessionMemory, project: str | None) -> bool:
    return project is None or row.project == project


async def _plant_debris_at_position(project: str | None, position: int) -> int:
    """Make the latest derived row at `position` (0-based, by id) of the scope a debris row."""
    async with get_memory_sessionmaker()() as session:
        statement = (
            select(SessionMemory.id)
            .where(
                SessionMemory.userId == USER,
                SessionMemory.isLatest.is_(True),
                SessionMemory.tier.in_(_TIERS),
            )
            .order_by(SessionMemory.id)
        )
        if project is not None:
            statement = statement.where(SessionMemory.project == project)
        memory_id = (await session.execute(statement)).scalars().all()[position]
        await session.execute(
            update(SessionMemory).where(SessionMemory.id == memory_id).values(content=DEBRIS)
        )
        await session.commit()
    return memory_id


def _expected_debris(project: str | None) -> dict[str, Any]:
    """The census meaning, computed from every row with no paging and no SQL filter."""
    by_reason = Counter(
        reason
        for row in asyncio.run(rows())
        if row.userId == USER
        and row.isLatest
        and row.tier in _TIERS
        and _in_scope(row, project)
        and (reason := claim_reject_reason(row.content)) is not None
    )
    return {"total": by_reason.total(), "byReason": dict(sorted(by_reason.items()))}


def _census(project: str | None) -> dict[str, Any] | None:
    return asyncio.run(
        dedup_sweep._debris_census(get_memory_sessionmaker(), user_id=USER, project=project)
    )


def _expected_unswept(project: str | None, *, up_to_id: int | None = None) -> int:
    model = current_embedder_model()
    return sum(
        1
        for row in asyncio.run(rows())
        if row.userId == USER
        and row.isLatest
        and row.dedupCheckedAt is None
        and row.embedding is not None
        and row.embeddingModel == model
        and row.tier in _TIERS
        and _in_scope(row, project)
        and (up_to_id is None or row.id <= up_to_id)
    )


def _count(project: str | None, *, up_to_id: int | None = None, user_id: str = USER) -> int:
    model = current_embedder_model()
    assert model is not None
    return asyncio.run(
        session_memory.count_unswept_derived(
            get_memory_sessionmaker(),
            user_id=user_id,
            embedding_model=model,
            project=project,
            up_to_id=up_to_id,
        )
    )


def _spy_census_pages(monkeypatch) -> list[int]:
    real = session_memory.latest_derived_text_page
    cursors: list[int] = []

    async def _spy(*args: Any, **kwargs: Any) -> Any:
        cursors.append(kwargs["after_id"])
        return await real(*args, **kwargs)

    monkeypatch.setattr(session_memory, "latest_derived_text_page", _spy)
    return cursors


def _reads(project: str | None) -> dict[str, Any]:
    sm, model = get_memory_sessionmaker(), current_embedder_model()
    assert model is not None
    return {
        "seed": lambda: session_memory.unswept_derived_rows(
            sm, user_id=USER, embedding_model=model, project=project
        ),
        "count": lambda: session_memory.count_unswept_derived(
            sm, user_id=USER, embedding_model=model, project=project
        ),
        "census": lambda: session_memory.latest_derived_text_page(
            sm, user_id=USER, project=project, after_id=0, limit=10
        ),
    }


@pytest.mark.parametrize("project", [None, _PROJECT], ids=["unscoped", "scoped"])
@pytest.mark.parametrize("read", ["seed", "count", "census"])
def test_the_three_reads_compare_the_project_with_equals_and_inline_the_tiers(
    db_engine, read, project
):
    _seed_corpus()

    with _captured_statements() as statements:
        asyncio.run(_reads(project)[read]())

    assert statements
    for statement in statements:
        sql = _postgres_sql(statement)
        assert "IS NOT DISTINCT FROM" not in sql
        assert ("project = " in sql) is (project is not None)
        assert "IN ('semantic', 'procedural')" in sql
        assert "%(tier" not in sql


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text.replace("session_memory.", "")).upper()


@pytest.mark.parametrize(
    ("index_name", "read", "project"),
    [
        ("ix_session_memory_dedup_unswept", "seed", None),
        ("ix_session_memory_dedup_unswept", "count", None),
        ("ix_session_memory_dedup_unswept_project", "seed", _PROJECT),
        ("ix_session_memory_dedup_unswept_project", "count", _PROJECT),
        ("ix_session_memory_latest_derived", "census", None),
        ("ix_session_memory_latest_derived_project", "census", _PROJECT),
    ],
)
def test_every_index_predicate_and_key_matches_the_text_of_the_read_it_serves(
    db_engine, index_name, read, project
):
    """The module constants of the revision are the single source. The planner can use a partial
    index only when the query text implies its predicate, so each conjunct must appear in the
    statement as written, and each key column must appear in the filter or the order."""
    _seed_corpus()
    index = {name: (columns, predicate) for name, columns, predicate in _load_migration().INDEXES}
    columns, predicate = index[index_name]

    with _captured_statements() as statements:
        asyncio.run(_reads(project)[read]())

    assert statements
    for statement in statements:
        sql = _squash(_postgres_sql(statement))
        for conjunct in predicate.split(" AND "):
            assert _squash(conjunct) in sql, conjunct
        for column in (part.strip() for part in columns.split(",")):
            assert _squash(column) in sql, column
        assert "ORDERBYID" in sql


def test_the_four_indexes_hold_the_two_predicates_the_reads_render():
    migration = _load_migration()
    by_name = {name: predicate for name, _, predicate in migration.INDEXES}
    assert tuple(by_name) == migration.INDEX_NAMES
    assert {predicate for predicate in by_name.values()} == {
        migration.LATEST_PREDICATE,
        migration.UNSWEPT_PREDICATE,
    }
    assert all('"isLatest" IS TRUE' in predicate for predicate in by_name.values())
    assert not any('"isLatest" =' in predicate for predicate in by_name.values())


@pytest.mark.parametrize("project", [None, _PROJECT], ids=["unscoped", "scoped"])
@pytest.mark.parametrize("page_rows", [1, 2, 3, 1000])
def test_the_paged_census_equals_an_unpaged_classification(
    db_engine, monkeypatch, page_rows, project
):
    """A debris row follows every page edge, so a cursor that skips a row changes the count."""
    _seed_corpus()
    asyncio.run(_retire_row(1))
    if page_rows < 1000:
        planted = asyncio.run(_plant_debris_at_position(project, page_rows))
        assert claim_reject_reason(next(r for r in asyncio.run(rows()) if r.id == planted).content)
    monkeypatch.setattr(dedup_sweep, "_DEBRIS_CENSUS_PAGE_ROWS", page_rows)

    census = _census(project)

    assert census == _expected_debris(project)
    assert census is not None and census["total"] > 0


def test_the_census_walks_one_page_past_the_last_full_page(db_engine, monkeypatch):
    _seed_corpus()
    monkeypatch.setattr(dedup_sweep, "_DEBRIS_CENSUS_PAGE_ROWS", 4)
    cursors = _spy_census_pages(monkeypatch)

    _census(None)

    assert cursors == [0, 4, 8]


def _fail_second_census_page(monkeypatch) -> list[int]:
    real = session_memory.latest_derived_text_page
    calls: list[int] = []

    async def _fail_second(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        if len(calls) == 2:
            raise statement_timeout_exc()
        return await real(*args, **kwargs)

    monkeypatch.setattr(session_memory, "latest_derived_text_page", _fail_second)
    return calls


def test_a_census_page_failure_after_the_first_page_gives_null(db_engine, monkeypatch):
    _seed_corpus()
    monkeypatch.setattr(dedup_sweep, "_DEBRIS_CENSUS_PAGE_ROWS", 3)
    calls = _fail_second_census_page(monkeypatch)
    warnings = _warnings(monkeypatch)

    assert _census(None) is None
    assert len(calls) == 2
    assert len(warnings) == 1 and "debris census failed" in warnings[0]


def test_a_call_that_fails_a_later_census_page_still_returns_and_audits(db_engine, monkeypatch):
    settings(monkeypatch)
    _seed_corpus()
    monkeypatch.setattr(dedup_sweep, "_DEBRIS_CENSUS_PAGE_ROWS", 3)
    script(monkeypatch, verdict_per_pair("DUPLICATE"))
    _fail_second_census_page(monkeypatch)

    wire = DedupSweepBody(userId=USER).model_dump()
    result = asyncio.run(dedup_admin.sweep(_ADMIN, AdminCall(body=wire)))

    assert result.body["debris"] is None and result.body["nextAfterId"] is not None
    assert len(result.audit) == 1
    assert result.audit[0].after is not None
    assert set(result.audit[0].after) <= set(_AUDIT_KEYS)


def test_a_call_with_a_cursor_runs_no_census_and_reports_null(db_engine, monkeypatch):
    settings(monkeypatch)
    _seed_corpus()
    script(monkeypatch, verdict_per_pair("DISTINCT"))
    cursors = _spy_census_pages(monkeypatch)

    report = asyncio.run(sweep(dry_run=True, after_id=2))

    assert cursors == []
    assert report["debris"] is None
    assert report["scanned"] > 0


def test_the_first_call_of_a_pass_measures_the_census(db_engine, monkeypatch):
    settings(monkeypatch)
    _seed_corpus()
    script(monkeypatch, verdict_per_pair("DISTINCT"))
    cursors = _spy_census_pages(monkeypatch)

    report = asyncio.run(sweep(dry_run=True))

    assert cursors
    assert report["debris"] == _expected_debris(None)


@pytest.mark.parametrize("project", [None, _PROJECT], ids=["unscoped", "scoped"])
@pytest.mark.parametrize("page_rows", [1, 2, 3, 1000])
def test_the_paged_count_equals_a_plain_count_across_page_boundaries(
    db_engine, monkeypatch, page_rows, project
):
    _seed_corpus()
    asyncio.run(_stamp_rows([2, 6]))
    asyncio.run(_retire_row(4))
    monkeypatch.setattr(session_memory, "_UNSWEPT_COUNT_PAGE_ROWS", page_rows)

    assert _count(project) == _expected_unswept(project) > 0
    for up_to_id in (0, 1, 3, 5, 100):
        assert _count(project, up_to_id=up_to_id) == _expected_unswept(project, up_to_id=up_to_id)


def _count_statements(statements: list[Any]) -> list[str]:
    return [s for s in map(_postgres_sql, statements) if "count(" in s.lower()]


@pytest.mark.parametrize(("page_rows", "expected_statements"), [(3, 3), (4, 3), (100, 1)])
def test_the_paged_count_walks_one_page_past_the_last_full_page(
    db_engine, monkeypatch, page_rows, expected_statements
):
    _seed_corpus()
    monkeypatch.setattr(session_memory, "_UNSWEPT_COUNT_PAGE_ROWS", page_rows)

    with _captured_statements() as statements:
        total = _count(None)

    assert total == 8 and len(_count_statements(statements)) == expected_statements


@pytest.mark.parametrize("up_to_id", [None, 7], ids=["no-cap", "capped"])
@pytest.mark.parametrize("project", [None, _PROJECT], ids=["unscoped", "scoped"])
def test_every_count_statement_is_bounded_by_rows_and_binds_scalars_only(
    db_engine, monkeypatch, project, up_to_id
):
    _seed_corpus()
    monkeypatch.setattr(session_memory, "_UNSWEPT_COUNT_PAGE_ROWS", 2)

    with _captured_statements() as statements:
        _count(project, up_to_id=up_to_id)

    assert len(_count_statements(statements)) > 1
    for statement in (s for s in statements if "count(" in _postgres_sql(s).lower()):
        sql = _postgres_sql(statement)
        params = statement.compile(
            dialect=postgresql.dialect(), compile_kwargs={"render_postcompile": True}
        ).params
        assert "LIMIT" in sql and "ORDER BY" in sql and "id >" in sql
        assert "min(" not in sql.lower()
        assert params and all(isinstance(v, int | str) for v in params.values())


def test_the_count_of_an_empty_set_is_zero_after_one_statement(db_engine):
    _seed_corpus()

    with _captured_statements() as statements:
        total = _count(None, user_id="nobody")

    assert total == 0
    assert len(_count_statements(statements)) == 1


def test_every_census_row_is_a_latest_derived_row_of_the_scope(db_engine):
    _seed_corpus()
    asyncio.run(_retire_row(1))

    async def _page() -> list[tuple[int, str]]:
        return await session_memory.latest_derived_text_page(
            get_memory_sessionmaker(), user_id=USER, project=_PROJECT, after_id=0, limit=100
        )

    expected = [
        (row.id, row.content)
        for row in asyncio.run(rows())
        if row.isLatest and row.tier in _TIERS and row.project == _PROJECT
    ]
    assert asyncio.run(_page()) == expected
