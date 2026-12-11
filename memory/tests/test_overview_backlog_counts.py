"""The overview backlog counts state "no memory row yet" as NOT EXISTS and keep their numbers.

A LEFT JOIN with an IS NULL test let the planner pick a merge join with a disk sort on a large
table, and the count ran past the statement timeout. The tests pin the SQL shape and the equality
of the numbers with the old form on seeded rows.
"""

from __future__ import annotations

import re
from typing import Any

import pytest
from sqlalchemy import event
from sqlalchemy.dialects import postgresql

from memtrunk_memory.repositories import stats
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.overview_counts_support import (
    FLOOR,
    old_awaiting_embedding_counts,
    old_enrichment_backlog,
    seed_mixed_turns,
)


async def _statements(db_engine: Any, read: Any) -> list[str]:
    """The PostgreSQL text of every SELECT that a read sends, with the whitespace removed."""
    seen: list[Any] = []

    def _on(_conn, clauseelement, _multiparams, _params, _execution_options) -> None:  # noqa: ANN001
        seen.append(clauseelement)

    engine = db_engine.sync_engine
    event.listen(engine, "before_execute", _on)
    try:
        await read()
    finally:
        event.remove(engine, "before_execute", _on)
    texts = [str(s.compile(dialect=postgresql.dialect())) for s in seen]
    return [re.sub(r"\s+", " ", text) for text in texts if text.lstrip().startswith("SELECT")]


_ANTI_JOIN = (
    "NOT (EXISTS (SELECT session_memory.id FROM session_memory "
    'WHERE session_memory."sessionContentId" = memory_capture_turn.id))'
)


async def test_the_enrichment_backlog_is_a_not_exists_with_no_join(db_engine) -> None:
    (statement,) = await _statements(
        db_engine,
        lambda: stats.enrichment_backlog(get_memory_sessionmaker(), min_content_chars=FLOOR),
    )

    assert _ANTI_JOIN in statement
    assert "JOIN" not in statement
    assert "session_memory.id IS NULL" not in statement


async def test_the_awaiting_embedding_count_is_a_not_exists_with_no_join(db_engine) -> None:
    statements = await _statements(
        db_engine,
        lambda: stats.awaiting_embedding_by_project(
            get_memory_sessionmaker(), user_id="u1", min_content_chars=FLOOR
        ),
    )

    (statement,) = [s for s in statements if "GROUP BY memory_capture_turn.project" in s]
    assert _ANTI_JOIN in statement
    assert "JOIN" not in statement
    assert "session_memory.id IS NULL" not in statement


@pytest.mark.parametrize("floor", [0, FLOOR])
@pytest.mark.parametrize("excluded", [None, {("u1", "/a")}])
async def test_the_enrichment_backlog_equals_the_old_form_on_seeded_rows(
    db_engine, floor: int, excluded: set[tuple[str, str]] | None
) -> None:
    sm = get_memory_sessionmaker()
    ids = await seed_mixed_turns(sm)

    new = await stats.enrichment_backlog(sm, exclude_pairs=excluded, min_content_chars=floor)

    assert new == await old_enrichment_backlog(sm, exclude_pairs=excluded, min_content_chars=floor)
    assert 0 < new < len(ids)


@pytest.mark.parametrize("floor", [0, FLOOR])
@pytest.mark.parametrize("user", ["u1", "u2", "nobody"])
async def test_the_awaiting_embedding_counts_equal_the_old_form_on_seeded_rows(
    db_engine, floor: int, user: str
) -> None:
    sm = get_memory_sessionmaker()
    await seed_mixed_turns(sm)

    new = await stats.awaiting_embedding_by_project(sm, user_id=user, min_content_chars=floor)

    old = await old_awaiting_embedding_counts(sm, user_id=user, min_content_chars=floor)
    assert new == {project: count for project, count in old.items() if project != "/off"}
    assert bool(new) is (user != "nobody")
