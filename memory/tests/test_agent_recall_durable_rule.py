"""How the project filter treats agent reports that carry no project.

Other typed rows without a project are visible from every project. Reports are not. The ORM filter
and the raw-SQL filter must both say so.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select, text

from memtrunk_memory.repositories import session_memory as repo
from memtrunk_memory.shared.models import SessionMemory

_ROWS = (
    ("typed", "semantic", None),
    ("typed-knowledge", "knowledge", "constraint"),
    ("typed-report", "agent_reported", "constraint"),
)


@pytest.fixture
async def rows(db_session):
    db_session.add_all(
        SessionMemory(
            userId="u1",
            ts="2026-01-01T00:00:00Z",
            role="fact",
            content=content,
            tier=tier,
            knowledgeType=kind,
            project=None,
            enrichedAt="2026-01-01T00:00:00Z",
        )
        for content, tier, kind in _ROWS
    )
    await db_session.commit()
    return db_session


async def test_orm_rule_leaves_agent_reports_out(rows) -> None:
    statement = select(SessionMemory.content).where(repo._project_orm("/work/alpha"))

    assert sorted(await rows.scalars(statement)) == ["typed", "typed-knowledge"]


async def test_sql_twin_leaves_agent_reports_out(rows) -> None:
    fragment = repo._project_sql("/work/alpha")

    found = await rows.scalars(
        text(f"SELECT content FROM session_memory WHERE 1 = 1{fragment}"),
        {"project": "/work/alpha"},
    )

    assert sorted(found) == ["typed", "typed-knowledge"]
