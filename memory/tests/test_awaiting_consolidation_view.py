"""The overview splits the waiting turns by the gate of the worker."""

# ruff: noqa: F811 -- the imported fixture is requested by name

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import event

from memtrunk_memory.ingestion import consolidation_memory_gate
from memtrunk_memory.repositories import digest_backlog
from memtrunk_memory.repositories.digest_backlog import count_awaiting_consolidation
from memtrunk_memory.repositories.session_memory import insert_memories
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests import awaiting_consolidation_scenarios as scenarios
from tests.settings_support import reset_settings_caches
from tests.test_recall_loop_scope import providers  # noqa: F401 (fixture)


@pytest.mark.parametrize("auth", ["true", "false"], ids=["auth_on", "auth_off"])
async def test_the_view_splits_the_waiting_turns_as_the_worker_does(
    db_engine, monkeypatch: pytest.MonkeyPatch, auth: str
) -> None:
    monkeypatch.setenv("AUTH_ENABLED", auth)
    reset_settings_caches()

    await scenarios.the_view_splits_the_waiting_turns_as_the_worker_does()


@pytest.mark.parametrize("grant", ["on", "off"], ids=["admin_default_on", "admin_forbid"])
async def test_the_view_applies_the_admin_grant_as_the_worker_does(
    db_engine, monkeypatch: pytest.MonkeyPatch, grant: str
) -> None:
    monkeypatch.setenv("AUTH_ENABLED", "true")
    reset_settings_caches()

    await scenarios.the_view_splits_the_waiting_turns_as_the_worker_does(grant)


async def test_the_view_resolves_the_links_one_time(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One resolve serves all projects."""
    await scenarios._store(None)
    resolve = consolidation_memory_gate.resolve_linked_sets
    resolved: list[int] = []

    def counting(links: Any, *args: Any, **kwargs: Any) -> Any:
        resolved.append(len(links))
        return resolve(links, *args, **kwargs)

    monkeypatch.setattr(consolidation_memory_gate, "resolve_linked_sets", counting)

    await scenarios._overview()

    assert resolved == [len(scenarios.LINKS)]


async def _counted(projects: list[str | None]) -> tuple[dict[str, int], int]:
    """The waiting turns of one session with *projects*, and the statements that count them."""
    statements: list[str] = []

    def record(*args: Any) -> None:
        statements.append(args[2])

    async with get_memory_sessionmaker()() as db:
        await insert_memories(
            db, [scenarios._turn("s", project, number) for number, project in enumerate(projects)]
        )
        await db.commit()
        bind = db.get_bind()
        event.listen(bind, "before_cursor_execute", record)
        try:
            counts = await count_awaiting_consolidation(db, scenarios.USER)
        finally:
            event.remove(bind, "before_cursor_execute", record)
    return counts, len(statements)


@pytest.mark.parametrize(
    ("projects", "wanted"),
    [([], {}), (["/work/a", "/work/a"], {"/work/a": 2})],
    ids=["no_turn", "each_turn_has_a_project"],
)
async def test_a_user_with_no_turn_without_a_project_pays_one_read(
    db_engine, projects: list[str | None], wanted: dict[str, int]
) -> None:
    assert await _counted(projects) == (wanted, 1)


async def test_no_empty_bucket_stays_when_each_turn_is_placed(db_engine) -> None:
    counts, _ = await _counted(["/work/a", None])

    assert counts == {"/work/a": 2}


async def test_a_turn_that_arrives_between_the_two_reads_leaves_no_negative_count(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second read then places more turns than the first read counted."""
    placing = digest_backlog.loose_places

    async def after_a_late_turn(session: Any, **kwargs: Any) -> Any:
        await insert_memories(session, [scenarios._turn("s", None, 9)])
        return await placing(session, **kwargs)

    monkeypatch.setattr(digest_backlog, "loose_places", after_a_late_turn)

    counts, _ = await _counted(["/work/a", None])

    assert counts == {"/work/a": 3}
