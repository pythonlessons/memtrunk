"""The awaiting-enrichment counts use the eligibility of the enrichment worker.

A turn under the content floor, a turn of a project with memory off and an archived turn never
enrich. The counts skip them, so the number on the overview equals what the worker can select.
"""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import select

from memtrunk_memory.api import MemoryActor, memory_admin_call
from memtrunk_memory.ingestion import enrichment, enrichment_backlog_cache
from memtrunk_memory.repositories import session_memory, stats
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.models import (
    MemoryCaptureTurn,
    MemoryPrincipalProject,
    SessionMemoryArchive,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.capture_support import insert_capture_turns

_FLOOR = 20
_TS = "2026-08-18T00:00:00.000Z"
_SHORT = "x" * (_FLOOR - 1)
_EXACT = "x" * _FLOOR
_LONG = "x" * (_FLOOR + 1)


def _turn(user: str, project: str | None, content: str, *, n: int = 0) -> dict[str, Any]:
    return {
        "ts": f"2026-08-18T00:00:{n:02d}.000Z",
        "userId": user,
        "sessionId": "s1",
        "project": project,
        "role": "assistant",
        "content": content,
    }


async def _seed(*rows: dict[str, Any]) -> None:
    async with get_memory_sessionmaker()() as session:
        await insert_capture_turns(session, list(rows))
        await session.commit()


async def _ids_now() -> list[int]:
    async with get_memory_sessionmaker()() as session:
        return list(
            (
                await session.scalars(select(MemoryCaptureTurn.id).order_by(MemoryCaptureTurn.id))
            ).all()
        )


async def _seed_off(user: str, project: str) -> None:
    async with get_memory_sessionmaker()() as session:
        session.add(MemoryPrincipalProject(userId=user, project=project, injectDisabled=True))
        await session.commit()


async def _archive(turn_id: int, user: str = "u1") -> None:
    async with get_memory_sessionmaker()() as session:
        session.add(
            SessionMemoryArchive(
                memoryId=900 + turn_id,
                sessionContentId=turn_id,
                userId=user,
                project=None,
                ts=_TS,
                role="user",
                tier="working",
                archivedAt=_TS,
            )
        )
        await session.commit()


async def _enrich(turn_id: int, user: str = "u1") -> None:
    async with get_memory_sessionmaker()() as session:
        await session_memory.insert_memories(
            session,
            [
                {
                    "sessionContentId": turn_id,
                    "userId": user,
                    "sessionId": "s1",
                    "project": None,
                    "tier": "working",
                    "consolidatedAt": None,
                    "ts": _TS,
                    "role": "user",
                    "content": _EXACT,
                    "embedding": None,
                    "importance": None,
                    "concepts": None,
                    "enrichedAt": _TS,
                }
            ],
        )
        await session.commit()


async def _count(**kwargs: Any) -> int:
    return await stats.enrichment_backlog(get_memory_sessionmaker(), **kwargs)


class TestTheContentFloorInTheCount:
    async def test_a_turn_under_the_floor_does_not_count(self, db_engine: Any) -> None:
        await _seed(_turn("u1", None, _SHORT))

        assert await _count(min_content_chars=_FLOOR) == 0

    async def test_a_turn_at_the_floor_counts(self, db_engine: Any) -> None:
        await _seed(_turn("u1", None, _EXACT))

        assert await _count(min_content_chars=_FLOOR) == 1

    async def test_a_turn_above_the_floor_counts(self, db_engine: Any) -> None:
        await _seed(_turn("u1", None, _LONG))

        assert await _count(min_content_chars=_FLOOR) == 1

    async def test_a_mixed_set_counts_only_the_turns_at_or_above_the_floor(
        self, db_engine: Any
    ) -> None:
        await _seed(
            _turn("u1", None, _SHORT, n=0),
            _turn("u1", None, _EXACT, n=1),
            _turn("u1", None, _LONG, n=2),
            _turn("u1", None, "", n=3),
        )

        assert await _count(min_content_chars=_FLOOR) == 2

    async def test_no_floor_counts_every_turn_including_an_empty_one(self, db_engine: Any) -> None:
        await _seed(
            _turn("u1", None, _SHORT, n=0),
            _turn("u1", None, "", n=1),
            _turn("u1", None, _LONG, n=2),
        )

        assert await _count(min_content_chars=0) == 3
        assert await _count() == 3


class TestTheProjectOptOutInTheCount:
    async def test_a_project_with_memory_off_does_not_count(self, db_engine: Any) -> None:
        await _seed(
            _turn("u1", "/off", _LONG, n=0),
            _turn("u1", "/on", _LONG, n=1),
            _turn("u1", None, _LONG, n=2),
        )
        await _seed_off("u1", "/off")

        assert await _count() == 2

    async def test_a_descendant_of_a_disabled_project_does_not_count_with_the_cascade_pairs(
        self, db_engine: Any
    ) -> None:
        await _seed(
            _turn("u1", "/work", _LONG, n=0),
            _turn("u1", "/work/app", _LONG, n=1),
            _turn("u1", "/other", _LONG, n=2),
            _turn("u1", None, _LONG, n=3),
        )
        await _seed_off("u1", "/work")
        sm = get_memory_sessionmaker()
        pairs = await enrichment._cascade_disabled_pairs(sm, min_content_chars=_FLOOR)

        assert pairs == {("u1", "/work"), ("u1", "/work/app")}
        assert await _count(exclude_pairs=pairs) == 2

    async def test_the_pairs_of_one_user_do_not_hide_the_turns_of_another(
        self, db_engine: Any
    ) -> None:
        await _seed(_turn("u1", "/work/app", _LONG, n=0), _turn("u2", "/work/app", _LONG, n=1))

        assert await _count(exclude_pairs={("u1", "/work/app")}) == 1


class TestAnArchivedOrEnrichedTurnInTheCount:
    async def test_an_archived_turn_does_not_count(self, db_engine: Any) -> None:
        await _seed(_turn("u1", None, _LONG, n=0), _turn("u1", None, _LONG, n=1))
        first, _second = await _ids_now()

        await _archive(first)

        assert await _count(min_content_chars=_FLOOR) == 1

    async def test_a_turn_with_a_live_memory_row_does_not_count(self, db_engine: Any) -> None:
        await _seed(_turn("u1", None, _LONG, n=0), _turn("u1", None, _LONG, n=1))
        first, _second = await _ids_now()

        await _enrich(first)

        assert await _count(min_content_chars=_FLOOR) == 1


class TestTheCountEqualsTheWorkerSelection:
    @pytest.mark.parametrize("floor", [0, _FLOOR])
    async def test_the_count_equals_the_length_of_get_unenriched(
        self, db_engine: Any, floor: int
    ) -> None:
        await _seed(
            _turn("u1", None, _SHORT, n=0),
            _turn("u1", None, _EXACT, n=1),
            _turn("u1", "/off", _LONG, n=2),
            _turn("u1", "/work", _LONG, n=3),
            _turn("u1", "/work/app", _LONG, n=4),
            _turn("u1", "/work/app", _SHORT, n=5),
            _turn("u2", "/work/app", _LONG, n=6),
            _turn("u2", "/other", _LONG, n=7),
            _turn("u2", None, "", n=8),
            _turn("u1", "/arch", _LONG, n=9),
            _turn("u1", "/done", _LONG, n=10),
        )
        ids = await _ids_now()
        await _archive(ids[-2])
        await _enrich(ids[-1])
        await _seed_off("u1", "/off")
        await _seed_off("u1", "/work")
        sm = get_memory_sessionmaker()
        pairs = await enrichment._cascade_disabled_pairs(sm, min_content_chars=floor)

        selected = await session_memory.get_unenriched(
            sm, limit=1000, exclude_pairs=pairs, min_content_chars=floor
        )
        counted = await _count(exclude_pairs=pairs, min_content_chars=floor)

        assert counted == len(selected)
        assert counted == (5 if floor == 0 else 3)


class TestAwaitingEmbeddingByProject:
    async def test_the_floor_drops_the_short_turns_of_each_project(self, db_engine: Any) -> None:
        await _seed(
            _turn("u1", "/p", _SHORT, n=0),
            _turn("u1", "/p", _EXACT, n=1),
            _turn("u1", "/q", _SHORT, n=2),
            _turn("u1", None, _LONG, n=3),
            _turn("u1", None, _SHORT, n=4),
        )

        result = await stats.awaiting_embedding_by_project(
            get_memory_sessionmaker(), user_id="u1", min_content_chars=_FLOOR
        )

        assert dict(result) == {"/p": 1, "(none)": 1}

    async def test_no_floor_keeps_the_counts_of_every_turn(self, db_engine: Any) -> None:
        await _seed(
            _turn("u1", "/p", _SHORT, n=0),
            _turn("u1", "/p", _EXACT, n=1),
            _turn("u1", "/q", "", n=2),
        )
        sm = get_memory_sessionmaker()

        assert dict(await stats.awaiting_embedding_by_project(sm, user_id="u1")) == {
            "/p": 2,
            "/q": 1,
        }
        assert dict(
            await stats.awaiting_embedding_by_project(sm, user_id="u1", min_content_chars=0)
        ) == {"/p": 2, "/q": 1}

    async def test_the_opt_out_still_drops_a_project_and_its_descendants(
        self, db_engine: Any
    ) -> None:
        await _seed(
            _turn("u1", "/off", _LONG, n=0),
            _turn("u1", "/off/child", _LONG, n=1),
            _turn("u1", "/on", _LONG, n=2),
            _turn("u2", "/off", _LONG, n=3),
        )
        await _seed_off("u1", "/off")
        sm = get_memory_sessionmaker()

        assert dict(
            await stats.awaiting_embedding_by_project(sm, user_id="u1", min_content_chars=_FLOOR)
        ) == {"/on": 1}
        assert dict(
            await stats.awaiting_embedding_by_project(sm, user_id="u2", min_content_chars=_FLOOR)
        ) == {"/off": 1}


class TestTheCacheCountsTheEligibleBacklog:
    @staticmethod
    def _store(monkeypatch: pytest.MonkeyPatch, **values: Any) -> None:
        monkeypatch.setattr(knob_store, "knob_snapshot", lambda: dict(values))

    async def test_the_default_floor_hides_a_short_turn_and_a_stored_zero_shows_it(
        self, db_engine: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._store(monkeypatch)
        assert enrichment.effective_min_content_chars() == _FLOOR
        await _seed(_turn("u1", None, "x" * 19, n=0), _turn("u1", None, "x" * 20, n=1))
        sm = get_memory_sessionmaker()

        assert await enrichment_backlog_cache.get_enrichment_backlog(sm) == 1

        self._store(monkeypatch, memoryMinContentChars=0)
        assert enrichment.effective_min_content_chars() == 0
        enrichment_backlog_cache.reset_for_testing()

        assert await enrichment_backlog_cache.get_enrichment_backlog(sm) == 2

    async def test_the_cache_skips_the_project_of_a_cascade_and_an_exact_opt_out(
        self, db_engine: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._store(monkeypatch)
        await _seed(
            _turn("u1", "/work", _LONG, n=0),
            _turn("u1", "/work/app", _LONG, n=1),
            _turn("u1", "/other", _LONG, n=2),
            _turn("u1", None, _LONG, n=3),
        )
        await _seed_off("u1", "/work")

        assert await enrichment_backlog_cache.get_enrichment_backlog(get_memory_sessionmaker()) == 2

    async def test_a_second_call_inside_the_ttl_does_not_recompute_and_a_reset_does(
        self, db_engine: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._store(monkeypatch)
        await _seed(_turn("u1", None, _LONG, n=0))
        sm = get_memory_sessionmaker()
        assert await enrichment_backlog_cache.get_enrichment_backlog(sm) == 1

        await _seed(_turn("u1", None, _LONG, n=1))

        assert await enrichment_backlog_cache.get_enrichment_backlog(sm) == 1
        enrichment_backlog_cache.reset_for_testing()
        assert await enrichment_backlog_cache.get_enrichment_backlog(sm) == 2

    async def test_a_failed_cascade_resolution_propagates(
        self, db_engine: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def boom(*_args: Any, **_kwargs: Any) -> set[tuple[str, str]]:
            raise RuntimeError("scan failed")

        monkeypatch.setattr(enrichment_backlog_cache, "_cascade_disabled_pairs", boom)

        with pytest.raises(RuntimeError, match="scan failed"):
            await enrichment_backlog_cache.get_enrichment_backlog(get_memory_sessionmaker())


class TestTheOverviewReportsTheEligibleCounts:
    async def test_the_overview_applies_the_content_floor_to_both_counts(
        self, db_engine: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(knob_store, "knob_snapshot", dict)
        await _seed(
            _turn("admin-1", "/p", _SHORT, n=0),
            _turn("admin-1", "/p", _EXACT, n=1),
            _turn("admin-1", "/q", _LONG, n=2),
        )
        actor = MemoryActor(
            user_id="admin-1",
            role="master_admin",
            auth_enabled=True,
            can_read_all=True,
            is_master_admin=True,
            read_only=False,
            impersonating=False,
        )

        result = await memory_admin_call(
            "reads.overview", actor, body={"deepEnabledProjects": [], "deepDisabledProjects": []}
        )

        assert result.body["enrichmentBacklog"] == 2
        assert result.body["awaitingEmbedding"] == {"/p": 1, "/q": 1}
