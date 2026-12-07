"""The retention sweep deletes a session turn only after a digest exists while consolidation is on.

Consolidation is on by default, so an install with no stored row keeps an expired session turn
until the session has a digest. A stored off switch restores the plain expiry.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import select

from memtrunk_memory.ingestion.enrichment import run_memory_sweep
from memtrunk_memory.shared import knob_store, settings_store
from memtrunk_memory.shared.models import SessionMemory
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker


def _stamp(days_ago: float) -> str:
    return (datetime.now(UTC) - timedelta(days=days_ago)).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def _turn(content: str, *, days_ago: float, session_id: str | None, **extra: Any) -> SessionMemory:
    return SessionMemory(
        userId="a",
        project="/p",
        sessionId=session_id,
        ts=_stamp(days_ago),
        tier="working",
        role="user",
        content=content,
        enrichedAt=_stamp(days_ago),
        **extra,
    )


async def _seed_and_load(stored: dict[str, Any]) -> None:
    async with get_memory_sessionmaker()() as session:
        session.add_all(
            [
                _turn("recent", days_ago=0, session_id=None),
                _turn("expired-no-session", days_ago=10, session_id=None),
                _turn("expired-undigested", days_ago=10, session_id="s1"),
                _turn("expired-digested", days_ago=10, session_id="s2", consolidatedAt=_stamp(9)),
                SessionMemory(
                    userId="a",
                    project="/p",
                    sessionId="s2",
                    ts=_stamp(9),
                    tier="episodic",
                    role="summary",
                    content="digest of s2",
                    enrichedAt=_stamp(9),
                ),
            ]
        )
        for key, value in stored.items():
            await settings_store.upsert_key(session, key, value)
        await session.commit()
    await knob_store.reload()


async def _contents() -> set[str]:
    async with get_memory_sessionmaker()() as session:
        return set(await session.scalars(select(SessionMemory.content)))


@pytest.mark.parametrize("mode", ["active-days", "calendar-days"])
async def test_the_default_keeps_an_expired_turn_whose_session_has_no_digest(
    db_engine, mode: str
) -> None:
    await _seed_and_load({"memoryRetentionDays": 1, "memoryRetentionMode": mode})
    assert knob_store.knob_snapshot()["memoryConsolidationEnabled"] is True
    assert await run_memory_sweep(get_memory_sessionmaker()) == 2
    assert await _contents() == {"recent", "expired-undigested", "digest of s2"}


@pytest.mark.parametrize("mode", ["active-days", "calendar-days"])
async def test_a_stored_off_switch_deletes_the_expired_turn_with_no_digest(
    db_engine, mode: str
) -> None:
    stored = {
        "memoryRetentionDays": 1,
        "memoryRetentionMode": mode,
        "memoryConsolidationEnabled": False,
    }
    await _seed_and_load(stored)
    assert await run_memory_sweep(get_memory_sessionmaker()) == 3
    assert await _contents() == {"recent", "digest of s2"}
