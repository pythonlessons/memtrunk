"""Captured turns of several ages under a short memory retention. The SQLite and PostgreSQL tests
share them."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import select

from memtrunk_memory import api
from memtrunk_memory.ingestion import consolidation, enrichment
from memtrunk_memory.shared.models import SessionMemory
from memtrunk_memory.shared.request_literals import _HARNESS_TURN_LITERALS, _SIDE_REQUEST_LITERALS
from tests import parked_expiry_support as parked
from tests.capture_support import capture_turn
from tests.erase_race_support import PROJECT, USER, Model, Sessionmaker, install

OLD_SESSION, NEW_SESSION = "s-old", "s-new"

_LITERAL = _HARNESS_TURN_LITERALS[0]
_ENDS_IN_A_LINE = _HARNESS_TURN_LITERALS[3]
_REMINDER = "<system-reminder>note</system-reminder>"
# Texts of a client program that do not start with a literal, one for each form that the digest
# strips before it looks.
CLIENT_FORMS = (
    f"{_REMINDER}\n{_LITERAL} behind a reminder",
    f"# claudeMd\nrules\n# currentDate\nToday's date is 2026-01-01.\n{_LITERAL} behind the file",
    "[SYSTEM NOTIFICATION]\nThis is an automated background-task event, NOT a message from the "
    f"user.\n{_LITERAL} behind a notice",
    f"<task-notification>done</task-notification>\n{_LITERAL} behind a task",
    f"\xa0{_LITERAL} behind a no-break space",
    f"\x1c{_LITERAL} behind a separator",
    f"{_ENDS_IN_A_LINE.rstrip()}{_REMINDER}",
    f"{' ' * 2000}{_LITERAL} behind long white space",
)
# Texts of a person that hold a literal.
PERSON_FORMS = (
    f"{_SIDE_REQUEST_LITERALS[5].rstrip()}{' ' * 1100}and my question",
    f"<system-reminder>{_LITERAL}</system-reminder>\nmy question",
)


def days_ago(days: float) -> str:
    return (datetime.now(UTC) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%S.000Z")


async def settings(mode: str = "calendar-days", *, digests: bool = False, **more: Any) -> None:
    values: dict[str, Any] = {
        "memoryRetentionDays": 1,
        "memoryRetentionMode": mode,
        "memoryRetentionAction": "delete",
        "memoryCaptureRetentionDays": 365,
        "memoryConsolidationEnabled": digests,
        "memoryMinContentChars": 0,
    }
    await api.set_memory_settings(values | more)


async def capture(
    sm: Sessionmaker,
    name: str,
    age: float,
    *,
    session_id: str | None = OLD_SESSION,
    project: str | None = PROJECT,
    user: str = USER,
    **fields: Any,
) -> int:
    """One captured turn that is *age* days old, with no memory row."""
    values: dict[str, Any] = {
        "userId": user,
        "sessionId": session_id,
        "project": project,
        "ts": days_ago(age),
        "role": "user",
        "content": name,
    }
    async with sm() as session, session.begin():
        turn = capture_turn(**(values | fields))
        session.add(turn)
        await session.flush()
        return turn.id


async def rows(sm: Sessionmaker) -> set[str]:
    """The content of each memory row of a captured turn."""
    async with sm() as session:
        statement = select(SessionMemory.content).where(SessionMemory.sessionContentId.is_not(None))
        return set(await session.scalars(statement))


async def tick(sm: Sessionmaker) -> None:
    await enrichment.run_memory_enrichment_tick(sm)


async def digest(sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch) -> int:
    await parked.switch(sm, on=True)
    install(monkeypatch, Model(), "digest")
    return await consolidation.consolidate_working_to_episodic(sm)
