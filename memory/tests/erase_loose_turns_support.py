"""Sessions that hold turns with no project, and the erases of a project. The SQLite and
PostgreSQL tests share them."""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import select

from memtrunk_memory.admin import projects as admin_projects
from memtrunk_memory.admin import sessions as admin_sessions
from memtrunk_memory.admin.envelope import AdminCall, MemoryActor
from memtrunk_memory.ingestion import consolidation, enrichment
from memtrunk_memory.shared.models import MemoryCaptureTurn, MemoryPrincipalProject, SessionMemory
from tests.capture_support import capture_turn
from tests.erase_race_support import USER, Model, Sessionmaker, digest_reply, install

A, B, LINKED = "/w/alpha", "/w/beta", "/w/beta-link"
SESSION, SECOND = "s-mixed", "s-second"


def ts(minute: int) -> str:
    return f"2020-01-01T00:{minute:02d}:00.000Z"


async def add(
    sm: Sessionmaker,
    minute: int,
    project: str | None,
    *,
    session_id: str = SESSION,
    user: str = USER,
    stored: bool = True,
    kind: str | None = None,
    role: str = "user",
    **memory_fields: Any,
) -> str:
    """One captured turn and, with *stored*, its working memory row. Return its text."""
    text = f"Marker{session_id[2:]}{user[:2]}{minute:02d}end says where the key lives."
    fields: dict[str, Any] = {
        "userId": user,
        "sessionId": session_id,
        "project": project,
        "ts": ts(minute),
        "role": role,
        "content": text,
        "sessionKind": kind,
    }
    async with sm() as session, session.begin():
        turn = capture_turn(**fields)
        session.add(turn)
        await session.flush()
        if stored:
            row = fields | {"sessionContentId": turn.id, "tier": "working", "enrichedAt": ts(0)}
            session.add(SessionMemory(**(row | memory_fields)))
    return text


async def stored_texts(sm: Sessionmaker) -> set[str]:
    async with sm() as session:
        return set(await session.scalars(select(SessionMemory.content)))


async def captured_texts(sm: Sessionmaker) -> set[str]:
    async with sm() as session:
        return set(await session.scalars(select(MemoryCaptureTurn.content)))


async def projects_of(sm: Sessionmaker, text: str) -> tuple[str | None, str | None]:
    """The project of the memory row and of the captured turn that hold *text*."""
    async with sm() as session:
        row = await session.scalar(
            select(SessionMemory.project).where(SessionMemory.content == text)
        )
        turn = await session.scalar(
            select(MemoryCaptureTurn.project).where(MemoryCaptureTurn.content == text)
        )
    return row, turn


def actor(user: str = USER) -> MemoryActor:
    return MemoryActor(
        user_id=user,
        role="user",
        auth_enabled=True,
        can_read_all=False,
        is_master_admin=False,
        read_only=False,
        impersonating=False,
    )


async def erase_project(project: str = B) -> dict[str, Any]:
    result = await admin_projects.delete_project(actor(), AdminCall(body={"project": project}))
    return result.body


async def erase_sessions(*session_ids: str, project: str = B) -> dict[str, Any]:
    body = {"project": project, "sessionIds": list(session_ids) or [SESSION]}
    return (await admin_sessions.erase_sessions(actor(), AdminCall(body=body))).body


async def inventory(project: str = B) -> dict[str, Any]:
    call = AdminCall(query={"project": project})
    return (await admin_sessions.project_sessions(actor(), call)).body


class Reader(Model):
    """A summarizer that records the text of each turn that a digest reads."""

    def __init__(self) -> None:
        super().__init__()
        self.read: list[str] = []

    async def digest_session(self, turns: list[dict[str, Any]], **_: Any) -> dict[str, Any]:
        self.read += [str(turn["content"]) for turn in turns]
        return digest_reply()


async def digest_of(sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, project: str = A) -> str:
    """Turn the Deep memory switch of *project* on, run the digest worker and return all that
    it read."""
    async with sm() as session, session.begin():
        session.add(MemoryPrincipalProject(userId=USER, project=project, deepMemoryEnabled=True))
    reader = Reader()
    install(monkeypatch, reader, "digest")
    await consolidation.consolidate_working_to_episodic(sm)
    return "\n".join(reader.read)


async def enrich(sm: Sessionmaker) -> int:
    return await enrichment.enrich_batch(sm)
