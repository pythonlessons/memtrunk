"""A user purge deletes the user's dedup labels, whatever project they name, and no other user's."""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import select

from memtrunk_memory.repositories import purge
from memtrunk_memory.shared import extensions
from memtrunk_memory.shared.models import MemoryDedupLabel
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker

_TS = "2026-10-15T10:00:00.000Z"


def _label(row_id: int, owner: str, project: str | None) -> MemoryDedupLabel:
    return MemoryDedupLabel(
        id=row_id,
        userId=owner,
        project=project,
        runId="run",
        createdAt=_TS,
        sourcePath="ingest-facts",
        claimHash=f"hash-{row_id}",
        claimChars=10,
        claimText="claim text" if row_id % 2 else None,
        existingMemoryId=row_id,
        existingProject=project,
        candidateRank=1,
        candidateCount=1,
        named=True,
        decision="DUPLICATE",
        outcome="adjudicated_duplicate",
        applied="folded",
        judgeModel="model",
        promptHash="prompt",
    )


async def _surviving() -> set[int]:
    async with get_memory_sessionmaker()() as session:
        return set(await session.scalars(select(MemoryDedupLabel.id)))


def test_the_purge_covers_the_label_table() -> None:
    assert "memory_dedup_label" in purge.PURGE_TABLES


async def test_a_user_purge_deletes_that_users_labels_of_every_project_and_no_other(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(extensions, "_registered", [])
    async with get_memory_sessionmaker()() as session, session.begin():
        session.add_all(
            [
                _label(1, "a", "/p1"),
                _label(2, "a", "/p2"),
                _label(3, "a", None),
                _label(4, "b", "/p1"),
                _label(5, "b", None),
            ]
        )

    dry = await purge.purge_user(get_memory_sessionmaker(), "a", dry_run=True)
    assert dry.deleted["memory_dedup_label"] == 3
    assert await _surviving() == {1, 2, 3, 4, 5}

    report = await purge.purge_user(get_memory_sessionmaker(), "a")

    assert report.failed_table is None
    assert report.deleted["memory_dedup_label"] == 3
    assert report.remaining is not None and report.remaining["memory_dedup_label"] == 0
    assert await _surviving() == {4, 5}
