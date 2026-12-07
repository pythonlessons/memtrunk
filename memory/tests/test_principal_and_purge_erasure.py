"""The user-level erasure paths: the purge, the consent withdrawal, the principal removal and the
orphan sweep. The purge drains every user-scoped table with no extension. The other paths call the
registered provider in the caller's transaction and only for the right owner."""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import delete, select

from memtrunk_memory.repositories import principals, purge
from memtrunk_memory.shared import extensions
from memtrunk_memory.shared.extensions import MemoryExtension
from memtrunk_memory.shared.models import MemoryPrincipal, UsefulnessToolExcerpt as Row
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.principal import PrincipalSnapshot

_TS = "2026-10-15T10:00:00.000Z"
_CONSENT_AT = "2026-10-01T00:00:00.000Z"


class _UserEraser:
    """Deletes the owner's excerpt rows through the caller's session and records each call."""

    def __init__(self) -> None:
        self.owners: list[str] = []

    async def before_erasure(self, owner_id: str) -> None: ...

    async def erase_for_memories(self, session: Any, **scope: Any) -> dict[str, int]:
        return {}

    async def erase_for_sessions(self, session: Any, **scope: Any) -> int:
        return 0

    async def erase_project(self, session: Any, **scope: Any) -> int:
        return 0

    async def erase_user(self, session: Any, *, user_id: str) -> None:
        self.owners.append(user_id)
        await session.execute(delete(Row).where(Row.userId == user_id))


@pytest.fixture
def eraser(monkeypatch: pytest.MonkeyPatch) -> _UserEraser:
    provider = _UserEraser()
    monkeypatch.delenv(extensions.ENV_VAR, raising=False)
    monkeypatch.setattr(extensions, "_registered", [MemoryExtension(erasure=provider)])
    return provider


def _snapshot(user_id: str, *, enabled_at: str | None) -> PrincipalSnapshot:
    return PrincipalSnapshot(
        userId=user_id,
        enabled=True,
        approvedAt=None,
        role="member",
        orgId=None,
        memoryEnabled=True,
        memorySelfEnabled=True,
        memoryAdminEnabled=False,
        sessionContentOptIn=True,
        captureUnattributedEnabled=False,
        agentMemoryOptInAt=None,
        usefulnessJudgeOptInAt=_CONSENT_AT if enabled_at else None,
        usefulnessJudgeEnabledAt=enabled_at,
        usefulnessCrosscheckOptInAt=None,
        usefulnessJudgeEnabled=True,
    )


def _excerpt(id: int, owner: str) -> Row:
    return Row(
        id=id,
        userId=owner,
        project="/p",
        sessionId="s",
        ts=_TS,
        tool="Read",
        excerpt="scrubbed output",
        createdAt=_TS,
    )


async def _seed_excerpts() -> None:
    """Ids 1 to 3 belong to owner ``a``, ids 4 and 5 to owner ``b``."""
    async with get_memory_sessionmaker()() as session, session.begin():
        session.add_all(_excerpt(id, "a" if id < 4 else "b") for id in range(1, 6))


async def _surviving() -> set[int]:
    async with get_memory_sessionmaker()() as session:
        return set(await session.scalars(select(Row.id)))


async def _mirror(*snapshots: PrincipalSnapshot) -> None:
    async with get_memory_sessionmaker()() as session, session.begin():
        for one in snapshots:
            await principals.upsert_principal(session, one)


async def test_user_purge_drains_the_excerpt_table_of_that_user_and_no_other(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(extensions, "_registered", [])
    await _seed_excerpts()

    dry = await purge.purge_user(get_memory_sessionmaker(), "a", dry_run=True)
    assert dry.deleted["usefulness_tool_excerpt"] == 3
    assert await _surviving() == {1, 2, 3, 4, 5}

    report = await purge.purge_user(get_memory_sessionmaker(), "a")

    assert report.failed_table is None
    assert report.deleted["usefulness_tool_excerpt"] == 3
    assert report.remaining is not None and report.remaining["usefulness_tool_excerpt"] == 0
    assert await _surviving() == {4, 5}


async def test_the_consenting_set_is_enabled_users_with_a_consent_timestamp_in_id_order(
    db_engine: Any,
) -> None:
    await _mirror(
        _snapshot("c", enabled_at=_CONSENT_AT),
        _snapshot("a", enabled_at=_CONSENT_AT),
        _snapshot("b", enabled_at=None),
        _snapshot("d", enabled_at=_CONSENT_AT),
    )
    async with get_memory_sessionmaker()() as session, session.begin():
        await session.execute(
            MemoryPrincipal.__table__.update()
            .where(MemoryPrincipal.userId == "d")
            .values(enabled=False)
        )
    async with get_memory_sessionmaker()() as session:
        assert await principals.list_judge_consenting_user_ids(session, limit=10) == ["a", "c"]
        assert await principals.list_judge_consenting_user_ids(session, limit=1) == ["a"]


@pytest.mark.parametrize(
    ("before", "after", "erases"),
    [
        (_CONSENT_AT, None, True),
        (_CONSENT_AT, "2026-10-02T00:00:00.000Z", False),
        (_CONSENT_AT, _CONSENT_AT, False),
        (None, None, False),
        (None, _CONSENT_AT, False),
    ],
    ids=["withdrawn", "re-consented", "unchanged", "never-consented", "newly-consented"],
)
async def test_only_a_withdrawal_calls_the_provider(
    db_engine: Any, eraser: _UserEraser, before: str | None, after: str | None, erases: bool
) -> None:
    await _mirror(_snapshot("a", enabled_at=before))
    await _seed_excerpts()

    await _mirror(_snapshot("a", enabled_at=after))

    assert eraser.owners == (["a"] if erases else [])
    assert await _surviving() == ({4, 5} if erases else {1, 2, 3, 4, 5})


async def test_the_withdrawal_erasure_commits_and_rolls_back_with_the_mirror_write(
    db_engine: Any, eraser: _UserEraser
) -> None:
    await _seed_excerpts()
    await _mirror(_snapshot("a", enabled_at=_CONSENT_AT))
    async with get_memory_sessionmaker()() as session:
        assert await principals.upsert_principal(session, _snapshot("a", enabled_at=None))
        await session.rollback()
    assert await _surviving() == {1, 2, 3, 4, 5}
    async with get_memory_sessionmaker()() as session:
        mirrored = await session.scalar(
            select(MemoryPrincipal.usefulnessJudgeEnabledAt).where(MemoryPrincipal.userId == "a")
        )
    assert mirrored == _CONSENT_AT

    await _mirror(_snapshot("a", enabled_at=None))
    assert await _surviving() == {4, 5}


async def test_removing_a_principal_erases_that_users_rows_and_rolls_back_with_the_delete(
    db_engine: Any, eraser: _UserEraser
) -> None:
    await _seed_excerpts()
    await _mirror(_snapshot("a", enabled_at=_CONSENT_AT))
    async with get_memory_sessionmaker()() as session:
        await principals.delete_principal(session, "a")
        await session.rollback()
    assert await _surviving() == {1, 2, 3, 4, 5}

    async with get_memory_sessionmaker()() as session, session.begin():
        await principals.delete_principal(session, "a")
    assert eraser.owners == ["a", "a"]
    assert await _surviving() == {4, 5}


async def test_pruning_orphans_erases_each_owner_the_gateway_no_longer_has(
    db_engine: Any, eraser: _UserEraser
) -> None:
    """Owner ``a`` has a mirror row. Owner ``b`` owns only provider rows and has none. Owner ``c``
    is live and keeps everything."""
    await _seed_excerpts()
    async with get_memory_sessionmaker()() as session, session.begin():
        session.add(_excerpt(6, "c"))
    await _mirror(_snapshot("a", enabled_at=_CONSENT_AT), _snapshot("c", enabled_at=None))

    async with get_memory_sessionmaker()() as session, session.begin():
        removed = await principals.prune_orphans(session, user_ids=["c"], org_ids=[])

    assert removed == 1
    assert eraser.owners == ["a", "b"]
    assert await _surviving() == {6}
