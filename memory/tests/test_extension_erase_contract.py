"""The erase rule that ``shared/extensions.py`` gives to add-on hooks.

Each test registers a hook, lets an erase commit inside its model call and reads every memory
table afterwards. The same hook without the guard is the control. The database is a SQLite file
with the default engine, so the hook and the erase use separate connections.
"""

from __future__ import annotations

import pkgutil
import re
from collections.abc import AsyncIterator
from itertools import groupby
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import select

from memtrunk_memory import api, hooks_cli
from memtrunk_memory.ingestion import consolidation
from memtrunk_memory.injection import inblock_dedup_step, recall_injection
from memtrunk_memory.repositories import erase_guard, purge
from memtrunk_memory.repositories.erase_guard import (
    SourceErasedError,
    require_no_erase,
    require_sources,
    surviving,
)
from memtrunk_memory.retrieval.recall import recall
from memtrunk_memory.shared import extensions
from memtrunk_memory.shared.extensions import InblockDropEvidence, MemoryExtension
from memtrunk_memory.shared.models import MemoryInjectionEvent, SessionMemory
from memtrunk_memory.shared.platform import engine
from memtrunk_memory.shared.platform.engine import (
    get_memory_sessionmaker,
    reset_memory_engine_for_testing,
)
from tests.erase_race_support import (
    ERASED,
    ERASED_TEXT,
    ERASES,
    KEPT,
    KEPT_BY_A_PROJECT_DELETE,
    KEPT_TEXT,
    MARKER,
    OTHER_PROJECT,
    PROJECT,
    TS,
    USER,
    Hook,
    Model,
    Sessionmaker,
    add_row,
    configure,
    erase,
    install,
    leaks,
    seed,
)

OTHER_USER = "other-user"
NOTE = "addon_note"
NEUTRAL_DIGEST: dict[str, Any] = {
    "title": "Staging",
    "summary": KEPT_TEXT,
    "key_decisions": [],
    "facts": [],
    "procedures": [],
    "entities": [],
    "relations": [],
}


@pytest_asyncio.fixture
async def sm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Sessionmaker]:
    url = f"sqlite+aiosqlite:///{tmp_path / 'contract.db'}"
    monkeypatch.setenv("MEMTRUNK_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("MEMORY_DATABASE_URL", url)
    monkeypatch.setenv("MEMORY_DATABASE_DIRECT_URL", url)
    # A slow host must not turn the wait for a lock into an error.
    monkeypatch.setattr(engine, "SQLITE_BUSY_TIMEOUT_MS", 60_000)
    configure(monkeypatch)
    reset_memory_engine_for_testing()
    async with hooks_cli.local_memory():
        await api.set_memory_settings({"consolidationMaxRequestsPerMinute": 0.0})
        yield get_memory_sessionmaker()


def _register(monkeypatch: pytest.MonkeyPatch, extension: MemoryExtension) -> None:
    monkeypatch.delenv(extensions.ENV_VAR, raising=False)
    monkeypatch.setattr(extensions, "_registered", [extension])


async def _note(session: Any, row: Any, user_id: str) -> None:
    session.add(
        SessionMemory(
            userId=user_id,
            sessionId=row["sessionId"],
            project=row["project"],
            ts=TS,
            role=NOTE,
            tier="episodic",
            content=row["content"],
            enrichedAt=TS,
        )
    )


async def _notes(sm: Sessionmaker) -> list[tuple[str, str]]:
    async with sm() as session:
        statement = select(SessionMemory.userId, SessionMemory.content)
        rows = await session.execute(statement.where(SessionMemory.role == NOTE))
        return sorted((user_id, content) for user_id, content in rows)


class _ModelByText(Model):
    """Gives the marker reply only to turns that hold the marker."""

    async def digest_session(self, turns: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        reply = await super().digest_session(turns, **kwargs)
        marked = any(MARKER in turn["content"].lower() for turn in turns)
        return reply if marked else NEUTRAL_DIGEST


@pytest.mark.parametrize("guard", [True, False], ids=["guarded", "unguarded"])
@pytest.mark.parametrize("kind", ERASES)
async def test_an_after_digest_hook_and_an_erase_inside_its_model_call(
    sm, monkeypatch, kind: str, guard: bool
) -> None:
    outcomes: dict[str, str] = {}

    async def after_digest(
        sm: Sessionmaker, *, user_id: str, session_id: str, digest_id: int, **_: Any
    ) -> None:
        columns = [getattr(SessionMemory, name) for name in erase_guard._IDENTITY]
        statement = select(SessionMemory.id, *columns).where(
            SessionMemory.userId == user_id, SessionMemory.sessionId == session_id
        )
        async with sm() as session:
            rows = (await session.execute(statement)).mappings().all()
        assert digest_id in [row["id"] for row in rows]
        if session_id == ERASED:
            await erase(sm, kind)
        try:
            async with sm() as session, session.begin():
                if guard:
                    await require_sources(session, user_id, rows)
                for row in rows:
                    await _note(session, row, user_id)
        except SourceErasedError:
            outcomes[session_id] = "discarded"
        else:
            outcomes[session_id] = "stored"

    _register(
        monkeypatch,
        MemoryExtension(after_digest=after_digest, after_digest_timeout_s=lambda: 60.0),
    )
    timeout_s = extensions.get_after_digest_timeout_s()
    assert timeout_s is not None
    monkeypatch.setattr(consolidation, "judge_after_digest", extensions.get_after_digest())
    monkeypatch.setattr(consolidation, "USEFULNESS_TIMEOUT_S", timeout_s())
    install(monkeypatch, _ModelByText(), "digest")
    await seed(sm, "digest")
    await seed(
        sm, "digest", session_id=KEPT, text=KEPT_TEXT, user=OTHER_USER, project=OTHER_PROJECT
    )

    assert await consolidation.consolidate_working_to_episodic(sm) == 2

    assert outcomes == {ERASED: "discarded" if guard else "stored", KEPT: "stored"}
    assert {user_id for user_id, _ in await _notes(sm)} == (
        {OTHER_USER} if guard else {USER, OTHER_USER}
    )
    assert any(KEPT_TEXT in content for _, content in await _notes(sm))
    kept_by_core = KEPT_BY_A_PROJECT_DELETE if kind == "project" else []
    found = await leaks(sm)
    assert found == (kept_by_core if guard else sorted([*kept_by_core, "session_memory.content"]))


async def _recall_two_sessions(
    sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch
) -> list[dict[str, Any]]:
    """Two near-duplicate pairs as core recall returns them: a kept one of ``USER`` first, then
    a shared one of ``OTHER_USER`` that holds the erased text. The second row of a pair drops."""
    for user_id, session_id, text in ((USER, KEPT, KEPT_TEXT), (OTHER_USER, ERASED, ERASED_TEXT)):
        for n in range(2):
            await add_row(sm, userId=user_id, sessionId=session_id, content=f"{text} Copy {n}.")
    rows = await recall(
        sm,
        user_id=[USER, OTHER_USER],
        query="staging cluster billing Frankfurt Quasarmarker rotation key cabinet",
        k=4,
        project=PROJECT,
        share_authorized_projects={USER: {PROJECT}, OTHER_USER: {PROJECT}},
    )
    rows.sort(key=lambda row: row["id"])
    assert [row["userId"] for row in rows] == [USER, USER, OTHER_USER, OTHER_USER]
    vectors = {row["id"]: [1.0, 0.0] if row["userId"] == USER else [0.0, 1.0] for row in rows}

    async def fetch_owner_vectors(*args: Any, **kwargs: Any) -> dict[int, list[float]]:
        return vectors

    monkeypatch.setattr(inblock_dedup_step, "fetch_owner_vectors", fetch_owner_vectors)
    await api.set_memory_settings({"memoryInblockDedupThreshold": 0.9})
    return rows


async def _drop(rows: list[dict[str, Any]]) -> None:
    """The core drop step and the core call of the registered hook."""
    result = await inblock_dedup_step.apply_inblock_dedup(
        rows, get_sessionmaker=get_memory_sessionmaker, user_id=[USER, OTHER_USER]
    )
    assert [drop.row["userId"] for drop in result.drops] == [USER, OTHER_USER]
    await recall_injection._notify_inblock_dropped(
        1, result, user_id=USER, session_id="s-asking", project=PROJECT
    )


def _inblock_hook(sm: Sessionmaker, model_call: Hook, *, check: str) -> MemoryExtension:
    """A hook that stores the dropped rows. *check* names what it gives to the guard: the whole
    row, the id alone or nothing."""

    async def hook(evidence: InblockDropEvidence) -> None:
        rows = [drop.row for drop in evidence.drops]
        await model_call()
        async with sm() as session, session.begin():
            for owner, group in groupby(rows, key=lambda row: row["userId"]):
                owned = list(group)
                checked = [{"id": row["id"]} for row in owned] if check == "id" else owned
                alive = (
                    {row["id"] for row in owned}
                    if check == "none"
                    else await surviving(session, owner, checked)
                )
                for row in owned:
                    if row["id"] in alive:
                        await _note(session, row, owner)

    return MemoryExtension(inblock_dropped=hook)


@pytest.mark.parametrize("check", ["row", "none"])
async def test_an_inblock_hook_and_an_erase_inside_its_model_call(
    sm, monkeypatch, check: str
) -> None:
    rows = await _recall_two_sessions(sm, monkeypatch)

    async def model_call() -> None:
        await erase(sm, "session", user=OTHER_USER)

    _register(monkeypatch, _inblock_hook(sm, model_call, check=check))

    await _drop(rows)

    kept = (USER, f"{KEPT_TEXT} Copy 1.")
    if check == "row":
        assert await _notes(sm) == [kept]
        assert await leaks(sm) == []
    else:
        assert await _notes(sm) == [kept, (OTHER_USER, f"{ERASED_TEXT} Copy 1.")]
        assert await leaks(sm) == ["session_memory.content"]


@pytest.mark.parametrize("check", ["row", "id"])
async def test_a_reused_id_passes_only_a_check_of_the_id_alone(sm, monkeypatch, check: str) -> None:
    rows = await _recall_two_sessions(sm, monkeypatch)
    erased_ids = {row["id"] for row in rows if row["userId"] == OTHER_USER}
    reused: set[int] = set()

    async def model_call() -> None:
        await erase(sm, "session", user=OTHER_USER)
        for _ in erased_ids:
            fields = {"userId": OTHER_USER, "sessionId": "s-new", "content": "A later note."}
            reused.add(await add_row(sm, **fields))

    _register(monkeypatch, _inblock_hook(sm, model_call, check=check))

    await _drop(rows)

    assert reused == erased_ids
    assert await leaks(sm) == ([] if check == "row" else ["session_memory.content"])


ASKING = "s-asking"


def _event_owner_hook(sm: Sessionmaker, model_call: Hook, *, guard: bool) -> MemoryExtension:
    """A hook that stores the row of another owner under the owner of the event."""

    async def hook(evidence: InblockDropEvidence) -> None:
        columns = (MemoryInjectionEvent.userId, MemoryInjectionEvent.ts)
        statement = select(*columns).where(MemoryInjectionEvent.id == evidence.event_id)
        async with sm() as session:
            before = (await session.execute(statement)).one()
        await model_call()
        async with sm() as session, session.begin():
            if guard:
                await require_no_erase(session, evidence.user_id)
                if (await session.execute(statement)).one_or_none() != before:
                    return
            for drop in evidence.drops:
                if (owner := drop.row["userId"]) != evidence.user_id:
                    await require_sources(session, owner, [drop.row])
                    await _note(session, drop.row, evidence.user_id)

    return MemoryExtension(inblock_dropped=hook)


@pytest.mark.parametrize("guard", [True, False], ids=["guarded", "unguarded"])
@pytest.mark.parametrize("kind", [None, *ERASES])
async def test_an_inblock_hook_that_stores_for_the_event_owner(
    sm, monkeypatch, kind: str | None, guard: bool
) -> None:
    """Each erase of the event owner removes the event, so the event check sees it."""
    rows = await _recall_two_sessions(sm, monkeypatch)
    async with sm() as session, session.begin():
        event = MemoryInjectionEvent(
            id=1, ts=TS, userId=USER, sessionId=ASKING, project=PROJECT, outcome="injected"
        )
        session.add(event)

    async def model_call() -> None:
        if kind is not None:
            await erase(sm, kind, session_id=ASKING)

    _register(monkeypatch, _event_owner_hook(sm, model_call, guard=guard))

    await _drop(rows)

    stored_for_the_owner = [(USER, f"{ERASED_TEXT} Copy 1.")]
    assert await _notes(sm) == ([] if guard and kind else stored_for_the_owner)


def test_a_purge_drains_the_memories_before_the_injection_events() -> None:
    """The contract says that the event check does not cover a purge that runs."""
    order = purge.PURGE_TABLES
    assert order.index("session_memory") < order.index("memory_injection_event")


def test_the_contract_names_the_guard() -> None:
    _, heading, section = (extensions.__doc__ or "").partition("Erase safety for hooks")
    assert heading
    names = set(re.findall(r"``([a-z_]+(?:\.\w+)+)", section))

    assert "repositories.erase_guard.require_sources" in names
    assert "repositories.erase_guard.require_no_erase" in names
    for name in names:
        assert pkgutil.resolve_name(f"memtrunk_memory.{name}")
    for column in erase_guard._IDENTITY:
        assert f"``{column}``" in section
