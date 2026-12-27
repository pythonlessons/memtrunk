"""A direct write reads the recall switches by the rule of recall.

A remember write also reads the memory switch of the user, by the terms of the enrichment worker.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import func, select

from memtrunk_memory.ingestion import direct_ingest
from memtrunk_memory.ingestion.direct_ingest import (
    DirectIngestConsentError,
    execute_service_ingest,
    remember_durable_memory,
)
from memtrunk_memory.repositories import enrichment_backlog, principals
from memtrunk_memory.shared.memory_service_wire import IngestServiceRequest
from memtrunk_memory.shared.models import SessionMemory
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.linked_recall_scenarios import ABOVE, OPEN, SUB, switches
from tests.project_pool_support import BOB, GIT, setup, write_principal
from tests.settings_support import reset_settings_caches
from tests.test_enrichment_memory_off import _DEEP_FORBID, _OFF_STATES, _closed_orgs
from tests.test_recall_loop_scope import PROJECT, providers  # noqa: F401

AUTH = pytest.mark.parametrize("auth", ["true", "false"], ids=["auth_on", "auth_off"])
SIGNED_IN = pytest.mark.parametrize("auth", ["true"], ids=["auth_on"])
LOCAL = pytest.mark.parametrize("auth", ["false"], ids=["auth_off"])
ANY_PROJECT = pytest.mark.parametrize("project", [PROJECT, None], ids=["project", "no_project"])
REFUSED = "Memory is disabled for this project"
OFF = "Memory is turned off for this user"
NOTE = "a durable note"
_LINKS = {PROJECT: GIT, OPEN: GIT}


@pytest.fixture
async def pool(db_session, monkeypatch: pytest.MonkeyPatch, auth: str):
    monkeypatch.setenv("AUTH_ENABLED", auth)
    reset_settings_caches()
    await setup(db_session, rows=False)


def _request(project: str | None, *, remember: bool = True) -> IngestServiceRequest:
    return IngestServiceRequest(
        user_id=BOB,
        project=project,
        session_id="s-write",
        turns=[{"role": "user", "content": NOTE}],
        remember=remember,
        check_capture_consent=False,
    )


async def _write(project: str | None, *, remember: bool = True) -> Any:
    return await execute_service_ingest(_request(project, remember=remember))


@pytest.fixture
def sends(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """The texts of each embedder request of a direct write."""
    seen: list[list[str]] = []

    async def embed(_embedder: Any, texts: list[str], **_: Any) -> list[None]:
        seen.append(list(texts))
        return [None] * len(texts)

    monkeypatch.setattr(direct_ingest, "embed_documents_off_loop", embed)
    return seen


async def _stored() -> int:
    async with get_memory_sessionmaker()() as session:
        return await session.scalar(select(func.count()).select_from(SessionMemory))


@AUTH
@pytest.mark.parametrize(
    ("off", "links", "project"),
    [
        ((PROJECT,), {}, PROJECT),
        ((ABOVE,), {}, SUB),
        ((GIT,), _LINKS, PROJECT),
        ((GIT,), _LINKS, SUB),
    ],
    ids=["own_key", "subfolder", "linked_directory", "below_a_linked_directory"],
)
async def test_a_write_for_a_project_that_is_off_is_refused(pool, off, links, project) -> None:
    await switches(BOB, off=off, links=links)

    with pytest.raises(DirectIngestConsentError, match=REFUSED):
        await _write(project)


@AUTH
@pytest.mark.parametrize(
    ("off", "on", "links", "project"),
    [
        ((ABOVE,), (PROJECT,), {}, SUB),
        ((GIT,), (OPEN,), _LINKS, OPEN),
        ((ABOVE,), (), {}, None),
        ((GIT,), (), _LINKS, None),
    ],
    ids=["nearer_on", "linked_nearer_on", "no_project", "no_project_linked"],
)
async def test_a_write_is_allowed(pool, off, on, links, project) -> None:
    await switches(BOB, off=off, on=on, links=links)

    assert (await _write(project)).remembered_ids


@AUTH
async def test_a_capture_without_the_consent_check_does_not_read_the_recall_switch(pool) -> None:
    await switches(BOB, off=(PROJECT,), links={})

    assert (await _write(PROJECT, remember=False)).ingested_turns == 1


@SIGNED_IN
@ANY_PROJECT
@pytest.mark.parametrize("state", _OFF_STATES)
async def test_a_user_with_memory_off_sends_and_stores_nothing(pool, sends, state, project) -> None:
    await _closed_orgs()
    await write_principal(BOB, **_OFF_STATES[state])

    with pytest.raises(DirectIngestConsentError, match=OFF):
        await _write(project)

    assert sends == []
    assert await _stored() == 0


@SIGNED_IN
@ANY_PROJECT
async def test_a_deep_memory_forbid_does_not_refuse_a_write(pool, sends, project) -> None:
    await write_principal(BOB, **_DEEP_FORBID)
    async with get_memory_sessionmaker()() as session:
        assert await principals.hard_off_user_ids(session, [BOB]) == {BOB}

    assert (await _write(project)).remembered_ids
    assert sends == [[NOTE]]


@SIGNED_IN
@ANY_PROJECT
async def test_a_user_with_no_mirror_row_is_not_off(pool, sends, project) -> None:
    async with get_memory_sessionmaker()() as session, session.begin():
        await principals.delete_principal(session, BOB)

    assert (await _write(project)).remembered_ids
    assert sends == [[NOTE]]


@LOCAL
@ANY_PROJECT
@pytest.mark.parametrize("state", _OFF_STATES)
async def test_with_auth_off_a_write_reads_no_memory_switch(
    pool, sends, monkeypatch: pytest.MonkeyPatch, state, project
) -> None:
    await _closed_orgs()
    await write_principal(BOB, **_OFF_STATES[state])
    async with get_memory_sessionmaker()() as session:
        assert await enrichment_backlog.off_user_ids(session, [BOB]) == {BOB}
    read = AsyncMock(side_effect=RuntimeError("no read"))
    monkeypatch.setattr(enrichment_backlog, "off_user_ids", read)

    assert (await _write(project)).remembered_ids
    assert sends == [[NOTE]]
    read.assert_not_awaited()


@SIGNED_IN
@ANY_PROJECT
async def test_a_failed_read_of_the_memory_switch_stops_the_write(
    pool, sends, monkeypatch: pytest.MonkeyPatch, project
) -> None:
    read = AsyncMock(side_effect=RuntimeError("no read"))
    monkeypatch.setattr(enrichment_backlog, "off_user_ids", read)

    with pytest.raises(RuntimeError, match="no read"):
        await _write(project)

    assert sends == []
    assert await _stored() == 0


@SIGNED_IN
@ANY_PROJECT
async def test_a_durable_memory_call_refuses_a_user_with_memory_off(pool, sends, project) -> None:
    await write_principal(BOB, memorySelfEnabled=False)

    with pytest.raises(DirectIngestConsentError, match=OFF):
        await remember_durable_memory(_request(project, remember=False))

    assert sends == []
    assert await _stored() == 0
