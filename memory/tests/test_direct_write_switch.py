"""A direct write reads the recall switches by the rule of recall."""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

from typing import Any

import pytest

from memtrunk_memory.ingestion.direct_ingest import (
    DirectIngestConsentError,
    execute_service_ingest,
)
from memtrunk_memory.shared.memory_service_wire import IngestServiceRequest
from tests.linked_recall_scenarios import ABOVE, OPEN, SUB, switches
from tests.project_pool_support import BOB, GIT, setup
from tests.settings_support import reset_settings_caches
from tests.test_recall_loop_scope import PROJECT, providers  # noqa: F401

AUTH = pytest.mark.parametrize("auth", ["true", "false"], ids=["auth_on", "auth_off"])
REFUSED = "Memory is disabled for this project"
_LINKS = {PROJECT: GIT, OPEN: GIT}


@pytest.fixture
async def pool(db_session, monkeypatch: pytest.MonkeyPatch, auth: str):
    monkeypatch.setenv("AUTH_ENABLED", auth)
    reset_settings_caches()
    await setup(db_session, rows=False)


async def _write(project: str | None, *, remember: bool = True) -> Any:
    return await execute_service_ingest(
        IngestServiceRequest(
            user_id=BOB,
            project=project,
            session_id="s-write",
            turns=[{"role": "user", "content": "a durable note"}],
            remember=remember,
            check_capture_consent=False,
        )
    )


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
