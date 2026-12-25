"""A cancel during the charge of a discarded digest releases its job."""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from memtrunk_memory.ingestion import consolidation
from memtrunk_memory.ingestion.consolidation_memory_gate import MemoryGateDiscard
from memtrunk_memory.repositories.erase_guard import SourceErasedError
from tests.test_failed_digest_spend import (  # noqa: F401 (fixtures)
    DIGEST_COST,
    Server,
    cancel_during_the_write,
    digest,
    hold_a_charge_write,
    install,
    jobs,
    seed,
    sm,
    stored_spend,
)


@pytest.mark.parametrize(
    ("check", "discard"),
    [
        ("require_sources", SourceErasedError("erased")),
        ("require_memory_on", MemoryGateDiscard(project_off=True)),
        ("require_memory_on", MemoryGateDiscard()),
    ],
    ids=["source_erased", "project_off", "user_off"],
)
async def test_a_cancel_during_the_charge_of_a_discarded_digest_releases_the_job(
    sm, monkeypatch, check: str, discard: Exception
) -> None:
    install(monkeypatch, Server(digest=[digest()]), "digest")
    await seed(sm)
    monkeypatch.setattr(consolidation, check, AsyncMock(side_effect=discard))
    entered, release = hold_a_charge_write(monkeypatch)

    await cancel_during_the_write(sm, entered, release)

    assert await jobs(sm) == [("pending", None)]
    assert await stored_spend(sm) == (DIGEST_COST, 1)
