"""The repository functions that read the alert state and undo a claim whose event was lost."""

from __future__ import annotations

from typing import Any

from sqlalchemy import update

from memtrunk_memory.repositories import embedder_health
from memtrunk_memory.shared.models import EmbedderHealth
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker

URL = "http://embedder.test:8080"
BUCKET = "1000"
RECOVERED_AT = "2026-12-01T10:00:00Z"


async def _seed(**state: Any) -> None:
    async with get_memory_sessionmaker()() as session, session.begin():
        await embedder_health.upsert_by_url(
            session,
            url=URL,
            status="unhealthy",
            latency_ms=None,
            model=None,
            dim=None,
            reranker=False,
            version=None,
            checked_at="2026-12-01T09:00:00Z",
            last_error=None,
            consecutive_failures=2,
        )
        if state:
            await session.execute(
                update(EmbedderHealth).where(EmbedderHealth.url == URL).values(**state)
            )


async def _state() -> tuple[Any, ...]:
    async with get_memory_sessionmaker()() as session:
        row = await session.get(EmbedderHealth, URL)
        assert row is not None
        await session.refresh(row)
        return (row.lastAlertBucket, row.lastAlertedStatus, row.recoveries, row.lastRecoveryAt)


async def _run(call: Any, *args: Any, **kwargs: Any) -> Any:
    async with get_memory_sessionmaker()() as session, session.begin():
        return await call(session, URL, *args, **kwargs)


async def test_alert_state_is_none_without_a_row(db_engine) -> None:
    assert await _run(embedder_health.alert_state) is None


async def test_alert_state_reads_the_stored_values(db_engine) -> None:
    await _seed(lastAlertedStatus="ok", recoveries=3, lastRecoveryAt=RECOVERED_AT)
    assert await _run(embedder_health.alert_state) == embedder_health.AlertState(
        status="ok", recoveries=3, last_recovery_at=RECOVERED_AT
    )


async def test_release_unhealthy_alert_clears_the_bucket_and_restores_the_status(db_engine) -> None:
    await _seed()
    assert await _run(embedder_health.claim_unhealthy_alert, BUCKET) is True
    assert (await _state())[:2] == (BUCKET, "unhealthy")
    assert await _run(embedder_health.release_unhealthy_alert, BUCKET, status=None) is True
    assert await _state() == (None, None, 0, None)
    assert await _run(embedder_health.claim_unhealthy_alert, BUCKET) is True


async def test_release_unhealthy_alert_keeps_an_earlier_alerted_status(db_engine) -> None:
    await _seed(lastAlertBucket="999", lastAlertedStatus="unhealthy")
    assert await _run(embedder_health.claim_unhealthy_alert, BUCKET) is True
    assert await _run(embedder_health.release_unhealthy_alert, BUCKET, status="unhealthy") is True
    assert await _state() == (None, "unhealthy", 0, None)


async def test_release_unhealthy_alert_ignores_another_bucket(db_engine) -> None:
    await _seed(lastAlertBucket="1001", lastAlertedStatus="unhealthy")
    assert await _run(embedder_health.release_unhealthy_alert, BUCKET, status=None) is False
    assert await _state() == ("1001", "unhealthy", 0, None)


async def test_release_unhealthy_alert_ignores_a_row_that_has_recovered(db_engine) -> None:
    await _seed(lastAlertBucket=BUCKET, lastAlertedStatus="ok", recoveries=1)
    assert await _run(embedder_health.release_unhealthy_alert, BUCKET, status=None) is False
    assert await _state() == (BUCKET, "ok", 1, None)


async def test_release_recovery_restores_the_state_before_the_claim(db_engine) -> None:
    await _seed(lastAlertBucket=BUCKET, lastAlertedStatus="unhealthy", recoveries=2)
    assert await _run(embedder_health.claim_recovery) is True
    assert (await _state())[1:3] == ("ok", 3)
    assert await _run(embedder_health.release_recovery, recoveries=2, last_recovery_at=None) is True
    assert await _state() == (BUCKET, "unhealthy", 2, None)
    assert await _run(embedder_health.claim_recovery) is True


async def test_release_recovery_restores_the_prior_time(db_engine) -> None:
    await _seed(lastAlertedStatus="unhealthy", recoveries=1, lastRecoveryAt=RECOVERED_AT)
    assert await _run(embedder_health.claim_recovery, now="2026-12-01T11:00:00Z") is True
    assert (
        await _run(embedder_health.release_recovery, recoveries=1, last_recovery_at=RECOVERED_AT)
        is True
    )
    assert await _state() == (None, "unhealthy", 1, RECOVERED_AT)


async def test_release_recovery_ignores_a_row_with_another_count(db_engine) -> None:
    await _seed(lastAlertedStatus="ok", recoveries=5, lastRecoveryAt=RECOVERED_AT)
    assert (
        await _run(embedder_health.release_recovery, recoveries=2, last_recovery_at=None) is False
    )
    assert await _state() == (None, "ok", 5, RECOVERED_AT)


async def test_release_recovery_ignores_a_row_that_is_unhealthy_again(db_engine) -> None:
    await _seed(lastAlertedStatus="unhealthy", recoveries=3)
    assert (
        await _run(embedder_health.release_recovery, recoveries=2, last_recovery_at=None) is False
    )
    assert await _state() == (None, "unhealthy", 3, None)
