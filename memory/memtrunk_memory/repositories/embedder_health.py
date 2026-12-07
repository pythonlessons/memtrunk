"""Repository for EmbedderHealth (embedder health probe status).

Keyed by url — upsert_by_url is a full-overwrite UPSERT
(unlike UsageStat's additive increment_stat), since a health probe result replaces
the prior one rather than accumulating. prune_urls_not_in keeps the table
in sync with the CURRENTLY configured N-endpoint set: the sampler calls it once per
tick with every configured url, dropping any row for a url no longer configured
(including every row, when nothing is configured at all).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

from sqlalchemy import CursorResult, delete, or_, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.platform import clock
from ..shared.models import EmbedderHealth

_UPSERT_COLS = (
    "status",
    "latencyMs",
    "model",
    "dim",
    "reranker",
    "rerankerModel",
    "version",
    "checkedAt",
    "lastError",
    "consecutiveFailures",
)


async def upsert_by_url(
    session: AsyncSession,
    *,
    url: str,
    status: str,
    latency_ms: float | None,
    model: str | None,
    dim: int | None,
    reranker: bool,
    reranker_model: str | None = None,
    version: str | None,
    checked_at: str,
    last_error: str | None,
    consecutive_failures: int,
) -> None:
    """Full-overwrite UPSERT of the one row for *url* (UPDATE col = excluded.col,
    not additive) — a health probe result always replaces the prior one.
    ``lastAlertedStatus``/``lastAlertBucket`` are deliberately untouched (alert-dedupe
    state; this function never writes them)."""
    values = {
        "url": url,
        "status": status,
        "latencyMs": latency_ms,
        "model": model,
        "dim": dim,
        "reranker": reranker,
        "rerankerModel": reranker_model,
        "version": version,
        "checkedAt": checked_at,
        "lastError": last_error,
        "consecutiveFailures": consecutive_failures,
    }
    insert = pg_insert if session.bind.dialect.name == "postgresql" else sqlite_insert
    stmt = insert(EmbedderHealth).values(**values)
    stmt = stmt.on_conflict_do_update(
        index_elements=[EmbedderHealth.url],
        set_={col: stmt.excluded[col] for col in _UPSERT_COLS},
    )
    await session.execute(stmt)


async def list_all(session: AsyncSession) -> list[EmbedderHealth]:
    """Return every embedder_health row (today: at most one; a future embedder pool: many)."""
    return list((await session.scalars(select(EmbedderHealth))).all())


async def get_by_url(session: AsyncSession, url: str) -> EmbedderHealth | None:
    """Return the row for *url*, or None if never probed."""
    return await session.get(EmbedderHealth, url)


async def prune_urls_not_in(session: AsyncSession, keep_urls: set[str]) -> None:
    """Delete every row whose url is NOT in *keep_urls*. Keeps the table
    in sync with the currently configured N-endpoint set so a removed or changed
    endpoint doesn't leave a stale row behind. An empty *keep_urls* deletes every
    row (nothing configured -- nothing is worth keeping). Supersedes the single-
    embedder delete_other_urls(keep_url=...); same DELETE-by-exclusion mechanism,
    now parameterized over a set instead of one value."""
    await session.execute(delete(EmbedderHealth).where(EmbedderHealth.url.notin_(keep_urls)))


async def claim_unhealthy_alert(session: AsyncSession, url: str, bucket: str) -> bool:
    """Atomically claim *bucket*'s unhealthy-alert throttle window for *url*.

    UPDATE ... WHERE lastAlertBucket IS NULL OR != bucket (mirrors budget_alerts/
    spend_anomaly's INSERT ON CONFLICT DO NOTHING dedupe idiom, adapted to an
    UPDATE since the row already exists, keyed by url). A concurrent blue/green
    color racing the same tick sees rowcount 0 and knows to skip sending, so the
    alert fires at most once per throttle window. Commit this before sending —
    the claim, not the send, must be exactly-once.
    """
    result = await session.execute(
        update(EmbedderHealth)
        .where(
            EmbedderHealth.url == url,
            or_(EmbedderHealth.lastAlertBucket.is_(None), EmbedderHealth.lastAlertBucket != bucket),
        )
        .values(lastAlertBucket=bucket, lastAlertedStatus="unhealthy")
    )
    return (cast(CursorResult[Any], result).rowcount or 0) == 1


async def claim_recovery(session: AsyncSession, url: str, *, now: str | None = None) -> bool:
    """Atomically claim the unhealthy->ok recovery transition for *url*.

    UPDATE ... WHERE lastAlertedStatus == "unhealthy" — a concurrent color
    racing the same tick sees rowcount 0. Returns False when the row was never
    in the alerted-unhealthy state (nothing to recover from). On a successful
    claim also increments ``recoveries`` and stamps ``lastRecoveryAt``.
    From the gateway's vantage point this transition **is** the
    sidecar-restart signal. *now* (ISO string, default clock.now_iso()) is a
    keyword-only override so tests can pin time.
    """
    if now is None:
        now = clock.now_iso()
    result = await session.execute(
        update(EmbedderHealth)
        .where(EmbedderHealth.url == url, EmbedderHealth.lastAlertedStatus == "unhealthy")
        .values(
            lastAlertedStatus="ok",
            recoveries=EmbedderHealth.recoveries + 1,
            lastRecoveryAt=now,
        )
    )
    return (cast(CursorResult[Any], result).rowcount or 0) == 1


@dataclass(frozen=True, slots=True)
class AlertState:
    """The alert dedupe state of one row, as it stood before a claim."""

    status: str | None
    recoveries: int
    last_recovery_at: str | None


async def alert_state(session: AsyncSession, url: str) -> AlertState | None:
    """Read the alert dedupe state of *url* from the database, or None when it has no row."""
    row = (
        await session.execute(
            select(
                EmbedderHealth.lastAlertedStatus,
                EmbedderHealth.recoveries,
                EmbedderHealth.lastRecoveryAt,
            ).where(EmbedderHealth.url == url)
        )
    ).one_or_none()
    return None if row is None else AlertState(*row)


async def release_unhealthy_alert(
    session: AsyncSession, url: str, bucket: str, *, status: str | None
) -> bool:
    """Undo a ``claim_unhealthy_alert`` of *bucket* whose event was not recorded.

    Clears the bucket and puts ``lastAlertedStatus`` back to *status*, the value before the claim.
    It applies only while the row still shows that claim: the same bucket and the status
    ``unhealthy``. A later claim of another bucket, or a recovery, stays untouched.
    """
    result = await session.execute(
        update(EmbedderHealth)
        .where(
            EmbedderHealth.url == url,
            EmbedderHealth.lastAlertBucket == bucket,
            EmbedderHealth.lastAlertedStatus == "unhealthy",
        )
        .values(lastAlertBucket=None, lastAlertedStatus=status)
    )
    return (cast(CursorResult[Any], result).rowcount or 0) == 1


async def release_recovery(
    session: AsyncSession, url: str, *, recoveries: int, last_recovery_at: str | None
) -> bool:
    """Undo a ``claim_recovery`` whose event was not recorded.

    *recoveries* and *last_recovery_at* are the values before the claim. The row goes back to the
    alerted-unhealthy state. It applies only while the row still shows that claim: the status
    ``ok`` and ``recoveries`` one above *recoveries*.
    """
    result = await session.execute(
        update(EmbedderHealth)
        .where(
            EmbedderHealth.url == url,
            EmbedderHealth.lastAlertedStatus == "ok",
            EmbedderHealth.recoveries == recoveries + 1,
        )
        .values(
            lastAlertedStatus="unhealthy", recoveries=recoveries, lastRecoveryAt=last_recovery_at
        )
    )
    return (cast(CursorResult[Any], result).rowcount or 0) == 1
