"""The service's own loops: the ones the gateway used to run on memory's behalf.

Three of them. The injection-event sweep first prunes the recall-query text past the shorter of the
event and capture windows, then prunes ``memory_injection_event`` past its retention window. Both
prunes skip the events that the ``event_retention_hold`` of an add-on keeps. The
embedder health sampler probes every configured embedder and records the verdict. The dimension
probe is not a worker: every role runs it, because ``/healthz`` must report whether the embedder's
vector width matches the stored ``vector(384)`` column whichever half of the service a process
serves.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Final

from sqlalchemy import ColumnElement
from sqlalchemy.ext.asyncio import AsyncSession

from .clients.embedder_client import (
    EmbedderEndpointConfig,
    effective_embedder_endpoints,
    probe_embedder_health,
    push_reranker_enabled,
    stored_reranker_enabled,
)
from .observability.embedder_health_alert import evaluate_embedder_alert
from .repositories import (
    embedder_health,
    injection_event,
    memory_injection_query,
)
from .shared import extensions
from .shared.platform.clock import now_iso
from .shared.platform.engine import get_memory_sessionmaker
from .shared.platform.logs import logger
from .shared.platform.periodic import run_periodic, start_periodic, stop_periodic
from .shared.platform.vector_type import VECTOR_DIM
from .shared.runtime_config import (
    effective_injection_event_sweep_interval_sec,
    get_settings as memory_env_settings,
)
from .shared.knob_store import ensure_loaded, knob_snapshot, knobs_loaded

SWEEP_LABEL: Final = "MemoryInjectionEventSweeper"
SAMPLER_LABEL: Final = "EmbedderHealthSampler"
DIM_PROBE_LABEL: Final = "MemoryEmbedderDimProbe"

_SWEEP_BATCH: Final = 1000
_DIM_PROBE_INTERVAL_SEC: Final = 60.0

_sweep_task: asyncio.Task[None] | None = None
_sampler_task: asyncio.Task[None] | None = None
_dim_task: asyncio.Task[None] | None = None


@dataclass(frozen=True, slots=True)
class EmbedderDim:
    """What the configured embedders report against the width the schema stores. ``ok`` is None
    while no embedder has answered (nothing configured, or all unreachable): an unknown is not a
    mismatch, so it never degrades ``/healthz``."""

    expected: int
    actual: int | None
    ok: bool | None

    def to_wire(self) -> dict[str, int | bool | None]:
        return {"expected": self.expected, "actual": self.actual, "ok": self.ok}


_embedder_dim = EmbedderDim(VECTOR_DIM, None, None)


def current_embedder_dim() -> EmbedderDim:
    return _embedder_dim


def reset_embedder_dim() -> None:
    global _embedder_dim
    _embedder_dim = EmbedderDim(VECTOR_DIM, None, None)


async def probe_embedder_dim() -> EmbedderDim:
    """Ask every configured embedder its width and record the verdict. Never raises."""
    global _embedder_dim
    answers = [
        dim
        for endpoint in effective_embedder_endpoints()
        if isinstance(
            dim := (await probe_embedder_health(endpoint.url, endpoint.auth_token))["dim"], int
        )
    ]
    verdict = EmbedderDim(
        VECTOR_DIM,
        answers[0] if answers else None,
        all(dim == VECTOR_DIM for dim in answers) if answers else None,
    )
    if verdict.ok is False:
        logger.error(
            f"[memory] EMBEDDER DIM MISMATCH: an embedder reports a width other than "
            f"{VECTOR_DIM}; vectors from it cannot be stored, dense recall degrades to "
            f"lexical/concept"
        )
    _embedder_dim = verdict
    return verdict


def _cutoff_iso(days: int) -> str:
    return (datetime.now(UTC) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def _knob_days(name: str) -> int | None:
    """A stored retention window, or None while the knob cache is cold or the value is no
    positive int: a cold cache serves defaults, not what the admin chose."""
    if not knobs_loaded():
        return None
    days = knob_snapshot()[name]
    return days if type(days) is int and days >= 1 else None


async def _prune_batched(delete: Callable[..., Awaitable[int]], *args: Any, **kwargs: Any) -> int:
    """Drain one retention delete in bounded batches, one commit per batch so an interrupted
    tick keeps its progress; return the rows removed."""
    total = 0
    for _ in range(memory_env_settings().periodic_prune_max_batches_per_tick):
        async with get_memory_sessionmaker()() as session:
            deleted = await delete(session, *args, limit=_SWEEP_BATCH, **kwargs)
            await session.commit()
        total += deleted
        if deleted < _SWEEP_BATCH:
            break
    return total


async def _prune_recall_queries(keep: ColumnElement[bool] | None = None) -> None:
    """Expire recall-query text at the shorter of the event and capture windows: it is user
    content, so it outlives neither the event it describes nor the turns it was recalled for.
    The query of an event that *keep* holds stays.
    Skipped while the knob cache is cold, since the defaults may be shorter than the admin's
    choice; the next tick prunes."""
    event_days = _knob_days("memoryInjectionEventRetentionDays")
    capture_days = _knob_days("memoryCaptureRetentionDays")
    if event_days is None or capture_days is None:
        logger.debug(f"[{SWEEP_LABEL}] recall query prune skipped: retention knobs not usable")
        return
    expired = await _prune_batched(
        memory_injection_query.delete_older_than,
        before_iso=_cutoff_iso(min(event_days, capture_days)),
        keep=keep,
    )
    logger.debug(f"[{SWEEP_LABEL}] expired {expired} recall query rows")


async def _sweep_injection_events() -> None:
    # Loaded first so both windows see the admin's values; a failed load keeps the cache cold and
    # both prunes skip.
    await ensure_loaded()
    hold = extensions.get_event_retention_hold()
    try:
        keep = None if hold is None else await hold()
    except Exception as exc:  # noqa: BLE001 — an unknown hold must delete nothing
        logger.warn(f"[{SWEEP_LABEL}] event retention hold failed {type(exc).__name__}")
        return
    try:
        await _prune_recall_queries(keep)
    except Exception as exc:  # noqa: BLE001 — a prune fault must not stop the sweep
        logger.warn(f"[{SWEEP_LABEL}] recall query prune failed {type(exc).__name__}")
    if (event_days := _knob_days("memoryInjectionEventRetentionDays")) is None:
        # A cold cache is a passing state. A stored value that is not usable needs an operator.
        log = logger.warn if knobs_loaded() else logger.debug
        log(f"[{SWEEP_LABEL}] event prune skipped: the retention window is not usable")
        return
    await _prune_batched(injection_event.delete_old, _cutoff_iso(event_days), keep=keep)


async def _reconcile_reranker(endpoint: EmbedderEndpointConfig, reported: object) -> None:
    """Re-push the stored reranker switch to *endpoint* when it reports another state, which is what
    a restarted embedder does. An untouched row, or a healthz without the field (an older embedder),
    pushes nothing. Never raises."""
    try:
        if (
            type(reported) is bool
            and (stored := stored_reranker_enabled()) is not None
            and stored != reported
        ):
            # No settings push lock here: a stale read can land after a newer settings push. The
            # next tick corrects it.
            await push_reranker_enabled(stored, endpoints=(endpoint,))
    except Exception as exc:  # noqa: BLE001 — a reconcile fault must not stop the sampler
        logger.warn(f"[{SAMPLER_LABEL}] reranker reconcile failed {type(exc).__name__}")


async def _alert_on_health(
    session: AsyncSession,
    endpoint: EmbedderEndpointConfig,
    health: dict[str, Any],
    *,
    failures: int,
    checked_at: str,
) -> None:
    """Record the alert that the committed probe row calls for. Never raises: one endpoint's
    alert fault must not stop the next endpoint. The log line holds the exception type only,
    because the message can echo the endpoint URL."""
    try:
        await evaluate_embedder_alert(
            session,
            url=endpoint.url,
            status=health["status"],
            consecutive_failures=failures,
            last_error=health["lastError"],
            checked_at=checked_at,
            embedder_state=health.get("embedderState"),
        )
    except Exception as exc:  # noqa: BLE001 — an alert fault must not stop the sampler
        await session.rollback()
        logger.warn(f"[{SAMPLER_LABEL}] alert evaluation failed {type(exc).__name__}")


async def _sample_embedders() -> None:
    endpoints = effective_embedder_endpoints()
    async with get_memory_sessionmaker()() as session:
        for endpoint in endpoints:
            health = await probe_embedder_health(endpoint.url, endpoint.auth_token)
            prior = await embedder_health.get_by_url(session, endpoint.url)
            # A disabled embedder is a deliberate setup. The probe reports it as "disabled", not
            # "unhealthy", so it counts no failure and never alerts.
            failures = (
                (prior.consecutiveFailures + 1 if prior and prior.status == "unhealthy" else 1)
                if health["status"] == "unhealthy"
                else 0
            )
            checked_at = now_iso()
            await embedder_health.upsert_by_url(
                session,
                url=endpoint.url,
                status=health["status"],
                latency_ms=health["latencyMs"],
                model=health["model"],
                dim=health["dim"],
                reranker=health["reranker"],
                reranker_model=health.get("rerankerModel"),
                version=health["version"],
                checked_at=checked_at,
                last_error=health["lastError"],
                consecutive_failures=failures,
            )
            await session.commit()
            await _alert_on_health(
                session, endpoint, health, failures=failures, checked_at=checked_at
            )
            await _reconcile_reranker(endpoint, health.get("rerankerEnabled"))
        await embedder_health.prune_urls_not_in(session, keep_urls={ep.url for ep in endpoints})
        await session.commit()


def start_injection_event_sweep() -> None:
    global _sweep_task
    if effective_injection_event_sweep_interval_sec() <= 0:
        return
    loop = run_periodic(
        _sweep_injection_events, effective_injection_event_sweep_interval_sec, label=SWEEP_LABEL
    )
    _sweep_task = start_periodic(_sweep_task, loop, start_log=f"[{SWEEP_LABEL}] sweep started")


async def stop_injection_event_sweep() -> None:
    global _sweep_task
    await stop_periodic(_sweep_task)
    _sweep_task = None


def start_embedder_health_sampler() -> None:
    global _sampler_task
    if (interval := memory_env_settings().embedder_health_sample_interval_sec) <= 0:
        return
    loop = run_periodic(_sample_embedders, lambda: interval, label=SAMPLER_LABEL)
    _sampler_task = start_periodic(
        _sampler_task, loop, start_log=f"[{SAMPLER_LABEL}] sampler started"
    )


async def stop_embedder_health_sampler() -> None:
    global _sampler_task
    await stop_periodic(_sampler_task)
    _sampler_task = None


def start_embedder_dim_probe() -> None:
    global _dim_task
    loop = run_periodic(
        probe_embedder_dim,
        lambda: _DIM_PROBE_INTERVAL_SEC,
        label=DIM_PROBE_LABEL,
        initial_delay=0.0,
    )
    _dim_task = start_periodic(_dim_task, loop, start_log=f"[{DIM_PROBE_LABEL}] probe started")


async def stop_embedder_dim_probe() -> None:
    global _dim_task
    await stop_periodic(_dim_task)
    _dim_task = None
