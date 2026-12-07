"""Memory's state as the gateway's ``/metrics``, system-health and ``/health`` surfaces read it.

One batched read per scrape. Every field fails on its own: a failed read leaves that field None and
names the failure in ``errors``, so one unreachable table never blanks the others, and the caller
decides whether an absent field clears a gauge or skips a mirror.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Final, TypeVar

from ..shared.platform.engine import get_memory_sessionmaker
from ..repositories.consolidation_jobs import status_counts
from ..repositories.embed_worker_state import ENRICHMENT_WORKER_NAME, get_state
from ..repositories.embedder_health import list_all
from ..shared.platform.logs import safe_exc_text

_T = TypeVar("_T")

# The three embed series live in embed_worker_state, which the enrichment tick already upserts every
# cycle, so they are read from there rather than copied into a second store.
_EMBED_SERIES: Final = (
    ("memtrunk_memory_embed_rows_total", "rowsEmbedded"),
    ("memtrunk_memory_embed_batch_size", "batchSize"),
    ("memtrunk_memory_embed_rate_per_minute", "ratePerMin"),
)

_WORKER_LABELS: Final = frozenset(
    {
        "MemoryAgentReport",
        "MemoryEnrichment",
        "MemoryConsolidation",
        "MemoryInjectionSignalWorker",
        "MemoryUsefulnessSettlement",
        "MemoryInjectionEventSweeper",
    }
)
_WATCHDOG_LABEL: Final = "MemoryWorkerWatchdog"
_METRIC_MIRROR_LABEL: Final = "MemoryWorkerMetricMirror"


@dataclass(frozen=True, slots=True)
class EmbedderHealthSummary:
    """The embedder_health rows folded into the four values the system-health page shows; all None
    when no row exists yet."""

    recoveries: int | None
    last_recovery_at: str | None
    status: str | None
    last_checked_at: str | None


@dataclass(frozen=True, slots=True)
class MemoryObservability:
    consolidation_counts: dict[str, int] | None
    # series name -> value; a field the enrichment worker never wrote is omitted rather than zero
    embed_worker: dict[str, float] | None
    embedder_health: EmbedderHealthSummary | None
    errors: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class WorkerLabels:
    """Every heartbeat label a memory-worker process owns, for /health's per-process grouping."""

    role_labels: frozenset[str]
    watchdog_label: str


def worker_labels() -> WorkerLabels:
    return WorkerLabels(_WORKER_LABELS | {_WATCHDOG_LABEL, _METRIC_MIRROR_LABEL}, _WATCHDOG_LABEL)


async def _consolidation_counts() -> dict[str, int]:
    return await status_counts(get_memory_sessionmaker())


async def _embed_worker() -> dict[str, float]:
    state = await get_state(get_memory_sessionmaker(), ENRICHMENT_WORKER_NAME)
    if state is None:
        return {}
    return {
        series: float(value)
        for series, attr in _EMBED_SERIES
        if (value := getattr(state, attr, None)) is not None
    }


async def _embedder_health() -> EmbedderHealthSummary:
    async with get_memory_sessionmaker()() as session:
        rows = await list_all(session)
    if not rows:
        return EmbedderHealthSummary(None, None, None, None)
    latest = max(rows, key=lambda row: row.checkedAt)
    return EmbedderHealthSummary(
        sum(row.recoveries for row in rows),
        max((row.lastRecoveryAt for row in rows if row.lastRecoveryAt is not None), default=None),
        latest.status,
        latest.checkedAt,
    )


async def _guarded(
    name: str, read: Callable[[], Awaitable[_T]], errors: dict[str, str]
) -> _T | None:
    try:
        return await read()
    except Exception as exc:  # noqa: BLE001 — best-effort read, never break the scrape
        errors[name] = safe_exc_text(exc)
        return None


async def observe() -> MemoryObservability:
    errors: dict[str, str] = {}
    return MemoryObservability(
        await _guarded("consolidation_counts", _consolidation_counts, errors),
        await _guarded("embed_worker", _embed_worker, errors),
        await _guarded("embedder_health", _embedder_health, errors),
        errors,
    )
