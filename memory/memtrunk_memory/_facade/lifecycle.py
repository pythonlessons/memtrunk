"""Lifespan wiring: workers, wakes and warm-up."""

from __future__ import annotations

from ..clients.embedder_client import validate_embedder_dim, warm_models
from ..ingestion.agent_report import start_agent_report, stop_agent_report
from ..ingestion.consolidation import start_memory_consolidation, stop_memory_consolidation
from ..ingestion.enrichment import (
    memory_enrichment_enabled,
    register_enrichment_wake,
    start_memory_enrichment,
    stop_memory_enrichment,
)
from ..injection.injection import memory_injection_enabled
from ..injection.recall_injection import drain_pending_writes as drain_recall_pending_writes
from ..observability.injection_signal_worker import (
    start_memory_injection_signal_scan,
    stop_memory_injection_signal_scan,
)
from ..repositories.digest_spend import start_buffering as start_spend_buffering
from ..repositories.digest_spend import stop_buffering as stop_spend_buffering
from ..shared._recall_executor import ashutdown_recall_executor
from ..shared.platform.locks import acquire_memory_worker_lock, release_memory_worker_lock
from ..shared.platform.migrations import (
    ensure_memory_database,
    memory_current_revision,
    run_memory_migrations_upgrade_head,
)


__all__: list[str] = [
    "acquire_memory_worker_lock",
    "ashutdown_recall_executor",
    "drain_recall_pending_writes",
    "ensure_memory_database",
    "memory_current_revision",
    "memory_enrichment_enabled",
    "memory_injection_enabled",
    "register_enrichment_wake",
    "release_memory_worker_lock",
    "run_memory_migrations_upgrade_head",
    "start_agent_report",
    "start_memory_consolidation",
    "start_memory_enrichment",
    "start_memory_injection_signal_scan",
    "start_spend_buffering",
    "stop_agent_report",
    "stop_memory_consolidation",
    "stop_memory_enrichment",
    "stop_memory_injection_signal_scan",
    "stop_spend_buffering",
    "validate_embedder_dim",
    "warm_models",
]
