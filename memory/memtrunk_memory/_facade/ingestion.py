"""Ingestion: enrichment, consolidation, dedup sweep, adjudication, agent report, the consolidation queue and embed-worker state."""

from __future__ import annotations

from ..ingestion.adjudicator import (
    adjudicator_enabled,
    effective_adjudicator_confidence_bar,
    effective_dedup_candidate_floor,
    effective_semantic_duplicate_ceiling,
)
from ..ingestion.agent_report import effective_daily_digest_cap_usd, enabled as agent_report_enabled
from ..ingestion.consolidation import (
    effective_claim_lease_sec,
    effective_consolidation_window_chars,
    effective_decay_access_grace_days,
    effective_decay_every_n_ticks,
    effective_heartbeat_cutoff_sec,
    effective_known_facts_k,
    fact_quality_gate_enabled,
    known_facts_enabled,
    synthesis_enabled,
)
from ..ingestion.dedup_sweep import (
    effective_sweep_max_clusters,
    effective_sweep_spend_cap_usd,
    run_dedup_sweep,
    sweep_enabled,
)
from ..ingestion.direct_ingest import (
    DirectIngestConsentError,
    DirectIngestValidationError,
    execute_service_ingest,
    ingest_memory_turns,
    remember_durable_memory,
)
from ..ingestion.enrichment import (
    effective_live_share_pct,
    effective_live_window_sec,
    effective_min_content_chars,
    effective_reembed_stall_warn_ticks,
    effective_throttle_ms,
)
from ..ingestion.enrichment_backlog_cache import get_enrichment_backlog
from ..ingestion.ingest_plan import effective_dedup_candidates_per_fact
from ..observability.injection_signal_worker import effective_injection_signal_batch_size
from ..repositories.consolidation_jobs import (
    consolidation_gate_health,
    list_dead as consolidation_list_dead,
    list_stale_claimed as consolidation_list_stale_claimed,
    requeue as consolidation_requeue,
    status_counts as consolidation_status_counts,
)
from ..repositories.embed_worker_state import (
    ENRICHMENT_WORKER_NAME,
    get_state as get_embed_worker_state,
)
from ..repositories.embedder_health import (
    claim_recovery as embedder_health_claim_recovery,
    claim_unhealthy_alert as embedder_health_claim_unhealthy_alert,
    get_by_url as embedder_health_get_by_url,
    list_all as embedder_health_list_all,
    prune_urls_not_in as embedder_health_prune_urls_not_in,
    upsert_by_url as embedder_health_upsert_by_url,
)
from ..shared.memory_service_wire import IngestServiceRequest, IngestServiceResponse


__all__: list[str] = [
    "ENRICHMENT_WORKER_NAME",
    "DirectIngestConsentError",
    "DirectIngestValidationError",
    "IngestServiceRequest",
    "IngestServiceResponse",
    "adjudicator_enabled",
    "agent_report_enabled",
    "consolidation_gate_health",
    "consolidation_list_dead",
    "consolidation_list_stale_claimed",
    "consolidation_requeue",
    "consolidation_status_counts",
    "effective_adjudicator_confidence_bar",
    "effective_claim_lease_sec",
    "effective_consolidation_window_chars",
    "effective_daily_digest_cap_usd",
    "effective_decay_access_grace_days",
    "effective_decay_every_n_ticks",
    "effective_dedup_candidate_floor",
    "effective_dedup_candidates_per_fact",
    "effective_heartbeat_cutoff_sec",
    "effective_injection_signal_batch_size",
    "effective_known_facts_k",
    "effective_live_share_pct",
    "effective_live_window_sec",
    "effective_min_content_chars",
    "effective_reembed_stall_warn_ticks",
    "effective_semantic_duplicate_ceiling",
    "effective_sweep_max_clusters",
    "effective_sweep_spend_cap_usd",
    "effective_throttle_ms",
    "embedder_health_claim_recovery",
    "embedder_health_claim_unhealthy_alert",
    "embedder_health_get_by_url",
    "embedder_health_list_all",
    "embedder_health_prune_urls_not_in",
    "embedder_health_upsert_by_url",
    "execute_service_ingest",
    "fact_quality_gate_enabled",
    "get_embed_worker_state",
    "get_enrichment_backlog",
    "ingest_memory_turns",
    "known_facts_enabled",
    "remember_durable_memory",
    "run_dedup_sweep",
    "sweep_enabled",
    "synthesis_enabled",
]
