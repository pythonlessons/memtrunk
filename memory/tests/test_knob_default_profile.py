"""A fresh install resolves each profile knob to its shipped target, and a stored row still wins."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import pytest

from memtrunk_memory.admin.envelope import MemoryActor
from memtrunk_memory.admin.reads import resolve_subject
from memtrunk_memory.clients.embedder_client import effective_reranker_provider
from memtrunk_memory.ingestion.adjudicator import DAILY_LLM_SPEND_CAP_USD
from memtrunk_memory.ingestion.agent_report import enabled as agent_report_enabled
from memtrunk_memory.ingestion.consolidation import (
    _QUEUE_DEFAULTS,
    memory_consolidation_enabled,
    synthesis_enabled,
)
from memtrunk_memory.ingestion.dedup_sweep import sweep_enabled
from memtrunk_memory.ingestion.enrichment import effective_throttle_ms, memory_enrichment_enabled
from memtrunk_memory.ingestion.summarizer import effective_digest_pitfall_enabled
from memtrunk_memory.injection.injection import (
    effective_injection_max_chars,
    memory_injection_enabled,
)
from memtrunk_memory.injection.loop_reading import loop_reading_enabled, mechanism_note_in_system
from memtrunk_memory.retrieval.recall import (
    effective_access_weight,
    effective_recall_candidates,
    effective_recall_k,
)
from memtrunk_memory.retrieval.rerank import effective_rerank_max_chars
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.agent_memory import server_agent_memory_values
from memtrunk_memory.shared.chunking import chunking_enabled
from memtrunk_memory.shared.knob_defaults import MEMORY_ENV_SEEDED, MEMORY_KNOB_DEFAULTS
from memtrunk_memory.shared.runtime_config import (
    MEMORY_RETENTION_DAYS_MAX,
    effective_recall_deadline_ms,
    low_confidence_floor_default,
    server_settings,
)
from memtrunk_memory.shared.settings import MemorySettings
from tests.settings_support import reset_settings_caches

SNAPSHOT_TARGETS: dict[str, Any] = {
    "memoryEnrichmentEnabled": True,
    "memoryEnrichmentThrottleMs": 200,
    "memoryEnrichmentIntervalSec": 10,
    "memorySweepEveryNTicks": 360,
    "memoryChunkingEnabled": True,
    "memoryRetentionDays": 36500,
    "memoryInjectionEnabled": True,
    "memoryConsolidationIntervalSec": 500,
    "memoryLedgerEnabled": True,
    "memoryProjectSharingEnabled": True,
    "consolidationBatchSize": 64,
    "consolidationMaxConcurrency": 5,
    "consolidationLookahead": 1,
    "consolidationStatementTimeoutMs": 60000,
    "memoryConsolidationEnabled": True,
    "memoryLoopReadingEnabled": False,
    "memoryMechanismNoteInSystem": True,
    "memoryAdminAccess": True,
    "memoryLowConfidenceFloor": 0.001,
    "memoryAbstainEnabled": False,
    "consolidationItemDeadlineMaxSec": 2400,
    "consolidationClaimLeaseSec": 900,
    "dailyDigestSpendCapUsd": 100.0,
}
SNAPSHOT_OLD_VALUES: dict[str, Any] = {
    "memoryEnrichmentEnabled": False,
    "memoryEnrichmentThrottleMs": 0,
    "memoryEnrichmentIntervalSec": 60,
    "memorySweepEveryNTicks": 60,
    "memoryChunkingEnabled": False,
    "memoryRetentionDays": 30,
    "memoryInjectionEnabled": False,
    "memoryConsolidationIntervalSec": 300,
    "memoryLedgerEnabled": False,
    "memoryProjectSharingEnabled": False,
    "consolidationBatchSize": 40,
    "consolidationMaxConcurrency": 3,
    "consolidationLookahead": 4,
    "consolidationStatementTimeoutMs": 30000,
    "memoryConsolidationEnabled": False,
    "memoryLoopReadingEnabled": True,
    "memoryMechanismNoteInSystem": False,
    "memoryAdminAccess": False,
    "memoryLowConfidenceFloor": 0.3,
    "memoryAbstainEnabled": True,
    "consolidationItemDeadlineMaxSec": 7200,
    "consolidationClaimLeaseSec": 2400,
    "dailyDigestSpendCapUsd": 5.0,
}
TRI_STATE_TARGETS: dict[str, tuple[Callable[[], Any], Any]] = {
    "memoryRecallDeadlineMs": (effective_recall_deadline_ms, 6000),
    "memoryAgentReportedEnabled": (agent_report_enabled, True),
    "memoryDigestPitfallEnabled": (effective_digest_pitfall_enabled, True),
    "memoryDedupSweepEnabled": (sweep_enabled, True),
    "memorySynthesisEnabled": (synthesis_enabled, True),
    "memoryInjectionMaxChars": (effective_injection_max_chars, 8000),
    "memoryAccessWeight": (effective_access_weight, 0.0),
    "memoryRerankerEnabled": (effective_reranker_provider, "none"),
    "memoryRerankMaxChars": (effective_rerank_max_chars, 250),
    "memoryRecallCandidates": (effective_recall_candidates, 150),
    "memoryRecallK": (effective_recall_k, 150),
}
TRI_STATE_OLD_VALUES: dict[str, Any] = {
    "memoryRecallDeadlineMs": 0,
    "memoryAgentReportedEnabled": False,
    "memoryDigestPitfallEnabled": False,
    "memoryDedupSweepEnabled": False,
    "memorySynthesisEnabled": False,
    "memoryRerankerEnabled": True,
    "memoryRerankMaxChars": 1000,
    "memoryRecallCandidates": 50,
    "memoryRecallK": 15,
}
TRI_STATE_OLD_READS: dict[str, Any] = {"memoryRerankerEnabled": "remote"}


@pytest.fixture(autouse=True)
def _env_free_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Drop every ambient env var that feeds a settings field, so only code defaults remain."""
    fields = {name.lower() for name in MemorySettings.model_fields}
    for name in [name for name in os.environ if name.lower() in fields]:
        monkeypatch.delenv(name)
    reset_settings_caches()


def _load(stored: dict[str, Any]) -> None:
    knob_store._cache = stored
    knob_store._normalized_cache = None


@pytest.mark.parametrize(
    "key", [*SNAPSHOT_TARGETS, *TRI_STATE_TARGETS], ids=[*SNAPSHOT_TARGETS, *TRI_STATE_TARGETS]
)
def test_fresh_install_profile_matches_targets(key: str) -> None:
    _load({})
    snapshot = knob_store.knob_snapshot()
    if key in SNAPSHOT_TARGETS:
        assert snapshot[key] == SNAPSHOT_TARGETS[key]
        assert type(snapshot[key]) is type(SNAPSHOT_TARGETS[key])
        return
    reader, target = TRI_STATE_TARGETS[key]
    assert snapshot[key] is None
    assert reader() == target
    assert type(reader()) is type(target)


def test_agent_memory_values_read_the_settings_field() -> None:
    _load({})
    assert server_agent_memory_values()[0] is True
    _load({"memoryAgentReportedEnabled": False})
    assert server_agent_memory_values()[0] is False


@pytest.mark.parametrize("key", [*SNAPSHOT_OLD_VALUES, *TRI_STATE_OLD_VALUES])
def test_stored_row_overrides_each_changed_default(key: str) -> None:
    old = (SNAPSHOT_OLD_VALUES | TRI_STATE_OLD_VALUES)[key]
    _load({key: old})
    assert knob_store.knob_snapshot()[key] == old
    if key in TRI_STATE_TARGETS:
        assert TRI_STATE_TARGETS[key][0]() == TRI_STATE_OLD_READS.get(key, old)


def test_env_seeded_literals_mirror_settings_fields() -> None:
    mismatched = {
        key: (MEMORY_KNOB_DEFAULTS[key], MemorySettings.model_fields[field].default)
        for key, field in MEMORY_ENV_SEEDED.items()
        if MEMORY_KNOB_DEFAULTS[key] != MemorySettings.model_fields[field].default
    }
    assert not mismatched


def test_queue_fallbacks_mirror_knob_defaults() -> None:
    mismatched = {
        key: (value, MEMORY_KNOB_DEFAULTS[key])
        for key, value in _QUEUE_DEFAULTS.items()
        if key in MEMORY_KNOB_DEFAULTS and float(value) != float(MEMORY_KNOB_DEFAULTS[key])
    }
    assert not mismatched


@pytest.mark.parametrize(
    "key",
    ["consolidationItemDeadlineMaxSec", "consolidationClaimLeaseSec", "dailyDigestSpendCapUsd"],
)
def test_queue_fallbacks_carry_the_profile_values(key: str) -> None:
    assert float(_QUEUE_DEFAULTS[key]) == float(SNAPSHOT_TARGETS[key])


def test_spend_cap_constant_mirrors_the_knob_default() -> None:
    assert DAILY_LLM_SPEND_CAP_USD == MEMORY_KNOB_DEFAULTS["dailyDigestSpendCapUsd"] == 100.0


def test_retention_default_passes_the_sweep_bound() -> None:
    assert 1 <= MEMORY_KNOB_DEFAULTS["memoryRetentionDays"] <= MEMORY_RETENTION_DAYS_MAX


@pytest.mark.parametrize(
    "key", [*TRI_STATE_OLD_VALUES, "memoryInjectionMaxChars", "memoryAccessWeight"]
)
def test_tri_state_keys_stay_none(key: str) -> None:
    assert MEMORY_KNOB_DEFAULTS[key] is None


def test_consolidation_is_on_after_a_load_and_closed_on_a_cold_cache() -> None:
    assert not knob_store.knobs_loaded()
    assert memory_consolidation_enabled() is False
    _load({})
    assert knob_store.knob_snapshot()["memoryConsolidationEnabled"] is True
    assert memory_consolidation_enabled() is True


def test_fresh_install_readers_resolve_the_new_defaults() -> None:
    _load({})
    assert memory_injection_enabled() is True
    assert memory_enrichment_enabled() is True
    assert chunking_enabled() is True
    assert effective_throttle_ms() == 200
    assert server_settings()["memoryAbstainEnabled"] is False
    assert low_confidence_floor_default() == 0.001
    assert server_settings()["memoryLowConfidenceFloor"] == 0.001
    assert loop_reading_enabled() is False
    assert mechanism_note_in_system() is True
    assert effective_reranker_provider() == "none"


def test_cold_cache_closes_the_gate_readers_with_the_real_defaults() -> None:
    assert not knob_store.knobs_loaded()
    assert memory_injection_enabled() is False
    assert memory_enrichment_enabled() is False
    assert chunking_enabled() is False


def _admin_actor() -> MemoryActor:
    return MemoryActor(
        user_id="admin",
        role="master_admin",
        auth_enabled=True,
        can_read_all=True,
        is_master_admin=True,
        read_only=False,
        impersonating=False,
    )


def test_admin_access_is_honoured_after_a_load_and_closed_on_a_cold_cache() -> None:
    assert not knob_store.knobs_loaded()
    assert resolve_subject(_admin_actor(), "someone") == "admin"
    _load({})
    assert resolve_subject(_admin_actor(), "someone") == "someone"
    _load({"memoryAdminAccess": False})
    assert resolve_subject(_admin_actor(), "someone") == "admin"
