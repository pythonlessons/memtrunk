"""A cold or failed knob load serves the gate keys closed, whatever their code default is."""

from __future__ import annotations

from typing import Any

import pytest

from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.settings import get_memory_settings

LITERAL_GATES = (
    "memoryInjectionEnabled",
    "memoryEnrichmentEnabled",
    "memoryConsolidationEnabled",
    "memoryProjectSharingEnabled",
    "memoryChunkingEnabled",
    "memoryAdminAccess",
)
TRI_STATE_GATES = (
    "memoryAgentReportedEnabled",
    "memoryDedupSweepEnabled",
    "memorySynthesisEnabled",
    "memoryDigestPitfallEnabled",
    "memoryRecallRawTurnsEnabled",
    "memoryAgentReportedRecallEnabled",
)
ENV_SEEDED_GATE = "memoryLedgerEnabled"
ALL_GATES = (*LITERAL_GATES, *TRI_STATE_GATES, ENV_SEEDED_GATE)


@pytest.fixture
def gates_default_on(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in LITERAL_GATES:
        monkeypatch.setitem(knob_store.MEMORY_KNOB_DEFAULTS, key, True)
    monkeypatch.setattr(get_memory_settings(), "memory_ledger_enabled", True)


def _load(stored: dict[str, Any]) -> None:
    knob_store._cache = stored
    knob_store._normalized_cache = None


def _gates(snapshot: dict[str, Any]) -> dict[str, Any]:
    return {key: snapshot[key] for key in ALL_GATES}


def test_cold_cache_serves_gates_closed(gates_default_on: None) -> None:
    assert not knob_store.knobs_loaded()
    assert _gates(knob_store.knob_snapshot()) == dict.fromkeys(ALL_GATES, False)


def test_cold_cache_serves_env_seeded_ledger_closed(gates_default_on: None) -> None:
    assert knob_store._default_knobs()[ENV_SEEDED_GATE] is True
    assert knob_store.knob_snapshot()[ENV_SEEDED_GATE] is False


def test_cold_cache_keeps_other_defaults(gates_default_on: None) -> None:
    snapshot = knob_store.knob_snapshot()
    assert snapshot["memoryRetentionDays"] == knob_store.MEMORY_KNOB_DEFAULTS["memoryRetentionDays"]


def test_empty_table_serves_code_defaults(gates_default_on: None) -> None:
    _load({})
    snapshot = knob_store.knob_snapshot()
    assert all(snapshot[key] is True for key in (*LITERAL_GATES, ENV_SEEDED_GATE))
    assert all(snapshot[key] is None for key in TRI_STATE_GATES)


def test_stored_off_wins_after_load(gates_default_on: None) -> None:
    _load({"memoryInjectionEnabled": False, ENV_SEEDED_GATE: False})
    snapshot = knob_store.knob_snapshot()
    assert snapshot["memoryInjectionEnabled"] is False
    assert snapshot[ENV_SEEDED_GATE] is False
    _load({"memoryInjectionEnabled": True, ENV_SEEDED_GATE: True})
    snapshot = knob_store.knob_snapshot()
    assert snapshot["memoryInjectionEnabled"] is True
    assert snapshot[ENV_SEEDED_GATE] is True


def test_normalise_failure_serves_gates_closed(
    gates_default_on: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(_data: dict[str, Any]) -> dict[str, Any]:
        raise ValueError("boom")

    _load({})
    monkeypatch.setattr(knob_store, "_normalize", broken)
    assert _gates(knob_store.knob_snapshot()) == dict.fromkeys(ALL_GATES, False)
