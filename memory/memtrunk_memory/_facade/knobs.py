"""Knob registry, runtime config and project scope."""

from __future__ import annotations

from typing import Any

from ..shared.chunking import chunking_enabled, effective_knowledge_chunk_chars
from ..shared.content_filters import (
    classify_client_utility,
    classify_noise,
    strip_injected_context,
    without_skill_load_blocks,
)
from ..shared.doc_capture import (
    effective_doc_capture_max_doc_bytes,
    effective_doc_capture_max_docs_per_request,
)
from ..shared import knob_store
from ..shared.knob_store import ensure_loaded as ensure_knobs_loaded
from ..shared.knob_store import set_knobs as set_memory_settings
from ..shared.knob_registry import (
    INERT_GATE_EXITS,
    KNOBS_BY_KEY,
    KNOB_KEYS,
    OVERFETCH_EXIT_HINT,
    RECALL_K_EXIT_HINT,
    TEMPORAL_EXIT_HINT,
    TRI_STATE_KEYS,
)
from ..shared.project_scope import (
    deep_state_for_project,
    inject_state_for_project,
    is_ancestor_or_self,
    path_segments,
)
from ..shared.runtime_config import (
    MEMORY_RETENTION_DAYS_MAX,
    bool_setting,
    effective_injection_event_sweep_interval_sec,
    int_setting,
)
from ..shared.runtime_config import get_settings as memory_env_settings
from ..shared.text_scrub import scrub_secrets_text


def memory_settings_snapshot() -> dict[str, Any]:
    return knob_store.knob_snapshot()


def memory_service_port() -> int:
    return memory_env_settings().memory_service_port


def injection_event_sweep_interval_sec() -> int:
    return effective_injection_event_sweep_interval_sec()


def injection_event_retention_days() -> int:
    return int(knob_store.knob_snapshot()["memoryInjectionEventRetentionDays"])


__all__: list[str] = [
    "INERT_GATE_EXITS",
    "KNOBS_BY_KEY",
    "KNOB_KEYS",
    "MEMORY_RETENTION_DAYS_MAX",
    "OVERFETCH_EXIT_HINT",
    "RECALL_K_EXIT_HINT",
    "TEMPORAL_EXIT_HINT",
    "TRI_STATE_KEYS",
    "bool_setting",
    "chunking_enabled",
    "classify_client_utility",
    "classify_noise",
    "deep_state_for_project",
    "effective_doc_capture_max_doc_bytes",
    "effective_doc_capture_max_docs_per_request",
    "effective_knowledge_chunk_chars",
    "ensure_knobs_loaded",
    "inject_state_for_project",
    "injection_event_retention_days",
    "injection_event_sweep_interval_sec",
    "int_setting",
    "is_ancestor_or_self",
    "memory_env_settings",
    "memory_service_port",
    "memory_settings_snapshot",
    "path_segments",
    "scrub_secrets_text",
    "set_memory_settings",
    "strip_injected_context",
    "without_skill_load_blocks",
]
