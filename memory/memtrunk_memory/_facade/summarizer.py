"""Summarizer providers, key resolution and chain config."""

from __future__ import annotations

from ..ingestion.llm_endpoint_status import (
    NO_ENDPOINT_WARNING,
    LLMEndpointStatus,
    endpoint_key_storage_configured,
    llm_endpoint_status,
    seal_legacy_endpoint_keys,
)
from ..ingestion.summarizer import (
    SUPPORTED_SUMMARIZER_PROVIDERS,
    effective_digest_chunk_chars,
    effective_digest_pitfall_enabled,
    effective_known_facts_max_chars,
    effective_summarizer_provider,
    probe_api_summarizer,
    protocol_for_provider,
)
from ..ingestion.summarizer_resolution import (
    adjudication_available_for,
    llm_summarizer_available_for,
    resolve_summarizer_key_source,
)
from ..repositories.summarizer_config import (
    EndpointKeyRequired,
    InvalidCandidateIdentity,
    StaleChainVersion,
    get_candidate_raw as get_summarizer_candidate_raw,
    get_chain as get_summarizer_chain,
    get_chain_raw as get_summarizer_chain_raw,
    list_for_user as list_summarizer_configs_for_user,
    list_unmaterialised as list_unmaterialised_summarizer_rows,
    materialise_row as materialise_summarizer_row,
    upsert_chain as upsert_summarizer_chain,
)
from ..shared.endpoint_cipher import EndpointCipherUnavailable


__all__: list[str] = [
    "NO_ENDPOINT_WARNING",
    "SUPPORTED_SUMMARIZER_PROVIDERS",
    "EndpointCipherUnavailable",
    "EndpointKeyRequired",
    "InvalidCandidateIdentity",
    "LLMEndpointStatus",
    "StaleChainVersion",
    "adjudication_available_for",
    "effective_digest_chunk_chars",
    "effective_digest_pitfall_enabled",
    "effective_known_facts_max_chars",
    "effective_summarizer_provider",
    "endpoint_key_storage_configured",
    "get_summarizer_candidate_raw",
    "get_summarizer_chain",
    "get_summarizer_chain_raw",
    "list_summarizer_configs_for_user",
    "list_unmaterialised_summarizer_rows",
    "llm_endpoint_status",
    "llm_summarizer_available_for",
    "materialise_summarizer_row",
    "probe_api_summarizer",
    "protocol_for_provider",
    "resolve_summarizer_key_source",
    "seal_legacy_endpoint_keys",
    "upsert_summarizer_chain",
]
