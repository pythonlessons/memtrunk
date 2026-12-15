"""The client-facing commands: an MCP server over stdio, lifecycle hooks and the hook installer.

  memtrunk mcp [--http | --url URL]            # MCP over stdio (local engine, or forwarded to a service)
  memtrunk hook capture-turn|consolidate|recall  # one coding-CLI lifecycle event, JSON on stdin
  memtrunk hooks install --client claude-code|cursor|codex|gemini

Every one of them drives the same seven MCP tools the HTTP ``/mcp`` route serves, so a turn a hook
captures, a session a hook queues and a memory a hook recalls are exactly what an MCP tool call
would have produced. Hooks are fail-open: a failure is one line on stderr and exit 0, never a
blocked coding CLI. In stdio mode stdout carries protocol messages only.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import importlib.util
import ipaddress
import json
import os
import re
import shlex
import sys
import time
import tomllib
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final, TextIO
from urllib.parse import urlsplit

import httpx
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import make_url

from . import local_service_client, mcp_server
from . import local_service_wire as service_wire
from .admin.mcp import LOCAL_REQUEST_PATH
from .api import (
    aclose_memory_http_clients,
    ashutdown_recall_executor,
    dispose_memory_engine,
    drain_recall_pending_writes,
    ensure_gateway_policy_loaded,
    ensure_knobs_loaded,
    get_memory_engine,
    get_memory_sessionmaker,
    init_memory_engine,
    memory_direct_database_url,
    memory_database_url,
    run_memory_migrations_upgrade_head,
    set_memory_settings,
)
from .ingestion.adjudicator import (
    _ADJUDICATION_MAX_TOKENS,
    _ADJUDICATOR_SYSTEM,
    _MIN_ADJUDICATION_COST_USD,
)
from .ingestion.consolidation import (
    _DIGEST_OUTPUT_TOKENS_ESTIMATE,
    _MIN_DIGEST_COST_USD,
    consolidation_work_due,
    llm_summarizer_available_for,
    release_own_claims,
    run_memory_consolidation_tick,
)
from .clients.embedder_client import drop_embedder, get_embedder
from .clients.embedding_cache import (  # noqa: F401
    embedding_cache_stats,
    reset_embedding_cache_stats,
)
from .clients.local_embedder import (
    LOCAL_MODEL_FILES,
    LOCAL_MODEL_SPEC,
    LocalEmbedder,
    LocalModelError,
    ensure_model,
    model_cached,
    resolve_cache_dir,
)
from .ingestion.enrichment import (
    _cascade_disabled_pairs,
    effective_min_content_chars,
    enrich_until_idle,
    memory_enrichment_enabled,
    reembed_batch,
)
from .ingestion.summarizer import normalize_provider_base_url, reset_summarizer_for_testing
from .ingestion.summarizer_resolution import LLM_DIGESTS_ONLY
from .injection.injection import build_recalled_memory_block_with_ids
from .shared.gate_scope import gate_refusal
from .shared.runtime_config import effective_recall_deadline_ms  # noqa: F401
from .repositories.fallback_summarizer import DEFAULT_DAILY_CAP_USD
from .repositories.session_memory import get_unenriched
from .repositories.stats import grouped_counts_without_hidden
from .shared._recall_executor import recall_threads_still_running, run_on_recall_executor
from .shared.llm_call_log import collect_calls as collect_summarizer_calls  # noqa: F401
from .shared.models import MemoryPrincipalProject, SessionMemory
from .shared.project_paths import canonical_project
from .shared.recall_timing import collect_stages as collect_recall_stages  # noqa: F401
from .shared.pricing_catalog import estimate_cost_with_registry
from .shared.selection_artifact import (
    ENCODER_NAME,  # noqa: F401
    ENCODER_ONNX_SHA256,  # noqa: F401
    artifact_directory,
    artifact_ready,
    artifact_source,
    installed_artifact,
    numpy_importable,
)
from .shared.settings import (
    EmbeddingProvider,
    LocalSelectionMode,
    MemorySettings,
    get_memory_settings,
)

Transport = Callable[[Any], Awaitable[tuple[int, Any]]]

CLIENTS: Final = ("claude-code", "cursor", "codex", "gemini")
DEFAULT_COMMAND: Final = "memtrunk"
DEFAULT_DATA_DIR: Final = "~/.memtrunk"
DEFAULT_USER: Final = "local-user"
KEY_VARIABLE: Final = "MEMTRUNK_MEMORY_KEY"

_HTTP_TIMEOUT_SEC: Final = 30.0
_DRAIN_TIMEOUT_SEC: Final = 5.0
_HOOK_BUDGET_SEC: Final = 5.0
_CONSOLIDATE_BUDGET_SEC: Final = 30.0
_CONSOLIDATE_MODEL_SEC: Final = 4.0
_RECALL_BUDGET_SEC: Final = 3.0
_RECALL_WAIT_FOR_DRAIN_SEC: Final = 2.0
_RECALL_MODEL_SEC: Final = 2.0
_CAPTURE_MODEL_SEC: Final = 4.0
_CAPTURE_ENRICH_MAX_BATCHES: Final = 4
_CAPTURE_ENRICH_SEC: Final = 2.5
_POOL_THREAD_GRACE_SEC: Final = 0.3
MAX_TURN_BYTES: Final = 60_000
_UNENRICHED_PAGE: Final = 10_000
_USER_KEYS: Final = ("prompt", "user_prompt", "input-messages", "input_messages")
_ASSISTANT_KEYS: Final = (
    "response",
    "prompt_response",
    "last_assistant_message",
    "last-assistant-message",
)
_SESSION_KEYS: Final = ("session_id", "conversation_id", "thread-id", "thread_id")
# The header that the deterministic extractive summarizer puts on each digest it writes.
# tests/test_local_consolidation.py runs the real summarizer and fails when this pattern drifts.
_EXTRACTIVE_DIGEST: Final = re.compile(r"^Session summary \(\d+ turns, ")
_CONSOLIDATION_SWITCHES: Final = {
    "memorySynthesisEnabled": "memory_synthesis_enabled",
    "memoryDigestPitfallEnabled": "memory_digest_pitfall_enabled",
    "memoryDedupAdjudicatorEnabled": "memory_dedup_adjudicator_enabled",
    "memoryDedupAdjudicatorConfidenceBar": "memory_dedup_adjudicator_confidence_bar",
    "memoryDedupCandidateFloor": "memory_dedup_candidate_floor",
    "memoryKnownFactsEnabled": "memory_known_facts_enabled",
    "memoryKnownFactsK": "memory_known_facts_k",
    "memoryKnownFactsMaxChars": "memory_known_facts_max_chars",
    "memoryFactQualityGateEnabled": "memory_fact_quality_gate_enabled",
    "digestChunkChars": "memory_digest_chunk_chars",
    "memoryConsolidationWindowChars": "memory_consolidation_window_chars",
}
# The package bounds these two settings where it reads them. The switches apply the same bounds,
# and tests/test_local_consolidation.py compares both against the package.
_CONSOLIDATION_BOUNDS: Final = {
    "digestChunkChars": (65_536, 480_000),
    "memoryConsolidationWindowChars": (0, 500_000),
}


class _HookFailure(Exception):
    """A tool call that did not produce a result; the message is safe to show (no user content)."""


def local_transport(user_id: str) -> Transport:
    actor = mcp_server.mcp_actor(user_id, request_path=LOCAL_REQUEST_PATH)

    async def send(payload: Any) -> tuple[int, Any]:
        return await mcp_server.handle_payload(actor, LOCAL_REQUEST_PATH, payload)

    return send


def http_transport(client: httpx.AsyncClient, url: str, key: str | None) -> Transport:
    endpoint = f"{url.rstrip('/')}/mcp"
    headers = {"Authorization": f"Bearer {key}"} if key else {}

    async def send(payload: Any) -> tuple[int, Any]:
        rpc_id = payload.get("id") if isinstance(payload, dict) else None
        notification = isinstance(payload, dict) and "id" not in payload
        try:
            response = await client.post(endpoint, json=payload, headers=headers)
            if response.status_code == 202:
                return 202, None
            if response.is_success:
                return 200, response.json()
            failure = f"HTTP {response.status_code} from {endpoint}"
        except (httpx.HTTPError, ValueError) as exc:
            failure = f"{type(exc).__name__} calling {endpoint}"
        if notification:
            return 202, None
        return 200, mcp_server.rpc_error(rpc_id, mcp_server.INTERNAL_ERROR, failure)

    return send


@asynccontextmanager
async def local_memory(*, wait_for_threads: bool = True) -> AsyncIterator[None]:
    """The in-process engine a local command runs against, torn down the way the service's
    lifespan tears it down. A SQLite database is created on first use; PostgreSQL is migrated by
    ``db upgrade``, never as a side effect of a hook.

    A command with a time limit passes ``wait_for_threads=False``, so teardown does not wait for
    an embed call that is still running."""
    if not make_url(memory_direct_database_url()).get_backend_name().startswith("postgresql"):
        await _create_the_local_database()
    await init_memory_engine()
    try:
        await ensure_knobs_loaded()
        await ensure_gateway_policy_loaded()
        yield
    finally:
        # A time limit cancels the command while it runs this teardown. Cancelled half way, the
        # teardown would leave the SQLite connections open, and their close would raise
        # CancelledError at the exit of the loop. So the teardown finishes first and the
        # cancellation goes on afterwards.
        teardown = asyncio.ensure_future(_tear_down_engine(wait_for_threads))
        try:
            await asyncio.shield(teardown)
        except asyncio.CancelledError:
            await teardown
            raise


async def _create_the_local_database() -> None:
    """Create or migrate the SQLite store. Hooks that start together on a store with no file all
    run the first migration, and the slower ones can fail on a table that a faster one just made.
    A second run finds the store at head, so a failed run is tried again, up to three times."""
    for attempt in range(3):
        try:
            await asyncio.to_thread(run_memory_migrations_upgrade_head)
        except OperationalError:
            if attempt == 2:
                raise
            await asyncio.sleep(0.1 * (attempt + 1))
        else:
            return


async def _tear_down_engine(wait_for_threads: bool) -> None:
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(drain_recall_pending_writes(), _DRAIN_TIMEOUT_SEC)
    await ashutdown_recall_executor(wait=wait_for_threads)
    await aclose_memory_http_clients()
    await dispose_memory_engine()


async def enable_local_deep_memory(user_id: str, project: str) -> None:
    """Turn Deep memory on for one user and project in the local SQLite store that is open.

    A session is consolidated only for a user and project whose Deep memory row is on. In a
    service only the gateway mirror writes that row, so a fresh local store has none. The
    ``memoryConsolidationEnabled`` switch is on by default and this helper leaves it alone. The
    row lives in the store that this process has open, so no default of the service changes and
    no other store sees it. The call clears an explicit ``deepMemoryDisabled`` of that user and
    project in this store. Any other database refuses.
    """
    if get_memory_engine().dialect.name != "sqlite":
        raise ValueError("enable_local_deep_memory changes a local SQLite store only")
    opened = {"deepMemoryEnabled": True, "deepMemoryDisabled": False}
    async with get_memory_sessionmaker()() as session, session.begin():
        await session.execute(
            sqlite_insert(MemoryPrincipalProject)
            .values(userId=user_id, project=project, **opened)
            .on_conflict_do_update(index_elements=["userId", "project"], set_=opened)
        )


async def set_local_memory_settings(values: Mapping[str, Any]) -> None:
    """Write memory settings into the local SQLite store that is open.

    The values live in that store only, so no default of the service changes. Any other database
    refuses."""
    if get_memory_engine().dialect.name != "sqlite":
        raise ValueError("set_local_memory_settings changes a local SQLite store only")
    await set_memory_settings(dict(values))


async def _digest_rows(user_id: str) -> list[tuple[str | None, str]]:
    async with get_memory_sessionmaker()() as session:
        rows = (
            await session.execute(
                select(SessionMemory.sessionId, SessionMemory.content).where(
                    SessionMemory.userId == user_id,
                    SessionMemory.role == "summary",
                    SessionMemory.tier == "episodic",
                )
            )
        ).all()
    return [(session_id, content) for session_id, content in rows]


async def consolidation_digests(user_id: str) -> dict[str, int]:
    """Read-only view of the digests of one user: all digest rows, the distinct sessions that
    they cover, and how many the extractive fallback wrote. An LLM summarizer never writes that
    header, so a non-zero ``extractive`` count means a digest did not come from an LLM."""
    rows = await _digest_rows(user_id)
    return {
        "rows": len(rows),
        "sessions": len({session_id for session_id, _ in rows}),
        "extractive": sum(bool(_EXTRACTIVE_DIGEST.match(content)) for _, content in rows),
    }


async def digested_session_ids(user_id: str) -> frozenset[str]:
    """Read-only set of the ids of the sessions that own at least one digest row of one user."""
    return frozenset(session_id for session_id, _ in await _digest_rows(user_id) if session_id)


async def store_rows(user_id: str) -> dict[str, Any]:
    """Read-only count of the memory rows of one user, by tier and by role, and of its digests."""
    async with get_memory_sessionmaker()() as session:
        counts = await grouped_counts_without_hidden(
            session,
            select(SessionMemory.tier, SessionMemory.role, func.count())
            .where(SessionMemory.userId == user_id)
            .group_by(SessionMemory.tier, SessionMemory.role),
            user_id,
        )
    grouped = [(tier, role, count) for (tier, role), count in counts.items()]
    by_tier: dict[str, int] = {}
    by_role: dict[str, int] = {}
    for tier, role, count in grouped:
        by_tier[str(tier)] = by_tier.get(str(tier), 0) + count
        by_role[str(role)] = by_role.get(str(role), 0) + count
    return {
        "byTier": dict(sorted(by_tier.items())),
        "byRole": dict(sorted(by_role.items())),
        "digests": sum(c for tier, role, c in grouped if (tier, role) == ("episodic", "summary")),
    }


def embedding_model() -> dict[str, Any]:
    """The provider of the local engine and, for the pinned local model, its dimension and the
    first 16 characters of the hash that the loader checks the model file against.

    Any other provider has no pinned model here, so ``dim`` and ``modelHash`` are ``None`` and
    ``nullReason`` says why."""
    provider = local_engine_provider()
    if provider != "local":
        reason = (
            "the embedder service owns the model"
            if provider == "remote"
            else f"the provider {provider} has no pinned model"
        )
        return {"provider": provider, "dim": None, "modelHash": None, "nullReason": reason}
    pinned = LOCAL_MODEL_FILES[LOCAL_MODEL_SPEC["model_file"]]["sha256"]
    return {
        "provider": provider,
        "dim": LOCAL_MODEL_SPEC["dim"],
        "modelHash": pinned[:16],
        "nullReason": None,
    }


async def digest_sessions(user_id: str) -> dict[int, tuple[str, ...]]:
    """Read-only map from each digest row of one user to the sessions that it covers.

    A digest covers its own session and the session of each row that it was made from. A digest
    of one session maps to that one session. The ids are in sorted order.
    """
    async with get_memory_sessionmaker()() as session:
        digests = (
            await session.execute(
                select(SessionMemory.id, SessionMemory.sessionId, SessionMemory.sourceIds).where(
                    SessionMemory.userId == user_id,
                    SessionMemory.role == "summary",
                    SessionMemory.tier == "episodic",
                )
            )
        ).all()
        wanted = {int(i) for _, _, sources in digests for i in sources or ()}
        found = await session.execute(
            select(SessionMemory.id, SessionMemory.sessionId).where(
                SessionMemory.userId == user_id, SessionMemory.id.in_(wanted)
            )
        )
        origin = {row_id: session_id for row_id, session_id in found.all()}
    return {
        digest_id: tuple(
            sorted({sid for sid in (own, *(origin.get(int(i)) for i in sources or ())) if sid})
        )
        for digest_id, own, sources in digests
    }


async def drain_local_enrichment() -> int:
    """Enrich every captured turn that waits in the capture inbox of the open local store.

    ``memory_consolidate`` with ``wait`` enriches the whole session before it digests, so a
    caller that needs the store enriched without a digest drains first. Returns the number of
    turns enriched. A failed write ends the loop with turns left, so a caller that needs every
    turn checks ``unenriched_turns`` after the drain. The write needs a local SQLite store, and
    any other database refuses.
    """
    if get_memory_engine().dialect.name != "sqlite":
        raise ValueError("drain_local_enrichment writes to a local SQLite store only")
    return await enrich_until_idle(get_memory_sessionmaker(), max_batches=None)


async def unenriched_turns(user_id: str) -> int:
    """How many captured turns of one user the enrichment worker would still select.

    The count uses the selection of the worker, so a turn that is too short to enrich or that
    sits in a project with memory off does not count. A turn that a failed write left behind does.
    """
    sm = get_memory_sessionmaker()
    floor = effective_min_content_chars()
    rows = await get_unenriched(
        sm,
        limit=_UNENRICHED_PAGE,
        exclude_pairs=await _cascade_disabled_pairs(sm, min_content_chars=floor),
        min_content_chars=floor,
    )
    return sum(row["userId"] == user_id for row in rows)


def forget_summarizer_settings() -> None:
    """Drop the cached memory settings and the cached summarizer.

    A caller that sets a summarizer key in the environment for the time of one store calls this
    after it restores the environment, so the key leaves the process memory of both caches."""
    get_memory_settings.cache_clear()
    reset_summarizer_for_testing()


def fallback_daily_cap_usd() -> float:
    """The daily spend estimate, per user, below which the env summarizer still serves a user.

    Past it the digest chain ends in the extractive summarizer with no error. Only the service admin
    writes a stored fallback row, which would decide the cap instead. The local engine has no
    command or setting that writes one, so no setting of the local engine raises this cap."""
    return DEFAULT_DAILY_CAP_USD


def estimated_case_spend(
    model: str, sessions: Sequence[tuple[int, int]], *, adjudicator_prompt_chars: int
) -> tuple[float, float]:
    """The package's own daily spend estimate for one case: ``(digests only, plus adjudicator)``.

    *sessions* holds the transcript characters and the digest chunks of each session. The upper
    value adds two adjudicator calls for each session after the first. Both use the catalog price of
    *model* and the floors of the package, so an unpriced model costs the floor for each call.
    """

    def priced(chars: int, output_tokens: int) -> float:
        return estimate_cost_with_registry(
            "anthropic", model, input_tokens=chars // 4, output_tokens=output_tokens
        )

    digests = sum(
        max(priced(chars, _DIGEST_OUTPUT_TOKENS_ESTIMATE * chunks), _MIN_DIGEST_COST_USD)
        for chars, chunks in sessions
    )
    one_call = max(
        priced(adjudicator_prompt_chars + len(_ADJUDICATOR_SYSTEM), _ADJUDICATION_MAX_TOKENS),
        _MIN_ADJUDICATION_COST_USD,
    )
    return digests, digests + 2 * max(len(sessions) - 1, 0) * one_call


def consolidation_switches() -> dict[str, bool | int | float]:
    """The switches that change what consolidation writes, as a fresh store inherits them.

    Every one is a knob whose stored value is empty in a new store, so the value comes from the
    environment settings, inside the bounds that the package applies. The read builds its own
    settings object and leaves the cached one alone, so a caller can still change the environment
    before it opens a store."""
    settings = MemorySettings()
    values = {
        name: getattr(settings, attribute) for name, attribute in _CONSOLIDATION_SWITCHES.items()
    }
    for name, (low, high) in _CONSOLIDATION_BOUNDS.items():
        values[name] = min(max(values[name], low), high)
    return values


def local_engine_provider(settings: MemorySettings | None = None) -> EmbeddingProvider:
    """The embedding provider that the local engine uses. An explicit MEMORY_EMBEDDING_PROVIDER
    wins. Else a set MEMORY_EMBEDDER_URL means ``remote``. Else the engine embeds in process when
    the ``fastembed`` package is installed, and runs lexical when it is not. The default of the
    settings class stays ``remote``, so the HTTP service never takes this rule."""
    settings = settings or get_memory_settings()
    if "memory_embedding_provider" in settings.model_fields_set:
        return settings.memory_embedding_provider
    if settings.memory_embedder_url:
        return "remote"
    return "local" if importlib.util.find_spec("fastembed") else "none"


def _use_local_engine_provider() -> None:
    settings = get_memory_settings()
    settings.memory_embedding_provider = local_engine_provider(settings)


_MODEL_MISSING = "the local embedding model is not installed"


def _local_model_installed(settings: MemorySettings) -> bool:
    """The stat-level check of ``modelCached`` in the status. It loads no model and makes no
    network call, and it creates no directory."""
    try:
        return model_cached(resolve_cache_dir(settings.memory_local_embedder_cache_dir))
    except LocalModelError:
        return False


def selection_blocker(settings: MemorySettings | None = None) -> str | None:
    """Why local selection cannot run, as a clause for one status line, or None when it can.

    It can run when four conditions hold, checked in this order. The local embedder is in use:
    ``local_engine_provider`` returns ``local``, the rule that decides dense recall for the hooks
    and the MCP server. The model files are in the cache. ``numpy`` is importable. A registered
    artifact file, bundled or from the operator, passes its hash and size check."""
    settings = settings or get_memory_settings()
    if local_engine_provider(settings) != "local":
        return "the local embedding model is not in use"
    if not _local_model_installed(settings):
        return _MODEL_MISSING
    if not numpy_importable():
        return "numpy is not installed"
    if not artifact_ready(settings.memory_local_embedder_cache_dir):
        return "the selection artifact is not installed"
    return None


def local_selection_mode(settings: MemorySettings | None = None) -> LocalSelectionMode:
    """The local recall selection setting that the local engine uses. An explicit
    MEMORY_LOCAL_SELECTION wins, even with ``on`` and no way to run. Else selection is ``on``
    exactly when ``selection_blocker`` finds nothing, and ``off`` otherwise. The default of the
    settings class stays ``off``, and the HTTP service never takes this rule."""
    settings = settings or get_memory_settings()
    if "memory_local_selection" in settings.model_fields_set:
        return settings.memory_local_selection
    return "off" if selection_blocker(settings) else "on"


def _installed_selection_path(settings: MemorySettings) -> Path | None:
    directory = artifact_directory(settings.memory_local_embedder_cache_dir)
    return installed_artifact(directory) if directory is not None else None


def installed_selection_artifact(settings: MemorySettings | None = None) -> str | None:
    """The SHA-256 of the registered selection artifact that the local gate would load, or None."""
    path = _installed_selection_path(settings or get_memory_settings())
    return path.stem if path is not None else None


def _set_default_selection(settings: MemorySettings, mode: LocalSelectionMode) -> None:
    """Store a selection value that came from the default rule. The value stays out of
    ``model_fields_set``, so later code can still tell it from an explicit choice."""
    settings.memory_local_selection = mode
    settings.model_fields_set.discard("memory_local_selection")


def _use_local_engine_selection() -> None:
    settings = get_memory_settings()
    if "memory_local_selection" not in settings.model_fields_set:
        _set_default_selection(settings, local_selection_mode(settings))


_LOCAL_ENGINE_RECALL_DEFAULTS: Final = {
    "memory_injection_max_chars": 24000,
    "memory_max_per_session": 0,
    "memory_mcp_default_k": 150,
    "memory_mcp_max_k": 150,
    "memory_fusion_rrf_k": 10,
}


def _local_engine_recall_values() -> dict[str, int]:
    """Each recall depth setting with its explicit value or, when nobody set it, the rule value.

    The read builds its own settings object and leaves the cached one alone, so a caller can still
    change the environment before it opens a store."""
    settings = MemorySettings()
    return {
        name: getattr(settings, name) if name in settings.model_fields_set else value
        for name, value in _LOCAL_ENGINE_RECALL_DEFAULTS.items()
    }


def local_engine_recall_changes() -> dict[str, int]:
    """The recall depth settings that the local engine runs with and the settings class does not.

    A setting counts with its explicit value or, when nobody set it, the value of
    ``use_local_engine_recall_defaults``."""
    return {
        name: value
        for name, value in _local_engine_recall_values().items()
        if value != MemorySettings.model_fields[name].default
    }


def local_engine_max_k() -> int:
    """The largest ``k`` that the recall tool accepts in the local engine."""
    return _local_engine_recall_values()["memory_mcp_max_k"]


def local_engine_injection_max_chars() -> int:
    """The character budget of the block that the local engine injects."""
    return _local_engine_recall_values()["memory_injection_max_chars"]


def injection_frame_chars() -> int:
    """The characters that a hook block holds besides its rows and its date line.

    A cost estimate calls this before a run sets its store path. The probe forms the cached
    settings only for its own render, so the caller can still change the environment."""
    formed = get_memory_settings.cache_info().currsize
    line = "[2000-01-01T00:00:00Z] user: x\n"
    row = {
        "id": 1,
        "tier": "episodic",
        "role": "user",
        "ts": "2000-01-01T00:00:00Z",
        "content": "x",
    }
    try:
        return len(render_injection_block([row], now=None, max_chars=None).replace(line, ""))
    finally:
        if not formed:
            get_memory_settings.cache_clear()


def render_injection_block(
    rows: Sequence[Mapping[str, Any]],
    *,
    now: str | None,
    max_chars: int | None,
    query: str | None = None,
    pack_order: bool = False,
) -> str:
    """The block that the hook injects for *rows*, with *now* as the current date. Empty with no rows.

    *query* is the text that the recall used. The row excerpt setting reads it. With *pack_order*
    the block lists the rows in the order of *rows* and not by time."""
    return (
        build_recalled_memory_block_with_ids(
            [dict(row) for row in rows],
            now=now,
            max_chars=max_chars,
            query=query,
            pack_order=pack_order,
        ).text
        or ""
    )


def use_local_engine_recall_defaults() -> None:
    """Raise the recall depth of the local engine, for each setting that nobody set explicitly.

    The hooks and ``memtrunk mcp`` get a 24000 character injection budget, no per-session cap,
    ``k`` 150 for a recall that sends no ``k``, 150 as the largest ``k`` that the tool accepts and
    the fusion constant 10. The settings class keeps 8000, 3, 10, 50 and 60, so the HTTP service
    does not change. The values stay out of ``model_fields_set``, so later code can tell them from
    an explicit choice, and a second call changes nothing.

    The rule sets no keep floor, row limit, row excerpt or exempt rows. The gate alone decides how
    many rows reach the block, and padding the block with rows below the gate threshold is not the
    behavior of the product. The four settings stay opt-in, for chat-history memories and for
    benchmarks. The environment turns them on."""
    settings = get_memory_settings()
    for name, value in _LOCAL_ENGINE_RECALL_DEFAULTS.items():
        if name not in settings.model_fields_set:
            setattr(settings, name, value)
            settings.model_fields_set.discard(name)


def _drop_model() -> None:
    """Drop the embedder for this process. A selection value from the default rule goes off with
    it, because recall then has no query vector for the gate. An explicit value stays."""
    drop_embedder()
    if "memory_local_selection" not in (settings := get_memory_settings()).model_fields_set:
        _set_default_selection(settings, "off")


def _use_local_engine_summarizer() -> None:
    """Let the local engine reach the Anthropic API when the user names no host. The settings
    class keeps the instance gateway as that default, and a local engine has no gateway. The
    ``openai`` protocol has no such default: its settings demand an explicit host. With no key the
    engine writes no digest, so the summarizer lookup must not warn about a degraded fallback."""
    settings = get_memory_settings()
    if (
        settings.memory_summarizer_protocol == "anthropic"
        and not settings.memory_summarizer_base_url
    ):
        settings.memory_summarizer_base_url = normalize_provider_base_url("anthropic", None)
    if not settings.memory_summarizer_api_key and not settings.memory_summarizer_provider:
        settings.memory_summarizer_provider = "extractive"


@asynccontextmanager
async def _transport(args: argparse.Namespace) -> AsyncIterator[Transport]:
    if args.url:
        async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT_SEC) as client:
            yield http_transport(client, args.url, args.key)
        return
    _use_local_engine_provider()
    _use_local_engine_selection()
    _use_local_engine_summarizer()
    use_local_engine_recall_defaults()
    llm_only = LLM_DIGESTS_ONLY.set(True)
    try:
        async with local_memory(wait_for_threads=False):
            yield local_transport(args.user_id)
    finally:
        LLM_DIGESTS_ONLY.reset(llm_only)


def _tool_name(payload: Any) -> str | None:
    """The tool that a ``tools/call`` payload names, or None for any other message."""
    if isinstance(payload, dict) and payload.get("method") == "tools/call":
        return (payload.get("params") or {}).get("name")
    return None


_DRAINING_TOOLS: Final = ("memory_capture_turn", "memory_recall")


def _called_project(payload: Any) -> str:
    """The project that a tool call names, as the client wrote it, or an empty string."""
    arguments = payload.get("params", {}).get("arguments")
    return str(arguments.get("project") or "") if isinstance(arguments, dict) else ""


def _is_accepted(reply: Any) -> bool:
    result = reply.get("result") if isinstance(reply, dict) else None
    return isinstance(result, dict) and not result.get("isError")


class _BackgroundDrain:
    """Run *work* in the background, one run at a time. A request that arrives during a run makes
    exactly one more run follow, so the turns captured meanwhile are enriched too."""

    def __init__(self, work: Callable[[], Awaitable[None]]) -> None:
        self._work = work
        self._task: asyncio.Task[None] | None = None
        self._again = False

    def request(self) -> None:
        if self._task is not None and not self._task.done():
            self._again = True
        else:
            self._task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        while True:
            self._again = False
            await self._work()
            if not self._again:
                return

    async def settled(self, timeout: float) -> None:
        """Wait up to *timeout* seconds for the running work, and leave it running after that."""
        if self._task is not None and not self._task.done():
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(asyncio.shield(self._task), timeout)

    async def close(self, timeout: float) -> None:
        """Wait up to *timeout* seconds for the running work, then cancel it."""
        if self._task is not None:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._task, timeout)


async def run_mcp_stdio(
    send: Transport,
    stdin: TextIO,
    stdout: TextIO,
    after_capture: Callable[[], Awaitable[None]] | None = None,
    consolidate: Callable[[set[str]], Awaitable[None]] | None = None,
) -> None:
    """Answer newline-delimited JSON-RPC from *stdin* on *stdout* until EOF; a notification
    (HTTP 202) gets no line. After the reply to a capture or a recall that succeeded, *after_capture*
    runs in the background, so most calls do not wait for it. A recall that finds turns with no
    vector gives them one for the next recall. A recall call waits for the run up to
    ``_RECALL_WAIT_FOR_DRAIN_SEC``, so a turn that was just captured is found. At EOF the server
    waits up to ``_HOOK_BUDGET_SEC`` for it and then cancels it. *consolidate* runs in its own
    drain, because it can take long and no reply or recall may wait for it. It starts once when the
    server starts, and again after each capture or recall that succeeded. A capture adds its project
    to the set that *consolidate* gets, and a recall adds nothing. A client that captures only
    through a hook, such as Codex, gets its consolidation from here."""
    drain = _BackgroundDrain(after_capture) if after_capture else None
    captured: set[str] = set()
    consolidation = _BackgroundDrain(lambda: consolidate(captured)) if consolidate else None
    if consolidation:
        consolidation.request()
    try:
        while line := await asyncio.to_thread(stdin.readline):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except ValueError:
                reply: Any = mcp_server.rpc_error(None, mcp_server.PARSE_ERROR, "Parse error")
            else:
                if drain and _tool_name(payload) == "memory_recall":
                    await drain.settled(_RECALL_WAIT_FOR_DRAIN_SEC)
                status, reply = await send(payload)
                if status == 202:
                    continue
            stdout.write(json.dumps(reply, separators=(",", ":")) + "\n")
            stdout.flush()
            name = _tool_name(payload)
            if name in _DRAINING_TOOLS and _is_accepted(reply):
                if drain:
                    drain.request()
                if consolidation:
                    if name == "memory_capture_turn" and (project := _called_project(payload)):
                        captured.add(project)
                    consolidation.request()
    finally:
        for background in (drain, consolidation):
            if background:
                await background.close(_HOOK_BUDGET_SEC)


async def _enrich_after_mcp_capture() -> None:
    """The background enrichment after a captured turn. It never raises, because an error here
    must not end the server that the client still needs for its tools."""
    try:
        await asyncio.wait_for(_enrich_captured(), _HOOK_BUDGET_SEC)
    except TimeoutError:
        print("memtrunk mcp: enrichment hit its time limit", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 - a best-effort step never ends the server
        print(f"memtrunk mcp: enrichment failed: {type(exc).__name__}", file=sys.stderr)


def _consolidate_for_mcp(user_id: str) -> Callable[[set[str]], Awaitable[None]]:
    async def consolidate(projects: set[str]) -> None:
        """Write digests in the background when an LLM summarizer is configured. The gate opens
        only for the working directory of the server, because a client such as Codex starts its
        server in the directory of the project, and for a captured project that equals that
        directory or lies below it. A broad directory gets no gate. It never raises, because an
        error here must not end the server that the client still needs for its tools. It writes no
        key to the error line."""

        async def tick() -> None:
            await run_memory_consolidation_tick(get_memory_sessionmaker())

        try:
            if await _llm_digests_enabled(user_id):
                await asyncio.wait_for(
                    _consolidate_with(
                        user_id,
                        projects | {str(Path.cwd())},
                        tick,
                        only_if_due=True,
                        under=Path.cwd(),
                    ),
                    _CONSOLIDATE_BUDGET_SEC,
                )
        except TimeoutError:
            print("memtrunk mcp: consolidation hit its time limit", file=sys.stderr)
        except Exception as exc:  # noqa: BLE001 - a best-effort step never ends the server
            print(f"memtrunk mcp: consolidation failed: {type(exc).__name__}", file=sys.stderr)

    return consolidate


async def _serve_stdio(args: argparse.Namespace) -> None:
    async with _transport(args) as send:
        after_capture = None if args.url else _enrich_after_mcp_capture
        consolidate = None if args.url else _consolidate_for_mcp(args.user_id)
        await run_mcp_stdio(send, sys.stdin, sys.stdout, after_capture, consolidate)


def _leave(code: int) -> int:
    """Return *code*, or end the process now when an embed call still holds a pool thread. Python
    joins pool threads at exit, so that thread would hold the process until its HTTP timeout. The
    thread only reads, so ending the process loses no data."""
    if recall_threads_still_running(_POOL_THREAD_GRACE_SEC):
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    return code


def settings_problem() -> str | None:
    """The one line that names a bad setting, or None when the settings load."""
    try:
        get_memory_settings()
    except ValidationError as exc:
        return _failure_detail(exc)
    return None


def run_mcp(args: argparse.Namespace) -> int:
    asyncio.run(_serve_stdio(args))
    return _leave(0)


async def _call_tool(send: Transport, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """The result of one ``tools/call``; a protocol error or a transport failure is a failure."""
    message = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    }
    _, reply = await send(message)
    if isinstance(reply, dict) and isinstance(result := reply.get("result"), dict):
        return result
    error = reply.get("error") if isinstance(reply, dict) else None
    raise _HookFailure(error.get("message", "tool call failed") if isinstance(error, dict) else "")


def _text(value: Any) -> str:
    """The text of a hook field: a string, or the last string of a list of messages."""
    if isinstance(value, list):
        value = next((item for item in reversed(value) if isinstance(item, str) and item), "")
    return value.strip() if isinstance(value, str) else ""


def _field(data: Mapping[str, Any], keys: Sequence[str]) -> str:
    return next((text for key in keys if (text := _text(data.get(key)))), "")


def _session_id(args: argparse.Namespace, data: Mapping[str, Any], project: str) -> str:
    if session_id := args.session_id or _field(data, _SESSION_KEYS):
        return session_id
    day = datetime.now(UTC).strftime("%Y-%m-%d")
    return f"hook-{hashlib.sha256(f'{project}|{day}'.encode()).hexdigest()[:16]}"


def _project(args: argparse.Namespace, data: Mapping[str, Any]) -> str:
    """The project of a hook call: the repository root of a worktree path, else the raw value."""
    roots = data.get("workspace_roots")
    root = roots[0] if isinstance(roots, list) and roots and isinstance(roots[0], str) else ""
    project = args.project or _text(data.get("cwd")) or root or os.getcwd()
    return canonical_project(project) or project


def _transcript_turn(entry: Any) -> dict[str, str] | None:
    """One user or assistant text turn of a JSONL transcript line, or None (tool plumbing,
    sidechains, meta entries and empty text are not conversation)."""
    if not isinstance(entry, dict) or entry.get("isSidechain") or entry.get("isMeta"):
        return None
    message = entry["message"] if isinstance(entry.get("message"), dict) else entry
    if (role := message.get("role") or entry.get("type")) not in ("user", "assistant"):
        return None
    content = message.get("content")
    if isinstance(content, list):
        content = "\n".join(
            block["text"]
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        )
    if not (text := _text(content)):
        return None
    turn = {"role": role, "content": text}
    for key, source in (("turn_id", "uuid"), ("ts", "timestamp")):
        if isinstance(value := entry.get(source), str) and value:
            turn[key] = value
    return turn


def _latest_exchange(transcript_path: str) -> list[dict[str, str]]:
    """The newest user turn and the assistant reply that follows it, from a JSONL transcript."""
    try:
        with Path(transcript_path).expanduser().open(encoding="utf-8") as handle:
            turns = [turn for line in handle if (turn := _transcript_turn(_loads(line)))]
    except OSError:
        return []
    if (last_user := max((i for i, t in enumerate(turns) if t["role"] == "user"), default=-1)) < 0:
        return turns[-1:]
    reply = next((t for t in reversed(turns[last_user:]) if t["role"] == "assistant"), None)
    return [turns[last_user], *([reply] if reply else [])]


def _loads(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return None


def bound_turn_text(text: str) -> str:
    """*text* cut to ``MAX_TURN_BYTES`` bytes of UTF-8, with no split character at the end."""
    return text.encode()[:MAX_TURN_BYTES].decode(errors="ignore")


def _stamped(turns: list[dict[str, str]]) -> list[dict[str, str]]:
    """*turns* with every missing ``ts`` filled in, one millisecond apart so order survives."""
    now = datetime.now(UTC)
    return [
        {**turn, "content": bound_turn_text(turn["content"])}
        | ({} if "ts" in turn else {"ts": (now + timedelta(milliseconds=i)).isoformat()})
        for i, turn in enumerate(turns)
    ]


def _turns(args: argparse.Namespace, data: Mapping[str, Any]) -> list[dict[str, str]]:
    """The turns an event carries: explicit flags, else the event's own prompt/response fields,
    else the newest exchange of its transcript."""
    if args.content:
        return _stamped([{"role": args.role, "content": args.content}])
    user, assistant = _field(data, _USER_KEYS), _field(data, _ASSISTANT_KEYS)
    turn_id = _field(data, ("turn-id", "turn_id"))
    found: list[dict[str, str]] = []
    if user:
        found.append(
            {"role": "user", "content": user} | ({"turn_id": f"{turn_id}:u"} if turn_id else {})
        )
    elif path := args.transcript_path or _field(data, ("transcript_path",)):
        found = _latest_exchange(path)
    if assistant and not any(turn["role"] == "assistant" for turn in found):
        found.append(
            {"role": "assistant", "content": assistant}
            | ({"turn_id": f"{turn_id}:a"} if turn_id else {})
        )
    return _stamped(found)


def _hook_input(args: argparse.Namespace) -> dict[str, Any]:
    """The event JSON, from the trailing argument (Codex's ``notify``) or stdin; {} when absent
    or not an object."""
    text = args.payload or ("" if sys.stdin.isatty() else sys.stdin.read())
    return data if isinstance(data := _loads(text), dict) else {}


def _reported(result: dict[str, Any]) -> None:
    if result.get("isError"):
        print(f"memtrunk hook: {result['content'][0]['text']}", file=sys.stderr)


def _drop_uncached_model(*, announce: bool) -> None:
    """A hook never downloads the model. When the model files are not in the cache, drop the
    embedder for this process, let the hook run lexical and, with *announce*, print one line.
    Only ``hooks install``, ``model fetch`` and the long-lived ``mcp`` server download."""
    if isinstance(embedder := get_embedder(), LocalEmbedder) and not embedder.cached:
        if announce:
            print(
                "memtrunk hook: the embedding model is not installed, recall runs lexical. "
                "Run: memtrunk model fetch",
                file=sys.stderr,
            )
        _drop_model()


def _announce_selection_not_ready() -> None:
    """Print one line when the user set MEMORY_LOCAL_SELECTION to ``on`` and selection cannot run.
    The default rule turns selection on only when it can run, so a blocked ``on`` is always an
    explicit choice. A default that is off stays silent. A missing model has its own line from
    ``_drop_uncached_model``."""
    settings = get_memory_settings()
    if (
        settings.memory_local_selection == "on"
        and (reason := selection_blocker(settings))
        and reason != _MODEL_MISSING
    ):
        print(
            f"memtrunk hook: MEMORY_LOCAL_SELECTION is on, but {reason}, so recall runs without "
            "selection.",
            file=sys.stderr,
        )


async def _lexical_unless_ready(seconds: float) -> None:
    """Give the in-process model *seconds* to load. When it is late or cannot load, drop the
    embedder for this process, so recall answers from lexical search and enrichment stores each
    turn with no vector, without one failure line for every call. A pool thread that is still
    loading ends with the process."""
    if not isinstance(embedder := get_embedder(), LocalEmbedder):
        return
    try:
        await asyncio.wait_for(run_on_recall_executor(embedder.warm), seconds)
    except Exception:  # noqa: BLE001 - TimeoutError, LocalEmbedderUnavailable and a runtime error
        _drop_model()


async def _reembed_stale(deadline: float) -> None:
    """Give a vector to turns that an earlier process stored without one, in at most
    ``_CAPTURE_ENRICH_MAX_BATCHES`` batches and until the monotonic time *deadline*. The embed call
    runs on the pool and the write runs on the event loop."""
    if get_embedder() is None:
        return
    for _ in range(_CAPTURE_ENRICH_MAX_BATCHES):
        if time.monotonic() >= deadline or not await reembed_batch(
            get_memory_sessionmaker(), chunk_backfill=False
        ):
            return


async def _enrich_captured() -> None:
    """Enrich the turns that a local capture just stored, so the next prompt recalls them. The
    local engine runs no worker. A service has its own, so only the local path calls this. It
    also enriches older turns that wait in the inbox, and then embeds turns that have no vector,
    up to its batch and time limits."""
    if memory_enrichment_enabled():
        deadline = time.monotonic() + _CAPTURE_ENRICH_SEC
        await enrich_until_idle(
            get_memory_sessionmaker(),
            max_batches=_CAPTURE_ENRICH_MAX_BATCHES,
            max_seconds=_CAPTURE_ENRICH_SEC,
        )
        await _reembed_stale(deadline)


async def _llm_digests_enabled(user_id: str) -> bool:
    """True when this local SQLite store writes LLM digests: an LLM summarizer is configured for
    the user. Without one the Deep gate stays closed, so the store keeps raw turns and no
    extractive digest. Any other database leaves the gate to the service that owns it."""
    return get_memory_engine().dialect.name == "sqlite" and await llm_summarizer_available_for(
        get_memory_sessionmaker(), user_id
    )


async def _open_deep_gate(user_id: str, project: str, *, under: Path | None = None) -> bool:
    """Open Deep memory for the user and *project*, and return True when the gate is open. Every
    local path that opens a gate goes through here. It refuses a broad path (see ``gate_refusal``),
    and with *under* a project outside that directory. It leaves a project that the user turned
    off alone."""
    if gate_refusal(project, under=under):
        return False
    async with get_memory_sessionmaker()() as session:
        row = await session.get(MemoryPrincipalProject, (user_id, project))
    if row is not None and row.deepMemoryDisabled:
        return False
    await enable_local_deep_memory(user_id, project)
    return True


async def _consolidate_with(
    user_id: str,
    projects: Iterable[str],
    work: Callable[[], Awaitable[object]],
    *,
    only_if_due: bool = False,
    under: Path | None = None,
) -> None:
    """Open the Deep gate for *projects*, give the model a moment to load, then run *work*. With
    *only_if_due*, do none of it when no job, idle session or full window waits, so a run with
    nothing to do never loads the model. When a time limit cancels *work*, the jobs that this
    process claimed and never started go back to the queue, so the next run finds them. A job that
    was running goes back too, and it stays queued."""
    if only_if_due and not await consolidation_work_due(get_memory_sessionmaker()):
        return
    for project in projects:
        await _open_deep_gate(user_id, project, under=under)
    await _lexical_unless_ready(_CONSOLIDATE_MODEL_SEC)
    try:
        await work()
    finally:
        await release_own_claims(get_memory_sessionmaker())


async def _consolidate_locally(
    send: Transport, args: argparse.Namespace, session_id: str, project: str
) -> None:
    """The ``consolidate`` hook of a store with an LLM summarizer. ``--wait`` queues this session
    and runs a tick for it. Without it the tick takes the sessions that are idle or hold a full
    digest window, so a live session is not digested after each reply."""

    async def tick() -> None:
        await run_memory_consolidation_tick(get_memory_sessionmaker())

    async def wait() -> None:
        arguments = {"session_id": session_id, "project": project, "wait": True}
        _reported(await _call_tool(send, "memory_consolidate", arguments))

    work = wait if args.wait else tick
    await _consolidate_with(args.user_id, [project], work, only_if_due=not args.wait)


async def _run_hook(args: argparse.Namespace, data: dict[str, Any]) -> None:
    project = _project(args, data)
    session_id = _session_id(args, data, project)
    async with _transport(args) as send:
        llm_digests = (
            not args.url
            and args.hook_command == "consolidate"
            and await _llm_digests_enabled(args.user_id)
        )
        if not args.url:
            _drop_uncached_model(announce=args.hook_command != "consolidate" or llm_digests)
            if args.hook_command == "recall":
                _announce_selection_not_ready()
        match args.hook_command:
            case "capture-turn":
                if turns := _turns(args, data):
                    result = await _call_tool(
                        send,
                        "memory_capture_turn",
                        {"session_id": session_id, "project": project, "turns": turns},
                    )
                    _reported(result)
                    if not (args.url or result.get("isError")):
                        await _lexical_unless_ready(_CAPTURE_MODEL_SEC)
                        await _enrich_within_budget()
            case "consolidate":
                if llm_digests:
                    await _consolidate_locally(send, args, session_id, project)
                else:
                    _reported(
                        await _call_tool(
                            send,
                            "memory_consolidate",
                            {"session_id": session_id, "project": project, "wait": args.wait},
                        )
                    )
            case _:
                if not (query := args.query or _field(data, _USER_KEYS)):
                    return
                if not args.url:
                    await _lexical_unless_ready(_RECALL_MODEL_SEC)
                result = await _call_tool(
                    send,
                    "memory_recall",
                    {"query": query, "project": project, "session_id": session_id},
                )
                _reported(result)
                if context := (result.get("structuredContent") or {}).get("formatted"):
                    print(context if args.raw else _context_output(data, context))


def _context_output(data: Mapping[str, Any], context: str) -> str:
    """The JSON a hook prints to add *context* to the prompt: the ``hookSpecificOutput`` shape
    Claude Code and Gemini CLI read, plus the bare ``additionalContext`` key."""
    event = _text(data.get("hook_event_name")) or "UserPromptSubmit"
    return json.dumps(
        {
            "hookSpecificOutput": {"hookEventName": event, "additionalContext": context},
            "additionalContext": context,
        }
    )


async def _enrich_within_budget() -> None:
    """Enrich the turns that the hook just captured, within ``_HOOK_BUDGET_SEC``."""
    try:
        await asyncio.wait_for(_enrich_captured(), _HOOK_BUDGET_SEC)
    except TimeoutError:
        print("memtrunk hook capture-turn: time limit reached", file=sys.stderr)


async def _run_hook_within_budget(args: argparse.Namespace, data: dict[str, Any]) -> None:
    """Run the hook within its time budget from the time it starts, unless ``--wait`` asked to
    wait. The recall hook has the shortest budget, because it holds the user's prompt. The
    capture-turn hook has no budget until its capture is stored, because a lost turn is worse than
    a slow hook, and then it has ``_HOOK_BUDGET_SEC`` for the enrichment. The consolidate hook has
    the longest budget, because it waits for a summarizer, and ``--time-limit`` sets any hook's."""
    if args.time_limit is not None:
        budget = args.time_limit
    elif args.wait or args.hook_command == "capture-turn":
        budget = None
    else:
        budget = _RECALL_BUDGET_SEC if args.hook_command == "recall" else _CONSOLIDATE_BUDGET_SEC
    try:
        await asyncio.wait_for(_run_hook(args, data), budget)
    except TimeoutError:
        print(f"memtrunk hook {args.hook_command}: time limit reached", file=sys.stderr)


def _failure_detail(exc: BaseException) -> str:
    """The one line a failed hook shows. A bad setting names each environment variable and the
    validator's message, which lists the allowed values. It never shows the input, because some
    settings are secrets."""
    if isinstance(exc, ValidationError):
        problems = [
            f"{'.'.join(map(str, error['loc'])).upper()} ({' '.join(error['msg'].split())})"
            if error["loc"]
            else " ".join(error["msg"].removeprefix("Value error, ").split())
            for error in exc.errors(include_input=False, include_url=False, include_context=False)
            if not error["loc"] or error["loc"][0] in MemorySettings.model_fields
        ]
        if problems:
            return f"invalid settings: {', '.join(sorted(problems))}"
    return type(exc).__name__ + (f": {exc}" if isinstance(exc, _HookFailure) else "")


def _start_warm_service(args: argparse.Namespace) -> None:
    """Start the warm local service in the background when this hook can use one, so that the next
    hook call finds it. The call of this hook keeps its in-process path. Consolidate never starts
    the service. The setting is read here only, and the HTTP service never reaches this code. This
    never raises: a hook never fails because of the service."""
    with contextlib.suppress(Exception):
        settings = get_memory_settings()
        if (
            sys.platform != "win32"
            and args.hook_command != "consolidate"
            and not args.url
            and settings.memory_local_service_idle_minutes > 0
            and not service_wire.own_database_configured(os.environ)
            and local_engine_provider(settings) == "local"
            and _local_model_installed(settings)
        ):
            local_service_client.start_in_background(settings.config_dir, args.user_id)


AGENT_BASE_URL_VARIABLES: Final = (
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_BEDROCK_BASE_URL",
    "ANTHROPIC_BEDROCK_MANTLE_BASE_URL",
    "ANTHROPIC_VERTEX_BASE_URL",
    "ANTHROPIC_FOUNDRY_BASE_URL",
    "ANTHROPIC_AWS_BASE_URL",
    "ANTHROPIC_GOOGLE_CLOUD_BASE_URL",
    "GOOGLE_GEMINI_BASE_URL",
    "GOOGLE_VERTEX_BASE_URL",
    # The current Codex CLI may ignore it, and reading it costs nothing.
    "OPENAI_BASE_URL",
)
_DEFAULT_PORTS: Final = {"http": 80, "https": 443}


def _origin(raw: str) -> tuple[str, str, int] | None:
    """The scheme, host and port of an http or https URL, or None for any other value. The path,
    the query, the fragment and the user info never take part, because a gateway URL holds a
    token there."""
    try:
        parts = urlsplit(raw)
        host, port = parts.hostname, parts.port
    except ValueError:
        return None
    scheme = parts.scheme.lower()
    if scheme not in _DEFAULT_PORTS or not host:
        return None
    return scheme, host.removesuffix("."), port or _DEFAULT_PORTS[scheme]


def agent_routes_through(service_url: str, environ: Mapping[str, str]) -> str | None:
    """The name of the first variable of ``AGENT_BASE_URL_VARIABLES`` whose value names the same
    origin as *service_url*, or None. The agent then sends its model requests through the
    service, and the gateway handles memory for the session. It never returns or logs a value."""
    if (service := _origin(service_url)) is None:
        return None
    return next(
        (name for name in AGENT_BASE_URL_VARIABLES if _origin(environ.get(name) or "") == service),
        None,
    )


def _skip_hook(args: argparse.Namespace, variable: str) -> None:
    """Drain the event that the agent writes to stdin, so that its write never meets a closed
    pipe, then print the one line that tells why the hook did nothing."""
    with contextlib.suppress(Exception):
        if not (args.payload or sys.stdin.isatty()):
            sys.stdin.read()
    print(
        f"memtrunk hook {args.hook_command}: skipped. The agent already sends its requests "
        "through this service, so the gateway handles memory for this session. "
        f"Change {variable} or remove the hooks to choose one path.",
        file=sys.stderr,
    )


def run_hook(args: argparse.Namespace) -> int:
    if args.url and (variable := agent_routes_through(args.url, os.environ)):
        _skip_hook(args, variable)
        return 0
    _start_warm_service(args)
    try:
        asyncio.run(_run_hook_within_budget(args, _hook_input(args)))
    except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001 - a hook never blocks its CLI
        print(f"memtrunk hook {args.hook_command}: {_failure_detail(exc)}", file=sys.stderr)
    return _leave(0)


_HOST: Final = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")


class _RefuseKey(argparse.Action):
    """``hooks install --key`` is refused, with or without a value, and the message never repeats
    the value. The install writes no key, so the option exists only to explain that."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        parser.error(
            f"hooks install never writes a key. Export {KEY_VARIABLE} in the environment "
            "where the agent starts."
        )


def _remote_url(raw: str) -> str:
    """The service URL that ``hooks install --url`` writes. The scheme is ``https``, or ``http`` for
    a loopback host, and the scheme is stored in lower case. The URL holds a host and no user name,
    password, query or fragment, and a path prefix stays. Port 0 is not valid. One trailing slash
    goes. An error never repeats the URL, because a user can paste a credential into it."""
    if not raw or any(char.isspace() or not char.isprintable() for char in raw):
        raise argparse.ArgumentTypeError(
            "the URL must not be empty or hold a space or a control character"
        )
    if "?" in raw or "#" in raw:
        raise argparse.ArgumentTypeError("the URL must not hold a query or a fragment")
    try:
        parts = urlsplit(raw)
        host, port = parts.hostname, parts.port
    except ValueError:
        raise argparse.ArgumentTypeError("the URL host or port is not valid") from None
    if parts.scheme not in ("http", "https"):
        raise argparse.ArgumentTypeError(
            "the URL scheme must be https, or http for a loopback host"
        )
    if port == 0:
        raise argparse.ArgumentTypeError("the URL port must not be 0")
    if "@" in parts.netloc:
        raise argparse.ArgumentTypeError("the URL must not hold a user name or a password")
    if not host:
        raise argparse.ArgumentTypeError("the URL needs a host")
    address = _ip_address(host)
    if address is None and not _HOST.fullmatch(host):
        raise argparse.ArgumentTypeError("the URL host or port is not valid")
    if (
        parts.scheme == "http"
        and host != "localhost"
        and not (address is not None and address.is_loopback)
    ):
        raise argparse.ArgumentTypeError("the URL scheme http is allowed for a loopback host only")
    return (parts.scheme + raw[len(parts.scheme) :]).removesuffix("/")


def _ip_address(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    with contextlib.suppress(ValueError):
        return ipaddress.ip_address(host)
    return None


@dataclass(frozen=True, slots=True)
class _Install:
    """What ``hooks install`` writes: the executable, and for every hook and the MCP server of
    this install either the one data directory they open or, in remote mode, the service *url*
    they call. A remote install writes no data directory."""

    command: str
    data_dir: str
    url: str | None = None

    @property
    def target(self) -> list[str]:
        return ["--url", self.url] if self.url else ["--data-dir", self.data_dir]

    def hook(self, name: str) -> str:
        return f"{shlex.quote(self.command)} hook {name} {shlex.join(self.target)}"

    @property
    def mcp_args(self) -> list[str]:
        return ["mcp", *self.target]


def _with_hook(
    settings: dict[str, Any],
    event: str,
    install: _Install,
    name: str,
    *,
    matcher: str | None = None,
    label: str | None = None,
    limits: Mapping[str, Any] | None = None,
) -> None:
    """Add the ``hook <name>`` command under *event*, with the client's own *limits* fields. An
    older memtrunk command for the same hook gets the new command and limits in its place, so a
    second install never runs a hook twice."""
    command = install.hook(name)
    own = {f"{install.command} hook {name}", f"{shlex.quote(install.command)} hook {name}"}
    groups = settings.setdefault("hooks", {}).setdefault(event, [])
    for group in groups:
        for hook in group.get("hooks", []):
            if (existing := str(hook.get("command"))) in own or existing.startswith(
                tuple(f"{prefix} " for prefix in own)
            ):
                hook["command"] = command
                hook.update(limits or {})
                return
    hook = {"type": "command", "command": command} | ({"name": label} if label else {})
    hook |= limits or {}
    groups.append(({"matcher": matcher} if matcher else {}) | {"hooks": [hook]})


def _is_own_server(entry: Any, install: _Install) -> bool:
    """True for a ``memtrunk`` server that this install, or an older one, wrote: the same command
    with ``mcp`` as its first argument."""
    return (
        isinstance(entry, dict)
        and entry.get("command") == install.command
        and (entry.get("args") or [])[:1] == ["mcp"]
    )


def _with_server(
    settings: dict[str, Any], install: _Install, key_reference: str | None = None
) -> None:
    """Add the ``memtrunk`` server, or replace ours. A ``memtrunk`` server of the user, with
    another command, stays as it is, and one line says so. A remote install of a client that
    passes only the variables that a server lists names the key variable in *key_reference*, the
    way that client reads a variable. The reference holds no value."""
    servers = settings.setdefault("mcpServers", {})
    if "memtrunk" in servers and not _is_own_server(servers["memtrunk"], install):
        print(
            "hooks install: the memtrunk server that is already there runs another command, so "
            "it stays as it is. Edit it by hand to use this install",
            file=sys.stderr,
        )
        return
    servers["memtrunk"] = {"command": install.command, "args": install.mcp_args} | (
        {"env": {KEY_VARIABLE: key_reference}} if install.url and key_reference else {}
    )


def _without_own_server(settings: dict[str, Any], install: _Install) -> None:
    """Drop the ``memtrunk`` server that an older install wrote here. Claude Code reads its MCP
    servers from ``.mcp.json`` and ``~/.claude.json``, never from this file. A server of the user
    stays: it must run the same command with ``mcp`` as its first argument."""
    servers = settings.get("mcpServers")
    if not isinstance(servers, dict):
        return
    if _is_own_server(servers.get("memtrunk"), install):
        del servers["memtrunk"]
        if not servers:
            del settings["mcpServers"]


def _claude_code(settings: dict[str, Any], install: _Install) -> None:
    _without_own_server(settings, install)
    _with_hook(settings, "UserPromptSubmit", install, "recall")
    _with_hook(settings, "Stop", install, "capture-turn")
    _with_hook(settings, "Stop", install, "consolidate", limits=_CLAUDE_CONSOLIDATE_LIMITS)


def _gemini(settings: dict[str, Any], install: _Install) -> None:
    _with_server(settings, install, f"${KEY_VARIABLE}")
    for event, name in (
        ("BeforeAgent", "recall"),
        ("AfterAgent", "capture-turn"),
        ("AfterAgent", "consolidate"),
    ):
        limits = _GEMINI_CONSOLIDATE_LIMITS if name == "consolidate" else None
        _with_hook(
            settings, event, install, name, matcher="*", label=f"memtrunk-{name}", limits=limits
        )


def _cursor(settings: dict[str, Any], install: _Install) -> None:
    _with_server(settings, install, f"${{env:{KEY_VARIABLE}}}")


# Claude Code runs an async hook in the background, so a digest never holds the next prompt, and
# stops it after "timeout" seconds. Gemini CLI runs every hook in the agent loop and stops it after
# "timeout" milliseconds (default 60000), so the hook has to end well before that. Both limits sit
# above _CONSOLIDATE_BUDGET_SEC, so the hook ends itself first and hands its jobs back.
_CLAUDE_CONSOLIDATE_LIMITS: Final = {"timeout": 60, "async": True}
_GEMINI_CONSOLIDATE_LIMITS: Final = {"timeout": 45000}
_CONFIG_PATHS: Final = {
    "claude-code": ".claude/settings.json",
    "cursor": ".cursor/mcp.json",
    "codex": ".codex/config.toml",
    "gemini": ".gemini/settings.json",
}
_JSON_MERGERS: Final[dict[str, Callable[[dict[str, Any], _Install], None]]] = {
    "claude-code": _claude_code,
    "cursor": _cursor,
    "gemini": _gemini,
}
_CLAUDE_PROJECT_SERVERS: Final = ".mcp.json"


def _merge_json(
    existing: str, install: _Install, apply: Callable[[dict[str, Any], _Install], None]
) -> str:
    settings = json.loads(existing) if existing.strip() else {}
    if not isinstance(settings, dict):
        raise ValueError("the settings file is not a JSON object")
    apply(settings, install)
    return json.dumps(settings, indent=2) + "\n"


_TOML_ARRAY: Final = r"""\[(?:[^\]"']|"(?:[^"\\]|\\.)*"|'[^']*')*\]"""


def _set_array(text: str, key: str, value: list[str]) -> str:
    """*text* with the first ``key = [...]`` line replaced by *value*."""
    return re.sub(
        rf"^{key}\s*=\s*{_TOML_ARRAY}",
        lambda _m: f"{key} = {json.dumps(value)}",
        text,
        count=1,
        flags=re.MULTILINE,
    )


def _env_vars(server: Mapping[str, Any], install: _Install) -> list[Any]:
    """The ``env_vars`` of the ``memtrunk`` server table that Codex passes to the server. A remote
    install adds the key variable to the names that are there, and a local install removes it."""
    listed = server.get("env_vars")
    names = listed if isinstance(listed, list) else []
    if install.url:
        return names if KEY_VARIABLE in names else [*names, KEY_VARIABLE]
    return [name for name in names if name != KEY_VARIABLE]


def _own_server_table(body: str, server: Mapping[str, Any], install: _Install) -> str:
    """*body* of our ``[mcp_servers.memtrunk]`` table with the args and ``env_vars`` of *install*."""
    body = _set_array(body, "args", install.mcp_args)
    if (wanted := _env_vars(server, install)) == server.get("env_vars", []):
        return body
    body = re.sub(rf"^env_vars\s*=\s*{_TOML_ARRAY}[^\n]*\n?", "", body, count=1, flags=re.MULTILINE)
    if not wanted:
        return body
    return re.sub(
        r"^(args = .*)$",
        lambda m: f"{m.group(1)}\nenv_vars = {json.dumps(wanted)}",
        body,
        count=1,
        flags=re.MULTILINE,
    )


def _merge_codex(existing: str, install: _Install) -> str:
    """*existing* config.toml text plus memtrunk's MCP server table and ``notify`` entry. Each is
    added when absent. An entry from an older memtrunk install, or from one of another mode, runs
    the same command and gets the data directory or the service URL. A ``notify`` that the user
    owns stays. ``notify`` is a top-level key, so it goes ahead of every table; the table is
    appended. A remote install lists the key variable in the ``env_vars`` of the table, by name."""
    parsed = tomllib.loads(existing)
    text = existing
    notify_command = [install.command, "hook", "capture-turn", *install.target]
    if (server := parsed.get("mcp_servers", {}).get("memtrunk")) is None:
        table = (
            f"[mcp_servers.memtrunk]\ncommand = {json.dumps(install.command)}\n"
            f"args = {json.dumps(install.mcp_args)}\n"
            + (f"env_vars = {json.dumps([KEY_VARIABLE])}\n" if install.url else "")
        )
        text = f"{text.rstrip()}\n\n{table}" if text.strip() else table
    elif server.get("command") == install.command and (server.get("args") or [])[:1] == ["mcp"]:
        text = re.sub(
            r"(?ms)^(\[mcp_servers\.memtrunk\][^\n]*\n)(.*?)(?=^\[|\Z)",
            lambda m: m.group(1) + _own_server_table(m.group(2), server, install),
            text,
            count=1,
        )
        wanted = _env_vars(server, install)
        if text == existing and (
            server.get("args") != install.mcp_args or wanted != server.get("env_vars", [])
        ):
            print(
                "codex: the memtrunk server is not a [mcp_servers.memtrunk] table, so its args "
                f"stay as they are. Set them to {json.dumps(install.mcp_args)}"
                + (f" and its env_vars to {json.dumps(wanted)}" if install.url else "")
                + " by hand",
                file=sys.stderr,
            )
    if (notify := parsed.get("notify")) is None:
        entry = f"notify = {json.dumps(notify_command)}\n"
        text = f"{entry}\n{text}" if text.strip() else entry
    elif isinstance(notify, list) and notify[:3] == notify_command[:3]:
        first_table = re.search(r"(?m)^\[", text)
        cut = first_table.start() if first_table else len(text)
        text = _set_array(text[:cut], "notify", notify_command) + text[cut:]
    else:
        print("codex: notify is already set; left unchanged", file=sys.stderr)
    tomllib.loads(text)
    return text


def _model_failure(exc: Exception) -> str:
    return " ".join(str(exc).split()) if isinstance(exc, LocalModelError) else type(exc).__name__


def run_model_fetch(args: argparse.Namespace) -> int:
    """Fetch the in-process model into its cache and check it. Nothing is stored in a database."""
    try:
        path = ensure_model()
    except Exception as exc:  # noqa: BLE001 - one line, then a non-zero exit
        print(f"model fetch: {_model_failure(exc)}", file=sys.stderr)
        return 1
    print(f"model fetch: the embedding model is ready in {path}", file=sys.stderr)
    return 0


_STATUS_FIELDS: Final = (
    "dataDir",
    "embeddingProvider",
    "embeddingModel",
    "denseLive",
    "modelCached",
    "consolidationEnabled",
    "summarizerProtocol",
    "summarizerHost",
    "consolidationResumesAt",
    "embeddedCount",
    "unembeddedCount",
    "rerankerProvider",
    "llmEndpointConfigured",
)


def _plain(value: Any) -> str:
    return (
        str(value).lower() if isinstance(value, bool) else "none" if value is None else str(value)
    )


def _status_lines(status: Mapping[str, Any]) -> list[str]:
    tiers = ", ".join(f"{tier} {count}" for tier, count in sorted(status["tierCounts"].items()))
    return [
        *(f"{name}: {_plain(status[name])}" for name in _STATUS_FIELDS if name in status),
        f"tiers: {tiers or 'none'}",
        *(f"warning: {warning}" for warning in status["warnings"]),
    ]


def _duration(seconds: float) -> str:
    minutes, rest = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return (
        " ".join(f"{n}{unit}" for n, unit in ((hours, "h"), (minutes, "m"), (rest, "s")) if n)
        or "0s"
    )


def _service_status() -> dict[str, Any]:
    """What ``status`` says about the warm local service. It starts nothing and creates nothing."""
    settings = get_memory_settings()
    if sys.platform == "win32":
        return {"state": "off", "reason": "this platform has no warm service"}
    if settings.memory_local_service_idle_minutes <= 0:
        return {"state": "off", "reason": "MEMORY_LOCAL_SERVICE_IDLE_MINUTES is 0"}
    return local_service_client.describe(settings.config_dir)


def _service_lines(service: Mapping[str, Any]) -> list[str]:
    if service["state"] != "running":
        reason = f", {service['reason']}" if service.get("reason") else ""
        return [f"service: {service['state']}{reason}"]
    resident = service.get("residentBytes")
    return [
        "service: running",
        f"servicePid: {service['pid']}",
        f"serviceVersion: {service['version']}",
        f"serviceUptime: {_duration(service['uptimeSeconds'])}",
        f"serviceIdleLeft: {_duration(service['idleLeftSeconds'])}",
        f"serviceMemory: {round(resident / 1_000_000)} MB"
        if resident
        else "serviceMemory: unknown",
    ]


class _NoDatabase(Exception):
    """The data directory holds no database. ``status`` reads and never creates one."""


def _require_database() -> None:
    url = make_url(memory_database_url())
    if url.get_backend_name() != "sqlite" or url.database in (None, "", ":memory:"):
        return
    if not Path(url.database).is_file():
        raise _NoDatabase(
            f"no database at {url.database}\n"
            "memtrunk status: pass --data-dir with the directory that hooks install wrote, "
            "or set MEMTRUNK_CONFIG_DIR. A remote install (hooks install --url) has no local "
            "database, so status has nothing to show for it"
        )


async def _status(args: argparse.Namespace) -> dict[str, Any]:
    _require_database()
    async with _transport(args) as send:
        result = await _call_tool(send, "memory_status", {})
    if result.get("isError") or not isinstance(status := result.get("structuredContent"), dict):
        raise _HookFailure(_text(result.get("content", [{}])[0].get("text")))
    return status


def _selection_status_lines() -> list[str]:
    """One line about local selection, and none when the user set it to ``off``. The line says
    where the artifact comes from, or what keeps selection off. It loads no model."""
    settings = get_memory_settings()
    if (
        "memory_local_selection" in settings.model_fields_set
        and settings.memory_local_selection == "off"
    ):
        return []
    if reason := selection_blocker(settings):
        return [f"selection: off, {reason}"]
    path = _installed_selection_path(settings)
    return [f"selection: on, artifact source: {artifact_source(path)}"] if path else []


def run_status(args: argparse.Namespace) -> int:
    """Print which recall is live and why. It loads no model, downloads nothing and exits non-zero
    only when it cannot read the settings or find the database. Without ``--data-dir`` and
    ``MEMTRUNK_CONFIG_DIR`` it reads the default directory of ``hooks install``."""
    if not args.data_dir and not os.environ.get("MEMTRUNK_CONFIG_DIR"):
        use_data_dir(DEFAULT_DATA_DIR)
    try:
        status = asyncio.run(_status(args))
    except _NoDatabase as exc:
        print(f"memtrunk status: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - one line, then a non-zero exit
        print(f"memtrunk status: {_failure_detail(exc)}", file=sys.stderr)
        return 1
    service = _service_status()
    print(
        json.dumps(status | {"localService": service}, indent=2, sort_keys=True)
        if args.json
        else "\n".join(
            [*_status_lines(status), *_service_lines(service), *_selection_status_lines()]
        )
    )
    return 0


def run_service(args: argparse.Namespace) -> int:
    """``service stop``: ask the warm local service of the data directory to exit."""
    if not args.data_dir and not os.environ.get("MEMTRUNK_CONFIG_DIR"):
        use_data_dir(DEFAULT_DATA_DIR)
    if sys.platform == "win32":
        print("service: not running, this platform has no warm service")
        return 0
    outcome = local_service_client.stop(get_memory_settings().config_dir)
    print(f"service: {outcome}")
    return 1 if outcome == "still running" else 0


def _fetch_model_for_install(command: str) -> None:
    """Fetch the model that a ``local`` provider needs. A failure never fails the install."""
    if local_engine_provider() != "local":
        return
    try:
        path = ensure_model()
    except Exception as exc:  # noqa: BLE001 - the install keeps its config
        print(
            f"hooks install: the embedding model is not ready ({_model_failure(exc)}). Recall is "
            f"lexical until it is present. Run `{shlex.quote(command)} model fetch` to fetch it.",
            file=sys.stderr,
        )
        return
    print(f"hooks install: the embedding model is ready in {path}", file=sys.stderr)


def use_data_dir(data_dir: str | None) -> None:
    """Make *data_dir* the directory of the local database, before any setting loads."""
    if data_dir:
        os.environ["MEMTRUNK_CONFIG_DIR"] = str(Path(data_dir).expanduser().absolute())
        get_memory_settings.cache_clear()


def _changed(client: str, existing: str, merged: str) -> bool:
    """True when *merged* differs from *existing*. A JSON file counts by content, so another
    layout of the same settings stays as the user wrote it."""
    if client == "codex" or not existing.strip():
        return merged != existing
    return json.loads(existing) != json.loads(merged)


def _warn_about_older_data(data_dir: str) -> None:
    """Older hooks wrote ``./data/memtrunk.db`` of each working directory. After an install that
    names another directory, nothing reads that file, so the install says so."""
    old = Path.cwd() / "data" / "memtrunk.db"
    if old.is_file() and old.parent.resolve() != Path(data_dir).resolve():
        print(
            f"hooks install: memory that older hooks wrote to {old} is not read from {data_dir}. "
            f"To keep it, run `hooks install --data-dir {old.parent}`, "
            f"or, when no {old.name} exists there yet, copy {old.name} into {data_dir}.",
            file=sys.stderr,
        )


def _install_into(path: Path, merge: Callable[[str], str], args: argparse.Namespace) -> bool | None:
    """Merge into one config file. Returns True when it wrote the file, False when it left it as
    it was, and None when the file could not be merged."""
    raw = ""
    if path.exists():
        with path.open(encoding="utf-8", newline="") as handle:
            raw = handle.read()
    crlf = "\r\n" in raw
    existing = raw.replace("\r\n", "\n")
    try:
        merged = merge(existing)
    except ValueError as exc:  # JSONDecodeError and TOMLDecodeError are both ValueErrors
        print(f"hooks install: {path} was not changed: {exc}", file=sys.stderr)
        return None
    if args.print or args.dry_run:
        print(f"==> {path}", file=sys.stderr)
        print(merged, end="")
        if args.dry_run:
            print(f"dry run: would write {path}", file=sys.stderr)
        return False
    if not _changed(args.client, existing, merged):
        print(f"hooks install: {path} unchanged", file=sys.stderr)
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(merged.replace("\n", "\r\n") if crlf else merged, encoding="utf-8", newline="")
    print(f"hooks install: {'updated' if existing else 'wrote'} {path}", file=sys.stderr)
    return True


def _claude_server_note(install: _Install, root: Path, args: argparse.Namespace) -> None:
    """Claude Code reads MCP servers from ``.mcp.json`` of the project and from ``~/.claude.json``.
    The install writes the first, and for the second it prints the command, because that file
    holds more than servers and belongs to ``claude mcp``."""
    if args.scope == "project":
        print(
            f"hooks install: Claude Code asks you to approve the project server memtrunk in "
            f"{root / _CLAUDE_PROJECT_SERVERS} at its next start",
            file=sys.stderr,
        )
        return
    server = shlex.join([install.command, *install.mcp_args])
    print(
        "hooks install: Claude Code does not read MCP servers from settings.json. "
        f"Run: claude mcp add --scope user memtrunk -- {server}",
        file=sys.stderr,
    )


def _remote_notes(install: _Install) -> None:
    """The lines that follow a remote install: no local state, where the key comes from, and
    whether the agent already sends its requests through the service. They never show a key or a
    base URL."""
    print(
        "hooks install: remote mode needs no local database and no embedding model, "
        "so the model download is skipped.",
        file=sys.stderr,
    )
    print(
        f"hooks install: export {KEY_VARIABLE} in the environment where the agent starts. "
        "The hooks and the MCP entry read the key from that variable. "
        "The key is never written to a file.",
        file=sys.stderr,
    )
    if not os.environ.get(KEY_VARIABLE):
        print(f"hooks install: {KEY_VARIABLE} is not set in this shell.", file=sys.stderr)
    if install.url and (variable := agent_routes_through(install.url, os.environ)):
        print(
            f"hooks install: {variable} already sends this agent's requests through this "
            "service, so the hooks will skip and the gateway handles memory. "
            f"Remove {variable} or the hooks to choose one path.",
            file=sys.stderr,
        )


def run_hooks_install(args: argparse.Namespace) -> int:
    executable = os.path.expanduser(args.executable)
    install = _Install(
        executable, str(Path(args.data_dir or DEFAULT_DATA_DIR).expanduser().absolute()), args.url
    )
    if install.url:
        service = urlsplit(install.url)
        print(
            f"hooks install: remote mode, service {service.scheme}://{service.netloc}",
            file=sys.stderr,
        )
    root = (
        Path(args.target_dir).expanduser()
        if args.target_dir
        else (Path.home() if args.scope == "user" else Path.cwd())
    )
    if args.client == "codex":

        def merge_config(existing: str) -> str:
            return _merge_codex(existing, install)
    else:

        def merge_config(existing: str) -> str:
            return _merge_json(existing, install, _JSON_MERGERS[args.client])

    outcomes = [_install_into(root / _CONFIG_PATHS[args.client], merge_config, args)]
    claude_server = args.client == "claude-code"
    if claude_server and args.scope == "project":
        outcomes.append(
            _install_into(
                root / _CLAUDE_PROJECT_SERVERS,
                lambda existing: _merge_json(existing, install, _with_server),
                args,
            )
        )
    if None in outcomes:
        return 1
    if claude_server and (args.scope == "user" or outcomes[-1]):
        _claude_server_note(install, root, args)
    if install.url:
        _remote_notes(install)
    if args.print or args.dry_run or install.url:
        return 0
    _warn_about_older_data(install.data_dir)
    if not args.no_model_download:
        _fetch_model_for_install(executable)
    return 0


def _add_transport_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--data-dir",
        help="the directory of the local database (MEMTRUNK_CONFIG_DIR; default: ./data)",
    )
    parser.add_argument(
        "--user-id",
        default=os.environ.get("MEMTRUNK_USER_ID") or DEFAULT_USER,
        help=f"the user a local (in-process) run acts as (MEMTRUNK_USER_ID, default {DEFAULT_USER})",
    )
    parser.add_argument(
        "--url",
        default=os.environ.get("MEMTRUNK_MEMORY_URL"),
        help="a running memory service to forward to instead of the local engine "
        "(MEMTRUNK_MEMORY_URL)",
    )
    parser.add_argument(
        "--key",
        default=os.environ.get("MEMTRUNK_MEMORY_KEY"),
        help="the service API key for --url; prefer the MEMTRUNK_MEMORY_KEY variable, since "
        "arguments are visible to other local processes",
    )


def _seconds(text: str) -> float:
    try:
        seconds = float(text)
    except ValueError:
        seconds = 0.0
    if seconds <= 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not a positive number of seconds")
    return seconds


def add_commands(commands: Any) -> None:
    """Register ``mcp``, ``hook`` and ``hooks`` on the CLI's subparsers."""
    mcp = commands.add_parser("mcp", help="the MCP memory server: stdio, or --http for HTTP")
    _add_transport_args(mcp)
    mcp.add_argument("--http", action="store_true", help="serve Streamable HTTP, like the default")
    mcp.add_argument("--host", help="bind address for --http (default: HOST or 127.0.0.1)")
    mcp.add_argument("--port", type=int, help="port for --http (default: the service port)")

    hook = commands.add_parser("hook", help="one coding-CLI lifecycle event (event JSON on stdin)")
    hook_commands = hook.add_subparsers(dest="hook_command", required=True)
    for name, help_text in (
        ("capture-turn", "store the event's user and assistant turn in the session inbox"),
        ("consolidate", "queue the event's session, and write digests when a summarizer is set"),
        ("recall", "print the memories relevant to the event's prompt as added context"),
    ):
        sub = hook_commands.add_parser(name, help=help_text)
        _add_transport_args(sub)
        sub.add_argument("payload", nargs="?", help="the event JSON, when not on stdin (Codex)")
        sub.add_argument("--session-id", help="default: the event's session, else per project+day")
        sub.add_argument("--project", help="default: the event's cwd, else the working directory")
        sub.add_argument("--role", choices=["user", "assistant"], default="user")
        sub.add_argument("--content", help="capture-turn: one turn's text, instead of the event's")
        sub.add_argument("--query", help="recall: the text to look up, instead of the prompt")
        sub.add_argument("--transcript-path", help="capture-turn: a JSONL transcript to read")
        sub.add_argument("--wait", action="store_true", help="consolidate: run a tick now")
        sub.add_argument(
            "--time-limit",
            type=_seconds,
            help="stop the hook after this many seconds, with --wait too (default: the hook's own)",
        )
        sub.add_argument("--raw", action="store_true", help="recall: plain text, not JSON")

    hooks = commands.add_parser("hooks", help="wire memtrunk into a coding CLI")
    hooks_commands = hooks.add_subparsers(dest="hooks_command", required=True)
    install = hooks_commands.add_parser("install", help="merge MCP and hook config into a client")
    install.add_argument("--client", required=True, choices=CLIENTS)
    install.add_argument("--scope", choices=["user", "project"], default="project")
    install.add_argument("--target-dir", help="the directory holding the client's config folder")
    install.add_argument(
        "--command",
        dest="executable",
        default=DEFAULT_COMMAND,
        help="the memtrunk executable to run, one path (a leading ~ expands)",
    )
    where = install.add_mutually_exclusive_group()
    where.add_argument(
        "--data-dir",
        help="the directory of the local database, written into every command "
        f"(default {DEFAULT_DATA_DIR})",
    )
    where.add_argument(
        "--url",
        type=_remote_url,
        help="remote mode: the memory service that every hook and the MCP entry call, "
        f"https, or http for a loopback host. The key comes from {KEY_VARIABLE} at run time "
        "and is never written",
    )
    install.add_argument("--key", action=_RefuseKey, nargs="?", help=argparse.SUPPRESS)
    install.add_argument(
        "--no-model-download",
        action="store_true",
        help="do not fetch the embedding model now (memtrunk model fetch does it later)",
    )
    install.add_argument("--dry-run", action="store_true", help="print the result, write nothing")
    install.add_argument("--print", action="store_true", help="print the result, write nothing")

    status = commands.add_parser("status", help="which recall is live, and why")
    status.add_argument(
        "--data-dir",
        help="the directory of the local database (MEMTRUNK_CONFIG_DIR; "
        f"default: {DEFAULT_DATA_DIR}, as in hooks install)",
    )
    status.add_argument("--json", action="store_true", help="print the whole status as JSON")
    status.set_defaults(
        url=None, key=None, user_id=os.environ.get("MEMTRUNK_USER_ID") or DEFAULT_USER
    )
    service = commands.add_parser("service", help="the warm local service of the hook commands")
    service_commands = service.add_subparsers(dest="service_command", required=True)
    stop = service_commands.add_parser("stop", help="ask the service to exit")
    stop.add_argument(
        "--data-dir",
        help="the directory of the local database (MEMTRUNK_CONFIG_DIR; "
        f"default: {DEFAULT_DATA_DIR}, as in hooks install)",
    )
    model = commands.add_parser("model", help="the in-process embedding model")
    model_commands = model.add_subparsers(dest="model_command", required=True)
    model_commands.add_parser("fetch", help="download the model into its cache and check it")
