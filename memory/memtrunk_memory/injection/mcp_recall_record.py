"""The telemetry writes of one MCP ``memory_recall`` call."""

from __future__ import annotations

from typing import Any

from ..observability import low_confidence_alert
from ..repositories import injection_event, recall_stat
from ..repositories.session_memory import record_access
from ..retrieval.agent_recall import NO_AGENT_ROWS, AgentRecallPolicy
from ..retrieval.recall import effective_recall_config_fingerprint
from ..shared.platform.engine import get_memory_sessionmaker
from ..shared.platform.logs import logger
from ..shared.request_context import get_request_id
from ..shared.runtime_config import get_settings, low_confidence_floor_default, server_settings
from .injection import effective_injection_max_chars


async def _persist_mcp_recall(
    *,
    user_id: str,
    session_id: str | None,
    project: str | None,
    rows: list[dict[str, Any]],
    rendered_ids: list[int],
    rendered_chars: list[int],
    block_chars: int,
    stamp_iso: str,
    agent_policy: AgentRecallPolicy = NO_AGENT_ROWS,
) -> None:
    """Best-effort recall telemetry for one MCP recall, each write in its own transaction.

    Mirrors the proxy path's three writes so the usefulness judge, half-life decay and
    suppression gates see an MCP recall exactly like an injected one: the per-recall stat,
    the injection event (only for a session-scoped, non-empty recall — an event with no
    session can never join to captured content), and the access-count bump.
    """
    top_relevance = low_confidence_alert.top_relevance(rows)
    if not rows:
        outcome = "empty"
    elif top_relevance is None:
        outcome = "unscored"
    else:
        outcome = "injected"
    try:
        async with get_memory_sessionmaker()() as db:
            await recall_stat.record_summary(
                db,
                user_id=user_id,
                project=project,
                top_relevance=top_relevance,
                tiers=[row.get("tier", "episodic") for row in rows],
                outcome=outcome,
                low_confidence_floor=server_settings().get(
                    "memoryLowConfidenceFloor", low_confidence_floor_default()
                ),
            )
            await db.commit()
    except Exception as exc:  # noqa: BLE001 — best-effort, never breaks the tool call
        logger.debug(f"[memory] mcp recall-summary persist failed: {type(exc).__name__}")
    if session_id and rows:
        try:
            async with get_memory_sessionmaker()() as db:
                await injection_event.record(
                    db,
                    ts=stamp_iso,
                    correlation_id=get_request_id(),
                    user_id=user_id,
                    session_id=session_id,
                    agent_id=None,
                    parent_agent_id=None,
                    project=project,
                    outcome=outcome,
                    top_relevance=top_relevance,
                    row_count=len(rows),
                    injected_chars=block_chars,
                    candidate_ids=[row["id"] for row in rows],
                    candidate_scores=[row.get("score") for row in rows],
                    candidate_dense_scores=[row.get("denseScore") for row in rows],
                    rendered_ids=rendered_ids,
                    pool_ids=[],
                    config_fingerprint=(
                        f"{effective_recall_config_fingerprint()}"
                        f"{agent_policy.fingerprint_suffix()};"
                        f"maxChars={effective_injection_max_chars()};surface=mcp"
                    ),
                    rendered_chars=(
                        rendered_chars
                        if rendered_ids and get_settings().memory_outcome_v2_enabled
                        else None
                    ),
                )
                await db.commit()
        except Exception as exc:  # noqa: BLE001 — best-effort, never breaks the tool call
            logger.debug(f"[memory] mcp injection-event persist failed: {type(exc).__name__}")
    if rows:
        try:
            await record_access(
                get_memory_sessionmaker(),
                memory_ids=[row["id"] for row in rows],
                stamp_iso=stamp_iso,
            )
        except Exception as exc:  # noqa: BLE001 — best-effort, never breaks the tool call
            logger.debug(f"[memory] mcp access-count bump failed: {type(exc).__name__}")
