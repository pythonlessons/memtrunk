"""Memory settings: the console view and the admin write.

``memoryEmbedderAuthToken`` and each endpoint's ``authToken`` are write-only: the view exposes
only presence booleans and the audit rows carry a redacted marker or the masked projection.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

from ..shared.platform.engine import get_memory_sessionmaker
from ..clients.embedder_client import (
    EmbedderEndpointConfig,
    clear_onnx_batch_size_override_accepted,
    push_onnx_batch_size,
    push_reranker_enabled,
    reset_model_singletons,
    stored_reranker_enabled,
)
from ..shared.knob_store import knob_snapshot, set_knobs
from ..shared.platform.logs import logger
from ..shared.runtime_config import (
    SUBAGENT_TURN_FACTS_MODES,
    SUBAGENT_TURN_FACTS_SPEND_SHARE_MAX,
    SUBAGENT_TURN_FACTS_USER_ID_CHARS_MAX,
    SUBAGENT_TURN_FACTS_USER_IDS_MAX,
    is_valid_turn_facts_user_id,
)
from ..shared.settings_recall_limits import (
    MAX_LEXICAL_ROWS,
    MAX_LEXICAL_TERMS,
    MAX_RECALL_CONCURRENT,
    MAX_RECALL_MS,
    MAX_RECALL_WAIT_MS,
)
from ..shared.text_scrub import REDACTED
from .envelope import AdminCall, AdminResult, AuditEvent, MemoryActor, MemoryAdminError
from .settings_view import (
    embedder_health_view,
    masked_embedder_endpoints,
    memory_setting_keys,
    memory_settings_view,
)

# Settings whose value is captured when an embedder client is constructed, so changing any of them
# must reset the model singletons for the change to reach the next embed. memoryRerankMaxChars is
# deliberately NOT here: rerank.py re-reads it per call, so it is already live, and resetting would
# discard an already-loaded remote reranker client.
SIDECAR_CONNECTION_KEYS = frozenset(
    {
        "memoryEmbedderUrl",
        "memoryEmbedderAuthToken",
        "memoryEmbedderEndpoints",
        "memoryEmbedderTimeoutSec",
        "memoryRerankerEnabled",
        "memoryEmbedderEnabled",
    }
)

# The embedder alert throttle divides by the first key, so a stored 0 or None would raise. A stored 0
# in the second key would alert on the first failed probe, before the transient-failure guard applies.
ALERT_COUNT_KEYS = ("embedderHealthThrottleHours", "embedderHealthMinConsecutiveFailures")


def _validate_subagent_turn_facts(updates: dict[str, Any]) -> None:
    """Refuse a bad value of the four turn-facts keys before it is stored.

    The readers in ``runtime_config`` also fall back on a bad stored value, but a save that the
    reader would ignore would only hide the mistake from the admin.
    """
    if "memorySubagentTurnFactsMode" in updates and (
        updates["memorySubagentTurnFactsMode"] not in SUBAGENT_TURN_FACTS_MODES
    ):
        raise MemoryAdminError(
            422, f"memorySubagentTurnFactsMode must be one of {', '.join(SUBAGENT_TURN_FACTS_MODES)}"
        )
    if "memorySubagentTurnFactsUserIds" in updates:
        ids = updates["memorySubagentTurnFactsUserIds"]
        if not isinstance(ids, list) or len(ids) > SUBAGENT_TURN_FACTS_USER_IDS_MAX:
            raise MemoryAdminError(
                422,
                "memorySubagentTurnFactsUserIds must be a list of at most "
                f"{SUBAGENT_TURN_FACTS_USER_IDS_MAX} user ids",
            )
        if not all(is_valid_turn_facts_user_id(entry) for entry in ids):
            raise MemoryAdminError(
                422,
                "memorySubagentTurnFactsUserIds entries must be non-blank strings of at most "
                f"{SUBAGENT_TURN_FACTS_USER_ID_CHARS_MAX} characters, with no outer whitespace",
            )
        if len(set(ids)) != len(ids):
            raise MemoryAdminError(422, "memorySubagentTurnFactsUserIds entries must be unique")
    for key, hi in (
        ("memorySubagentTurnFactsSpendSharePct", SUBAGENT_TURN_FACTS_SPEND_SHARE_MAX),
        ("memorySubagentTurnFactsOnSharePct", 100),
    ):
        if key in updates and not (type(value := updates[key]) is int and 0 <= value <= hi):
            raise MemoryAdminError(422, f"{key} must be an integer from 0 to {hi}")


def _validate_recall_limits(updates: dict[str, Any]) -> None:
    """Refuse a bad value of a recall limit before it is stored. Null follows the env value."""
    for key, hi in (
        ("memoryRecallMaxMs", MAX_RECALL_MS),
        ("memoryRecallMaxConcurrent", MAX_RECALL_CONCURRENT),
        ("memoryRecallMaxWaitMs", MAX_RECALL_WAIT_MS),
        ("memoryLexicalMaxTerms", MAX_LEXICAL_TERMS),
        ("memoryLexicalMaxRows", MAX_LEXICAL_ROWS),
    ):
        value = updates.get(key)
        if value is not None and not (type(value) is int and 0 <= value <= hi):
            raise MemoryAdminError(422, f"{key} must be an integer from 0 to {hi}")
    if not isinstance(updates.get("memoryRecallStopOnDisconnect"), bool | None):
        raise MemoryAdminError(422, "memoryRecallStopOnDisconnect must be true or false")


async def get_settings(actor: MemoryActor, call: AdminCall) -> AdminResult:
    view = memory_settings_view(knob_snapshot())
    async with get_memory_sessionmaker()() as session:
        view["embedderHealth"] = await embedder_health_view(session)
    return AdminResult(view)


def merged_embedder_endpoints(
    incoming: list[dict[str, Any]], stored: list[Any] | None
) -> list[dict[str, Any]]:
    """Resolve each incoming memoryEmbedderEndpoints entry's authToken against the CURRENTLY STORED
    list, so a PUT that doesn't retype an entry's token doesn't clear it.

    The list can never be "omitted" the way a scalar field can: a PUT must resend every entry on ANY
    edit, even a pure reorder. One entry's authToken should still behave as if omission meant
    "unchanged", mirroring memoryEmbedderAuthToken one level down; without this, saving the list for
    any reason would clear the authToken of every entry the admin didn't just retype.

    Matched by url (rstrip("/")), since an admin may reorder the list in the same PUT. A url with no
    stored match keeps its incoming value verbatim. An explicit non-null authToken always wins,
    including an empty string, which clears the stored token.
    """
    stored_tokens = {
        str(entry["url"]).rstrip("/"): entry.get("authToken")
        for entry in stored or []
        if isinstance(entry, dict) and entry.get("url")
    }
    return [
        entry
        if entry.get("authToken") is not None
        else {**entry, "authToken": stored_tokens.get(str(entry["url"]).rstrip("/"))}
        for entry in incoming
    ]


# The reranker push can wait on a model load in the embedder, which would hold the settings save.
# It runs after the save as a task that pushes the stored switch as it is when the task runs, so
# any order of saves ends on the last stored value. The lock keeps two pushes from overlapping.
# The set holds each running task so that it is not garbage-collected.
_reranker_push_lock = asyncio.Lock()
_reranker_push_tasks: set[asyncio.Task[None]] = set()


async def _push_stored_reranker_switch(endpoints: Sequence[EmbedderEndpointConfig] | None) -> None:
    try:
        async with _reranker_push_lock:
            await push_reranker_enabled(stored_reranker_enabled(), endpoints=endpoints)
    except Exception as exc:  # noqa: BLE001 — DB write already committed
        logger.warn(f"[memory] failed to push embedder reranker switch: {type(exc).__name__}")


# Each changed save queues one task, with no coalescing. With a hung embedder, N quick saves hold
# the lock for up to N x 30 s. The set stays bounded, and a shutdown cancels the tasks.
def _schedule_reranker_push(endpoints: Sequence[EmbedderEndpointConfig] | None = None) -> None:
    task = asyncio.create_task(_push_stored_reranker_switch(endpoints))
    _reranker_push_tasks.add(task)
    task.add_done_callback(_reranker_push_tasks.discard)


async def cancel_reranker_pushes() -> None:
    """Cancel the reranker pushes that still run, so that a shutdown leaves no pending task."""
    tasks = list(_reranker_push_tasks)
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def _apply_side_effects(
    applied: dict[str, Any], reset_keys: list[str], before: dict[str, Any]
) -> None:
    """Push what committed to the live embedder. The write is already durable, so none of this may
    fail the PUT. *before* is the knob snapshot from before the write."""
    if applied.keys() & SIDECAR_CONNECTION_KEYS:
        # The model singletons cache their construction-time URL, token AND httpx timeout.
        reset_model_singletons()
    cleared: Sequence[EmbedderEndpointConfig] = ()
    if "memoryEmbedderOnnxBatchSize" in applied and "memoryEmbedderOnnxBatchSize" in reset_keys:
        try:
            cleared = await clear_onnx_batch_size_override_accepted()
        except Exception as exc:  # noqa: BLE001 — DB write already committed
            logger.warn(
                f"[memory] failed to clear embedder onnx batch size override: {type(exc).__name__}"
            )
    elif "memoryEmbedderOnnxBatchSize" in applied:
        try:
            await push_onnx_batch_size(applied["memoryEmbedderOnnxBatchSize"])
        except Exception as exc:  # noqa: BLE001 — DB write already committed
            logger.warn(f"[memory] failed to push embedder onnx batch size: {type(exc).__name__}")
    # A reset of the switch is a change to None and pushes a JSON null. DELETE /config also drops
    # the reranker override, so the stored switch goes again to each endpoint that accepted the
    # clear. An unset switch has nothing to restore.
    switch_changed = "memoryRerankerEnabled" in applied and (
        applied["memoryRerankerEnabled"] != before.get("memoryRerankerEnabled")
    )
    if switch_changed:
        _schedule_reranker_push()
    elif cleared and stored_reranker_enabled() is not None:
        _schedule_reranker_push(cleared)


USER_IDS_KEY = "memorySubagentTurnFactsUserIds"


def audited_user_ids(raw: Any) -> dict[str, int]:
    """The audit projection of the turn-facts user list: how many entries, never which ones.

    The list names the users that take part in the pilot, and the audit log is readable by roles
    below the master admin. ``redact_secrets`` does not recurse into lists, so the raw list would
    reach the log. The count keeps the trail useful: it shows that the list grew or shrank.
    """
    return {"count": len(raw) if isinstance(raw, list) else 0}


def _audit_event(before: dict[str, Any], updates: dict[str, Any]) -> AuditEvent:
    server = knob_snapshot()
    audit_keys = sorted(before.keys() & updates.keys())
    after = {key: server.get(key) for key in audit_keys}
    if USER_IDS_KEY in after:
        after[USER_IDS_KEY] = audited_user_ids(server.get(USER_IDS_KEY))
    if "memoryEmbedderAuthToken" in after:
        after["memoryEmbedderAuthToken"] = REDACTED
    if "memoryEmbedderEndpoints" in after:
        after["memoryEmbedderEndpoints"] = masked_embedder_endpoints(
            server.get("memoryEmbedderEndpoints")
        )
    return AuditEvent(
        "memory.settings",
        "setting",
        ",".join(audit_keys),
        before={key: before[key] for key in audit_keys},
        after=after,
    )


async def put_settings(actor: MemoryActor, call: AdminCall) -> AdminResult:
    updates: dict[str, Any] = dict(call.body["updates"])
    reset_keys: list[str] = list(call.body["resetKeys"])
    if (url := updates.get("memoryEmbedderUrl")) and not url.startswith(("http://", "https://")):
        raise MemoryAdminError(422, "memoryEmbedderUrl must be http(s)://")
    for key in ALERT_COUNT_KEYS:
        if key in updates and not (type(value := updates[key]) is int and value >= 1):
            raise MemoryAdminError(422, f"{key} must be an integer of at least 1")
    _validate_subagent_turn_facts(updates)
    _validate_recall_limits(updates)
    # before/after are built from MEMORY_SETTING_KEYS (construct-safe) plus the secret-bearing
    # keys, recorded as a redacted sentinel / the masked endpoint projection / a count of the
    # turn-facts user list and never the raw value: redact_secrets only recurses into nested DICTS, never lists, so a raw endpoint list
    # would reach the audit log unredacted.
    before_server = knob_snapshot()
    known = memory_setting_keys()
    before = {k: before_server.get(k) for k in sorted(updates) if k in known}
    if "memoryEmbedderAuthToken" in updates:
        before["memoryEmbedderAuthToken"] = REDACTED
    if USER_IDS_KEY in updates:
        before[USER_IDS_KEY] = audited_user_ids(before_server.get(USER_IDS_KEY))
    if "memoryEmbedderEndpoints" in updates:
        before["memoryEmbedderEndpoints"] = masked_embedder_endpoints(
            before_server.get("memoryEmbedderEndpoints")
        )
        updates["memoryEmbedderEndpoints"] = merged_embedder_endpoints(
            updates["memoryEmbedderEndpoints"], before_server.get("memoryEmbedderEndpoints")
        )
    await set_knobs(updates)
    await _apply_side_effects(updates, reset_keys, before_server)
    return AdminResult(memory_settings_view(knob_snapshot()), (_audit_event(before, updates),))
