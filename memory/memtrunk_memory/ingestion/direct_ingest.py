"""Proxy-free memory capture: conversation turns into the capture inbox, or durable memories
straight into ``session_memory``.

Two writes share one validated request (``IngestServiceRequest``):

* **Capture** (``remember=False``) appends the turns to the capture inbox, the same table the
  live proxy capture and the transcript importer feed, so the existing enrichment ->
  consolidation pipeline picks them up with no new code. It obeys the same consent gates:
  the caller's flags (``session_content_opt_in``, ``check_capture_consent``) can only NARROW what
  memory's own mirror of the principal allows, never widen it, and a user with no mirror row is
  refused. A turn whose twin the proxy path already stored counts as a skipped duplicate and is not
  stored (see ``capture_inbox.drop_cross_path_twins``).
* **Remember** (``remember=True``) is an explicit user statement of a durable fact, so it skips
  the transcript table and writes finished ``session_memory`` rows (+ concepts, entity graph)
  directly. It needs no capture consent -- nothing conversational is retained. It is refused
  when memory is off for the user. It also respects the per-project inject opt-out, since a row
  in a disabled project could only ever be surfaced by the recall the user turned off.

Content, tool-use values and names are credential-scrubbed (prefix pass, then shape pass) before
they are stored, hashed, or embedded. Every write is scoped
to ``req.user_id``; the caller authenticates and supplies a canonical ``project``.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.platform.engine import get_memory_sessionmaker
from ..shared.platform.clock import now_iso
from ..clients.embedder_client import (
    current_embedder_model,
    embed_documents_off_loop,
    get_embedder,
)
from ..repositories import capture_inbox, enrichment_backlog
from ..repositories.graph import link_mentions, upsert_entities
from ..repositories.session_memory import insert_concepts, insert_memories
from ..repositories.principals import (
    get_capture_disabled_projects,
    get_links,
    get_principal_dict,
    load_inject_scopes,
)
from ..shared.capture import CaptureTurn
from ..shared.entities import extract_entity_mentions, normalize_entity
from ..shared.memory_service_wire import IngestServiceRequest, IngestServiceResponse
from ..shared.runtime_config import get_settings
from ..shared.text_scrub import scrub_for_storage
from .enrichment import announce_new_turns

MAX_TURNS = 100
MAX_TURN_BYTES = 65536
MAX_CONCEPTS = 50
MAX_ENTITIES = 50
_MAX_NAME_CHARS = 200
_MAX_SOURCE_UUID_CHARS = 128
_TURN_ROLES = frozenset({"user", "assistant"})
_DIRECT_TIERS = frozenset({"working", "episodic", "semantic", "procedural", "knowledge"})
_TIER_ROLE = {"procedural": "procedure", "semantic": "fact", "knowledge": "doc"}
_REMEMBER_CONFIDENCE = 0.9
_REMEMBER_IMPORTANCE = 0.75


class DirectIngestValidationError(ValueError):
    """The request breaks a bound or shape rule; *status_code* is the HTTP status that fits."""

    def __init__(self, message: str, *, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


class DirectIngestConsentError(Exception):
    """A consent gate (memory off, project opt-out or capture consent) refuses the write."""


@dataclass(frozen=True, slots=True)
class _Turn:
    role: str
    content: str
    ts_raw: str
    ts_iso: str
    turn_id: str | None
    tool_uses_json: str | None


def _iso(ts: str | None) -> str:
    """*ts* as the stack's ``YYYY-MM-DDTHH:MM:SS.mmmZ`` form (now when absent)."""
    if ts is None:
        return now_iso()
    try:
        parsed = datetime.fromisoformat(ts)
    except ValueError as exc:
        raise DirectIngestValidationError("turn ts must be an ISO 8601 timestamp") from exc
    parsed = parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
    return f"{parsed:%Y-%m-%dT%H:%M:%S}.{parsed.microsecond // 1000:03d}Z"


def _bounded_text(text: str, what: str) -> str:
    if len(text.encode("utf-8")) > MAX_TURN_BYTES:
        raise DirectIngestValidationError(f"{what} exceeds {MAX_TURN_BYTES} bytes", status_code=413)
    return text


def _scrub_json(value: Any) -> Any:
    """*value* with every string, dict keys included, scrubbed. The scrub runs on the decoded
    strings, never on the encoded JSON, where a match could swallow an escaped quote."""
    if isinstance(value, str):
        return scrub_for_storage(value)
    if isinstance(value, list):
        return [_scrub_json(item) for item in value]
    if isinstance(value, dict):
        return {_scrub_json(key): _scrub_json(item) for key, item in value.items()}
    return value


def _encode_tool_uses(tool_uses: list[dict[str, Any]]) -> str:
    _bounded_text(
        json.dumps(tool_uses, ensure_ascii=False, separators=(",", ":")), "turn tool_uses"
    )
    return json.dumps(_scrub_json(tool_uses), ensure_ascii=False, separators=(",", ":"))


def _build_turn(raw: dict[str, Any]) -> _Turn:
    if (role := raw["role"]) not in _TURN_ROLES:
        raise DirectIngestValidationError("turn role must be 'user' or 'assistant'")
    content = scrub_for_storage(_bounded_text(raw["content"], "turn content")).strip()
    if not content:
        raise DirectIngestValidationError("turn content must not be empty")
    tool_uses_json = _encode_tool_uses(tool_uses) if (tool_uses := raw.get("tool_uses")) else None
    ts_raw = raw.get("ts") or ""
    return _Turn(
        role=role,
        content=content,
        ts_raw=ts_raw,
        ts_iso=_iso(ts_raw or None),
        turn_id=(raw.get("turn_id") or "").strip() or None,
        tool_uses_json=tool_uses_json,
    )


def _validate(req: IngestServiceRequest) -> list[_Turn]:
    if not req.turns:
        raise DirectIngestValidationError("turns must not be empty")
    if len(req.turns) > MAX_TURNS:
        raise DirectIngestValidationError(
            f"at most {MAX_TURNS} turns per call (got {len(req.turns)})", status_code=413
        )
    if len(req.concepts) > MAX_CONCEPTS or len(req.entities) > MAX_ENTITIES:
        raise DirectIngestValidationError(
            f"at most {MAX_CONCEPTS} concepts and {MAX_ENTITIES} entities per call",
            status_code=413,
        )
    if req.remember and req.tier not in _DIRECT_TIERS:
        raise DirectIngestValidationError(f"tier must be one of {sorted(_DIRECT_TIERS)}")
    return [_build_turn(raw) for raw in req.turns]


def _clean_names(names: list[str]) -> list[str]:
    """Scrubbed, trimmed, length-capped *names*, deduped by normalized form, order kept."""
    cleaned: dict[str, str] = {}
    for raw in names:
        name = scrub_for_storage(raw).strip()[:_MAX_NAME_CHARS]
        if key := normalize_entity(name):
            cleaned.setdefault(key, name)
    return list(cleaned.values())


def _explicit_entities(entities: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """``(name, entity_type)`` for each caller-supplied entity whose name survives cleaning."""
    pairs = []
    for entity in entities:
        if names := _clean_names([entity["name"]]):
            entity_type = (entity.get("entity_type") or "").strip()[:_MAX_NAME_CHARS]
            pairs.append((names[0], entity_type or "concept"))
    return pairs


def _source_turn_uuid(req: IngestServiceRequest, idx: int, turn: _Turn) -> str:
    """Stable per-turn dedup key so a retried payload inserts each turn at most once."""
    if turn.turn_id:
        key = f"ingest:{req.session_id or 'default'}:{turn.turn_id}"
        if len(key) <= _MAX_SOURCE_UUID_CHARS:
            return key
        return str(uuid.uuid5(uuid.NAMESPACE_OID, key))
    seed = f"{req.user_id}:{req.session_id or ''}:{idx}:{turn.role}:{turn.ts_raw}:{turn.content}"
    return str(uuid.uuid5(uuid.NAMESPACE_OID, seed))


async def _check_memory_on(req: IngestServiceRequest) -> None:
    """Refuse the write when memory is off for the user, by the terms of ``hard_off_exists``.

    A Deep memory forbid does not count. With auth off it reads nothing. A failed read raises.
    """
    if not get_settings().auth_enabled:
        return
    async with get_memory_sessionmaker()() as session:
        if await enrichment_backlog.off_user_ids(session, {req.user_id}):
            raise DirectIngestConsentError("Memory is turned off for this user")


async def _check_inject_consent(req: IngestServiceRequest) -> None:
    if req.project is None:
        return
    async with get_memory_sessionmaker()() as session:
        links = {req.user_id: await get_links(session, req.user_id)}
        scope = (await load_inject_scopes(session, links))[req.user_id]
    if scope.is_excluded(req.project):
        raise DirectIngestConsentError("Memory is disabled for this project")


async def _check_capture_consent(req: IngestServiceRequest) -> None:
    """Refuse capture unless the principal's mirrored consent allows it AND the caller's does.

    The mirror is the floor and is read even when the caller waives its own check: a flag the
    caller supplies can narrow the verdict, never widen it. A user with no mirror row is refused,
    except in local mode, where there are no users to consent and the caller's flags alone apply.
    """
    async with get_memory_sessionmaker()() as session:
        principal = await get_principal_dict(session, req.user_id)
        disabled = (
            await get_capture_disabled_projects(session, req.user_id)
            if req.project is not None
            else set()
        )
    if principal is None:
        if get_settings().auth_enabled:
            raise DirectIngestConsentError("Session content capture is not enabled for this user")
    elif not principal["sessionContentOptIn"] or (
        req.project is None and not principal["captureUnattributedEnabled"]
    ):
        raise DirectIngestConsentError("Session content capture is not enabled for this user")
    if req.project in disabled:
        raise DirectIngestConsentError("Session capture is disabled for this project")
    if req.check_capture_consent and not req.session_content_opt_in:
        raise DirectIngestConsentError("Session content capture is not enabled for this user")


async def _capture(req: IngestServiceRequest, turns: list[_Turn]) -> IngestServiceResponse:
    await _check_capture_consent(req)
    captured = [
        CaptureTurn(
            capture_key=f"imp:{_source_turn_uuid(req, idx, turn)}",
            ts=turn.ts_iso,
            user_id=req.user_id,
            role=turn.role,
            content=turn.content,
            project=req.project,
            session_id=req.session_id,
            tool_uses=turn.tool_uses_json,
            session_kind="interactive",
            origin_class="owner",
            retention_exempt=True,
        )
        for idx, turn in enumerate(turns)
    ]
    async with get_memory_sessionmaker()() as session, session.begin():
        kept = await capture_inbox.drop_cross_path_twins(session, captured, live=False)
        inserted = await capture_inbox.insert_turns(session, kept)
    if inserted:
        await announce_new_turns()
    return IngestServiceResponse(
        ingested_turns=inserted,
        skipped_duplicates=len(captured) - inserted,
        project=req.project,
        session_id=req.session_id,
    )


async def _entity_ids(
    session: AsyncSession,
    req: IngestServiceRequest,
    explicit: list[tuple[str, str]],
    content: str,
    ts_iso: str,
) -> list[int]:
    """Graph node ids for the caller's typed *explicit* entities plus those mentioned in
    *content*, each name counted once (an explicit type wins over the generic mention)."""
    by_type: dict[str, list[str]] = {}
    for name, entity_type in explicit:
        by_type.setdefault(entity_type, []).append(name)
    claimed = {normalize_entity(name) for name, _ in explicit}
    mentions = [m for m in extract_entity_mentions(content) if normalize_entity(m) not in claimed]
    if mentions:
        by_type.setdefault("concept", []).extend(mentions)
    return [
        entity_id
        for entity_type, names in by_type.items()
        for entity_id in (
            await upsert_entities(
                session, user_id=req.user_id, names=names, ts_iso=ts_iso, entity_type=entity_type
            )
        ).values()
    ]


async def _remember(req: IngestServiceRequest, turns: list[_Turn]) -> IngestServiceResponse:
    await _check_memory_on(req)
    await _check_inject_consent(req)
    concepts = _clean_names(req.concepts)
    explicit = _explicit_entities(req.entities)
    # Embedding is fail-open and runs before the transaction opens, so a slow embedder never
    # holds a connection; a NULL vector is healed later by the re-embed sweep.
    vectors = await embed_documents_off_loop(
        get_embedder(), [turn.content for turn in turns], log_prefix="direct_ingest"
    )
    enriched_at = now_iso()
    rows = [
        {
            "userId": req.user_id,
            "sessionId": req.session_id,
            "project": req.project,
            "ts": turn.ts_iso,
            "role": _TIER_ROLE.get(req.tier, turn.role),
            "content": turn.content,
            "embedding": vector,
            "importance": _REMEMBER_IMPORTANCE,
            "concepts": concepts or None,
            "enrichedAt": enriched_at,
            "tier": req.tier,
            "knowledgeType": req.knowledge_type,
            "confidence": _REMEMBER_CONFIDENCE,
            "isLatest": True,
            "originClass": "owner",
            "sessionKind": "interactive",
        }
        for turn, vector in zip(turns, vectors, strict=True)
    ]
    async with get_memory_sessionmaker()() as session, session.begin():
        ids = await insert_memories(session, rows, current_model=current_embedder_model())
        await insert_concepts(
            session,
            [
                {"memoryId": memory_id, "userId": req.user_id, "concept": concept}
                for memory_id in ids
                for concept in concepts
            ],
        )
        for memory_id, turn in zip(ids, turns, strict=True):
            entity_ids = await _entity_ids(session, req, explicit, turn.content, enriched_at)
            await link_mentions(
                session, user_id=req.user_id, entity_ids=entity_ids, memory_id=memory_id
            )
    return IngestServiceResponse(remembered_ids=ids, project=req.project, session_id=req.session_id)


async def remember_durable_memory(req: IngestServiceRequest) -> IngestServiceResponse:
    """Write *req*'s turns as durable ``session_memory`` rows, whatever ``req.remember`` says."""
    return await _remember(req, _validate(req))


async def ingest_memory_turns(req: IngestServiceRequest) -> IngestServiceResponse:
    """Run one ingest locally: durable memories when ``req.remember``, else transcript capture."""
    turns = _validate(req)
    return await (_remember if req.remember else _capture)(req, turns)


async def execute_service_ingest(req: IngestServiceRequest) -> IngestServiceResponse:
    """Memory Service side of ingest: one local run. A consent/validation refusal is raised."""
    return await ingest_memory_turns(req)
