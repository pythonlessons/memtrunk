"""Owner-scoped enrollment and atomic report products for the durable attempt guard."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import batched
from typing import Any, Literal, cast

from sqlalchemy import (
    ColumnElement,
    CursorResult,
    and_,
    delete,
    func,
    insert,
    or_,
    select,
    update,
)
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.linked_deep import deep_state_with_links
from ..shared.memory_state import agent_report_window, deep_root_default, deep_state
from ..shared.models import (
    IMPORTED_SIDECHAIN_AGENT_ID,
    MemoryAgentReport,
    MemoryAttemptFence,
    MemoryCaptureTurn,
    MemoryPrincipal,
    MemoryPrincipalOrg,
    MemoryPrincipalProject,
    SessionMemory,
)
from ..shared.platform.clock import now_iso
from . import principals, session_memory
from .erase_guard import require_no_erase
from .session_memory import AgentRunKey


class RunChangedError(Exception):
    """The exact source set or enrollment no longer matches the paid attempt."""


def may_consent() -> ColumnElement[bool]:
    """A cheap SQL prefilter for the owner scan: the principal holds an opt-in stamp, or an admin
    layer (their grant, else their org's default) turns agent memory ON. It only narrows the
    candidates; ``_owner`` makes the real decision."""
    org_default_on = (
        select(MemoryPrincipalOrg.orgId)
        .where(
            MemoryPrincipalOrg.orgId == MemoryPrincipal.orgId,
            MemoryPrincipalOrg.memoryDefaults[("agent", "state")].as_string() == "on",
        )
        .exists()
    )
    return or_(
        MemoryPrincipal.agentMemoryOptInAt.is_not(None),
        MemoryPrincipal.memoryGrants[("agent", "state")].as_string() == "on",
        org_default_on,
    )


async def _owner(
    session: AsyncSession, user_id: str, *, lock: bool = False
) -> tuple[str, bool, dict[str, str]] | None:
    """Owner consent for agent reports over the MIRRORED principal:
    ``(consent, deep_root_default, links)``, or None when the user is not enrolled. Deliberately its own predicate, not ``memory_open``: it
    reads ``sessionContentOptIn`` and the org's ``active`` status, and does not read
    ``memoryEnabled``. A user or org with no mirror row is not enrolled.

    ``consent`` is the forward cutoff of what may be reported (``agent_report_window``): the user's
    own opt-in stamp, or the timestamp of an admin default they have not switched off, never an
    admin forbid. ``deep_root_default`` is the admin Deep default agent reports fall back to for a
    project with no explicit state; an admin Deep forbid ends enrollment, because a report is a
    Deep-memory product. *lock* row-locks the principal and its org so a mirror write cannot slip in
    between the decision and the write it guards.
    """
    principal_query = select(MemoryPrincipal).where(
        MemoryPrincipal.userId == user_id,
        MemoryPrincipal.enabled.is_(True),
        MemoryPrincipal.sessionContentOptIn.is_(True),
        MemoryPrincipal.memoryAdminEnabled.is_(True),
        MemoryPrincipal.memorySelfEnabled.is_(True),
    )
    if (
        principal := (
            await session.scalars(
                (principal_query.with_for_update() if lock else principal_query).execution_options(
                    populate_existing=True
                )
            )
        ).first()
    ) is None:
        return None
    defaults: object = None
    if principal.orgId is not None:
        org_query = select(MemoryPrincipalOrg).where(
            MemoryPrincipalOrg.orgId == principal.orgId,
            MemoryPrincipalOrg.memoryEnabled.is_(True),
            MemoryPrincipalOrg.active.is_(True),
        )
        if (
            org := (
                await session.scalars(
                    (org_query.with_for_update() if lock else org_query).execution_options(
                        populate_existing=True
                    )
                )
            ).first()
        ) is None:
            return None
        defaults = org.memoryDefaults
    window = agent_report_window(
        {
            "agentMemoryOptInAt": principal.agentMemoryOptInAt,
            "memoryGrants": principal.memoryGrants,
            "memorySelf": principal.memorySelf,
        },
        defaults,
    )
    deep = deep_state(
        {
            "user": {
                "enabled": True,
                "memoryEnabled": principal.memoryEnabled,
                "memoryGrants": principal.memoryGrants,
                "memorySelf": principal.memorySelf,
            },
            "org_memory_ok": True,
            "org_active": True,
            "org_defaults": defaults,
        }
    )
    if not window.active or window.enabled_at is None or deep.reason == "forbidden":
        return None
    return window.enabled_at, deep_root_default(deep), principal.links or {}


async def enrollment(
    session: AsyncSession, *, user_id: str, project: str | None, lock: bool = False
) -> str | None:
    """The owner's consent when *project* is enrolled: Deep memory is on for it
    (``shared/linked_deep.py``) and capture is not off for it."""
    if not project or (owner := await _owner(session, user_id, lock=lock)) is None:
        return None
    consent, root_default, links = owner
    if not deep_state_with_links(
        project,
        await principals.get_deep_memory_enabled_projects(session, user_id),
        await principals.get_deep_memory_disabled_projects(session, user_id),
        links=links,
        root_default=root_default,
    ):
        return None
    capture_off = await session.scalar(
        select(MemoryPrincipalProject.userId)
        .where(
            MemoryPrincipalProject.userId == user_id,
            MemoryPrincipalProject.project == project,
            MemoryPrincipalProject.captureEnabled.is_(False),
        )
        .exists()
        .select()
    )
    return None if capture_off else consent


async def owner_consent(session: AsyncSession, *, user_id: str, lock: bool = False) -> str | None:
    return None if (owner := await _owner(session, user_id, lock=lock)) is None else owner[0]


async def enrolled_projects(
    session: AsyncSession, *, user_id: str, projects: Sequence[str]
) -> list[str]:
    return [p for p in projects if await enrollment(session, user_id=user_id, project=p)]


async def fence_state(
    session: AsyncSession, *, user_id: str, subject_key: str, now_iso_value: str
) -> Literal["none", "live", "terminal"]:
    """``terminal``: the single paid attempt is already spent or settled without a product;
    ``live``: another worker's unexpired claim is in flight."""
    row = (
        await session.execute(
            select(MemoryAttemptFence.status, MemoryAttemptFence.leaseUntil).where(
                MemoryAttemptFence.userId == user_id,
                MemoryAttemptFence.family == "agent-report",
                MemoryAttemptFence.subjectKey == subject_key,
            )
        )
    ).first()
    if row is None:
        return "none"
    return (
        "live" if row.status == "started" and (row.leaseUntil or "") > now_iso_value else "terminal"
    )


async def skip_run(
    session: AsyncSession,
    *,
    user_id: str,
    run: AgentRunKey,
    consent: str,
    stamp_iso: str,
    project_scoped: bool,
    limit: int,
) -> int:
    """Stamp one run's pending rows as skipped (exact ids, sliced by the stamper) after a
    locked recheck that the owner's consent is still the one the decision was made under.
    Returns rows stamped; the caller commits."""
    current = (
        await enrollment(session, user_id=user_id, project=run.project, lock=True)
        if project_scoped
        else await owner_consent(session, user_id=user_id, lock=True)
    )
    if current != consent:
        return 0
    ids = await session_memory.agent_run_pending_ids(
        session,
        user_id=user_id,
        session_id=run.session_id,
        agent_id=run.agent_id,
        project=run.project,
        limit=limit,
    )
    if not ids:
        return 0
    return await session_memory.stamp_agent_report(
        session, user_id=user_id, memory_ids=ids, stamp_iso=stamp_iso
    )


async def source_turns(
    session: AsyncSession,
    *,
    user_id: str,
    run: AgentRunKey | ReportedRun,
    consent: str,
    idle_before: str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]] | None:
    if isinstance(run, ReportedRun):
        # Use the report's source ids even when retention has removed a capture.
        fields = (SessionMemory.role, SessionMemory.originClass, SessionMemory.ts)
        capture = and_(
            MemoryCaptureTurn.id == SessionMemory.sessionContentId,
            MemoryCaptureTurn.userId == user_id,
        )
        sources = []
        for ids in batched(sorted(set(run.source_ids)), session_memory._ID_CHUNK):
            stmt = (
                select(*fields, MemoryCaptureTurn.ts.label("source_ts"))
                .outerjoin(MemoryCaptureTurn, capture)
                .where(
                    SessionMemory.userId == user_id,
                    SessionMemory.tier == "working",
                    SessionMemory.id.in_(ids),
                )
            )
            for row in (await session.execute(stmt)).mappings():
                if row["ts"] < consent or (
                    row["source_ts"] is not None and row["source_ts"] < consent
                ):
                    return None
                sources.append(dict(row))
        return sources
    assert idle_before is not None and limit is not None
    if not run.session_id or not run.project or run.agent_id == IMPORTED_SIDECHAIN_AGENT_ID:
        return None
    scope = (
        SessionMemory.userId == user_id,
        SessionMemory.sessionId == run.session_id,
        SessionMemory.project == run.project,
        SessionMemory.tier == "working",
        SessionMemory.sessionKind == "subagent",
        MemoryCaptureTurn.userId == user_id,
        MemoryCaptureTurn.sessionId == run.session_id,
        MemoryCaptureTurn.project == run.project,
        MemoryCaptureTurn.agentId == run.agent_id,
        MemoryCaptureTurn.sessionKind == "subagent",
    )
    statement = (
        select(
            SessionMemory.id,
            SessionMemory.ts,
            SessionMemory.role,
            SessionMemory.originClass,
            func.substr(SessionMemory.content, 1, 16_001).label("content"),
            func.length(SessionMemory.content).label("content_chars"),
            SessionMemory.consolidatedAt,
            SessionMemory.agentReportAt,
            MemoryCaptureTurn.id.label("source_id"),
            MemoryCaptureTurn.ts.label("source_ts"),
        )
        .join(MemoryCaptureTurn, MemoryCaptureTurn.id == SessionMemory.sessionContentId)
        .where(*scope)
        .order_by(SessionMemory.ts, SessionMemory.id)
        .limit(limit + 1)
        .with_for_update(of=(SessionMemory, MemoryCaptureTurn))
    )
    turns = [dict(r._mapping) for r in (await session.execute(statement)).all()]
    if (
        not turns
        or len(turns) > limit
        or any(
            t["consolidatedAt"] is None
            or t["agentReportAt"] is not None
            or t["ts"] < consent
            or t["source_ts"] < consent
            or t["source_ts"] >= idle_before
            for t in turns
        )
    ):
        return None
    content_count = await session.scalar(
        select(func.count())
        .select_from(MemoryCaptureTurn)
        .where(
            MemoryCaptureTurn.userId == user_id,
            MemoryCaptureTurn.sessionId == run.session_id,
            MemoryCaptureTurn.project == run.project,
            MemoryCaptureTurn.agentId == run.agent_id,
        )
    )
    if content_count != len(turns):
        return None
    return turns


async def persist(
    session: AsyncSession,
    *,
    user_id: str,
    run: AgentRunKey,
    consent: str,
    idle_before: str,
    turns: Sequence[dict[str, Any]],
    content: str,
    subject_key: str,
    provenance: dict[str, str],
) -> int:
    # An erase that computed its delete set before this commit would miss the new report row.
    await require_no_erase(session, user_id)
    if await enrollment(session, user_id=user_id, project=run.project, lock=True) != consent:
        raise RunChangedError()
    current = await source_turns(
        session,
        user_id=user_id,
        run=run,
        consent=consent,
        idle_before=idle_before,
        limit=len(turns),
    )
    if current != list(turns):
        raise RunChangedError()
    fence_id = await session.scalar(
        select(MemoryAttemptFence.id).where(
            MemoryAttemptFence.userId == user_id,
            MemoryAttemptFence.family == "agent-report",
            MemoryAttemptFence.subjectKey == subject_key,
            MemoryAttemptFence.status == "settled",
        )
    )
    if fence_id is None:
        raise RunChangedError()
    stamp = now_iso()
    values = {
        "userId": user_id,
        "sessionId": run.session_id,
        "project": run.project,
        "ts": run.newest_ts,
        "role": "agent_reported",
        "tier": "agent_reported",
        "content": content,
        "enrichedAt": stamp,
        "consolidatedAt": stamp,
        "originClass": "agent",
        "sessionKind": "subagent",
    }
    memory_id = (
        await session.execute(insert(SessionMemory).values(**values).returning(SessionMemory.id))
    ).scalar_one()
    # JSON lineage uses its mapped bind type rather than a dialect-dependent literal.
    await session.execute(
        update(SessionMemory)
        .where(SessionMemory.id == memory_id, SessionMemory.userId == user_id)
        .values(sourceIds=[t["id"] for t in turns])
    )
    session.add(
        MemoryAgentReport(
            userId=user_id,
            memoryId=memory_id,
            sessionId=run.session_id,
            project=run.project,
            agentId=run.agent_id,
            consentAt=consent,
            attemptFenceId=fence_id,
            createdAt=stamp,
            **provenance,
        )
    )
    if await session_memory.stamp_agent_report(
        session, user_id=user_id, memory_ids=[t["id"] for t in turns], stamp_iso=stamp
    ) != len(turns):
        raise RunChangedError()
    await session.flush()
    return memory_id


async def agent_types(
    session: AsyncSession, *, user_id: str, memory_ids: Sequence[int]
) -> dict[int, str | None]:
    """The subagent type of each report row in *memory_ids* that *user_id* owns."""
    statement = select(MemoryAgentReport.memoryId, MemoryAgentReport.agentType).where(
        MemoryAgentReport.userId == user_id, MemoryAgentReport.memoryId.in_(memory_ids)
    )
    return dict((await session.execute(statement)).tuples().all())


async def delete_for_scope(
    session: AsyncSession,
    *,
    user_id: str,
    memory_ids=None,
    session_id: str | None = None,
    project: str | None = None,
) -> int:
    statement = delete(MemoryAgentReport).where(MemoryAgentReport.userId == user_id)
    if memory_ids is not None:
        statement = statement.where(MemoryAgentReport.memoryId.in_(memory_ids))
    if session_id is not None:
        statement = statement.where(MemoryAgentReport.sessionId == session_id)
    if project is not None:
        statement = statement.where(MemoryAgentReport.project == project)
    result = await session.execute(statement)
    return cast(CursorResult[Any], result).rowcount or 0


@dataclass(frozen=True, slots=True)
class ReportedRun:
    report_id: int
    session_id: str
    project: str | None
    agent_id: str
    ts: str
    consent_at: str
    source_ids: tuple[int, ...]


async def reported_runs_page(
    session: AsyncSession, *, user_id: str, after_id: int, limit: int
) -> list[ReportedRun]:
    """The user's agent report rows with ``id > after_id``, oldest id first, at most *limit*.

    Reads no report text. A ``sourceIds`` value that is not a list yields no source ids.
    """
    stmt = (
        select(
            SessionMemory.id,
            SessionMemory.project,
            SessionMemory.ts,
            SessionMemory.sourceIds,
            MemoryAgentReport.consentAt,
            MemoryAgentReport.sessionId,
            MemoryAgentReport.agentId,
        )
        .join(
            MemoryAgentReport,
            and_(
                MemoryAgentReport.memoryId == SessionMemory.id,
                MemoryAgentReport.userId == SessionMemory.userId,
            ),
        )
        .where(
            SessionMemory.userId == user_id,
            SessionMemory.tier == "agent_reported",
            SessionMemory.role == "agent_reported",
            SessionMemory.id > after_id,
        )
        .order_by(SessionMemory.id)
        .limit(limit)
    )
    return [
        ReportedRun(
            row.id,
            row.sessionId,
            row.project,
            row.agentId,
            row.ts,
            row.consentAt,
            tuple(row.sourceIds) if isinstance(row.sourceIds, list) else (),
        )
        for row in await session.execute(stmt)
    ]
