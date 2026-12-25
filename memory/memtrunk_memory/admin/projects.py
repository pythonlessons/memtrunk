"""Memory's side of the console's per-project actions: share pools, linked sources and the project
delete.

Every action is the caller's own: the subject is always the actor, never a name in the body. The
gateway has already folded each project key to its canonical form, because memory may not import the
layer that owns the folding.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.exc import IntegrityError

from ..shared.platform.engine import get_memory_sessionmaker
from ..injection.ledger_erase import erasing
from ..repositories.agent_report import delete_for_scope as agent_report_delete_for_scope
from ..repositories.capture_inbox import (
    delete_by_project as capture_inbox_delete_by_project,
)
from ..repositories.capture_inbox import (
    delete_null_project as capture_inbox_delete_null_project,
)
from ..repositories.erase_guard import lock_for_erase, retry_on_deadlock
from ..repositories.erased_turns import claim_loose_turns
from ..repositories.label_stat import delete_memory_labels_for_project
from ..repositories.memory_project_share import (
    has_left as project_share_has_left,
)
from ..repositories.memory_project_share import (
    is_member as project_share_is_member,
)
from ..repositories.memory_project_share import (
    join as project_share_join,
)
from ..repositories.memory_project_share import (
    leave as project_share_leave,
)
from ..repositories.memory_project_share import (
    lock_membership as project_share_lock_membership,
)
from ..repositories.memory_project_share import (
    remove as project_share_remove,
)
from ..repositories.memory_injection_query import (
    delete_by_project as recall_query_delete_by_project,
)
from ..repositories.memory_injection_query import (
    delete_null_project as recall_query_delete_null_project,
)
from ..repositories.project_memory_sources import (
    add_manual_source as project_source_add_manual,
)
from ..repositories.project_memory_sources import (
    get_for_pair as project_source_get_for_pair,
)
from ..repositories.project_memory_sources import (
    known_source_keys_by_project,
)
from ..repositories.project_memory_sources import (
    set_recall_enabled as project_source_set_recall_enabled,
)
from ..repositories.session_erasure import delete_project_rows
from ..repositories.session_memory import (
    delete_by_project as session_memory_delete_by_project,
)
from ..repositories.session_memory import (
    delete_null_project as session_memory_delete_null_project,
)
from ..shared import extensions
from ..shared.runtime_config import bool_setting
from .envelope import AdminCall, AdminResult, AuditEvent, MemoryActor, MemoryAdminError

NO_PROJECT = "(none)"
SHARE_NEEDS_ORGANIZATION = "Project memory sharing needs an organization. You do not belong to one."


async def share(actor: MemoryActor, call: AdminCall) -> AdminResult:
    """Join or leave the caller's own cross-user share pool for one project.

    Membership in the pool is the entire authorization recall trusts to widen a pooled read to another
    member's rows, so this is the one write onto it and it never accepts a subject. Joining is
    refused while the admin switch ``memoryProjectSharingEnabled`` is off and for a caller without an
    organization. The other members decide nothing, so the answer tells nothing about them. Recall
    pools only members of one organization. Leaving is never gated, and it lasts: only another manual
    join undoes it. It covers each linked key of the project, and the audit event names them. A
    concurrent double join that hits the unique index is the caller's intent
    satisfied, not an error.
    """
    project, state = call.body["project"], call.body["state"]
    after: dict[str, Any] = {"project": project, "shared": state == "on"}
    if state == "on" and not bool_setting("memoryProjectSharingEnabled"):
        raise MemoryAdminError(400, "Project memory sharing is disabled by your administrator.")
    if state == "on" and not actor.org_id:
        raise MemoryAdminError(400, SHARE_NEEDS_ORGANIZATION)
    async with get_memory_sessionmaker()() as session:
        await project_share_lock_membership(session, actor.user_id)
        was_member = await project_share_is_member(session, project, actor.user_id)
        if state == "on":
            if not was_member:
                try:
                    await project_share_join(session, project, actor.user_id)
                except IntegrityError:
                    await session.rollback()
                else:
                    await session.commit()
        else:
            left = await project_share_leave(session, project, actor.user_id)
            if left != [project]:
                after["leftProjects"] = left
            await session.commit()
    audit = AuditEvent(
        "user.projectShare",
        "user",
        actor.user_id,
        before={"project": project, "shared": was_member},
        after=after,
    )
    return AdminResult({"project": project, "shared": state == "on"}, (audit,))


async def share_fan_out(actor: MemoryActor, call: AdminCall) -> AdminResult:
    """Carry the caller's own pool membership from *oldProject* onto *newProject*, never moving or
    deleting the old row. Gated on the admin switch and the organization of the caller, as the manual
    join is. A pool that the caller left by hand stays left."""
    old_project, new_project = call.body["oldProject"], call.body["newProject"]
    if not bool_setting("memoryProjectSharingEnabled") or not actor.org_id:
        return AdminResult({"joined": False})
    async with get_memory_sessionmaker()() as session:
        await project_share_lock_membership(session, actor.user_id)
        joined = (
            await project_share_is_member(session, old_project, actor.user_id)
            and not await project_share_is_member(session, new_project, actor.user_id)
            and not await project_share_has_left(session, new_project, actor.user_id)
        )
        if joined:
            await project_share_join(session, new_project, actor.user_id)
            await session.commit()
    return AdminResult({"joined": joined})


async def known_sources(actor: MemoryActor, call: AdminCall) -> AdminResult:
    """The caller's auto-detected submodule sources, as declaring project -> source projects."""
    async with get_memory_sessionmaker()() as session:
        sources = await known_source_keys_by_project(session, actor.user_id, kind="submodule-auto")
    return AdminResult({"sources": {project: sorted(keys) for project, keys in sources.items()}})


async def add_source(actor: MemoryActor, call: AdminCall) -> AdminResult:
    """Declare that the caller's *project* may pull in *sourceProject*'s memory as recall context.

    Idempotent: an existing row of either kind is returned unchanged. A new row is always
    kind="manual" with recallEnabled=False, since declaring a relationship and opting recall into it
    are two acts.
    """
    project, source_project = call.body["project"], call.body["sourceProject"]
    async with get_memory_sessionmaker()() as session:
        row = await project_source_add_manual(session, actor.user_id, project, source_project)
        await session.commit()
    audit = AuditEvent(
        "user.memorySourceAdded",
        "user",
        actor.user_id,
        after={"project": project, "sourceProject": source_project, "kind": row["kind"]},
    )
    return AdminResult(row, (audit,))


async def set_source_recall(actor: MemoryActor, call: AdminCall) -> AdminResult:
    """Toggle whether recall for *project* also pulls in *sourceProject*'s memory; 404 when no row
    exists. Kind-agnostic: a submodule-auto and a manual row behave identically."""
    project, source_project = call.body["project"], call.body["sourceProject"]
    enabled = call.body["state"] == "on"
    async with get_memory_sessionmaker()() as session:
        before = await project_source_get_for_pair(session, actor.user_id, project, source_project)
        if before is None:
            raise MemoryAdminError(404, "No project memory source found")
        row = await project_source_set_recall_enabled(
            session, actor.user_id, project, source_project, enabled=enabled
        )
        await session.commit()
    audit = AuditEvent(
        "user.memorySourceRecallToggled",
        "user",
        actor.user_id,
        before={
            "project": project,
            "sourceProject": source_project,
            "recallEnabled": before["recallEnabled"],
        },
        after={"project": project, "sourceProject": source_project, "recallEnabled": enabled},
    )
    assert row is not None  # the row existed, so set_recall_enabled found it too
    return AdminResult(row, (audit,))


@retry_on_deadlock
async def delete_project(actor: MemoryActor, call: AdminCall) -> AdminResult:
    """Hard-delete the caller's own memory rows for one project, in one memory transaction.

    Purges session_memory (and its concept and entity-mention children), the capture inbox, the
    outcome-label rows keyed on the doomed memories, the injection events and their signals, the
    consolidation jobs, the recall-query rows, the agent-report scope and the caller's pool
    membership for the project. A registered erasure provider also deletes the rows that an
    extension keeps for the project. The label rows go first: they carry the memory id only
    as text, so the doomed set stops being derivable once the parents are gone. ``(none)`` is the
    null-project bucket and purges the caller's NULL-project rows instead. A project also takes
    the waiting turns with no project that belong to it (``repositories/erased_turns.py``).
    """
    project = call.body["project"]
    null_project = project == NO_PROJECT
    scope = None if null_project else project
    provider = extensions.erasure_provider()
    await provider.before_erasure(actor.user_id)
    async with erasing(actor.user_id), get_memory_sessionmaker()() as session, session.begin():
        await lock_for_erase(session, actor.user_id)
        await claim_loose_turns(session, user_id=actor.user_id, project=scope)
        deleted_labels = await delete_memory_labels_for_project(
            session, user_id=actor.user_id, project=scope
        )
        if not null_project:
            await agent_report_delete_for_scope(session, user_id=actor.user_id, project=project)
        deleted_excerpts = await provider.erase_project(
            session, user_id=actor.user_id, project=scope
        )
        await delete_project_rows(session, user_id=actor.user_id, project=scope)
        if null_project:
            deleted_memories = await session_memory_delete_null_project(
                session, user_id=actor.user_id
            )
            await capture_inbox_delete_null_project(session, user_id=actor.user_id)
            deleted_queries = await recall_query_delete_null_project(session, user_id=actor.user_id)
        else:
            deleted_memories = await session_memory_delete_by_project(
                session, user_id=actor.user_id, project=project
            )
            await capture_inbox_delete_by_project(session, user_id=actor.user_id, project=project)
            deleted_queries = await recall_query_delete_by_project(
                session, user_id=actor.user_id, project=project
            )
            await project_share_remove(session, project=project, user_id=actor.user_id)
    return AdminResult(
        {
            "deletedMemories": deleted_memories,
            "deletedLabels": deleted_labels,
            "deletedExcerpts": deleted_excerpts,
            "deletedRecallQueries": deleted_queries,
        }
    )
