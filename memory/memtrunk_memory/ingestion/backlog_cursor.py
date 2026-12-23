"""Where the backlog search of the enrichment worker starts, and what it leaves out."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker


async def _cascade_disabled_pairs(
    sm: async_sessionmaker[AsyncSession], *, min_content_chars: int = 0
) -> set[tuple[str, str]]:
    """The (userId, project) pairs in the unenriched backlog whose inject state resolves OFF
    through the ancestor cascade — the enrichment exclusions ``get_unenriched``'s
    exact-key anti-join cannot see, because a descendant of a disabled root has no row of
    its own.

    Resolved HERE rather than in the repository because the repository
    cannot express the cascade. One query per tick at most, and none at all in the common case:
    with no explicit-OFF key anywhere, nothing can resolve off (the root default is ON), so the
    backlog scan is skipped entirely. With one, the scan reads only the backlog of the users
    that own an explicit-OFF key, and only turns of at least *min_content_chars* (the floor the
    selection applies, so a turn it cannot select needs no exclusion).

    Fails CLOSED: an error propagates. A dropped exclusion would enrich the turns of a project the
    user switched off. The caller holds back the enrichment of the tick instead. A failure that
    repeats shows as a selection stall.
    """
    from ..repositories.principals import get_inject_scopes_by_user  # noqa: PLC0415
    from ..repositories.session_memory import get_unenriched_project_pairs  # noqa: PLC0415
    from ..shared.project_scope import inject_state_for_project  # noqa: PLC0415

    async with sm() as session:
        scopes = await get_inject_scopes_by_user(session)
    if not (off_users := {user_id for user_id, (_on, off) in scopes.items() if off}):
        return set()
    return {
        (user_id, project)
        for user_id, project in await get_unenriched_project_pairs(
            sm, user_ids=off_users, min_content_chars=min_content_chars
        )
        if not inject_state_for_project(project, *scopes[user_id])
    }
