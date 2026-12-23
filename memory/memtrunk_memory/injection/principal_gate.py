"""The memory-side consent gate: whether a caller's mirrored principal permits memory at all.

Every path that reads another store's memory on a user's behalf (injection, the MCP recall,
live sessions) asks here first. The request-carried ``proxy_memory_enabled`` flag is a hint the
gateway computed and the wire can forge, so it may only NARROW access; the mirrored principal is
what authorises it. Unknown is closed: a missing row, a closed verdict, or a read error all
return None, and the request simply proceeds without memory (the proxy is never broken).

Loaded once per request and cached on ``request.state`` only, never across requests, so a
console change takes effect on the very next request with no TTL window.
"""

from __future__ import annotations

from ..shared.platform.engine import get_memory_sessionmaker
from ..repositories import principals
from ..retrieval.agent_recall import AgentRecallPolicy, resolve_agent_policy
from ..shared.platform.logs import logger
from ..shared.principal import PrincipalView
from ..shared.project_scope import ProjectInjectScope
from ..shared.request_state import RequestStateCarrier
from ..shared.runtime_config import get_settings

_STATE_ATTR = "_memory_principal"


async def open_principal(
    request: RequestStateCarrier, user_id: str, *, local_fail_open: bool = False
) -> PrincipalView | None:
    """*user_id*'s principal when their memory is open, else None (deny).

    Local mode has no users to consent, so the verdict is skipped and a user with no mirror row
    gets an empty (default-ON, no links) view; the mirrored scope data still applies when a row
    exists. A read ERROR is closed in both modes, except that *local_fail_open* lets the recall
    scope resolvers keep the contract they had before the mirror existed: an unreadable scope in
    local mode degrades to the empty view, which only ever narrowed. That degraded view is cached
    for the request but flagged, so a strict caller never reads it: only a successful read is
    served to everyone.
    """
    if (cached := getattr(request.state, _STATE_ATTR, None)) is not None and cached[0] == user_id:
        _, view, degraded = cached
        if not degraded or local_fail_open:
            return view
    local = not get_settings().auth_enabled
    try:
        async with get_memory_sessionmaker()() as db:
            view = await principals.load_view(db, user_id)
    except Exception as exc:  # noqa: BLE001 - an unreadable principal denies; it never breaks the proxy
        logger.warn(f"[memory] principal lookup failed for user_id={user_id}: {type(exc).__name__}")
        if not (local and local_fail_open):
            return None
        view = _local_view(user_id)
        setattr(request.state, _STATE_ATTR, (user_id, view, True))
        return view
    if local:
        view = view or _local_view(user_id)
    elif view is not None and not view.open:
        view = None
    setattr(request.state, _STATE_ATTR, (user_id, view, False))
    return view


async def request_agent_policy(request: RequestStateCarrier, user_id: str) -> AgentRecallPolicy:
    """What a recall of this request does with agent reports, from the setting and the principal
    of *user_id*. A principal that is closed or cannot be read admits none."""
    view = await open_principal(request, user_id, local_fail_open=True)
    return resolve_agent_policy(user_id, view)


def _local_view(user_id: str) -> PrincipalView:
    return PrincipalView(
        user_id=user_id,
        org_id=None,
        open=True,
        links={},
        scope=ProjectInjectScope(frozenset(), frozenset()),
    )
