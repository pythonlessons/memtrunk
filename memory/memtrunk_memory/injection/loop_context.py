"""The per-request carrier of the bounded evidence loop, and the one function that builds it.

Every ``LoopReadingContext`` of a recall goes through ``build_loop_context``. Each argument is
required, so that no caller can leave a scope field to its default.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..shared.project_scope import ProjectInjectScope
from ..shared.recall_suppression import RecallSuppressionScope

if TYPE_CHECKING:
    from .recall_injection import _RecallScope


@dataclass(frozen=True, slots=True, kw_only=True)
class LedgerHopTarget:
    """Where an evidence-loop hop pins its own new ledger entry.

    Carries everything a hop needs to freeze one: the ledger's full tenant identity
    (``user_id`` + ``pin_key``) and this request's already-resolved tail user turn plus
    its messages. Resolved ONCE, alongside the eager recall, never re-derived per hop —
    every hop inside one request shares the same inbound turn the eager recall pinned to.

    ``user_id`` is the REQUESTING caller's own id and stays scalar — a ledger is keyed
    ``(user_id, pin_key)``. It lives here rather than being read off
    ``LoopReadingContext.user_id``, which memory project-sharing widened into a
    ``str | list[str]`` recall SCOPE: a pooled list reaching the ledger key would be
    unhashable, and the fail-open hop handler would have swallowed that into a silently
    dead evidence loop on every pooled request.
    """

    user_id: str
    pin_key: str
    messages: list[Any]
    turn_index: int


@dataclass(frozen=True, slots=True)
class LoopReadingContext:
    """Per-request carrier for the bounded evidence loop.

    Built beside the recalled block ONLY when loop reading is armed for this request.
    ``seen_ids`` starts as the recalled rows' ids and is grown in place by each hop's
    dedup (loop_reading.filter_new_rows), so a re-ask never re-surfaces a row already
    injected. The CONTEXT is per-request, but on the memory-ledger path ``seen_ids`` is
    the ledger's own set, passed by reference and therefore SHARED ACROSS the session's
    requests — that is the point: the ledger replays earlier blocks verbatim, so a hop
    must not re-surface a row those replayed bytes already carry. After a recall switch goes
    off, share_check can give the ledger a new set. A request that already holds the old set
    keeps it, and an id that goes into the old set later reaches the new one too. Off the ledger
    path (pin key absent, or memoryLedgerEnabled off) it is a fresh per-request
    set, exactly as before.

    ``ledger`` is set ONLY on the ledger path (None otherwise, byte-identical to before
    this field existed): when present, a hop freezes its evidence as a NEW ledger entry
    (memory/injection/ledger.py::append_hop_entry) instead of splicing into the request's
    live block, because splicing would mutate an entry the ledger already froze.

    ``user_id`` is the hop's recall OWNERSHIP scope, not an identity: memory
    project-sharing widens it to ``[caller, *pooled_teammates]`` (caller at index 0) when
    the caller's project has an eligible share pool, exactly as ``project`` below is
    already widened by project-links. Every identity use — the ledger tenant key — reads
    the scalar ``LedgerHopTarget.user_id`` instead.

    ``share_authorized_projects`` carries the eager recall's per-owner consent into every
    hop. ``project`` searches the union of those keys, but each row is held to its owner's
    own set; the caller's original scope cannot be widened by a poolmate's links.
    ``pool_project`` is the project whose pool the eager recall asked. Each hop reads that pool
    again, and a hop without it shows the rows of the caller only.

    ``exclude_session_id`` is the requesting session's attribution id, which capture stores. It
    is threaded so every hop excludes it exactly like the eager recall does: content that session
    just captured must not be recalled back into it mid-answer either. ``requester_agent_id``
    and ``agent_scoped_readmit`` carry the eager recall's own-session fallback rule into every
    hop.
    """

    user_id: str | list[str]
    project: str | list[str] | None
    now: str | None
    seen_ids: set[Any]
    max_hops: int
    # Caller's resolved inject scope — threaded to each hop's recall so an
    # evidence hop can't resurrect a disabled project's memories the initial recall excluded,
    # including one disabled only by an ancestor.
    exclude_scope: ProjectInjectScope
    # The INITIAL recall's question type, carried so every hop scores under the same
    # recency prior. A hop query is a fragment issued in service of the original question
    # ("<memory_search>job switch date</memory_search>"), and classifying that fragment on
    # its own would flip the prior back on mid-answer for exactly the temporal question
    # the zeroed prior exists for.
    question_type: str | None = None
    share_authorized_projects: Mapping[str, Collection[str]] | None = None
    # The eager recall's own cross-project resolution, carried so a hop inherits
    # the SAME scope: an unattributed request's hop reads the caller's unattributed rows,
    # never the whole cross-project corpus the pre-fix None scope silently opened.
    cross_project: bool = True
    # The requesting session's attribution id, carried so a hop excludes it exactly
    # like the eager recall does — content captured seconds earlier in this same
    # conversation must not be recalled back into it mid-answer either.
    exclude_session_id: str | None = None
    # The eager recall's own-session fallback rule (recall()'s requester_agent_id and
    # agent_scoped_readmit), carried so a hop re-admits the same rows the eager recall may.
    requester_agent_id: str | None = None
    agent_scoped_readmit: bool = False
    # This reader's resolved auto-recall suppression scope, threaded for the same reason
    # exclude_scope is: a hop that re-queried without it would surface exactly the rows the
    # eager recall suppressed, mid-answer. None whenever the gate is off.
    suppress_scope: RecallSuppressionScope | None = None
    ledger: LedgerHopTarget | None = None
    # Whether the eager recall admitted agent reports. It only asks: each hop reads the setting
    # and the consent again.
    agent_reports: bool = False
    pool_project: str | None = None


def build_loop_context(
    scope: _RecallScope,
    *,
    now: str,
    seen_ids: set[Any],
    max_hops: int,
    question_type: str | None,
    exclude_session_id: str | None,
    requester_agent_id: str | None,
    agent_scoped_readmit: bool,
    ledger: LedgerHopTarget | None,
) -> LoopReadingContext:
    """The loop context of one request over its resolved *scope*."""
    return LoopReadingContext(
        user_id=scope.scoped_user_id,
        project=scope.scoped_project,
        now=now,
        seen_ids=seen_ids,
        max_hops=max_hops,
        exclude_scope=scope.inject_scope,
        question_type=question_type,
        share_authorized_projects=scope.share_authorized,
        cross_project=scope.cross_project,
        exclude_session_id=exclude_session_id,
        requester_agent_id=requester_agent_id,
        agent_scoped_readmit=agent_scoped_readmit,
        suppress_scope=scope.suppress_scope,
        ledger=ledger,
        agent_reports=scope.agent_policy.include,
        pool_project=None if scope.own_rows_only else scope.effective_project,
    )


def loop_to_wire(loop: LoopReadingContext) -> dict[str, Any]:
    """Wire form of *loop*, minus ``ledger.messages``: the caller reattaches its own list.
    ``agent_reports`` travels only when it is true, and ``pool_project`` only when the scope holds
    more than one user."""
    pooled = not isinstance(loop.user_id, str) and len(loop.user_id) > 1
    wire: dict[str, Any] = {
        "user_id": loop.user_id,
        "project": loop.project,
        "now": loop.now,
        "seen_ids": sorted(loop.seen_ids),
        "max_hops": loop.max_hops,
        "question_type": loop.question_type,
        "cross_project": loop.cross_project,
        "exclude_session_id": loop.exclude_session_id,
        "requester_agent_id": loop.requester_agent_id,
        "agent_scoped_readmit": loop.agent_scoped_readmit,
        "exclude_scope": loop.exclude_scope.to_wire(),
        "suppress_scope": (
            loop.suppress_scope.to_wire() if loop.suppress_scope is not None else None
        ),
        "share_authorized_projects": (
            {owner: sorted(keys) for owner, keys in loop.share_authorized_projects.items()}
            if loop.share_authorized_projects is not None
            else None
        ),
        "ledger": (
            {
                "user_id": loop.ledger.user_id,
                "pin_key": loop.ledger.pin_key,
                "turn_index": loop.ledger.turn_index,
            }
            if loop.ledger is not None
            else None
        ),
    }
    if loop.agent_reports:
        wire["agent_reports"] = True
    if pooled and loop.pool_project is not None:
        wire["pool_project"] = loop.pool_project
    return wire
