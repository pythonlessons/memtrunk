"""Memory recall gating + injection-block building.

Per-request gates (master opt-in, per-project opt-out) plus the fail-open
``<recalled_memory>`` block builder. The caller extracts the recall query text
from the request body (a request-shape concern) and passes it in as a
zero-arg ``get_query_text`` callable rather than a plain string, so that
(mildly expensive) extraction runs only after every gate passes, which gives
"zero hot-path work when off". This module never parses Anthropic message-body
shapes itself, which keeps it clear of the host's usage layer.
The returned block is threaded by the caller into the FRESH outbound body only,
never into the original ``body`` (RequestLog + pricing copy).
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable, Collection, Coroutine, Mapping
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import AbstractSet, Any, NamedTuple

from sqlalchemy.ext.asyncio import AsyncSession

from ..observability import low_confidence_alert, recall_metrics
from ..repositories import (
    injection_event,
    memory_injection_query,
    principals,
    project_memory_sources,
    recall_stat,
    summarizer_config,
)
from ..repositories.session_memory import record_access
from ..retrieval.query_construction import (
    build_recall_query,
    effective_query_max_chars,
    is_multi_hop_shaped,
)
from ..retrieval.recall import effective_recall_config_fingerprint, recall
from ..retrieval.temporal import parse_time_window
from ..shared import extensions, recall_timing
from ..shared.ledger_gate import memory_ledger_enabled
from ..shared.memory_service_wire import RecallServiceRequest, RecallServiceResponse

# Absolute on purpose: relatively importing the top-level metrics module from inside a
# memory/ subpackage can silently resolve to a memory-local `metrics`.
from ..shared.platform import metrics
from ..shared.platform.clock import now_iso
from ..shared.platform.engine import get_memory_sessionmaker
from ..shared.platform.logs import logger, safe_exc_text
from ..shared.platform.periodic import await_pending_tasks
from ..shared.principal import PrincipalView
from ..shared.project_scope import (
    ProjectInjectScope,
    expand_project_scope,
    inject_state_for_project,
    is_share_eligible,
)
from ..shared.recall_suppression import (
    RecallSuppressionScope,
    effective_recall_suppress_min_neutral,
)
from ..shared.request_context import get_request_id, persistence_guard
from ..shared.request_state import RequestStateCarrier
from ..shared.runtime_config import (
    bool_setting,
    get_settings,
    low_confidence_floor_default,
    server_settings,
)
from ..shared.selection import RecallContext, Selection, SelectionProvider
from ..shared.selection_scoring import SelectionError
from .inblock_dedup_step import InblockDedupResult, apply_inblock_dedup
from .injection import (
    RenderedRecallBlock,
    build_recalled_memory_block_with_ids,
    effective_injection_max_chars,
    memory_injection_enabled,
    synthesized_only,
)
from .ledger import (
    LedgerEntry,
    SessionLedger,
    append_entry,
    canonical_turn_hash,
    ensure_ledger,
    get_ledger,
    latch_eager_recall,
    peek_ledger,
    reset_ledger,
    seed_from_parent,
    validate_ledger,
)
from .local_selection import LocalSelectionProvider, local_selection_provider
from .loop_reading import (
    arm_mechanism_note,
    loop_reading_enabled,
    loop_reading_max_hops,
    mechanism_note_arm,
    mechanism_note_armed,
    message_loop_directive,
)
from .placement import tail_user_index
from .principal_gate import open_principal
from .recall_query_record import build_record, capture_requested, mirror_consents
from .search_tool import (
    arm_memory_search_tool,
    memory_search_tool_armed,
)
from .subagent_recall import SubagentRecall, resolve_subagent_recall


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
    must not re-surface a row those replayed bytes already carry. Off the ledger path
    (pin key absent, or memoryLedgerEnabled off) it is a fresh per-request set, exactly
    as before.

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

    ``exclude_session_id`` is the requesting session's own id, threaded so
    every hop excludes it exactly like the eager recall does: content that session just
    captured must not be recalled back into it mid-answer either. ``requester_agent_id`` and
    ``agent_scoped_readmit`` carry the eager recall's own-session fallback rule into every hop.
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
    # The requesting session's own id, carried so a hop excludes it exactly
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


@dataclass(frozen=True, slots=True)
class RecalledMemory:
    """Result of _build_recalled_memory: what memory contributes to this request.

    ``block`` is a LIVE block to inject into the latest user turn (today's path, and the
    ledger's overflow fallback); ``replay`` is the session ledger's frozen entries, each
    re-appended verbatim at its own pinned turn index. On the ledger path ``block`` is
    normally None and everything ships via ``replay``, because a replayed entry's bytes
    must be identical on every request that carries it — a block rebuilt per request can
    never re-match the cached prefix. ``loop`` is present only when loop
    reading is armed.
    """

    block: str | None
    loop: LoopReadingContext | None
    replay: tuple[LedgerEntry, ...] = ()


# Strong refs to in-flight fire-and-forget tasks (recall-summary persist, access-count
# bump) — prevents GC from dropping a scheduled write before it completes, and lets
# drain_pending_writes() await them before engine disposal (mirrors credentials.session_pin).
_pending_tasks: set[asyncio.Task[None]] = set()

# Recall can append to its 200 ranked rows: up to 5 voted sessions × 50 turns and
# 200 temporal turns. Preserve those expansions, but bound the final injection too.
_MAX_RECALL_INJECTION_ROWS = 650


@persistence_guard
def _schedule(factory: Callable[[], Coroutine[Any, Any, None]]) -> None:
    """Create a write coroutine only after admission, keeping its task strongly referenced."""
    task = asyncio.create_task(factory())
    _pending_tasks.add(task)
    task.add_done_callback(_pending_tasks.discard)


def _memory_opt_in(request: RequestStateCarrier) -> bool:
    """Per-user memory-injection opt-in at proxy time.

    AUTH mode: the resolved user's ``memoryEnabled`` flag, stashed on request.state at
    auth time — no extra DB round-trip. Local mode: no per-user flag exists, so the
    server master switch alone gates (mirrors session-content capture; the proxy path
    also carries no user_id in local mode, so injection stays a no-op there regardless).

    The flag is a hint the gateway computed (and a wire body can forge), so it can only NARROW:
    a True flag authorises nothing without the open mirrored principal ``open_principal`` checks.
    """
    if get_settings().auth_enabled:
        return getattr(request.state, "proxy_memory_enabled", False) is True
    return True


async def _principal(request: RequestStateCarrier, user_id: str) -> PrincipalView:
    """The caller's mirrored principal, loaded once per request by ``open_principal``.

    Every caller sits behind the consent gate, so a None here is a wiring bug: it raises
    rather than resolve a scope for a user whose memory is closed. Local mode keeps its
    fail-open scope reads (``local_fail_open``).
    """
    if (view := await open_principal(request, user_id, local_fail_open=True)) is None:
        raise PermissionError(f"memory principal closed for user_id={user_id}")
    return view


async def _synthesized_only_for(user_id: str) -> bool:
    """Whether *user_id*'s model access is set up, from when raw conversation turns are never
    injected. Fails open to today's behaviour, so a lookup error can only inject as before."""
    try:
        async with get_memory_sessionmaker()() as session:
            return await summarizer_config.inject_ready(session, user_id)
    except Exception as exc:  # noqa: BLE001 — a settings read must never break recall
        logger.warn(f"[memory] inject-readiness lookup failed: {type(exc).__name__}")
        return False


async def _inject_scope(request: RequestStateCarrier, user_id: str) -> ProjectInjectScope:
    """The caller's resolved inject scope: the mirrored explicit ON and OFF key sets,
    loaded once per request with the principal and cached on request.state. Two sets rather
    than one because the state of a project with no row of its own is decided by its NEAREST
    explicitly-set ancestor across both, so an exact-key OFF set alone cannot tell an
    inherited-OFF descendant from an untouched one.

    Shared by the own-project gate below AND the recall-scope exclusion in
    _build_recalled_memory (the latter must run even for a None/unattributed project, which the
    gate short-circuits before loading). Reached ONLY after the master gate passes, so it adds
    zero hot-path work when memory is off.
    """
    scope = getattr(request.state, "_memory_inject_scope", None)
    if scope is None:
        scope = (await _principal(request, user_id)).scope
        request.state._memory_inject_scope = scope
    return scope


async def _suppression_scope(
    request: RequestStateCarrier, user_id: str
) -> RecallSuppressionScope | None:
    """This reader's auto-recall suppression scope, or None when the gate is off.

    None at the shipped default is the whole point of the short-circuit: the threshold read
    is one dict lookup, and below 1 nothing else happens — no session, no query, no
    frozenset — so an operator who never armed the gate pays what they pay today
    ("zero hot-path work when off"). recall() reads a None scope as "no filter", so the OFF
    path is also byte-identical downstream, not merely cheap.

    Loaded once per request and cached on request.state, mirroring _inject_scope. Fail-open
    the same way too: any DB error yields an EMPTY scope, which suppresses nothing, rather
    than propagating — a label-store outage must never cost the reader their memories. That
    branch is deliberately uncached, so a transient failure re-queries next request instead
    of pinning "suppress nothing" for the rest of the request's life.
    """
    if (min_neutral := effective_recall_suppress_min_neutral()) <= 0:
        return None
    scope = getattr(request.state, "_memory_suppress_scope", None)
    if scope is None:
        from ..repositories import label_stat  # noqa: PLC0415

        try:
            async with get_memory_sessionmaker()() as db:
                scope = RecallSuppressionScope(
                    suppressed=await label_stat.suppressed_memory_ids(
                        db, user_id=user_id, min_neutral=min_neutral
                    )
                )
        except Exception as exc:  # noqa: BLE001 — fail-open: suppression never breaks recall
            logger.warn(
                f"[memory] suppression-scope lookup failed for user_id={user_id}: "
                f"{type(exc).__name__}"
            )
            return RecallSuppressionScope(suppressed=frozenset())
        request.state._memory_suppress_scope = scope
    return scope


async def _project_memory_enabled(
    request: RequestStateCarrier, user_id: str, project: str | None
) -> bool:
    """Per-project recall gate: False when *project*'s inject state RESOLVES
    off — its own explicit OFF, or the nearest explicitly-set ancestor's, so a rowless
    descendant of a disabled root is gated too. None (unattributed) always passes here —
    cross-project rows from disabled projects are excluded later at the recall SCOPE (see
    _build_recalled_memory / recall's exclude_scope). The key sets come from the caller's
    mirrored principal; an unreadable one is closed in auth mode and, in local mode only, an
    empty scope that resolves every project to the root default ON.
    """
    if project is None:
        return True
    return not (await _inject_scope(request, user_id)).is_excluded(project)


async def _expand_project_scope(
    request: RequestStateCarrier, user_id: str, project: str | None
) -> str | list[str] | None:
    """Widen *project* to every path/git key the caller has manually linked to it
    (memory project-links), from the caller's OWN mirrored link map. Additive-only:
    None (cross-project recall) and a *project* absent from the caller's link map both pass
    through unchanged — the hot-path no-op case.
    """
    if project is None:
        return None
    return expand_project_scope((await _principal(request, user_id)).links, project)


async def _expand_linked_source_scope(
    request: RequestStateCarrier,
    user_id: str,
    project: str | list[str] | None,
    *,
    effective_project: str | None = None,
) -> str | list[str] | None:
    """Widen *project* (already link-expanded by _expand_project_scope, memory project-links)
    to include every project the caller has opted recall in for as a memory source
    (memory project-sources) — project_memory_source rows with recallEnabled=True,
    EITHER kind (submodule-auto or manual; deliberately kind-agnostic).

    Looked up for EVERY key already in *project*, not just the raw argument the caller
    originally passed — so this composes ON TOP of the link expansion rather than starting
    over from scratch. Additive-only and per-key, never a reverse lookup: a row (A, B) only
    ever widens A's OWN scope when A (or a key link-expanded to it) is in *project*, which is
    what makes the widening provably one-directional BY CONSTRUCTION — querying from B's own
    key can never surface A, because there is no lookup keyed by sourceProject anywhere.
    recall()'s own exclude_scope post-SQL filter still runs unaffected on whatever key set
    this returns — this function only widens the SQL search scope recall() runs its
    lexical/dense/concept legs over, it never touches exclude_scope (a new scope-widening
    path that skipped that filter would reopen the leak it closes).

    Cached per request on request.state, mirroring _expand_project_scope: the caller's
    source-state map is loaded at most once per request regardless of how many keys are
    tested against it. The pre-widening *effective_project* decides any source it has an
    explicit opinion on; its OFF state cannot be overridden by an alias's ON state.
    Fail-open: any DB error returns *project* unchanged. None (no project
    scope — cross-project recall) is a no-op, matching _expand_project_scope's own None
    passthrough — there is no key set to widen.
    """
    if project is None:
        return None
    sources = getattr(request.state, "_memory_linked_sources", None)
    if sources is None:
        try:
            async with get_memory_sessionmaker()() as db:
                sources = await project_memory_sources.source_recall_state_by_project(db, user_id)
        except Exception as exc:  # noqa: BLE001 — fail-open: source lookup never blocks recall
            logger.warn(
                f"[memory] linked-source lookup failed for user_id={user_id}: {type(exc).__name__}"
            )
            return project
        request.state._memory_linked_sources = sources
    keys = [project] if isinstance(project, str) else project
    own_key = effective_project
    if own_key is None and isinstance(project, str):
        own_key = project
    own = sources.get(own_key, {}) if own_key is not None else {}
    candidates = set(own) | {source for key in keys for source in sources.get(key, {})}
    widened = set(keys)
    for source in candidates:
        if (
            own.get(source)
            if source in own
            else any(sources.get(key, {}).get(source) for key in keys)
        ):
            widened.add(source)
    return project if widened == set(keys) else sorted(widened)


def _member_authorized_keys(
    project: str, links: dict[str, str], enabled: AbstractSet[str], disabled: AbstractSet[str]
) -> frozenset[str]:
    """Only an owner's own links and inject cascade can authorize their pooled aliases."""
    keys = expand_project_scope(links, project)
    return frozenset(
        key
        for key in ([keys] if isinstance(keys, str) else keys)
        if inject_state_for_project(key, enabled, disabled)
    )


async def _share_members(
    user_id: str, project: str, authorized: dict[str, frozenset[str]]
) -> str | list[str]:
    """*user_id* widened to every share-pool member of *project* eligible to be pooled in,
    caller STRICTLY at index 0 — or the bare *user_id* when nothing widens.

    Called only with the master switch already on (see ``_expand_share_scope``), and
    fail-CLOSED by that caller's single try/except: this may raise freely, and every raise
    degrades to the caller alone.

    Four narrowings, in order. Every principal is read from the memory-owned mirror, and a
    principal that is MISSING is excluded, never assumed eligible:

    * *user_id* must itself hold an active row for *project* AND have a principal — sharing is
      symmetric, so a non-member neither gives nor receives.
    * A candidate must be in the caller's OWN org. Defense in depth: the join already
      checks the same org, and the row fetch that reads the eligibility flags carries
      ``orgId`` — so this check is free and is the line that holds if the join-time
      check has a bug. Strict equality, null included: two null-org (personal) users have
      no org boundary between them to violate, and each still had to join the pool by hand.
    * A candidate must be ``enabled``: a disabled account's memories are not pooled into
      anyone's recall.
    * A candidate must pass ``is_share_eligible`` on their OWN gates — the additive-never-
      a-bypass rule (their per-project inject cascade, read through batched ON/OFF key sets).

    Index 0 is load-bearing beyond ordering: ``retrieval/recall.py::_metrics_user_id``
    reads it as "the requesting caller" when attributing a pooled recall's metrics.
    """
    from ..repositories import memory_project_share  # noqa: PLC0415

    async with get_memory_sessionmaker()() as db:
        members = await memory_project_share.list_members(db, project)
        if user_id not in members:
            return user_id
        mirrored = await principals.get_principals_by_ids(db, members)
        if (caller := mirrored.get(user_id)) is None:
            return user_id
        _, org_defaults = await principals.get_org_gate(db, caller.orgId)
        candidates = [
            member_id
            for member_id in members
            if member_id != user_id
            and (member := mirrored.get(member_id)) is not None
            and member.orgId == caller.orgId
            and member.enabled
        ]
        scopes = await principals.get_inject_scopes_for_users(db, candidates)
        eligible: dict[str, frozenset[str]] = {}
        for member_id in candidates:
            member = mirrored[member_id]
            enabled, disabled = scopes.get(member_id, (set(), set()))
            if is_share_eligible(
                project,
                enabled,
                disabled,
                memory_enabled=member.memoryEnabled,
                memory_self_enabled=member.memorySelfEnabled,
                memory_admin_enabled=member.memoryAdminEnabled,
                org_defaults=org_defaults,
            ):
                eligible[member_id] = _member_authorized_keys(
                    project, member.links, enabled, disabled
                )
    if not eligible:
        return user_id
    authorized.update(eligible)
    return [user_id, *eligible]


async def _expand_share_scope(
    request: RequestStateCarrier,
    user_id: str,
    project: str | None,
    authorized: dict[str, frozenset[str]] | None = None,
) -> str | list[str]:
    """Widen *user_id* to *project*'s share pool (memory project-sharing), or leave
    it alone. Cached per request on request.state, keyed on the project it resolved for.

    **Fail-CLOSED — the one resolver on this path that is.** Every sibling here
    (``_inject_scope``, ``_expand_project_scope``, ``_recall_scope``'s cross-project read)
    fails OPEN, because their failures narrow or restore pre-existing behavior. This one
    WIDENS whose memories a caller sees, so a failure that resolved "wider" would be a
    cross-user leak rather than a degraded feature: the master-switch read, the membership
    lookup and every per-member eligibility fetch therefore sit under ONE try/except with
    ONE degraded answer — the caller alone. Same discipline, and the same reasoning, as
    ``auth.dependencies.org_member_sees_usage``.

    The OUTER gate is unchanged: a request whose share lookup failed still proceeds with
    its own memory, exactly as today. Only the widening is refused, never the recall.

    Returns the bare *user_id* — not a singleton list — on every non-widening path, so the
    sharing-off hot path stays byte-identical to pre-sharing behavior by construction
    rather than by relying on ``_ownership_clause``'s scalar/one-element-IN equivalence.

    A None *project* can never match a ``(project, userId)`` membership row, so it returns
    unchanged without touching the DB. That is also what makes admin cross-project recall
    (``memoryCrossProject``) safe: ``_recall_scope`` passes the EFFECTIVE project, which is
    None there, and an unscoped recall has no single pool that could authorize widening it.
    """
    if project is None:
        return user_id
    cached = getattr(request.state, "_memory_share_scope", None)
    if cached is not None and cached[0] == project:
        if authorized is not None:
            authorized.update(cached[2])
        return cached[1]
    resolved: dict[str, frozenset[str]] = {}
    try:
        if not bool_setting("memoryProjectSharingEnabled"):
            return user_id  # master switch off: zero DB work, and nothing worth caching
        scope = await _share_members(user_id, project, resolved)
    except Exception as exc:  # noqa: BLE001 — fail-CLOSED: never widen on an unresolved lookup
        logger.warn(
            f"[memory] share-scope lookup failed for user_id={user_id}: {type(exc).__name__}"
        )
        return user_id
    request.state._memory_share_scope = (project, scope, resolved)
    if authorized is not None:
        authorized.update(resolved)
    return scope


class _RecallScope(NamedTuple):
    """Project + ownership scoping for one request's recall, and for every evidence hop
    after it. ``scoped_user_id`` is the caller alone unless memory project-sharing widened
    it to a pool, in which case the caller is at index 0.

    ``cross_project`` is what the admin `memoryCrossProject` toggle resolved to, carried
    EXPLICITLY because a None ``effective_project`` has two causes that must not
    behave alike: the toggle being on (search everything) versus this request having no
    resolvable project at all (search only the caller's unattributed rows)."""

    effective_project: str | None
    scoped_project: str | list[str] | None
    inject_scope: ProjectInjectScope
    scoped_user_id: str | list[str]
    cross_project: bool
    suppress_scope: RecallSuppressionScope | None
    share_authorized: dict[str, frozenset[str]]


async def _recall_scope(
    request: RequestStateCarrier, user_id: str, project: str | None
) -> _RecallScope:
    """Resolve this request's recall scope. Every branch is fail-open.

    Project isolation — unless the admin enabled cross-project
    recall, scope this request's recall to its own project (+ the NULL-project rows that
    are global durable knowledge). A request whose project does not resolve at
    all is NOT cross-project: ``cross_project`` False with a None project scopes recall to
    the caller's own unattributed rows, which is what recall() reads it for.
    Memory project-links then widens that to every path/git key the caller has
    manually linked to it; memory project-sources widens it FURTHER, per key
    already in that link-expanded set, to every sourceProject the caller has opted recall
    in for (submodule-auto or manual, kind-agnostic — _expand_linked_source_scope). Both
    widenings are additive-only and one-directional by construction — each only ever looks
    up rows/links keyed by a key already in scope, never a reverse lookup — so None
    (cross-project), an unlinked project, and a project with no opted-in source all pass
    through unchanged. The own-project gate short-circuits a request FOR a
    disabled project, but this scope is broader — the link-and-source-expanded set, or the
    whole cross-project space when effective_project is None — and must still exclude every
    OTHER project whose inject state resolves off, which the returned scope decides per
    recalled row through the ancestor cascade rather than by exact key. The
    auto-recall suppression scope resolves here for the same reason the inject scope does —
    recall takes it as a parameter and cannot load it itself — and is None when that gate is
    off. Every lookup below is cached on request.state, so a repeated resolution within the same
    request (e.g. the ledger's no-recall replay path, or an evidence-loop hop) pays for
    each at most once.
    """
    try:
        cross_project = server_settings().get("memoryCrossProject") is True
    except Exception as exc:  # noqa: BLE001 — fail-closed: keep caller's project isolation
        logger.warn(
            f"[memory] recall scope settings read failed; keeping project isolation: "
            f"{safe_exc_text(exc)}"
        )
        cross_project = False
    effective_project = None if cross_project else project
    link_expanded = await _expand_project_scope(request, user_id, effective_project)
    scoped_project = await _expand_linked_source_scope(
        request, user_id, link_expanded, effective_project=effective_project
    )
    share_authorized: dict[str, frozenset[str]] = {}
    scoped_user_id = await _expand_share_scope(
        request, user_id, effective_project, share_authorized
    )
    if share_authorized:
        own_keys = frozenset(
            [scoped_project] if isinstance(scoped_project, str) else scoped_project or ()
        )
        widened = own_keys.union(*share_authorized.values())
        share_authorized[user_id] = own_keys
        if widened != own_keys:
            scoped_project = sorted(widened)
    return _RecallScope(
        effective_project,
        scoped_project,
        await _inject_scope(request, user_id),
        scoped_user_id,
        cross_project,
        await _suppression_scope(request, user_id),
        share_authorized,
    )


@dataclass(frozen=True, slots=True)
class _LedgerContext:
    """This request's resolved ledger identity plus its validated state.

    ``ledger`` is None when the session has none yet OR when the one it had diverged
    (already reset by ``_ledger_context``) — both mean "start from empty", so divergence
    is self-healing and no compaction detector is needed.
    """

    user_id: str
    pin_key: str
    messages: list[Any]
    turn_index: int
    ledger: SessionLedger | None
    seeded: bool = False


def _ledger_context(
    *, user_id: str, pin_key: str | None, parent_pin_key: str | None, messages: Any
) -> _LedgerContext | None:
    """The ledger context for this request, or None when the ledger is not armed
    (knob off, no pin key, an unusable body, or no user turn to pin an entry to).

    Sits between the gate chain and ``get_query_text()`` — the one non-fail-open seam on
    the recall path — so every branch here is guarded: an unexpected failure degrades to
    "not armed", i.e. byte-identically to today's behavior, and never raises past it.

    The pin key is ``compute_pin_key(session_id, agent_id)``, the identity already used
    for cache-preserving account stickiness — so a ledger hit and an account-pin hit have
    the same lifetime by construction. It degrades to a plain session id on the requests
    that carry no ``x-claude-code-agent-id``: a first-class path, not
    an edge case (continuation is lower there than with an agent id), which
    simply resets more often — and a reset costs exactly what today's behavior costs on
    every request.

    When this session has no ledger of its own yet (absent, or just reset above) and
    ``parent_pin_key`` names a DIFFERENT ledger, a subagent seeds its own entry 0 from
    the parent's entries BY CONTENT (``seed_from_parent``) rather than inheriting the
    parent's turn indices, which mean nothing in this session's own message list.
    ``parent_pin_key`` is None on requests with no
    ``x-claude-code-parent-agent-id`` header, and equals ``pin_key`` exactly when
    ``subagentSessionSplit`` is off — both correctly skip seeding, the first because
    there is no parent to inherit from and the second because parent and child already
    share one ledger.
    """
    if pin_key is None:
        return None
    try:
        if not memory_ledger_enabled():
            return None
        if not isinstance(messages, list) or (turn := tail_user_index(messages)) is None:
            return None
        ledger = get_ledger(user_id=user_id, pin_key=pin_key)
        if ledger is not None and not validate_ledger(ledger, messages):
            reset_ledger(user_id=user_id, pin_key=pin_key)
            ledger = None
        seeded = False
        if ledger is None and parent_pin_key is not None and parent_pin_key != pin_key:
            ledger = seed_from_parent(
                user_id=user_id,
                pin_key=pin_key,
                parent_pin_key=parent_pin_key,
                turn_index=turn,
                messages=messages,
            )
            seeded = ledger is not None
        return _LedgerContext(
            user_id=user_id,
            pin_key=pin_key,
            messages=messages,
            turn_index=turn,
            ledger=ledger,
            seeded=seeded,
        )
    except Exception as exc:  # noqa: BLE001 — the ledger degrades to today's path, never raises
        logger.warn(f"[memory] ledger lookup failed for user_id={user_id}: {type(exc).__name__}")
        return None


async def _persist_seeded_event(
    *,
    row_count: int,
    injected_chars: int,
    user_id: str,
    session_id: str | None,
    agent_id: str | None,
    parent_agent_id: str | None,
    project: str | None,
    mode_label: str | None,
    correlation_id: str | None,
) -> None:
    """Write the one ``seeded`` injection event for a child that copied its parent ledger.

    The row holds counts only: the seeded text length and the number of seeded ids. It writes no
    recall stat row and no query row. ``renderedIds`` stays empty because the training export
    needs ``renderedChars`` to match ``renderedIds`` in length. The caller reads both counts when
    it schedules the write, because the ledger keeps changing before the task runs. Own session,
    fail open.
    """
    try:
        async with get_memory_sessionmaker()() as db:
            await injection_event.record(
                db,
                ts=now_iso(),
                correlation_id=correlation_id,
                user_id=user_id,
                session_id=session_id,
                agent_id=agent_id,
                parent_agent_id=parent_agent_id,
                project=project,
                outcome=injection_event.SEEDED_OUTCOME,
                top_relevance=None,
                row_count=row_count,
                injected_chars=injected_chars,
                candidate_ids=[],
                candidate_scores=[],
                candidate_dense_scores=[],
                rendered_ids=[],
                rendered_chars=[],
                pool_ids=[],
                config_fingerprint=None,
                subagent_recall_mode=mode_label,
                recall_origin="seed",
            )
            await db.commit()
    except Exception as exc:  # noqa: BLE001 — best-effort, never breaks the proxy
        logger.debug(f"[memory] seeded-event persist failed: {type(exc).__name__}")


def _side_request_replay(
    *, user_id: str, pin_key: str | None, parent_pin_key: str | None, messages: Any
) -> tuple[LedgerEntry, ...]:
    """The ledger entries a side-request fork replays, with NO write of any kind.

    Mirrors ``_ledger_context``'s READ semantics — including the parent-pin fallback —
    without its resets or writes: a fork rides the main conversation's cache, so it must
    never reset a divergent ledger (that reset is the main conversation's own next turn to
    make) nor persist anything under its own pin key. Both lookups are ``peek_ledger``, so
    neither promotes, refreshes nor expires anything, and both are keyed by *user_id*: a
    pin key that collides with another tenant's finds nothing.

    The parent fallback replays ``parent_pin_key``'s OWN entries at their ORIGINAL
    ``turn_index`` values, validated by ``validate_ledger`` against THIS fork's
    ``messages`` — never ``seed_from_parent``'s merge-into-one-entry-at-the-tail logic. That
    merge is for a genuinely separate child conversation whose parent's indices mean nothing
    in its own list; a side-request fork instead carries the parent's FULL history, so the
    parent's entries already sit at valid indices and must replay there unchanged to stay
    byte-identical.

    An invalid, absent or expired ledger — own or parent's — replays nothing for THIS request
    and is left exactly as found. Never raises: any unexpected shape degrades to no replay.
    """
    if pin_key is None:
        return ()
    try:
        if not memory_ledger_enabled() or not isinstance(messages, list):
            return ()
        ledger = peek_ledger(user_id=user_id, pin_key=pin_key)
        if ledger is not None and validate_ledger(ledger, messages):
            return tuple(ledger.entries)
        if parent_pin_key is None or parent_pin_key == pin_key:
            return ()
        parent = peek_ledger(user_id=user_id, pin_key=parent_pin_key)
        if parent is not None and validate_ledger(parent, messages):
            return tuple(parent.entries)
        return ()
    except Exception as exc:  # noqa: BLE001 — a fork degrades to no replay, never raises
        logger.warn(
            f"[memory] side-request ledger replay failed for user_id={user_id}: "
            f"{type(exc).__name__}"
        )
        return ()


def _ledger_append(ctx: _LedgerContext, text: str, directive: str = "") -> SessionLedger | None:
    """Freeze *text* (plus *directive* as its own segment) as a new entry pinned at this
    request's tail user turn.

    The two are stored apart rather than concatenated so a later request can replay the
    block WITHOUT the directive when its loop interception is unarmed — see LedgerEntry.

    Returns the ledger it landed in, or None when the append was refused (the entry cap
    is reached) — an existing entry is never evicted to make room, because dropping one
    changes the replayed prefix and busts the cache, which is strictly worse than not
    persisting the new one.
    """
    messages = ctx.messages
    entry = LedgerEntry(
        turn_index=ctx.turn_index,
        role="user",
        turn_hash=canonical_turn_hash(messages[ctx.turn_index]),
        text=text,
        directive=directive,
    )
    appended = append_entry(
        user_id=ctx.user_id,
        pin_key=ctx.pin_key,
        entry=entry,
        messages_len=len(messages),
        anchor_hash=canonical_turn_hash(messages[0]),
    )
    return ensure_ledger(user_id=ctx.user_id, pin_key=ctx.pin_key) if appended else None


def _ledger_memory(
    ctx: _LedgerContext,
    *,
    block: str | None,
    result_ids: list[Any],
    scope: _RecallScope,
    now: str,
    question_type: str | None,
    exclude_session_id: str | None,
    requester_agent_id: str | None,
    agent_scoped_readmit: bool,
    recall_completed: bool,
) -> RecalledMemory | None:
    """Fold this request into the ledger and return what goes upstream.

    *block* is the freshly recalled block, or None when this request ran no recall (or
    recalled nothing). A fresh block is FROZEN into a new entry — directive included, but
    as the entry's own separate segment so replay can drop it on an unarmed request — and
    then shipped by REPLAY rather than as a live block, so the bytes every later request
    replays are the bytes that already went upstream once. Re-rendering instead would embed
    a fresh ``now_iso()`` date line each request, which is precisely the varying-prefix
    mechanism measured to multiply total spend.

    With no block and nothing ledgered yet, a directive-only entry is written so the
    ``<memory_search>`` parser is armed from turn one — the tool-loop gap this ledger
    exists to close, where the final user turn is ``tool_result``-only (common in a
    tool loop), constructs an empty query, and today yields no block, no
    directive, and therefore no way for the model to ask for memory at all.

    *recall_completed* says whether a recall actually RAN to completion this request, and
    is what latches ``eager_recall_done`` — the outcome does not. It cannot be inferred
    from *block*: an empty recall and the no-query short-circuit both arrive here with
    ``block=None`` and no result ids, but only the first consumed the session's one eager
    recall. Latching on the block instead is the measured defect this parameter closes —
    a session whose first recall found nothing re-ran a full dense+FTS+fusion recall on
    every turn for its whole life, while the short-circuit must NOT latch or a session that opens
    mid-tool-loop would never get an eager recall at all.
    """
    # The note arm is a per-request LATCH, so it has to win over a fresh gate read: an admin
    # flipping memoryLoopReadingEnabled off mid-request would otherwise ship the note (latched)
    # with loop=None — its grammar taught and the delivery scrub unarmed. The OFF arm keeps
    # the fresh read alone, where a mid-request flip stays self-consistent: loop_ctx None drops the
    # directive too (the host's replay arming).
    loop_on = loop_reading_enabled() or mechanism_note_armed()
    ledger = ctx.ledger
    # The directive is frozen ONCE, into the ledger's FIRST entry, and rides
    # the cached prefix at 0.1x from then on instead of being re-appended uncached every
    # turn. A second copy would duplicate the instruction and — at the live-block seam,
    # where it lands on the tail rather than on a pinned turn — make the tail vary. Frozen
    # is not unconditional, though: whether it actually SHIPS is decided per request, by
    # the proxy, from that request's own loop_ctx (the host's replay arming).
    # message_loop_directive() answers "" on the memoryMechanismNoteInSystem arm, where the note
    # rides the system zone instead: freezing a directive segment there would put the very text
    # that arm exists to remove back into a replayed user turn.
    directive = (
        message_loop_directive() if loop_on and (ledger is None or not ledger.entries) else ""
    )
    ephemeral: str | None = None
    seen_ids: set[Any] | None = None
    if block:
        if (written := _ledger_append(ctx, block, directive)) is None:
            ephemeral, seen_ids = block, set(result_ids)
        else:
            ledger = written
            # Stays HERE, under `if block`, rather than moving into the latch below:
            # seen_ids is the hop dedupe set ("already in front of the model"), and
            # only rows that actually shipped belong in it. An abstained recall reaches the
            # latch with result_ids populated and block None, and folding those in would hide
            # rows the abstain gate suppressed from every later <memory_search> hop.
            ledger.seen_ids.update(result_ids)
    elif directive:
        ledger = _ledger_append(ctx, "", directive)
    # Outside the `if block` above on purpose: an empty or abstained recall spent the same
    # dense+FTS+fusion work a fruitful one did, so it latches too. Skipped when the append
    # OVERFLOWED (`ephemeral` set), where the ledger is full and the recall path deliberately keeps
    # recalling and injecting ephemerally rather than freezing anything more. The latch adds
    # no entry, so nothing about the replayed bytes changes — see latch_eager_recall.
    if recall_completed and ephemeral is None:
        ledger = latch_eager_recall(user_id=ctx.user_id, pin_key=ctx.pin_key, messages=ctx.messages)
        if not block:
            recall_metrics.record_empty_recall_latch(user_id=ctx.user_id)
    entries = tuple(ledger.entries) if ledger is not None else ()
    # Nothing to ship — but a note-armed request keeps going anyway, for the loop context alone:
    # it is what arms the delivery scrub over the grammar the ``system`` note already
    # taught this request (see _note_only_memory). Unarmed, this is today's short-circuit.
    if not entries and ephemeral is None and not mechanism_note_armed():
        return None
    if seen_ids is None:
        seen_ids = ledger.seen_ids if ledger is not None else set(result_ids)
    loop = (
        LoopReadingContext(
            user_id=scope.scoped_user_id,
            project=scope.scoped_project,
            now=now,
            seen_ids=seen_ids,
            max_hops=loop_reading_max_hops(),
            exclude_scope=scope.inject_scope,
            question_type=question_type,
            share_authorized_projects=scope.share_authorized,
            cross_project=scope.cross_project,
            exclude_session_id=exclude_session_id,
            requester_agent_id=requester_agent_id,
            agent_scoped_readmit=agent_scoped_readmit,
            suppress_scope=scope.suppress_scope,
            ledger=LedgerHopTarget(
                user_id=ctx.user_id,
                pin_key=ctx.pin_key,
                messages=ctx.messages,
                turn_index=ctx.turn_index,
            ),
        )
        if loop_on
        else None
    )
    return RecalledMemory(block=ephemeral, loop=loop, replay=entries)


def _note_only_memory(scope: _RecallScope) -> RecalledMemory:
    """A loop context and nothing else — what a request ships when its only memory is the
    ``system`` mechanism note.

    The note is placed on every ELIGIBLE request, including the ones that recall nothing, because
    a presence that tracked the recall outcome would flip the system zone's bytes between requests
    of one session. It teaches the ``<memory_search>`` grammar, though, and a request
    reaching the claude pool with ``loop_ctx`` None runs neither the hop nor the delivery
    scrub — so a pair the model emits is delivered as visible assistant text, which is a
    defect one zone over. This context closes both halves at once: the model can spend its hop,
    and whatever it emits is scrubbed on the way out.
    """
    return RecalledMemory(
        block=None,
        loop=LoopReadingContext(
            user_id=scope.scoped_user_id,
            project=scope.scoped_project,
            now=now_iso(),
            seen_ids=set(),
            max_hops=loop_reading_max_hops(),
            exclude_scope=scope.inject_scope,
            share_authorized_projects=scope.share_authorized,
            suppress_scope=scope.suppress_scope,
        ),
    )


async def _persist_recall_query(
    db: AsyncSession,
    event_id: int,
    *,
    user_id: str,
    session_id: str | None,
    project: str | None,
    query_text: str,
    raw_query: str,
    question_type: str | None,
    now: str,
) -> None:
    """Store the recall query for an already-committed event, on its own transaction.

    Best-effort: any failure drops this one query row and never the event, which is durable
    before this runs. Consent is judged on the REQUEST's project, like session-content capture,
    and the row is keyed by that same project (never the event's effective project, which is None
    under cross-project recall) so a project delete or session removal in the project the user
    typed it in reaches the row. Logs the exception type, never the text.
    """
    try:
        if not await mirror_consents(db, user_id, project):
            return
        if (
            rec := build_record(
                query_text,
                raw_query,
                cap_chars=effective_query_max_chars(),
                question_type=question_type,
                multi_hop=is_multi_hop_shaped(query_text),
                time_window=parse_time_window(query_text, now=now) is not None,
            )
        ) is None:
            return
        await memory_injection_query.record(
            db,
            event_id=event_id,
            user_id=user_id,
            session_id=session_id,
            project=project,
            correlation_id=get_request_id(),
            rec=rec,
        )
        await db.commit()
    except Exception as exc:  # noqa: BLE001 - best-effort; the event row is already durable
        with contextlib.suppress(Exception):
            await db.rollback()
        logger.debug(f"[memory] recall-query persist failed: {type(exc).__name__}")


def _own_recall_keys(
    agent_id: str | None, session_id: str | None, pin_key: str | None
) -> tuple[str | None, None]:
    """An own-recall child's ledger key and no parent key. With the split off the key equals the
    session id, and the child leaves it for ``<session_id>:<agent_id>``. With the split on the
    gateway already built that key."""
    if session_id and pin_key == session_id:
        pin_key = f"{session_id}:{agent_id}"
    return pin_key, None


async def _check_recall_gates_and_fork_replay(
    request: RequestStateCarrier,
    user_id: str | None,
    project: str | None,
    *,
    pin_key: str | None,
    parent_pin_key: str | None,
    session_id: str | None,
    agent_id: str | None,
    messages: Any,
    attribution_session_id: str | None,
    capture_unattributed_enabled: bool,
    is_side_request: bool,
) -> tuple[bool, RecalledMemory | None]:
    """Reset per-request arm latches, evaluate consent/principal/project gates, and handle
    side-request ledger replay. An own-recall subagent's fork replays only its own ledger key.
    Returns ``(proceed, short_circuit_result)``."""
    arm_mechanism_note(eligible=False)
    arm_memory_search_tool(eligible=False, loop_reading_on=False)
    if not (memory_injection_enabled() and user_id and _memory_opt_in(request)):
        return False, None
    if await open_principal(request, user_id, local_fail_open=True) is None:
        return False, None
    arm_memory_search_tool(eligible=True, loop_reading_on=loop_reading_enabled())
    if not await _project_memory_enabled(request, user_id, project):
        return False, None
    if project is None and not capture_unattributed_enabled:
        return False, None
    if attribution_session_id is None:
        return False, None
    arm_mechanism_note(eligible=True)
    if is_side_request:
        if resolve_subagent_recall(agent_id).own:
            pin_key, parent_pin_key = _own_recall_keys(agent_id, session_id, pin_key)
        return False, RecalledMemory(
            block=None,
            loop=None,
            replay=_side_request_replay(
                user_id=user_id,
                pin_key=pin_key,
                parent_pin_key=parent_pin_key,
                messages=messages,
            ),
        )
    return True, None


def _selection_provider() -> SelectionProvider:
    return extensions.get_selection() or local_selection_provider()


def _agent_scoped_readmit(requester_agent_id: str | None, subagent_recall: SubagentRecall) -> bool:
    """Whether recall's own-session fallback is limited to the requester's own rows.

    True for a root request and for a child in ``own`` mode. A child in ``ab`` or ``seed`` mode
    keeps the session-wide fallback.
    """
    return requester_agent_id is None or subagent_recall.label == "own"


async def _recall_in_scope(
    scope: _RecallScope,
    *,
    query_text: str,
    request_now: str,
    question_type: str | None,
    session_id: str | None,
    **overrides: Any,
) -> list[dict[str, Any]]:
    """One ``recall`` over the request's resolved scope. *overrides* add the call's own arguments."""
    return await recall(
        get_memory_sessionmaker(),
        user_id=scope.scoped_user_id,
        query=query_text,
        now=request_now,
        question_type=question_type,
        project=scope.scoped_project,
        cross_project=scope.cross_project,
        share_authorized_projects=scope.share_authorized,
        exclude_scope=scope.inject_scope,
        suppress_scope=scope.suppress_scope,
        exclude_session_id=session_id,
        **overrides,
    )


def _recall_context(
    scope: _RecallScope,
    *,
    rows: list[dict[str, Any]],
    pool_ids: list[Any],
    features_by_id: dict[int, dict[str, Any]],
    user_id: str,
    session_id: str,
    query_text: str,
    raw_query: str,
    question_type: str | None,
    request_now: str,
) -> RecallContext:
    return RecallContext(
        rows=rows,
        pool_ids=pool_ids,
        features_by_id=features_by_id,
        user_id=user_id,
        session_id=session_id,
        query_text=query_text,
        raw_query=raw_query,
        question_type=question_type,
        request_now=request_now,
        effective_project=scope.effective_project,
        scoped_project=scope.scoped_project,
    )


@dataclass(slots=True)
class _ScopedRecallOutcome:
    rows: list[dict[str, Any]]
    pool_ids: list[Any]
    candidate_features_by_id: dict[int, dict[str, Any]]
    provider: SelectionProvider
    plan: Any
    top_relevance: float | None
    low_confidence_floor: float
    abstain: bool


async def _execute_scoped_recall(
    *,
    scope: _RecallScope,
    user_id: str,
    attribution_session_id: str,
    query_text: str,
    question_type: str | None,
    session_id: str | None,
    request_now: str,
    requester_agent_id: str | None,
    agent_scoped_readmit: bool,
) -> _ScopedRecallOutcome:
    """Plan the recall with the selection provider, run it, filter, and check the abstain gate."""
    pool_ids: list[Any] = []
    candidate_features_by_id: dict[int, dict[str, Any]] = {}
    provider = _selection_provider()
    plan = await provider.plan(user_id, attribution_session_id)
    rows = await _recall_in_scope(
        scope,
        query_text=query_text,
        request_now=request_now,
        question_type=question_type,
        session_id=session_id,
        requester_agent_id=requester_agent_id,
        agent_scoped_readmit=agent_scoped_readmit,
        pool_out=pool_ids,
        features_out=candidate_features_by_id,
        **(plan.recall_overrides() if plan else {}),
    )
    rows = rows[:_MAX_RECALL_INJECTION_ROWS]
    if await _synthesized_only_for(user_id):
        rows = synthesized_only(rows)
    top_relevance = low_confidence_alert.top_relevance(rows)
    abstain = False
    low_confidence_floor = low_confidence_floor_default()
    try:
        settings = server_settings()
        low_confidence_floor = settings.get("memoryLowConfidenceFloor", low_confidence_floor)
        if settings.get("memoryAbstainEnabled") and top_relevance is not None:
            abstain = top_relevance < low_confidence_floor
    except Exception:  # noqa: BLE001 — fail-open: never abstain on a settings error
        abstain = False
    return _ScopedRecallOutcome(
        rows=rows,
        pool_ids=pool_ids,
        candidate_features_by_id=candidate_features_by_id,
        provider=provider,
        plan=plan,
        top_relevance=top_relevance,
        low_confidence_floor=low_confidence_floor,
        abstain=abstain,
    )


@dataclass(slots=True)
class _RenderedSelection:
    delivery_rows: list[dict[str, Any]]
    block: str | None
    rendered_ids: list[int]
    rendered_chars: list[int]
    experiment: dict[str, Any] | None
    snapshot: dict[str, Any] | None
    gate_empty: bool
    access_ids: list[int] | None
    ctx: RecallContext
    inblock: InblockDedupResult


async def _select_rows(
    provider: SelectionProvider, ctx: RecallContext, plan: Any
) -> Selection | None:
    """The provider's selection. A provider that raises leaves control's rows delivered."""
    try:
        return await provider.select(ctx, plan)
    except Exception as exc:  # noqa: BLE001 - a provider must never break the original recall
        logger.warn(
            f"[memory] selection provider failed; falling back to control: {type(exc).__name__}"
        )
        return None


async def _select_and_render_block(
    *,
    outcome: _ScopedRecallOutcome,
    scope: _RecallScope,
    user_id: str,
    attribution_session_id: str,
    query_text: str,
    raw_query: str,
    question_type: str | None,
    request_now: str,
) -> _RenderedSelection:
    """Let the selection provider pick the delivery rows, render the block, and finalize it."""
    ctx = _recall_context(
        scope,
        rows=outcome.rows,
        pool_ids=outcome.pool_ids,
        features_by_id=outcome.candidate_features_by_id,
        user_id=user_id,
        session_id=attribution_session_id,
        query_text=query_text,
        raw_query=raw_query,
        question_type=question_type,
        request_now=request_now,
    )
    selection = None if outcome.abstain else await _select_rows(outcome.provider, ctx, outcome.plan)
    if selection is None:
        selection = Selection(rows=outcome.rows)
    if outcome.abstain:
        inblock = InblockDedupResult(selection.rows, None)
        rendered = RenderedRecallBlock(None, [], [])
    else:
        inblock = await apply_inblock_dedup(
            selection.rows,
            get_sessionmaker=get_memory_sessionmaker,
            user_id=scope.scoped_user_id,
        )
        if inblock.drops:
            selection = replace(selection, rows=inblock.rows)
        rendered = build_recalled_memory_block_with_ids(
            selection.rows,
            now=request_now,
            query=query_text,
            pack_order=selection.pack_order
            or (selection.experiment or {}).get("packOrder") is True,
        )
    finalized = outcome.provider.finalize(ctx, selection, rendered)
    return _RenderedSelection(
        delivery_rows=selection.rows,
        block=rendered.text,
        rendered_ids=rendered.rendered_ids,
        rendered_chars=rendered.rendered_chars,
        experiment=selection.experiment,
        snapshot=selection.snapshot,
        gate_empty=finalized.gate_empty,
        access_ids=finalized.access_ids,
        ctx=ctx,
        inblock=inblock,
    )


async def _notify_inblock_dropped(
    event_id: int,
    inblock: InblockDedupResult,
    *,
    user_id: str,
    session_id: str,
    project: str | None,
) -> None:
    """Hand the rows that the in-block drop removed to the registered hook. Never raises."""
    hook = extensions.get_inblock_dropped()
    if not inblock.drops or inblock.record is None or hook is None:
        return
    evidence = extensions.InblockDropEvidence(
        event_id=event_id,
        user_id=user_id,
        session_id=session_id,
        project=project,
        threshold=inblock.record["t"],
        drops=inblock.drops,
    )
    try:
        await hook(evidence)
    except Exception as exc:  # fail-open: a hook must never break recall persistence
        logger.debug(f"[memory] in-block drop hook failed: {type(exc).__name__}")


def _record_and_schedule_recall_persistence(
    *,
    request: RequestStateCarrier,
    scope: _RecallScope,
    recall_result: _ScopedRecallOutcome,
    selection: _RenderedSelection,
    user_id: str,
    project: str | None,
    attribution_session_id: str,
    agent_id: str | None,
    parent_agent_id: str | None,
    session_id: str | None,
    query_text: str,
    raw_query: str,
    question_type: str | None,
    request_now: str,
    elapsed_seconds: float,
    ledger_ctx: _LedgerContext | None,
    subagent_recall: SubagentRecall,
) -> RecalledMemory | None:
    """Record recall metrics, schedule summary/event/access persistence, and wrap final memory."""
    from ..observability.recall_metrics import (  # noqa: PLC0415
        note_recall_for_miss_detection,
        record_recall,
    )

    rows = recall_result.rows
    block = selection.block
    record_recall(
        user_id=user_id,
        duration_ms=elapsed_seconds * 1000,
        rows=len(rows),
        injected_chars=len(block) if block else 0,
        project=scope.effective_project,
    )
    metrics.record_memory_recall_duration(elapsed_seconds)
    result_ids = [row["id"] for row in rows]
    note_recall_for_miss_detection(
        user_id=user_id,
        project=scope.effective_project,
        query=query_text,
        result_ids=result_ids,
    )

    effective_project = scope.effective_project
    pool_ids = recall_result.pool_ids
    top_relevance = recall_result.top_relevance
    low_confidence_floor = recall_result.low_confidence_floor
    provider = recall_result.provider
    plan = recall_result.plan
    ctx = selection.ctx
    rendered_ids = selection.rendered_ids
    rendered_chars = selection.rendered_chars
    snapshot = selection.snapshot
    experiment = selection.experiment
    inblock = selection.inblock

    if not rows:
        outcome = "empty"
    elif recall_result.abstain or selection.gate_empty:
        outcome = "abstained"
    elif top_relevance is None:
        outcome = "unscored"
    else:
        outcome = "injected"

    capture_query = capture_requested(request, has_selector_experiment=experiment is not None)

    async def _persist_recall_summary() -> None:
        candidate_features = None
        try:
            candidate_features = provider.snapshot(ctx)
        except Exception as exc:  # noqa: BLE001 — snapshot failure cannot lose the event
            logger.warn(
                f"[memory] candidate snapshot failed: {type(exc).__name__}; rows={len(rows)}"
            )
        try:
            async with get_memory_sessionmaker()() as db:
                await recall_stat.record_summary(
                    db,
                    user_id=user_id,
                    project=effective_project,
                    top_relevance=top_relevance,
                    tiers=[row.get("tier", "episodic") for row in rows],
                    outcome=outcome,
                    low_confidence_floor=low_confidence_floor,
                )
                await db.commit()
                await low_confidence_alert.maybe_alert_low_confidence(
                    db, user_id=user_id, top_relevance_value=top_relevance
                )
        except Exception as exc:  # noqa: BLE001 — best-effort, never breaks the proxy
            logger.debug(f"[memory] recall-summary persist failed: {type(exc).__name__}")

        try:
            fp_settings = server_settings()
            config_fingerprint = (
                f"{effective_recall_config_fingerprint()};"
                f"maxChars={effective_injection_max_chars()};"
                f"abstain={fp_settings.get('memoryAbstainEnabled')};"
                f"floor={low_confidence_floor}"
            )
            if experiment is not None and snapshot is not None:
                await provider.score_control(experiment, ctx, plan, snapshot)
            async with get_memory_sessionmaker()() as db:
                event_id = await injection_event.record(
                    db,
                    ts=now_iso(),
                    correlation_id=get_request_id(),
                    user_id=user_id,
                    session_id=attribution_session_id,
                    agent_id=agent_id,
                    parent_agent_id=parent_agent_id,
                    project=effective_project,
                    outcome=outcome,
                    top_relevance=top_relevance,
                    row_count=len(rows),
                    injected_chars=len(block) if block else 0,
                    candidate_ids=result_ids,
                    candidate_scores=[row.get("score") for row in rows],
                    candidate_dense_scores=[row.get("denseScore") for row in rows],
                    rendered_ids=rendered_ids,
                    pool_ids=pool_ids,
                    candidate_features=snapshot if snapshot is not None else candidate_features,
                    selector_experiment=experiment,
                    inblock_dedup=inblock.record,
                    config_fingerprint=config_fingerprint,
                    subagent_recall_mode=subagent_recall.label,
                    recall_origin="own" if subagent_recall.label is not None else None,
                    rendered_chars=(
                        rendered_chars
                        if rendered_ids and get_settings().memory_outcome_v2_enabled
                        else None
                    ),
                )
                await db.commit()
                await _notify_inblock_dropped(
                    event_id,
                    inblock,
                    user_id=user_id,
                    session_id=attribution_session_id,
                    project=effective_project,
                )
                if capture_query:
                    await _persist_recall_query(
                        db,
                        event_id,
                        user_id=user_id,
                        session_id=attribution_session_id,
                        project=project,
                        query_text=query_text,
                        raw_query=raw_query,
                        question_type=question_type,
                        now=request_now,
                    )
        except Exception as exc:  # noqa: BLE001 — best-effort, never breaks the proxy
            logger.debug(f"[memory] injection-event persist failed: {type(exc).__name__}")

    _schedule(_persist_recall_summary)
    if result_ids and not recall_result.abstain:
        from ..repositories.session_memory import (  # noqa: PLC0415 — resolve at call time so session_memory.record_access patches reach _bump
            record_access,
        )

        access_ids = (
            selection.access_ids
            if selection.access_ids is not None
            else [row["id"] for row in selection.delivery_rows]
        )

        async def _bump() -> None:
            try:
                await record_access(
                    get_memory_sessionmaker(),
                    memory_ids=access_ids,
                    stamp_iso=request_now,
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug(f"[memory] access-count bump failed: {type(exc).__name__}")

        _schedule(_bump)

    requester_agent_id = agent_id or None
    agent_scoped_readmit = _agent_scoped_readmit(requester_agent_id, subagent_recall)
    if ledger_ctx is not None:
        return _ledger_memory(
            ledger_ctx,
            block=block,
            result_ids=result_ids,
            scope=scope,
            now=request_now,
            question_type=question_type,
            exclude_session_id=session_id,
            requester_agent_id=requester_agent_id,
            agent_scoped_readmit=agent_scoped_readmit,
            recall_completed=True,
        )
    if not block and not mechanism_note_armed():
        return None
    loop = (
        LoopReadingContext(
            user_id=scope.scoped_user_id,
            project=scope.scoped_project,
            now=request_now,
            seen_ids=set(result_ids),
            max_hops=loop_reading_max_hops(),
            exclude_scope=scope.inject_scope,
            question_type=question_type,
            share_authorized_projects=scope.share_authorized,
            cross_project=scope.cross_project,
            exclude_session_id=session_id,
            requester_agent_id=requester_agent_id,
            agent_scoped_readmit=agent_scoped_readmit,
            suppress_scope=scope.suppress_scope,
        )
        if loop_reading_enabled() or mechanism_note_armed()
        else None
    )
    return RecalledMemory(block=block, loop=loop)


async def _build_recalled_memory(
    request: RequestStateCarrier,
    get_query_text: Callable[[], str],
    user_id: str | None,
    project: str | None = None,
    *,
    pin_key: str | None = None,
    parent_pin_key: str | None = None,
    session_id: str | None = None,
    messages: Any = None,
    attribution_session_id: str | None = None,
    agent_id: str | None = None,
    parent_agent_id: str | None = None,
    capture_unattributed_enabled: bool = True,
    is_side_request: bool = False,
) -> RecalledMemory | None:
    """Gated, fail-open ``<recalled_memory>`` block for this request, or None."""
    proceed, short_circuit = await _check_recall_gates_and_fork_replay(
        request,
        user_id,
        project,
        pin_key=pin_key,
        parent_pin_key=parent_pin_key,
        session_id=session_id,
        agent_id=agent_id,
        messages=messages,
        attribution_session_id=attribution_session_id,
        capture_unattributed_enabled=capture_unattributed_enabled,
        is_side_request=is_side_request,
    )
    if not proceed:
        return short_circuit
    assert user_id is not None and attribution_session_id is not None
    # An own-recall child never seeds from its parent. With subagentSessionSplit off it also needs
    # its own ledger key, because the shared session key would let its request reset the parent
    # ledger.
    subagent_recall = resolve_subagent_recall(agent_id)
    requester_agent_id = agent_id or None
    if subagent_recall.own:
        pin_key, parent_pin_key = _own_recall_keys(agent_id, session_id, pin_key)
    ledger_ctx = _ledger_context(
        user_id=user_id, pin_key=pin_key, parent_pin_key=parent_pin_key, messages=messages
    )
    raw_query = get_query_text()
    if not raw_query and ledger_ctx is None and not mechanism_note_armed():
        return None
    try:
        query_text, question_type = build_recall_query(raw_query) if raw_query else ("", None)
        eager_done = ledger_ctx is not None and (
            ledger_ctx.ledger is not None and ledger_ctx.ledger.eager_recall_done
        )
        if not query_text or eager_done:
            if ledger_ctx is None:
                if not mechanism_note_armed():
                    return None
                return _note_only_memory(await _recall_scope(request, user_id, project))
            replay_scope = await _recall_scope(request, user_id, project)
            if (
                ledger_ctx.seeded
                and (seeded_ledger := ledger_ctx.ledger) is not None
                and subagent_recall.label is not None
            ):
                seeded_rows = len(seeded_ledger.seen_ids)
                seeded_chars = sum(
                    len(entry.text) + len(entry.directive) for entry in seeded_ledger.entries
                )
                _schedule(
                    lambda: _persist_seeded_event(
                        row_count=seeded_rows,
                        injected_chars=seeded_chars,
                        user_id=user_id,
                        session_id=attribution_session_id,
                        agent_id=agent_id,
                        parent_agent_id=parent_agent_id,
                        project=replay_scope.effective_project,
                        mode_label=subagent_recall.label,
                        correlation_id=get_request_id(),
                    )
                )
            return _ledger_memory(
                ledger_ctx,
                block=None,
                result_ids=[],
                scope=replay_scope,
                now=now_iso(),
                question_type=None,
                exclude_session_id=session_id,
                requester_agent_id=requester_agent_id,
                agent_scoped_readmit=_agent_scoped_readmit(requester_agent_id, subagent_recall),
                recall_completed=False,
            )
        scope = await _recall_scope(request, user_id, project)
        start = time.perf_counter()
        request_now = now_iso()
        outcome = await _execute_scoped_recall(
            scope=scope,
            user_id=user_id,
            attribution_session_id=attribution_session_id,
            query_text=query_text,
            question_type=question_type,
            session_id=session_id,
            request_now=request_now,
            requester_agent_id=requester_agent_id,
            agent_scoped_readmit=_agent_scoped_readmit(requester_agent_id, subagent_recall),
        )
        selection = await _select_and_render_block(
            outcome=outcome,
            scope=scope,
            user_id=user_id,
            attribution_session_id=attribution_session_id,
            query_text=query_text,
            raw_query=raw_query,
            question_type=question_type,
            request_now=request_now,
        )
        return _record_and_schedule_recall_persistence(
            request=request,
            scope=scope,
            recall_result=outcome,
            selection=selection,
            user_id=user_id,
            project=project,
            attribution_session_id=attribution_session_id,
            agent_id=agent_id,
            parent_agent_id=parent_agent_id,
            session_id=session_id,
            query_text=query_text,
            raw_query=raw_query,
            question_type=question_type,
            request_now=request_now,
            elapsed_seconds=time.perf_counter() - start,
            ledger_ctx=ledger_ctx,
            subagent_recall=subagent_recall,
        )
    except Exception as exc:  # noqa: BLE001 — memory injection must never break the proxy
        arm_mechanism_note(eligible=False)
        logger.warn(f"[memory] injection recall failed for user_id={user_id}: {type(exc).__name__}")
        return None


async def build_recalled_memory_deadlined(
    request: RequestStateCarrier,
    get_query_text: Callable[[], str],
    user_id: str | None,
    project: str | None = None,
    *,
    deadline_ms: int,
    on_shed: Callable[[], None] | None = None,
    pin_key: str | None = None,
    parent_pin_key: str | None = None,
    session_id: str | None = None,
    messages: Any = None,
    attribution_session_id: str | None = None,
    agent_id: str | None = None,
    parent_agent_id: str | None = None,
    capture_unattributed_enabled: bool = True,
    is_side_request: bool = False,
) -> RecalledMemory | None:
    """Deadline-wrapped ``_build_recalled_memory`` (fail-open recall deadline).

    ``deadline_ms <= 0`` (the default) is byte-identical to calling
    ``_build_recalled_memory`` directly — no ``asyncio.wait_for``, zero added hot-path
    cost. When positive, a recall that outruns the deadline is cancelled and treated
    like any other fail-open path: no exception escapes, the request proceeds with no
    ``<recalled_memory>`` block. Cancellation lands inside ``_build_recalled_memory``'s
    own awaits (recall / DB gates), before its fire-and-forget summary/access-bump tasks
    are scheduled — a shed never leaves a dangling task behind. ``on_shed`` is an
    optional zero-arg visibility callback fired only on an actual shed — a metrics hook
    fired at the route/deadline seam by the caller, distinct from the internal
    recall-stage skip/latency counters this module records directly via ``metrics``.

    ``attribution_session_id``/``agent_id``/``parent_agent_id``/
    ``capture_unattributed_enabled``/``is_side_request`` pass straight through to
    ``_build_recalled_memory`` — see that function's docstring.
    """
    if deadline_ms <= 0:
        return await _build_recalled_memory(
            request,
            get_query_text,
            user_id,
            project,
            pin_key=pin_key,
            parent_pin_key=parent_pin_key,
            session_id=session_id,
            messages=messages,
            attribution_session_id=attribution_session_id,
            agent_id=agent_id,
            parent_agent_id=parent_agent_id,
            capture_unattributed_enabled=capture_unattributed_enabled,
            is_side_request=is_side_request,
        )
    try:
        return await asyncio.wait_for(
            _build_recalled_memory(
                request,
                get_query_text,
                user_id,
                project,
                pin_key=pin_key,
                parent_pin_key=parent_pin_key,
                session_id=session_id,
                messages=messages,
                attribution_session_id=attribution_session_id,
                agent_id=agent_id,
                parent_agent_id=parent_agent_id,
                capture_unattributed_enabled=capture_unattributed_enabled,
                is_side_request=is_side_request,
            ),
            timeout=deadline_ms / 1000,
        )
    except TimeoutError:
        # Same reason as the fail-open except inside _build_recalled_memory: a shed request ships
        # no block and no loop context, so the note would teach a grammar with no scrub
        # behind it. Re-resolving a scope here to keep the note would spend exactly the latency
        # the shed exists to bound.
        arm_mechanism_note(eligible=False)
        logger.warn(f"[memory] recall shed: exceeded {deadline_ms}ms deadline")
        if on_shed is not None:
            on_shed()
        return None


def _loop_to_wire(loop: LoopReadingContext) -> dict[str, Any]:
    """Wire form of *loop*, minus ``ledger.messages``: the caller reattaches its own list."""
    return {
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


def serialize_recalled_memory_for_wire(
    recalled: RecalledMemory | None,
    *,
    note_arm: str,
    tool_armed: bool,
    shed: bool,
    inject_scope: ProjectInjectScope | None = None,
) -> RecallServiceResponse:
    """The Memory Service's reply for one recall: *recalled* plus the per-request latches
    (note arm, tool arm, shed) the caller must re-apply to its own context."""
    block, replay, loop = (
        (recalled.block, recalled.replay, recalled.loop)
        if recalled is not None
        else (None, (), None)
    )
    return RecallServiceResponse(
        block=block,
        replay=[
            {
                "turn_index": entry.turn_index,
                "role": entry.role,
                "turn_hash": entry.turn_hash,
                "text": entry.text,
                "directive": entry.directive,
            }
            for entry in replay
        ],
        loop=_loop_to_wire(loop) if loop is not None else None,
        note_arm=note_arm,
        tool_armed=tool_armed,
        shed=shed,
        inject_scope=inject_scope.to_wire() if inject_scope is not None else None,
    )


async def execute_service_recall(req: RecallServiceRequest) -> RecallServiceResponse:
    """Memory Service side of recall: the same gated, deadline-wrapped build the in-process
    path runs, against a synthetic request-state carrier built from *req*.

    The fire-and-forget writes (injection event, recall summary, access-count bump) are
    scheduled by ``_build_recalled_memory`` itself, so they happen here exactly as they would
    in-process. The note arm, tool arm and shed verdict are read back off this request's
    context afterwards and shipped to the caller, which owns the outbound body they shape.
    """
    carrier = SimpleNamespace(
        state=SimpleNamespace(
            proxy_memory_enabled=req.proxy_memory_enabled,
            proxy_user_id=req.user_id,
            recall_query_consent=req.recall_query_consent,
        )
    )
    shed = False

    def on_shed() -> None:
        nonlocal shed
        shed = True

    recalled = await build_recalled_memory_deadlined(
        carrier,
        lambda: req.query_text or "",
        req.user_id,
        req.project,
        deadline_ms=req.deadline_ms,
        on_shed=on_shed,
        pin_key=req.pin_key,
        parent_pin_key=req.parent_pin_key,
        session_id=req.session_id,
        messages=req.messages,
        attribution_session_id=req.attribution_session_id,
        agent_id=req.agent_id,
        parent_agent_id=req.parent_agent_id,
        capture_unattributed_enabled=req.capture_unattributed_enabled,
        is_side_request=req.is_side_request,
    )
    return serialize_recalled_memory_for_wire(
        recalled,
        note_arm=mechanism_note_arm(),
        tool_armed=memory_search_tool_armed(),
        shed=shed,
        inject_scope=getattr(carrier.state, "_memory_inject_scope", None),
    )


_MCP_ITEM_FIELDS = (
    "id",
    "tier",
    "role",
    "content",
    "project",
    "score",
    "ts",
    "knowledgeType",
    "sessionId",
)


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
                        f"{effective_recall_config_fingerprint()};"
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


def _selection_field(
    *,
    applied: bool,
    pool: int = 0,
    kept: int = 0,
    reason: str | None = None,
    score_ms: float = 0.0,
    pack_order: bool = False,
) -> dict[str, Any]:
    return {
        "applied": applied,
        "pool": pool,
        "kept": kept,
        "reason": reason,
        "scoreMs": round(score_ms, 2),
        "packOrder": pack_order,
    }


async def _mcp_local_provider() -> LocalSelectionProvider | None:
    """The local provider, only when selection is on and no extension provides its own."""
    if extensions.get_selection() is not None or get_settings().memory_local_selection != "on":
        return None
    # The first load reads and checks the artifact file. It must not block the event loop.
    provider = await asyncio.to_thread(local_selection_provider)
    return provider if isinstance(provider, LocalSelectionProvider) else None


async def _mcp_gate(
    provider: LocalSelectionProvider,
    scope: _RecallScope,
    *,
    user_id: str,
    query: str,
    query_text: str,
    question_type: str | None,
    request_now: str,
    session_id: str | None,
) -> tuple[list[dict[str, Any]] | None, bool, dict[str, Any]]:
    """The rows the gate kept (None when the control rows must be delivered), whether the block
    lists them in that order, and the result field."""
    if (plan := await provider.plan(user_id, session_id or "")) is None:
        return None, False, _selection_field(applied=False, reason="no_plan")
    pool_ids: list[Any] = []
    features_by_id: dict[int, dict[str, Any]] = {}
    rows = await _recall_in_scope(
        scope,
        query_text=query_text,
        request_now=request_now,
        question_type=question_type,
        session_id=session_id,
        pool_out=pool_ids,
        features_out=features_by_id,
        **plan.recall_overrides(),
    )
    ctx = _recall_context(
        scope,
        rows=rows,
        pool_ids=pool_ids,
        features_by_id=features_by_id,
        user_id=user_id,
        session_id=session_id or "",
        query_text=query_text,
        raw_query=query,
        question_type=question_type,
        request_now=request_now,
    )
    started = time.monotonic()
    selection: Selection | None = None
    reason = "refused"
    try:
        with recall_timing.stage(recall_timing.GATE_SCORE):
            selection = await provider.select(ctx, plan)
    except Exception as exc:  # noqa: BLE001 - a provider must never break the original recall
        reason = (
            "deadline" if isinstance(exc, SelectionError) and str(exc) == "deadline" else "error"
        )
        logger.warn(f"[memory] mcp selection failed; falling back to control: {reason}")
    score_ms = (time.monotonic() - started) * 1000
    if selection is None:
        if reason == "refused" and not plan.query_vector:
            reason = "no_query_vector"
        field = _selection_field(applied=False, pool=len(rows), reason=reason, score_ms=score_ms)
        return None, False, field
    return (
        selection.rows,
        selection.pack_order,
        _selection_field(
            applied=True,
            pool=len(rows),
            kept=len(selection.rows),
            reason=None if selection.rows else "gate_empty",
            score_ms=score_ms,
            pack_order=selection.pack_order,
        ),
    )


def _mcp_k(k: int) -> int:
    """Limit *k* to the range from 1 to ``memory_mcp_max_k``."""
    return max(1, min(k, get_settings().memory_mcp_max_k))


async def execute_mcp_recall(
    *,
    user_id: str,
    query: str,
    project: str | None = None,
    tiers: list[str] | None = None,
    k: int | None = None,
    max_chars: int | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Recall for an MCP ``memory_recall`` call: the proxy path's scoping and telemetry, no proxy.

    Resolves the same ``_recall_scope`` the injected path does (per-project inject consent,
    suppression, project links, linked sources, project sharing, ``memoryCrossProject``) against
    a synthetic request-state carrier, so a client cannot read what the proxy would withhold.
    The caller's mirrored principal must be open first (unknown is closed, an empty result with
    ``scopeBlocked`` False: this is consent, not project scope); a project whose inject state
    resolves off returns an empty, ``scopeBlocked`` result.
    Telemetry is scheduled fire-and-forget exactly like the proxy's; ``drain_pending_writes``
    flushes it.

    *k* is the caller's own limit, and ``memory_mcp_max_k`` is the largest value that counts. With
    no *k* the recall keeps ``memory_mcp_default_k`` rows.
    When the local selection provider is on, no extension provides its own, and the provider
    accepts the request, the gate chooses the rows instead. Then no *k* means the character budget
    is the only ceiling, and an explicit *k* is a second one. In the packer mode ``density`` the
    gate orders its rows by probability per charged character, and *k* keeps the first *k* rows of
    that order. The block lists the rows in that order too. The result gains a ``selection``
    field. When the gate cannot answer, the rows are those of the same call with selection off. A
    call with *tiers* skips the gate, because the gate scores the unrestricted pool, and reports
    the reason ``tiers``.

    *max_chars* is a further ceiling for the rendered block. It applies to the gate and to the
    original path alike, and it can only lower the product budget. When it is set, ``items`` hold
    the rows that the block shows. When it is not set, nothing changes.
    """
    carrier = SimpleNamespace(state=SimpleNamespace(proxy_user_id=user_id))
    empty: dict[str, Any] = {
        "items": [],
        "formatted": "",
        "project": project,
        "scopeBlocked": False,
    }
    if await open_principal(carrier, user_id, local_fail_open=True) is None:
        return empty
    if not await _project_memory_enabled(carrier, user_id, project):
        return empty | {"scopeBlocked": True}
    query_text, question_type = build_recall_query(query)
    if not query_text:
        return empty
    scope = await _recall_scope(carrier, user_id, project)
    request_now = now_iso()
    kept: list[dict[str, Any]] | None = None
    pack_order = False
    selection: dict[str, Any] | None = None
    if (provider := await _mcp_local_provider()) is not None:
        if tiers is not None:
            selection = _selection_field(applied=False, reason="tiers")
        else:
            kept, pack_order, selection = await _mcp_gate(
                provider,
                scope,
                user_id=user_id,
                query=query,
                query_text=query_text,
                question_type=question_type,
                request_now=request_now,
                session_id=session_id,
            )
    if kept is None:
        rows = await _recall_in_scope(
            scope,
            query_text=query_text,
            request_now=request_now,
            question_type=question_type,
            session_id=session_id,
            k=_mcp_k(get_settings().memory_mcp_default_k if k is None else k),
            tiers=tiers,
        )
    else:
        rows = kept if k is None else kept[: _mcp_k(k)]
    with recall_timing.stage(recall_timing.RENDER):
        rendered = build_recalled_memory_block_with_ids(
            rows, now=request_now, max_chars=max_chars, query=query_text, pack_order=pack_order
        )
    if kept is not None or max_chars is not None:
        shown = set(rendered.rendered_ids)
        rows = [row for row in rows if row.get("id") in shown]
    _schedule(
        lambda: _persist_mcp_recall(
            user_id=user_id,
            session_id=session_id,
            project=scope.effective_project,
            rows=rows,
            rendered_ids=rendered.rendered_ids,
            rendered_chars=rendered.rendered_chars,
            block_chars=len(rendered.text) if rendered.text else 0,
            stamp_iso=request_now,
        )
    )
    result = empty | {
        "items": [{field: row.get(field) for field in _MCP_ITEM_FIELDS} for row in rows],
        "formatted": rendered.text or "",
    }
    return result if selection is None else result | {"selection": selection}


async def drain_pending_writes() -> None:
    """Await in-flight recall-summary/access-bump write-through tasks before engine disposal."""
    await await_pending_tasks(_pending_tasks)


def _reset_state() -> None:
    """Clear in-flight task refs. For testing only."""
    _pending_tasks.clear()
