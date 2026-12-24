"""Per-session memory ledger core: entry model, canonical hashing, divergence
check, and a bounded tenant-keyed store.

Pure module: nothing outside
memory/injection/ imports this yet — the feature is invisible. A ledger records
the exact rendered text of every recalled-memory block that has ALREADY gone
upstream for a session, keyed by that session's cache-pin identity, so a later
request can replay those bytes verbatim instead of rebuilding them — byte
stability is what keeps a replayed entry inside Anthropic's cached prefix
instead of busting it. This module must never raise into the proxy
hot path: any unexpected shape in a caller-supplied ``messages`` list is
treated as divergence (reset-and-recall-again), never as a crash.

Dependency-graph rule (memory/__init__.py): this module may reach
config and shared/platform (logs, metrics) directly and, within memory/, only shared/retrieval/
observability/repositories (injection's allowed successor set) — never
the gateway's route modules, never settings.server_settings directly (settings go through
shared/runtime_config.py's typed helpers).
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

# Absolute on purpose: relatively importing the top-level metrics module from inside a
# memory/ subpackage can silently resolve to a memory-local `metrics`.
from ..shared.platform import metrics

from ..shared.recall_content import agent_reported_recall_enabled
from ..shared.runtime_config import get_settings, int_setting
from . import ledger_erase
from .ledger_erase import RowSources, ShareRecord
from .placement import place_block

# Sessions: a hard cap on how many (user_id, pin_key) ledgers may be held at
# once, least-recently-used evicted first. Deliberately NOT the host application's
# uncapped session-pin cache,
# whose idle-prune task only runs via stale-cleanup wiring that never
# runs on a serving process (role=web). The cap counts whole session ledgers, not
# entries: each ledger's own 1-32 entry cap (memoryLedgerMaxEntries) is independent.
_MAX_LEDGERS = 64


@dataclass(frozen=True, slots=True, kw_only=True)
class LedgerEntry:
    """One frozen, previously-injected block, pinned to the turn it was appended to.

    ``text`` is the EXACT rendered string that went upstream for this entry and
    is never re-rendered on replay — re-rendering would change its bytes between
    requests, which is the one mechanism that busts the cache.

    ``directive`` is the loop-reading directive frozen alongside it (non-empty on
    at most one entry per ledger, the first), held as its OWN segment rather than
    concatenated into ``text``. Replay emits ``text + directive``, byte-identical
    to one combined string — but only a separately addressable directive can be
    DROPPED for a request whose interception is unarmed. It has to be droppable:
    the directive is frozen once and replays for the life of the session, while
    ``loop_ctx`` is rebuilt per request and is None whenever the gate reads OFF
    (toggle flipped, or its fail-open-to-OFF on a settings-read error). Shipping
    the directive then teaches the model to emit ``<memory_search>`` with nothing
    watching for it, and the sentinel reaches the client as visible answer text.
    """

    turn_index: int
    role: str
    turn_hash: str
    text: str
    directive: str = ""


@dataclass(slots=True, kw_only=True)
class SessionLedger:
    """Per-session ledger state. Mutable: entries accrue and eager_recall_done /
    seen_ids / updated_at all change in place as a session progresses."""

    entries: list[LedgerEntry] = field(default_factory=list)
    messages_len_at_write: int = 0
    anchor_hash: str = ""
    eager_recall_done: bool = False
    seen_ids: set[Any] = field(default_factory=set)
    # The users whose rows the entries hold, beside the user of the ledger key.
    owners: set[str] = field(default_factory=set)
    unknown_owners: bool = False
    # One record for each row of another person. Each replay checks them.
    shares: set[ShareRecord] = field(default_factory=set)
    # The consent start of each agent report in the entries. None is the start in local mode.
    agent_starts: set[str | None] = field(default_factory=set)
    updated_at: float = field(default_factory=time.monotonic)


def _strip_cache_control(value: Any) -> Any:
    """Recursively drop every ``cache_control`` key, at any nesting depth,
    without mutating *value* — some message dicts here are shared by reference
    with the request-log/pricing copy of the body, so this always copies."""
    if isinstance(value, dict):
        return {k: _strip_cache_control(v) for k, v in value.items() if k != "cache_control"}
    if isinstance(value, list):
        return [_strip_cache_control(v) for v in value]
    return value


def canonical_turn_hash(message: dict[str, Any]) -> str:
    """blake2b-16 canonical hash of *message*, ``cache_control`` stripped at
    every depth before serialization.

    The strip is mandatory, not defensive. In real traffic, ``cache_control``
    markers change position within the shared prefix in most consecutive
    same-session request pairs, and an older turn often LOSES its marker entirely.
    Hashing the marker would false-diverge most turns -> reset -> a fresh recall and
    fresh injected bytes on nearly every request — manufacturing the exact
    cache-bust failure mode (a sharp rise in total spend) this ledger exists to
    avoid, by accident, in the one function meant to keep it inert.
    """
    canonical = json.dumps(
        _strip_cache_control(message), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.blake2b(canonical.encode("utf-8"), digest_size=16).hexdigest()


def _record_diverged() -> bool:
    metrics.record_memory_ledger_outcome("diverged")
    return False


def validate_ledger(ledger: SessionLedger, messages: list[Any]) -> bool:
    """True when *ledger* still matches *messages* (i.e. NOT diverged).

    Cheap O(1) structural pre-checks run before any hashing (the cost must never
    grow with the session, only with ``len(ledger.entries)``):
    a shrunken history, an out-of-range pinned turn, or a role change at a
    pinned turn all short-circuit before a single hash is computed. Only then
    are the anchor turn and each pinned turn hashed and compared.

    Any unexpected shape in *messages* is caught and treated as divergence —
    this function must never raise into the proxy hot path.
    """
    try:
        if len(messages) < ledger.messages_len_at_write:
            return _record_diverged()
        for entry in ledger.entries:
            if entry.turn_index >= len(messages):
                return _record_diverged()
            if messages[entry.turn_index].get("role") != entry.role:
                return _record_diverged()
        if canonical_turn_hash(messages[0]) != ledger.anchor_hash:
            return _record_diverged()
        for entry in ledger.entries:
            if canonical_turn_hash(messages[entry.turn_index]) != entry.turn_hash:
                return _record_diverged()
        return True
    except Exception:  # noqa: BLE001 — malformed messages must never break the proxy
        return _record_diverged()


def replay_entries(out: dict[str, Any], entries: Sequence[LedgerEntry]) -> int:
    """Replay every *entries* into *out*, each at its own pinned ``turn_index``,
    in ledger order. Return how many were placed.

    Unlike ``inject_memory``, this carries NO marker-idempotence guard: a
    session may legitimately accumulate more than one ``<recalled_memory>``
    block across its ledger, so skipping a "duplicate" marker here would
    silently drop every entry after the first. Entries pinned at the SAME
    ``turn_index`` apply sequentially, each re-evaluating the str/list
    placement branch against that turn's CURRENT state — so a ``str`` turn
    becomes list-shaped after its first entry lands, and the second entry's
    placement takes the list/APPEND branch.

    Each entry is emitted as ``text + directive`` — its two frozen segments
    concatenated, never re-rendered. An entry whose segments are both empty is
    skipped: that happens only to a directive-only entry whose directive was
    stripped (``strip_directives``), and Anthropic rejects an empty text block
    outright.

    Delegates the actual per-turn placement to ``placement.place_block``, the
    same primitive ``inject_memory`` uses, so both paths place identically by
    construction. A no-op (per-entry skip, never a raise) for a non-list
    ``out["messages"]``, an out-of-range ``turn_index``, or a non-dict
    message at that index — this must never break the proxy hot path on a
    malformed body.
    """
    messages = out.get("messages")
    if not isinstance(messages, list):
        return 0
    return sum(
        place_block(messages, entry.turn_index, block)
        for entry in entries
        if (block := entry.text + entry.directive)
    )


def strip_directives(entries: Sequence[LedgerEntry]) -> tuple[LedgerEntry, ...]:
    """*entries* with every frozen loop directive dropped — what replays for a request
    whose loop interception is NOT armed.

    Only the directive segment goes; each entry's ``text`` still replays byte for byte,
    so the recalled memory itself survives a gate flip and only the instruction that
    invites a ``<memory_search>`` reply disappears. The bytes of an affected entry do
    change relative to the armed requests around it (unavoidable — that IS the fix), so
    a flip costs one cache miss on the turns it touches; a leaked sentinel costs the
    user their answer.
    """
    return tuple(replace(e, directive="") if e.directive else e for e in entries)


def _max_entries() -> int:
    return int_setting(
        "memoryLedgerMaxEntries", env_default=get_settings().memory_ledger_max_entries, lo=1, hi=32
    )


def _idle_seconds() -> float:
    minutes = int_setting(
        "memoryLedgerIdleMinutes",
        env_default=get_settings().memory_ledger_idle_minutes,
        lo=1,
        hi=1440,
    )
    return minutes * 60.0


# (user_id, pin_key) -> ledger. A flat, tenant-keyed map — NOT nested per-user
# buffers — because each tenant holds at most one ledger per pin_key, unlike
# recall_metrics.py's per-tenant ring buffers of many samples. An OrderedDict, not a
# plain dict: iteration order IS the LRU order (least-recently-used first), maintained
# by move_to_end() on every get_ledger/ensure_ledger hit — see _MAX_LEDGERS above.
_ledgers = ledger_erase.STORE


def get_ledger(*, user_id: str, pin_key: str) -> SessionLedger | None:
    """The (*user_id*, *pin_key*) ledger, or None on a miss (absent or idle-expired).

    *user_id* is a required keyword, mirroring recall_metrics_snapshot(*,
    user_id=...) — entry text is recalled memory content, so a read must never
    be able to return another tenant's ledger.

    A hit counts as a use: it promotes the ledger to most-recently-used (so it
    survives the next eviction at ``_MAX_LEDGERS``) and refreshes ``updated_at``
    (so it survives the next idle sweep too) — true LRU, not FIFO. A caller that
    must NOT extend a ledger's life or shield it from eviction — a side-request
    fork replaying the main conversation's cache — uses ``peek_ledger`` instead.
    """
    key = (user_id, pin_key)
    ledger = _ledgers.get(key)
    if ledger is None:
        metrics.record_memory_ledger_outcome("miss")
        return None
    if time.monotonic() - ledger.updated_at > _idle_seconds():
        _ledgers.pop(key, None)
        metrics.record_memory_ledger_outcome("miss")
        return None
    _ledgers.move_to_end(key)
    ledger.updated_at = time.monotonic()
    metrics.record_memory_ledger_outcome("hit")
    return ledger


def peek_ledger(*, user_id: str, pin_key: str) -> SessionLedger | None:
    """Read-only sibling of ``get_ledger``: same lookup, same idle-expiry check, same
    hit/miss metrics — but never counts as a use.

    No LRU promotion, no ``updated_at`` refresh, and an idle-expired ledger is left in
    the store rather than popped: a peek changes nothing about the store or the ledger it
    reads, only what it returns. The same tenant-keyed lookup as ``get_ledger``, so a
    colliding ``pin_key`` under another ``user_id`` is simply a miss.
    """
    ledger = _ledgers.get((user_id, pin_key))
    if ledger is None or time.monotonic() - ledger.updated_at > _idle_seconds():
        metrics.record_memory_ledger_outcome("miss")
        return None
    metrics.record_memory_ledger_outcome("hit")
    return ledger


def ensure_ledger(*, user_id: str, pin_key: str) -> SessionLedger:
    """The (*user_id*, *pin_key*) ledger, created (size-capped) if absent.

    The WRITE-path accessor, deliberately distinct from ``get_ledger``: it
    records no hit/miss outcome (a write is not a lookup) and applies no idle
    TTL (the caller is writing now, so the ledger is by definition live). An
    existing-ledger hit still promotes it to most-recently-used, same as
    ``get_ledger`` — a write is a use too. Use it to reach the ledger a just-appended
    entry landed in — for the per-session scalars (``eager_recall_done``,
    ``seen_ids``) that live beside the entries.
    """
    key = (user_id, pin_key)
    ledger = _ledgers.get(key)
    if ledger is None:
        if len(_ledgers) >= _MAX_LEDGERS:
            _ledgers.popitem(last=False)
        _ledgers[key] = ledger = SessionLedger()
    else:
        _ledgers.move_to_end(key)
    return ledger


def append_entry(
    *,
    user_id: str,
    pin_key: str,
    entry: LedgerEntry,
    messages_len: int,
    anchor_hash: str,
    sources: RowSources | None = None,
) -> bool:
    """Append *entry* to the (*user_id*, *pin_key*) ledger, creating it if absent.

    Refuses once memoryLedgerMaxEntries is reached and records the refusal — an
    existing entry is NEVER evicted to make room, because dropping one changes
    the prefix and busts the cache, which is worse than simply not persisting
    the new one (the recall still runs; its block is just injected ephemerally
    for that one request, exactly today's behavior).

    Also refuses when an erase ran after *sources* (ledger_erase.is_stale). Without
    *sources*, the owners are unknown, so each later erase of any user drops the ledger.
    """
    sources = sources or RowSources()
    with ledger_erase.LOCK:
        if ledger_erase.is_stale(user_id, sources):
            return False
        existing = _ledgers.get((user_id, pin_key))
        if existing is not None and len(existing.entries) >= _max_entries():
            metrics.record_memory_ledger_outcome("overflow")
            return False
        ledger = ensure_ledger(user_id=user_id, pin_key=pin_key)
        ledger.entries.append(entry)
        # An owner without a record in this save is unknown, also when an older record names them.
        recorded = {user_id, *(share.member for share in sources.shares)}
        if sources.owners is None or not recorded.issuperset(sources.owners):
            ledger.unknown_owners = True
        ledger.owners.update(sources.owners or ())
        ledger.shares.update(sources.shares)
        ledger.agent_starts.update(sources.agent_starts)
        ledger.messages_len_at_write = messages_len
        ledger.anchor_hash = anchor_hash
        ledger.updated_at = time.monotonic()
        return True


def latch_eager_recall(*, user_id: str, pin_key: str, messages: list[Any]) -> SessionLedger:
    """Record that this session's one eager recall has RUN, without appending an entry.

    A recall that completed but produced no block (it found nothing, or the
    abstain gate suppressed it) still consumed the session's eager recall, and the latch
    lives beside the entries rather than among them because there are no bytes to freeze:
    an empty entry would put a blank text block into every later request's replay, which
    Anthropic rejects outright and which ``replay_entries`` therefore skips. ``entries`` is
    untouched here, so what replays is byte-identical to what an unlatched ledger replays.

    ``seen_ids`` is deliberately NOT touched: it is the hop dedupe set, meaning
    "already in front of the model", and only the caller knows whether this recall's rows
    got there. Folding an ABSTAINED recall's ids in would hide rows the abstain gate
    suppressed from every later ``<memory_search>`` hop — permanently closing the one
    channel left that could still surface them.

    Stamping ``anchor_hash``/``messages_len_at_write`` is load-bearing, not bookkeeping: an
    entryless ledger left with the ``anchor_hash=""`` default fails ``validate_ledger`` on
    the very next request, which resets it and discards the latch — reinstating the
    recall-on-every-turn loop one request later. Both are the same values ``append_entry``
    stamps, so a ledger that also took an entry this request lands identically either way.
    """
    ledger = ensure_ledger(user_id=user_id, pin_key=pin_key)
    ledger.eager_recall_done = True
    ledger.messages_len_at_write = len(messages)
    ledger.anchor_hash = canonical_turn_hash(messages[0])
    ledger.updated_at = time.monotonic()
    return ledger


def append_hop_entry(
    *,
    user_id: str,
    pin_key: str,
    turn_index: int,
    messages: list[Any],
    text: str,
    sources: RowSources | None = None,
) -> bool:
    """Freeze one evidence-loop hop's rendered block as its OWN new entry, pinned at
    *turn_index* (hop x memory ledger).

    The hop-time counterpart to recall_injection.py's ``_ledger_append``: every hop
    gets a fresh entry rather than growing one already frozen, because a frozen
    entry's bytes must never change once appended (byte stability) — that is
    also why *text* must NOT carry the loop directive; only the live re-issued request
    gets it, never what is persisted here. Same cap/no-eviction contract as
    ``append_entry``: past ``memoryLedgerMaxEntries`` this refuses and the caller
    still injects *text* into the current request's live reissue regardless — only
    whether a LATER request replays it depends on the return value.

    Pass the *sources* object that ``run_hop`` filled for *text*. Without it, or with an object
    that no hop filled, the save is refused while recall of agent reports is on, because the
    ledger could not record the consent of a report. With that setting off, the save is refused
    when any erase ran in the last 10 minutes, and each later erase of any user drops the ledger.
    With auth on, the next request does not replay such a ledger, because no check can cover it.
    """
    if (sources is None or sources.since is None) and agent_reported_recall_enabled():
        return False
    entry = LedgerEntry(
        turn_index=turn_index,
        role="user",
        turn_hash=canonical_turn_hash(messages[turn_index]),
        text=text,
    )
    return append_entry(
        user_id=user_id,
        pin_key=pin_key,
        entry=entry,
        messages_len=len(messages),
        anchor_hash=canonical_turn_hash(messages[0]),
        sources=sources,
    )


def append_remote_hop_entry(
    *,
    user_id: str,
    pin_key: str,
    turn_index: int,
    turn_hash: str,
    anchor_hash: str,
    messages_len: int,
    text: str,
    new_ids: Collection[Any],
    sources: RowSources | None = None,
) -> bool:
    """``append_hop_entry`` for a caller that hashed its own messages (the Memory Service).

    The service never receives the conversation, so the turn/anchor hashes and the message
    count arrive pre-computed. ``seen_ids`` grows by *new_ids* whether or not the append was
    refused, because the in-process hop grows the ledger's own set by reference the same
    way: those rows reached the model on this request's live reissue either way.
    """
    sources = sources or RowSources()
    with ledger_erase.LOCK:
        if ledger_erase.is_stale(user_id, sources):
            return False
        appended = append_entry(
            user_id=user_id,
            pin_key=pin_key,
            entry=LedgerEntry(turn_index=turn_index, role="user", turn_hash=turn_hash, text=text),
            messages_len=messages_len,
            anchor_hash=anchor_hash,
            sources=sources,
        )
        ensure_ledger(user_id=user_id, pin_key=pin_key).seen_ids.update(new_ids)
        return appended


def seed_from_parent(
    *,
    user_id: str,
    pin_key: str,
    parent_pin_key: str,
    turn_index: int,
    messages: list[Any],
    may_copy: Callable[[SessionLedger], bool] | None = None,
) -> SessionLedger | None:
    """Seed a brand-new child ledger from *parent_pin_key*'s entries, by CONTENT.

    Called only when the caller has already confirmed the (*user_id*, *pin_key*)
    ledger is absent (or was just reset) — this never re-checks that itself, so it
    must never be called speculatively against an already-seeded ledger. The
    parent's entry texts are concatenated into ONE new entry pinned at *turn_index*
    (the child's OWN tail user turn — the parent's turn indices mean nothing in the
    child's message list) rather than replayed at the parent's original indices. The
    parent's directive (at most one, on its first entry) rides along as the seeded
    entry's own directive segment, so it lands AFTER all the seeded memory it refers
    to and stays droppable when the child's request is unarmed.
    Returns None on any of: the parent has no ledger, an empty one, one that
    *may_copy* refuses, or the append was refused past memoryLedgerMaxEntries. The
    caller then proceeds exactly as it would on any other ledger miss (its own eager
    recall runs instead).
    """
    since = ledger_erase.erase_number()
    parent = get_ledger(user_id=user_id, pin_key=parent_pin_key)
    if parent is None or not parent.entries or (may_copy and not may_copy(parent)):
        return None
    entry = LedgerEntry(
        turn_index=turn_index,
        role="user",
        turn_hash=canonical_turn_hash(messages[turn_index]),
        # Directive-only parent entries carry text="" (their directive rides the field below),
        # so they are skipped rather than joined in as a blank paragraph.
        text="\n\n".join(t for e in parent.entries if (t := e.text)),
        directive=next((e.directive for e in parent.entries if e.directive), ""),
    )
    if not append_entry(
        user_id=user_id,
        pin_key=pin_key,
        entry=entry,
        messages_len=len(messages),
        anchor_hash=canonical_turn_hash(messages[0]),
        sources=RowSources(
            None if parent.unknown_owners else parent.owners,
            since,
            parent.agent_starts,
            parent.shares,
        ),
    ):
        return None
    seeded = ensure_ledger(user_id=user_id, pin_key=pin_key)
    seeded.eager_recall_done = True
    seeded.seen_ids = set(parent.seen_ids)
    return seeded


def reset_ledger(*, user_id: str, pin_key: str) -> None:
    """Drop the whole (*user_id*, *pin_key*) ledger (the divergence reset). The
    caller continues as if it were empty; the next append_entry call rebuilds
    it from scratch."""
    if _ledgers.pop((user_id, pin_key), None) is not None:
        metrics.record_memory_ledger_outcome("reset")


def reset_owner(*, user_id: str) -> None:
    """Drop each ledger of this process that holds rows of *user_id* or has unknown owners."""
    ledger_erase.clear_erased((user_id,))


def reset_for_testing() -> None:
    ledger_erase.reset_for_testing()


__all__ = [
    "LedgerEntry",
    "SessionLedger",
    "append_entry",
    "append_hop_entry",
    "append_remote_hop_entry",
    "canonical_turn_hash",
    "ensure_ledger",
    "get_ledger",
    "latch_eager_recall",
    "peek_ledger",
    "replay_entries",
    "reset_for_testing",
    "reset_ledger",
    "reset_owner",
    "seed_from_parent",
    "strip_directives",
    "validate_ledger",
]
