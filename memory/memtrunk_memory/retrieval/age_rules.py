"""Age rules of recalled rows: the age-exclusion cutoffs, and the own-session rows that are old
enough to come back when the self-exclusion drop left nothing.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from ..shared.runtime_config import (
    recall_exclude_digested_raw_days,
    recall_exclude_subagent_working_days,
)

# How old an own-session row must be before the self-exclusion drop's fallback may
# re-admit it. The drop exists so a session never recalls back content it captured SECONDS
# earlier and can still read in its own context window; past this age that turn has been
# compacted out of the window and is no longer something the session can already see.
# 1800 s is `memory_consolidation_idle_sec`'s own default (config.py) — the point at which
# the rest of the subsystem already treats a session's working turns as a closed,
# compressible episode — so both agree on when "it just said that" stops being true.
# A fixed safety constant rather than an admin knob: it only ever narrows a fallback that
# fires when the alternative is returning nothing at all.
_SELF_EXCLUSION_FALLBACK_AGE_SECONDS = 1800.0
_SUBAGENT_SESSION_KIND = "subagent"


def _epoch_seconds(value: Any) -> float | None:
    """*value* as epoch seconds, or None when it is absent or not an ISO-8601 string.

    A naive parse is read as UTC, not as the server's local zone: every ``ts`` written today
    is ``now_iso()``-shaped and carries the offset, but ``.timestamp()`` on a naive datetime
    silently assumes local time, which on a host whose zone is ahead of UTC would shift an age
    comparison toward leniency the moment one row arrived without one.
    """
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return (parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)).timestamp()


def _age_exclusion_cutoffs(now: str | None) -> tuple[str | None, str | None]:
    """``(subagent_working_before, digested_raw_before)`` ISO cutoffs, ``now_iso()``-shaped.

    Each is ``now`` minus its knob's days, or None when that knob is 0 (off). *now* falls
    back to the real clock when absent or unparseable (the admin recall route passes none).
    """
    sw_days, dr_days = recall_exclude_subagent_working_days(), recall_exclude_digested_raw_days()
    if not (sw_days or dr_days):
        return None, None
    epoch = _epoch_seconds(now)
    base = datetime.now(UTC) if epoch is None else datetime.fromtimestamp(epoch, UTC)

    def cutoff(days: int) -> str | None:
        if not days:
            return None
        return (
            (base - timedelta(days=days)).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        )

    return cutoff(sw_days), cutoff(dr_days)


def _requester_owns_row(row: dict[str, Any], agent_id: str | None) -> bool:
    """Whether the requester wrote *row*: a subagent owns only rows with its own ``agentId``.

    The root (no *agent_id*) owns rows with no ``agentId`` that are not subagent rows. A row with
    a NULL ``agentId`` never matches a subagent, so a pre-``agentId`` row fails closed.
    """
    if agent_id is not None:
        return row.get("agentId") == agent_id
    return row.get("agentId") is None and row.get("sessionKind") != _SUBAGENT_SESSION_KIND


def _readmit_own_session(
    rows: list[dict[str, Any]],
    *,
    session_id: str,
    now: str | None,
    requester_agent_id: str | None = None,
    agent_scoped: bool = False,
) -> list[dict[str, Any]]:
    """*rows*' own-*session_id* entries older than ``_SELF_EXCLUSION_FALLBACK_AGE_SECONDS``,
    in their existing order — the self-exclusion drop's fallback set.

    Empty (i.e. the strict drop's verdict stands unchanged) when *now* is absent or
    unparseable, since there is then nothing to measure a row's age against, and for any
    row whose own ``ts`` will not parse — an unaged row is not a provably-compacted one.
    With *agent_scoped* the root and its subagents share one *session_id*, so a row also has
    to belong to the requester (``_requester_owns_row``).
    """
    if (now_epoch := _epoch_seconds(now)) is None:
        return []
    cutoff = now_epoch - _SELF_EXCLUSION_FALLBACK_AGE_SECONDS
    return [
        row
        for row in rows
        if row.get("sessionId") == session_id
        and (ts := _epoch_seconds(row.get("ts"))) is not None
        and ts <= cutoff
        and (not agent_scoped or _requester_owns_row(row, requester_agent_id))
    ]
