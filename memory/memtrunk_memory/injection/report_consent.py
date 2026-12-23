"""The consent under which an agent report entered a saved block, and whether it may replay.

A saved block is not rendered again. So each replay compares the consent start that the ledger
recorded for its reports with the policy of the request.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

from ..retrieval.agent_recall import AgentRecallPolicy
from ..shared.agent_memory import is_agent_row
from .ledger import SessionLedger
from .pack_density import render_prefix


def replayable(ledger: SessionLedger, policy: AgentRecallPolicy) -> bool:
    """False when *ledger* holds a report that *policy* does not include, or one from another
    consent start. A ledger without reports always passes."""
    return ledger.agent_starts <= ({policy.since} if policy.include else set())


def block_starts(
    policy: AgentRecallPolicy, rows: Sequence[Mapping[str, Any]], rendered_ids: Collection[Any]
) -> tuple[str | None, ...]:
    """What a saved block records: the consent start when the block shows a report, else nothing."""
    shown = any(
        is_agent_row(row) and (row.get("id") is None or row["id"] in rendered_ids) for row in rows
    )
    return (policy.since,) if shown else ()


def hop_starts(
    policy: AgentRecallPolicy, rows: Sequence[Mapping[str, Any]], rendered: str
) -> tuple[str | None, ...]:
    """``block_starts`` for the text of a hop, which has one line for each row that it shows."""
    prefixes = tuple(render_prefix(row) for row in rows if is_agent_row(row))
    shown = any(line.startswith(prefixes) for line in rendered.split("\n"))
    return (policy.since,) if shown else ()
