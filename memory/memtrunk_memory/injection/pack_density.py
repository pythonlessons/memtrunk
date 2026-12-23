"""The density order of the local gate and the packer mode that turns it on.

The block packer takes rows in the order it receives them and stops when the budget is used. A row
with a high gate probability and a long text uses much of the budget. Density order puts the rows
with the most probability per charged character first, so the packer fits more evidence into the
same budget.

``effective_packer_mode`` reads the mode. ``density`` is the default. ``score`` keeps the gate
order, best probability first. The module imports no other part of ``injection``, so the packer
and the local selection can both use it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final

from ..shared.agent_memory import is_agent_row, sanitize_agent_type
from ..shared.render_text import rendered_row_content
from ..shared.row_class import row_class
from ..shared.runtime_config import get_settings, str_setting

PACKER_MODES: Final = ("score", "density")


def effective_packer_mode() -> str:
    """The packer mode: admin ``memoryPackerMode`` first, then ``MEMORY_PACKER_MODE``.

    A stored value that is not a packer mode falls back to the env default."""
    env_default = get_settings().memory_packer_mode
    stored = str_setting("memoryPackerMode", default=env_default)
    return stored if stored in PACKER_MODES else env_default


def render_prefix(row: Mapping[str, Any]) -> str:
    """The text that starts the line of *row* in the block: its timestamp and its speaker.

    A typed knowledge row shows its type as the speaker, such as ``decision`` or ``constraint``,
    so the model sees where the row came from. An agent report shows that a subagent wrote it,
    with the type of the subagent when that is a short identifier."""
    if is_agent_row(row):
        kind = sanitize_agent_type(row.get("agentType"))
        speaker = f"agent-reported (subagent: {kind})" if kind else "agent-reported (subagent)"
    else:
        speaker = row.get("knowledgeType") or row.get("role") or ""
    return f"[{row.get('ts') or ''}] {speaker}: "


def row_ceilings(budget: int, row_cap: int) -> tuple[int, int]:
    """The two per-row ceilings of the packer: a quarter of *budget*, and that quarter lowered by
    *row_cap* when *row_cap* is above 0. A captured turn uses the second. Every other row uses the
    first."""
    quarter = max(1, budget // 4)
    return quarter, min(quarter, row_cap) if row_cap else quarter


def charged_chars(prefix: str, content: str, ceiling: int) -> int:
    """The characters that a row uses from the budget: its prefix and its content to *ceiling*."""
    return len(prefix) + min(len(content), ceiling)


def density_order(
    rows: Sequence[dict[str, Any]],
    probabilities: Mapping[Any, float],
    *,
    budget: int,
    row_cap: int,
) -> list[dict[str, Any]]:
    """*rows* sorted by gate probability per charged character, highest first.

    *probabilities* maps a row id to its gate probability. Rows with the same value keep their
    input order. A row that the packer exempts from the row cap has no special place in the order.
    A selection cannot see the *max_chars* of one call, so *budget* is the budget of the
    environment and the ceilings come from it, not from the call."""
    quarter, capped = row_ceilings(budget, row_cap)

    def value(row: dict[str, Any]) -> float:
        ceiling = capped if row_class(row.get("tier"), row.get("role")) == "raw" else quarter
        content = rendered_row_content(str(row.get("content") or ""))
        return probabilities[row["id"]] / charged_chars(render_prefix(row), content, ceiling)

    return sorted(rows, key=lambda row: -value(row))


__all__ = [
    "PACKER_MODES",
    "charged_chars",
    "density_order",
    "effective_packer_mode",
    "render_prefix",
    "row_ceilings",
]
