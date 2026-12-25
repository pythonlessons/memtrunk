"""The text of one evidence hop: its rows as lines, and the recalled-memory block that holds them.

``loop_reading`` re-exports each public name of this module.
"""

from __future__ import annotations

from typing import Any

from ..shared.agent_memory import is_agent_row
from ..shared.recall_content import agent_reported_recall_enabled
from ..shared.render_text import rendered_row_content
from .injection import label_hop_lines
from .pack_density import render_prefix

HOP_CHAR_CAP = 8000
MEMORY_OPEN_TAG = "<recalled_memory>"
MEMORY_CLOSE_TAG = "</recalled_memory>"


def render_hop_rows(
    rows: list[dict[str, Any]], cap: int = HOP_CHAR_CAP, shown: list[dict[str, Any]] | None = None
) -> str:
    """Render best-first *rows* into hop-evidence lines.

    An eval harness renders hop rows the same way. Each row gives one line,
    formatted ``[ts] speaker: content`` (the speaker of render_prefix; content
    whitespace-collapsed), empty-content rows skipped, and agent reports too while
    ``memoryAgentReportedRecallEnabled`` is off. Whole rows
    only — a row that would push the running total past *cap* is dropped (and
    everything after it, since *rows* is best-first), never truncated mid-row.

    Content goes through shared/render_text's rendered_row_content — the same callable the
    initial block uses, so a hop and the initial block render the content of a row alike. A
    hop's evidence lands INSIDE a ``<recalled_memory>`` block (spliced by grow_block, or
    wrapped as its own by wrap_hop_block), so an unescaped hop row could close that block
    early or forge harness scaffolding exactly as a first-pass row could — and loop
    reading can be switched on, and injection has the same exposure.
    """
    lines: list[str] = []
    used = 0
    reports = agent_reported_recall_enabled()
    for row in rows:
        if not reports and is_agent_row(row):
            continue
        content = rendered_row_content(str(row.get("content") or ""))
        if not content:
            continue
        line = render_prefix(row) + content
        if used + len(line) + 1 > cap:
            break
        lines.append(line)
        used += len(line) + 1
        if shown is not None:
            shown.append(row)
    return "\n".join(lines)


def grow_block(block: str, rendered: str) -> str:
    """Splice *rendered* hop evidence into *block* immediately before its
    closing ``</recalled_memory>`` tag.

    Mirrors an eval harness's append-only hop-evidence
    contract at the block-string level: existing bytes are never touched, only
    grown (a prior rebuild-on-hop redesign that dropped evidence measured
    worse). No-op — *block* returned unchanged — when *rendered* is empty or
    the close tag is absent from *block*. After a rules section the evidence gets a
    label of its own (``injection.label_hop_lines``).
    """
    if not rendered or MEMORY_CLOSE_TAG not in block:
        return block
    rendered = label_hop_lines(block, rendered)
    return block.replace(MEMORY_CLOSE_TAG, f"\n\n{rendered}\n{MEMORY_CLOSE_TAG}", 1)


def wrap_hop_block(rendered: str) -> str:
    """Wrap one hop's rendered evidence as its OWN standalone recalled-memory block.

    The memory-ledger path's counterpart to grow_block: there, a hop's evidence becomes
    a NEW ledger entry pinned at the current tail turn (the host Claude pool x
    memory/injection/ledger.py::append_hop_entry) rather than being spliced into an
    entry already frozen, so it needs its own open/close pair instead of grow_block's
    insert-before-the-close-tag splice.
    """
    return f"{MEMORY_OPEN_TAG}\n{rendered}\n{MEMORY_CLOSE_TAG}"


__all__ = [
    "HOP_CHAR_CAP",
    "MEMORY_OPEN_TAG",
    "MEMORY_CLOSE_TAG",
    "render_hop_rows",
    "grow_block",
    "wrap_hop_block",
]
