"""The rows that a pooled recall returns.

A pooled recall searches the union of the project keys of all members, so the rows are filtered
afterwards, each one by the keys of its own owner. ``knowledgeType`` can hold free text, so a row
that is not of the caller keeps it only when it is a known type. The ``content`` of such a row shows
``~`` in place of each home folder.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from ..shared.home_paths import shorten_home
from ..shared.selection_scoring import KNOWLEDGE_TYPES


def _share_authorized_rows(
    rows: list[dict[str, Any]], *, caller: str, allowed: Mapping[str, Collection[str]]
) -> list[dict[str, Any]]:
    """Filter every pooled row by its own owner's keys, preserving caller-only NULL amnesty."""
    caller_keys = allowed.get(caller)
    return [
        row
        for row in rows
        if (
            (row.get("project") is None or caller_keys is None or row.get("project") in caller_keys)
            if row.get("userId") == caller
            else row.get("project") in allowed.get(row.get("userId", ""), ())
        )
    ]


def _shared_row(row: dict[str, Any], caller: str) -> dict[str, Any]:
    """*row*, or a copy without its free ``knowledgeType`` and home folder names."""
    if row.get("userId") == caller:
        return row
    changes: dict[str, Any] = {}
    if (content := row.get("content")) and (short := shorten_home(content)) != content:
        changes["content"] = short
    if row.get("knowledgeType") not in KNOWLEDGE_TYPES:
        changes["knowledgeType"] = None
    return {**row, **changes} if changes else row


def pooled_rows(
    rows: list[dict[str, Any]],
    *,
    user_id: str | list[str],
    project: str | list[str] | None,
    authorized: Mapping[str, Collection[str]] | None,
) -> list[dict[str, Any]]:
    """*rows* as a recall over *user_id* returns them. The caller is index 0 of a list. A recall of
    one user returns *rows* unchanged."""
    if not isinstance(user_id, list) or not user_id:
        return rows
    caller = user_id[0]
    if project is not None:
        rows = _share_authorized_rows(rows, caller=caller, allowed=authorized or {})
    return [_shared_row(row, caller) for row in rows]
