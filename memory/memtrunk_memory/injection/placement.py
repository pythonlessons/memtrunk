"""Shared per-turn ``<recalled_memory>`` block placement primitive.

Extracted out of ``injection.inject_memory`` so the
ledger's multi-entry replay (``ledger.replay_entries``) and the single-block
path place a block identically BY CONSTRUCTION — both delegate to
``place_block`` below instead of reimplementing the str-prepend / list-append
branch independently.

``place_block`` is deliberately marker-unaware: idempotence (skip when
``<recalled_memory>`` is already present in the target turn) is
``inject_memory``'s concern, not placement's — a ledger replay intentionally
carries more than one ``<recalled_memory>`` block across a session (one per
ledger entry), so a marker check here would silently drop every entry after
the first.

Copy-on-write is mandatory, not a style preference: ``messages`` is frequently
the SAME list object the host application's request preparation builds for the
outbound ``out`` payload, whose individual message dicts are shared by reference with
the request-log/pricing copy of ``body`` (see injection.py's module docstring).
``place_block`` therefore only ever REPLACES ``messages[index]`` with a fresh
dict wrapping a fresh content list — it never mutates the dict or list
already there.
"""

from __future__ import annotations

from typing import Any


def tail_user_index(messages: list[Any]) -> int | None:
    """Index of the LAST ``user`` turn in *messages*, or None when there is none.

    The single definition of "the turn a recalled block belongs to", shared by
    ``inject_memory`` (which places there) and the memory ledger (which PINS a
    frozen entry there). Sharing it is what makes a ledger entry replay at the
    very index a live injection would have used — two independent scans could
    drift and silently move a replayed entry, changing its bytes.
    """
    return next(
        (
            i
            for i in range(len(messages) - 1, -1, -1)
            if isinstance(messages[i], dict) and messages[i].get("role") == "user"
        ),
        None,
    )


def place_block(messages: list[Any], index: int, block: str) -> bool:
    """Place *block* into ``messages[index]``. Return True iff placed.

    ``str`` content is PREPENDED: ``[block, content]``. ``list`` content is
    APPENDED: ``[*content, block]`` — cache-safe on Anthropic's message shape
    (a turn's ``cache_control`` breakpoint sits on its LAST block
    whenever one is present, so append always lands after it; a prepend would
    insert before the breakpoint and permanently bust the messages-zone
    prompt cache).

    A no-op (returns False, never raises) for an out-of-range *index*, a
    non-dict message, or content that is neither ``str`` nor ``list`` — so a
    caller replaying several entries can skip a malformed one and continue.
    """
    if not 0 <= index < len(messages):
        return False
    target = messages[index]
    if not isinstance(target, dict):
        return False
    content = target.get("content")
    if isinstance(content, str):
        new_content: list[Any] = [
            {"type": "text", "text": block},
            {"type": "text", "text": content},
        ]
    elif isinstance(content, list):
        new_content = [*content, {"type": "text", "text": block}]
    else:
        return False
    messages[index] = {**target, "content": new_content}
    return True


def place_system_note(out: dict[str, Any], note: str) -> bool:
    """Append *note* as the LAST block of ``out["system"]``. Return True iff placed.

    Lives here rather than in the host application's Claude pool module for the same
    reason ``place_block`` does:
    ``out["system"]`` is FREQUENTLY the same list object as ``body["system"]`` — the identity
    guard (the host application's Claude Code identity check) returns early WITHOUT building
    a fresh list whenever ``system[0]`` already carries the identity, which is the dominant real
    Claude Code shape. An ``.append()`` there would push the note into ``body``, i.e. into
    the request log, pricing, request recording, the compression estimate and the git-remote scan.
    So this ASSIGNS a fresh list and never mutates the one already present, exactly as
    ``place_block`` replaces a message dict instead of mutating it.

    APPEND, never insert: Anthropic fingerprints ``system[0]`` on OAuth requests and 429s on
    drift, and a client's own ``cache_control`` breakpoints sit on the blocks already
    there — a trailing block leaves both untouched. ``str`` content becomes a two-block list
    (``[system, note]``).

    A no-op (returns False, never raises) for a ``system`` that is neither ``str`` nor ``list``
    — the fail-open shape ``_ensure_claude_code_system`` leaves untouched stays untouched here.
    """
    system = out.get("system")
    if isinstance(system, str):
        out["system"] = [{"type": "text", "text": system}, {"type": "text", "text": note}]
    elif isinstance(system, list):
        out["system"] = [*system, {"type": "text", "text": note}]
    else:
        return False
    return True


__all__ = ["place_block", "place_system_note", "tail_user_index"]
