"""Forgeable-tag containment and the packing loop's per-row text normalization.

Lives in ``shared`` (layer 0) rather than ``injection`` because the outcome-instrument v2
scorer (``observability``) must reproduce byte for byte what a stored row looked like the
moment ``injection`` rendered it, and ``observability`` may not import ``injection``.
Every renderer that puts a recalled row in front of the model — the block
builder, the hop renderer, the eval harness twin of it — imports these, so the
containment and the collapse step cannot drift between copies.

``unescape_forged_tags`` is deliberately NOT a general HTML unescape: it restores ``&lt;``
only where a forgeable tag shape follows, the exact lookahead the forward direction used. An
``&lt;`` the stored content itself carried (no tag shape after it) is left alone, and a
stored literal ``&lt;system>`` is indistinguishable from an escaped one — the inverse is
narrow, not lossless, which is acceptable because it only feeds an overlap measurement.
"""

from __future__ import annotations

import re

# Tag shapes a recalled row must never be able to forge: the block's own
# container, the loop-reading sentinel, harness scaffolding the model reads as
# system-level, and raw role boundaries. Escaping only the "<" leaves the text fully legible
# to the model while stripping its structural authority — the same containment
# applied in the capture->digest direction, here applied to the recall->prompt direction.
# "env" earns its place for a different reason than the rest: MemTrunk's OWN parsers read
# that block (the host application's tool-telemetry workspace scan, retrieval/query_construction
# preamble strip), so a forged one is scaffolding the server reads, not only the model.
# "live_sessions" is the awareness container of memory/injection/live_sessions.py — a sibling
# session's raw workspace path or git branch is exactly the attacker-shaped string this
# tuple defends against.
# Zero-width lookahead so only the "<" is rewritten; fixed literals plus a one-character
# boundary class, and the sole quantifier ("/?") is bounded at a single literal char, so the
# branch count bounds the work per position and the recall path stays linear
# (catastrophic backtracking needs a quantifier with room to backtrack over).
_FORGEABLE_TAGS = (
    "recalled_memory",
    "system-reminder",
    "task-notification",
    "memory_search",
    "assistant",
    "system",
    "human",
    "user",
    "env",
    "live_sessions",
)
_TAG_SHAPE = rf"(?=/?(?:{'|'.join(_FORGEABLE_TAGS)})[>\s/])"
_FORGED_TAG_RE = re.compile(rf"<{_TAG_SHAPE}", re.IGNORECASE)
_ESCAPED_FORGED_TAG_RE = re.compile(rf"&lt;{_TAG_SHAPE}", re.IGNORECASE)


def escape_forged_tags(content: str) -> str:
    """Neutralize every forgeable tag shape in *content*, escaping only its ``<``.

    Idempotent: the rewrite consumes the ``<`` a forgeable tag needs, so already-escaped
    text has nothing left to match. Content carrying no forgeable shape is returned
    unchanged, byte for byte — the property that keeps every recorded eval number valid,
    since benchmark corpora contain no tag shapes at all.
    """
    return _FORGED_TAG_RE.sub("&lt;", content)


def rendered_row_content(content: str) -> str:
    """The packing loop's own normalization of one row: whitespace-collapse to a single
    line, then ``escape_forged_tags``. The text a kept-length prefix is measured against."""
    return escape_forged_tags(" ".join(content.split()))


def unescape_forged_tags(content: str) -> str:
    """Narrow inverse of ``escape_forged_tags`` (see the module docstring)."""
    return _ESCAPED_FORGED_TAG_RE.sub("<", content)


__all__ = ["escape_forged_tags", "rendered_row_content", "unescape_forged_tags"]
