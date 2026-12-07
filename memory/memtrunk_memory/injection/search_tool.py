"""The proxy-hosted ``memory_search`` tool: definition, session-stable arm, and eligibility
rules for the discard-and-reissue hop trigger.

Owns three of the four seam extension points: the definition constant, the
eligibility/arm predicate, and the detection predicate — the pure half of it, i.e. "is this
block ours" and "what query does its input carry". The wire-format half (which SSE line or
content block is being looked at) stays in the host application's Claude pool module,
which owns both delivery legs. There is no result renderer: the design is TRIGGER-ONLY, so a
memory_search call is read for its query and the reply is then discarded and re-issued
through the existing hop path — MemTrunk never synthesises a ``tool_result``.

Deliberately does not import .loop_reading, even though loop_reading imports FROM here (for
message_loop_directive's third case, retiring the prose directive whenever the tool arm is
on): loop_reading already owns the env-floor-aware ``loop_reading_enabled()`` gate, and this
module would otherwise need it too (the tool arm depends on loop reading being on, same as the
mechanism note's), which would make the edge two-directional. Callers that hold both — only
memory/injection/recall_injection.py does — pass loop_reading_enabled()'s result in explicitly
(see arm_memory_search_tool below) rather than this module re-deriving it.
"""

from __future__ import annotations

import json
from contextvars import ContextVar
from typing import Any

from ..shared.runtime_config import bool_setting

# The description is deliberately conservative and part of a measured result — changing a word
# here invalidates it. No "type" key on the tool dict itself, and
# input_schema carries none of anyOf/oneOf/allOf/$ref, so the gateway's
# Claude tool sanitizers leave both untouched
# byte-for-byte — the stability contract pinned against this exact constant.
MEMORY_SEARCH_TOOL: dict[str, Any] = {
    "name": "memory_search",
    "description": (
        "Search this user's own earlier sessions for information you don't already have. "
        "Most questions do NOT need this -- only call it when the context already provided "
        "is insufficient to answer AND the missing fact plausibly exists in an earlier "
        "conversation with this user. Do not call it speculatively, to double-check "
        "something you can already answer, or more than once for the same missing fact."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "A short, specific query for the missing information.",
            }
        },
        "required": ["query"],
    },
}

MEMORY_SEARCH_TOOL_NAME: str = MEMORY_SEARCH_TOOL["name"]

# Byte cap on ONE memory_search block's accumulated ``input_json_delta`` fragments.
# The stream sniff's existing backstop (_LOOP_STREAM_SNIFF_CHARS) measures
# assistant TEXT, which does not grow at all while a tool block streams its input JSON, so
# without a cap of its own a pathological tool input would hold the stream unbounded. 4096
# is 8x the prose grammar's own MAX_SEARCH_QUERY_CHARS (512) — far above any query this
# schema invites, far below anything worth holding a stream for. Breaching it abandons the
# HOP only: the reply still gets discarded and re-issued, never flushed, because a reply
# carrying our block can never be delivered whatever the input said.
MEMORY_SEARCH_INPUT_JSON_CAP = 4096

# The per-request latch for the tool's presence in the outbound ``tools`` array — a plain
# bool, not a tri-state like loop_reading.MemoryNoteArm, since there is only one placement to
# decide. A ContextVar, and specifically NOT a re-read of the gates at each consumer, for the
# same reason as loop_reading._NOTE_ARM: the tool's presence must be identical for every
# outbound body of one request (``tools`` renders before ``system``/``messages``, so a
# mid-request flip busts the WHOLE cached prefix, not just one zone) and must be immune to
# whatever the per-project gate, the recall outcome, the except-handler fallback, or the
# deadline shed decide LATER in the same call to _build_recalled_memory — unlike the
# mechanism note's arm, which those latter three legitimately reset.
# Default False is load-bearing the same way _NOTE_ARM's is: a memory-origin request
# (which never reaches the recall entry point) is unarmed by construction, with no
# special-case code needed here.
_TOOL_ARM: ContextVar[bool] = ContextVar("memtrunk_memory_search_tool_arm", default=False)


def memory_search_tool_enabled() -> bool:
    """The ``memorySearchToolEnabled`` admin toggle — default OFF.

    A pure DB boolean with no ``Settings`` env field, residual by construction like
    ``memoryMechanismNoteInSystem``. ``bool_setting`` supplies both the strict ``raw is
    True`` identity and the fail-open to False, so an unreadable settings store lands on
    today's behaviour (no tool) rather than on the unmeasured arm.
    """
    return bool_setting("memorySearchToolEnabled")


def arm_memory_search_tool(*, eligible: bool, loop_reading_on: bool) -> None:
    """Latch THIS request's memory_search tool arm.

    *eligible* is "this request passed every memory-injection gate through _memory_opt_in" —
    the caller's own verdict, mirroring arm_mechanism_note's contract for the same gate
    chain. *loop_reading_on* is the caller's own ``loop_reading_enabled()`` read, passed in
    explicitly rather than re-derived here (see the module docstring for why this module
    does not import loop_reading itself). Called with ``eligible=False`` at the recall entry
    point and again with the real verdict once the first gate chain (master switch, user,
    per-user opt-in) has run — strictly BEFORE the per-project gate, so a project without
    its own memory enabled still gets the tool (the tool is not per-(user,
    project) state, unlike recall injection itself). Never reset again within the same call,
    so a later recall failure, deadline shed, or project-gate miss cannot disarm it — that
    immunity is the entire reason this is its own latch rather than a reuse of
    loop_reading._NOTE_ARM.
    """
    _TOOL_ARM.set(eligible and loop_reading_on and memory_search_tool_enabled())


def memory_search_tool_armed() -> bool:
    """True when this request's outbound ``tools`` array should carry MEMORY_SEARCH_TOOL."""
    return _TOOL_ARM.get()


def set_memory_search_tool_armed(armed: bool) -> None:
    """Apply a tool arm decided elsewhere (the Memory Service's verdict) to THIS request's latch."""
    _TOOL_ARM.set(bool(armed))


def skip_memory_search_tool(body: dict[str, Any]) -> bool:
    """True when injecting the tool risks an invalid INITIAL request.

    Two triggers, both not seen in live traffic but real in
    principle, so a cheap defensive skip rather than a live hazard: a client (or MCP) tool
    already named "memory_search" (a name collision the API would reject outright), and a
    ``tool_choice`` that isn't the default ``{"type": "auto"}`` (forcing a specific/any tool,
    which our silently-injected tool must never become or interfere with). Both skip rather
    than risk turning a memory-injection side effect into a client-visible 400.
    """
    tool_choice = body.get("tool_choice")
    if isinstance(tool_choice, dict) and tool_choice.get("type") != "auto":
        return True
    return any(
        isinstance(tool, dict) and tool.get("name") == MEMORY_SEARCH_TOOL_NAME
        for tool in body.get("tools") or ()
    )


def memory_search_tool_injected(body: dict[str, Any]) -> bool:
    """True when this request injects MEMORY_SEARCH_TOOL into *body*'s ``tools`` array.

    THE predicate, defined once, because three consumers must agree with each other or the
    design's safety invariants stop holding: the injection site itself; the stream sniff's
    hold rule (a reply that MAY carry our block can never be flushed mid-stream, since a
    tool_use block cannot be scrubbed out of frames already on the wire);
    and the tool-telemetry exclusion (our block is not the caller's tool usage). ``tools``
    and ``tool_choice`` are the two keys the host application's other request rewrites never
    touch, so the caller's body and the prepared one answer this identically — either may be
    passed, which is what lets the sniff decide before the outbound body exists.
    """
    return memory_search_tool_armed() and not skip_memory_search_tool(body)


def memory_search_query(tool_input: Any) -> str | None:
    """The query a memory_search ``tool_use`` block asked for, or None when it asked for
    nothing usable — a non-dict input, a missing or non-string ``query``, or a blank one.

    None is the fail-open verdict at every call site: no hop, and the request proceeds as
    if the tool had never been called.
    """
    if not isinstance(tool_input, dict) or not isinstance(query := tool_input.get("query"), str):
        return None
    return stripped if (stripped := query.strip()) else None


def memory_search_query_from_json(buffer: str) -> str | None:
    """memory_search_query over the RAW accumulated ``input_json_delta`` fragments of one
    streamed block. Malformed or truncated JSON is not an error here — a block whose input
    never assembled into an object simply asked for nothing, same as an empty query."""
    try:
        return memory_search_query(json.loads(buffer))
    except (ValueError, TypeError):
        return None


__all__ = [
    "MEMORY_SEARCH_INPUT_JSON_CAP",
    "MEMORY_SEARCH_TOOL",
    "MEMORY_SEARCH_TOOL_NAME",
    "memory_search_tool_enabled",
    "arm_memory_search_tool",
    "memory_search_query",
    "memory_search_query_from_json",
    "memory_search_tool_armed",
    "memory_search_tool_injected",
    "set_memory_search_tool_armed",
    "skip_memory_search_tool",
]
