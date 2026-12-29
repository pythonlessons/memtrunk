"""Bounded, fail-closed credential scrubbing for log text and exceptions — stdlib-only.

The shape and exception-gating rules mirror the host's ``secret_scrub`` (a drift test pins them).
The host's value-exact secret registry is host state and is not vendored: the host's log bridge
re-scrubs every line against it, so a registered credential never reaches a host sink.

Every public function is fail-closed: an internal failure yields ``WITHHELD``, never the input.
"""

from __future__ import annotations

import functools
import re
import traceback
from typing import Any

from ..quoted_password import LOOKAHEAD, scrub_quoted_passwords

REDACTED = "***redacted***"
WITHHELD = "[withheld: scrub failure]"
MAX_TEXT_CHARS = 65536
_TRUNCATED = "...[truncated]"
_DEPTH_LIMIT_MARK = "[withheld: depth limit]"

_MAX_VALUE_DEPTH = 8
_MAX_CHAIN_DEPTH = 8
_MAX_CHAIN_NODES = 16

_BODY = r"[A-Za-z0-9_\-.=/+]+"
# A credential prefix only counts at a token start: sk-/sk_/bearer otherwise match inside
# ordinary identifiers (task_x, risk-y, torchbearer).
_SHAPES = re.compile(
    r"(?<![A-Za-z0-9_\-])(?:"
    rf"(?P<weak>(?i:cg_live_|sk-|sk_|bearer\s+){_BODY})"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|glpat-[A-Za-z0-9_\-]{16,}"
    r"|xox[abprs]-[A-Za-z0-9-]{10,}"
    r"|eyJ[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}"
    r"|ya29\.[A-Za-z0-9_\-.]{20,}"
    r"|AIza[A-Za-z0-9_-]{35}"
    r")"
)
# The short display prefix of a cg_live_ key (14 chars) is safe to record; only a run past
# this length is a full credential.
_MIN_WEAK_LEN = 16

_QUERY_PARAMS = re.compile(
    r"(?<=[?&;])((?:key|api_key|access_token|refresh_token|id_token|client_secret|token|code)=)"
    r"[^&#\s\"'<>]+",
    re.IGNORECASE,
)


def _shape_repl(match: re.Match[str]) -> str:
    if match.group("weak") is not None and len(match.group(0)) <= _MIN_WEAK_LEN:
        return match.group(0)
    return REDACTED


def scrub_text(text: str) -> str:
    """Redact credential shapes, URL parameters and quoted password assignments."""
    try:
        capped = len(text) > MAX_TEXT_CHARS
        head = _QUERY_PARAMS.sub(
            rf"\g<1>{REDACTED}", _SHAPES.sub(_shape_repl, text[:MAX_TEXT_CHARS])
        )
        # The quoted pass runs last and reads this tail only as proof. It returns none of it.
        tail = text[MAX_TEXT_CHARS : MAX_TEXT_CHARS + LOOKAHEAD + 1]
        text = scrub_quoted_passwords(head + tail, len(head))
        return text + _TRUNCATED if capped else text
    except Exception:  # noqa: BLE001 - fail closed: never emit the unscrubbed input
        return WITHHELD


def scrub_value(value: Any) -> Any:
    """Copy of a JSON-like ``value`` with every string scrubbed (dict/list/tuple to depth 8)."""

    def key_of(key: Any) -> Any:
        if isinstance(key, str):
            return scrub_text(key)
        if key is None or isinstance(key, (bool, int, float)):
            return key
        return f"[unserializable:{type(key).__name__}]"

    def walk(node: Any, depth: int) -> Any:
        if isinstance(node, str):
            return scrub_text(node)
        if node is None or isinstance(node, (bool, int, float)):
            return node
        if not isinstance(node, (dict, list, tuple)):
            return f"[unserializable:{type(node).__name__}]"
        if depth >= _MAX_VALUE_DEPTH:
            return _DEPTH_LIMIT_MARK
        try:
            if isinstance(node, dict):
                return {key_of(k): walk(v, depth + 1) for k, v in node.items()}
            items = [walk(item, depth + 1) for item in node]
        except Exception:  # noqa: BLE001 - fail closed per node
            return WITHHELD
        return tuple(items) if isinstance(node, tuple) else items

    return walk(value, 0)


@functools.cache
def _driver_error_types() -> tuple[type[BaseException], ...]:
    # Lazy: importing this module must not load a DB driver.
    from asyncpg.exceptions import InterfaceError, PostgresError  # noqa: PLC0415
    from sqlalchemy.exc import StatementError  # noqa: PLC0415

    return (StatementError, PostgresError, InterfaceError)


def _neighbours(exc: BaseException) -> list[BaseException]:
    linked = [
        exc.__cause__,
        exc.__context__,
        *(a for a in exc.args if isinstance(a, BaseException)),
    ]
    if isinstance(exc, BaseExceptionGroup):
        linked.extend(exc.exceptions)
    return [e for e in linked if e is not None]


def _collect(root: BaseException) -> tuple[list[BaseException], bool]:
    """Bounded walk over everything an exception links to; ``True`` if the bound cut it short."""
    seen: dict[int, BaseException] = {}
    truncated = False
    stack = [(root, 0)]
    while stack:
        exc, depth = stack.pop()
        if id(exc) in seen:
            continue
        if len(seen) >= _MAX_CHAIN_NODES or depth > _MAX_CHAIN_DEPTH:
            truncated = True
            continue
        seen[id(exc)] = exc
        stack.extend((n, depth + 1) for n in _neighbours(exc))
    return list(seen.values()), truncated


def is_driver_tainted(exc: BaseException) -> bool:
    """Whether any link of the exception graph is a DB-driver error (its text can carry SQL
    parameters). Fail-closed: a chain too large to prove clean counts as tainted."""
    try:
        links, truncated = _collect(exc)
        return truncated or any(isinstance(link, _driver_error_types()) for link in links)
    except Exception:  # noqa: BLE001 - fail closed
        return True


def exception_message(exc: BaseException) -> str:
    try:
        return str(exc)
    except Exception:  # noqa: BLE001 - a broken __str__ must not leak or raise
        return WITHHELD


def _type_name(exc: BaseException) -> str:
    cls = type(exc)
    return (
        cls.__qualname__
        if cls.__module__ in ("builtins", "__main__")
        else f"{cls.__module__}.{cls.__qualname__}"
    )


_CAUSE_SEPARATOR = "\nThe above exception was the direct cause of the following exception:\n\n"
_CONTEXT_SEPARATOR = "\nDuring handling of the above exception, another exception occurred:\n\n"


def _render(exc: BaseException) -> str:
    links, truncated = _collect(exc)
    gated = truncated or any(isinstance(link, _driver_error_types()) for link in links)
    allowed = {id(link) for link in links}
    emitted: set[int] = set()
    chunks: list[str] = []

    def emit(link: BaseException) -> bool:
        if id(link) not in allowed or id(link) in emitted:
            return False
        emitted.add(id(link))
        cause = link.__cause__
        context = None if link.__suppress_context__ else link.__context__
        previous = cause if cause is not None else context
        if previous is not None and emit(previous):
            chunks.append(_CAUSE_SEPARATOR if cause is not None else _CONTEXT_SEPARATOR)
        frames = traceback.format_tb(link.__traceback__)
        header = "Traceback (most recent call last):\n" if frames else ""
        message = "" if gated else exception_message(link)
        chunks.append(
            f"{header}{''.join(frames)}{_type_name(link)}{': ' + message if message else ''}\n"
        )
        for member in link.exceptions if isinstance(link, BaseExceptionGroup) else ():
            emit(member)
        return True

    emit(exc)
    return "".join(chunks).rstrip("\n")


def render_exception(exc: BaseException | None) -> str:
    """Scrubbed traceback text for ``exc``'s whole causal graph.

    If any link is a DB-driver error every link renders as its bare type name: that text can
    embed bound SQL parameters, and a wrapper that interpolated it carries them too. Frames are
    source-only (no locals). Traversal is bounded (depth 8, 16 nodes, cycle-safe).
    """
    if exc is None:
        return ""
    try:
        return scrub_text(_render(exc))
    except Exception:  # noqa: BLE001 - fail closed
        return WITHHELD
