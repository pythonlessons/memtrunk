"""An opt-in log of the summarizer calls: numbers only, never a prompt, a reply or a query.

A caller that wants the log opens ``collect_calls()`` and reads the list that it yields. Each
summarizer POST adds one ``SummarizerCall``. With no collector open every function here does no
work: ``begin`` returns ``None`` before it reads a clock, so the product path pays nothing.

The role of a call comes from the entry point that made it. The default is ``consolidation``.
``summarize_session`` sets ``synthesis`` and ``complete_adjudication`` sets ``adjudicator``.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Final

DEFAULT_ROLE: Final = "consolidation"
_PROMPT_KEYS: Final = (
    "input_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
    "prompt_tokens",
)
_COMPLETION_KEYS: Final = ("output_tokens", "completion_tokens")


@dataclass(frozen=True, slots=True)
class SummarizerCall:
    """One POST to the summarizer endpoint. *attempts* is 2 for the retry after a cut reply."""

    role: str
    ms: float
    prompt_tokens: int
    completion_tokens: int
    attempts: int
    truncated: bool
    ok: bool

    def as_row(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "ms": round(self.ms, 3),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "attempts": self.attempts,
            "truncated": self.truncated,
            "ok": self.ok,
        }


@dataclass(frozen=True, slots=True)
class _Open:
    started: float
    role: str
    attempt: int


_calls: ContextVar[list[SummarizerCall] | None] = ContextVar("summarizer_call_log", default=None)
_role: ContextVar[str] = ContextVar("summarizer_call_role", default=DEFAULT_ROLE)


@contextmanager
def collect_calls() -> Iterator[list[SummarizerCall]]:
    """Yield the list that every summarizer call inside this block adds to.

    An enclosing block that already opened a collector keeps it, and both see the same list."""
    if (existing := _calls.get()) is not None:
        yield existing
        return
    calls: list[SummarizerCall] = []
    token = _calls.set(calls)
    try:
        yield calls
    finally:
        _calls.reset(token)


def current_role() -> str:
    return _role.get()


@contextmanager
def role(name: str) -> Iterator[None]:
    """Name the role of the summarizer calls made inside this block."""
    token = _role.set(name)
    try:
        yield
    finally:
        _role.reset(token)


def begin(attempt: int) -> _Open | None:
    """Start timing one call, or return ``None`` when no collector is open."""
    if _calls.get() is None:
        return None
    return _Open(time.perf_counter(), _role.get(), attempt)


def usage_tokens(body: Any) -> tuple[int, int]:
    """The prompt and completion tokens that a reply body reports, or zero for each it lacks.

    The body is third-party content: only whole numbers count, and a body of any other shape
    reads as zero."""
    usage = body.get("usage") if isinstance(body, dict) else None
    if not isinstance(usage, dict):
        return 0, 0

    def total(keys: tuple[str, ...]) -> int:
        return sum(v for k in keys if type(v := usage.get(k)) is int)

    return total(_PROMPT_KEYS), total(_COMPLETION_KEYS)


def finish(
    call: _Open | None, *, body: Any = None, truncated: bool = False, ok: bool = True
) -> None:
    """Add the call that *call* started. A no-op for ``None``. It never raises into the caller."""
    if call is None or (calls := _calls.get()) is None:
        return
    try:
        prompt, completion = usage_tokens(body)
        calls.append(
            SummarizerCall(
                call.role,
                (time.perf_counter() - call.started) * 1000,
                prompt,
                completion,
                call.attempt,
                truncated,
                ok,
            )
        )
    except Exception:  # noqa: BLE001 - instrumentation must never break a summarizer call
        pass


__all__ = [
    "DEFAULT_ROLE",
    "SummarizerCall",
    "begin",
    "collect_calls",
    "current_role",
    "finish",
    "role",
    "usage_tokens",
]
