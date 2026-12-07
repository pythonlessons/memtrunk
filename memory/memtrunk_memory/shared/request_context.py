"""Request-scoped ambient state memory reads: the correlation id and the no-persist policy.

Memory never parses request headers. Whatever hosts it decides admission and binds both values
here for the duration of a request; every reader below sees them through the context copy the
request's task (and any task it spawns) carries. Nothing is bound in a background worker, so an
unbound read is the neutral value: no correlation id, persistence allowed.
"""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar, Token
from functools import wraps
from typing import ParamSpec

P = ParamSpec("P")

_REQUEST_ID: ContextVar[str | None] = ContextVar("memory_request_id", default=None)
_NO_PERSIST: ContextVar[bool] = ContextVar("memory_no_persist", default=False)


def get_request_id() -> str | None:
    return _REQUEST_ID.get()


def bind_request_id(request_id: str | None) -> Token[str | None]:
    return _REQUEST_ID.set(request_id)


def reset_request_id(token: Token[str | None]) -> None:
    _REQUEST_ID.reset(token)


def is_no_persist() -> bool:
    return _NO_PERSIST.get()


def bind_no_persist(*, enabled: bool) -> Token[bool]:
    return _NO_PERSIST.set(enabled)


def reset_no_persist(token: Token[bool]) -> None:
    _NO_PERSIST.reset(token)


def persistence_guard(function: Callable[P, None]) -> Callable[P, None]:
    """Suppress write admission, never the flush of previously admitted rows."""

    @wraps(function)
    def guarded(*args: P.args, **kwargs: P.kwargs) -> None:
        if not is_no_persist():
            function(*args, **kwargs)

    return guarded
