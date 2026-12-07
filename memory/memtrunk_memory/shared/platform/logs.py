"""Stdlib-logging adapter for memory/ with the call surface the host's ``Logger`` exposes.

Records go to the ``memtrunk_memory`` stdlib logger, already scrubbed and with any exception
rendered into the message text: no raw ``exc_info`` ever reaches a handler. A host that wants
these lines in its own sinks attaches a handler to that logger name.
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any

from .scrub import exception_message, is_driver_tainted, render_exception, scrub_text, scrub_value

LOGGER_NAME = "memtrunk_memory"
META_ATTR = "memory_meta"

_stdlib_logger = logging.getLogger(LOGGER_NAME)
# Level filtering belongs to the attached handler: the host's Logger drops DEBUG itself.
_stdlib_logger.setLevel(logging.DEBUG)


def _format(args: tuple[Any, ...]) -> str:
    parts = []
    for a in args:
        if a is None:
            parts.append("null")
        elif isinstance(a, (dict, list)):
            try:
                parts.append(json.dumps(a, indent=2, ensure_ascii=False))
            except (TypeError, ValueError):
                parts.append(str(a))
        else:
            parts.append(str(a))
    return " ".join(parts)


class MemoryLogger:
    def _log(
        self, level: int, args: tuple[Any, ...], *, exc_info: bool, meta: dict[str, Any] | None
    ) -> None:
        message = scrub_text(_format(args))
        if exc_info and (exc := sys.exc_info()[1]) is not None:
            message = f"{message}\n{render_exception(exc)}"
        extra = {META_ATTR: scrub_value(meta)} if meta is not None else None
        # dictConfig(disable_existing_loggers=True) — Alembic's fileConfig runs one during boot —
        # flips `disabled` on every logger that already exists. The host Logger was immune to
        # that, and a silently dark memory log is the failure this adapter must not introduce.
        _stdlib_logger.disabled = False
        _stdlib_logger.log(level, "%s", message, extra=extra)

    def debug(self, *args: Any) -> None:
        self._log(logging.DEBUG, args, exc_info=False, meta=None)

    def info(self, *args: Any) -> None:
        self._log(logging.INFO, args, exc_info=False, meta=None)

    def warn(self, *args: Any, exc_info: bool = False, meta: dict[str, Any] | None = None) -> None:
        self._log(logging.WARNING, args, exc_info=exc_info, meta=meta)

    def error(self, *args: Any, exc_info: bool = False, meta: dict[str, Any] | None = None) -> None:
        self._log(logging.ERROR, args, exc_info=exc_info, meta=meta)


logger = MemoryLogger()


def safe_exc_text(exc: BaseException) -> str:
    """Exception text that is safe to render into a log line: only the type name when any link
    of the cause/context graph is a DB-driver error (its text can carry bound parameters)."""
    return type(exc).__name__ if is_driver_tainted(exc) else scrub_text(exception_message(exc))
