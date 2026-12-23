"""Embedder-local logger: bounded ring buffer + async pub/sub for the /logs SSE.

Copied (deliberately NOT imported) from the gateway's logger pattern so
this app stays fully independent of `memtrunk`. Trimmed to what the
service needs: five levels, a ring buffer exposed via `get_history()`, and an
async subscriber feed for `GET /logs/stream`. The gateway pulls both over HTTP.
"""

from __future__ import annotations

import asyncio
import sys
import traceback
from collections import deque
from contextlib import suppress
from contextvars import ContextVar, Token
from datetime import datetime, timezone
from typing import Any

_COLORS = {
    "reset": "\x1b[0m",
    "blue": "\x1b[34m",
    "green": "\x1b[32m",
    "yellow": "\x1b[33m",
    "red": "\x1b[31m",
    "magenta": "\x1b[35m",
    "gray": "\x1b[90m",
}
LEVEL_ICONS = {"INFO": "ℹ", "SUCCESS": "✓", "WARN": "⚠", "ERROR": "✗", "DEBUG": "•"}
_LEVEL_COLORS = {
    "INFO": _COLORS["blue"],
    "SUCCESS": _COLORS["green"],
    "WARN": _COLORS["yellow"],
    "ERROR": _COLORS["red"],
    "DEBUG": _COLORS["magenta"],
}

_RING_BUFFER_SIZE = 1000
_SUBSCRIBER_QUEUE_SIZE = 1000

_request_id_var: ContextVar[str | None] = ContextVar("embedder_request_id", default=None)


def get_request_id() -> str | None:
    return _request_id_var.get()


def bind_request_id(request_id: str) -> Token[str | None]:
    return _request_id_var.set(request_id)


def reset_request_id(token: Token[str | None]) -> None:
    _request_id_var.reset(token)


def _offer(q: asyncio.Queue[dict[str, Any]], entry: dict[str, Any]) -> None:
    """Put the entry on the queue. A full queue drops it."""
    with suppress(asyncio.QueueFull):
        q.put_nowait(entry)


class Logger:
    def __init__(self, max_history: int = _RING_BUFFER_SIZE) -> None:
        self.debug_enabled = False
        self._history: deque[dict[str, Any]] = deque(maxlen=max_history)
        self._subscribers: dict[asyncio.Queue[dict[str, Any]], asyncio.AbstractEventLoop] = {}

    def get_history(self) -> list[dict[str, Any]]:
        return list(self._history)

    def clear(self) -> None:
        self._history.clear()

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        """A queue of new entries for the running event loop."""
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=_SUBSCRIBER_QUEUE_SIZE)
        self._subscribers[q] = asyncio.get_running_loop()
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.pop(q, None)

    @staticmethod
    def _format(args: tuple[Any, ...]) -> str:
        import json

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

    def _log(self, level: str, *args: Any, exc_info: bool = False) -> None:
        if level == "DEBUG" and not self.debug_enabled:
            return
        timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        icon = LEVEL_ICONS.get(level, "•")
        message = self._format(args)
        if exc_info:
            tb = traceback.format_exc()
            if tb and tb.strip() != "NoneType: None":
                message = f"{message}\n{tb}"
        entry: dict[str, Any] = {
            "timestamp": timestamp,
            "level": level,
            "message": message,
            "icon": icon,
        }
        if rid := _request_id_var.get():
            entry["requestId"] = rid
        self._history.append(entry)
        # Model loads and inference log from worker threads, and an asyncio queue is not
        # thread-safe. Every thread takes this path, so the entries keep their order.
        for q, loop in list(self._subscribers.items()):
            with suppress(RuntimeError):  # the loop is closed
                loop.call_soon_threadsafe(_offer, q, entry)
        color = _LEVEL_COLORS.get(level, _COLORS["reset"])
        console_time = timestamp.replace("T", " ")[:19]
        line = (
            f"{_COLORS['gray']}{console_time}{_COLORS['reset']} "
            f"{color}{icon}{_COLORS['reset']} {message}"
        )
        stream = sys.stderr if level in ("ERROR", "WARN") else sys.stdout
        print(line, file=stream, flush=True)

    def info(self, *args: Any) -> None:
        self._log("INFO", *args)

    def success(self, *args: Any) -> None:
        self._log("SUCCESS", *args)

    def warn(self, *args: Any, exc_info: bool = False) -> None:
        self._log("WARN", *args, exc_info=exc_info)

    def error(self, *args: Any, exc_info: bool = False) -> None:
        self._log("ERROR", *args, exc_info=exc_info)

    def debug(self, *args: Any) -> None:
        self._log("DEBUG", *args)


logger = Logger()
